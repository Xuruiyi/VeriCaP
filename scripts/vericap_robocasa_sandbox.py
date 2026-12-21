"""Stage 5E-E4 isolated RoboCasa365 non-official Kitchen sandbox bring-up & independent replay.

Strictly enforces `validate_non_official_dev_task(env_name)` INSIDE environment creation
so none of the 20 official RoboCasa365 evaluation tasks in `program-evaluation.json` can
ever be instantiated or debugged here.

Runs inside the isolated `.venv-robocasa` (Python 3.11 + robosuite>=1.5 + robocasa + mujoco==3.3.1),
leaving `.venv-libero` and `.venv-robosuite` untouched.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np
from PIL import Image
from vericap_robocasa_probe import OFFICIAL_ROBOCASA_TASKS, validate_non_official_dev_task

ROOT = Path("validation-artifacts/vericap-programs/stage5-e4")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)


def _camera_matrices(sim, cam_name: str, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute pinhole intrinsics K and world-from-camera pose T from MuJoCo camera model."""
    cam_id = sim.model.camera_name2id(cam_name)
    fovy = float(sim.model.cam_fovy[cam_id])
    fy = 0.5 * height / np.tan(np.deg2rad(fovy) * 0.5)
    fx = fy
    cx = (width - 1) * 0.5
    cy = (height - 1) * 0.5
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=float)
    pos = np.asarray(sim.data.cam_xpos[cam_id], dtype=float)
    xmat = np.asarray(sim.data.cam_xmat[cam_id], dtype=float).reshape(3, 3)
    # Convert OpenGL camera frame (-Z forward, +Y up) to pinhole (+Z forward, +Y down)
    gl_to_cv = np.diag([1.0, -1.0, -1.0])
    T = np.eye(4, dtype=float)
    T[:3, :3] = xmat @ gl_to_cv
    T[:3, 3] = pos
    return K, T


def create_sandbox_env(
    env_name: str = "Kitchen",
    *,
    robots: str = "PandaOmron",
    layout_id: int = 1,
    style_id: int = 1,
    seed: int = 68400001,
    camera_width: int = 256,
    camera_height: int = 256,
):
    """Create a strictly non-official RoboCasa365 sandbox environment."""
    validate_non_official_dev_task(env_name)
    if env_name in OFFICIAL_ROBOCASA_TASKS:
        raise ValueError(f"forbidden official RoboCasa365 evaluation task: {env_name}")

    import robocasa  # noqa: F401  # registers Kitchen environments
    import robosuite
    from robosuite.controllers import load_composite_controller_config

    controller_config = load_composite_controller_config(robot=robots)
    camera_names = ["robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand"]
    env = robosuite.make(
        env_name=env_name,
        robots=robots,
        controller_configs=controller_config,
        layout_ids=layout_id,
        style_ids=style_id,
        use_distractors=False,
        has_renderer=False,
        has_offscreen_renderer=True,
        use_camera_obs=True,
        camera_names=camera_names,
        camera_widths=camera_width,
        camera_heights=camera_height,
        camera_depths=True,
        control_freq=20,
        horizon=200,
        ignore_done=True,
        seed=seed,
    )
    return env, camera_names, controller_config


def _capture_state(env) -> np.ndarray:
    import mujoco

    m = env.sim.model._model
    d = env.sim.data._data
    fields = mujoco.mjtState.mjSTATE_INTEGRATION
    buf = np.empty(mujoco.mj_stateSize(m, fields), dtype=float)
    mujoco.mj_getState(m, d, buf, fields)
    return buf


def _restore_state(env, buf: np.ndarray) -> None:
    import mujoco

    m = env.sim.model._model
    d = env.sim.data._data
    fields = mujoco.mjtState.mjSTATE_INTEGRATION
    mujoco.mj_setState(m, d, buf, fields)
    mujoco.mj_forward(m, d)


def _extract_robot_pose(env) -> dict[str, Any]:
    robot = env.robots[0]
    sim = env.sim
    qpos = np.asarray(sim.data.qpos[robot._ref_joint_pos_indexes], dtype=float)
    base_pos = None
    for bname in sim.model.body_names:
        if "mobilebase" in bname and bname.endswith("_base"):
            base_pos = np.asarray(sim.data.get_body_xpos(bname), dtype=float)
            break
    if base_pos is None and hasattr(robot, "base_pos"):
        base_pos = np.asarray(robot.base_pos, dtype=float)
    base_qpos: dict[str, float] = {}
    for jname in sim.model.joint_names:
        if "mobilebase" in jname:
            base_qpos[jname] = float(sim.data.get_joint_qpos(jname))
    eef_pos = None
    if hasattr(robot, "eef_site_id"):
        sid = robot.eef_site_id
        if isinstance(sid, dict):
            sid = next(iter(sid.values()))
        eef_pos = np.asarray(sim.data.site_xpos[sid], dtype=float)
    return {
        "arm_qpos": qpos.tolist(),
        "base_pos": None if base_pos is None else base_pos.tolist(),
        "base_qpos": base_qpos,
        "eef_pos": None if eef_pos is None else eef_pos.tolist(),
    }


def _build_coordinated_actions(env) -> list[list[float]]:
    """Build deterministic mobile-base + arm + gripper hold/motion probe sequence."""
    low, high = env.action_spec
    robot = env.robots[0]
    ctrl = getattr(robot, "composite_controller", None)
    idx_map = getattr(ctrl, "_action_split_indexes", None) or {}
    dim = int(low.shape[0])

    def _pack(
        right: list[float] | None = None,
        gripper: float = 0.0,
        base: list[float] | None = None,
        torso: float = 0.0,
        base_mode: float = -1.0,
    ) -> list[float]:
        a = np.zeros(dim, dtype=float)
        if right is not None and "right" in idx_map:
            s, e = idx_map["right"]
            a[s:e] = np.asarray(right[: e - s], dtype=float)
        if "right_gripper" in idx_map:
            s, e = idx_map["right_gripper"]
            a[s:e] = gripper
        if base is not None and "base" in idx_map:
            s, e = idx_map["base"]
            a[s:e] = np.asarray(base[: e - s], dtype=float)
        if "torso" in idx_map:
            s, e = idx_map["torso"]
            a[s:e] = torso
        if dim >= 12:
            a[-1] = base_mode
        return np.clip(a, low, high).tolist()

    actions: list[list[float]] = []
    # 1. Hold 5 ticks (arm mode, zero velocity)
    for _ in range(5):
        actions.append(_pack(base_mode=-1.0))
    # 2. Coordinated arm motion (15 ticks: upward + slight forward)
    for _ in range(15):
        actions.append(_pack(right=[0.05, 0.0, 0.25, 0.0, 0.0, 0.0], base_mode=-1.0))
    # 3. Mobile base translation + slight yaw (15 ticks)
    for _ in range(15):
        actions.append(_pack(base=[0.25, 0.0, 0.20], base_mode=1.0))
    # 4. Return to settle hold (10 ticks)
    for _ in range(10):
        actions.append(_pack(base_mode=-1.0))
    return actions


def run_sandbox_phase(
    out_dir: Path,
    *,
    phase: str,
    env_name: str = "Kitchen",
    robots: str = "PandaOmron",
    layout_id: int = 1,
    style_id: int = 1,
    seed: int = 68400001,
) -> dict[str, Any]:
    t0 = time.monotonic()
    validate_non_official_dev_task(env_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    env, camera_names, _ctrl = create_sandbox_env(
        env_name=env_name,
        robots=robots,
        layout_id=layout_id,
        style_id=style_id,
        seed=seed,
    )
    try:
        np.random.seed(seed)
        obs = env.reset()
        meta: dict[str, Any] = {
            "stage": "5E-E4",
            "phase": phase,
            "env_name": env_name,
            "is_official_eval_task": env_name in OFFICIAL_ROBOCASA_TASKS,
            "robots": robots,
            "layout_id": layout_id,
            "style_id": style_id,
            "seed": seed,
            "action_dim": int(env.action_spec[0].shape[0]),
            "cameras": list(camera_names),
        }

        if phase == "native":
            initial_state = _capture_state(env)
            np.save(out_dir / "reset.npy", initial_state)
            # Save initial public RGB-D observations + camera K/T calibration
            views_dir = out_dir / "views"
            views_dir.mkdir(exist_ok=True)
            cam_summary: dict[str, Any] = {}
            for cname in camera_names:
                rgb_key = f"{cname}_image"
                dep_key = f"{cname}_depth"
                rgb = np.asarray(obs[rgb_key], dtype=np.uint8)
                depth = np.asarray(obs[dep_key], dtype=np.float32)
                K, T = _camera_matrices(env.sim, cname, rgb.shape[1], rgb.shape[0])
                Image.fromarray(rgb[::-1]).save(views_dir / f"0000-{cname}.png")
                np.savez_compressed(views_dir / f"0000-{cname}.npz", depth=depth[::-1], K=K, T=T)
                cam_summary[cname] = {
                    "rgb_shape": list(rgb.shape),
                    "depth_shape": list(depth.shape),
                    "depth_finite_frac": float(np.mean(np.isfinite(depth))),
                    "depth_min": float(np.nanmin(depth)),
                    "depth_max": float(np.nanmax(depth)),
                    "cam_pos": T[:3, 3].tolist(),
                }
            meta["camera_calibration"] = cam_summary
            start_pose = _extract_robot_pose(env)
            actions = _build_coordinated_actions(env)
            trace: list[dict[str, Any]] = []
            for step_i, act in enumerate(actions, 1):
                env.step(np.asarray(act, dtype=float))
                pose = _extract_robot_pose(env)
                trace.append({"step": step_i, "action": act, **pose})
            end_pose = _extract_robot_pose(env)
            with (out_dir / "native.jsonl").open("w", encoding="utf-8") as fh:
                for row in trace:
                    fh.write(json.dumps(row) + "\n")

            arm_disp = float(
                np.linalg.norm(
                    np.asarray(end_pose["arm_qpos"]) - np.asarray(start_pose["arm_qpos"])
                )
            )
            base_disp = (
                float(
                    np.linalg.norm(
                        np.asarray(end_pose["base_pos"]) - np.asarray(start_pose["base_pos"])
                    )
                )
                if start_pose["base_pos"] is not None and end_pose["base_pos"] is not None
                else 0.0
            )
            eef_disp = (
                float(
                    np.linalg.norm(
                        np.asarray(end_pose["eef_pos"]) - np.asarray(start_pose["eef_pos"])
                    )
                )
                if start_pose["eef_pos"] is not None and end_pose["eef_pos"] is not None
                else 0.0
            )
            base_yaw_disp = abs(
                float(end_pose.get("base_qpos", {}).get("mobilebase0_joint_mobile_yaw", 0.0))
                - float(start_pose.get("base_qpos", {}).get("mobilebase0_joint_mobile_yaw", 0.0))
            )
            has_mobile_base = bool(start_pose.get("base_qpos"))
            meta.update(
                {
                    "steps": len(actions),
                    "start_pose": start_pose,
                    "end_pose": end_pose,
                    "arm_qpos_displacement_rad": round(arm_disp, 5),
                    "base_displacement_m": round(base_disp, 5),
                    "base_yaw_displacement_rad": round(base_yaw_disp, 5),
                    "eef_displacement_m": round(eef_disp, 5),
                    "passed": bool(
                        len(cam_summary) == len(camera_names)
                        and all(c["depth_finite_frac"] == 1.0 for c in cam_summary.values())
                        and (arm_disp > 1e-3 or eef_disp > 1e-3)
                        and (not has_mobile_base or base_disp > 1e-3 or base_yaw_disp > 1e-3)
                    ),
                    "wall_s": round(time.monotonic() - t0, 3),
                }
            )
            _write_json(out_dir / "native.json", meta)
            return meta

        # Replay phase in fresh process
        initial = np.load(out_dir / "reset.npy")
        _restore_state(env, initial)
        reset_err = float(np.max(np.abs(_capture_state(env) - initial)))
        trace = [
            json.loads(line)
            for line in (out_dir / "native.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        max_q_err = 0.0
        max_eef_err = 0.0
        max_base_err = 0.0
        for row in trace:
            env.step(np.asarray(row["action"], dtype=float))
            pose = _extract_robot_pose(env)
            max_q_err = max(
                max_q_err,
                float(np.max(np.abs(np.asarray(pose["arm_qpos"]) - np.asarray(row["arm_qpos"])))),
            )
            if pose["eef_pos"] is not None and row["eef_pos"] is not None:
                max_eef_err = max(
                    max_eef_err,
                    float(np.linalg.norm(np.asarray(pose["eef_pos"]) - np.asarray(row["eef_pos"]))),
                )
            if pose["base_pos"] is not None and row["base_pos"] is not None:
                max_base_err = max(
                    max_base_err,
                    float(np.linalg.norm(np.asarray(pose["base_pos"]) - np.asarray(row["base_pos"]))),
                )
        native_meta = json.loads((out_dir / "native.json").read_text(encoding="utf-8"))
        meta.update(
            {
                "steps": len(trace),
                "reset_max_error": reset_err,
                "replay_max_arm_qpos_error_rad": max_q_err,
                "replay_max_eef_error_m": max_eef_err,
                "replay_max_base_error_m": max_base_err,
                "passed": bool(
                    native_meta.get("passed")
                    and reset_err <= 1e-6
                    and max_q_err <= 1e-4
                    and max_eef_err <= 1e-3
                    and max_base_err <= 1e-4
                ),
                "wall_s": round(time.monotonic() - t0, 3),
            }
        )
        _write_json(out_dir / "replay.json", meta)
        return meta
    finally:
        env.close()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Stage 5E-E4 RoboCasa365 non-official Kitchen sandbox")
    p.add_argument("name", help="batch name under validation-artifacts/vericap-programs/stage5-e4/")
    p.add_argument("--env", default="Kitchen", help="non-official sandbox env name (default: Kitchen)")
    p.add_argument("--robot", default="PandaOmron")
    p.add_argument("--layout-id", type=int, default=1)
    p.add_argument("--style-id", type=int, default=1)
    p.add_argument("--seed", type=int, default=68400001)
    p.add_argument("--phase", choices=("native", "replay"), default=None)
    args = p.parse_args(argv)

    validate_non_official_dev_task(args.env)
    out_dir = ROOT / args.name
    if args.phase is not None:
        res = run_sandbox_phase(
            out_dir,
            phase=args.phase,
            env_name=args.env,
            robots=args.robot,
            layout_id=args.layout_id,
            style_id=args.style_id,
            seed=args.seed,
        )
        print(json.dumps(res, indent=2))
        return 0 if res["passed"] else 1

    out_dir.mkdir(parents=True, exist_ok=False)
    for phase in ("native", "replay"):
        log = out_dir / f"{phase}.log"
        with log.open("wb") as fh:
            proc = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(Path(__file__).resolve()),
                    args.name,
                    "--env",
                    args.env,
                    "--robot",
                    args.robot,
                    "--layout-id",
                    str(args.layout_id),
                    "--style-id",
                    str(args.style_id),
                    "--seed",
                    str(args.seed),
                    "--phase",
                    phase,
                ],
                env=dict(os.environ, PYTHONPATH=f"src:scripts:{os.environ.get('PYTHONPATH', '')}"),
                stdout=fh,
                stderr=subprocess.STDOUT,
                check=False,
            )
        if proc.returncode != 0:
            print(f"{phase} FAILED rc={proc.returncode} (see {log})", flush=True)
            return proc.returncode
        meta = json.loads((out_dir / f"{phase}.json").read_text(encoding="utf-8"))
        print(f"{phase} passed={meta['passed']} steps={meta['steps']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
