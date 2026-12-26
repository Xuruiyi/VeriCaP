"""Stage 5E-E4 non-official RoboCasa365 Kitchen object manipulation + start-pose reuse + independent replay.

Strictly enforces `validate_non_official_dev_task(env_name)` so none of the 20 official
RoboCasa365 evaluation tasks or their saved states can ever be instantiated or debugged here.
Reuses `.venv-robocasa` and already-installed `fixtures_lw` / `tex` / `objs_lw` assets.

The policy layer receives ONLY:
  - the language instruction ("Put the red block on the target zone") compiled through the
    shared VeriCaP program verifier (`verify_program`),
  - public RGB-D observations + camera intrinsics/extrinsics (`robot0_agentview_left`,
    `robot0_agentview_right`, `robot0_eye_in_hand`), and
  - public proprioception (mobile base pose/yaw, EEF pose, gripper joint aperture).

Zero simulator ground truth (`dev_red_block` / `dev_blue_pad` qpos/contacts) crosses into
the policy. Ground-truth relation change (mobile base motion + grasp + lift + transport +
placement onto target pad + release + retreat + 10-tick stability) is scored strictly by
the evaluator and reproduced identically in a fresh-process independent replay from `reset.npy`.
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
from vericap_robocasa_sandbox import _camera_matrices, _capture_state, _restore_state, _write_json

ROOT = Path(os.environ.get("VERICAP_EVIDENCE_ROOT", "validation-artifacts/vericap-programs")) / "stage5-e4"

# Two distinct non-official starting configurations sharing the EXACT SAME compiled program!
DEV_START_CONFIGS: dict[str, dict[str, Any]] = {
    "start_a": {
        "description": "Mobile base shifted -X along solid counter aisle; red block right of start, blue pad further right",
        "base_init_xy": [1.82, -0.96],
        "base_init_yaw": float(np.pi / 2.0),
        "block_init_xy": [2.06, -0.45],
        "pad_init_xy": [2.30, -0.45],
        "seed": 69400001,
    },
    "start_b": {
        "description": "Changed starting position: mobile base shifted +X along solid counter aisle; object & target swapped/shifted",
        "base_init_xy": [2.56, -0.96],
        "base_init_yaw": float(np.pi / 2.0),
        "block_init_xy": [2.26, -0.44],
        "pad_init_xy": [2.02, -0.44],
        "seed": 69400002,
    },
}

BLOCK_HALF_SIZE = (0.025, 0.025, 0.025)
PAD_HALF_SIZE = (0.072, 0.072, 0.004)
INSTRUCTION = "Put the red block on the target zone"
SHARED_PROGRAM = 'place("red_block", "target_zone")'


def create_dev_kitchen_manip_env(
    *,
    config_name: str,
    assignment=None,
    robots: str = "PandaOmron",
    layout_id: int = 1,
    style_id: int = 1,
    camera_width: int = 256,
    camera_height: int = 256,
    horizon: int = 1200,
):
    """Instantiate strictly non-official DevKitchenCounterManip subclass of Kitchen."""
    env_name = "DevKitchenCounterManip"
    validate_non_official_dev_task(env_name)
    if env_name in OFFICIAL_ROBOCASA_TASKS:
        raise ValueError(f"forbidden official RoboCasa365 evaluation task: {env_name}")
    if config_name not in DEV_START_CONFIGS:
        raise ValueError(f"unknown dev start config: {config_name!r}")

    cfg = {**DEV_START_CONFIGS[config_name], **(assignment or {})}
    import robocasa  # noqa: F401
    from robocasa.environments.kitchen.kitchen import Kitchen
    import robocasa.utils.env_utils as EnvUtils
    from robosuite.controllers import load_composite_controller_config
    from robosuite.models.objects import BoxObject

    class DevKitchenCounterManip(Kitchen):
        """Strictly non-official development kitchen counter transfer scene."""

        def _get_obj_cfgs(self):
            return []

        def _create_objects(self):
            super()._create_objects()
            self.dev_block = BoxObject(
                name="dev_red_block",
                size=list(BLOCK_HALF_SIZE),
                rgba=[0.96, 0.05, 0.05, 1.0],
                density=180,
                friction=[1.5, 0.01, 0.001],
            )
            self.dev_pad = BoxObject(
                name="dev_blue_pad",
                size=list(PAD_HALF_SIZE),
                rgba=[0.06, 0.25, 0.96, 1.0],
                density=30000,
                friction=[1.8, 0.01, 0.001],
            )
            self.objects["dev_red_block"] = self.dev_block
            self.objects["dev_blue_pad"] = self.dev_pad
            self.model.merge_objects([self.dev_block, self.dev_pad])

        def _reset_internal(self):
            super()._reset_internal()
            counter = self.fixtures["counter_main_main_group"]
            counter_top_z = float(counter.pos[2] + 0.5 * counter.size[2])
            self.counter_top_z = counter_top_z

            # Place movable red block and blue target pad on counter surface
            bx, by = cfg["block_init_xy"]
            px, py = cfg["pad_init_xy"]
            self.sim.data.set_joint_qpos(
                self.dev_block.joints[0],
                np.array([bx, by, counter_top_z + BLOCK_HALF_SIZE[2] + 0.001, 1.0, 0.0, 0.0, 0.0]),
            )
            self.sim.data.set_joint_qpos(
                self.dev_pad.joints[0],
                np.array([px, py, counter_top_z + PAD_HALF_SIZE[2] + 0.0005, 1.0, 0.0, 0.0, 0.0]),
            )

            # Set deterministic starting mobile base pose along counter aisle facing +Y
            base_x, base_y = cfg["base_init_xy"]
            EnvUtils.set_robot_to_position(self, np.array([base_x, base_y, 0.0], dtype=float))
            self.init_robot_base_pos = np.array([base_x, base_y, 0.0], dtype=float)
            self.sim.forward()

    controller_config = load_composite_controller_config(robot=robots)
    camera_names = ["robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand"]
    env = DevKitchenCounterManip(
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
        horizon=horizon,
        ignore_done=True,
        seed=cfg["seed"],
    )
    return env, camera_names, cfg


def _depth_to_meters(sim, raw_depth: np.ndarray) -> np.ndarray:
    """Convert MuJoCo normalized [0, 1] depth buffer to metric camera-Z depth in metres."""
    d = np.asarray(raw_depth, dtype=float)
    if d.ndim == 3:
        d = d[:, :, 0]
    extent = float(sim.model.stat.extent)
    near = float(sim.model.vis.map.znear) * extent
    far = float(sim.model.vis.map.zfar) * extent
    denom = np.maximum(1e-9, 1.0 - d * (1.0 - near / far))
    return near / denom


def _project_color_points(
    rgb: np.ndarray,
    depth_m: np.ndarray,
    K: np.ndarray,
    T: np.ndarray,
    color: str,
    *,
    z_min: float = 0.88,
    z_max: float = 1.45,
) -> np.ndarray:
    """Back-project public RGB-D pixels matching `red` or `blue` into world 3D coordinates."""
    r = rgb[:, :, 0].astype(float)
    g = rgb[:, :, 1].astype(float)
    b = rgb[:, :, 2].astype(float)
    if color == "red":
        mask = (r > 130) & (r > g * 2.0 + 30) & (r > b * 2.0 + 30)
    elif color == "blue":
        mask = (b > 130) & (b > r * 2.0 + 30) & (b > g * 1.4 + 20)
    else:
        raise ValueError(f"unsupported color: {color}")
    v, u = np.where(mask & np.isfinite(depth_m) & (depth_m > 0.05) & (depth_m < 3.5))
    if len(u) == 0:
        return np.zeros((0, 3), dtype=float)
    rays = np.stack([u + 0.5, v + 0.5, np.ones(len(u))], axis=1) @ np.linalg.inv(K).T
    pts_cam = rays * depth_m[v, u, None]
    pts_world = pts_cam @ T[:3, :3].T + T[:3, 3]
    valid = (pts_world[:, 2] >= z_min) & (pts_world[:, 2] <= z_max)
    return pts_world[valid]


def _public_locate_objects(obs_dict: dict[str, Any], cameras: dict[str, tuple[np.ndarray, np.ndarray]]) -> dict[str, np.ndarray | None]:
    """Locate red block and blue pad strictly from public multi-view RGB-D."""
    red_pts_all: list[np.ndarray] = []
    blue_pts_all: list[np.ndarray] = []
    for cname, (K, T) in cameras.items():
        rgb = obs_dict[cname]["rgb"]
        dep = obs_dict[cname]["depth_m"]
        rp = _project_color_points(rgb, dep, K, T, "red")
        bp = _project_color_points(rgb, dep, K, T, "blue")
        if len(rp) >= 12:
            red_pts_all.append(rp)
        if len(bp) >= 25:
            blue_pts_all.append(bp)

    red_xyz = None
    if red_pts_all:
        pts = np.concatenate(red_pts_all, axis=0)
        top_z = float(np.quantile(pts[:, 2], 0.90))
        top = pts[pts[:, 2] >= top_z - 0.015]
        if len(top) >= 10:
            xy = np.median(top[:, :2], axis=0)
            red_xyz = np.array([float(xy[0]), float(xy[1]), top_z - BLOCK_HALF_SIZE[2]], dtype=float)

    blue_xyz = None
    if blue_pts_all:
        pts = np.concatenate(blue_pts_all, axis=0)
        top_z = float(np.quantile(pts[:, 2], 0.85))
        xy = np.median(pts[:, :2], axis=0)
        blue_xyz = np.array([float(xy[0]), float(xy[1]), top_z], dtype=float)

    return {"red_block": red_xyz, "blue_pad": blue_xyz}


class PublicKitchenBot:
    """Strictly public mobile-manipulator policy facade (NO ground-truth object state or contacts)."""

    def __init__(self, *, step_fn, observe_fn, proprio_fn, action_split: dict[str, tuple[int, int]], action_spec):
        self._step_fn = step_fn
        self._observe_fn = observe_fn
        self._proprio_fn = proprio_fn
        self._split = action_split
        self._low, self._high = action_spec
        self._dim = int(self._low.shape[0])
        from cap_harness.arm_spec import ArmSpec
        from cap_harness.vericap.programs.capabilities import EmbodimentCapability

        self.steps = 0
        self.limit = 1200
        self.scan_center_x = 2.18
        self.half_height = BLOCK_HALF_SIZE[2]
        self.width_m = 2 * BLOCK_HALF_SIZE[1]
        self.capability = EmbodimentCapability(
            ArmSpec(("dx","dy","dz","rx","ry","rz"), ((-1.,1.),)*6,
                    "osc_pose", "world", .05, (6,)), .05,
            supported_primitives=("cartesian_servo","mobile_base","gripper_binary"),
        )
        self.public_measurements: dict[str, Any] = {}
        self.events: list[dict[str, Any]] = []

    def event(self, name: str, **kw: Any) -> None:
        self.events.append({"event": name, "step": self.steps, **kw})

    def proprio(self) -> dict[str, Any]:
        return self._proprio_fn()

    @property
    def p(self):
        return np.asarray(self.proprio()["eef_pos"])

    @property
    def R(self):
        return np.asarray(self.proprio()["base_rot"])

    locate = staticmethod(_public_locate_objects)

    def observe(self):
        from types import SimpleNamespace
        views, _ = self.views()
        view = next(iter(views.values()))
        return SimpleNamespace(rgb=view["rgb"], depth=view["depth_m"])

    def views(self) -> tuple[dict[str, Any], dict[str, tuple[np.ndarray, np.ndarray]]]:
        return self._observe_fn()

    def pack(
        self,
        *,
        right: list[float] | np.ndarray | None = None,
        gripper: float = -1.0,
        base: list[float] | np.ndarray | None = None,
        torso: float = 0.0,
        base_mode: float = -1.0,
    ) -> np.ndarray:
        a = np.zeros(self._dim, dtype=float)
        if right is not None and "right" in self._split:
            s, e = self._split["right"]
            a[s:e] = np.asarray(right[: e - s], dtype=float)
        if "right_gripper" in self._split:
            s, e = self._split["right_gripper"]
            a[s:e] = float(gripper)
        if base is not None and "base" in self._split:
            s, e = self._split["base"]
            a[s:e] = np.asarray(base[: e - s], dtype=float)
        if "torso" in self._split:
            s, e = self._split["torso"]
            a[s:e] = float(torso)
        if self._dim >= 12:
            a[-1] = float(base_mode)
        return np.clip(a, self._low, self._high)

    def step(self, action: np.ndarray) -> None:
        if self.steps >= self.limit:
            raise RuntimeError("kitchen budget exhausted")
        self._step_fn(action)
        self.steps += 1

    def hold(self, *, gripper: float = -1.0, ticks: int = 10) -> None:
        a = self.pack(gripper=gripper, base_mode=-1.0)
        for _ in range(ticks):
            self.step(a)

    def drive_base_to(self, target_xy: np.ndarray, *, gripper: float = -1.0, tol: float = 0.025, max_ticks: int = 120) -> bool:
        """Closed-loop mobile base control using strictly public base proprioception."""
        tgt = np.asarray(target_xy, dtype=float)
        for _ in range(max_ticks):
            pr = self.proprio()
            bpos = np.asarray(pr["base_pos"][:2], dtype=float)
            bmat = np.asarray(pr["base_rot"], dtype=float)
            err_w = tgt - bpos
            if float(np.linalg.norm(err_w)) <= tol:
                return True
            # Transform world XY error into robot base frame (+X forward, +Y left)
            err_b = bmat[:2, :2].T @ err_w
            vx = float(np.clip(err_b[0] * 3.5, -0.55, 0.55))
            vy = float(np.clip(err_b[1] * 3.5, -0.55, 0.55))
            self.step(self.pack(base=[vx, vy, 0.0], gripper=gripper, base_mode=1.0))
        pr = self.proprio()
        return float(np.linalg.norm(tgt - np.asarray(pr["base_pos"][:2], dtype=float))) <= tol * 1.5

    def drive(self, xyz, grip, *, stage):
        tol, limit = {
            "approach_open": (0.015, 110),
            "descend_open": (0.010, 90),
            "lift_carry": (0.015, 90),
            "transit_above": (0.015, 100),
            "lower_place": (0.010, 90),
            "retreat_clear": (0.018, 90),
        }[stage]
        return self.move_eef_to(xyz, gripper=1.0 - 2.0 * grip, tol=tol, max_ticks=limit)

    def move_eef_to(
        self,
        target_xyz: np.ndarray,
        *,
        gripper: float = -1.0,
        tol: float = 0.012,
        max_ticks: int = 90,
    ) -> bool:
        """Closed-loop OSC_POSE arm motion using strictly public EEF and base-frame proprioception."""
        tgt = np.asarray(target_xyz, dtype=float)
        for _ in range(max_ticks):
            pr = self.proprio()
            eef = np.asarray(pr["eef_pos"], dtype=float)
            bmat = np.asarray(pr["base_rot"], dtype=float)
            err_w = tgt - eef
            if float(np.linalg.norm(err_w)) <= tol:
                return True
            err_b = bmat.T @ err_w
            cmd = np.clip(err_b * 10.0, -0.60, 0.60)
            self.step(self.pack(right=[cmd[0], cmd[1], cmd[2], 0.0, 0.0, 0.0], gripper=gripper, base_mode=-1.0))
        pr = self.proprio()
        return float(np.linalg.norm(tgt - np.asarray(pr["eef_pos"], dtype=float))) <= tol * 1.8


def run_shared_kitchen_program(bot: PublicKitchenBot) -> bool:
    from cap_harness.vericap.programs.solver_v5 import solve_v5

    def fixed_program(request, frame):
        return SHARED_PROGRAM, {"author_mode":"rule","delivery_channel":"rule"}

    return solve_v5(bot, INSTRUCTION, fixed_program, capability=bot.capability, allow_model_recovery=False)


def _extract_gt_state(env) -> dict[str, Any]:
    """Evaluator-only simulator truth extraction (NEVER passed to policy!)."""
    sim = env.sim
    robot = env.robots[0]
    bpos = np.asarray(sim.data.get_body_xpos("mobilebase0_base"), dtype=float)
    eef = np.asarray(sim.data.site_xpos[robot.eef_site_id["right"]], dtype=float)
    qpos = np.asarray(sim.data.qpos[robot._ref_joint_pos_indexes], dtype=float)
    g_qpos = np.asarray(sim.data.qpos[robot._ref_gripper_joint_pos_indexes["right"]], dtype=float)

    block_pos = np.asarray(sim.data.get_joint_qpos(env.dev_block.joints[0])[:3], dtype=float)
    block_vel = np.asarray(sim.data.get_joint_qvel(env.dev_block.joints[0])[:3], dtype=float)
    pad_pos = np.asarray(sim.data.get_joint_qpos(env.dev_pad.joints[0])[:3], dtype=float)

    # Check MuJoCo contacts: block<->pad support & gripper<->block release
    block_geoms = {sim.model.geom_name2id(g) for g in env.dev_block.contact_geoms}
    pad_geoms = {sim.model.geom_name2id(g) for g in env.dev_pad.contact_geoms}
    grip_geoms = {
        i
        for i, n in enumerate(sim.model.geom_names)
        if n and ("gripper0" in n or "finger" in n)
    }
    block_on_pad_contact = False
    gripper_touching_block = False
    for ci in range(int(sim.data.ncon)):
        c = sim.data.contact[ci]
        g1, g2 = int(c.geom1), int(c.geom2)
        if (g1 in block_geoms and g2 in pad_geoms) or (g2 in block_geoms and g1 in pad_geoms):
            block_on_pad_contact = True
        if (g1 in block_geoms and g2 in grip_geoms) or (g2 in block_geoms and g1 in grip_geoms):
            gripper_touching_block = True

    return {
        "base_pos": bpos.tolist(),
        "eef_pos": eef.tolist(),
        "arm_qpos": qpos.tolist(),
        "gripper_width": float(np.sum(np.abs(g_qpos))),
        "block_pos": block_pos.tolist(),
        "block_speed_m_s": float(np.linalg.norm(block_vel)),
        "pad_pos": pad_pos.tolist(),
        "block_on_pad_contact": block_on_pad_contact,
        "gripper_touching_block": gripper_touching_block,
    }


def _evaluate_trace(trace: list[dict[str, Any]], start_gt: dict[str, Any], counter_top_z: float) -> dict[str, Any]:
    """Evaluator-only independent physical scoring across full trajectory + final 10 settlement ticks."""
    if len(trace) < 15:
        return {"passed": False, "reason": "trajectory_too_short"}
    end_gt = trace[-1]
    base_start = np.asarray(start_gt["base_pos"][:2], dtype=float)
    base_positions = np.asarray([r["base_pos"][:2] for r in trace], dtype=float)
    base_max_disp = float(np.max(np.linalg.norm(base_positions - base_start, axis=1)))
    base_path_len = float(np.sum(np.linalg.norm(np.diff(base_positions, axis=0), axis=1)))

    start_xy_to_pad = float(
        np.linalg.norm(np.asarray(start_gt["block_pos"][:2]) - np.asarray(start_gt["pad_pos"][:2]))
    )
    end_xy_to_pad = float(
        np.linalg.norm(np.asarray(end_gt["block_pos"][:2]) - np.asarray(end_gt["pad_pos"][:2]))
    )
    max_block_z = float(max(r["block_pos"][2] for r in trace))
    lifted_off_counter = bool(max_block_z >= counter_top_z + BLOCK_HALF_SIZE[2] + 0.05)

    # Settlement window (last 10 ticks): supported on pad, released, retreated, stable
    settle = trace[-10:]
    pad_top_z = float(end_gt["pad_pos"][2] + PAD_HALF_SIZE[2])
    expected_block_z = pad_top_z + BLOCK_HALF_SIZE[2]
    settle_on_pad = all(
        float(np.linalg.norm(np.asarray(r["block_pos"][:2]) - np.asarray(r["pad_pos"][:2]))) <= 0.058
        and abs(float(r["block_pos"][2]) - expected_block_z) <= 0.015
        and bool(r["block_on_pad_contact"])
        for r in settle
    )
    settle_released = all(not bool(r["gripper_touching_block"]) for r in settle)
    settle_max_speed = float(max(r["block_speed_m_s"] for r in settle))
    settle_stable = bool(settle_max_speed <= 0.025)
    retreat_clearance_m = float(end_gt["eef_pos"][2] - (end_gt["block_pos"][2] + BLOCK_HALF_SIZE[2]))
    retreated = bool(retreat_clearance_m >= 0.07)
    mobile_base_moved = bool(base_max_disp >= 0.08)
    relation_changed = bool(start_xy_to_pad >= 0.12 and end_xy_to_pad <= 0.058 and settle_on_pad)

    passed = bool(
        mobile_base_moved
        and lifted_off_counter
        and relation_changed
        and settle_released
        and retreated
        and settle_stable
    )
    return {
        "mobile_base_moved": mobile_base_moved,
        "base_max_disp_m": round(base_max_disp, 5),
        "base_path_len_m": round(base_path_len, 5),
        "lifted_off_counter": lifted_off_counter,
        "max_block_z_m": round(max_block_z, 5),
        "counter_top_z_m": round(counter_top_z, 5),
        "start_xy_to_pad_m": round(start_xy_to_pad, 5),
        "end_xy_to_pad_m": round(end_xy_to_pad, 5),
        "relation_changed": relation_changed,
        "settle_on_pad_all_10_ticks": settle_on_pad,
        "settle_released_all_10_ticks": settle_released,
        "retreat_clearance_m": round(retreat_clearance_m, 5),
        "retreated": retreated,
        "settle_max_speed_m_s": round(settle_max_speed, 5),
        "settle_stable": settle_stable,
        "passed": passed,
    }


def run_manip_phase(out_dir: Path, *, config_name: str, phase: str) -> dict[str, Any]:
    from cap_harness.external.platform_replay import audit_lane

    with audit_lane(out_dir) as enhanced:
        return _run_manip_phase(out_dir, config_name=config_name, phase=phase, enhanced=enhanced)


def _run_manip_phase(out_dir: Path, *, config_name: str, phase: str, enhanced: bool) -> dict[str, Any]:
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    from vericap_platform_design import assignment, check_xyz

    params = assignment(out_dir, config_name, phase == "replay")
    env, camera_names, cfg = create_dev_kitchen_manip_env(config_name=config_name, assignment=params)
    audit = None
    try:
        np.random.seed(cfg["seed"])
        obs = env.reset()
        if params:
            actual = _extract_gt_state(env)
            for item in ("base", "block", "pad"):
                check_xyz(actual[item + "_pos"][:2], params[item + "_init_xy"])
        plan_file = out_dir.parent / "plan.json"
        plan_snap = (
            json.loads(plan_file.read_text(encoding="utf-8")).get("snapshot_sha256")
            if plan_file.is_file()
            else None
        )
        meta: dict[str, Any] = {
            "stage": "5E-E4-manipulation",
            "phase": phase,
            "snapshot_sha256": plan_snap,
            "env_name": "DevKitchenCounterManip",
            "is_official_eval_task": False,
            "config_name": config_name,
            "assignment": params,
            "description": cfg["description"],
            "seed": cfg["seed"],
            "instruction": INSTRUCTION,
            "shared_program": SHARED_PROGRAM,
            "policy_ground_truth_access": False,
            "cameras": list(camera_names),
        }

        if enhanced:
            from cap_harness.external.platform_replay import PlatformReplayAudit

            audit = PlatformReplayAudit(out_dir, config_name, params, plan_snap, env, replay=phase == "replay")
        if phase == "native":
            initial_state = _capture_state(env)
            np.save(out_dir / "reset.npy", initial_state)
            if audit is not None:
                audit.initialize(initial_state)
            start_gt = _extract_gt_state(env)
            views_dir = out_dir / "views"
            views_dir.mkdir(exist_ok=True)

            latest_obs = {"obs": obs}
            trace: list[dict[str, Any]] = []

            def _save_views(tag: str, cur_obs: dict[str, Any]) -> None:
                for cname in camera_names:
                    rgb = np.asarray(cur_obs[f"{cname}_image"], dtype=np.uint8)[::-1]
                    Image.fromarray(rgb).save(views_dir / f"{tag}-{cname}.png")

            _save_views("0000_init", obs)

            def _observe_public():
                cur = latest_obs["obs"]
                out_obs: dict[str, Any] = {}
                cams: dict[str, tuple[np.ndarray, np.ndarray]] = {}
                for cname in camera_names:
                    rgb = np.asarray(cur[f"{cname}_image"], dtype=np.uint8)[::-1]
                    dep = _depth_to_meters(env.sim, cur[f"{cname}_depth"])[::-1]
                    K, T = _camera_matrices(env.sim, cname, rgb.shape[1], rgb.shape[0])
                    out_obs[cname] = {"rgb": rgb, "depth_m": dep}
                    cams[cname] = (K, T)
                return out_obs, cams

            def _proprio_public():
                sim = env.sim
                robot = env.robots[0]
                bpos = np.asarray(sim.data.get_body_xpos("mobilebase0_base"), dtype=float)
                bmat = np.asarray(sim.data.get_body_xmat("mobilebase0_base"), dtype=float).reshape(3, 3)
                eef = np.asarray(sim.data.site_xpos[robot.eef_site_id["right"]], dtype=float)
                g_qpos = np.asarray(sim.data.qpos[robot._ref_gripper_joint_pos_indexes["right"]], dtype=float)
                return {
                    "base_pos": bpos,
                    "base_rot": bmat,
                    "eef_pos": eef,
                    "gripper_width": float(np.sum(np.abs(g_qpos))),
                }

            def _step_env(action: np.ndarray) -> None:
                o, _r, _d, _i = env.step(action) if audit is None else audit.step(env.step, action)
                latest_obs["obs"] = o
                gt = _extract_gt_state(env)
                trace.append({"step": len(trace) + 1, "action": action.tolist(), **gt})

            ctrl = env.robots[0].composite_controller
            bot = PublicKitchenBot(
                step_fn=_step_env,
                observe_fn=_observe_public,
                proprio_fn=_proprio_public,
                action_split=dict(ctrl._action_split_indexes),
                action_spec=env.action_spec,
            )
            policy_ok = run_shared_kitchen_program(bot)
            _save_views("final", latest_obs["obs"])
            verdict = _evaluate_trace(trace, start_gt, env.counter_top_z)
            if audit is not None:
                meta["strategy_end"] = trace[-1] if trace else start_gt
                audit.settle(_step_env)

            with (out_dir / "native.jsonl").open("x" if enhanced else "w", encoding="utf-8") as fh:
                for row in trace:
                    fh.write(json.dumps(row) + "\n")
            with (out_dir / "events.jsonl").open("w", encoding="utf-8") as fh:
                for ev in bot.events:
                    fh.write(json.dumps(ev,default=lambda v:v.tolist()) + "\n")

            meta.update(
                {
                    "steps": len(trace),
                    "pid": os.getpid(),
                    "policy_reported_ok": bool(policy_ok),
                    "start_gt": start_gt,
                    "end_gt": trace[-1] if trace else start_gt,
                    "public_measurements": bot.public_measurements,
                    "evaluation": verdict,
                    "passed": bool(verdict["passed"]),
                    "wall_s": round(time.monotonic() - t0, 3),
                }
            )
            if audit is not None:
                audit.finish(meta)
            _write_json(out_dir / "native.json", meta)
            return meta

        # Independent fresh-process replay phase
        initial = np.load(out_dir / "reset.npy", allow_pickle=False)
        if audit is not None:
            audit.initialize(initial)
        else:
            _restore_state(env, initial)
        reset_err = float(np.max(np.abs(_capture_state(env) - initial)))
        start_gt = _extract_gt_state(env)
        native_trace = [
            json.loads(ln)
            for ln in (out_dir / "native.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        replay_trace: list[dict[str, Any]] = []
        max_block_err = 0.0
        max_base_err = 0.0
        max_eef_err = 0.0
        strategy_drift = None
        for row in native_trace:
            action = np.asarray(row["action"], dtype=float)
            if audit is not None:
                audit.step(env.step, action)
            else:
                env.step(action)
            gt = _extract_gt_state(env)
            replay_trace.append({"step": row["step"], "action": row["action"], **gt})
            max_block_err = max(
                max_block_err,
                float(np.linalg.norm(np.asarray(gt["block_pos"]) - np.asarray(row["block_pos"]))),
            )
            max_base_err = max(
                max_base_err,
                float(np.linalg.norm(np.asarray(gt["base_pos"]) - np.asarray(row["base_pos"]))),
            )
            max_eef_err = max(
                max_eef_err,
                float(np.linalg.norm(np.asarray(gt["eef_pos"]) - np.asarray(row["eef_pos"]))),
            )
            if audit is not None and len(replay_trace) == audit.stop:
                strategy_drift = (max_block_err, max_base_err, max_eef_err)
        with (out_dir/"replay.jsonl").open("x") as stream:
            for entry in replay_trace:
                stream.write(json.dumps(entry)+"\n")
        prior = replay_trace if audit is None else replay_trace[:audit.stop]
        verdict = _evaluate_trace(prior, start_gt, env.counter_top_z)
        native_meta = json.loads((out_dir / "native.json").read_text(encoding="utf-8"))
        replay_pid = os.getpid()
        pid_isolated = replay_pid != native_meta.get("pid") if "pid" in native_meta else None
        block_err, base_err, eef_err = strategy_drift or (max_block_err, max_base_err, max_eef_err)
        passed = bool(
            native_meta.get("passed")
            and verdict["passed"]
            and reset_err <= 1e-6
            and block_err <= 1e-3
            and base_err <= 1e-4
            and eef_err <= 1e-3
            and pid_isolated is True
        )
        meta.update(
            {
                "steps": len(replay_trace),
                "pid": replay_pid,
                "pid_isolated": pid_isolated,
                "reset_max_error": reset_err,
                "replay_max_block_error_m": max_block_err,
                "replay_max_base_error_m": max_base_err,
                "replay_max_eef_error_m": max_eef_err,
                "evaluation": verdict,
                "passed": passed,
                "wall_s": round(time.monotonic() - t0, 3),
            }
        )
        if audit is not None:
            meta["strategy_end"] = prior[-1] if prior else start_gt
            meta["legacy_drift_m"] = dict(block=block_err, base=base_err, eef=eef_err)
            audit.finish(meta)
            meta["passed"] = bool(meta["passed"] and max_block_err <= 1e-3
                                  and max_base_err <= 1e-4 and max_eef_err <= 1e-3)
        _write_json(out_dir / "replay.json", meta)
        return meta
    finally:
        if audit is not None:
            audit.close()
        env.close()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Stage 5E-E4 non-official RoboCasa365 kitchen object manipulation")
    p.add_argument("name", help="batch name under validation-artifacts/vericap-programs/stage5-e4/")
    p.add_argument(
        "--configs",
        nargs="+",
        choices=list(DEV_START_CONFIGS),
        default=["start_a", "start_b"],
    )
    p.add_argument("--config", choices=list(DEV_START_CONFIGS), default=None)
    p.add_argument("--phase", choices=("native", "replay"), default=None)
    args = p.parse_args(argv)

    out_root = ROOT / args.name
    if args.phase is not None:
        assert args.config is not None
        res = run_manip_phase(out_root / args.config, config_name=args.config, phase=args.phase)
        print(json.dumps(res, indent=2))
        return 0 if args.phase == "native" or res["passed"] or res.get("platform_audit") else 1

    from vericap_program_pilot import snapshot

    from cap_harness.vericap.programs.recovery_audit import compute_snapshot_digest

    out_root.mkdir(parents=True, exist_ok=False)
    snapshot(out_root)
    code = out_root.resolve()/"code"
    _write_json(
        out_root / "plan.json",
        {
            "version": args.name,
            "snapshot_sha256": compute_snapshot_digest(code),
            "stage": "5E-E4-manipulation",
            "env_name": "DevKitchenCounterManip",
            "is_official_eval_task": False,
            "instruction": INSTRUCTION,
            "shared_program": SHARED_PROGRAM,
            "configs": {k: DEV_START_CONFIGS[k] for k in args.configs},
            "policy_ground_truth_access": False,
            "replay": "fresh process per config; exact reset.npy and issued controls",
        },
    )
    results: dict[str, Any] = {}
    failed = 0
    for cname in args.configs:
        cdir = out_root / cname
        cdir.mkdir()
        for phase in ("native", "replay"):
            log = cdir / f"{phase}.log"
            with log.open("wb") as fh:
                proc = subprocess.run(
                    [
                        sys.executable,
                        "-B",
                        str(code/"scripts"/Path(__file__).name),
                        args.name,
                        "--config",
                        cname,
                        "--phase",
                        phase,
                    ],
                    env=dict(os.environ, PYTHONPATH=f"{code}/src:{code}/scripts"),
                    stdout=fh,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
            if proc.returncode != 0:
                print(f"{cname} {phase} FAILED rc={proc.returncode} (see {log})", flush=True)
                failed += 1
                break
            data = json.loads((cdir / f"{phase}.json").read_text(encoding="utf-8"))
            ev = data.get("evaluation", {})
            print(
                f"{cname} {phase} passed={data['passed']} steps={data['steps']} "
                f"base_disp={ev.get('base_max_disp_m')} end_xy_err={ev.get('end_xy_to_pad_m')} "
                f"on_pad={ev.get('settle_on_pad_all_10_ticks')}",
                flush=True,
            )
            results[f"{cname}:{phase}"] = data
            if not data["passed"]:
                failed += 1
    _write_json(out_root / "summary.json", {"passed": failed == 0, "results": results})
    return int(failed > 0)


if __name__ == "__main__":
    raise SystemExit(main())
