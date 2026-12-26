"""Stage 5E-E3 cross-engine, cross-embodiment pick-place, and real dual-arm handover verification.

Runs the SAME upper-level `pick_place_plan` across:
- Robosuite MuJoCo: Panda, IIWA, UR5e
- ManiSkill 3 SAPIEN/PhysX: Panda
And runs a real physical dual-arm handover on Robosuite dual Panda (both rejecting
unsupported handoff and completing receive -> overlap -> giver release -> retreat -> hold).
Every run saves `reset.npy`, `native.jsonl`, and verifies in a fresh independent replay process.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from cap_harness.arm_spec import ArmSpec
from cap_harness.contracts import ArmCommand, Pose, RobotAction, RobotState
from cap_harness.robosuite.codec import RobosuiteActionCodec, arm_spec, gripper_offsets, opening
from cap_harness.vericap.programs.calibration import Possession, locate, pick_place_plan

ROOT = Path("validation-artifacts/vericap-programs/stage5-e3")
CUBE = np.array([0.0, -0.14, 0.025])
TARGET = np.array([0.0, -0.02, 0.025])
BAR_CENTER = np.array([0.0, -0.10, 0.022])
HANDOVER_POS = np.array([0.0, 0.0, 0.21])

LIMITS = dict(
    reset=1e-6,
    replay_m=0.002,
    projection_m=0.010,
    tcp_m=0.012,
    hold_m=0.008,
    lift_min_m=0.055,
    target_radius_m=0.035,
    joint_rad=0.008,
    settle_ticks=10,
)


def write(file: Path, data):
    with file.open("x") as f:
        json.dump(data, f, default=lambda v: v.tolist(), indent=2, allow_nan=False)


class MuJoCoBench:
    """Self-built non-evaluation MuJoCo scene for single-arm pick-place or dual-arm handover."""

    def __init__(self, kind: str, *, start=None, visual_target=None):
        import mujoco
        from robosuite.controllers import load_controller_config
        from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
        from robosuite.models.arenas import TableArena
        from robosuite.models.objects import BoxObject
        from robosuite.models.tasks import ManipulationTask

        dual = kind == "dual_handover"
        start_pos = (BAR_CENTER if dual else CUBE) if start is None else np.asarray(start, float)
        # Bar is long along X (170 mm) and narrow along Y (40 mm) so opposing arms at -X/+X
        # naturally grasp opposite ends without wrist rotation or inter-arm collision.
        half_size = [0.085, 0.020, 0.022] if dual else [0.025, 0.025, 0.025]

        class Bench(ManipulationEnv):
            def _load_model(self):
                super()._load_model()
                arena = TableArena()
                if visual_target is None:
                    arena.set_camera(camera_name="bench", pos=[0, -0.14, 1.58], quat=[1, 0, 0, 0])
                else:
                    arena.set_camera(camera_name="bench", pos=[.016, -.178, 1.56], quat=[1, 0, 0, 0],
                                     camera_attribs={"fovy": "49"})
                if visual_target is not None:
                    from xml.etree.ElementTree import SubElement

                    SubElement(
                        arena.worldbody, "geom", name="transfer_marker", type="box",
                        pos=f"{visual_target[0]} {visual_target[1]} 0.802",
                        size="0.048 0.048 0.002", group="1", rgba="0.05 0.25 0.96 1",
                        contype="0", conaffinity="0",
                    )
                self.block = BoxObject(
                    name="probe",
                    size=half_size,
                    rgba=[1.0, 0.025, 0.025, 1.0],
                    density=180,
                )
                for i, robot in enumerate(self.robots):
                    if dual:
                        robot.robot_model.set_base_xpos([0.52, 0.0, 0.0] if i else [-0.52, 0.0, 0.0])
                        if i:
                            robot.robot_model.set_base_ori([0.0, 0.0, np.pi])
                    else:
                        robot.robot_model.set_base_xpos([-0.50, 0.0, 0.0])
                self.model = ManipulationTask(
                    arena, [r.robot_model for r in self.robots], [self.block]
                )

            def _reset_internal(self):
                super()._reset_internal()
                self.sim.data.set_joint_qpos(
                    self.block.joints[0],
                    np.r_[start_pos + [0.0, 0.0, 0.8], 1.0, 0.0, 0.0, 0.0],
                )

            def reward(self, action=None):
                return 0.0

            def _check_success(self):
                return False

        np.random.seed(53)
        robots = ["Panda", "Panda"] if dual else [kind]
        self.dual = dual
        self.kind = kind
        self.half_height = half_size[2]
        self.env = Bench(
            robots,
            controller_configs=load_controller_config(default_controller="JOINT_POSITION"),
            gripper_types="PandaGripper",
            initialization_noise=None,
            use_camera_obs=False,
            has_offscreen_renderer=True,
            hard_reset=False,
            horizon=3000,
            control_freq=20,
        )
        self.env.reset()
        self.sim = self.env.sim
        self.specs = [arm_spec(r, 0.05, "table") for r in self.env.robots]
        self.offsets = gripper_offsets(self.env.robots)
        self.names = ("primary", "secondary")[: len(self.specs)]
        self.codec = RobosuiteActionCodec(
            self.names,
            arm_action_dimensions=[s.width for s in self.specs],
            action_spec=self.env.action_spec,
        )
        self.origin = np.array([0.0, 0.0, 0.8])
        self.mj = mujoco
        self.m, self.d = self.sim.model._model, self.sim.data._data
        self.fields = mujoco.mjtState.mjSTATE_INTEGRATION

    def state(self):
        buf = np.empty(self.mj.mj_stateSize(self.m, self.fields))
        self.mj.mj_getState(self.m, self.d, buf, self.fields)
        return buf

    def restore(self, x):
        self.mj.mj_setState(self.m, self.d, x, self.fields)
        self.sim.forward()

    def joints(self, i=0):
        return self.d.qpos[self.env.robots[i]._ref_joint_pos_indexes].copy()

    def tcp(self, i=0):
        site = self.env.robots[i].gripper.important_sites["grip_site"]
        return self.sim.data.get_site_xpos(site).copy() - self.origin

    def block(self):
        return self.sim.data.get_body_xpos(self.env.block.root_body).copy() - self.origin

    def aperture(self, i=0):
        robot = self.env.robots[i]
        return opening(robot, self.d.qpos[robot._ref_gripper_joint_pos_indexes])

    def observe(self, camera="bench"):
        from cap_harness.robosuite.adapter import _metric_depth

        sim = self.sim
        rgb, depth = sim.render(320, 320, camera_name=camera, depth=True)
        T = np.eye(4)
        T[:3, :3] = sim.data.get_camera_xmat(camera).reshape(3, 3) @ np.diag([1, -1, -1])
        T[:3, 3] = sim.data.get_camera_xpos(camera) - self.origin
        f = 160 / np.tan(np.deg2rad(sim.model.cam_fovy[sim.model.camera_name2id(camera)]) / 2)
        return (
            rgb[::-1],
            _metric_depth(sim, depth[::-1]),
            np.array([[f, 0, 160], [0, f, 160], [0, 0, 1]]),
            T,
        )

    def goal(self, xyz, i=0, *, yaw_axis=None):
        """Differential IK keeping tool Z downward; optional yaw_axis aligns gripper opening."""
        data = self.sim.data
        robot = self.env.robots[i]
        site = robot.gripper.important_sites["grip_site"]
        idx = robot._ref_joint_vel_indexes
        jp = data.get_site_jacp(site).reshape(3, -1)[:, idx]
        jr = data.get_site_jacr(site).reshape(3, -1)[:, idx]
        R = data.get_site_xmat(site).reshape(3, 3)
        z = R[:, 2]
        if yaw_axis is not None:
            # Align gripper finger closing axis (tool Y) with requested horizontal axis (e.g. X for Y-long bar)
            y = R[:, 1]
            axis = np.asarray(yaw_axis, dtype=float)
            axis = axis / np.linalg.norm(axis)
            if float(y @ axis) < 0:
                axis = -axis
            ori_err = 0.25 * (np.cross(z, [0.0, 0.0, -1.0]) + np.cross(y, axis))
            J = np.vstack([jp, 0.25 * jr])
            error = np.r_[xyz - self.tcp(i), ori_err]
            damp = 0.0002 * np.eye(6)
        else:
            J = np.vstack([jp, 0.18 * jr[:2]])
            error = np.r_[xyz - self.tcp(i), 0.18 * np.cross(z, [0.0, 0.0, -1.0])[:2]]
            damp = 0.0001 * np.eye(5)
        dq = J.T @ np.linalg.solve(J @ J.T + damp, error)
        q = self.joints(i)
        bounds = np.array(self.specs[i].limits)
        return np.clip(
            q + dq * min(1.0, 0.05 / max(1e-8, float(np.max(abs(dq))))),
            bounds[:, 0] + 0.01,
            bounds[:, 1] - 0.01,
        )

    def encode(self, q0, grip0, q1=None, grip1=1.0):
        specs = dict(zip(self.names, self.specs, strict=True))
        qs = {n: r._joint_positions for n, r in zip(self.names, self.env.robots, strict=True)}
        state = RobotState(
            qs,
            {n: np.zeros_like(v) for n, v in qs.items()},
            {n: Pose(self.tcp(i), [1.0, 0.0, 0.0, 0.0], "table") for i, n in enumerate(qs)},
            dict.fromkeys(qs, 1.0),
            "table",
            arm_specs=specs,
        )
        cmds = {"primary": ArmCommand("joint_position", q0, grip0, arm_spec=self.specs[0])}
        if self.dual:
            q_sec = self.joints(1) if q1 is None else q1
            cmds["secondary"] = ArmCommand("joint_position", q_sec, grip1, arm_spec=self.specs[1])
        return self.codec.encode(RobotAction(cmds), state)

    def step(self, action):
        self.env.step(action)

    def grasp(self, i=0) -> bool:
        return bool(self.env._check_grasp(self.env.robots[i].gripper, self.env.block))


class PhysXBench:
    """Self-built non-evaluation ManiSkill 3 (SAPIEN/CPU PhysX) pick-place scene."""

    def __init__(self, *, half_size=.025, start=None, visual_target=None):
        start_pos = CUBE if start is None else np.asarray(start, float)
        from mani_skill.agents.controllers.utils.kinematics import Kinematics
        from mani_skill.envs.tasks.empty_env import EmptyEnv
        from mani_skill.sensors.camera import CameraConfig
        from mani_skill.utils import sapien_utils
        from mani_skill.utils.building import actors
        import sapien
        import torch

        class Bench(EmptyEnv):
            @property
            def _default_sensor_configs(self):
                if visual_target is not None:
                    xy = [.516, -.118]
                    pose = sapien_utils.look_at([*xy, .78], [*xy, 0.], up=[0., 1., 0.])
                    return [CameraConfig("bench", pose, 320, 320, np.deg2rad(49.), .01, 5.)]
                pose = sapien_utils.look_at(
                    [0.5, -0.14, 0.78], [0.50, -0.14, 0.0], up=[0.0, 1.0, 0.0]
                )
                return [CameraConfig("bench", pose, 320, 320, np.pi / 4, 0.01, 5.0)]

            def _load_scene(self, options):
                super()._load_scene(options)
                self.probe = actors.build_cube(
                    self.scene,
                    half_size,
                    [1.0, 0.025, 0.025, 1.0],
                    "probe",
                    initial_pose=sapien.Pose(start_pos + [0.5, 0.0, half_size - start_pos[2]]),
                )
                if visual_target is not None:
                    self.transfer_marker = actors.build_box(
                        self.scene, [.048, .048, .002], [.05, .22, .97, 1.],
                        "transfer_marker", body_type="static", add_collision=False,
                        initial_pose=sapien.Pose([visual_target[0] + .5, visual_target[1], .002]),
                    )

            def _initialize_episode(self, env_idx, options):
                self.agent.reset(self.agent.keyframes["rest"].qpos)

        self.dual = False
        self.kind = "PhysX"
        self.half_height = half_size
        self.env = Bench(
            obs_mode="rgbd",
            sim_backend="physx_cpu",
            render_backend="sapien_cuda",
            control_mode="pd_joint_pos",
        )
        self.obs, _ = self.env.reset(seed=53)
        self.agent = self.env.agent
        self.origin = np.array([0.5, 0.0, 0.0])
        self.ik = Kinematics(
            self.agent.urdf_path, self.agent.ee_link_name, self.agent.robot, torch.arange(7)
        )
        self.specs = [
            ArmSpec(
                tuple(self.agent.arm_joint_names),
                tuple(map(tuple, self.agent.robot.get_qlimits()[0, :7].tolist())),
                "panda_hand_tcp",
                "table",
                1 / self.env.control_freq,
                (7,),
                1.0,
                -1.0,
                "absolute_joint_position",
            )
        ]
        self.offsets = [7]

    def state(self):
        return self.env.get_state().numpy().copy()

    def restore(self, x):
        import torch

        self.env.set_state(torch.from_numpy(x.copy()))

    def tcp(self, i=0):
        return self.agent.tcp.pose.p[0].numpy() - self.origin

    def joints(self, i=0):
        return self.agent.robot.get_qpos()[0, :7].numpy().copy()

    def block(self):
        return self.env.probe.pose.p[0].numpy() - self.origin

    def aperture(self, i=0):
        return float(self.agent.robot.get_qpos()[0, 7].item() / 0.04)

    def observe(self):
        c = self.obs["sensor_data"]["bench"]
        p = self.obs["sensor_param"]["bench"]
        T = np.linalg.inv(np.vstack([p["extrinsic_cv"][0].cpu().numpy()[:3], [0.0, 0.0, 0.0, 1.0]]))
        T[:3, 3] -= self.origin
        return (
            c["rgb"][0].cpu().numpy(),
            c["depth"][0, :, :, 0].cpu().numpy() * 0.001,
            p["intrinsic_cv"][0].cpu().numpy(),
            T,
        )

    def goal(self, xyz, i=0, *, yaw_axis=None):
        import sapien

        q = self.agent.robot.get_qpos()[0].numpy()
        cur = self.tcp(0)
        delta = np.asarray(xyz, dtype=float) - cur
        dist = float(np.linalg.norm(delta))
        step_xyz = cur + delta * min(1.0, 0.015 / max(1e-8, dist))
        pose = sapien.Pose(step_xyz + self.origin, self.agent.tcp.pose.q[0].numpy())
        result, ok, _ = self.ik.pmodel.compute_inverse_kinematics(
            self.ik.end_link_idx,
            pose,
            initial_qpos=q,
            active_qmask=self.ik.qmask,
            max_iterations=100,
        )
        if not ok:
            raise RuntimeError("unreachable TCP")
        return q[:7] + np.clip(result[:7] - q[:7], -0.035, 0.035)

    def encode(self, q0, grip0, q1=None, grip1=1.0):
        return np.r_[q0, self.specs[0].grip(grip0)].astype(np.float32)

    def step(self, action):
        self.obs = self.env.step(action)[0]

    def grasp(self, i=0) -> bool:
        return bool(self.agent.is_grasping(self.env.probe)[0].item())


def run_trial(path: Path, kind: str, replay: bool) -> None:
    start = time.monotonic()
    bench = PhysXBench() if kind == "PhysX" else MuJoCoBench(kind)
    dual = kind == "dual_handover"
    meta: dict = dict(
        kind=kind,
        task="dual_arm_handover" if dual else "pick_transport_release_retreat",
        backend="ManiSkill3/SAPIEN/PhysX_CPU+Vulkan" if kind == "PhysX" else "Robosuite/MuJoCo_CPU+OSMesa",
        replay=replay,
        pid=os.getpid(),
        specs=[asdict(s) for s in bench.specs],
        jaw=bench.offsets,
    )
    out_base = path / ("replay" if replay else "native")
    log = out_base.with_suffix(".jsonl").open("x")
    controls = []
    worst_joint_excess = 0.0

    def tick(u):
        nonlocal worst_joint_excess
        bench.step(u)
        for arm_i, spec in enumerate(bench.specs):
            q = bench.joints(arm_i)
            low, high = np.array(spec.limits).T
            worst_joint_excess = max(
                worst_joint_excess, float(max(np.max(q - high), np.max(low - q)))
            )
        controls.append(u)
        print(
            json.dumps(
                dict(
                    u=u,
                    tcp=bench.tcp(0),
                    q=bench.joints(0),
                    jaw=bench.aperture(0),
                    cube=bench.block(),
                    secondary=bench.tcp(1) if dual else None,
                    secondary_jaw=bench.aperture(1) if dual else None,
                    grasp0=bench.grasp(0),
                    grasp1=bench.grasp(1) if dual else None,
                ),
                default=lambda x: x.tolist(),
            ),
            file=log,
            flush=True,
        )

    def drive(target, grip, *, arm_i=0, other_q=None, other_grip=1.0, yaw_axis=None, tol=0.004, max_iters=220):
        for _ in range(max_iters):
            err = float(np.linalg.norm(bench.tcp(arm_i) - target))
            if err < tol:
                break
            if arm_i == 0:
                q0 = bench.goal(target, 0, yaw_axis=yaw_axis)
                u = bench.encode(q0, grip, other_q, other_grip)
            else:
                q1 = bench.goal(target, 1, yaw_axis=yaw_axis)
                q0 = bench.joints(0) if other_q is None else other_q
                u = bench.encode(q0, other_grip, q1, grip)
            tick(u)
        err = float(np.linalg.norm(bench.tcp(arm_i) - target))
        meta.setdefault("route", []).append(
            dict(arm=arm_i, step=len(controls), target=target, tcp=bench.tcp(arm_i), error=err)
        )
        if err > LIMITS["tcp_m"]:
            raise RuntimeError(f"arm {arm_i} unreachable {target}: {bench.tcp(arm_i)} (err={err:.4f})")

    try:
        if replay:
            initial = np.load(path / "reset.npy")
            bench.restore(initial)
            meta["reset_error"] = float(np.max(abs(initial - bench.state())))
            with (path / "native.jsonl").open() as f:
                trace = [json.loads(line) for line in f]
            errors = []
            for row in trace:
                tick(np.array(row["u"], dtype=np.float32 if kind == "PhysX" else float))
                errors.append(float(np.linalg.norm(bench.block() - row["cube"])))
            meta["replay_error"] = float(max(errors))
            native = json.loads((path / "native.json").read_text())
            if dual:
                final_ok = bool(
                    bench.grasp(1)
                    and not bench.grasp(0)
                    and bench.block()[2] >= 0.14
                )
            else:
                final_ok = bool(
                    np.linalg.norm(bench.block()[:2] - TARGET[:2]) < LIMITS["target_radius_m"]
                    and bench.block()[2] < 0.040
                    and not bench.grasp(0)
                )
            meta["final_replay_check"] = final_ok
            meta["pid_isolated"] = meta["pid"] != native.get("pid") if "pid" in native else None
            meta["passed"] = bool(
                native["passed"]
                and native["jaw"] == meta["jaw"]
                and meta["reset_error"] <= LIMITS["reset"]
                and meta["replay_error"] <= LIMITS["replay_m"]
                and meta["pid_isolated"] is True
                and final_ok
            )
        else:
            initial = bench.state()
            np.save(path / "reset.npy", initial)
            rgb, depth, K, T = bench.observe()
            np.savez_compressed(path / "view.npz", rgb=rgb, depth=depth, K=K, T=T)
            center = locate(
                rgb,
                depth,
                K,
                T,
                expected_top_z=2.0 * bench.half_height,
                half_height=bench.half_height,
            )
            meta.update(
                measured=center,
                start=bench.block(),
                projection_error=float(np.linalg.norm(center - bench.block())),
            )

            if dual:
                # Phase 1: Primary grasps near -X end of X-aligned bar and lifts to handover point
                own = Possession()
                p_pick = center + np.array([-0.052, 0.0, 0.0])
                p_above = p_pick + np.array([0.0, 0.0, 0.12])
                p_handover = HANDOVER_POS + np.array([-0.052, 0.0, 0.0])
                q1_rest = bench.joints(1)

                drive(p_above, 1.0, arm_i=0, other_q=q1_rest, other_grip=1.0)
                drive(p_pick, 1.0, arm_i=0, other_q=q1_rest, other_grip=1.0)
                q0_grip = bench.joints(0)
                for _ in range(28):
                    tick(bench.encode(q0_grip, 0.0, q1_rest, 1.0))
                pick_offset = bench.block() - bench.tcp(0)
                drive(p_handover, 0.0, arm_i=0, other_q=q1_rest, other_grip=1.0)

                rise = float(bench.block()[2] - center[2])
                drift = float(np.linalg.norm(bench.block() - bench.tcp(0) - pick_offset))
                acquired = own.acquire("primary", both_pads=bench.grasp(0), rise=rise, drift=drift)
                # Verify unsupported handoff is REJECTED before receiver grasps
                denied = not own.handoff(
                    "primary", "secondary", receiver_supported=False, giver_clear=False
                )
                meta.update(
                    acquired=acquired,
                    rise=rise,
                    drift=drift,
                    unsupported_handoff_rejected=denied,
                )

                # Phase 2: Secondary approaches free +X end of bar, descends, closes (dual support overlap)
                q0_hold = bench.joints(0)
                bar_now = bench.block()
                s_grasp = bar_now + np.array([0.052, 0.0, 0.0])
                s_above = s_grasp + np.array([0.0, 0.0, 0.12])
                drive(s_above, 1.0, arm_i=1, other_q=q0_hold, other_grip=0.0)
                drive(s_grasp, 1.0, arm_i=1, other_q=q0_hold, other_grip=0.0)
                q1_grip = bench.joints(1)
                for _ in range(30):
                    tick(bench.encode(q0_hold, 0.0, q1_grip, 0.0))
                overlap_both_grasping = bool(bench.grasp(0) and bench.grasp(1))
                meta["dual_support_overlap"] = overlap_both_grasping

                # Phase 3: Primary opens and retreats upward while secondary holds steady
                for _ in range(24):
                    tick(bench.encode(q0_hold, 1.0, q1_grip, 0.0))
                p_retreat = bench.tcp(0) + np.array([-0.03, 0.0, 0.13])
                drive(p_retreat, 1.0, arm_i=0, other_q=q1_grip, other_grip=0.0)

                # Phase 4: Settle hold 10 ticks under secondary ownership alone
                q0_done = bench.joints(0)
                bar_after_release = bench.block()
                for _ in range(LIMITS["settle_ticks"]):
                    tick(bench.encode(q0_done, 1.0, q1_grip, 0.0))
                settle_drift = float(np.linalg.norm(bench.block() - bar_after_release))
                receiver_holds = bool(bench.grasp(1))
                giver_clear = bool(not bench.grasp(0))
                handed = own.handoff(
                    "primary", "secondary", receiver_supported=receiver_holds, giver_clear=giver_clear
                )
                meta.update(
                    handed_over=handed,
                    final_owner=own.owner,
                    receiver_holds=receiver_holds,
                    giver_clear=giver_clear,
                    settle_drift_m=settle_drift,
                    final_height_m=float(bench.block()[2]),
                )
                meta["passed"] = bool(
                    acquired
                    and denied
                    and overlap_both_grasping
                    and handed
                    and own.owner == "secondary"
                    and receiver_holds
                    and giver_clear
                    and settle_drift <= LIMITS["hold_m"]
                    and bench.block()[2] >= 0.14
                    and meta["projection_error"] <= LIMITS["projection_m"]
                )
            else:
                # SAME high-level pick_place_plan across Panda, IIWA, UR5e, and ManiSkill PhysX!
                steps = pick_place_plan(center, TARGET, settle_ticks=LIMITS["settle_ticks"])
                lift_height_seen = 0.0
                grasp_verified = False
                for wp in steps:
                    if wp.stage in ("close_grasp", "open_release"):
                        q_hold = bench.joints(0)
                        for _ in range(wp.hold_ticks):
                            tick(bench.encode(q_hold, wp.grip))
                        if wp.stage == "close_grasp":
                            grasp_verified = bench.grasp(0)
                    else:
                        drive(wp.xyz, wp.grip, arm_i=0)
                        if wp.hold_ticks > 0:
                            q_hold = bench.joints(0)
                            for _ in range(wp.hold_ticks):
                                tick(bench.encode(q_hold, wp.grip))
                        if wp.stage == "lift_carry":
                            lift_height_seen = float(bench.block()[2] - center[2])
                            grasp_verified = grasp_verified or bench.grasp(0)

                block_end = bench.block()
                xy_err = float(np.linalg.norm(block_end[:2] - TARGET[:2]))
                released = not bench.grasp(0)
                retreat_clearance = float(bench.tcp(0)[2] - block_end[2])
                meta.update(
                    grasp_verified=bool(grasp_verified),
                    lift_rise_m=lift_height_seen,
                    target_xy_error_m=xy_err,
                    released=bool(released),
                    retreat_clearance_m=retreat_clearance,
                )
                meta["passed"] = bool(
                    grasp_verified
                    and lift_height_seen >= LIMITS["lift_min_m"]
                    and xy_err < LIMITS["target_radius_m"]
                    and block_end[2] < 0.040
                    and released
                    and retreat_clearance >= 0.08
                    and meta["projection_error"] <= LIMITS["projection_m"]
                )
        meta["passed"] = bool(meta["passed"] and worst_joint_excess <= LIMITS["joint_rad"])
    finally:
        log.close()
        meta.update(
            steps=len(controls),
            seconds=round(time.monotonic() - start, 3),
            end=bench.block(),
            joint_excess_rad=worst_joint_excess,
        )
        write(out_base.with_suffix(".json"), meta)
        bench.env.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument(
        "kinds",
        nargs="+",
        choices=["Panda", "IIWA", "UR5e", "dual_handover", "PhysX"],
    )
    p.add_argument("--phase", choices=("native", "replay"))
    args = p.parse_args()
    if not args.name.isidentifier():
        p.error("invalid name")
    out = ROOT / args.name
    if args.phase:
        run_trial(out / args.kinds[0], args.kinds[0], args.phase == "replay")
        return

    from vericap_program_pilot import snapshot

    out.mkdir(parents=True, exist_ok=False)
    snapshot(out)
    code = out.resolve() / "code"
    env = dict(
        os.environ,
        PYTHONPATH=f"{code}/src:{code}/scripts:" + os.environ.get("PYTHONPATH", ""),
    )
    write(
        out / "plan.json",
        dict(
            version=args.name,
            stage="5E-E3",
            argv=sys.argv,
            kinds=args.kinds,
            seed=53,
            Hz=20,
            limits=LIMITS,
            cube=CUBE,
            target=TARGET,
            bar_center=BAR_CENTER,
            handover_pos=HANDOVER_POS,
            replay="fresh process per kind; exact reset.npy and issued controls",
        ),
    )
    failed = 0
    for kind in args.kinds:
        path = out / kind
        path.mkdir()
        for phase in ("native", "replay"):
            with (path / (phase + ".log")).open("xb") as f:
                r = subprocess.run(
                    [
                        sys.executable,
                        "-B",
                        str(code / "scripts" / Path(__file__).name),
                        args.name,
                        kind,
                        "--phase",
                        phase,
                    ],
                    env=env,
                    stdout=f,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
            if r.returncode:
                print(kind, phase, "FAILED rc=", r.returncode, flush=True)
                failed += 1
                break
            data = json.loads((path / (phase + ".json")).read_text())
            print(kind, phase, "passed=", data["passed"], "steps=", data["steps"], "end=", data["end"], flush=True)
            if not data["passed"]:
                failed += 1
    sys.exit(int(failed > 0))


if __name__ == "__main__":
    main()
