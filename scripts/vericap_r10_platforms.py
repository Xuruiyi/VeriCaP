"""Stage 5 Round 10 self-built cross-platform family benches (WP-E + WP-D real geometric blocks).

Covers the 5 previously uncovered action families with real MuJoCo 3.4.0 physics,
strictly public RGB-D observations in the policy layer, shared `carried_planner`,
`ContactStateMachine`, `SceneState`, and `EmbodimentCapability`, plus independent
fresh-process control replay from `reset.npy`:
  - stack: stack_pos, stack_neg_offset, stack_neg_occluded
  - joint: joint_pos, joint_neg_jammed
  - contact (also WP-D real geometric blocks): contact_push_pos,
    contact_push_retreatable, contact_push_non_retreatable
  - sequence: sequence_pos, sequence_neg_oversized
  - trace: trace_pos, trace_neg_unreachable
  - single-factor solver re-selection: swap_gripper_narrow, swap_obstacle_detour

Zero simulator ground truth enters policy decisions. Evaluator truth is read strictly
for independent scoring and fresh-process replay verification.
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
from typing import Any
from xml.etree.ElementTree import SubElement

import numpy as np

from cap_harness.robosuite.adapter import _metric_depth
from cap_harness.robosuite.codec import RobosuiteActionCodec, arm_spec, gripper_offsets, opening
from cap_harness.vericap.libero40.contact_state import (
    ContactPhase,
    ContactStateMachine,
    safe_contact_unload,
)
from cap_harness.vericap.libero40.kitchen_vision import Unresolved
from cap_harness.vericap.programs.capabilities import EmbodimentCapability
from cap_harness.vericap.programs.carried_planner import CandidateSpec, select_candidate
from cap_harness.vericap.programs.relations import Reading, SceneState

ROOT = Path("validation-artifacts/vericap-programs/stage5-r10-platforms")
ORIGIN = np.array([0.0, 0.0, 0.8])
SETTLE = 10
PERIOD_S = 0.05
TRIANGLE = ((-.08,-.14,.14),(.08,-.14,.14),(0.,-.02,.14),(-.08,-.14,.14))

ALL_CASES = (
    "stack_pos",
    "stack_neg_offset",
    "stack_neg_occluded",
    "joint_pos",
    "joint_neg_jammed",
    "contact_push_pos",
    "contact_push_retreatable",
    "contact_push_non_retreatable",
    "contact_push_post_contact_non_retreatable",
    "sequence_pos",
    "sequence_neg_oversized",
    "trace_pos",
    "trace_neg_unreachable",
    "swap_gripper_narrow",
    "swap_obstacle_detour",
    "transfer_direct",
)

EXPECT_REFUSAL = {
    "stack_neg_offset",
    "stack_neg_occluded",
    "joint_neg_jammed",
    "contact_push_retreatable",
    "contact_push_non_retreatable",
    "contact_push_post_contact_non_retreatable",
    "sequence_neg_oversized",
    "trace_neg_unreachable",
    "swap_gripper_narrow",
}


class _WorkspaceRoute:
    """Lightweight tick estimator for self-built benches using max joint/Cartesian step."""

    def __init__(self, p: np.ndarray, ticks: int = 0, step_m: float = 0.008, reachable_fn=None):
        self.p = np.asarray(p, dtype=float)
        self.ticks = int(ticks)
        self.step_m = float(step_m)
        self._reachable = reachable_fn

    def extend(self, points, _rot):
        cur = self.p.copy()
        ticks = self.ticks
        for pt in points:
            pt_a = np.asarray(pt, dtype=float)
            if self._reachable is not None and not self._reachable(pt_a):
                return None
            dist = float(np.linalg.norm(pt_a - cur))
            ticks += int(np.ceil(dist / self.step_m)) + 2
            cur = pt_a
        return _WorkspaceRoute(cur, ticks, self.step_m, self._reachable)


def _write_json(path: Path, data: Any) -> None:
    with path.open("x", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, default=lambda v: v.tolist() if hasattr(v, "tolist") else str(v), allow_nan=False)


def _color_box_center(rgb, depth, K, T, color: str, *, z_min=0.004, z_max=0.22, expected_half_h=0.025):
    r, g, b = rgb.astype(float).transpose(2, 0, 1)
    if color == "red":
        mask = (r > 120) & (r > g * 2.0) & (r > b * 2.0)
    elif color == "blue":
        mask = (b > 120) & (b > r * 1.8) & (b > g * 1.4)
    elif color == "green":
        mask = (g > 110) & (g > r * 1.7) & (g > b * 1.7)
    elif color == "yellow":
        mask = (r > 120) & (g > 120) & (b < 80)
    else:
        raise ValueError(color)
    v, u = np.where(mask & np.isfinite(depth) & (depth > 0.05) & (depth < 3.0))
    if len(u) < 12:
        return None
    rays = np.stack([u + 0.5, v + 0.5, np.ones(len(u))], axis=1) @ np.linalg.inv(K).T
    pts = rays * depth[v, u, None] @ T[:3, :3].T + T[:3, 3]
    pts = pts[(pts[:, 2] >= z_min) & (pts[:, 2] <= z_max)]
    if len(pts) < 10:
        return None
    top_z = float(np.quantile(pts[:, 2], 0.94))
    top = pts[pts[:, 2] >= top_z - 0.010]
    if len(top) < 8:
        return None
    lo, hi = np.quantile(top[:, :2], [0.05, 0.95], axis=0)
    xy = np.median(top[:, :2], axis=0)
    return {
        "center": np.array([float(xy[0]), float(xy[1]), float(top_z - expected_half_h)], dtype=float),
        "top_z": top_z,
        "height_m": max(0.004, top_z),
        "span_xy": (hi - lo).tolist(),
        "lo": lo.tolist(),
        "hi": hi.tolist(),
        "points": int(len(top)),
    }


def _scene_cloud(depth, K, T, *, z_min=0.015, z_max=0.35):
    h, w = depth.shape
    uu, vv = np.meshgrid(np.arange(w), np.arange(h))
    valid = np.isfinite(depth) & (depth > 0.05) & (depth < 3.0)
    if not np.any(valid):
        return np.zeros((0, 3), dtype=float)
    u = uu[valid]
    v = vv[valid]
    rays = np.stack([u + 0.5, v + 0.5, np.ones(len(u))], axis=1) @ np.linalg.inv(K).T
    pts = rays * depth[v, u, None] @ T[:3, :3].T + T[:3, 3]
    return pts[(pts[:, 2] >= z_min) & (pts[:, 2] <= z_max)]


def _payload_sweep(cloud, start, end):
    """Conservative visible transit screen for a 48 mm cube, with 8 mm tracking allowance."""
    if not len(cloud) or not np.isfinite(cloud).all():
        return None
    # Project each scene point onto the finite XY transport segment. Treat
    # obstacle tops as occupied through to the table, even for tall obstacles.
    delta = np.asarray(end) - start
    length2 = delta[:2] @ delta[:2]
    if length2 < 1e-10:
        return None
    t = np.clip((cloud[:, :2] - start[:2]) @ delta[:2] / length2, 0., 1.)
    centers = start + t[:, None] * delta
    gap = np.linalg.norm(cloud[:, :2] - centers[:, :2], axis=1)
    hit = (gap <= np.sqrt(2.)*.024 + .008) & (cloud[:, 2] >= min(start[2],end[2]) - .032)
    return [{"load":int(np.count_nonzero(hit))}]


class FamilyBench:
    """Self-built non-evaluation MuJoCo 3.4.0 scene parameterized by R10 action family case."""

    def __init__(self, case: str, *, robot: str = "Panda", gripper: str = "PandaGripper", seed: int = 101):
        import mujoco
        from robosuite.controllers import load_controller_config
        from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
        from robosuite.models.arenas import TableArena
        from robosuite.models.objects import BoxObject
        from robosuite.models.tasks import ManipulationTask

        self.case = case
        self.robot_name = robot
        self.gripper_name = gripper
        self.seed = seed
        self.has_drawer = case in ("joint_pos", "joint_neg_jammed", "sequence_pos", "sequence_neg_oversized")
        self.jammed = case == "joint_neg_jammed"
        self.has_blue_base = case in ("stack_pos", "stack_neg_offset", "stack_neg_occluded")
        self.has_pad = case.startswith("contact_push_")
        self.has_wall = case in ("contact_push_retreatable", "contact_push_non_retreatable", "contact_push_post_contact_non_retreatable", "swap_obstacle_detour")
        self.has_ceiling_trap = case == "contact_push_non_retreatable"
        self.has_post_contact_trap = case == "contact_push_post_contact_non_retreatable"
        self.red_half = [0.025, 0.025, 0.060] if case == "sequence_neg_oversized" else [0.024, 0.024, 0.024]
        self.origin = ORIGIN.copy()

        # Starting positions (all deterministic, self-built non-official)
        if case.startswith("stack_"):
            red_start = np.array([-0.08, -0.14, self.red_half[2]])
            blue_start = np.array([0.07, -0.12, 0.024])
        elif case.startswith("joint_"):
            red_start = np.array([-0.22, -0.22, self.red_half[2]])  # unused distractor off to side
            blue_start = None
        elif case.startswith("sequence_"):
            red_start = np.array([-0.14, -0.14, self.red_half[2]])
            blue_start = None
        elif case.startswith("contact_push_"):
            red_start = np.array([-0.04, -0.14, self.red_half[2]])
            blue_start = np.array([0.08, -0.14, 0.003])
        elif case in ("swap_obstacle_detour","transfer_direct"):
            red_start = np.array([-0.10, -0.12, self.red_half[2]])
            blue_start = np.array([0.10, -0.12, 0.003])
        else:
            red_start = np.array([0.0, -0.14, self.red_half[2]])
            blue_start = np.array([0.08, -0.04, 0.003])

        self_ref = self

        class Bench(ManipulationEnv):
            def _load_model(self):
                super()._load_model()
                arena = TableArena()
                arena.set_camera(camera_name="bench", pos=[0.0, -0.16, 1.56], quat=[1, 0, 0, 0])
                arena.set_camera(camera_name="front", pos=[0., -.75, 1.20], quat=[.8660254,.5,0,0])
                objs = []
                self.red_obj = BoxObject(name="red_obj", size=self_ref.red_half, rgba=[0.96, 0.04, 0.04, 1.0], density=220)
                objs.append(self.red_obj)
                self.blue_obj = None
                if self_ref.has_blue_base:
                    self.blue_obj = BoxObject(
                        name="blue_base",
                        size=[0.026, 0.026, 0.024],
                        rgba=[0.05, 0.18, 0.95, 1.0],
                        density=900,
                    )
                    objs.append(self.blue_obj)
                elif self_ref.has_pad or case in ("swap_obstacle_detour","transfer_direct"):
                    # Flat visual target pad geom (fixed on table so pushing won't drag the goal)
                    SubElement(
                        arena.worldbody,
                        "geom",
                        name="target_pad",
                        type="box",
                        pos=f"{blue_start[0]} {blue_start[1]} {0.8 + 0.002}",
                        size="0.048 0.048 0.002",
                        group="1",
                        rgba="0.05 0.25 0.96 1",
                        contype="0",
                        conaffinity="0",
                    )
                if self_ref.has_wall:
                    wx = 0.055 if case.startswith("contact_push_") else 0.0
                    wy = -0.14 if case.startswith("contact_push_") else -0.12
                    wh = 0.055 if case.startswith("contact_push_") else 0.050
                    SubElement(
                        arena.worldbody,
                        "geom",
                        name="blocking_wall",
                        type="box",
                        pos=f"{wx} {wy} {0.8 + wh}",
                        size=f"0.012 0.090 {wh}",
                        group="1",
                        rgba="0.25 0.25 0.28 1",
                        contype="1",
                        conaffinity="1",
                    )
                if self_ref.has_ceiling_trap:
                    # Pre-contact entry bar over p_behind (tests entry rejection before contact).
                    SubElement(
                        arena.worldbody,
                        "geom",
                        name="retreat_trap_bar",
                        type="box",
                        pos=f"-0.092 -0.14 {0.8 + 0.088}",
                        size="0.036 0.075 0.012",
                        group="1",
                        rgba="0.55 0.20 0.10 1",
                        contype="1",
                        conaffinity="1",
                    )
                if self_ref.has_post_contact_trap:
                    # Overhead trap strictly over the post-contact stall zone (p_behind=-0.090 stays clear).
                    SubElement(
                        arena.worldbody,
                        "geom",
                        name="post_contact_trap_bar",
                        type="box",
                        pos=f"0.014 -0.14 {0.8 + 0.088}",
                        size="0.028 0.075 0.012",
                        group="1",
                        rgba="0.72 0.28 0.08 1",
                        contype="1",
                        conaffinity="1",
                    )
                if self_ref.has_drawer:
                    # Articulated prismatic drawer mounted on table; pulls toward -Y to open.
                    frame = SubElement(arena.worldbody, "body", name="drawer_frame", pos=f"0.05 0.06 {0.8}")
                    SubElement(frame, "geom", name="cab_left", type="box", pos="-0.095 0.0 0.045", size="0.008 0.090 0.045", group="1", rgba="0.45 0.35 0.25 1")
                    SubElement(frame, "geom", name="cab_right", type="box", pos="0.095 0.0 0.045", size="0.008 0.090 0.045", group="1", rgba="0.45 0.35 0.25 1")
                    SubElement(frame, "geom", name="cab_back", type="box", pos="0.0 0.090 0.045", size="0.103 0.008 0.045", group="1", rgba="0.45 0.35 0.25 1")
                    tray = SubElement(frame, "body", name="drawer_tray", pos="0 0 0")
                    SubElement(tray, "inertial", pos="0 0 0.025", mass="0.66", diaginertia="0.004 0.004 0.006")
                    j_range = "0 0.004" if self_ref.jammed else "0 0.14"
                    SubElement(tray, "joint", name="drawer_slide", type="slide", axis="0 -1 0", range=j_range, damping="3.0", frictionloss="0.05")
                    SubElement(tray, "geom", name="tray_floor", type="box", pos="0 0 0.006", size="0.078 0.072 0.006", group="1", rgba="0.65 0.55 0.40 1", mass="0.25")
                    SubElement(tray, "geom", name="tray_front", type="box", pos="0 -0.074 0.028", size="0.082 0.006 0.028", group="1", rgba="0.72 0.58 0.38 1", mass="0.10")
                    SubElement(tray, "geom", name="tray_back", type="box", pos="0 0.074 0.028", size="0.082 0.006 0.028", group="1", rgba="0.72 0.58 0.38 1", mass="0.10")
                    SubElement(tray, "geom", name="tray_left", type="box", pos="-0.078 0 0.028", size="0.006 0.074 0.028", group="1", rgba="0.72 0.58 0.38 1", mass="0.08")
                    SubElement(tray, "geom", name="tray_right", type="box", pos="0.078 0 0.028", size="0.006 0.074 0.028", group="1", rgba="0.72 0.58 0.38 1", mass="0.08")
                    # Green visual handle bar mounted on front face (clearly distinguishable in overhead RGB-D)
                    SubElement(tray, "geom", name="drawer_handle", type="box", pos="0 -0.092 0.044", size="0.036 0.008 0.010", group="1", rgba="0.06 0.88 0.14 1", mass="0.05")
                self.robots[0].robot_model.set_base_xpos([-0.50, 0.0, 0.0])
                self.model = ManipulationTask(arena, [self.robots[0].robot_model], objs)

            def _reset_internal(self):
                super()._reset_internal()
                self.sim.data.set_joint_qpos(
                    self.red_obj.joints[0],
                    np.r_[red_start + [0.0, 0.0, 0.8], 1.0, 0.0, 0.0, 0.0],
                )
                if self.blue_obj is not None:
                    self.sim.data.set_joint_qpos(
                        self.blue_obj.joints[0],
                        np.r_[blue_start + [0.0, 0.0, 0.8], 1.0, 0.0, 0.0, 0.0],
                    )

            def reward(self, action=None):
                return 0.0

            def _check_success(self):
                return False

        np.random.seed(seed)
        self.env = Bench(
            [robot],
            controller_configs=load_controller_config(default_controller="JOINT_POSITION"),
            gripper_types=gripper,
            initialization_noise=None,
            use_camera_obs=False,
            has_offscreen_renderer=True,
            hard_reset=False,
            horizon=2600,
            control_freq=20,
        )
        self.env.reset()
        self.steps = 0
        self.sim = self.env.sim
        self.mj = mujoco
        self.m, self.d = self.sim.model._model, self.sim.data._data
        self.fields = mujoco.mjtState.mjSTATE_INTEGRATION
        self.spec = arm_spec(self.env.robots[0], PERIOD_S, "table")
        self.offsets = gripper_offsets(self.env.robots)
        self.codec = RobosuiteActionCodec(
            ("primary",),
            arm_action_dimensions=[self.spec.width],
            action_spec=self.env.action_spec,
        )
        self.blue_start = blue_start
        self.red_start = red_start
        # Explicit calibrated envelope per robot/gripper (never silent Panda default for non-Panda)
        env_src = "panda_calibrated" if robot == "Panda" and gripper == "PandaGripper" else f"{robot}_{gripper}_calibrated".lower()
        span = 0.040 if case == "swap_gripper_narrow" else (0.085 if gripper == "Robotiq85Gripper" else 0.080)
        self.cap = EmbodimentCapability(
            arm_spec=self.spec,
            max_joint_step_rad=0.05,
            ik_solver=self.goal,
            tool_envelope_m=(0.040, 0.105, 0.095) if gripper == "Robotiq85Gripper" else (0.036, 0.108, 0.090),
            gripper_span_m=span,
            supported_primitives=("cartesian_path", "joint_position", "gripper_binary"),
            envelope_source=env_src,
        )

    def state(self):
        buf = np.empty(self.mj.mj_stateSize(self.m, self.fields))
        self.mj.mj_getState(self.m, self.d, buf, self.fields)
        return buf

    def restore(self, x):
        self.mj.mj_setState(self.m, self.d, x, self.fields)
        self.sim.forward()

    def joints(self):
        return self.d.qpos[self.env.robots[0]._ref_joint_pos_indexes].copy()

    def tcp(self):
        site = self.env.robots[0].gripper.important_sites["grip_site"]
        return self.sim.data.get_site_xpos(site).copy() - self.origin

    def aperture(self):
        r = self.env.robots[0]
        return float(opening(r, self.d.qpos[r._ref_gripper_joint_pos_indexes]))

    def rotation(self):
        site = self.env.robots[0].gripper.important_sites["grip_site"]
        return self.sim.data.get_site_xmat(site).reshape(3,3).copy()

    def observe(self, camera="bench"):
        rgb, depth = self.sim.render(320, 320, camera_name=camera, depth=True)
        T = np.eye(4)
        T[:3, :3] = self.sim.data.get_camera_xmat(camera).reshape(3, 3) @ np.diag([1, -1, -1])
        T[:3, 3] = self.sim.data.get_camera_xpos(camera) - self.origin
        f = 160 / np.tan(np.deg2rad(self.sim.model.cam_fovy[self.sim.model.camera_name2id(camera)]) / 2)
        K = np.array([[f, 0, 160], [0, f, 160], [0, 0, 1]])
        dep = _metric_depth(self.sim, depth[::-1])
        if self.case == "stack_neg_occluded":
            dep = np.zeros_like(dep)
        return rgb[::-1], dep, K, T

    def red_gt(self):
        return self.sim.data.get_body_xpos(self.env.red_obj.root_body).copy() - self.origin

    def blue_gt(self):
        if self.env.blue_obj is None:
            return None
        return self.sim.data.get_body_xpos(self.env.blue_obj.root_body).copy() - self.origin

    def drawer_slide_gt(self):
        if not self.has_drawer:
            return None
        jid = self.m.joint("drawer_slide").id
        adr = self.m.jnt_qposadr[jid]
        return float(self.d.qpos[adr])

    def has_contact(self, name_a: str, name_b: str) -> bool:
        for c in self.d.contact:
            g1 = self.m.geom(c.geom1).name
            g2 = self.m.geom(c.geom2).name
            if (name_a in g1 and name_b in g2) or (name_b in g1 and name_a in g2):
                return True
        return False

    def grasp_gt(self) -> bool:
        return bool(self.env._check_grasp(self.env.robots[0].gripper, self.env.red_obj))

    def goal(self, xyz):
        data = self.sim.data
        robot = self.env.robots[0]
        site = robot.gripper.important_sites["grip_site"]
        idx = robot._ref_joint_vel_indexes
        jp = data.get_site_jacp(site).reshape(3, -1)[:, idx]
        jr = data.get_site_jacr(site).reshape(3, -1)[:, idx]
        R = data.get_site_xmat(site).reshape(3, 3)
        z = R[:, 2]
        J = np.vstack([jp, 0.18 * jr[:2]])
        error = np.r_[np.asarray(xyz, float) - self.tcp(), 0.18 * np.cross(z, [0.0, 0.0, -1.0])[:2]]
        dq = J.T @ np.linalg.solve(J @ J.T + 0.0001 * np.eye(5), error)
        q = self.joints()
        bounds = np.array(self.spec.limits)
        return np.clip(q + dq * min(1.0, 0.055 / max(1e-8, float(np.max(abs(dq))))), bounds[:, 0] + 0.01, bounds[:, 1] - 0.01)

    def encode(self, q, grip):
        from cap_harness.contracts import ArmCommand, Pose, RobotAction, RobotState

        qs = {"primary": self.env.robots[0]._joint_positions}
        st = RobotState(
            qs,
            {"primary": np.zeros_like(qs["primary"])},
            {"primary": Pose(self.tcp(), [1.0, 0.0, 0.0, 0.0], "table")},
            {"primary": 1.0},
            "table",
            arm_specs={"primary": self.spec},
        )
        return self.codec.encode(RobotAction({"primary": ArmCommand("joint_position", q, grip, arm_spec=self.spec)}), st)


def _drive(bench: FamilyBench, tick, target, grip, *, tol=0.006, max_iters=220, sm: ContactStateMachine | None = None, min_progress_m: float = 0.0005):
    target_a = np.asarray(target, dtype=float)
    stalled = False
    for it in range(max_iters):
        err = float(np.linalg.norm(bench.tcp() - target_a))
        if err <= tol:
            break
        if sm is not None and it >= 12 and it % 8 == 0:
            if sm.record_progress(err, step=bench.steps, min_progress_m=min_progress_m, stall_limit=3):
                stalled = True
                break
        q = bench.goal(target_a)
        tick(bench.encode(q, grip))
    final_err = float(np.linalg.norm(bench.tcp() - target_a))
    reached = (not stalled) and final_err <= max(tol * 2.2, 0.015)
    if not reached and sm is None:
        raise Unresolved("waypoint_not_reached")
    return reached, final_err


def _hold(bench: FamilyBench, tick, grip, ticks=10):
    q = bench.joints()
    for _ in range(ticks):
        tick(bench.encode(q, grip))
    if grip == 1.0 and not .90 <= bench.aperture() <= 1.0:
        raise Unresolved("jaw_opening_unverified")


def _red_view(bench, camera="bench"):
    return _color_box_center(*bench.observe(camera), "red", expected_half_h=.024)


def _park(bench,tick):
    _drive(bench,tick,[-.14,-.18,.22],1.0)


def _drawer_view(bench):
    obs = bench.observe()
    handle = _color_box_center(*obs,"green",z_min=.02,z_max=.10,expected_half_h=.010)
    red = _color_box_center(*obs,"red",expected_half_h=.024)
    if handle is None or red is None or not .90 <= bench.aperture() <= 1.0:
        return None
    delta = red["center"] - handle["center"]
    if not (abs(delta[0]) < .048 and abs(delta[1]-.092) < .044 and .020 < red["center"][2] < .05):
        return None
    return handle["center"]


def _ordered_trace(steps):
    cursor = 0
    matches = []
    for vertex in TRIANGLE:
        for i in range(cursor,len(steps)):
            if np.linalg.norm(np.array(steps[i]["tcp"]) - vertex) < .018:
                matches.append(i+1)
                cursor=i+1
                break
        else:
            break
    return matches


class _UnloadBot:
    limit = 2000
    grip = 1.0

    def __init__(self,bench,tick,emit):
        self.bench,self.tick,self.event=bench,tick,emit

    @property
    def p(self):
        return self.bench.tcp()

    @property
    def R(self):
        return self.bench.rotation()

    @property
    def steps(self):
        return self.bench.steps

    @property
    def width(self):
        return self.bench.aperture()

    def hold(self,ticks=10):
        _hold(self.bench,self.tick,1.,ticks)

    def localize(self):
        observed = _red_view(self.bench,"front")
        self.event("localize",camera="front",observed=observed,width=self.width)
        return observed

    def confirm(self,obj):
        other = self.localize()
        return dict(camera="front",step=self.steps,confirmed=bool(
            other is not None and np.linalg.norm(obj["center"]-other["center"]) < .01
            and np.linalg.norm(other["center"]-self.p) < .075
        ))

    def check(self,obj):
        after = self.localize()
        if after is None:
            return False,dict(separated=None)
        drift=float(np.linalg.norm(after["center"]-obj["center"]))
        gap=float(self.p[2]-after["top_z"])
        report=dict(separated=gap>.06,drift_m=drift,gap_m=gap,width=self.width)
        self.event("unload_postcheck",**report)
        return bool(report["separated"] and drift<.02),report


def _in_ws(pt: np.ndarray) -> bool:
    return bool(-0.32 <= pt[0] <= 0.30 and -0.35 <= pt[1] <= 0.25 and 0.0 <= pt[2] <= 0.42)


def run_policy(bench: FamilyBench, tick, emit) -> dict[str, Any]:
    """Policy layer: STRICTLY public RGB-D + proprioception + shared solver components."""
    case = bench.case
    scene_state = SceneState()
    sm = ContactStateMachine(phase=ContactPhase.EMPTY_HAND)
    rgb, depth, K, T = bench.observe()
    cloud = _scene_cloud(depth, K, T)
    emit("observe", camera="bench", cloud_points=int(len(cloud)))

    # 1. Stack family
    if case.startswith("stack_"):
        red = _color_box_center(rgb, depth, K, T, "red", expected_half_h=0.024)
        blue = _color_box_center(rgb, depth, K, T, "blue", expected_half_h=0.024)
        if red is None or blue is None:
            emit("blocked", stage="occlusion", reason="missing cube RGB-D depth")
            return {"solver_ok": False, "diagnosis": "occluded_cubes", "contact_phase": sm.phase.value}
        scene_state.set_baseline("red_cube", Reading("top", tuple(red["center"]), 0, 0.008))
        scene_state.set_baseline("blue_base", Reading("top", tuple(blue["center"]), 0, 0.008), protected=True)
        # Shared carried_planner check: negative offset case shifts goal beyond stability margin!
        offset_xy = np.array([0.045, 0.0]) if case == "stack_neg_offset" else np.array([0.0, 0.0])
        support_margin = 0.026 - float(np.linalg.norm(offset_xy))
        if support_margin > 0:
            # The arm can occlude its own future path in the overhead view.
            # Clear it before screening transit, and remeasure both blocks.
            _drive(bench,tick,[-.19,.12,.22],1.)
            rgb,depth,K,T = bench.observe()
            cloud = _scene_cloud(depth,K,T)
            red = _color_box_center(rgb,depth,K,T,"red",expected_half_h=.024)
            blue = _color_box_center(rgb,depth,K,T,"blue",expected_half_h=.024)
            if red is None or blue is None:
                raise Unresolved("stack_view_unresolved")
            emit("transit_view",camera="bench",points=len(cloud))
        p_pick = red["center"].copy()
        p_place = np.array([blue["center"][0] + offset_xy[0], blue["center"][1] + offset_xy[1], blue["top_z"] + 0.024 + 0.008])
        legs = (((p_pick + [0, 0, 0.12], p_pick, p_pick + [0, 0, 0.13], p_place + [0, 0, 0.10], p_place), np.eye(3)),)
        cand = CandidateSpec(
            "stack_top", "block_stack", ("stack(red,blue)",), ("red_cube",), "top_stack", legs,
            nominal_margin_m=support_margin, apply_error_margin=True, trans_err_m=0.004, tracking_err_m=0.003,
            discretization_err_m=0.001, require_cloud=True,
        )
        sel = select_candidate([cand], _WorkspaceRoute(bench.tcp(), reachable_fn=_in_ws), cloud,
                               caller="block_stack", remaining_ticks=2000,
                               sweep_fn=lambda _: _payload_sweep(cloud,legs[0][0][2],legs[0][0][3]),emit=emit)
        if sel.chosen is None:
            return {"solver_ok": False, "diagnosis": sel.evaluations[0].rejection_stage, "contact_phase": sm.phase.value}
        _drive(bench, tick, p_pick + [0, 0, 0.12], 1.0)
        _drive(bench, tick, p_pick, 1.0, tol=0.005)
        _hold(bench, tick, 0.0, 26)
        sm.transition(ContactPhase.POSSIBLE_HOLD, step=bench.steps, target_role="red_cube")
        _drive(bench, tick, p_pick + [0, 0, 0.13], 0.0)
        _drive(bench, tick, p_place + [0, 0, 0.10], 0.0)
        _drive(bench, tick, p_place, 0.0, tol=0.005)
        _hold(bench, tick, 1.0, 22)
        _drive(bench, tick, p_place + [0, 0, 0.12], 1.0)
        _hold(bench, tick, 1.0, SETTLE)
        _park(bench,tick)
        rgb2, dep2, K2, T2 = bench.observe()
        red2 = _color_box_center(rgb2, dep2, K2, T2, "red", expected_half_h=0.024)
        ok = bool(red2 is not None and bench.aperture() > 0.70 and red2["top_z"] > blue["top_z"] + 0.030)
        if ok:
            sm.transition(ContactPhase.CONFIRMED_RELEASED,step=bench.steps,evidence=dict(open_verified=True,object_evidence=True))
        return {"solver_ok": ok, "diagnosis": "stacked" if ok else "stack_unconfirmed", "contact_phase": sm.phase.value}

    # 2. Joint family (articulated prismatic drawer)
    if case.startswith("joint_"):
        handle = _color_box_center(rgb, depth, K, T, "green", z_min=0.02, z_max=0.10, expected_half_h=0.010)
        if handle is None:
            return {"solver_ok": False, "diagnosis": "handle_unresolved", "contact_phase": sm.phase.value}
        hp = handle["center"].copy()
        # Hook behind handle (-Y side) with closed/open grasp, pull along -Y rail
        p_above = np.array([hp[0], hp[1] + 0.020, hp[2] + 0.11])
        p_behind = np.array([hp[0], hp[1] - 0.002, hp[2] - 0.004])
        p_pull = np.array([hp[0], hp[1] - 0.105, hp[2] - 0.004])
        _drive(bench, tick, p_above, 1.0)
        _drive(bench, tick, p_behind, 1.0, tol=0.006)
        _hold(bench, tick, 0.0, 24)
        sm.transition(ContactPhase.CONTACT_ADVANCING, step=bench.steps, target_role="drawer_handle")
        ok_pull, _ = _drive(bench, tick, p_pull, 0.0, tol=0.008, max_iters=140, sm=sm)
        if not ok_pull:
            emit("joint_stalled", phase=sm.phase.value, tcp=bench.tcp())
            _hold(bench, tick, 1.0, 14)
            _drive(bench, tick, bench.tcp() + [0.0, 0.0, 0.12], 1.0)
            _hold(bench, tick, 1.0, SETTLE)
            return {"solver_ok": False, "diagnosis": "joint_jammed_stalled", "contact_phase": sm.phase.value}
        _hold(bench, tick, 1.0, 18)
        _drive(bench, tick, bench.tcp() + [0.0, 0.0, 0.12], 1.0)
        _hold(bench, tick, 1.0, SETTLE)
        _park(bench,tick)
        rgb2, dep2, K2, T2 = bench.observe()
        h2 = _color_box_center(rgb2, dep2, K2, T2, "green", z_min=0.02, z_max=0.10, expected_half_h=0.010)
        disp = 0.0 if h2 is None else float(hp[1] - h2["center"][1])
        emit("joint_postcheck", disp_m=disp)
        return {"solver_ok": disp >= 0.060, "diagnosis": "opened" if disp >= 0.060 else "under_opened", "disp_m": disp}

    # 3. Contact push family (incl. WP-D REAL geometric-blocked retreatable & non-retreatable)
    if case.startswith("contact_push_"):
        red = _color_box_center(rgb, depth, K, T, "red", expected_half_h=0.024)
        pad = _color_box_center(rgb, depth, K, T, "blue", z_min=0.0005, z_max=0.02, expected_half_h=0.002)
        if red is None or pad is None:
            return {"solver_ok": False, "diagnosis": "push_target_unresolved", "contact_phase": sm.phase.value}
        start_xy = red["center"][:2]
        p_behind = np.array([start_xy[0] - 0.050, start_xy[1], 0.030])
        p_push = np.array([pad["center"][0] - 0.028, pad["center"][1], 0.030])
        upper = cloud[(abs(cloud[:,0]-p_behind[0])<.035) & (abs(cloud[:,1]-p_behind[1])<.04)
                      & (cloud[:,2]>.065) & (cloud[:,2]<.14)]
        if len(upper):
            emit("blocked",stage="contact_entry",points=len(upper))
            return dict(solver_ok=False,diagnosis="contact_entry_blocked",can_regrasp=False)
        _drive(bench, tick, p_behind + [0, 0, 0.11], 0.0)
        _drive(bench, tick, p_behind, 0.0, tol=0.006)
        sm.transition(ContactPhase.CONTACT_ADVANCING, step=bench.steps, target_role="red_block")
        ok_push, _ = _drive(bench, tick, p_push, 0.0, tol=0.008, max_iters=220, sm=sm, min_progress_m=0.0005)
        if not ok_push:
            # Real geometric stall! Check parked-arm static RGB-D cloud directly over the stall/retreat zone
            # (step-0 cloud avoids mistaking the robot's own overhead forearm in the top camera for a ceiling trap).
            tx, ty = float(bench.tcp()[0]), float(bench.tcp()[1])
            overhead_pts = cloud[
                (cloud[:, 0] > tx - 0.050)
                & (cloud[:, 0] < tx + 0.055)
                & (abs(cloud[:, 1] - ty) < 0.065)
                & (cloud[:, 2] > 0.065)
                & (cloud[:, 2] < 0.14)
            ]
            # Exclude blocking_wall face when checking vertical lift over the hand itself (only points above stall zone).
            retreat_clear = len(overhead_pts) < 15
            emit(
                "geometric_stall_detected",
                phase=sm.phase.value,
                tcp=bench.tcp(),
                cloud_source="parked_scene_cloud",
                overhead_pts=int(len(overhead_pts)),
                retreat_clear=retreat_clear,
            )
            if not retreat_clear:
                sm.transition(ContactPhase.STALLED_OR_BLOCKED, step=bench.steps, reason="post_contact_retreat_blocked")
                emit("unload_blocked", reason="overhead_retreat_blocked", phase=sm.phase.value, can_regrasp=sm.can_regrasp())
                # Keep current hold posture (do NOT force-lift or blind-open into trap); record measured width.
                _hold(bench, tick, 0.0, SETTLE)
                return {
                    "solver_ok": False,
                    "diagnosis": "geometric_blocked_non_retreatable",
                    "contact_phase": sm.phase.value,
                    "can_regrasp": sm.can_regrasp(),
                    "retreat_clear": False,
                    "post_contact": True,
                    "overhead_pts": int(len(overhead_pts)),
                    "measured_width": float(bench.aperture()),
                }
            _hold(bench, tick, 1.0, 14)
            ub = _UnloadBot(bench,tick,emit)
            try:
                safe_contact_unload(
                    ub,
                    target=p_push,
                    localize_fn=_UnloadBot.localize,
                    retreat_pose=bench.tcp() + np.array([-0.03, 0.0, 0.13]),
                    confirm_view_fn=_UnloadBot.confirm,
                    route_fn=lambda _b, _legs: retreat_clear,
                    goto_fn=lambda _b, tgt, _r, tol: _drive(bench, tick, tgt, 1.0, tol=tol)[0],
                    post_check_fn=_UnloadBot.check,
                    state_machine=sm,
                    event_name="contact_push_unload",
                    role="red_block",
                )
            except Unresolved as exc:
                emit("unload_blocked", reason=str(exc), phase=sm.phase.value, can_regrasp=sm.can_regrasp())
                _hold(bench, tick, 1.0, SETTLE)
                return {
                    "solver_ok": False,
                    "diagnosis": "geometric_blocked_non_retreatable",
                    "contact_phase": sm.phase.value,
                    "can_regrasp": sm.can_regrasp(),
                    "retreat_clear": retreat_clear,
                }
            _hold(bench, tick, 1.0, SETTLE)
            return {
                "solver_ok": False,
                "diagnosis": "geometric_blocked_retreatable_unloaded",
                "contact_phase": sm.phase.value,
                "can_regrasp": sm.can_regrasp(),
                "retreat_clear": retreat_clear,
            }
        _hold(bench, tick, 1.0, 12)
        _drive(bench, tick, bench.tcp() + [-0.04, 0.0, 0.12], 1.0)
        _hold(bench, tick, 1.0, SETTLE)
        _park(bench,tick)
        rgb2, dep2, K2, T2 = bench.observe()
        red2 = _color_box_center(rgb2, dep2, K2, T2, "red", expected_half_h=0.024)
        ok = bool(red2 is not None and np.linalg.norm(red2["center"][:2] - pad["center"][:2]) < 0.055)
        return {"solver_ok": ok, "diagnosis": "pushed" if ok else "push_miss", "contact_phase": sm.phase.value}

    # 4. Sequence family (open drawer -> place red block inside -> release -> close drawer)
    if case.startswith("sequence_"):
        red = _color_box_center(rgb, depth, K, T, "red", z_min=0.01, z_max=0.22, expected_half_h=0.024)
        handle = _color_box_center(rgb, depth, K, T, "green", z_min=0.02, z_max=0.10, expected_half_h=0.010)
        if red is None or handle is None:
            return {"solver_ok": False, "diagnosis": "seq_unresolved", "contact_phase": sm.phase.value}
        # Shared hard check: payload height vs drawer front clearance (0.056 m lip + overhead margin)
        drawer_headroom_m = 0.088
        measured_h = float(red["height_m"])
        if measured_h > drawer_headroom_m:
            emit("blocked", stage="entry_sweep", reason=f"block height {measured_h:.3f}m > drawer clearance {drawer_headroom_m:.3f}m")
            return {"solver_ok": False, "diagnosis": "oversized_for_drawer", "measured_height_m": measured_h}
        hp = handle["center"].copy()
        # Step A: open drawer
        _drive(bench, tick, [hp[0], hp[1] + 0.02, hp[2] + 0.11], 1.0)
        _drive(bench, tick, [hp[0], hp[1] - 0.002, hp[2] - 0.004], 1.0, tol=0.006)
        _hold(bench, tick, 0.0, 22)
        _drive(bench, tick, [hp[0], hp[1] - 0.105, hp[2] - 0.004], 0.0, tol=0.008)
        _hold(bench, tick, 1.0, 16)
        _drive(bench, tick, bench.tcp() + [0, 0, 0.12], 1.0)
        _drive(bench, tick, [-0.14, -0.18, 0.22], 1.0)

        # Step B: re-observe open drawer handle & place red block inside cavity
        rgb_m, dep_m, Km, Tm = bench.observe()
        h_open = _color_box_center(rgb_m, dep_m, Km, Tm, "green", z_min=0.02, z_max=0.10, expected_half_h=0.010)
        if h_open is None:
            return {"solver_ok": False, "diagnosis": "open_handle_lost"}
        if hp[1]-h_open["center"][1] < .06:
            raise Unresolved("drawer_not_open")
        scene_state.record_fact("open(drawer)", True, ("drawer",), bench.steps)
        red = _red_view(bench)
        if red is None:
            raise Unresolved("payload_not_seen")
        cavity_xy = np.array([h_open["center"][0], h_open["center"][1] + 0.088])
        pick = red["center"].copy()
        drop = np.array([cavity_xy[0], cavity_xy[1], 0.056])
        _drive(bench, tick, [pick[0], pick[1], 0.16], 1.0)
        _drive(bench, tick, pick, 1.0, tol=0.005)
        _hold(bench, tick, 0.0, 24)
        _drive(bench, tick, [pick[0], pick[1], 0.18], 0.0)
        _drive(bench, tick, [drop[0], drop[1], 0.18], 0.0)
        _drive(bench, tick, drop, 0.0, tol=0.006)
        _hold(bench, tick, 1.0, 20)
        _drive(bench, tick, [drop[0], drop[1], 0.18], 1.0)
        _park(bench,tick)
        opened = _drawer_view(bench)
        if opened is None or hp[1]-opened[1] < .06:
            raise Unresolved("placement_not_observed")
        scene_state.record_fact("place:in(red_block,drawer)", True, ("red_block", "drawer"), bench.steps)
        # Step C: close drawer preserving containment fact
        scene_state.invalidate("drawer", reason="close_drawer", preserve_keys={"place:in(red_block,drawer)"})
        push_start = np.array([h_open["center"][0], h_open["center"][1] - 0.045, h_open["center"][2]])
        push_end = np.array([hp[0], hp[1] - 0.016, hp[2]])
        _drive(bench, tick, [push_start[0], push_start[1], 0.16], 0.0)
        _drive(bench, tick, push_start, 0.0, tol=0.006)
        _drive(bench, tick, push_end, 0.0, tol=0.006)
        _hold(bench, tick, 1.0, 12)
        _drive(bench, tick, [push_end[0], push_end[1] - 0.02, 0.16], 1.0)
        _hold(bench, tick, 1.0, SETTLE)
        _park(bench,tick)
        closed = _drawer_view(bench)
        ok = bool(closed is not None and np.linalg.norm(closed-hp) < .025 and scene_state.holds("place:in(red_block,drawer)"))
        return {"solver_ok": ok, "diagnosis": "sequenced" if ok else "containment_lost"}

    # 5. Trace family (ordered triangle trajectory)
    if case.startswith("trace_"):
        if case == "trace_neg_unreachable":
            pts = (np.array([0.85, 0.65, 0.15]), np.array([0.92, 0.65, 0.15]), np.array([0.88, 0.72, 0.15]))
        else:
            pts = (
                np.array([-0.08, -0.14, 0.14]),
                np.array([0.08, -0.14, 0.14]),
                np.array([0.00, -0.02, 0.14]),
                np.array([-0.08, -0.14, 0.14]),
            )
        cand = CandidateSpec(
            "tri_trace", "trace_loop", ("trace(triangle)",), ("tcp",), "linear_triangle",
            ((pts, np.eye(3)),), nominal_margin_m=0.02, apply_error_margin=True, require_cloud=False,
        )
        sel = select_candidate([cand], _WorkspaceRoute(bench.tcp(), reachable_fn=_in_ws), None,
                               caller="trace_loop", remaining_ticks=1500, emit=emit)
        if sel.chosen is None:
            return {"solver_ok": False, "diagnosis": sel.evaluations[0].rejection_stage}
        for v in pts:
            _drive(bench, tick, v, 1.0, tol=0.008, max_iters=140)
        _hold(bench, tick, 1.0, SETTLE)
        return {"solver_ok": True, "diagnosis": "traced", "vertices": [v.tolist() for v in pts]}

    # 6. Single-factor solver re-selection proofs
    if case == "swap_gripper_narrow":
        red = _color_box_center(rgb, depth, K, T, "red", expected_half_h=0.024)
        if red is None:
            return dict(solver_ok=False,diagnosis="unresolved_block")
        obj_w = max(red["span_xy"])
        span = bench.cap.gripper_span_m
        margin = span - obj_w
        cand = CandidateSpec(
            "pick_narrow", "block_transfer", ("place(red,target)",), ("red_obj",), "top_pick",
            (((red["center"],), np.eye(3)),), nominal_margin_m=margin, apply_error_margin=True,
            trans_err_m=0.002, tracking_err_m=0.002, discretization_err_m=0.001, require_cloud=False,
        )
        sel = select_candidate([cand], _WorkspaceRoute(bench.tcp(), reachable_fn=_in_ws), cloud,
                               caller="block_transfer", remaining_ticks=1500, emit=emit)
        return {"solver_ok": sel.chosen is not None, "diagnosis": "rejected_gripper_span" if sel.evaluations[0].rejection_stage=="margin_uncertainty" else "other", "span_m": span, "object_w_m": obj_w}

    if case in ("swap_obstacle_detour","transfer_direct"):
        _drive(bench,tick,[-.19,.12,.22],1.)
        rgb,depth,K,T = bench.observe()
        cloud = _scene_cloud(depth,K,T)
        emit("transit_view",camera="bench",points=len(cloud))
        red = _color_box_center(rgb, depth, K, T, "red", expected_half_h=0.024)
        pad = _color_box_center(rgb, depth, K, T, "blue", z_min=0.0005, z_max=0.02, expected_half_h=0.002)
        if red is None or pad is None:
            raise Unresolved("missing transfer target")
        p_pick = red["center"].copy()
        p_place = np.array([pad["center"][0], pad["center"][1], 0.032])
        c_low = CandidateSpec(
            "direct_low", "block_transfer", ("place(red,pad)",), ("red_obj",), "low_transit",
            (((p_pick + [0, 0, 0.06], p_place + [0, 0, 0.06]), np.eye(3)),),
            nominal_margin_m=0.03, apply_error_margin=True, require_cloud=True,
        )
        c_high = CandidateSpec(
            "high_arc", "block_transfer", ("place(red,pad)",), ("red_obj",), "high_transit",
            (((p_pick + [0, 0, 0.19], p_place + [0, 0, 0.19]), np.eye(3)),),
            nominal_margin_m=0.02, apply_error_margin=True, require_cloud=True,
        )

        def _sweep(spec):
            return _payload_sweep(cloud, *spec.legs[0][0])

        sel = select_candidate([c_low, c_high], _WorkspaceRoute(bench.tcp(), reachable_fn=_in_ws), cloud,
                               caller="block_transfer", remaining_ticks=1500, sweep_fn=_sweep, emit=emit)
        if sel.chosen is None:
            return {"solver_ok": False, "diagnosis": "no_clear_route"}
        chosen_z = 0.19 if sel.chosen.candidate.candidate_id == "high_arc" else 0.06
        _drive(bench, tick, p_pick + [0, 0, chosen_z], 1.0)
        _drive(bench, tick, p_pick, 1.0, tol=0.005)
        _hold(bench, tick, 0.0, 24)
        _drive(bench, tick, p_pick + [0, 0, chosen_z], 0.0)
        _drive(bench, tick, p_place + [0, 0, chosen_z], 0.0)
        _drive(bench, tick, p_place, 0.0, tol=0.005)
        _hold(bench, tick, 1.0, 20)
        _drive(bench, tick, p_place + [0, 0, chosen_z], 1.0)
        _hold(bench, tick, 1.0, SETTLE)
        _park(bench,tick)
        seen = _red_view(bench)
        ok=bool(seen is not None and np.linalg.norm(seen["center"][:2]-p_place[:2])<.045)
        return {"solver_ok": ok, "diagnosis": "placed" if ok else "unverified", "chosen_id": sel.chosen.candidate.candidate_id}

    raise ValueError(case)


def evaluate_ground_truth(bench: FamilyBench, trace: list[dict[str, Any]], native_info: dict[str, Any]) -> dict[str, Any]:
    case = bench.case
    red = bench.red_gt()
    blue = bench.blue_gt()
    slide = bench.drawer_slide_gt()
    if case not in EXPECT_REFUSAL and native_info.get("solver_ok") is not True:
        return dict(passed=False,reason="policy_unconfirmed")
    if case == "stack_pos":
        ok = bool(blue is not None and red[2] > blue[2] + 0.036 and np.linalg.norm(red[:2] - blue[:2]) < 0.030 and not bench.grasp_gt() and bench.has_contact("red_obj", "blue_base"))
        return {"passed": ok, "red_z": float(red[2]), "blue_z": float(blue[2]), "xy_err": float(np.linalg.norm(red[:2] - blue[:2]))}
    if case in ("stack_neg_offset", "stack_neg_occluded", "trace_neg_unreachable", "sequence_neg_oversized", "swap_gripper_narrow"):
        diagnosis = {"stack_neg_offset":"margin_uncertainty","stack_neg_occluded":"occluded_cubes",
                     "trace_neg_unreachable":"forward_ik","sequence_neg_oversized":"oversized_for_drawer",
                     "swap_gripper_narrow":"rejected_gripper_span"}[case]
        return dict(passed=not trace and not native_info["solver_ok"] and native_info.get("diagnosis")==diagnosis,
                    expected_reason=diagnosis,actual_reason=native_info.get("diagnosis"))
    if case == "joint_pos":
        ok = bool(slide is not None and slide >= 0.060 and not bench.grasp_gt())
        return {"passed": ok, "drawer_slide_m": slide}
    if case == "joint_neg_jammed":
        ok = bool(slide is not None and slide <= 0.010 and not native_info["solver_ok"] and native_info.get("contact_phase") == "stalled_or_blocked")
        return {"passed": ok, "drawer_slide_m": slide, "contact_phase": native_info.get("contact_phase")}
    if case == "contact_push_pos":
        xy_err = float(np.linalg.norm(red[:2] - bench.blue_start[:2]))
        ok = bool(xy_err < 0.055 and not bench.grasp_gt() and bench.tcp()[2] > 0.08)
        return {"passed": ok, "target_xy_err_m": xy_err}
    if case == "contact_push_retreatable":
        ok = bool(not native_info["solver_ok"] and native_info.get("contact_phase") == "empty_hand" and native_info.get("can_regrasp") is True and bench.tcp()[2] > 0.10 and red[0] < 0.055)
        return {"passed": ok, "contact_phase": native_info.get("contact_phase"), "retreat_tcp_z": float(bench.tcp()[2]), "red_x": float(red[0])}
    if case == "contact_push_non_retreatable":
        ok = bool(not trace and native_info.get("diagnosis")=="contact_entry_blocked" and not native_info["solver_ok"])
        return {"passed": ok, "contact_phase": native_info.get("contact_phase"), "can_regrasp": native_info.get("can_regrasp"), "red_x": float(red[0])}
    if case == "contact_push_post_contact_non_retreatable":
        red_disp_x = float(red[0] - (-0.04))
        lower_idx = next((i for i, t in enumerate(trace) if t["tcp"][2] < 0.05), None)
        post_lower_z = max((t["tcp"][2] for t in trace[lower_idx:]), default=1.0) if lower_idx is not None else 1.0
        ok = bool(
            len(trace) >= 50
            and lower_idx is not None
            and red_disp_x >= 0.005
            and not native_info["solver_ok"]
            and native_info.get("diagnosis") == "geometric_blocked_non_retreatable"
            and native_info.get("contact_phase") == "stalled_or_blocked"
            and native_info.get("can_regrasp") is False
            and native_info.get("retreat_clear") is False
            and post_lower_z < 0.075
        )
        return {
            "passed": ok,
            "red_disp_x_m": red_disp_x,
            "steps": len(trace),
            "lower_idx": lower_idx,
            "post_lower_max_tcp_z": post_lower_z,
            "contact_phase": native_info.get("contact_phase"),
            "can_regrasp": native_info.get("can_regrasp"),
            "overhead_pts": native_info.get("overhead_pts"),
        }
    if case == "sequence_pos":
        inside_y = abs(red[1] - 0.06) < 0.075 and abs(red[0] - 0.05) < 0.075
        placed_open = any(t["slide"] > .06 and abs(t["red"][1] - (.06-t["slide"])) < .044
                        and abs(t["red"][0]-.05)<.048 and t["red"][2]<.05
                        and t["width"]>=.9 and t["on_tray"] for t in trace)
        ok = bool(placed_open and slide is not None and abs(slide) <= 0.025 and inside_y and
                  not bench.grasp_gt() and all(t["on_tray"] for t in trace[-10:]))
        return {"passed": ok, "drawer_slide_m": slide, "red_xyz": red.tolist()}
    if case == "trace_pos":
        hits = _ordered_trace(trace)
        return dict(passed=len(hits)==4,ordered_hits=hits)
    if case in ("swap_obstacle_detour","transfer_direct"):
        xy_err = float(np.linalg.norm(red[:2] - bench.blue_start[:2]))
        expected = "high_arc" if case == "swap_obstacle_detour" else "direct_low"
        ok = bool(native_info.get("chosen_id") == expected and xy_err < 0.045 and not bench.grasp_gt())
        return {"passed": ok, "chosen_id": native_info.get("chosen_id"), "target_xy_err_m": xy_err}
    raise ValueError(case)


def run_phase(out_dir: Path, case: str, replay: bool) -> None:
    t0 = time.monotonic()
    bench = FamilyBench(case)
    plan_file = out_dir.parent / "plan.json"
    plan_snap = (
        json.loads(plan_file.read_text(encoding="utf-8")).get("snapshot_sha256")
        if plan_file.is_file()
        else None
    )
    meta: dict[str, Any] = {
        "case": case,
        "snapshot_sha256": plan_snap,
        "expect_refusal": case in EXPECT_REFUSAL,
        "replay": replay,
        "pid": os.getpid(),
        "period_s": PERIOD_S,
        "spec": asdict(bench.spec),
        "capability_source": bench.cap.envelope_source,
        "gripper_span_m": bench.cap.gripper_span_m,
    }
    trace: list[dict[str, Any]] = []
    out_log = (out_dir / ("replay.jsonl" if replay else "native.jsonl")).open("x", encoding="utf-8")

    def tick(u):
        bench.env.step(u)
        row = {"u": u.tolist(), "tcp": bench.tcp().tolist(), "red": bench.red_gt().tolist(), "slide": bench.drawer_slide_gt()}
        bench.steps += 1
        row.update(width=bench.aperture(), on_tray=bench.has_contact("red_obj","tray_floor"))
        trace.append(row)
        out_log.write(json.dumps(row) + "\n")

    try:
        if replay:
            initial = np.load(out_dir / "reset.npy")
            bench.restore(initial)
            meta["reset_error"] = float(np.max(abs(initial - bench.state())))
            native_rows = [json.loads(line) for line in (out_dir / "native.jsonl").open(encoding="utf-8") if line.strip()]
            native_meta = json.loads((out_dir / "native.json").read_text(encoding="utf-8"))
            max_drift = 0.0
            for nr in native_rows:
                tick(np.asarray(nr["u"], dtype=float))
                for key in ("tcp","red","slide","width"):
                    if nr[key] is not None:
                        err = float(np.linalg.norm(np.asarray(trace[-1][key])-np.asarray(nr[key])))
                        if not np.isfinite(err):
                            raise ValueError("nonfinite drift")
                        max_drift = max(max_drift,err)
            meta["max_state_error"] = max_drift
            meta["pid_isolated"] = meta["pid"] != native_meta["pid"]
            gt = evaluate_ground_truth(bench, trace, native_meta["policy"])
            meta["ground_truth"] = gt
            meta["passed"] = bool(
                gt["passed"] and native_meta["passed"] and meta["pid_isolated"]
                and meta["reset_error"] <= 1e-6 and meta["max_state_error"] <= 0.002
            )
        else:
            initial = bench.state()
            np.save(out_dir / "reset.npy", initial)
            with (out_dir / "events.jsonl").open("x", encoding="utf-8") as ev:
                def emit(name: str, **kw: Any):
                    ev.write(json.dumps({"event": name, "step": len(trace), **kw}, default=lambda v: v.tolist() if hasattr(v, "tolist") else str(v)) + "\n")
                try:
                    policy = run_policy(bench, tick, emit)
                except Unresolved as exc:
                    policy = dict(solver_ok=False,diagnosis=str(exc))
                    emit("blocked",reason=str(exc))
            gt = evaluate_ground_truth(bench, trace, policy)
            meta["policy"] = policy
            meta["ground_truth"] = gt
            meta["passed"] = bool(gt["passed"])
        meta["steps"] = len(trace)
        meta["seconds"] = round(time.monotonic() - t0, 3)
    finally:
        out_log.close()
        _write_json(out_dir / ("replay.json" if replay else "native.json"), meta)
        bench.env.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_name")
    p.add_argument("cases", nargs="+", choices=ALL_CASES)
    p.add_argument("--phase", choices=("native", "replay"))
    args = p.parse_args()
    root = ROOT / args.run_name
    if args.phase:
        run_phase(root / args.cases[0], args.cases[0], args.phase == "replay")
        return
    root.mkdir(parents=True, exist_ok=False)
    from vericap_program_pilot import snapshot

    from cap_harness.vericap.programs.recovery_audit import compute_snapshot_digest
    snapshot(root)
    code = (root/"code").resolve()
    _write_json(root / "plan.json", {"version": args.run_name, "snapshot_sha256":compute_snapshot_digest(code), "seed":101, "stage": "5.10-WP-E-families", "cases": list(args.cases), "period_s": PERIOD_S, "settle": SETTLE})
    env = dict(os.environ, PYTHONPATH=f"{code}/src:{code}/scripts")
    failed = 0
    for case in args.cases:
        cdir = root / case
        cdir.mkdir()
        for phase in ("native", "replay"):
            with (cdir / f"{phase}.log").open("xb") as logf:
                rc = subprocess.run(
                    [sys.executable, "-B", str(code/"scripts"/Path(__file__).name), args.run_name, case, "--phase", phase],
                    env=env, stdout=logf, stderr=subprocess.STDOUT, check=False,
                ).returncode
            if rc != 0:
                print(f"{case} {phase} FAILED rc={rc}", flush=True)
                failed += 1
                break
            data = json.loads((cdir / f"{phase}.json").read_text(encoding="utf-8"))
            print(f"{case} {phase} passed={data['passed']} steps={data['steps']} gt={data['ground_truth']}", flush=True)
            if not data["passed"]:
                failed += 1
    sys.exit(int(failed > 0))


if __name__ == "__main__":
    main()
