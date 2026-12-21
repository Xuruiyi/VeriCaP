"""Stage 5E-E3 main-solver cross-platform migration (MuJoCo / ManiSkill 3 / Panda / IIWA / UR5e / Gripper swap / Dual-arm).

Runs the SAME unified VeriCaP main solver (`solve_v5` + `verify_program` + `SkillRegistry`
+ `EmbodimentCapability`) strictly from public language instructions and public RGB-D
observations. The policy layer has ZERO access to `bench.block()` or `bench.grasp()`;
dual-arm handover computes the receiver grasp pose strictly from public RGB-D + measured
AttachmentHandoff and verifies secondary support via public gripper aperture before
releasing the giver. Independent fresh-process replay verifies simulator truth separately.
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
from types import SimpleNamespace
from typing import Any

import numpy as np
from vericap_calibrate_v5 import (
    BAR_CENTER,
    CUBE,
    HANDOVER_POS,
    LIMITS,
    TARGET,
    MuJoCoBench,
    PhysXBench,
    write,
)

from cap_harness.vericap.programs.author_backend import create_author_backend
from cap_harness.vericap.programs.capabilities import EmbodimentCapability
from cap_harness.vericap.programs.solver_v5 import SolverBlocked, solve_v5

ROOT = Path("validation-artifacts/vericap-programs/stage5-e3")
GUIDES = {
    "Panda_socket": dict(
        center=TARGET[:2] + [0.0008, 0.0], half=0.033, depth=0.014, stock_half=0.025, tracking=0.004
    ),
    "Panda_socket_offset": dict(
        center=TARGET[:2] + [0.014, 0.0], half=0.033, depth=0.014, stock_half=0.025, tracking=0.004
    ),
}

SHIFTED_CONFIGS: dict[str, dict[str, Any]] = {
    "Panda_shifted": {
        "robot": "Panda",
        "gripper": "PandaGripper",
        "start": np.array([0.04, -0.18, 0.025]),
        "target": np.array([-0.04, 0.06, 0.025]),
        "half_size": [0.025, 0.025, 0.025],
        "category": "shifted_pose",
    },
    "UR5e_Robotiq85_shifted": {
        "robot": "UR5e",
        "gripper": "Robotiq85Gripper",
        "start": np.array([-0.03, -0.17, 0.025]),
        "target": np.array([0.05, 0.04, 0.025]),
        "half_size": [0.025, 0.025, 0.025],
        "category": "gripper_swap_shifted_pose",
    },
    "Panda_tall_block": {
        "robot": "Panda",
        "gripper": "PandaGripper",
        "start": np.array([0.03, -0.17, 0.036]),
        "target": np.array([-0.05, 0.05, 0.036]),
        "half_size": [0.025, 0.025, 0.036],
        "category": "changed_size_and_target",
    },
    "UR5e_Robotiq85_compact_block": {
        "robot": "UR5e",
        "gripper": "Robotiq85Gripper",
        "start": np.array([-0.02, -0.16, 0.020]),
        "target": np.array([0.06, 0.05, 0.020]),
        "half_size": [0.021, 0.021, 0.020],
        "category": "changed_size_and_target_gripper_swap",
    },
}

DUAL_NEGATIVE_CONFIGS: dict[str, dict[str, Any]] = {
    "dual_handover_unsecured": {
        "receiver_approach_offset": np.array([0.0, 0.075, 0.0]),
        "spoof_receiver_aperture": None,
        "drop_receiver_probe_frame": False,
        "receiver_loose_grip": False,
        "receiver_probe_stroke_limit_m": None,
    },
    "dual_handover_spoofed_aperture": {
        "receiver_approach_offset": np.array([0.0, 0.075, 0.0]),
        "spoof_receiver_aperture": 0.50,
        "drop_receiver_probe_frame": False,
        "receiver_loose_grip": False,
        "receiver_probe_stroke_limit_m": None,
    },
    "dual_handover_probe_frame_missing": {
        "receiver_approach_offset": None,
        "spoof_receiver_aperture": None,
        "drop_receiver_probe_frame": True,
        "receiver_loose_grip": False,
        "receiver_probe_stroke_limit_m": None,
    },
    "dual_handover_aligned_unsecured": {
        "receiver_approach_offset": None,
        "spoof_receiver_aperture": 0.50,
        "drop_receiver_probe_frame": False,
        "receiver_loose_grip": True,
        "receiver_probe_stroke_limit_m": None,
    },
    "dual_handover_empty_stroke_limited": {
        "receiver_approach_offset": np.array([0.0, 0.075, 0.0]),
        "spoof_receiver_aperture": 0.50,
        "drop_receiver_probe_frame": False,
        "receiver_loose_grip": False,
        "receiver_probe_stroke_limit_m": 0.004,
    },
}


class MuJoCoGripperSwapBench(MuJoCoBench):
    """Self-built non-evaluation MuJoCo scene with configurable robot, native gripper, block size, and pose."""

    def __init__(
        self,
        robot_name: str,
        gripper_name: str,
        *,
        guide=None,
        start_pos: np.ndarray | None = None,
        half_size: list[float] | tuple[float, float, float] | None = None,
    ):
        import mujoco
        from robosuite.controllers import load_controller_config
        from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
        from robosuite.models.arenas import TableArena
        from robosuite.models.objects import BoxObject
        from robosuite.models.tasks import ManipulationTask

        from cap_harness.robosuite.codec import RobosuiteActionCodec, arm_spec, gripper_offsets

        block_half_size = [0.025, 0.025, 0.025] if half_size is None else [float(v) for v in half_size]
        block_start = np.asarray(CUBE if start_pos is None else start_pos, dtype=float)
        block_start = np.array([block_start[0], block_start[1], block_half_size[2]], dtype=float)

        class Bench(ManipulationEnv):
            def _load_model(self):
                super()._load_model()
                arena = TableArena()
                arena.set_camera(camera_name="bench", pos=[0, -0.14, 1.58], quat=[1, 0, 0, 0])
                if guide:
                    from xml.etree.ElementTree import SubElement

                    for i in range(4):
                        axis = i // 2
                        xy = guide["center"].copy()
                        xy[axis] += (-1 if i % 2 else 1) * (guide["half"] + 0.003)
                        size = [guide["half"] + 0.006] * 2
                        size[axis] = 0.003
                        h = guide["depth"] / 2
                        SubElement(
                            arena.worldbody,
                            "geom",
                            name=f"socket_wall_{i}",
                            type="box",
                            pos=" ".join(map(str, [*xy, 0.8 + h])),
                            size=" ".join(map(str, [*size, h])),
                            group="1",
                            rgba="0.1 0.2 0.8 1",
                        )
                self.block = BoxObject(
                    name="probe",
                    size=block_half_size,
                    rgba=[1.0, 0.025, 0.025, 1.0],
                    density=180,
                )
                self.robots[0].robot_model.set_base_xpos([-0.50, 0.0, 0.0])
                self.model = ManipulationTask(arena, [self.robots[0].robot_model], [self.block])

            def _reset_internal(self):
                super()._reset_internal()
                self.sim.data.set_joint_qpos(
                    self.block.joints[0],
                    np.r_[block_start + [0.0, 0.0, 0.8], 1.0, 0.0, 0.0, 0.0],
                )

            def reward(self, action=None):
                return 0.0

            def _check_success(self):
                return False

        np.random.seed(53)
        self.dual = False
        self.kind = f"{robot_name}_{gripper_name}"
        self.half_height = float(block_half_size[2])
        self.block_half_size = tuple(block_half_size)
        self.env = Bench(
            [robot_name],
            controller_configs=load_controller_config(default_controller="JOINT_POSITION"),
            gripper_types=gripper_name,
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
        self.names = ("primary",)
        self.codec = RobosuiteActionCodec(
            self.names,
            arm_action_dimensions=[s.width for s in self.specs],
            action_spec=self.env.action_spec,
        )
        self.origin = np.array([0.0, 0.0, 0.8])
        self.mj = mujoco
        self.m, self.d = self.sim.model._model, self.sim.data._data
        self.fields = mujoco.mjtState.mjSTATE_INTEGRATION


class PublicPlatformBot:
    """Strictly public policy facade passed into `solve_v5`.

    Holds NO references to simulator ground-truth methods (`block()`, `grasp()`, `state()`).
    Only public RGB-D observations, proprioception (tcp, joints, aperture), IK, and action
    encoding cross into the solver.
    """

    def __init__(
        self,
        *,
        observe_fn,
        tcp_fn,
        joints_fn,
        aperture_fn,
        goal_fn,
        encode_fn,
        tick_fn,
        capability: EmbodimentCapability,
        half_height: float,
        dual: bool,
        events_stream,
        target_zone: np.ndarray,
        handover_zone: np.ndarray,
        max_steps: int = 2200,
        gripper_type: str = "PandaGripper",
        receiver_approach_offset: np.ndarray | None = None,
        spoof_receiver_aperture: float | None = None,
        drop_primary_probe_frame: bool = False,
        drop_receiver_probe_frame: bool = False,
        receiver_loose_grip: bool = False,
        receiver_probe_stroke_limit_m: float | None = None,
    ):
        self._observe = observe_fn
        self._tcp = tcp_fn
        self._joints = joints_fn
        self._aperture = aperture_fn
        self._goal = goal_fn
        self._encode = encode_fn
        self._tick = tick_fn
        self.capability = capability
        self.half_height = float(half_height)
        self.dual = bool(dual)
        self._events = events_stream
        self.target_zone = np.asarray(target_zone, dtype=float)
        self.handover_zone = np.asarray(handover_zone, dtype=float)
        self.settle_ticks = int(LIMITS["settle_ticks"])
        self.target_radius = float(LIMITS["target_radius_m"])
        self.receiver_approach_offset = (
            None if receiver_approach_offset is None else np.asarray(receiver_approach_offset, dtype=float)
        )
        self.spoof_receiver_aperture = spoof_receiver_aperture
        self.drop_primary_probe_frame = bool(drop_primary_probe_frame)
        self._drop_receiver_probe_frame = bool(drop_receiver_probe_frame)
        self.receiver_loose_grip = bool(receiver_loose_grip)
        self.receiver_probe_stroke_limit_m = receiver_probe_stroke_limit_m
        self.limit = int(max_steps)
        self.steps = 0
        self.gripper_type = gripper_type
        self.route_log: list[dict[str, Any]] = []
        self.public_measurements: dict[str, Any] = {}

    @property
    def p(self) -> np.ndarray:
        return self._tcp(0)

    @property
    def R(self) -> np.ndarray:
        return np.eye(3)

    @property
    def q(self) -> np.ndarray:
        return self._joints(0)

    @property
    def width(self) -> float:
        return float(self._aperture(0))

    def tcp(self, arm_i: int = 0) -> np.ndarray:
        return self._tcp(arm_i)

    def joints(self, arm_i: int = 0) -> np.ndarray:
        return self._joints(arm_i)

    def aperture(self, arm_i: int = 0) -> float:
        return float(self._aperture(arm_i))

    def event(self, name: str, **kw: Any) -> None:
        row = {"event": name, "step": self.steps, **kw}
        self._events.write(
            json.dumps(row, default=lambda v: v.tolist() if hasattr(v, "tolist") else str(v))
            + "\n"
        )
        self._events.flush()

    def observe(self, camera: str = "bench"):
        if camera=="receiver_probe" and self._drop_receiver_probe_frame:
            self.event("frame_missing",camera=camera)
            return None
        rgb, depth, K, T = self._observe()
        self.event("observe", camera=camera)
        return SimpleNamespace(rgb=rgb, depth=depth, K=K, T=T)

    def hold(self, ticks: int = 5) -> None:
        self.hold_arm(grip0=1.0, grip1=1.0, ticks=ticks)

    def hold_arm(
        self,
        *,
        grip0: float = 1.0,
        grip1: float = 1.0,
        ticks: int = 5,
        q0_override: np.ndarray | None = None,
        q1_override: np.ndarray | None = None,
    ) -> None:
        q0 = self._joints(0) if q0_override is None else q0_override
        q1 = (self._joints(1) if q1_override is None else q1_override) if self.dual else None
        for _ in range(ticks):
            self._step(self._encode(q0, grip0, q1, grip1))

    def _step(self, u: np.ndarray) -> None:
        self._tick(u)
        self.steps += 1

    def drive(
        self,
        target: np.ndarray,
        grip: float,
        *,
        arm_i: int = 0,
        other_q: np.ndarray | None = None,
        other_grip: float = 1.0,
        tol: float = 0.004,
        max_iters: int = 220,
    ) -> None:
        for _ in range(max_iters):
            err = float(np.linalg.norm(self._tcp(arm_i) - target))
            if err < tol:
                break
            if arm_i == 0:
                q0 = self._goal(target, 0)
                u = self._encode(q0, grip, other_q, other_grip)
            else:
                q1 = self._goal(target, 1)
                q0 = self._joints(0) if other_q is None else other_q
                u = self._encode(q0, other_grip, q1, grip)
            self._step(u)
        err = float(np.linalg.norm(self._tcp(arm_i) - target))
        self.route_log.append(
            dict(arm=arm_i, step=self.steps, target=target.tolist(), tcp=self._tcp(arm_i).tolist(), error=err)
        )
        if err > LIMITS["tcp_m"] and max_iters >= 40:
            raise SolverBlocked(
                f"arm {arm_i} unreachable target (err={err:.4f}m)",
                category="geometric_conflict",
            )


def _make_bench(kind: str, cfg=None, guide=None):
    if cfg is not None:
        if guide is not None:
            return (MuJoCoGripperSwapBench("Panda", "PandaGripper", start_pos=cfg["start"], guide=guide),
                    "Robosuite/MuJoCo_CPU+OSMesa", "PandaGripper", "axial_insertion", np.array(cfg["target"]))
        if kind == "PhysX":
            return (PhysXBench(start=cfg["start"]), "ManiSkill3/SAPIEN/PhysX_CPU+Vulkan",
                    "PandaGripper", "migration", np.array(cfg["target"]))
        dual = kind.startswith("dual_handover")
        return (MuJoCoBench("dual_handover" if dual else kind, start=cfg["start"]),
                "Robosuite/MuJoCo_CPU+OSMesa", "PandaGripper",
                "dual_arm" if dual else "migration", np.array(cfg["handover" if dual else "target"]))
    if kind in GUIDES:
        return (MuJoCoGripperSwapBench("Panda","PandaGripper",guide=GUIDES[kind]),"Robosuite/MuJoCo_CPU+OSMesa",
                "PandaGripper","axial_insertion",TARGET)
    if kind == "PhysX_compact":
        return (PhysXBench(half_size=.022), "ManiSkill3/SAPIEN/PhysX_CPU+Vulkan",
                "PandaGripper", "changed_size_and_target", np.array([.035, .025, .022]))
    if kind == "PhysX":
        return PhysXBench(), "ManiSkill3/SAPIEN/PhysX_CPU+Vulkan", "PandaGripper", "migration", TARGET
    if kind == "UR5e_Robotiq85":
        return (
            MuJoCoGripperSwapBench("UR5e", "Robotiq85Gripper"),
            "Robosuite/MuJoCo_CPU+OSMesa",
            "Robotiq85Gripper",
            "gripper_swap",
            TARGET,
        )
    if kind in SHIFTED_CONFIGS:
        cfg = SHIFTED_CONFIGS[kind]
        return (
            MuJoCoGripperSwapBench(
                cfg["robot"],
                cfg["gripper"],
                start_pos=cfg["start"],
                half_size=cfg.get("half_size"),
            ),
            "Robosuite/MuJoCo_CPU+OSMesa",
            cfg["gripper"],
            cfg["category"],
            cfg["target"],
        )
    if kind == "dual_handover" or kind in DUAL_NEGATIVE_CONFIGS:
        return (
            MuJoCoBench("dual_handover"),
            "Robosuite/MuJoCo_CPU+OSMesa",
            "PandaGripper",
            "dual_arm_negative" if kind != "dual_handover" else "dual_arm",
            TARGET,
        )
    return MuJoCoBench(kind), "Robosuite/MuJoCo_CPU+OSMesa", "PandaGripper", "migration", TARGET


def run_trial(path: Path, kind: str, replay: bool, planner: str = "v5") -> None:
    start = time.monotonic()
    from vericap_platform_design import assignment, check_xyz

    cfg = assignment(path, kind, replay)
    guide = GUIDES.get(kind)
    if cfg and guide:
        guide = dict(guide, center=np.asarray(cfg["target"][:2]) + cfg["offset"])
    bench, backend_label, gripper_label, category, target_zone = _make_bench(kind, cfg, guide)
    dual = kind.startswith("dual_handover")
    expect_refusal = kind in DUAL_NEGATIVE_CONFIGS or kind=="Panda_socket_offset"
    instruction = (
        "Hand over the red bar to the secondary arm"
        if dual
        else "Put the red block in the square socket" if guide else "Put the red block on the target zone"
    )
    meta: dict[str, Any] = dict(
        kind=kind,
        category=category,
        gripper=gripper_label,
        instruction=instruction,
        planner=planner,
        solver="solve_v5",
        modular_shared_components=True,
        policy_ground_truth_access=False,
        expect_refusal=expect_refusal,
        assignment=cfg,
        target_zone=target_zone.tolist(),
        task="dual_arm_handover"
        if dual
        else "guided_insertion"
        if guide
        else "pick_transport_release_retreat",
        guide=guide,
        backend=backend_label,
        replay=replay,
        specs=[asdict(s) for s in bench.specs],
        jaw=bench.offsets,
    )
    out_base = path / ("replay" if replay else "native")
    log = out_base.with_suffix(".jsonl").open("x")
    controls = []
    worst_joint_excess = 0.0

    insertion_trace = []

    def insertion_check():
        if expect_refusal:
            return (
                not controls
                and abs(guide["center"][0] - target_zone[0]) + bench.half_height > guide["half"]
            )
        return (
            len(insertion_trace) >= 10
            and not any(r["wall_hit"] for r in insertion_trace)
            and any(r["loaded_entry"] for r in insertion_trace)
            and all(r["seated"] for r in insertion_trace[-10:])
        )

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
        if guide:
            pairs = [{bench.m.geom(g).name for g in (c.geom1, c.geom2)} for c in bench.d.contact]
            hit = any(any(n.startswith("socket_wall") for n in pair) for pair in pairs)
            supported = any(
                "table_collision" in pair and any(n.startswith("probe") for n in pair)
                for pair in pairs
            )
            block = bench.block()
            inside = np.max(abs(block[:2] - guide["center"])) + bench.half_height < guide["half"]
            entry = inside and block[2] - bench.half_height < guide["depth"] and bench.grasp()
            seated = (
                inside
                and supported
                and not bench.grasp()
                and bench.aperture() > 0.7
                and bench.tcp()[2] - block[2] >= 0.08
            )
            insertion_trace.append(
                dict(wall_hit=hit, loaded_entry=bool(entry), seated=bool(seated))
            )
        print(
            json.dumps(
                dict(
                    u=u,
                    socket=insertion_trace[-1] if guide else None,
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

    try:
        if cfg:
            check_xyz(bench.block(), cfg["start"])
        if replay:
            initial = np.load(path / "reset.npy")
            bench.restore(initial)
            meta["reset_error"] = float(np.max(abs(initial - bench.state())))
            with (path / "native.jsonl").open() as f:
                trace = [json.loads(line) for line in f]
            errors = []
            max_lift_z = 0.0
            overlap_seen = False
            for row in trace:
                tick(np.array(row["u"], dtype=np.float32 if kind.startswith("PhysX") else float))
                blk = bench.block()
                errors.append(float(np.linalg.norm(blk - row["cube"])))
                max_lift_z = max(max_lift_z, float(blk[2]))
                if dual and bench.grasp(0) and bench.grasp(1):
                    overlap_seen = True
            meta["replay_error"] = float(max(errors)) if errors else 0.0
            meta["max_lift_z_m"] = max_lift_z
            native = json.loads((path / "native.json").read_text())
            if guide:
                final_ok=bool(insertion_check() and (expect_refusal or max_lift_z>=bench.half_height+LIMITS["lift_min_m"]))
            elif dual and expect_refusal:
                final_ok = bool(
                    bench.grasp(0)
                    and not bench.grasp(1)
                    and bench.block()[2] >= 0.14
                    and native.get("public_measurements", {}).get("giver_release_refused") is True
                )
                meta["primary_retained_replayed"] = bool(bench.grasp(0))
                meta["receiver_rejected_replayed"] = bool(not bench.grasp(1))
            elif dual:
                final_ok = bool(
                    overlap_seen
                    and bench.grasp(1)
                    and not bench.grasp(0)
                    and bench.block()[2] >= 0.14
                )
                meta["dual_support_overlap_replayed"] = overlap_seen
            else:
                xy_err = float(np.linalg.norm(bench.block()[:2] - target_zone[:2]))
                final_ok = bool(
                    max_lift_z >= bench.half_height + LIMITS["lift_min_m"]
                    and xy_err < LIMITS["target_radius_m"]
                    and bench.block()[2] < bench.half_height + 0.020
                    and not bench.grasp(0)
                )
                meta["target_xy_error_m"] = xy_err
            meta["final_replay_check"] = final_ok
            meta["passed"] = bool(
                native["passed"]
                and native["jaw"] == meta["jaw"]
                and meta["reset_error"] <= LIMITS["reset"]
                and meta["replay_error"] <= LIMITS["replay_m"]
                and final_ok
            )
        else:
            initial = bench.state()
            np.save(path / "reset.npy", initial)
            # Save initial public view & measure initial projection accuracy ONLY in evaluator metadata
            rgb0, depth0, K0, T0 = bench.observe()
            np.savez_compressed(path / "view.npz", rgb=rgb0, depth=depth0, K=K0, T=T0)
            start_gt = bench.block()

            prims = ["joint_position", "cartesian_path", "gripper_binary"]
            if dual:
                prims.append("dual_arm")
            if guide:
                prims.append("axial_guide")
            cap = EmbodimentCapability(
                arm_spec=bench.specs[0],
                max_joint_step_rad=0.05,
                ik_solver=bench.goal,
                supported_primitives=tuple(prims),
            )
            with (path / "events.jsonl").open("x") as ev_stream:
                # Pass ONLY public callables into PublicPlatformBot (no bench, no block(), no grasp()!)
                neg_cfg = DUAL_NEGATIVE_CONFIGS.get(kind, {})
                bot = PublicPlatformBot(
                    observe_fn=bench.observe,
                    tcp_fn=bench.tcp,
                    joints_fn=bench.joints,
                    aperture_fn=bench.aperture,
                    goal_fn=bench.goal,
                    encode_fn=bench.encode,
                    tick_fn=tick,
                    capability=cap,
                    half_height=bench.half_height,
                    dual=dual,
                    events_stream=ev_stream,
                    target_zone=target_zone,
                    handover_zone=target_zone if cfg and dual else HANDOVER_POS,
                    gripper_type=gripper_label,
                    receiver_approach_offset=neg_cfg.get("receiver_approach_offset"),
                    spoof_receiver_aperture=neg_cfg.get("spoof_receiver_aperture"),
                    drop_receiver_probe_frame=bool(neg_cfg.get("drop_receiver_probe_frame", False)),
                    receiver_loose_grip=bool(neg_cfg.get("receiver_loose_grip", False)),
                    receiver_probe_stroke_limit_m=neg_cfg.get("receiver_probe_stroke_limit_m"),
                )
                # Publish only nominal manufacturing bounds and servo tolerance.
                # The aperture pose and size come from the current camera.
                if guide:
                    bot.guide=dict(stock_half=.025,tracking=.004)
                author = create_author_backend(planner)
                solver_ok = solve_v5(
                    bot,
                    instruction,
                    author,
                    capability=cap,
                    allow_model_recovery=False,
                )

            # Evaluator-only post-run ground truth checks
            end_gt = bench.block()
            pub_init = np.asarray(
                bot.public_measurements.get("initial_rgbd_center", start_gt), dtype=float
            )
            proj_err = float(np.linalg.norm(pub_init - start_gt))
            meta.update(
                solver_ok=bool(solver_ok),
                start=start_gt,
                measured=pub_init,
                projection_error=proj_err,
                public_measurements=bot.public_measurements,
                route=bot.route_log,
            )
            if guide:
                expected=not solver_ok and bot.public_measurements.get("rejected_before_pick") if expect_refusal else solver_ok
                meta["passed"]=bool(expected and insertion_check() and proj_err<=LIMITS["projection_m"])
            elif dual and expect_refusal:
                primary_holds = bool(bench.grasp(0))
                receiver_holds = bool(bench.grasp(1))
                refused = bool(bot.public_measurements.get("giver_release_refused"))
                meta.update(
                    primary_holds=primary_holds,
                    receiver_holds=receiver_holds,
                    giver_release_refused=refused,
                    final_height_m=float(end_gt[2]),
                )
                meta["passed"] = bool(
                    (not solver_ok)
                    and refused
                    and primary_holds
                    and (not receiver_holds)
                    and end_gt[2] >= 0.14
                    and proj_err <= LIMITS["projection_m"]
                )
            elif dual:
                receiver_holds = bool(bench.grasp(1))
                giver_clear = bool(not bench.grasp(0))
                meta.update(
                    receiver_holds=receiver_holds,
                    giver_clear=giver_clear,
                    final_height_m=float(end_gt[2]),
                )
                meta["passed"] = bool(
                    solver_ok
                    and receiver_holds
                    and giver_clear
                    and end_gt[2] >= 0.14
                    and proj_err <= LIMITS["projection_m"]
                )
            else:
                xy_err = float(np.linalg.norm(end_gt[:2] - target_zone[:2]))
                released = not bench.grasp(0)
                retreat_clear = float(bench.tcp(0)[2] - end_gt[2])
                meta.update(
                    target_xy_error_m=xy_err,
                    released=bool(released),
                    retreat_clearance_m=retreat_clear,
                )
                meta["passed"] = bool(
                    solver_ok
                    and xy_err < LIMITS["target_radius_m"]
                    and end_gt[2] < bench.half_height + 0.020
                    and released
                    and retreat_clear >= 0.08
                    and proj_err <= LIMITS["projection_m"]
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
        choices=[
            *GUIDES,
            "Panda",
            "IIWA",
            "UR5e",
            "UR5e_Robotiq85",
            "Panda_shifted",
            "UR5e_Robotiq85_shifted",
            "Panda_tall_block",
            "UR5e_Robotiq85_compact_block",
            "dual_handover",
            "dual_handover_unsecured",
            "dual_handover_spoofed_aperture",
            "dual_handover_probe_frame_missing",
            "dual_handover_aligned_unsecured",
            "dual_handover_empty_stroke_limited",
            "PhysX",
            "PhysX_compact",
        ],
    )
    p.add_argument("--planner", default="v5")
    p.add_argument("--phase", choices=("native", "replay"))
    args = p.parse_args()
    if not args.name.isidentifier():
        p.error("invalid name")
    out = ROOT / args.name
    if args.phase:
        run_trial(out / args.kinds[0], args.kinds[0], args.phase == "replay", planner=args.planner)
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
            stage="5E-E3-main-solver",
            argv=sys.argv,
            kinds=args.kinds,
            guides={k:GUIDES[k] for k in args.kinds if k in GUIDES},
            planner=args.planner,
            seed=53,
            Hz=20,
            limits=LIMITS,
            cube=CUBE,
            target=TARGET,
            bar_center=BAR_CENTER,
            handover_pos=HANDOVER_POS,
            policy_ground_truth_access=False,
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
                        "--planner",
                        args.planner,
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
            print(
                kind,
                phase,
                "passed=",
                data["passed"],
                "steps=",
                data["steps"],
                "end=",
                data["end"],
                flush=True,
            )
            if not data["passed"]:
                failed += 1
    sys.exit(int(failed > 0))


if __name__ == "__main__":
    main()
