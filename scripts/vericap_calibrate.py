"""Seeded, non-benchmark table. Separate native and replay processes."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from cap_harness.contracts import ArmCommand, Pose, RobotAction, RobotState
from cap_harness.robosuite.codec import RobosuiteActionCodec, arm_spec, gripper_offsets, opening
from cap_harness.vericap.programs.calibration import Possession, locate, push_path

ROOT = Path("validation-artifacts/vericap-programs/refactor")
CUBE = np.array([0.0, -0.14, 0.025])
TARGET = CUBE + [0.0, 0.1, 0.0]
LIMITS = dict(
    reset=1e-6,
    replay_m=0.002,
    projection_m=0.009,
    tcp_m=0.009,
    hold_m=0.006,
    min_stroke=0.60,
    target_radius_m=0.035,
    joint_rad=0.005,
)


def write(file, data):
    with file.open("x") as f:
        json.dump(data, f, default=lambda v: v.tolist(), indent=2, allow_nan=False)


class Table:
    def __init__(self, kind):
        import mujoco
        from robosuite.controllers import load_controller_config
        from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
        from robosuite.models.arenas import TableArena
        from robosuite.models.objects import BoxObject
        from robosuite.models.tasks import ManipulationTask

        class Bench(ManipulationEnv):
            def _load_model(self):
                super()._load_model()
                arena = TableArena()
                if kind == "Panda_channel":
                    from robosuite.utils.mjcf_utils import new_geom

                    for side in (-1, 1):
                        arena.worldbody.append(new_geom(
                            name=f"rail_{side}", type="box", size=[.006, .055, .023],
                            pos=[side * .042, -.035, .823], rgba=[.2, .3, .7, 1.],
                        ))
                arena.set_camera(camera_name="bench", pos=[0, -0.14, 1.58], quat=[1, 0, 0, 0])
                self.block = BoxObject(
                    name="probe", size=[0.025] * 3, rgba=[1.0, 0.025, 0.025, 1.0]
                )
                for i, robot in enumerate(self.robots):
                    robot.robot_model.set_base_xpos([0.5, 0.32, 0.0] if i else [-0.50, 0.0, 0.0])
                    if i:
                        robot.robot_model.set_base_ori([0.0, 0.0, np.pi])
                self.model = ManipulationTask(
                    arena, [r.robot_model for r in self.robots], [self.block]
                )

            def _reset_internal(self):
                super()._reset_internal()
                self.sim.data.set_joint_qpos(
                    self.block.joints[0], np.r_[CUBE + [0.0, 0.0, 0.8], 1.0, 0.0, 0.0, 0.0]
                )

            def reward(self, action=None):
                return 0.0

            def _check_success(self):
                return False

        np.random.seed(37)
        robot = "Panda" if kind in ("Panda_channel", "Panda_free") else kind
        robots = ["Panda", "Panda"] if kind == "dual" else [robot]
        self.env = Bench(
            robots,
            controller_configs=load_controller_config(default_controller="JOINT_POSITION"),
            gripper_types="PandaGripper",
            initialization_noise=None,
            use_camera_obs=False,
            has_offscreen_renderer=True,
            hard_reset=False,
            horizon=2000,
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
        self.site = self.env.robots[0].gripper.important_sites["grip_site"]
        self.qindices = self.env.robots[0]._ref_joint_pos_indexes
        self.pad = 0.01

    def state(self):
        state = np.empty(self.mj.mj_stateSize(self.m, self.fields))
        self.mj.mj_getState(self.m, self.d, state, self.fields)
        return state

    def restore(self, x):
        self.mj.mj_setState(self.m, self.d, x, self.fields)
        self.sim.forward()

    def joints(self):
        return self.d.qpos[self.qindices].copy()

    def tcp(self, i=0):
        site = self.env.robots[i].gripper.important_sites["grip_site"]
        return self.sim.data.get_site_xpos(site).copy() - self.origin

    def block(self):
        return self.sim.data.get_body_xpos(self.env.block.root_body).copy() - self.origin

    def observe(self):
        from cap_harness.robosuite.adapter import _metric_depth

        sim = self.sim
        rgb, depth = sim.render(320, 320, camera_name="bench", depth=True)
        T = np.eye(4)
        T[:3, :3] = sim.data.get_camera_xmat("bench").reshape(3, 3) @ np.diag([1, -1, -1])
        T[:3, 3] = sim.data.get_camera_xpos("bench") - self.origin
        f = 160 / np.tan(np.deg2rad(sim.model.cam_fovy[sim.model.camera_name2id("bench")]) / 2)
        return (
            rgb[::-1],
            _metric_depth(sim, depth[::-1]),
            np.array([[f, 0, 160], [0, f, 160], [0, 0, 1]]),
            T,
        )

    def aperture(self):
        robot = self.env.robots[0]
        return opening(robot, self.d.qpos[robot._ref_gripper_joint_pos_indexes])

    def goal(self, xyz):
        # Differential IK from the installed model. Keep tool Z downward, leave yaw free.
        data = self.sim.data
        idx = self.env.robots[0]._ref_joint_vel_indexes
        jp = data.get_site_jacp(self.site).reshape(3, -1)[:, idx]
        jr = data.get_site_jacr(self.site).reshape(3, -1)[:, idx]
        z = data.get_site_xmat(self.site).reshape(3, 3)[:, 2]
        J = np.vstack([jp, 0.18 * jr[:2]])
        error = np.r_[xyz - self.tcp(), 0.18 * np.cross(z, [0.0, 0.0, -1.0])[:2]]
        dq = J.T @ np.linalg.solve(J @ J.T + 0.0001 * np.eye(5), error)
        q = self.joints()
        bounds = np.array(self.specs[0].limits)
        return np.clip(
            q + dq * min(1.0, 0.05 / max(1e-8, np.max(abs(dq)))),
            bounds[:, 0] + 0.01,
            bounds[:, 1] - 0.01,
        )

    def encode(self, q, grip, other=None):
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
        cmds = {"primary": ArmCommand("joint_position", q, grip, arm_spec=self.specs[0])}
        if other is not None:
            cmds["secondary"] = ArmCommand("joint_position", other, 1.0, arm_spec=self.specs[1])
        return self.codec.encode(RobotAction(cmds), state)

    def step(self, action):
        self.env.step(action)

    def grasp(self):
        return self.env._check_grasp(self.env.robots[0].gripper, self.env.block)


class PhysX:
    def __init__(self):
        from mani_skill.agents.controllers.utils.kinematics import Kinematics
        from mani_skill.envs.tasks.empty_env import EmptyEnv
        from mani_skill.sensors.camera import CameraConfig
        from mani_skill.utils import sapien_utils
        from mani_skill.utils.building import actors
        import sapien
        import torch

        from cap_harness.arm_spec import ArmSpec

        class Bench(EmptyEnv):
            @property
            def _default_sensor_configs(self):
                pose = sapien_utils.look_at(
                    [0.5, -0.14, 0.78], [0.50, -0.14, 0.0], up=[0.0, 1.0, 0.0]
                )
                return [CameraConfig("bench", pose, 320, 320, np.pi / 4, 0.01, 5.0)]

            def _load_scene(self, options):
                super()._load_scene(options)
                self.probe = actors.build_cube(
                    self.scene,
                    0.025,
                    [1.0, 0.025, 0.025, 1.0],
                    "probe",
                    initial_pose=sapien.Pose(CUBE + [0.5, 0.0, 0.0]),
                )

            def _initialize_episode(self, env_idx, options):
                self.agent.reset(self.agent.keyframes["rest"].qpos)

        self.env = Bench(
            obs_mode="rgbd",
            sim_backend="physx_cpu",
            render_backend="sapien_cuda",
            control_mode="pd_joint_pos",
        )
        self.obs, _ = self.env.reset(seed=37)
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
        self.pad = 0.01
        self.offsets = [7]

    def state(self):
        return self.env.get_state().numpy().copy()

    def restore(self, x):
        import torch

        self.env.set_state(torch.from_numpy(x.copy()))

    def tcp(self):
        return self.agent.tcp.pose.p[0].numpy() - self.origin

    def joints(self):
        return self.agent.robot.get_qpos()[0, :7].numpy().copy()

    def block(self):
        return self.env.probe.pose.p[0].numpy() - self.origin

    def aperture(self):
        return self.agent.robot.get_qpos()[0, 7].item() / 0.04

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

    def goal(self, xyz):
        import sapien

        q = self.agent.robot.get_qpos()[0].numpy()
        pose = sapien.Pose(xyz + self.origin, self.agent.tcp.pose.q[0].numpy())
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

    def encode(self, q, grip, other=None):
        if other is not None:
            raise ValueError("single robot")
        return np.r_[q, self.specs[0].grip(grip)].astype(np.float32)

    def step(self, action):
        self.obs = self.env.step(action)[0]


def contact_evidence(bench):
    body = bench.m.body(bench.env.block.root_body).id
    forward, upward, fingers = 0., 0., False
    for i, c in enumerate(bench.d.contact):
        first, second = bench.m.geom_bodyid[[c.geom1, c.geom2]]
        if body not in (first, second):
            continue
        sign, other = (-1, c.geom2) if first == body else (1, c.geom1)
        wrench = np.zeros(6)
        bench.mj.mj_contactForce(bench.m, bench.d, i, wrench)
        force = sign * (c.frame.reshape(3, 3).T @ wrench[:3])
        name = bench.m.body(bench.m.geom_bodyid[other]).name + "/" + bench.m.geom(other).name
        if "table" in name:
            upward += float(force[2])
        if "finger" in name or "gripper" in name:
            fingers = True
            forward += float(force[1])
    rotation = bench.d.xmat[body].reshape(3, 3)
    extent = abs(rotation) @ np.full(3, .025)
    xyz = bench.block()
    return dict(push_n=forward, table_n=upward, released=not fingers,
                in_slot=bool(abs(xyz[0]) + extent[0] <= .036 and
                             xyz[1] - extent[1] >= -.09 and xyz[1] + extent[1] <= .02))


def trial(path, kind, replay):
    start = time.monotonic()
    bench = PhysX() if kind == "PhysX" else Table(kind)
    dual = kind == "dual"
    meta = dict(kind=kind, replay=replay, specs=[asdict(s) for s in bench.specs], jaw=bench.offsets)
    file = path / ("replay" if replay else "native")
    log = file.with_suffix(".jsonl").open("x")
    contacts = []
    guided = kind in ("Panda_channel", "Panda_free")
    controls = []
    worst = 0.0

    def tick(u):
        nonlocal worst
        bench.step(u)
        q = bench.joints()
        low, high = np.array(bench.specs[0].limits).T
        worst = max(worst, float(max(np.max(q - high), np.max(low - q))))
        controls.append(u)
        if guided:
            contacts.append(contact_evidence(bench))
        print(
            json.dumps(
                dict(
                    **(contacts[-1] if guided else {}),
                    u=u,
                    tcp=bench.tcp(),
                    q=q,
                    jaw=bench.aperture(),
                    cube=bench.block(),
                    secondary=bench.tcp(1) if dual else None,
                ),
                default=lambda x: x.tolist(),
            ),
            file=log,
            flush=True,
        )

    def drive(target):
        for _ in range(250):
            error = float(np.linalg.norm(bench.tcp() - target))
            if error < 0.0025:
                break
            tick(bench.encode(bench.goal(target), 0.0))
        err = float(np.linalg.norm(bench.tcp() - target))
        meta.setdefault("route", []).append(
            dict(step=len(controls), target=target, tcp=bench.tcp(), error=err)
        )
        if err > LIMITS["tcp_m"]:
            raise RuntimeError(f"unreachable {target}: {bench.tcp()}")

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
                errors.append(np.linalg.norm(bench.block() - row["cube"]))
            meta["replay_error"] = float(max(errors))
            native = json.loads((path / "native.json").read_text())
            meta["passed"] = bool(
                native["passed"]
                and native["jaw"] == meta["jaw"]
                and meta["reset_error"] <= LIMITS["reset"]
                and meta["replay_error"] <= LIMITS["replay_m"]
                and (dual or np.linalg.norm(bench.block() - TARGET) < LIMITS["target_radius_m"])
            )
        else:
            initial = bench.state()
            np.save(path / "reset.npy", initial)
            rgb, depth, K, T = bench.observe()
            np.savez_compressed(path / "view.npz", rgb=rgb, depth=depth, K=K, T=T)
            center = locate(rgb, depth, K, T)
            meta.update(
                measured=center,
                start=bench.block(),
                projection_error=float(np.linalg.norm(center - bench.block())),
                tcp_start=bench.tcp(),
            )
            q = bench.joints()
            other = bench.env.robots[1]._joint_positions.copy() if dual else None
            if dual:
                other[0] += 0.08
            for _ in range(32):
                tick(bench.encode(q, 1.0, other))
            meta["opened"] = bench.aperture()
            before = bench.tcp()
            inactive = bench.tcp(1) if dual else None
            for _ in range(32):
                tick(bench.encode(q, 0.0))
            meta.update(
                closed=bench.aperture(), hold_error=float(np.linalg.norm(before - bench.tcp()))
            )
            if dual:
                meta["secondary_hold"] = float(np.linalg.norm(bench.tcp(1) - inactive))
                for _ in range(28):
                    tick(bench.encode(q, 1.0))
                above = center + [0.0, 0.0, 0.10]
                # Open during approach and descend before closing both finger pads.
                for target in (above, center):
                    for _ in range(200):
                        if np.linalg.norm(bench.tcp() - target) < 0.0025:
                            break
                        tick(bench.encode(bench.goal(target), 1.0))
                for _ in range(32):
                    tick(bench.encode(bench.joints(), 0.0))
                offset = bench.block() - bench.tcp()
                drive(above)
                own = Possession()
                rise = float(bench.block()[2] - center[2])
                drift = float(np.linalg.norm(bench.block() - bench.tcp() - offset))
                grasp = own.acquire("primary", both_pads=bench.grasp(), rise=rise, drift=drift)
                denied = not own.handoff(
                    "primary", "secondary", receiver_supported=False, giver_clear=False
                )
                meta.update(owner=own.owner, rise=rise, drift=drift, denied=denied)
                outcome = grasp and denied and meta["secondary_hold"] < LIMITS["hold_m"]
            else:
                for point in push_path(center, [0, 1, 0], 0.10, 0.025, bench.pad):
                    drive(point)
                if guided:
                    q = bench.joints()
                    for _ in range(11):
                        tick(bench.encode(q, 0.))
                outcome = np.linalg.norm(bench.block() - TARGET) < LIMITS["target_radius_m"]
            meta["passed"] = bool(
                outcome
                and meta["projection_error"] <= LIMITS["projection_m"]
                and meta["hold_error"] <= LIMITS["hold_m"]
                and meta["opened"] - meta["closed"] >= LIMITS["min_stroke"]
            )
        if guided:
            meta["forward_contact"] = any(c["push_n"] > 0 for c in contacts)
            meta["settled"] = len(contacts) >= 11 and all(
                c["released"] and c["table_n"] > 0 and (kind == "Panda_free" or c["in_slot"])
                for c in contacts[-11:]
            )
            meta["passed"] = meta["passed"] and meta["forward_contact"] and meta["settled"]
        meta["passed"] = meta["passed"] and worst <= LIMITS["joint_rad"]
    finally:
        log.close()
        meta.update(
            steps=len(controls),
            seconds=time.monotonic() - start,
            end=bench.block(),
            joint_excess_rad=worst,
        )
        write(file.with_suffix(".json"), meta)
        bench.env.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("kinds", nargs="+", choices=["Panda", "IIWA", "UR5e", "dual", "PhysX", "Panda_channel", "Panda_free"])
    p.add_argument("--phase", choices=("native", "replay"))
    args = p.parse_args()
    if not args.name.isidentifier():
        p.error("invalid name")
    out = ROOT / args.name
    if args.phase:
        trial(out / args.kinds[0], args.kinds[0], args.phase == "replay")
        return
    from vericap_program_pilot import snapshot

    out.mkdir(parents=True, exist_ok=False)
    snapshot(out)
    import os

    code = out.resolve() / "code"
    env = dict(
        os.environ, PYTHONPATH=f"{code}/src:{code}/scripts:" + os.environ.get("PYTHONPATH", "")
    )
    write(
        out / "plan.json",
        dict(
            version=args.name,
            argv=sys.argv,
            kinds=args.kinds,
            seed=37,
            Hz=20,
            limits=LIMITS,
            units="m, rad, s, normalized jaw",
            cube=CUBE,
            target=TARGET,
            backend="CPU PhysX + Vulkan" if "PhysX" in args.kinds else "MuJoCo CPU + OSMesa",
            repetitions=1,
            jobs=1,
            model=0,
            replay="fresh process per kind; no re-sampling",
        ),
    )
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
                print(kind, phase, "failed", flush=True)
                break
            data = json.loads((path / (phase + ".json")).read_text())
            print(kind, phase, data["passed"], data["steps"], data["end"], flush=True)


if __name__ == "__main__":
    main()
