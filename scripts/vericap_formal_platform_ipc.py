"""C15 public-only rule solver and separate physical replay. Only non-evaluation scenes."""

from __future__ import annotations

import argparse
from itertools import groupby
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

import numpy as np

from cap_harness.external.contacts import mujoco_loads, physx_loads
from cap_harness.external.hold import settlement_action
from cap_harness.external.ipc import exchange
from cap_harness.external.replay import ExternalSim, Journal, read_new, replay, write_new
from cap_harness.external.substeps import dynamic_load, physx_contacts, supported_pinch

PRIOR = Path("validation-artifacts/vericap-programs/r15_platform_c12").resolve()
OUT = PRIOR.with_name("r15_platform_c15_v1")
SITE = Path(".venv-libero/lib/python3.11/site-packages").resolve()
CONDITIONS = {
    "baseline": ([-.09, -.11], [.075, -.055]),
    "source": ([-.045, -.15], [.075, -.055]),
    "target": ([-.09, -.11], [.045, .02]),
    "small": ([-.07, -.138], [.06, -.035]),
    "camera": ([-.075, -.13], [.058, .012]),
}
CASES = [f"{platform}_{name}" for platform in ("robosuite", "PhysX") for name in CONDITIONS]
CONDITIONS["combined"] = ([-.066, -.147], [.042, -.014])
CASES.extend(["robosuite_combined", "PhysX_combined"])
INSTRUCTION = "Put the red block on the target zone"


def build(case):
    platform, condition = case.split("_", 1)
    start, target = CONDITIONS[condition]
    half = .031 if condition == "small" else .048
    camera_xy = [.03, -.025] if condition == "camera" else [0., 0.]
    fov = 52. if condition == "camera" else 45.
    if condition == "combined":
        half, camera_xy, fov = .036, [.016, -.018], 49.
    if platform == "PhysX":
        from mani_skill.agents.controllers.utils.kinematics import Kinematics
        from mani_skill.envs.tasks.empty_env import EmptyEnv
        from mani_skill.sensors.camera import CameraConfig
        from mani_skill.utils import sapien_utils
        from mani_skill.utils.building import actors
        import sapien
        import torch
        from vericap_calibrate_v5 import PhysXBench

        from cap_harness.arm_spec import ArmSpec

        class ColoredTable(EmptyEnv):
            @property
            def _default_sensor_configs(self):
                xy = [.5 + camera_xy[0], -.10 + camera_xy[1]]
                pose = sapien_utils.look_at([*xy, .78], [*xy, 0.], up=[0., 1., 0.])
                return [CameraConfig("bench", pose, 320, 320, np.deg2rad(fov), .01, 5.)]

            def _load_scene(self, options):
                super()._load_scene(options)
                self.probe = actors.build_cube(self.scene, .024, [1., .025, .025, 1.], "probe",
                    initial_pose=sapien.Pose([start[0] + .5, start[1], .024]))
                self.pad = actors.build_box(self.scene, [half, half, .002], [.05, .22, .97, 1.],
                    "pad", body_type="static", add_collision=False,
                    initial_pose=sapien.Pose([target[0] + .5, target[1], .002]))

            def _initialize_episode(self, env_idx, options):
                self.agent.reset(self.agent.keyframes["rest"].qpos)

        class Transfer(PhysXBench):
            def __init__(self):
                self.origin = np.array([.5, 0., 0.])
                self.env = ColoredTable(obs_mode="rgbd", sim_backend="physx_cpu",
                                        render_backend="sapien_cuda", control_mode="pd_joint_pos")
                self.obs, _ = self.env.reset(seed=53)
                self.agent = a = self.env.agent
                self.ik = Kinematics(a.urdf_path, a.ee_link_name, a.robot, torch.arange(7))
                self.spec = ArmSpec(tuple(a.arm_joint_names), tuple(map(tuple, a.robot.get_qlimits()[0, :7].tolist())),
                                    "panda_hand_tcp", "table", .05, (7,), 1., -1., "absolute_joint_position")
                self.specs = [self.spec]

        bench = Transfer()
        engine, seed = "maniskill3", 53
    else:
        from vericap_r10_platforms import FamilyBench

        bench = FamilyBench("transfer_direct")
        env = bench.env
        env.sim.data.set_joint_qpos(env.red_obj.joints[0], np.array([*start, .824, 1., 0., 0., 0.]))
        pad_id = env.sim.model.geom_name2id("target_pad")
        env.sim.model.geom_pos[pad_id, :2] = target
        env.sim.model.geom_size[pad_id, :2] = half
        camera = env.sim.model.camera_name2id("bench")
        env.sim.model.cam_pos[camera, :2] += camera_xy
        env.sim.model.cam_fovy[camera] = fov
        env.sim.forward()
        engine, seed = "robosuite", 101
    sim = ExternalSim(bench.env, engine=engine, configuration=dict(seed=seed, start=start, target=target))
    if bench.env.control_freq != 20:
        raise ValueError("unexpected control frequency")
    source = bench.block() if sim.physx else bench.red_gt()
    pad = (bench.env.pad.pose.p[0].cpu().numpy() - bench.origin if sim.physx else
           bench.env.sim.data.geom_xpos[bench.env.sim.model.geom_name2id("target_pad")] - bench.origin)
    if not np.allclose(source, [*start, .024], atol=1e-6, rtol=0) or not np.allclose(
            pad[:2], target, atol=1e-6, rtol=0):
        raise ValueError("source or target layout mismatch")
    sim.configuration.update(measured_source=source, measured_target=pad, marker_half=half,
                             camera_shift=camera_xy, fov=fov)
    return bench, sim


def public_run(folder, bench, sim):
    env = bench.env
    reset = sim.reset_from(folder, 1e-5 if sim.physx else 1e-8)
    if sim.physx:
        bench.obs = env.get_obs()
        base = env.agent.robot.pose.p[0, :2].cpu().numpy()
    else:
        base = env.sim.data.get_body_xpos(env.robots[0].robot_model.root_body)[:2]
    base_xy = (base - bench.origin[:2]).tolist()
    write_new(folder / "public.json", dict(base_xy=base_xy, spec=bench.spec, instruction=INSTRUCTION, limit=2000))
    frames = []

    def observe():
        frame = bench.observe()
        name = "opening.npz" if not frames else f"frame-{len(frames):02d}-{sim.steps:04d}.npz"
        with (folder / name).open("xb") as out:
            np.savez_compressed(out, rgb=frame[0], depth=frame[1], K=frame[2], T=frame[3])
        frames.append(dict(step=sim.steps, file=name))
        return frame

    def state():
        rotation = (env.agent.tcp.pose.to_transformation_matrix()[0, :3, :3].cpu().numpy()
                    if sim.physx else bench.rotation())
        return bench.joints(), bench.tcp(), bench.aperture(), rotation

    last = None
    with Journal(folder, sim) as journal:
        def move(q, grip):
            nonlocal last
            last = bench.encode(q, grip)
            obs = journal.step(last)[0]
            if sim.physx:
                bench.obs = obs

        with (folder / "requests.jsonl").open("x") as audit, (folder / "replies.jsonl").open("xb") as replies:
            result = exchange(site=SITE, spec=bench.spec, base_xy=base_xy, instruction=INSTRUCTION, limit=2000,
                              robot=state, observe=observe,
                              ik=bench.goal, act=move, audit=audit, replies=replies)
        stop = sim.steps
        if stop:
            hold = settlement_action(sim, last)
            write_new(folder / "stop.json", dict(step=stop, last=last, hold=hold))
            for _ in range(10):
                journal.step(hold)
    write_new(folder / "program.json", dict(result=result, stop=stop, reset_error=reset, frames=frames))


def offline(folder):
    from cap_harness.arm_spec import ArmSpec

    values = read_new(folder / "public.json")
    fields = values.pop("spec")
    for key in ("joints", "limits", "gripper_indices"):
        fields[key] = tuple(fields[key])
    with np.load(folder / "opening.npz", allow_pickle=False) as frame:
        rgb, depth, k, pose = (frame[key] for key in ("rgb", "depth", "K", "T"))

    def forbidden(*args):
        raise RuntimeError("unexpected nonvisual request in a missing-input control")

    for name, frame in (("no_depth", (rgb, np.zeros_like(depth), k, pose)),
                        ("no_target", (rgb.copy(), depth, k, pose))):
        if name == "no_target":
            r, g, b = np.moveaxis(rgb.astype(float), -1, 0)
            frame[0][(b > 100) & (b > 1.7 * r) & (b > 1.5 * g)] = 0
        with ((folder / f"{name}.jsonl").open("x") as audit,
              (folder / f"{name}.replies.jsonl").open("xb") as replies):
            refused = exchange(site=SITE, spec=ArmSpec(**fields), **values, robot=forbidden, ik=forbidden,
                               act=forbidden, observe=lambda frame=frame: frame, audit=audit, replies=replies)
        write_new(folder / f"{name}.json", refused)
        if refused["ok"] or refused["steps"]:
            raise ValueError("failed negative")


def assess(folder, bench, sim):
    program = read_new(folder / "program.json")
    stop = program["stop"]
    if stop <= 0:
        raise ValueError("no positive controls")
    samples, rows = [], []
    env = bench.env
    if sim.physx:
        item, agent = env.probe, env.agent
        previous = env._after_simulation_step
        body = item._bodies[0]
        if body.disable_gravity or body.kinematic or body.linear_damping != 0:
            raise ValueError("unexpected force source")

        def collect():
            previous()
            samples.append(physx_contacts(env, item))
        env._after_simulation_step = collect
    else:
        item, hand = env.red_obj, env.robots[0].gripper
    before, checked_hold = 0., None
    issued = [json.loads(line)["action"] for line in (folder / "issued.jsonl").read_text().splitlines()]

    def measure(current, result):
        nonlocal before, checked_hold
        if result is None:
            if sim.physx:
                before = float(item.linear_velocity[0, 2])
            return
        if current.steps == stop:
            checked_hold = settlement_action(sim, issued[stop - 1])
        if sim.physx:
            loads, touched = physx_loads(env, item, dict(table=[env.ground], giver=[
                agent.finger1_link, agent.finger2_link, agent.robot.links_map["panda_hand"]]))
            dynamic = dynamic_load(before, samples, dt=float(env.scene.px.timestep),
                                   gravity=-float(env.sim_config.scene_config.gravity[2]))
            before = float(item.linear_velocity[0, 2])
            pinch = dict(grasp=bench.grasp(), dynamic_load=dynamic, substeps=samples.copy())
            if len(samples) != 5:
                raise ValueError("missing substeps")
            held = supported_pinch(pinch, 5, elevation=.079, fingers=("panda_leftfinger", "panda_rightfinger"),
                                   palm="panda_hand")
            samples.clear()
            xyz = bench.block()
        else:
            loads, touched = mujoco_loads(env, item, dict(table=["table_collision"], giver=hand.contact_geoms))
            xyz = bench.red_gt()
            pinch = dict(finger_contacts={side: bool(env.check_contact(hand.important_geoms[side], item.contact_geoms))
                          for side in ("left_fingerpad", "right_fingerpad")}, grasp=bench.grasp_gt())
            held = bool(bench.grasp_gt() and xyz[2] >= .079 and loads["giver"] >= .5 and "table" not in touched)
        rows.append(dict(step=current.steps, xyz=xyz, tcp=bench.tcp(), loads=loads,
                         touched=sorted(touched), held=held, **pinch))

    proof = folder / "proof"
    proof.mkdir()
    receipt = replay(folder, sim, tolerance=1e-5 if sim.physx else 1e-8, expected_steps=stop + 10,
                     output=proof, observe=measure)
    write_new(folder / "physical.json", rows)
    start, target = sim.configuration["start"], sim.configuration["target"]
    longest = max((len(list(g)) for value, g in groupby(r["held"] for r in rows) if value), default=0)
    settled = all(np.linalg.norm(r["xyz"][:2] - target) < .035 and r["loads"]["table"] >= .5
                  and "giver" not in r["touched"] and r["tcp"][2] - r["xyz"][2] >= .08 for r in rows[stop - 1:])
    same_hold = all(np.array_equal(a, checked_hold) for a in issued[stop:])
    public = program["result"]["public"]
    dx = None if "initial_rgbd_center" not in public else float(
        np.linalg.norm(np.subtract(public["initial_rgbd_center"][:2], start)))
    dy = None if "target" not in public else float(np.linalg.norm(np.subtract(public["target"][:2], target)))
    ticks = public.get("survey_ticks", stop)
    survey_safe = ticks <= 360 and all(
        "giver" not in r["touched"] and np.linalg.norm(r["xyz"][:2] - start) <= .01
        and r["tcp"][2] >= .128 for r in rows[:ticks])
    physical = bool(settled and longest >= 5 and survey_safe)
    endpoint = public.get("marker_check", {})
    origin = public.get("pregrasp", {})
    position_ok = bool(endpoint.get("confirmed") is True and origin.get("step") == ticks
                       and 0 < endpoint["placement_upper"] < .035
                       and np.linalg.norm(rows[stop - 1]["xyz"][:2] - np.asarray(target)) <= endpoint["placement_upper"]
                       and all(0 < packet[key+"_radius"] <= .010
                               and np.linalg.norm(np.subtract(packet[key], actual)) <= packet[key+"_radius"]
                               for packet, key, actual in (
                                   (origin, "source", start), (origin, "target", target),
                                   (endpoint, "start", start), (endpoint, "target", target),
                                   (endpoint, "end", rows[stop-1]["xyz"][:2]))))
    passed = bool(physical and position_ok and same_hold and program["result"]["ok"] and public.get("marker_retained") is True
                  and dx is not None and dy is not None and max(dx, dy) <= .01)
    write_new(folder / "replay.json", dict(**receipt, passed=passed, settled=settled, longest=longest,
              stop=stop, physical=physical, program=program["result"]["ok"], survey_safe=survey_safe,
              survey_ticks=ticks, same_hold=same_hold, source_error=dx, target_error=dy, position_ok=position_ok))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=["prepare", *CASES])
    parser.add_argument("--phase", choices=["preflight", "native", "replay", "offline"])
    args = parser.parse_args()
    if args.phase:
        from vericap_program_pilot import development_lane

        with development_lane(inherited=os.environ["VERICAP_SIMULATION_FD"]):
            phase(args)
        return

    dispatch(args)


def phase(args):
    folder = OUT / args.case
    if args.phase == "offline":
        offline(folder)
        return
    bench, sim = build(args.case)
    try:
        if args.phase == "preflight":
            sim.capture(folder)
        elif args.phase == "native":
            public_run(folder, bench, sim)
        else:
            assess(folder, bench, sim)
    finally:
        sim.env.close()


def dispatch(args):
    from vericap_program_pilot import development_lane

    from cap_harness.vericap.programs.recovery_audit import compute_snapshot_digest

    code = OUT / "code"
    if args.case == "prepare":
        frozen = read_new(PRIOR / "plan.json")["snapshot_sha256"]
        if compute_snapshot_digest(PRIOR / "code") != frozen:
            raise ValueError("baseline changed")
        OUT.mkdir()
        shutil.copytree(PRIOR / "code", code)
        from cap_harness.external.ipc import MODULES
        public_modules = [Path("src/cap_harness") / pkg / (name + ".py")
                          for pkg, names in MODULES.items() for name in names.split()]
        for path in ("scripts/vericap_formal_platform_policy.py", "scripts/vericap_formal_platform_ipc.py",
                     "scripts/vericap_formal_marker.py", "src/cap_harness/external/ipc.py", *public_modules):
            shutil.copyfile(path, code / path)
        evidence = Path("results/vericap-formal/platform/c15")
        (code / "c15").mkdir()
        for filename in ("registration.md", "live-registration.md", "dependencies.json", "drive.py"):
            shutil.copyfile(evidence / filename, code / "c15" / filename)
        write_new(OUT / "plan.json", dict(stage="C15-public-endpoint", kinds=CASES, conditions=CONDITIONS,
                  planner="rule", registration="results/vericap-formal/platform/c15/live-registration.md",
                  instruction=INSTRUCTION, negatives=["no_depth", "no_target"],
                  negative_sources=[case for case in CASES if case.endswith("_baseline")],
                  previous_snapshot=frozen, limit=2000, hz=20, settle=10, width=320, height=320,
                  snapshot_sha256=compute_snapshot_digest(code), official=False, seed_by_platform=dict(
                      robosuite=101, PhysX=53)))
        return
    if compute_snapshot_digest(code) != read_new(OUT / "plan.json")["snapshot_sha256"]:
        raise ValueError("snapshot mismatch")
    folder = OUT / args.case
    deps = [x for x in os.environ["PYTHONPATH"].split(":") if Path(x).resolve() not in
            (Path("src").resolve(), Path("scripts").resolve())]
    env = {k:v for k,v in os.environ.items() if k in {
        "PATH","HOME","USER","LANG","LC_ALL","PYOPENGL_PLATFORM","MUJOCO_GL","LD_LIBRARY_PATH",
        "OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","PYTHONHASHSEED","NUMBA_CACHE_DIR","MPLCONFIGDIR",
        "MS_ASSET_DIR","PYTHONDONTWRITEBYTECODE","XDG_CACHE_HOME"}}
    env.update(PYTHONPATH=":".join([str(code / "src"), str(code / "scripts"), *deps]),
               PYTHONFAULTHANDLER="1")
    if args.case.startswith("PhysX_"):
        display = os.environ.get("DISPLAY", "")
        if not re.fullmatch(r"(?:unix)?:[0-9]+(?:[.][0-9]+)?", display):
            raise ValueError("local Vulkan display required")
        env.update(DISPLAY=display,CUDA_VISIBLE_DEVICES="0")
    with development_lane() as fd:
        env.update(VERICAP_SIMULATION_FD=str(fd))
        folder.mkdir()
        phases = ["preflight", "native", "replay"]
        if args.case.endswith("baseline"):
            phases.append("offline")
        for phase in phases:
            if phase == "replay" and read_new(folder / "program.json")["stop"] == 0:
                write_new(folder / "zero_control.json", dict(steps=0, passed=False))
                continue
            started = time.monotonic()
            args_child = [sys.executable, "-B", str(code / "scripts" / Path(__file__).name),
                          args.case, "--phase", phase]
            with ((folder / f"{phase}.log").open("xb") as log,
                  subprocess.Popen(args_child, pass_fds=(fd,), env=env,
                                   stdout=log, stderr=subprocess.STDOUT) as proc):
                rc = proc.wait()
            write_new(folder / f"{phase}.status.json",
                      dict(pid=proc.pid, seconds=time.monotonic()-started, exit_code=rc))
            if rc:
                raise RuntimeError(f"{args.case}: {phase} process failed")


if __name__ == "__main__":
    main()
