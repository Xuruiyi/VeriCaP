"""C2 development-only independent control replay over public solve_v5 calibration scenes."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from cap_harness.external.contacts import mujoco_loads, physx_loads
from cap_harness.external.replay import ExternalSim, error, read_new, write_new
from cap_harness.external.substeps import handover_score

CASES = ("Panda", "IIWA", "UR5e", "PhysX", "dual_handover", "dual_handover_probe_frame_missing",
         "Panda_socket", "Panda_socket_offset", "start_a", "start_b")
KITCHEN = CASES[-2:]
BATCH = Path("validation-artifacts/vericap-programs/r15_platform_c2").resolve()


def prepare():
    from vericap_program_pilot import snapshot
    from vericap_robocasa_manip import DEV_START_CONFIGS

    from cap_harness.vericap.programs.recovery_audit import compute_snapshot_digest

    BATCH.mkdir()
    snapshot(BATCH)
    plan = dict(stage="R15-C2-robosuite-development", registration="results/vericap-formal/platform/registration.md",
                version=BATCH.name, kinds=list(CASES), seed=53, official=False,
                snapshot_sha256=compute_snapshot_digest(BATCH / "code"), planner="v5", rule_only=True,
                platforms=dict(
                    transfer=dict(cases=list(CASES[:4]), cube=[0., -.14, .025], target=[0., -.02, .025]),
                    handover=dict(cases=list(CASES[4:6]), bar_center=[0., -.1, .022], handover_pos=[0., 0., .21]),
                    insertion=dict(cases=list(CASES[6:8]), cube=[0., -.14, .025], target=[0., -.02, .025],
                                   center_offsets_m=[[.0008, 0.], [.014, 0.]]),
                    mobile=dict(cases=list(KITCHEN), poses=[DEV_START_CONFIGS[k] for k in KITCHEN]),
                ))
    write_new(BATCH / "plan.json", plan)


def native(path, case):
    if case in KITCHEN:
        from vericap_robocasa_manip import run_manip_phase

        run_manip_phase(path, config_name=case, phase="native")
    else:
        from vericap_migrate_v5 import run_trial

        run_trial(path, case, replay=False, planner="v5")


def _grasp(env, gripper, item):
    return all(env.check_contact(gripper.important_geoms[side], item.contact_geoms)
               for side in ("left_fingerpad", "right_fingerpad"))


def measure(env, bench, *, kitchen=False, socket=False):
    if kitchen:
        from vericap_robocasa_manip import _extract_gt_state

        current = _extract_gt_state(env)
        item, gripper = env.dev_block, env.robots[0].gripper["right"]
        loads, touched = mujoco_loads(env, item, dict(surface=env.dev_pad.contact_geoms,
                                                      giver=gripper.contact_geoms))
        return dict(current, grasp=_grasp(env, gripper, item), loads=loads, touched=sorted(touched))
    if bench.kind == "PhysX":
        agent = env.agent
        loads, touched = physx_loads(env, env.probe, dict(surface=[env.ground], giver=[
            agent.finger1_link, agent.finger2_link, agent.robot.links_map["panda_hand"]]))
    else:
        groups = dict(surface=["table_collision"], giver=env.robots[0].gripper.contact_geoms)
        if bench.dual:
            groups["receiver"] = env.robots[1].gripper.contact_geoms
        if socket:
            groups["wall"] = [f"socket_wall_{i}" for i in range(4)]
        loads, touched = mujoco_loads(env, env.block, groups)
    return dict(cube=bench.block(), tcp=bench.tcp(), secondary=bench.tcp(1) if bench.dual else None,
                grasp=bench.grasp(0), receiver=bool(bench.grasp(1)) if bench.dual else False,
                loads=loads, touched=sorted(touched))


def decide(case, trace, cfg, *, initial=None, top=None, socket_geometry=None):
    if case == "Panda_socket_offset":
        if socket_geometry is None:
            raise ValueError("missing measured socket")
        center, half, stock = socket_geometry
        return dict(zero_control=not trace, offset_conflict=np.max(abs(center - cfg["target"][:2]) + stock - half) > 0)
    if len(trace) < 10:
        raise ValueError("missing endpoint window")
    window = trace[-10:]
    kitchen = case in KITCHEN
    dual = case.startswith("dual_")
    key = "block_pos" if kitchen else "cube"
    lift = top + .025 + .05 if kitchen else (.14 if dual else .080)
    raised = [r for r in trace if r[key][2] >= lift]
    checks = dict(raised_with_load=any(r["grasp"] and r["loads"]["giver"] >= .5 for r in raised))
    if dual:
        continuity = handover_score(trace, steps=len(trace), per_step=1, retained=case.endswith("missing"))
        checks["continuous_custody"] = continuity["passed"]
        return checks
    checks.update(released=all("giver" not in r["touched"] for r in window),
                  supported=all(r["loads"]["surface"] >= .5 for r in window))
    if kitchen:
        from vericap_robocasa_manip import _evaluate_trace

        checks.update(mobile_motion_and_placement=_evaluate_trace(trace, initial, top)["passed"])
    else:
        checks.update(in_target=all(np.linalg.norm(r["cube"][:2] - cfg["target"][:2]) < .035 for r in window),
                      retreated=all(r["tcp"][2] - r["cube"][2] >= .080 for r in window))
    if case == "Panda_socket":
        center, half, stock = socket_geometry

        def inside(r):
            return np.all(abs(r["cube"][:2] - center) + stock < half)

        checks.update(no_wall=all("wall" not in r["touched"] for r in trace),
                      entered_with_load=any(r["grasp"] and r["loads"]["giver"] >= .5 and "surface" not in r["touched"]
                                                  and inside(r) and r["cube"][2] < .039 for r in trace),
                      seated=all(inside(r) for r in window))
    return checks


def _build(case, cfg):
    if case in KITCHEN:
        from vericap_robocasa_manip import create_dev_kitchen_manip_env

        env, _, _ = create_dev_kitchen_manip_env(config_name=case, assignment=cfg)
        np.random.seed(cfg["seed"])
        env.reset()
        return env, None, "robocasa365"
    from vericap_migrate_v5 import GUIDES, _make_bench

    guide = GUIDES.get(case)
    if guide:
        guide = dict(guide, center=np.asarray(cfg["target"][:2]) + cfg["offset"])
    bench = _make_bench(case, cfg, guide)[0]
    return bench.env, bench, "maniskill3" if case == "PhysX" else "robosuite"


def socket_measurements(bench):
    model, data = bench.env.sim.model, bench.env.sim.data
    groups = [[], []]
    for i in range(4):
        gid = model.geom_name2id(f"socket_wall_{i}")
        axis = int(np.argmin(model.geom_size[gid, :2]))
        groups[axis].append((data.geom_xpos[gid, axis], model.geom_size[gid, axis]))
    bounds = []
    for pair in groups:
        (lo, low_radius), (hi, high_radius) = sorted(pair)
        bounds.append((lo + low_radius, hi - high_radius))
    pairs = np.asarray(bounds)
    if not np.isfinite(pairs).all() or np.any(pairs[:, 0] >= pairs[:, 1]):
        raise ValueError("invalid measured socket walls")
    stock = model.geom_size[model.geom_name2id(bench.env.block.contact_geoms[0]), :2]
    return pairs.mean(axis=1), (pairs[:, 1] - pairs[:, 0]) / 2, stock


def replay_case(path, case):
    from vericap_platform_design import assignment

    cfg = assignment(path, case, True)
    kitchen, socket = case in KITCHEN, case.startswith("Panda_socket")
    started = time.monotonic()
    receipt = read_new(path / "native.json")
    rows = [json.loads(line) for line in (path / "native.jsonl").read_text().splitlines()]
    if (len(rows) != receipt["steps"] or len(rows) > (1200 if kitchen else 2200)
            or receipt["pid"] == os.getpid() or (not rows and case != "Panda_socket_offset")):
        raise ValueError("native identity or trace mismatch")
    env, bench, engine = _build(case, cfg)
    sim = ExternalSim(env, engine=engine, configuration=cfg)
    try:
        saved = np.load(path / "reset.npy", allow_pickle=False)
        fresh_error, restored = error(saved, sim.state()), sim.restore(saved)
        if max(fresh_error, restored) > 1e-6 or env.control_freq != 20:
            raise ValueError("reset or controller mismatch")
        trace, drift = [], 0.
        initial = measure(env, bench, kitchen=True) if kitchen else None
        geo = socket_measurements(bench) if socket else None
        with (path / "replay.jsonl").open("x") as stream:
            for idx, row in enumerate(rows, 1):
                u = row["action" if kitchen else "u"]
                sim.step(u)
                data = measure(env, bench, kitchen=kitchen, socket=socket)
                for key in (("block_pos", "eef_pos", "base_pos") if kitchen else ("cube", "tcp", "secondary")):
                    if data[key] is not None:
                        error(data[key], row[key])
                        drift = max(drift, float(np.linalg.norm(np.subtract(data[key], row[key]))))
                trace.append(data)
                print(json.dumps(dict(step=idx, u=u, drift_max=drift, **data), allow_nan=False,
                                 default=lambda v: v.tolist()), file=stream, flush=True)
                if drift > .002:
                    raise ValueError(f"divergence step {idx} max {drift}")
        checks = decide(case, trace, cfg, initial=initial,
                        top=env.counter_top_z if kitchen else None, socket_geometry=geo)
        expected = case in ("dual_handover_probe_frame_missing", "Panda_socket_offset")
        claimed = receipt["policy_reported_ok" if kitchen else "solver_ok"]
        passed = all(checks.values()) and (claimed is not expected) and receipt["passed"] is True
        result = dict(pid=os.getpid(), native_pid=receipt["pid"], steps=len(trace), seconds=time.monotonic() - started,
                      seed=cfg.get("seed", 53), expected_refusal=expected, program_success=claimed,
                      native_matched=receipt["passed"], checks=checks, physical_matched=all(checks.values()),
                      reset_error=fresh_error, restored_error=restored, replay_error=drift, passed=passed)
        write_new(path / "replay.json", result)
        print(result)
    finally:
        env.close()


def dispatch(case):
    from vericap_program_pilot import development_lane

    from cap_harness.vericap.programs.recovery_audit import compute_snapshot_digest

    code = BATCH / "code"
    if compute_snapshot_digest(code) != read_new(BATCH / "plan.json")["snapshot_sha256"]:
        raise ValueError("dev snapshot changed")
    path = BATCH / case
    env = dict(os.environ, PYTHONPATH=f"{code}/src:{code}/scripts:" + os.environ.get("PYTHONPATH", ""))
    exe = ".venv-robocasa/bin/python" if case in KITCHEN else sys.executable
    with development_lane() as fd:
        path.mkdir()
        for phase in ("native", "replay"):
            cmd = [exe, "-B", str(code / "scripts" / Path(__file__).name), case, "--phase", phase]
            with (path / f"{phase}.log").open("xb") as log:
                subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, pass_fds=(fd,), check=True)
    print(case, read_new(path / "replay.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("prepare", *CASES))
    parser.add_argument("--phase", choices=("native", "replay"))
    args = parser.parse_args()
    if args.case == "prepare":
        prepare()
    elif args.phase:
        (native if args.phase == "native" else replay_case)(BATCH / args.case, args.case)
    else:
        dispatch(args.case)


if __name__ == "__main__":
    main()
