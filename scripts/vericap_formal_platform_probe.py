"""C1 state/control probe on six pre-existing non-evaluation calibration scenes."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from cap_harness.external.replay import ExternalSim, Journal, replay, write_new

CASES = ("Panda", "IIWA", "UR5e", "dual_handover", "kitchen", "PhysX")
ROOT = Path("validation-artifacts/vericap-programs")
STEPS = 12


def fixture(case):
    if case == "kitchen":
        from vericap_robocasa_manip import create_dev_kitchen_manip_env

        env, cams, cfg = create_dev_kitchen_manip_env(config_name="start_a", camera_width=128, camera_height=128)
        np.random.seed(cfg["seed"])
        obs = env.reset()
        sim = ExternalSim(env, engine="robocasa365", configuration=cfg)
        split = env.robots[0].composite_controller._action_split_indexes
        hold = np.zeros_like(sim.low)
        hold[-1] = -1
        hold[slice(*split["right_gripper"])] = -1
        pulse = hold.copy()
        pulse[-1] = 1
        pulse[split["base"][0]] = .03
        for camera in cams:
            if obs[camera + "_image"].shape != (128, 128, 3) or not np.isfinite(obs[camera + "_depth"]).all():
                raise ValueError("missing kitchen RGB-D")
    else:
        from vericap_calibrate_v5 import MuJoCoBench, PhysXBench

        bench = PhysXBench() if case == "PhysX" else MuJoCoBench(case)
        engine = "maniskill3" if case == "PhysX" else "robosuite"
        cfg = dict(case=case, seed=53, tcp=bench.tcp(), specs=bench.specs)
        sim = ExternalSim(bench.env, engine=engine, configuration=cfg)
        q = bench.joints()
        hold = bench.encode(q, 1.0)
        q[0] += .002
        pulse = bench.encode(q, 1.0)
        rgb, depth, k, t = bench.observe()
        if (rgb.shape != (320, 320, 3) or depth.shape != (320, 320)
                or not all(np.isfinite(a).all() for a in (depth, k, t))):
            raise ValueError("missing calibration RGB-D")
    return sim, pulse, hold


def run(folder, case, phase):
    started = time.monotonic()
    sim, pulse, hold = fixture(case)
    try:
        if phase == "native":
            sim.capture(folder)
            with Journal(folder, sim) as journal:
                for i in range(STEPS):
                    journal.step(pulse if i < 2 else hold)
        else:
            proof = replay(folder, sim, tolerance=1e-5 if sim.physx else 1e-8, expected_steps=STEPS)
            print(case, proof, flush=True)
    finally:
        sim.env.close()
        write_new(folder / f"{phase}.resource.json", dict(pid=os.getpid(), elapsed_s=time.monotonic() - started,
                  steps=sim.steps, executable=sys.executable))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("--version", default="c1")
    parser.add_argument("--phase", choices=("native", "replay"))
    args = parser.parse_args()
    if not args.version.isalnum():
        raise ValueError("expected an alphanumeric development version")
    folder = ROOT / ("r15_platform_" + args.version) / args.case
    if args.phase:
        run(folder, args.case, args.phase)
    else:
        folder.mkdir(parents=True)
        for phase in ("native", "replay"):
            subprocess.run([sys.executable, "-B", __file__, *sys.argv[1:], "--phase", phase], check=True)


if __name__ == "__main__":
    main()
