"""Evaluator-only reconstruction of finger contact at saved, independently replayed states."""

import argparse
import json
from pathlib import Path

import numpy as np
from vericap_aspire_author import read
from vericap_aspire_worker import (
    episode_from_json,
    initial_state,
    matching_layout,
    native_environment,
    new_adapter,
    seed_reset,
)
from vericap_panel import immutable

from cap_harness.validation.evaluators.common_physics import PhysicsSamples


def audit(folder):
    row = read(folder / "row.json")
    score = read(folder / "review/common-score.json")
    spec = episode_from_json(folder / "episode.json")
    if (
        row["status"] != "complete"
        or not row["registered_reset_matches"]
        or score["replay_status"] != "complete"
        or not score["initial_layout_matches"]
        or not score["replay_steps"] == row["steps"]
    ):
        raise ValueError("requires complete independent replay")
    (role,) = score["declaration"]["released"]
    with (folder / "native/native.jsonl").open() as stream:
        header, *samples = map(json.loads, stream)
    if len(samples) != row["steps"]:
        raise ValueError("incomplete control stream")
    adapter = new_adapter(spec, replaying=True)
    try:
        seed_reset(spec.seed)
        adapter.reset((spec.suite, spec.task_id), spec.seed)
        if not matching_layout(initial_state(adapter, spec), header, tolerance=0):
            raise ValueError("layout mismatch")
        env = native_environment(adapter)
        tool = env.robots[0].gripper
        item = PhysicsSamples(env, score["declaration"]).objects[role]
        pads = [tool.important_geoms[side + "_fingerpad"] for side in ("left", "right")]
        low = None
        streak = best = 0
        start = None
        peak = 0.0
        for i, frame in enumerate([header] + samples):
            env.sim.data.qpos[:] = np.asarray(frame["qpos"])
            env.sim.data.qvel[:] = np.asarray(frame["qvel"])
            env.sim.forward()
            z = float(env.sim.data.get_body_xpos(item.root_body)[2])
            left, right = [bool(env.check_contact(item, side)) for side in pads]
            if not (left or right):
                low = z
            if left and right and low is not None:
                peak = max(peak, z - low)
            if left and right and low is not None and z - low >= 0.035:
                streak += 1
                if streak > best:
                    best = streak
                    start = i - streak + 1
            else:
                streak = 0
        return dict(
            task=row["task"],
            seed=spec.seed,
            role=role,
            consecutive_bilateral_ticks=best,
            first_tick_of_longest_run=start,
            peak_lift_under_bilateral_m=peak,
            lift_witness=best >= 5,
            forward_samples=1 + len(samples),
            reset_ticks=header["reset_ticks"],
            extra_strategy_ticks=0,
            independent_terminal=score["independent_success"],
        )
    finally:
        adapter.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("task")
    args = parser.parse_args()
    plan = read(args.root / "supplemental-plan.json")
    if args.task not in plan["tasks"] or (args.root / "confirmation.json").exists():
        raise ValueError("outside supplemental development scope")
    for seed in plan["check"]:
        folder = args.root / "study" / args.task / "geometry/verification" / str(seed)
        dst = folder / "lift-witness.json"
        if not dst.exists():
            immutable(dst, audit(folder))
        print(read(dst), flush=True)
