"""Replay saved contract controls and label physical failure intervals."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from cap_harness.contracts import ArmCommand, RobotAction
from cap_harness.libero.adapter import LiberoAdapter
from cap_harness.robosuite.adapter import RobosuiteAdapter
from cap_harness.validation.evaluators.vericap import ContractAuditOracle, audit_declaration


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def replay(root):
    cfg = read(root / "run.json")
    public = read(root / "source/vericap.json")
    saved = read(root / "evaluation/vericap.json")
    declaration = audit_declaration(public["scope"])
    options = {"camera_width": 96, "camera_height": 96, "horizon": cfg["capture"]["max_steps"]}
    if cfg["benchmark"] == "libero-pro":
        adapter = LiberoAdapter(continue_on_success=True, init_mode=cfg["init_mode"], **options)
    else:
        adapter = RobosuiteAdapter(**options)
    boundaries = defaultdict(list)
    for boundary in saved["boundaries"]:
        boundaries[boundary["step"]].append(boundary["boundary"])
    failed = [
        event for event in public["stages"]
        if event["event"] == "motion" and event["completion"] == "failed"
    ]
    by_window = [
        {"start_step": event["start_step"] + 1, "end_step": event["step"], "stage": event["stage"],
         "code": event["code"], "intended_contact": event["intended_contact"],
         "unexpected_contact_ticks": 0, "unexpected_pairs": {}, "load_contact_ticks": 0,
         "load_contact_pairs": {}} for event in failed
    ]
    max_delta = 0.0
    try:
        adapter.reset((cfg["suite"], cfg["task_id"]), cfg["seed"])
        oracle = ContractAuditOracle(adapter, declaration)
        sim = oracle.env.sim
        for boundary in boundaries[0]:
            oracle.mark(boundary, 0)
        for line in (root / "episode/steps.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if not row["ok"]:
                continue
            arm = row["action"]["arms"]["primary"]
            result = adapter.native_step(RobotAction({"primary": ArmCommand(
                arm["mode"], arm["target"]["$array_inline"], arm["gripper_position"], arm["embodiment"],
            )}))
            step = row["step_index"]
            expected = row["robot_state"]["joint_positions"]["primary"]["$array_inline"]
            max_delta = max(max_delta, float(np.max(np.abs(
                result.observation.robot_state.joint_positions["primary"] - expected,
            ))))
            oracle.after_step(step)
            intervals = [item for item in by_window if item["start_step"] <= step <= item["end_step"]]
            if intervals:
                pairs = set()
                load_pairs = set()
                target_role = oracle.stage_roles.get(oracle.phase)
                native_name = declaration["audit"].get("bodies", {}).get(target_role)
                is_transfer = next(stage["op"] == "place" for stage in declaration["policy"]["stages"]
                                   if stage["name"] == oracle.phase)
                for index in range(sim.data.ncon):
                    collision = sim.data.contact[index]
                    names = [sim.model.geom_id2name(i) or "" for i in (collision.geom1, collision.geom2)]
                    robots = sum(name.startswith(("gripper", "robot")) for name in names)
                    if robots != 1:
                        if robots == 0 and native_name and is_transfer and sum(
                            name.startswith(native_name) for name in names
                        ) == 1:
                            load_pairs.add(" ↔ ".join(sorted(names)))
                        continue
                    robot, other = sorted(names, key=lambda name: not name.startswith(("robot", "gripper")))
                    if native_name and other.startswith(native_name) and robot.startswith("gripper"):
                        continue
                    pairs.add(" ↔ ".join((robot, other)))
                for interval in intervals:
                    interval["unexpected_contact_ticks"] += bool(pairs)
                    interval["load_contact_ticks"] += bool(load_pairs)
                    for pair in pairs:
                        counter = interval["unexpected_pairs"]
                        counter[pair] = counter.get(pair, 0) + 1
                    for pair in load_pairs:
                        counter = interval["load_contact_pairs"]
                        counter[pair] = counter.get(pair, 0) + 1
            for boundary in boundaries[step]:
                oracle.mark(boundary, step)
        return {"run": str(root), "max_joint_error_rad": max_delta, "failed_windows": by_window,
                "audit": oracle.report()}
    finally:
        adapter.close()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("runs", nargs="+", type=Path)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    with args.out.open("w", encoding="utf-8") as out:
        for path in args.runs:
            result = replay(path)
            out.write(json.dumps(result, allow_nan=False, ensure_ascii=False) + "\n")
            out.flush()


if __name__ == "__main__":
    main()
