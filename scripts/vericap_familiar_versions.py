"""Sign or run a familiar task binding using its independent Wave 0 comparison."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from cap_harness.artifacts import atomic_json
from cap_harness.vericap.release import read_json
from scripts.vericap_wave0 import run_cell


def versions(review, registration):
    tasks = defaultdict(list)
    for row in review["rows"]:
        scope = ":".join(map(str, row["identity"][:3]))
        tasks[scope].append(row)
    result = {}
    for scope, rows in tasks.items():
        unsettled, losses, initial_mismatches = [], [], []
        positive = []
        for row in rows:
            key = row["key"]
            old, new = row["reference"], row["candidate"]
            comparison = row.get("raw_comparison") or {}
            initial = (comparison.get("state_max_error") or {}).get("initial")
            if initial != {"qpos": 0., "qvel": 0.} and initial is not None:
                initial_mismatches.append(key)
            if (initial is None or old.get("score_status") not in {"true", "false"}
                    or new.get("score_status") not in {"true", "false"}):
                unsettled.append(key)
            if (row["native_stop"] == "loss" or row["independent"] == "loss"
                    or row["new_protection_failures"]
                    or (old.get("strategy_native_first_success_step") is not None
                        and new.get("strategy_native_first_success_step") is None)):
                losses.append(key)
            if initial == {"qpos": 0., "qvel": 0.} and row["independent"] == "double_success":
                positive.append(key)
        if losses or initial_mismatches:
            ruling = "留用 Wave 0"
        elif unsettled or not positive:
            ruling = "待补证"
        else:
            ruling = "接入当前宿主"
        result[scope] = {
            "ruling": ruling,
            "host": "current" if ruling == "接入当前宿主" else "old",
            "fallback_host": "old",
            "action_commit": registration["old_commit"],
            "keys": [row["key"] for row in rows],
            "support_keys": positive, "unsettled_keys": unsettled, "loss_keys": losses,
            "initial_mismatch_keys": initial_mismatches,
            "native_pairs": dict(Counter(row["native_stop"] for row in rows)),
            "independent_pairs": dict(Counter(row["independent"] for row in rows)),
            "new_protection_failures": {row["key"]: row["new_protection_failures"] for row in rows
                                        if row["new_protection_failures"]},
            "receipts": {row["key"]: {arm: row[arm].get("source_run") for arm in ("reference", "candidate")}
                         for row in rows},
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True, dest="command")
    sign = commands.add_parser("derive")
    sign.add_argument("--independent", required=True, type=Path)
    sign.add_argument("--registration", required=True, type=Path)
    sign.add_argument("--output", required=True, type=Path)
    run = commands.add_parser("run-registered")
    run.add_argument("--versions", required=True, type=Path)
    run.add_argument("--index", required=True, type=int)
    run.add_argument("--output-root", required=True, type=Path)
    run.add_argument("--fallback", action="store_true")
    args = parser.parse_args()
    if args.command == "derive":
        registration = args.registration.resolve()
        comparison = args.independent.resolve()
        result = versions(read_json(comparison), read_json(registration))
        atomic_json(args.output, {"registration": str(registration), "independent_review": str(comparison), "tasks": result})
        print(json.dumps({task: value["ruling"] for task, value in result.items()}, ensure_ascii=False))
        return 0
    bindings = read_json(args.versions)
    settings = read_json(Path(bindings["registration"]))
    cell = next(row for row in settings["cells"] if row["index"] == args.index)
    scope = f"{cell['benchmark']}:{cell['suite']}:{cell['task_id']}"
    rule = bindings["tasks"][scope]
    host = rule["fallback_host"] if args.fallback else rule["host"]
    args.output_root.mkdir(parents=True, exist_ok=False)
    registration = args.output_root / "deployment.json"
    atomic_json(registration, settings | {"cells": [cell], "version_rule": rule, "chosen_host": host})
    return run_cell(registration, host, args.index, 1)


if __name__ == "__main__":
    raise SystemExit(main())
