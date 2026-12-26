"""Reconcile static registration and installed task classes. Never instantiate tasks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from cap_harness.external.registration import inspect_binding, reconcile

ROOT = Path(__file__).resolve().parents[1]


def load(rel):
    return json.loads((ROOT / rel).read_text())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=["robosuite", "robocasa365", "maniskill3"])
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    config = load("configs/vericap/program-evaluation.json")
    registered = reconcile(config, load("results/vericap-stage5-r5/external.json"),
                           load("validation-artifacts/vericap-programs/evaluation-five-v1/plan.json"))
    rows = []
    for row in registered:
        if row["source"].split("/")[0] != args.engine:
            continue
        native = inspect_binding(row["source"], row["task"], config)
        rows.append(dict(**row, native=native, interface="registered", calibration="pending",
                         reset_verified=0, replay_verified=0, shared_solver_verified=0))
    with args.output.open("x") as stream:
        json.dump(dict(executable=sys.executable, rows=rows), stream, ensure_ascii=False, indent=2)
    print(args.engine, len(rows), "bindings", sum(len(r["saved_indices"]) for r in rows), "slots")


if __name__ == "__main__":
    main()
