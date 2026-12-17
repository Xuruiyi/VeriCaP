"""Registered, one-variable ablation from the first public bowl programs."""

from __future__ import annotations

import argparse
import hashlib
import shutil
import time

from vericap_libero40_batch import batch_path, launch, read, verify
from vericap_libero40_trial import lines

from cap_harness.artifacts import atomic_json

SOURCE = "bowls01"
CANDIDATE = "rimClearance01"
EXPOSED = [10, 12, 17, 18, 31, 32, *range(34, 40)]
POLICY = "src/cap_harness/vericap/libero40/bowls.py"


def descent_start(folder):
    for item in lines(folder / "events.jsonl"):
        if item["event"] == "move" and item["tol"] == 0.0015 and item["speed"] == 0.005:
            return item["start"]
    return None


def register_ablation():
    source, root = batch_path("dev", SOURCE), batch_path("dev", CANDIDATE)
    verify(source)
    plan = read(source / "plan.json")
    tasks = [
        t for t in plan["tasks"] if descent_start(source / f"{t['index']:02d}" / "0000") is not None
    ]
    if sorted(t["index"] for t in tasks) != EXPOSED:
        raise ValueError("actual exposure differs from the development registration")
    root.mkdir()
    shutil.copytree(source / "code", root / "code")
    target = root / "code" / POLICY
    code = target.read_text()
    original = "_move(bot, plan.release, R, speed=.005, tol=.0015)"
    if code.count(original) != 1:
        raise ValueError("wrong baseline")
    target.write_text(
        code.replace(original, "_move(bot, plan.release + .013 * _Z, R, speed=.005, tol=.0015)")
    )
    sources = read(source / "sources.json")
    sources[POLICY] = hashlib.sha256(target.read_bytes()).hexdigest()
    atomic_json(root / "sources.json", sources)
    plan.update(
        tasks=tasks,
        jobs=3,
        gpu=0,
        started=time.time(),
        evidence={
            "source": SOURCE,
            "change": "add 0.013 m to final descent TCP Z only",
            "plan": "results/libero40/transfer-plan.md",
        },
    )
    atomic_json(root / "plan.json", plan)
    launch(root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["ablate"])
    if parser.parse_args().command == "ablate":
        register_ablation()
