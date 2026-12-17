"""Standalone, read-locked validation for a reviewed familiar pilot. Never dispatch confirmation."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from vericap_adaptive import Adaptive
from vericap_aspire_compare import git
from vericap_confirm import digest, verify_services
from vericap_familiar import anchors, handoff, newly_lost, run_one
from vericap_panel import immutable, read

from cap_harness.vericap.familiar import ARMS, TASKS, contrast
from cap_harness.vericap.learning import decide_pool


def validation_plan(package, screening, agreed):
    chosen = screening.get("finalist")
    if (
        screening.get("status") != "advance"
        or chosen not in ARMS[1:]
        or chosen != agreed
        or chosen not in screening["eligible"]
    ):
        raise ValueError("unreviewed or ineligible finalist")
    keys = package["validation"]
    forbidden = set(screening["keys"]) | set(package["confirmation"])
    if len(set(keys)) != 6 or len(keys) != 6 or forbidden.intersection(keys):
        raise ValueError("invalid holdout partition")
    return dict(versions=["parent", chosen], keys=keys)


def lock_plan(panel):
    root = panel.root
    if (
        panel.plan.get("protocol") != "familiar-factorial-v1"
        or (root / "confirmation.json").exists()
    ):
        raise ValueError("not an open familiar pilot")
    development = read(root / "development-lock.json")
    approval = read(root / "review-agreement.json")
    if approval["confirmation"] or approval["purpose"] != "exploratory-validation":
        raise ValueError("unsupported scope")
    if approval["host"] != panel.verify_runtime() or git(panel.checkout, "status", "--porcelain"):
        raise ValueError("host changed")
    screen = {n: handoff(panel, n) for n in TASKS}
    if screen != read(root / "handoff-check.json"):
        raise ValueError("reviewed screening mismatch")
    selected = {name: v["finalist"] for name, v in screen.items() if v.get("finalist")}
    if selected != approval["finalists"]:
        raise ValueError("reviewed shortlist differs from sealed winners")
    schedule = {}
    for n, v in approval["finalists"].items():
        package = development["tasks"][n]
        if package["host"] != approval["host"]:
            raise ValueError("another host")
        schedule[n] = validation_plan(package, screen[n], v)
        for arm in schedule[n]["versions"]:
            spec = package["bindings"][arm]
            if digest(Path(spec["policy"])) != spec["source"]:
                raise ValueError("program changed")
    expected = {
        (n, v, str(k))
        for n, item in schedule.items()
        for v in item["versions"]
        for k in item["keys"]
    }
    path = root / "validation-lock.json"
    actual = {
        (f.parents[3].name, f.parents[2].name, f.name) for f in panel.dev.glob("*/*/validation/*")
    }
    if actual - expected or (actual and not path.exists()) or len(expected) != approval["slots"]:
        raise ValueError("unexpected validation slots")
    files = [
        "development-lock.json",
        "handoff-check.json",
        "review-agreement.json",
        "independent-final.md",
        "validation-launch",
        "restart.py",
        "sam_recovery.py",
        "validation-ops/src/cap_harness/vericap/familiar.py",
    ]
    files.extend(str(f.relative_to(root)) for f in sorted((root / "validation-ops").glob("*.py")))
    immutable(
        path,
        dict(
            tasks=schedule,
            host=approval["host"],
            tools={f: digest(root / f) for f in files},
            order="per task, keys in registration order, historical parent reviewed before corresponding challenger; at most one live key per arm",
            scope="exploratory only, no confirmation or deployment",
            workers=2 * len(schedule),
        ),
    )
    for n, item in schedule.items():
        immutable(panel.dev / n / "finalists.json", item["versions"])
    return development, schedule


def run_task(panel, task, package, spec, verify_only):
    parent, finalist = spec["versions"]

    def trial(arm, key):
        return run_one(panel, package, task, arm, key, verify_only=verify_only, split="validation")

    a, b = [], []
    with ThreadPoolExecutor(max_workers=1) as original:
        pending = original.submit(trial, parent, spec["keys"][0])
        for i, k in enumerate(spec["keys"]):
            old = pending.result()
            if i + 1 < len(spec["keys"]):
                pending = original.submit(trial, parent, spec["keys"][i + 1])
            new = trial(finalist, k)
            if newly_lost(old, new) or not all(anchors(x)["agreement"] for x in (old, new)):
                raise RuntimeError("pause on lost protection or changed window")
            a.append(old)
            b.append(new)
    vote = decide_pool({parent: a, finalist: b}, parent, spec["keys"])
    receipt = dict(
        keys=spec["keys"],
        versions=spec["versions"],
        pairs=contrast(a, b),
        winner=vote["winner"],
        status=vote["status"],
        scores={v: list(s) for v, s in vote["scores"].items()},
        confirmation=False,
    )
    immutable(panel.root / "evidence" / task / "exploratory.json", receipt)
    print(task, receipt, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("mode", choices=["lock", "run", "verify"])
    args = ap.parse_args()
    panel = Adaptive(args.root)
    with panel.lock():
        development, schedule = lock_plan(panel)
        if args.mode == "lock":
            print(schedule)
            return
        if args.mode == "run":
            verify_services(panel.root)
        if not schedule or 2 * len(schedule) > panel.plan["limits"]["workers"]:
            raise ValueError("outside capacity")
        with ThreadPoolExecutor(max_workers=len(schedule)) as executor:
            jobs = [
                executor.submit(
                    run_task, panel, n, development["tasks"][n], plan, args.mode == "verify"
                )
                for n, plan in schedule.items()
            ]
            for job in jobs:
                job.result()


if __name__ == "__main__":
    main()
