"""Hold the measured wrist reference before opening, using the remaining ten positions."""

import argparse
from pathlib import Path

from vericap_contact_panel import (
    TRAY,
    Adaptive,
    assess_pair,
    bind,
    cell,
    check,
    digest,
    dispatch,
    git,
    historical,
    immutable,
    inventory,
    read,
    seal,
    verdict,
)

VERSION = "nested_seat"


def freeze(panel):
    root = panel.root
    parent = read(root / "development-lock.json")
    spec = read(root / "addon.json")
    keys = panel.tasks[TRAY]["development"]
    if (
        panel.plan["protocol"] != "familiar-contact-v4"
        or git(panel.checkout, "status", "--porcelain")
        or git(panel.checkout, "rev-parse", "HEAD^") != parent["host"]
        or spec["keys"] != keys
        or len(keys) + parent["budget"] > 90
        or (spec["candidate"], spec["task"]) != (VERSION, TRAY)
        or any(digest(root / f) != h for f, h in parent["files"].items())
    ):
        raise ValueError("invalid supplemental registration")
    host = panel.verify_runtime()
    tasks = parent["tasks"]
    for name, p in tasks.items():
        panel.prepare(name, verify_only=True)
        if digest(panel.run_root / name / "frame/layouts.json") != p["layouts"]:
            raise ValueError("changed layout set")
        p["host"] = host
    tasks[TRAY]["bindings"].update(bind(panel, TRAY, [VERSION]))
    files = parent["files"] | {
        f: digest(root / f)
        for f in (
            "addon.json",
            "seat-launch",
            "high-addon.md",
            "development-lock.json",
            "high-plan.md",
            "screen.json",
        )
    }
    lock = dict(host=host, files=files, tasks=tasks, parent=parent["host"], keys=keys)
    immutable(root / "addon-lock.json", lock)
    return lock


def supplement(panel, lock, *, verify):
    root = panel.root
    refs = historical(panel)
    old = read(root / "development-lock.json")
    expected = set()
    rows = []
    for key in lock["keys"]:
        ref = refs.get((TRAY, key)) or cell(panel, old, TRAY, "nested_lift", key, True)
        expected.add(panel.dev / TRAY / VERSION / "addon" / str(key))
        row = cell(panel, lock, TRAY, VERSION, key, verify, phase="addon")
        decision = assess_pair(ref, row)
        rows.append(
            dict(key=key, passed=verdict(row), before=verdict(ref), steps=row["steps"], **decision)
        )
        if decision["hold"]:
            print("HOLD", key, flush=True)
            break
    inventory(panel, expected, "addon")
    saved = [r for r in rows if r["passed"] and not r["before"]]
    ok = (
        len(rows) == len(lock["keys"])
        and all(r["passing"] for r in rows)
        and bool(saved)
        and all(r["change"] == "issued" for r in saved)
    )
    report = dict(admissible=[VERSION] if ok else [], checks=rows)
    immutable(root / "addon-screen.json", report)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("phase", choices=("freeze", "addon", "seal", "test", "check"))
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    panel = Adaptive(args.root)
    root = panel.root
    if not 1 <= args.workers <= panel.plan["limits"]["workers"]:
        raise ValueError("worker limit")
    with panel.lock():
        if args.phase != "freeze" and not (root / "addon-lock.json").exists():
            raise ValueError("freeze extension first")
        lock = freeze(panel)
        if args.phase == "freeze":
            print(lock["host"], len(lock["keys"]))
            return
        if args.phase == "addon" and any(
            (root / p).exists() for p in ("addon-screen.json", "test-lock.json")
        ):
            raise ValueError("supplement closed")
        if args.phase in ("test", "check") and not (root / "test-lock.json").exists():
            raise ValueError("seal first")
        appendix = supplement(panel, lock, verify=args.phase != "addon")
        if args.phase == "addon":
            print(appendix)
            return
        final = seal(panel, lock, appendix=appendix)
        if args.phase == "seal":
            print("sealed", len(final["order"]))
            return
        if args.phase == "test":
            dispatch(panel, final, final["order"], args.workers)
        check(panel, final)


if __name__ == "__main__":
    main()
