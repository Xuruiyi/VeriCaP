"""Verify the split evaluator and controller locks before consuming any validation cell."""

from __future__ import annotations

import argparse
from pathlib import Path

from vericap_adaptive import Adaptive
from vericap_aspire_compare import git
from vericap_confirm import digest, verify_services
from vericap_mechanism_pilot import (
    development_plan,
    execute,
    freeze,
    screen,
    validation_plan,
    verify,
)
from vericap_panel import immutable, read

from cap_harness.vericap.familiar import contrast
from cap_harness.vericap.learning import verdict
from cap_harness.vericap.mechanisms import TRANSFER, eligible_pair, entry_effect


def evaluator_check(root):
    if not (root / "replay-lock.json").exists():
        # New single-host pilots use the same clean checkout for execution and replay.
        host = read(root / "development-lock.json")["host"]
        if (
            git(root / "work", "rev-parse", "HEAD") != host
            or git(root / "work", "status", "--porcelain")
            or (root / "replay").exists()
            or (root / "recovery-grants.json").exists()
            or any(root.glob("study/*/*/development/*/review-recovery"))
        ):
            raise ValueError("missing replay or recovery lock")
        return dict(
            strategy=host,
            replay=host,
            reader=digest(Path(__file__)),
            holds=digest(root / "development-holds.json"),
        )
    lock = read(root / "replay-lock.json")
    for key, folder in (("strategy", "work"), ("replay", "replay")):
        if git(root / folder, "rev-parse", "HEAD") != lock[key] or git(
            root / folder, "status", "--porcelain"
        ):
            raise ValueError(f"{key} checkout changed")
    if any(digest(root / f) != v for f, v in lock["ops"].items()):
        raise ValueError("dispatch or recovery evidence changed")
    expected = set(read(root / "recovery-grants.json"))
    seen = {
        str(f.parent.with_name("review").relative_to(root))
        for f in root.glob("study/*/*/development/*/review-recovery/common-score.json")
    }
    if expected != seen:
        raise ValueError("unexpected recovery footprint")
    return dict(
        strategy=lock["strategy"],
        replay=lock["replay"],
        ops=digest(root / "replay-lock.json"),
        reader=digest(Path(__file__)),
        holds=digest(root / "development-holds.json"),
    )


def evaluate(selection, matrix, schedule):
    results = {}
    for name, entries in matrix.items():
        baseline = schedule[name]["versions"][0]
        old = entries[baseline]
        challenger = selection["selection"][name]["finalist"]
        detail = {}
        if challenger:
            new = entries[challenger]
            if len(new) != len(old):
                detail = dict(finalist=challenger, decision="hold")
            else:
                pairs = contrast(old, new)
                ok = pairs["01"] > pairs["10"] and all(
                    eligible_pair(a, b) for a, b in zip(old, new, strict=True)
                )
                detail = dict(
                    finalist=challenger,
                    pairs=pairs,
                    decision="research_candidate" if ok else "retain",
                )
        transfer = schedule[name]["transfer"]
        if transfer:
            on = TRANSFER[name]
            policy = transfer["choice"]
            if policy not in (baseline, on) or transfer["source"] == name:
                raise ValueError("wrong source or transfer arm")
            switches = {"off": baseline, "on": on, "source_updated": policy}
            if any(len(entries[arm]) != len(old) for arm in switches.values()):
                raise ValueError("incomplete transfer data")
            detail["transfer"] = dict(
                source=transfer["source"],
                bindings=switches,
                positions=[
                    dict(
                        key=a["seed"],
                        effect=entry_effect(a, b),
                        **{k: verdict(entries[v][i]) for k, v in switches.items()},
                    )
                    for i, (a, b) in enumerate(zip(old, entries[on], strict=True))
                ],
                vs_off=contrast(old, entries[policy]),
                vs_on=contrast(entries[on], entries[policy]),
            )
        results[name] = detail
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("mode", choices=("preflight", "admit", "validation", "verify"))
    args = ap.parse_args()
    panel = Adaptive(args.root)
    root = panel.root
    with panel.lock():
        dependencies = evaluator_check(root)
        lock = freeze(panel)
        selection = screen(panel, verify(panel, lock, development_plan(panel), "development"))
        if args.mode == "preflight":
            immutable(root / "review-inputs.json", dependencies)
            print(selection, flush=True)
            return
        if dependencies != read(root / "review-inputs.json") or read(root / "review.json")[
            "inputs"
        ] != digest(root / "review-inputs.json"):
            raise ValueError("changed evaluator or review inputs")
        schedule = validation_plan(panel, selection)
        expected = {
            (n, v, str(k)) for n, t in schedule.items() for v in t["versions"] for k in t["keys"]
        }
        if any(
            (d.parents[2].name, d.parents[1].name, d.name) not in expected
            for d in panel.dev.glob("*/*/validation/*")
        ):
            raise ValueError("outside reviewed validation scope")
        if args.mode == "admit":
            print(schedule, flush=True)
            return
        if args.mode == "validation":
            verify_services(root)
            execute(panel, lock, schedule, "validation", min(6, panel.plan["limits"]["workers"]))
        result = evaluate(selection, verify(panel, lock, schedule, "validation"), schedule)
        immutable(root / "validation-results.json", result)
        print(result, flush=True)


if __name__ == "__main__":
    main()
