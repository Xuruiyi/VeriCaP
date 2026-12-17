"""Isolated development checks. No selection by test outcomes and no edits to the shared library."""

from __future__ import annotations

import argparse
import fcntl
from pathlib import Path

from vericap_panel import Experiment, immutable, read

from cap_harness.vericap.learning import Proposal, backward_tasks, paired_evidence, verdict


def fixed_tool(panel):
    name = "spill_wipe-0"
    initial = panel.incumbent(name)
    probe = Proposal(
        "tcp",
        "calibration",
        initial.code,
        "same program, correct the fixed wrist-to-tool transform in IK",
        initial.name,
    )
    seeds = read(panel.root / "study-plan.json")["dev"]
    rows = panel.test_candidate(name, probe, "development", seeds)
    reference = [read(panel.dev / name / "parent/development" / str(k) / "row.json") for k in seeds]

    def measured(r):
        samples = [e["wiped_by_tool"] for e in r["common"]["physical_trace"]]
        return dict(
            steps=r["steps"],
            contact_ticks=sum(e["tool_surface_contact"] is True for e in samples),
            cleared=len(samples[-1]["cleared_regions"]),
            total=len(r["common"]["spill_regions"]),
            terminal=verdict(r),
        )

    report = dict(
        paired=paired_evidence(reference, rows),
        old=list(map(measured, reference)),
        new=list(map(measured, rows)),
    )
    immutable(panel.dev / name / "fixed-tcp.json", report)
    return report


def blind(panel, attempt):
    config = read(panel.root / "blind-protocol.json")
    if not 1 <= attempt <= config["max_program_versions"]:
        raise ValueError("verifier attempt limit")
    name = config["task"]
    if attempt > 1:
        last = read(panel.dev / name / f"blind-{attempt - 1}/grade.json")
        if last["task_pass"]:
            raise ValueError("prior verifier succeeded")
    code = (panel.root / "blind" / f"verifier-{attempt}.py").read_text()
    candidate = Proposal(
        f"blind-{attempt}", "independent", "" + code, "independent release implementation"
    )
    rows = panel.test_candidate(name, candidate, "verification", config["dev_seeds"])
    combined = sum(verdict(r) is True and r["native_stop"] is True for r in rows)
    report = dict(
        attempt=attempt,
        combined=combined,
        task_pass=combined >= 4,
        trials=len(rows),
        skill="requires separate action audit",
        used_in_confirmation=False,
    )
    immutable(panel.dev / name / candidate.name / "grade.json", report)
    return report


def old_task(panel):
    prior = "8ee3ae3"
    skill = read(panel.library)["budgeted_joint"]["version"]
    name = read(panel.root / "study-plan.json")["old_task"]
    # Historical source exposure is a fixed diagnostic stratum, not a new transfer target.
    old = read(panel.history / "supplement/results.json")["rows"]
    matched = [r for r in old if r["task"] == name]
    if len(matched) != 10:
        raise ValueError("expected the ten registered old opportunities")
    rate = sum(verdict(r) is True for r in matched) / len(matched)
    queue = backward_tasks({name: dict(library=prior, development_rate=rate)}, skill)
    if queue != [name]:
        raise ValueError("task not eligible for a versioned backward test")
    immutable(
        panel.dev / name / "backward-plan.json",
        dict(prior=prior, version=skill, history_rate=rate, queue=queue),
    )
    panel.transfer()
    return read(panel.dev / name / "transfer.json")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("phase", choices=["tcp", "old", "blind"])
    parser.add_argument("--attempt", type=int, default=1)
    args = parser.parse_args()
    panel = Experiment(args.root)
    with (panel.root / (args.phase + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (panel.root / "confirmation.json").exists():
            raise ValueError("study closed before confirmation")
        panel.verify_runtime()
        print(
            {"tcp": fixed_tool, "old": old_task, "blind": lambda p: blind(p, args.attempt)}[
                args.phase
            ](panel)
        )


if __name__ == "__main__":
    main()
