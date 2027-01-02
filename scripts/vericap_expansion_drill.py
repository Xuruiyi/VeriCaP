"""Offline substitute material only. No robot, policy, subscription or stage credentials."""

from dataclasses import replace
from itertools import combinations
import json
from pathlib import Path
import sys

from vericap_expansion import registration, run_window

from cap_harness.vericap.programs.expansion import AXES, MAX_ATTEMPTS, TOTAL, Completion


def synthetic_plan():
    rows = []
    for batch in range(1, 5):
        pairs = list(combinations(AXES, 2))
        for group in [*AXES, "Combination"]:
            for i in range(5 if group == "Combination" else 10):
                task = f"synthetic-{batch}-{i}"
                row = dict(
                    slot=str(len(rows)),
                    batch=batch,
                    task=task,
                    layout=f"mock-{len(rows)}",
                    group=group,
                    arm="model",
                    axes=list(pairs[i + 5 * ((batch - 1) % 2)])
                    if group == "Combination"
                    else [group],
                )
                rows.append(row)
                if group == "Combination":
                    rows.append(dict(row, arm="rule", slot=str(len(rows))))
    return registration(
        rows,
        version="drill-only",
        candidate="synthetic",
        accepted_version="drill-only",
        accepted_candidate="synthetic",
    )


def synthetic_receipt(row):
    slot = row["slot"]
    ids = tuple(f"mock-{slot}-{k}" for k in range(3)) if row["arm"] == "model" else ()
    return Completion(
        slot,
        "drill-only",
        row["group"],
        row["task"],
        row["layout"],
        row["arm"],
        True,
        True,
        requests=len(ids),
        request_ids=ids,
        tokens=0,
    )


class Substitute:
    """In-memory host substitute restricted to the generated rows."""

    def __init__(self):
        self.rows = synthetic_plan()["rows"]
        self.receipts = {}
        self.issued = []
        self.approved = set()
        self.reads = 0

    def review(self, plan, journal, history, in_flight, prefix):
        if (
            plan != synthetic_plan()
            or not journal.is_file()
            or not prefix
            or any(self.receipts.get(r.slot) != r for r in history)
            or set(self.receipts).difference(r.slot for r in history) - {in_flight}
        ):
            raise ValueError("substitute prefix or plan changed")
        return self.approved

    def begin_window(self, history, prefix, releases, pause):
        return self.approved

    def service_ready(self):
        self.reads += 1
        if self.reads > TOTAL:
            raise OSError("substitute window is closed")
        return True

    def run_slot(self, row):
        if row != self.rows[len(self.issued)]:
            raise ValueError("out of order or repeated issue")
        self.issued.append(row["slot"])
        self.receipts[row["slot"]] = synthetic_receipt(row)

    def receipt(self, row):
        return self.receipts.get(row["slot"])


class Thresholds(Substitute):
    def run_slot(self, row):
        super().run_slot(row)
        slot = row["slot"]
        # Exactly two combination losses, four on each axis.
        local = int(slot) % 60
        if (local < 50 and local % 10 == 7) or (
            row["batch"] % 2 and local in (50, 53)
        ):
            self.receipts[slot] = replace(self.receipts[slot], passed=False, failure=f"mock-{slot}")


def drill(folder: Path):
    folder.mkdir(exist_ok=False)
    plan, host = synthetic_plan(), Thresholds()
    journal = folder / "substitute.jsonl"
    (folder / "registration.json").write_text(json.dumps(plan, indent=2) + "\n")
    checkpoints = []
    for expected in [20, 20, 15] * 4:
        previous = len(host.issued)
        report = run_window(plan, journal, host=host)
        issued = plan["rows"][previous:report["completed"]]
        models = sum(r["arm"] == "model" for r in issued)
        if models != expected or host.reads != report["completed"] or report["decision"] not in (
            "checkpoint",
            "complete",
        ):
            raise ValueError(f"unexpected substitute checkpoint: {report}")
        checkpoints.append(
            dict(
                completed=report["completed"],
                batch_end=report["batch_end"],
                model=models,
                requests=report["requests"],
                prefix=report["prefix"],
            )
        )
    if (
        not report["passed_all_thresholds"]
        or report["requests"] != MAX_ATTEMPTS
        or report["unstarted"] != 0
        or report["comparisons"] != {"both_pass": 16, "model_only": 2, "rule_only": 2}
        or sum(r["batch_end"] for r in checkpoints) != 4
        or run_window(plan, journal, host=host) != report
        or host.reads != TOTAL
    ):
        raise ValueError("substitute final audit failed")
    summary = dict(
        material="synthetic only",
        real_attempts=0,
        real_controls=0,
        live_quota_reads=0,
        mock_service_checks=host.reads,
        windows=checkpoints,
        terminal=report,
    )
    (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    drill(Path(sys.argv[1]))
