"""Recount exported panels with the standard library. No simulation or GPU needed."""

from __future__ import annotations

from collections import defaultdict
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(name):
    with (HERE / name).open() as data:
        return list(csv.DictReader(data))


def need(test, message):
    if not test:
        raise ValueError(message)


def recount():
    tasks = json.loads((HERE / "tasks.json").read_text())
    need([r["index"] for r in tasks] == list(range(40)), "invalid dataset indices")
    need(len({r["scope"] for r in tasks}) == 40, "duplicate environment binding")
    raw = {r["path"]: r for r in load("slots.csv")}
    need(sum(bool(r["loss"]) for r in raw.values()) == len(load("losses.csv")), "loss list")
    plan = defaultdict(list)
    seen = set()
    for row in load("panels-slots.csv"):
        phase, label, index = row["phase"], row["batch"], int(row["index"])
        plan[phase, label, index].append(row)
        if row["status"] == "not_issued_after_third_failure":
            need(phase == "final" and not row["path"], "unexpected unissued slot")
            continue
        need(row == raw[row["path"]], "export mismatch")
        need(row["scope"] == tasks[index]["scope"], "wrong task")
        need(row["seed"] not in seen, "repeated validation or test key")
        seen.add(row["seed"])
        need(not row["loss"] or row["passed"] == "False", "protection breach scored as a win")
        need(row["replay_steps"] == row["steps"], "incomplete replay")
        if row["passed"] == "True":
            need(
                row["independent"] == row["stable"] == "True"
                and row["program"] == "ok"
                and row["scoring_steps"] == "10"
                and not row["held"]
                and not row["unsupported"]
                and not row["unestablished"],
                "incomplete positive evidence",
            )
    observed = defaultdict(list)
    for row in load("panels.csv"):
        phase, label, index = row["phase"], row["batch"], int(row["index"])
        entries = sorted(plan.pop((phase, label, index)), key=lambda r: int(r["slot"]))
        n = 20 if phase == "final" else 10
        need([int(r["slot"]) for r in entries] == list(range(n)), "incomplete panel")
        actual = [r for r in entries if r["path"]]
        failures = [int(r["slot"]) for r in actual if r["passed"] != "True"]
        n_expected = failures[2] + 1 if phase == "final" and len(failures) >= 3 else n
        need(len(actual) == n_expected and entries[:n_expected] == actual, "stop boundary differs")
        wins = len(actual) - len(failures)
        losses = sum(bool(r["loss"]) for r in actual)
        qualify = (
            wins >= 18
            if phase == "final"
            else wins >= 9 and not losses and all(r["status"] == "complete" for r in actual)
        )
        need(
            (
                int(row["planned"]),
                int(row["passed"]),
                int(row["executed"]),
                int(row["protected_loss_slots"]),
                row["qualified"] == "True",
            )
            == (n, wins, len(actual), losses, qualify),
            "different verdict",
        )
        observed[phase, label].append((index, wins, losses, qualify))
    need(not plan, "unexpected panel slots")
    for (phase, label), items in observed.items():
        if phase == "final":
            need(sorted(t[0] for t in items) == list(range(40)), "missing test task")
        total = sum(t[1] for t in items)
        qualified = all(t[3] for t in items) and (phase != "final" or total >= 760)
        print(
            phase,
            label,
            f"{total}/{len(items) * (20 if phase == 'final' else 10)}",
            "losses",
            sum(t[2] for t in items),
            "weak",
            [i for i, _, _, q in items if not q],
            "qualified",
            qualified,
        )


if __name__ == "__main__":
    recount()
