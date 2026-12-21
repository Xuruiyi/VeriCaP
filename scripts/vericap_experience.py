"""Develop a release-height hypothesis and audit registered, freshly executed triples."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from vericap_development_report import report
from vericap_program_pilot import BASE, read, registration
from vericap_program_report import check

from cap_harness.artifacts import atomic_json
from cap_harness.vericap.learning import first_change
from cap_harness.vericap.programs.lesson import RimRule

CALLERS = ("plate", "upper_clear", "lower_close")
ARMS = ("geometric", "fixed", "conditional")


def events(path, key):
    rows = [json.loads(line) for line in (path / "events.jsonl").read_text().splitlines()]
    return [r for r in rows if r["event"] == key]


def propose(history, development):
    rim = history["rim"]
    check(
        rim["decision"] == "transfer_candidate"
        and rim["counts"]["issued_rescue"] > 0
        and not rim["counts"].get("loss"),
        "unqualified constant",
    )
    fixed = rim["observed_delta_m"]
    source = []
    for caller in CALLERS:
        path = development / caller / "0000"
        for load in events(path, "load"):
            if "shift" in load:
                source.append(dict(caller=caller, step=load["step"], drop=-float(load["shift"][2])))
    if not source:
        raise ValueError("no measured vertical errors")
    # Research hypothesis: keep the observed upper band plus tracking reserve,
    # reducing the unsupported fall above the rim on unconstrained releases.
    drops = [r["drop"] for r in source]
    threshold = round(float(np.ceil(max(drops) * 1000)) / 1000, 4)
    candidate = min(fixed, round(threshold + 0.003, 4))
    rules = (
        RimRule("geometry-v0", 0.0, 0.0, 0.0, 0.0),
        RimRule("rim-v1", fixed, fixed, 0.0, 0.0),
        RimRule("rim-v2-trial", fixed, candidate, 0.001, threshold),
    )
    return dict(
        rules={k: json.loads(v.export()) for k, v in zip(ARMS, rules, strict=True)},
        sources=source,
        prior="results/libero40/transfer.json",
        observed_failures=[x for x in rim["pairs"] if x["event"] == "rescue"],
        hypothesis="Reduce free fall on small measured drops without losing support.",
        attribution="Researcher specified 3 mm tracking reserve and exit exclusion. System estimated the drop band from development lifts.",
        applicability="parallel jaws, single measured rim, free exit, no closure",
        risk="Early contact can stall the descent before release, as in the original failed cases.",
        expected="Only final descent command may change first; keep existing IK and collision preflight.",
        fallback="rim-v1",
        gate="strict net rescue vs both, no losses, no new protection breach, two callers, verified divergence, complete evidence",
    )


def load_policy(library, expected=None):
    if expected is None:
        version = read(library / "after.json")["active"]
    else:
        version = RimRule.load(expected.split("=", 1)[1]).version
    if version not in {"geometry-v0", "rim-v1", "rim-v2-trial"}:
        raise ValueError("unknown policy version")
    rule = RimRule.load((library / f"{version}.json").read_text())
    policy = "shared-rim=" + rule.export()
    if rule.version != version or (expected and policy != expected):
        raise ValueError("library differs from the registered rule")
    return policy


def recheck(folder, start, source):
    """Snapshot only the retained public policy and a fresh test of episode isolation."""
    import shutil

    src = source / "library"
    policy = load_policy(src)
    rule = RimRule.load(policy.split("=", 1)[1])
    library = folder / "library"
    library.mkdir()
    for f in ("after.json", rule.version + ".json"):
        shutil.copyfile(src / f, library / f)
    row = registration(["plate"], start, 1, "shared")["rows"][0]
    return dict(
        rows=[dict(row, case="ordinary"), dict(row, case="reloaded", arm="active", policy=policy)],
        planner="shared",
        pairs="same plate, built-in vs after.json in a fresh process",
        parent=source.name,
        seed=start,
    )


def experiment(folder, start):
    hypothesis = propose(read(Path("results/libero40/transfer.json")), BASE / "ref2r")
    library = folder / "library"
    library.mkdir()
    atomic_json(folder / "proposal.json", hypothesis)
    rows = []
    for arm, rule in hypothesis["rules"].items():
        atomic_json(library / (rule["version"] + ".json"), rule)
        for row in registration(CALLERS, start, 1, "shared")["rows"]:
            rows.append(
                dict(
                    row,
                    case=row["case"] + "_" + arm,
                    caller=row["case"],
                    arm=arm,
                    policy="shared-rim=" + RimRule(**rule).export(),
                )
            )
    atomic_json(library / "before.json", dict(active=hypothesis["fallback"]))
    return dict(
        rows=rows,
        planner="shared",
        pairs="within caller: geometry, reviewed fixed, trial",
        decision=hypothesis["gate"],
        training="ref2r and historical transfer",
        seed=start,
    )


def measure(folder, row):
    path = folder / row["case"] / "0000"
    score = read(path / "score.json")
    key = read(path / "request.json")["episode"]
    check(
        key == row["episode"]
        and score["initial_layout_matches"]
        and not any(score["initial_state_max_error"].values()),
        "reset mismatch",
    )
    loads = events(path, "library")
    check(
        len(loads) == 1 and ("shared-rim=" + loads[0]["rule"]) == row["policy"],
        "wrong policy loaded",
    )
    choice = events(path, "release_decision")
    descents = events(path, "descent")
    return dict(
        task=row["caller"],
        seed=key["seed"],
        steps=score["strategy_steps"],
        native_journal=str(path / "native.jsonl"),
        issued_journal=str(path / "issued.jsonl"),
        registered_reset_matches=True,
        passed=read(path / "row.json")["passed"],
        lost=read(path / "row.json")["lost"],
        code=events(path, "proposal")[0]["code"],
        version=loads[0]["version"],
        choices=choice,
        descents=[v["step"] + 1 for v in descents],
    )


def compare(a, b):
    difference = first_change(a, b)
    check(a["code"] == b["code"], "changed opening code")
    event = (
        ("retained" if b["passed"] else "loss")
        if a["passed"]
        else ("rescue" if b["passed"] else "both_failed")
    )
    issued = difference["kind"] == "issued"
    explained = (
        issued and difference["tick"] in a["descents"] and difference["tick"] in b["descents"]
    )
    return dict(
        event=event,
        **difference,
        explained=explained,
        protection_loss=bool(set(b["lost"]) - set(a["lost"])),
    )


def decide(pairs):
    reasons = []
    for comparator in ("geometric", "fixed"):
        sample = [p[comparator] for p in pairs]
        counts = Counter(x["event"] for x in sample)
        if counts["loss"] or any(x["protection_loss"] for x in sample):
            reasons.append("harm vs " + comparator)
        if counts["rescue"] <= counts["loss"]:
            reasons.append("no net rescue vs " + comparator)
        if any(
            (x["kind"] != "identical" or x["event"] == "rescue") and not x["explained"]
            for x in sample
        ):
            reasons.append("unattributed change vs " + comparator)
    if len({p["caller"] for p in pairs if p["fixed"]["explained"]}) < 2:
        reasons.append("insufficient cross-caller activation")
    return reasons


def verify_recheck(folder):
    summary = report(folder)
    rows = read(folder / "plan.json")["rows"]
    before, after = [folder / r["case"] / "0000" for r in rows]
    active = load_policy(folder / "library")
    rule = RimRule.load(active.split("=", 1)[1])
    choices = events(after, "release_decision")
    check(
        not events(before, "library") and not events(before, "release_decision"),
        "episode contamination",
    )
    check(
        [x["rule"] for x in events(after, "library")] == [rule.export()]
        and all(x["version"] == rule.version for x in choices)
        and choices,
        "retained rule not called",
    )
    check(
        read(before / "request.json")["pid"] != read(after / "request.json")["pid"], "shared worker"
    )

    def sample(path):
        request = read(path / "request.json")
        return dict(
            task=request["index"],
            seed=request["episode"]["seed"],
            registered_reset_matches=read(path / "score.json")["initial_layout_matches"],
            native_journal=str(path / "native.jsonl"),
            issued_journal=str(path / "issued.jsonl"),
            steps=read(path / "native.json")["steps"],
        )

    delta = first_change(sample(before), sample(after))
    if rule.version == "rim-v1":
        check(delta["kind"] == "identical", "fallback diverged from the retained constant")
    return dict(summary=summary, actual=choices, control=delta)


def review(folder):
    summary = report(folder)
    plan = read(folder / "plan.json")
    rows = {(r["caller"], r["arm"]): measure(folder, r) for r in plan["rows"]}
    pairs = []
    for caller in CALLERS:
        a, b, c = [rows[caller, arm] for arm in ARMS]
        pairs.append(
            dict(
                caller=caller,
                seed=c["seed"],
                choices=c["choices"],
                fixed=compare(b, c),
                geometric=compare(a, c),
                historical=compare(a, b),
            )
        )
    reasons = decide(pairs)
    return dict(
        summary=summary,
        pairs=pairs,
        rejected=reasons,
        active="rim-v1" if reasons else "rim-v2-trial",
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--record", action="store_true")
    args = p.parse_args()
    if (args.folder / "plan.json").is_file() and "parent" in read(args.folder / "plan.json"):
        if args.record:
            p.error("recheck is read-only")
        print(json.dumps(verify_recheck(args.folder), indent=2))
        return
    result = review(args.folder)
    if args.record:
        path = args.folder / "library" / "after.json"
        with path.open("x") as f:
            json.dump(dict(active=result["active"], rejections=result["rejected"]), f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
