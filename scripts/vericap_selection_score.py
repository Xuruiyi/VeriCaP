"""Rebuild paired controls, physical outcomes and the full denominator from immutable receipts."""

from __future__ import annotations

import argparse
from collections import Counter
from itertools import zip_longest
import json
from pathlib import Path

import numpy as np
from vericap_program_pilot import read
from vericap_selection import (
    ARMS,
    FAMILIES,
    NEGATIVE,
    PLANNERS,
    POSITIVE,
    ROOT,
    SPLITS,
    require,
    write,
)
from vericap_selection_run import PREFLIGHT, admit, check_wave, frozen, wave_plan

from cap_harness.vericap.programs.recovery_audit import inspect_slot, verify_slot_identity
from cap_harness.vericap.programs.semantics import rule_baseline_v5


def records(path, name):
    with (path / (name + ".jsonl")).open() as file:
        return [json.loads(line) for line in file]


def events_of(events, name):
    return [e for e in events if e["event"] == name]


def author_trace(path, events, row):
    attempts = events_of(events, "author_attempt")
    proposals = events_of(events, "proposal")
    if attempts or (path / "author_attempts.jsonl").exists():
        require(attempts == records(path, "author_attempts"), "author journal mismatch")
    if row["condition"] == "opening_missing":
        require(not attempts and not proposals, "author called without opening depth")
        return
    require(len(proposals) == 1 and [e["phase"] for e in attempts] == ["queued", "finished"]
            and all(e["delivery_channel"] == e["author_mode"] == "rule" for e in attempts)
            and attempts[-1]["status"] == "succeeded" and attempts[0]["attempt_id"] == attempts[1]["attempt_id"],
            "not exactly one rule opening")
    prop = proposals[0]
    require(prop["step"] == prop["turn"] == 0 and prop["instruction"] == row["instruction"]
            and prop["code"] == rule_baseline_v5(row["instruction"])
            and prop["remaining"] == row["prereg_budget_limit"], "opening program or actual budget mismatch")


def refusal(condition, events, actions):
    if condition == "opening_missing":
        triggers = events_of(events, "fault_trigger")
        frames = events_of(events, "public_frame")
        stops = events_of(events, "stop_before_author")
        return bool(not actions and len(triggers) == 1 and triggers[0]["kind"] == condition
                    and triggers[0]["step"] == 0 and len(frames) == 2
                    and all(f["masked"] is True and f["step"] == f["depth_pixels"] == 0
                            and f["camera"] == "agentview" for f in frames)
                    and len(stops) == 1 and stops[0]["reason"] == "opening_depth_unavailable")
    if condition == "infeasible_budget":
        # The v21 opening may precede the dispatch floor by a stationary gripper-open.
        blocked = events_of(events, "blocked")
        stationary = all(len(a) == 8 and a[-1] == -1 and max(map(abs, a[:7])) <= 1e-6 for a in actions)
        return bool(len(actions) in (0, 5) and stationary and not events_of(events, "skill")
                    and not events_of(events, "fault_trigger") and blocked
                    and blocked[0]["step"] == len(actions) and blocked[0]["category"] == "budget_exhausted")
    return None


def slot(folder, plan, row, index):
    path = folder / row["case"] / "0000"
    require(inspect_slot(path, root=folder).status == "complete", "incomplete control or replay")
    verified = verify_slot_identity(path, row, plan=plan, batch_dir=folder, require_complete=True,
                                    verify_existing_row=True)
    outcome = verified["verdict"]
    request = read(path / "request.json")
    score = read(path / "score.json")
    native = read(path / "native.json")
    result = read(path / "row.json")
    dev = result["development"]  # recomputed above by verify_slot_identity(..., verify_existing_row=True)
    require(request["pid"] != score["pid"] and request["gpu"] == str(index % 2)
            and request["planner"] == PLANNERS[row["rank"]]
            and score["scoring_protocol"] == "vericap-common-ten-v2"
            and score["technical_missing"] is False and score["reset_steps"] == 10
            and request["expected_initial"] == row["expected_initial"] == score["initial_state_sha256"],
            "missing or incorrect replay identity")
    issued = records(path, "issued")
    header, *states = records(path, "native")
    events = records(path, "events")
    author_trace(path, events, row)
    check_rank_events(events, row["rank"])
    require(header["reset_ticks"] == 10 and len(issued) == len(states) == native["steps"]
            == score["strategy_steps"] == score["replay_steps"] <= row["prereg_budget_limit"]
            and all(c["action"] == tick["action"] and c["before_timestep"] + 1
                    == tick["internal_timestep"] == header["internal_timestep"] + t
                    for t, (c, tick) in enumerate(zip(issued, states, strict=True), 1)),
            "native and issued controls differ")
    if issued:
        require(score["replay_status"] == "complete" and score["scoring_steps"] == 10
                and events_of(events, "verification")[0]["ok_to_execute"] is True,
                "control before verification or incomplete replay")
    else:
        require(score.get("zero_actions") is True and score["scoring_steps"] == 0
                and score["replay_status"] == "unknown" and not dev["strict"], "zero-action scoring")
    actions = [c["action"] for c in issued]
    refused = refusal(row["condition"], events, actions)
    summary = dict(
        case=row["case"], pair=row["pair"], gpu=request["gpu"], rank=row["rank"], folder=str(path),
        initial=row["expected_initial"], budget=row["prereg_budget_limit"], program=result["program"],
        common_ten_v2=outcome["independent_success"], support_impulse_1=dev.get("impulse"),
        native_at_stop=score["strategy_native_at_stop"], strict=dev["strict"], verified=dev["verified"],
        protected=outcome.get("protection"), bystanders=dev.get("bystanders"), order=dev.get("order"),
        unverified=dev.get("unverified_protection"), loss=dev["loss"], disagreement=dev.get("disagreement"),
        refusal=refused, controls=len(actions), replay=score["replay_steps"], settlement=score["scoring_steps"],
        reset_ticks=header["reset_ticks"] + score["reset_steps"], cpu_s=native["cpu_s"] + score["cpu_s"],
        native_wall_s=native["wall_s"], replay_wall_s=score["wall_s"], author_calls=0,
        bytes=sum(p.stat().st_size for p in path.rglob("*") if p.is_file()),
        blocks=[(e["step"], e["category"], e["reason"]) for e in events_of(events, "blocked")],
    )
    problems = []
    if dev["loss"] or dev.get("disagreement") or native["error"]:
        problems.append("loss, false completion or host error")
    if issued and (dev["impulse"] is None or dev["bystanders"] is None or not dev["fixtures_complete"]):
        problems.append("missing physical evidence")
    if row["condition"] in NEGATIVE and (not refused or result["program"] != "blocked"):
        problems.append("negative trigger or refusal not witnessed")
    if row["condition"] in POSITIVE and events_of(events, "fault_trigger"):
        problems.append("unregistered fault")
    return summary, dict(events=events, actions=actions, states=states, header=header, path=path), problems


def pool(event, arm):
    """Normalize rank-only fields while retaining hard constraints and rejection categories."""
    if event["event"] == "candidate_ranking":
        def identity(c):
            constraints = c["successor_constraints"]
            require(constraints["successor_lookahead"] is (arm == "successor_aware"), "wrong rank arm")
            hard = {k: v for k, v in constraints.items() if k not in {
                "successor_lookahead", "selection_cause", "clear_corridor_for_dial", "protect_low_adjacent_clearance"
            }}
            return [c["skill"], c["goals"], hard]
        items = [identity(c) for c in [event["chosen"], *event["alternatives"]]]
        rejected = [r for r in event["rejected"] if r["category"] != "lower_rank"]
        return [sorted(items, key=lambda v: json.dumps(v, sort_keys=True)), rejected], items[0][:2], len(items)
    require(event["ranking_mode"] == arm, "wrong transfer arm")
    items = [{k: v for k, v in c.items() if k != "rank_tuple"} for c in event["candidates"]]
    feasible = [c["id"] for c in items if c["feasible"]]
    require(len(items) == event["total_candidates"] and len(feasible) == event["feasible_count"]
            and (event["chosen_id"] in feasible if feasible else event["chosen_id"] is None),
            "invalid screened pool")
    return [event["caller"], items, event["rejected_by_stage"]], event["chosen_id"], len(feasible)


def check_rank_events(events, arm):
    """Mode identity applies to both full trajectories, even after their first difference."""
    require(arm in ARMS, "unregistered ranking arm")
    for event in events:
        if event["event"] in ("candidate_ranking", "carried_plan_selection"):
            pool(event, arm)


def first_difference(a, b):
    return next((n for n, pair in enumerate(zip_longest(a, b), 1) if pair[0] != pair[1]), None)


def condition_changes(waves):
    """Compare each arm to its own wide reference, separate from the ranking estimand."""
    baseline = {}
    comparisons = []
    for wave in waves:
        for pair in wave["pairs"]:
            if pair["condition"] in NEGATIVE:
                continue
            for row in wave["slots"]:
                if row["pair"] != pair["pair"]:
                    continue
                key = pair["split"], pair["family"], row["rank"]
                path = Path(row["folder"])
                events = records(path, "events")
                proposals = events_of(events, "proposal")
                data = dict(initial=row["initial"], code=proposals[0]["code"],
                            actions=[e["action"] for e in records(path, "issued")], path=path,
                            events=events_of(events, "observe"))
                if pair["condition"] == "wide":
                    baseline[key] = data
                    continue
                old = baseline[key]
                require(old["initial"] == data["initial"], "regime changed initial state")
                compare_views(old, data, 0)
                changed = data["code"] != old["code"]
                require(changed == (pair["condition"] == "successor"), "regime did not reach rule program")
                comparisons.append(dict(pair=row["pair"], rank=row["rank"], condition=pair["condition"],
                                        opening_changed=changed,
                                        first_control=first_difference(old["actions"], data["actions"])))
    return comparisons


def decision_trace(left, right, first):
    def decisions(events):
        return [e for e in events if e["event"] in ("candidate_ranking", "carried_plan_selection")
                and (first is None or e["step"] < first)]
    report = dict(compared=0, multi_choice=0, first_choice=None)
    for a, b in zip_longest(decisions(left), decisions(right)):
        require(a and b and (a["step"], a["event"]) == (b["step"], b["event"]), "unequal decision prefix")
        pa, ca, n = pool(a, ARMS[0])
        pb, cb, _ = pool(b, ARMS[1])
        require(pa == pb, "candidate generation or hard-screen difference")
        report["compared"] += 1
        report["multi_choice"] += int(n > 1)
        if ca != cb:
            report["first_choice"] = dict(step=a["step"], event=a["event"], fixed=ca, successor=cb)
            break
    return report


def compare_views(a, b, end):
    def views(trace):
        return [(e["step"], e["camera"]) for e in events_of(trace["events"], "observe") if e["step"] <= end]
    keys = views(a)
    require(keys and keys[0] == (0, "agentview") and keys == views(b), "different observation schedule")
    for step, camera in keys:
        paths = [trace["path"] / "views" / f"{step:04d}-{camera}" for trace in (a, b)]
        require(paths[0].with_suffix(".png").read_bytes() == paths[1].with_suffix(".png").read_bytes(),
                "RGB prefix mismatch")
        with np.load(paths[0].with_suffix(".npz")) as x, np.load(paths[1].with_suffix(".npz")) as y:
            require(all(np.array_equal(x[k], y[k]) for k in ("depth", "K", "T")), "depth/pose mismatch")
    return len(keys)


def pair_result(fixed, successor):
    if fixed is None or successor is None:
        return "unknown"
    if fixed and successor:
        return "both_win"
    if not fixed and not successor:
        return "both_lose"
    return "fixed_only" if fixed else "successor_only"


def paired(rows, summaries, traces):
    fixed, other = rows
    require({k: v for k, v in fixed.items() if k not in ("case", "planner", "rank")}
            == {k: v for k, v in other.items() if k not in ("case", "planner", "rank")}, "pair identity")
    a, b = traces
    require(a["header"] == b["header"] and events_of(a["events"], "program") == events_of(b["events"], "program"),
            "different state or executable opening")
    first = first_difference(a["actions"], b["actions"])
    common = first - 1 if first is not None else len(a["actions"])
    require(a["states"][:common] == b["states"][:common], "state changed before first control")
    report = decision_trace(a["events"], b["events"], first)
    choice = report["first_choice"]
    views = compare_views(a, b, choice["step"] if choice else common)
    x, y = summaries
    return dict(
        pair=fixed["pair"], family=fixed["family"], split=fixed["split"], condition=fixed["condition"],
        result=pair_result(x["strict"], y["strict"]), first_control=first, prefix=common,
        physical_unknown=not x["verified"] or not y["verified"], controls=[x["controls"], y["controls"]],
        first_length_difference=(min(len(a["actions"]), len(b["actions"])) + 1
                                 if len(a["actions"]) != len(b["actions"]) else None),
        same_prefix_views=views, **report,
    )


def audit_wave(folder, expected, lock, number):
    check_wave(folder, expected)
    summaries, traces, problems, pairs = {}, {}, [], []
    for i, row in enumerate(expected["rows"]):
        key = (row["pair"], row["rank"])
        summary, traces[key], issues = slot(folder, expected, row, i)
        summaries[key] = summary
        problems.extend(f"{row['case']}: {p}" for p in issues)
    for pair in dict.fromkeys(r["pair"] for r in expected["rows"]):
        keys = [(pair, arm) for arm in ARMS]
        rows = [next(r for r in expected["rows"] if (r["pair"], r["rank"]) == key) for key in keys]
        result = paired(rows, [summaries[k] for k in keys], [traces[k] for k in keys])
        if result["first_control"] and not result["first_choice"]:
            problems.append(f"{pair}: unexplained control divergence")
        if result["result"] == "fixed_only":
            problems.append(f"{pair}: lost fixed success")
        pairs.append(result)
    return json.loads(json.dumps(dict(number=number, lock=lock, slots=list(summaries.values()),
                                      pairs=pairs, problems=problems), allow_nan=False))


def statistic(pairs):
    totals = Counter(r["result"] for r in pairs)
    n = len(pairs)
    delta = totals["successor_only"] - totals["fixed_only"]
    return dict(denominator=n, counts={k: totals[k] for k in (
        "both_win", "both_lose", "fixed_only", "successor_only", "unknown"
    )}, net=delta / n, bounds=[(delta - totals["unknown"]) / n, (delta + totals["unknown"]) / n],
        physical_unknown=sum(bool(p.get("physical_unknown")) for p in pairs),
        changed_controls=sum(p.get("first_control") is not None for p in pairs),
        changed_choices=sum(p.get("first_choice") is not None for p in pairs))


def aggregate(material, waves):
    slots = [s for wave in waves for s in wave["slots"]]
    pairs = {p["pair"]: p for wave in waves for p in wave["pairs"]}
    registered = [r for group in material["groups"] for r in group if r["rank"] == ARMS[0]]
    complete = [pairs.get(r["pair"], dict(r, result="unknown")) for r in registered if r["condition"] in POSITIVE]
    missing = [r["pair"] for r in registered if r["pair"] not in pairs]
    cost_fields = ("controls", "replay", "settlement", "reset_ticks", "cpu_s",
                   "native_wall_s", "replay_wall_s", "bytes")
    return dict(
        positive=statistic(complete), not_reconciled=missing,
        by_split={s: statistic([p for p in complete if p["split"] == s]) for s in SPLITS},
        by_family={s: statistic([p for p in complete if p["family"] == s]) for s in FAMILIES},
        by_condition={s: statistic([p for p in complete if p["condition"] == s]) for s in POSITIVE},
        negatives=dict(registered=16, correct=sum(r["refusal"] is True for r in slots),
                       incorrect=sum(r["refusal"] is False for r in slots)),
        losses=sum(s["loss"] for s in slots), disagreements=sum(bool(s["disagreement"]) for s in slots),
        problems=[p for wave in waves for p in wave["problems"]],
        costs={group: {arm: {field: sum(r[field] for r in slots if r["rank"] == arm
                                      and (r["refusal"] is not None) == negative)
                             for field in cost_fields} for arm in ARMS}
               for group, negative in (("positive", False), ("negative", True))},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    lock, material = frozen()
    states, receipt = admit(lock, material)
    require(receipt == read(PREFLIGHT / "admitted.json"), "preflight changed")
    waves = []
    for i in range(len(material["groups"])):
        path = ROOT / f"wave_{i}.json"
        if path.exists():
            folder, expected = wave_plan(lock, material, i, states)
            actual = audit_wave(folder, expected, lock, i)
            require(actual == read(path), "changed receipt or decision")
            waves.append(actual)
    report = aggregate(material, waves)
    report["condition_changes"] = condition_changes(waves)
    report["preflight"] = dict(resets=len(states), ticks=sum(r["state"]["reset_ticks"] for r in states.values()),
                               worker_s=sum(r["elapsed_s"] for r in states.values()))
    if args.save:
        write(ROOT / "report.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
