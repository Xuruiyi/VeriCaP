"""Audit development-only program forks, action signatures and limits of transferable evidence."""

import argparse
from collections import Counter
import json
from pathlib import Path

from vericap_aspire_author import read, save

from cap_harness.call_trace import read_calls
from cap_harness.vericap.learning import first_change, paired_evidence, promotion, verdict


def trial(folder):
    if (folder / "recovery-1/row.json").is_file():
        if not read(folder / "row.json").get("shared_provider_fault"):
            raise ValueError("recovery cannot replace a settled rollout")
        folder = folder / "recovery-1"
    return read(folder / "row.json")


def joint_commands(row):
    """Read the high-level joint request responsible for each action window."""
    root = Path(row["native_run"]) / "trace"
    calls = read_calls(root.parent)
    windows = {}
    for event in map(json.loads, (root / "events.jsonl").read_text().splitlines()):
        if event.get("event") != "span_start" or event["name"] != "move_to_joints":
            continue
        payload = calls["call-" + event["span_id"].split("-")[-1] + "-move-to-joints"]["input"]
        target = payload["args"][0] if payload["args"] else payload["kwargs"]["target"]
        kwargs = payload["kwargs"]
        tick = round(
            event["simulator_time_s"] / row["common"]["episode"].get("control_period_s", 0.05)
        )
        windows[tick] = (
            target,
            kwargs.get("arm", "primary"),
            kwargs.get("tolerance", 0.01),
            kwargs.get("max_steps", 120),
        )
    return windows


def budget_fork(left, right, calls, active, diff):
    if not active or diff["kind"] != "issued":
        return {"cause": "no_shared_action_difference"}
    start = calls[active[0]]["start_step"]
    a = joint_commands(left).get(start)
    b = joint_commands(right).get(start)
    if not a or not b:
        return {"cause": "unknown"}
    same = a[:3] == b[:3]
    if not same:
        cause = "target_or_arm_changed"
    elif a[3] != b[3] and diff["tick"] == start + min(a[3], b[3]) + 1:
        cause = "segment_budget"
    else:
        cause = "unresolved"
    return {
        "cause": cause,
        "start": start,
        "old_limit": a[3],
        "new_limit": b[3],
        "same_request": same,
    }


def shared_transfer(source, name, stage, seeds, child):
    pairs = []
    for seed in seeds:
        left = trial(source / name / "parent" / stage / str(seed))
        right = trial(source / name / child / stage / str(seed))
        if left["task"] != name or left["seed"] != seed:
            raise ValueError("wrong source")
        controls = first_change(left, right)
        calls = right["library"]["calls"]
        changed = controls.get("tick")
        active = [
            i for i, c in enumerate(calls) if c["start_step"] < (changed or -1) <= c["end_step"]
        ]
        pairs.append(
            dict(
                seed=seed,
                before=verdict(left),
                after=verdict(right),
                before_steps=left["steps"],
                after_steps=right["steps"],
                before_exit=left["program_report"],
                after_exit=right["program_report"],
                effective_calls=sum(
                    c["returned"] and c["end_step"] > c["start_step"] for c in calls
                ),
                versions=sorted({c["version"] for c in calls}),
                fork=controls,
                active_at_change=active,
                attribution=budget_fork(left, right, calls, active, controls),
            )
        )
    return pairs


def verifier_claim(folder, seeds):
    rows = []
    for seed in seeds:
        r = trial(folder / "verification" / str(seed))
        result = r.get("program_report") or {}
        release = result.get("release")
        moves = result.get("descent", [])
        # A first-person log is only a trigger candidate. The common replay is authoritative.
        released = all(r["common"]["released"].values()) and bool(r["common"]["released"])
        supported = all(r["common"]["allowed_support"].values()) and bool(
            r["common"]["allowed_support"]
        )
        calls = read(Path(r["native_run"]) / "source/program-result.json")["calls"]
        names = [c["tool"] for c in calls]
        opening = any(
            t == "open_gripper" and "close_gripper" in names[:j] for j, t in enumerate(names)
        )
        observed = bool(
            release and opening and moves and released and supported and verdict(r) is True
        )
        rows.append(
            dict(
                seed=seed,
                terminal=verdict(r),
                native=r["native_stop"],
                release_seen=observed,
                contact_stop_release=bool(observed and moves[-1][0] is False),
                stage=result.get("stage"),
            )
        )
    return dict(
        rows=rows,
        action_reproduced=any(r["contact_stop_release"] for r in rows),
        release_and_terminal=sum(r["release_seen"] for r in rows),
    )


def report(root):
    study = root / "study"
    spec = read(root / "study-plan.json")
    blind = read(root / "blind-protocol.json")
    prior = (
        Path(read(root / "registration.json")["historical"])
        / "campaign"
        / blind["task"]
        / "vericap"
    )
    original, repair = [
        [trial(prior / f"draft-{i}/development/key-{j}") for j in range(2)] for i in (1, 2)
    ]
    source = paired_evidence(original, repair)
    attempts = []
    for i in range(1, blind["max_program_versions"] + 1):
        folder = study / blind["task"] / f"blind-{i}"
        if (folder / "grade.json").is_file():
            details = verifier_claim(folder, blind["dev_seeds"])
            attempts.append(dict(grade=read(folder / "grade.json"), **details))
    transmitted = any(item["grade"]["task_pass"] and item["action_reproduced"] for item in attempts)
    summary = dict(
        source_release=source,
        blind=attempts,
        status=promotion(source, transmitted, [blind["task"]]),
        shared={},
    )
    for name in spec["shared"]:
        if name == spec["old_task"]:
            keys = read(root / "registration.json")["tasks"][name]["development"][2:]
            pairs = shared_transfer(study, name, "verification", keys, "backward")
        else:
            pairs = shared_transfer(study, name, "development", spec["dev"], "r1-travel")
        summary["shared"][name] = pairs
    stats = Counter()
    for pairs in summary["shared"].values():
        for p in pairs:
            stats.update(
                pairs=1,
                actual_skill_calls=p["effective_calls"],
                changed=int(p["fork"]["kind"] == "issued"),
                nested_change=int(bool(p["active_at_change"])),
                budget_only=int(p["attribution"]["cause"] == "segment_budget"),
                wins=int(p["after"] is True and p["before"] is False),
                losses=int(p["before"] is True and p["after"] is False),
                unknown=int(None in (p["before"], p["after"])),
            )
    summary["skill_counts"] = stats
    summary["backward"] = read(study / spec["old_task"] / "transfer.json")
    summary["fixed_tool"] = read(study / "spill_wipe-0/fixed-tcp.json")
    save(root / "mechanisms.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(report(args.root)["skill_counts"])
