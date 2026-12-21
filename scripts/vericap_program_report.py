"""Read-only evidence extraction for the two-group program pilot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from vericap_libero40_layouts import same_placement

from cap_harness.validation.common_replay import score_common_receipt


def read(file):
    return json.loads(file.read_text(encoding="utf-8"))


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def extract(folder, registration):
    case, slot = registration["case"], registration["slot"]
    path = folder / case / f"{slot:04d}"
    row = read(path / "row.json")
    score = read(path / "score.json")
    request = read(path / "request.json")
    check(request["episode"] == registration["episode"] == score["episode"], "episode mismatch")
    check(row["status"] == score["replay_status"] == "complete", "incomplete replay")
    values = score_common_receipt(score)
    check(values["independent_success"] is row["independent"], "bad independent label")
    check(row["program"] == score["program_status"], "bad program status")
    lost = {
        k: v["first_lost"] for k, v in values["protection"].items() if v["first_lost"] is not None
    }
    check(lost == row["lost"], "bad protection label")
    check(row["passed"] == (row["program"] == "ok" and row["independent"] is True), "bad result")
    steps = row["steps"]
    check(steps == score["replay_steps"] == score["strategy_steps"] <= 2200, "replay length")
    if registration.get("keyframes"):
        meta=read(path/"native.json")
        frames=list((path/"views").glob("*.npz"))
        check(request["stage"]=="dev" and meta["keyframes_only"] and len(frames)==meta["views"]>0 and
              all(x.with_suffix(".png").exists() for x in frames),"missing keyframe")
    else:
        videos = read(path / "videos.json")
        check(len(videos) == 2 and all(v["frames"] == steps + 1 for v in videos.values()), "bad video")
    events = [json.loads(line) for line in (path / "events.jsonl").read_text().splitlines()]
    calls = [e for e in events if e["event"] == "proposal"]
    check(1 <= len(calls) <= 3 and calls[0]["step"] == 0, "model call budget")
    bindings = read(path / "bindings.json")["joints"]
    actions = []
    first_drop = next(
        (
            e["step"]
            for e in events
            if e["event"] == "witness" and e["relation"].endswith(" in basket")
        ),
        None,
    )
    observed = None
    with (path / "native.jsonl").open() as stream, (path / "issued.jsonl").open() as sent:
        header = json.loads(next(stream))
        for i, (tick, issued) in enumerate(zip(stream, sent, strict=True), 1):
            state, action = json.loads(tick), json.loads(issued)
            check(state["action"] == action["action"], "different native control")
            check(
                action["before_timestep"] + 1
                == state["internal_timestep"]
                == header["internal_timestep"] + i,
                "missing control tick",
            )
            actions.append(action["action"])
            if i == first_drop:
                observed = np.asarray(state["qpos"])
    actions = np.asarray(actions)
    check(len(actions) == steps, "action length")
    record = dict(
        case=case,
        slot=slot,
        seed=request["episode"]["seed"],
        passed=row["passed"],
        physical=row["independent"],
        program=row["program"],
        steps=steps,
        lost=row["lost"],
        calls=len(calls),
        instruction=calls[0]["instruction"],
        observations=sum(e["event"] == "observe" for e in events),
        code=[call["code"] for call in calls],
        error=row["error"],
        blocked=[e["reason"] for e in events if e["event"] == "blocked"],
    )
    packs = [e for e in events if e["event"] == "packing"]
    if packs:
        record["first_item"] = packs[0]["order"][0]
        record["first_offset_mm"] = float(np.linalg.norm(packs[0]["offsets"][0]) * 1000)
        if observed is not None:
            can = bindings[record["first_item"] + "_1_joint0"][0]
            bin_ = bindings["basket_1_joint0"][0]
            delta = observed[can : can + 2] - observed[bin_ : bin_ + 2]
            record["actual_offset_mm"] = float(np.linalg.norm(delta) * 1000)
    if len(packs) == 2:
        old, new = packs[0]["offsets"][1], packs[1]["offsets"][0]
        record["second_change_mm"] = float(np.linalg.norm(np.subtract(old, new)) * 1000)
        check(bool(packs[1]["occupied"]) and packs[1]["step"] > packs[0]["step"], "stale plan")
    for event in events:
        if event["event"] == "access":
            record.update(park=event["park"], margin_mm=1000 * event["margin_m"])
            record["bowl_index"] = bindings["akita_black_bowl_1_joint0"][0]
    return record, header, actions


def compare(a, b, *, drawer):
    left, first, control = a
    right, second, other = b
    check(left["seed"] == right["seed"], "unpaired seeds")
    check(first["controller"] == second["controller"], "controllers differ")
    check(first["layout_state"] == second["layout_state"], "fixtures differ")
    dq = np.subtract(first["qpos"], second["qpos"])
    if drawer:
        check(left["instruction"] == right["instruction"], "different drawer instructions")
        i = left["bowl_index"]
        check(i == right["bowl_index"], "bowl binding changed")
        check(np.linalg.norm(dq[i : i + 2]) > 0.1, "bowl did not move")
        dq[i : i + 2] = 0
    check(np.max(abs(dq)) < 1e-6, "unpaired positions")
    check(np.allclose(first["qvel"], second["qvel"], atol=1e-6, rtol=0), "unpaired velocities")
    n = min(len(control), len(other))
    changed = np.flatnonzero(np.max(abs(control[:n] - other[:n]), axis=1) > 1e-6)
    return dict(
        cases=[left["case"], right["case"]],
        slot=left["slot"],
        first_different_control=int(changed[0] + 1) if len(changed) else None,
        steps_saved=left["steps"] - right["steps"] if drawer else None,
        both_passed=left["passed"] and right["passed"],
    )


def audit(folder):
    plan, summary = read(folder / "plan.json"), read(folder / "summary.json")
    checked = {}
    distinct = []
    for row, record in zip(plan["rows"], summary["rows"], strict=True):
        key = row["case"], row["slot"]
        check(key not in checked, "repeated case and slot")
        check(all(record[k] == v for k, v in row.items()), "registration changed")
        entry = extract(folder, row)
        check(entry[0]["passed"] == record["passed"], "summary result mismatch")
        checked[key] = entry
        if not any(same_placement(old, entry[1]) for old in distinct):
            distinct.append(entry[1])
    comparisons = []
    for (case, slot), left in checked.items():
        match = {"single_paired": "double", "upper": "upper_clear"}.get(case)
        if (match, slot) in checked:
            comparisons.append(compare(left, checked[match, slot], drawer=case == "upper"))
    rows = [entry[0] for entry in checked.values()]
    passed = sum(r["passed"] for r in rows)
    check(summary["passed"] == passed and summary["n"] == len(rows), "wrong denominator")
    return dict(
        batch=folder.name,
        planner=plan["planner"],
        passed=passed,
        n=len(rows),
        physical=sum(r["physical"] is True for r in rows),
        layouts=len(distinct),
        steps=sum(r["steps"] for r in rows),
        calls=sum(r["calls"] for r in rows),
        losses=sum(bool(r["lost"]) for r in rows),
        pairs=comparisons,
        rows=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    print(json.dumps(audit(parser.parse_args().folder), indent=2, allow_nan=False))
