"""Independent, read-only recount of registered slots, controls, scoring and media."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json

from vericap_aspire_worker import Episode, matching_layout
from vericap_libero40_batch import verify
from vericap_libero40_gate import adjudicate_batch
from vericap_libero40_layouts import audit_layouts
from vericap_libero40_trial import BASE, interrupted_row, read, summarize

from cap_harness.validation.common_replay import common_declaration, score_common_receipt
from cap_harness.validation.evaluators.common_physics import score_protection


def require(value, folder, issue):
    if not value:
        raise ValueError(f"{folder}: {issue}")


def verify_journals(folder, episode, steps, *, interrupted=False):
    result = []
    with (folder / "native.jsonl").open() as source, (folder / "issued.jsonl").open() as issued:
        first = source.readline()
        if not first:
            require(steps == 0 and interrupted and not issued.readline(), folder, "missing reset")
            return result
        header = json.loads(first)
        request = read(folder / "request.json")
        layout = read(BASE / "layouts" / f"{request['index']:02d}" / f"{episode.seed}.json")
        require(
            header["seed"] == episode.seed
            and header["selected_init_state_index"] is None
            and header["controller"] == layout["controller"]
            and header["internal_timestep"] == header["reset_ticks"] == 10
            and matching_layout(header, layout, tolerance=0),
            folder,
            "wrong physical layout",
        )
        result.append(header["goal"])
        for i, raw in enumerate(source, 1):
            observed, command = json.loads(raw), json.loads(issued.readline())
            action = command["action"]
            require(
                observed["action"] == action
                and len(action) == 8
                and all(-1.0 <= x <= 1.0 for x in action)
                and command["before_timestep"] + 1
                == observed["internal_timestep"]
                == i + header["internal_timestep"],
                folder,
                f"control mismatch on {i}",
            )
            result.append(observed["goal"])
        extra = list(issued)
        require(
            len(result) == steps + 1 and len(extra) <= int(interrupted),
            folder,
            "invalid control count",
        )
    return result


def audit_one(root, task, entry):
    phase = root.parent.name
    if phase == "calibration":
        phase = "dev"
    i, slot = task["index"], entry["slot"]
    folder = root / f"{i:02d}" / f"{slot:04d}"
    request = read(folder / "request.json")
    ep = Episode(**entry["episode"])
    require(
        request["episode"] == ep.identity() and request["index"] == i and request["stage"] == phase,
        folder,
        "request changed",
    )
    if (folder / "interruption.json").exists():
        row = interrupted_row(folder, phase)
        require(
            not (folder / "native.json").exists() and not (folder / "row.json").exists(),
            folder,
            "two terminal outcomes",
        )
        verify_journals(folder, ep, row["steps"], interrupted=True)
        videos = row["videos"]
        if row["steps"]:
            trace = read(folder / "prefix.json")
            spec = common_declaration(row["scope"])
            require(
                len(trace["errors"]) == row["steps"]
                and max(trace["errors"]) <= 1e-6
                and score_protection(
                    trace["trace"], spec["protect"], row["steps"], stages=trace["stages"]
                )
                == trace["protection"],
                folder,
                "interrupted prefix",
            )
    else:
        row = read(folder / "row.json")
        meta, score = read(folder / "native.json"), read(folder / "score.json")
        require(
            score["pid"] != request["pid"]
            and score["episode"] == request["episode"]
            and score["declaration"] == common_declaration(ep.scope)
            and row["program"] == score["program_status"] == meta["program"]
            and row["steps"] == meta["steps"] == score["strategy_steps"] <= ep.max_steps,
            folder,
            "host, policy, or replay identity",
        )
        goals = verify_journals(folder, ep, row["steps"])
        checks = score_common_receipt(score)
        require(all(score[k] == v for k, v in checks.items()), folder, "computed rubric differs")
        require(
            (
                row["steps"] > 0
                and score["replay_status"] == "complete"
                and score["strategy_native_trace"] == goals
            )
            or (not row["steps"] and score.get("zero_actions") and row["passed"] is False),
            folder,
            "native and independent predicates disagree",
        )
        videos = read(folder / "videos.json")
        result = summarize(folder)
        require(all(row[k] == value for k, value in result.items()), folder, "stored row differs")
    require(
        (row["index"], row["slot"], row["seed"], row["scope"]) == (i, slot, ep.seed, ep.scope),
        folder,
        "position mismatch",
    )
    require(not row["lost"] or not row["passed"], folder, "protection loss counted as success")
    if row["program"] != "reset_interrupted":
        require(set(videos) == {"agentview", "robot0_eye_in_hand"}, folder, "camera coverage")
    for camera, v in videos.items():
        require(
            v["frames"] == row["steps"] + 1
            and v["fps"] == 20
            and (folder / (camera + ".mp4")).stat().st_size == v["bytes"] > 0,
            folder,
            "video receipt",
        )
    return row


def audit(root):
    plan = read(root / "plan.json")
    phase = root.parent.name
    if phase in ("validation", "final"):
        confirmed = adjudicate_batch(root)
    else:
        verify(root)
        confirmed = None
    rows = []
    for task in plan["tasks"]:
        failures = 0
        for entry in task["slots"]:
            folder = root / f"{task['index']:02d}" / f"{entry['slot']:04d}"
            if phase == "final" and failures == 3:
                require(not folder.exists(), folder, "post-stop strategy attempt")
                continue
            record = audit_one(root, task, entry)
            rows.append(record)
            failures += int(not record["passed"])
    if confirmed:
        require(len(rows) == confirmed["executed"], root, "wrong adjudication denominator")
    return dict(
        phase=phase,
        batch=root.name,
        accounted=len(rows),
        successful=sum(r["passed"] for r in rows),
        losses=sum(bool(r["lost"]) for r in rows),
        interrupted=sum(r["status"] == "interrupted" for r in rows),
        steps=sum(r["steps"] for r in rows),
        replay_steps=sum(r["replay_steps"] for r in rows),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("dev", "validation", "final", "calibration"))
    parser.add_argument("--batch", nargs="+")
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    phases = [args.phase] if args.phase else ["calibration", "dev", "validation", "final"]
    roots = [
        d.parent
        for stage in phases
        for d in sorted((BASE / stage).glob("*/plan.json"))
        if not args.batch or d.parent.name in args.batch
    ]
    if not roots or (args.batch and set(args.batch) != {p.name for p in roots}):
        parser.error("unknown batch or phase")
    totals = Counter()
    with ThreadPoolExecutor(args.jobs) as workers:
        for row in workers.map(audit, roots):
            totals.update({k: v for k, v in row.items() if isinstance(v, int)})
            print(json.dumps(row), flush=True)
    layouts = audit_layouts()
    print(
        json.dumps(
            dict(
                totals=totals,
                unique_layouts=layouts["unique_layouts"],
                historical_records=layouts["archived_records_compared"],
            )
        )
    )


if __name__ == "__main__":
    main()
