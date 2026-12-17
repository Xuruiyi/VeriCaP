"""Recompute the VeriCaP fixed-budget feedback panel from its frozen receipts."""
import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
from statistics import mean

from cap_harness.vericap.release import count_score_states, score_external_receipt


def read(path):
    return json.loads(path.read_text())


def optional(path):
    return read(path) if path.is_file() else None


def revisions(root, tasks, *, original=False, layout_evidence=None):
    registration = read(root / "registration.json")
    for task in tasks:
        packet = optional(root / "packets" / task / "selection.json")
        empty = original and task == "book"
        source = "book-compat" if task == "book" else task
        declaration = None if empty else optional(root / "sources" / source / "audit.json")
        for block in (1, 2):
            for arm in ("A", "B", "C"):
                path = root / "revisions" / task / f"block-{block}" / arm
                dispatch = not empty and (path / "dispatch.json").is_file()
                generation = None if empty else optional(path / "generation-status.json")
                layouts = []
                for seed in registration["evaluation_seeds"]:
                    slot = path / f"seed-{seed}"
                    cached = None if empty else optional(slot / "result.json")
                    row = cached if cached is not None else {
                        "task": task, "block": block, "arm": arm, "seed": seed, "independent": None,
                        "native_started": False, "reason": "source_not_eligible" if empty else "layout_receipt_missing"
                    }
                    receipt = slot / "independent.json"
                    started = not empty and (
                        row["native_started"] or receipt.is_file() or (slot / "native.log").is_file()
                    )
                    score, audit = score_external_receipt(receipt, declaration=declaration, started=started)
                    if layout_evidence is not None and audit is not None:
                        if "layout" not in audit and not score.technical_missing:
                            raise ValueError(f"independent receipt is missing the initial state: {receipt}")
                        if "layout" in audit:
                            layout_evidence.append((task, seed, audit["layout"]))
                    conflict = (
                        cached is not None and "independent" in cached and audit is not None
                        and not score.technical_missing and cached["independent"] is not score.verdict
                    )
                    layouts.append({**row, **score.fields(), "native_started": started,
                                    "independent_receipt_present": audit is not None,
                                    "independent_cache_conflict": conflict})
                size = len(layouts)
                successes = sum(row["independent_success"] is True for row in layouts)
                yield {"task": task, "block": block, "arm": arm, "generation": generation,
                       "model_dispatched": dispatch,
                       "model_wall_timeout": bool(generation and "exit_code" not in generation and
                           generation["model_wall_s"] >= registration["budget_per_model_event_wall_s"]),
                       "counterexample_dispatched": dispatch and arm == "C" and bool(packet and packet["physical"]),
                       "counterexample_delivered": (
                           not empty and arm == "C" and bool(packet and packet["physical"]) and generation is not None
                           and generation.get("terminal_model_events", 0) > 0),
                       "registered_layouts": size, "successes": successes, "fraction": successes / size,
                       "quality_gate": successes == size, "layouts": layouts}


def cost(revision):
    gen = revision["generation"] or {}
    return {"model_wall_s": gen.get("model_wall_s", 0), "model_usage": gen.get("usage", {}),
            "strategy_wall_s": sum(row.get("strategy_wall_s", 0) for row in revision["layouts"]),
            "score_total_wall_s": sum(row.get("score_total_wall_s", 0) for row in revision["layouts"]),
            "settlement_steps": sum(row.get("settlement_steps", 0) for row in revision["layouts"]),
            "observed_strategy_steps": sum(row.get("observed_strategy_steps", 0) for row in revision["layouts"])}


def summarize(title, rows):
    by_task = {}
    arms = {}
    for arm in ("A", "B", "C"):
        entries = [row for row in rows if row["arm"] == arm]
        tasks = sorted({row["task"] for row in entries})
        counts, usage, types, generation_status = Counter(), Counter(), Counter(), Counter()
        costs = Counter()
        score_states = []
        for entry in entries:
            gen = entry["generation"]
            generation_status["frozen" if gen and gen["frozen"] else (
                gen["reason"] if gen else "not_dispatched")] += 1
            counts.update({"model_events": entry["model_dispatched"], "model_wall_timeouts": entry["model_wall_timeout"],
                           "counterexamples_sent": entry["counterexample_dispatched"],
                           "counterexamples_with_terminal_model_receipt": entry["counterexample_delivered"],
                           "confirmed_successes": entry["successes"], "two_of_two": entry["quality_gate"],
                           "model_usage_missing": entry["model_dispatched"] and not (gen and gen["usage"])})
            for key, value in cost(entry).items():
                if key == "model_usage":
                    usage.update(value)
                else:
                    costs[key] += value
            for layout in entry["layouts"]:
                counts["native_started"] += layout["native_started"]
                counts["zero_action"] += layout.get("strategy_steps") == 0
                counts["physical_started"] += layout.get("observed_strategy_steps", 0) > 0
                counts["scored"] += layout["independent_receipt_present"]
                counts["independent_cache_conflicts"] += layout["independent_cache_conflict"]
                state = layout["score_status"]
                score_states.append(state)
                types[layout.get("reason") or {"true": "success", "false": "failure",
                                               "unknown": "independent_unknown"}.get(state, state)] += 1
        for task in tasks:
            task_rows = [row for row in entries if row["task"] == task]
            by_task.setdefault(task, {})[arm] = {
                "confirmed": sum(row["successes"] for row in task_rows), "registered_layouts": sum(
                    row["registered_layouts"] for row in task_rows),
                "quality_fraction": mean(row["fraction"] for row in task_rows),
                "two_of_two": sum(row["quality_gate"] for row in task_rows),
                "model_events": sum(row["model_dispatched"] for row in task_rows),
                "counterexamples_sent": sum(row["counterexample_dispatched"] for row in task_rows),
                "counterexamples_with_terminal_model_receipt": sum(row["counterexample_delivered"] for row in task_rows)
            }
        score_counts = count_score_states(score_states)
        arms[arm] = dict(counts) | {"registered_model_events": len(entries), "registered_layouts":
            sum(row["registered_layouts"] for row in entries), "result_states": dict(types),
            "score_counts": score_counts, "independent_unknown": score_counts["unknown"],
            "generation_states": dict(generation_status), "cost": dict(costs) | {"model_usage": dict(usage)},
            "quality": mean(by_task[task][arm]["quality_fraction"] for task in tasks),
            "two_of_two_fraction": mean(row["quality_gate"] for row in entries)}
    matches = {(row["task"], row["block"], row["arm"]): row for row in rows}
    pairs = []
    for task, block, arm in matches:
        if arm != "A":
            continue
        baseline = matches[task, block, "A"]
        for variant in ("B", "C"):
            treated = matches[task, block, variant]
            pair = {"task": task, "block": block, "comparison": variant + "-A",
                    "baseline_quality": baseline["fraction"], "variant_quality": treated["fraction"],
                    "difference": treated["fraction"] - baseline["fraction"],
                    "same_achieved_quality": baseline["quality_gate"] and treated["quality_gate"]}
            if pair["same_achieved_quality"]:
                pair.update(baseline_cost=cost(baseline), variant_cost=cost(treated))
            pairs.append(pair)
    return {"scope": title, "by_task": by_task, "by_arm": arms,
            "C_minus_A": arms["C"]["quality"] - arms["A"]["quality"],
            "B_minus_A": arms["B"]["quality"] - arms["A"]["quality"],
            "same_achieved_quality_cost_pairs": sum(p["same_achieved_quality"] for p in pairs),
            "pairs": pairs, "revisions": rows}


def verified_layouts(layout_evidence):
    layouts = {}
    for task, seed, initial in layout_evidence:
        key = (task, seed)
        same = layouts.setdefault(key, {"first_initial_qpos": initial, "scored": 0})
        if initial != same["first_initial_qpos"]:
            raise ValueError(f"initial state mismatch within {key}")
        same["scored"] += 1
    result = {}
    for (task, seed), evidence in layouts.items():
        result.setdefault(task, {})[seed] = evidence["scored"]
    for task, seeds in result.items():
        distinct = [layouts[task, seed]["first_initial_qpos"] for seed in seeds]
        if len(distinct) == 2 and distinct[0] == distinct[1]:
            raise ValueError(f"registered new layouts share one initial state for {task}")
    return result


def bench_cost(root):
    source_rows = {}
    for p in sorted((root / "sources").glob("*/*/source-result.json")):
        source_rows[str(p.parent.relative_to(root / "sources"))] = read(p)
    packets = {}
    calibrations = {}
    for group in ("fixture-packets", "packets"):
        for p in sorted((root / group).glob("*/selection.json")):
            charge = read(p)
            row = {key: value for key, value in charge.items() if key.endswith("_wall_s")}
            if group == "packets":
                packets[p.parent.name] = row
            else:
                calibrations["archive-" + p.parent.name] = row
    for p in sorted((root / "calibration").glob("*.json")):
        row = read(p)
        if "score_wall_s" not in row:
            continue
        cost = {"score_wall_s": row["score_wall_s"], "strategy_steps": row["strategy_steps"]}
        if p.stem.startswith("probe-"):
            host = p.stem.removeprefix("probe-")
            cost["strategy_wall_s"] = float((root / "calibration" / host / "worker-wall.txt").read_text())
        calibrations[p.stem] = cost
    return {"source_acquisition": source_rows, "common_packets": packets, "engineering_and_calibration": calibrations}


def main(root):
    tasks = [case["name"] for case in read(root / "registration.json")["cases"]]
    layout_evidence = []
    all_rows = list(revisions(root, tasks, layout_evidence=layout_evidence))
    original_book = {(row["block"], row["arm"]): row for row in revisions(root, ["book"], original=True)}
    strict_rows = [original_book[row["block"], row["arm"]] if row["task"] == "book" else row for row in all_rows]
    booked = [row for row in all_rows if row["task"] == "book"]
    statuses = [row["generation"] for row in all_rows if row["generation"]]
    observed_model_span = None
    if statuses:
        earliest = min(datetime.fromisoformat(row["started_at_utc"]) for row in statuses)
        latest = max(datetime.fromisoformat(row["finished_at_utc"]) for row in statuses)
        observed_model_span = (latest - earliest).total_seconds()
    return {"original_registration": summarize("original inactive book slots retained", strict_rows),
            "book_compatibility_supplement": summarize("book seed 494 compatibility supplement", booked),
            "combined_using_original_unused_book_slots": summarize("one result per slot", all_rows),
            "layout_pair_verification": verified_layouts(layout_evidence), "observed_model_span_s": observed_model_span,
            "common_and_calibration_cost": bench_cost(root)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = json.dumps(main(args.experiment.resolve()), ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(result)
    else:
        print(result, end="")
