"""Read-only verification and accounting for Stage 5A and Stage 5E development batches."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from vericap_libero40_layouts import same_placement
from vericap_program_report import check, extract, read

from cap_harness.vericap.programs.semantics import verify_program


def audit_libero_batch(folder: Path) -> dict[str, Any]:
    """Read-only audit of one Stage 5 LIBERO development batch."""
    plan = read(folder / "plan.json")
    summary = read(folder / "summary.json")
    distinct = []
    rows = []
    mode_counts = {"rule": 0, "model_direct": 0, "cached_recovery": 0, "controlled_fault": 0, "other": 0}
    native_s = 0.0
    replay_s = 0.0
    total_steps = 0
    total_replay = 0
    total_settle = 0
    total_losses = 0

    for reg_row, sum_row in zip(plan["rows"], summary["rows"], strict=True):
        case, slot = reg_row["case"], reg_row["slot"]
        path = folder / case / f"{slot:04d}"
        record, header, actions = extract(folder, reg_row)
        check(record["passed"] == sum_row["passed"], f"summary mismatch on {case}/{slot}")
        if not any(same_placement(prev, header) for prev in distinct):
            distinct.append(header)

        native = read(path / "native.json")
        score = read(path / "score.json")
        events = [json.loads(line) for line in (path / "events.jsonl").read_text().splitlines()]
        proposals = [e for e in events if e["event"] == "proposal"]
        rankings = [e for e in events if e["event"] == "candidate_ranking"]
        skills = [e for e in events if e["event"] == "skill"]
        recoveries = [e for e in events if e["event"] == "recovery_plan_applied"]
        bindings = [e for e in events if e["event"] == "instance_bind"]

        for prop in proposals:
            meta = prop.get("author_meta") or {}
            mode = meta.get("author_mode", "rule" if "exchange" not in plan["planner"] else "other")
            mode_counts[mode if mode in mode_counts else "other"] += 1

        # Independent re-verification of opening code against public instruction
        opening_ver = verify_program(proposals[0]["code"], proposals[0]["instruction"])

        native_s += float(native["wall_s"])
        replay_s += float(score["wall_s"])
        total_steps += int(record["steps"])
        total_replay += int(score["replay_steps"])
        total_settle += int(score["scoring_steps"])
        total_losses += int(bool(record["lost"]))

        rows.append(
            {
                "case": case,
                "slot": slot,
                "index": reg_row["index"],
                "scope": reg_row["episode"]["suite"] + ":" + str(reg_row["episode"]["task_id"]),
                "seed": record["seed"],
                "instruction": record["instruction"],
                "passed": record["passed"],
                "physical": record["physical"],
                "program": record["program"],
                "lost": record["lost"],
                "steps": record["steps"],
                "replay_steps": score["replay_steps"],
                "scoring_steps": score["scoring_steps"],
                "calls": record["calls"],
                "recovery_applied": len(recoveries),
                "skills_executed": [s.get("skill") or s.get("execute") for s in skills],
                "candidate_rankings": len(rankings),
                "instance_bindings": len(bindings),
                "opening_goal_understood": opening_ver.goal_understood,
                "opening_ok_to_execute": opening_ver.ok_to_execute,
                "author_modes": [
                    (p.get("author_meta") or {}).get("author_mode", "unknown") for p in proposals
                ],
                "providers": [
                    (p.get("author_meta") or {}).get("provider", "unknown") for p in proposals
                ],
                "models": [
                    (p.get("author_meta") or {}).get("model_id", "unknown") for p in proposals
                ],
                "blocked": record["blocked"],
                "error": record["error"],
                "native_s": round(float(native["wall_s"]), 2),
                "replay_s": round(float(score["wall_s"]), 2),
                "reset_error": score["initial_state_max_error"],
            }
        )

    return {
        "batch": folder.name,
        "planner": plan["planner"],
        "passed": sum(r["passed"] for r in rows),
        "physical": sum(r["physical"] is True for r in rows),
        "n": len(rows),
        "layouts": len(distinct),
        "losses": total_losses,
        "steps": total_steps,
        "replay_steps": total_replay,
        "settling_steps": total_settle,
        "author_mode_calls": mode_counts,
        "native_s": round(native_s, 2),
        "replay_s": round(replay_s, 2),
        "bytes": sum(f.stat().st_size for f in folder.rglob("*") if f.is_file()),
        "rows": rows,
    }


def compare_control_divergence(folder_a: Path, case_a: str, folder_b: Path, case_b: str) -> dict[str, Any]:
    """Compare two paired episodes on identical initial layout and return first divergent control tick."""
    pa = folder_a / case_a / "0000"
    pb = folder_b / case_b / "0000"
    ha = json.loads((pa / "native.jsonl").read_text().splitlines()[0])
    hb = json.loads((pb / "native.jsonl").read_text().splitlines()[0])
    check(ha["controller"] == hb["controller"], "controllers differ")
    check(ha["layout_state"] == hb["layout_state"], "layout_state differs")
    check(np.allclose(ha["qpos"], hb["qpos"], atol=1e-6, rtol=0), "initial qpos differs")
    ua = np.asarray([json.loads(line)["action"] for line in (pa / "issued.jsonl").read_text().splitlines()])
    ub = np.asarray([json.loads(line)["action"] for line in (pb / "issued.jsonl").read_text().splitlines()])
    n = min(len(ua), len(ub))
    diff = np.flatnonzero(np.max(np.abs(ua[:n] - ub[:n]), axis=1) > 1e-6) if n else np.array([])
    first_div = int(diff[0] + 1) if len(diff) else (n + 1 if len(ua) != len(ub) else None)
    return {
        "a": f"{folder_a.name}/{case_a}",
        "b": f"{folder_b.name}/{case_b}",
        "a_steps": len(ua),
        "b_steps": len(ub),
        "first_different_control_tick": first_div,
        "a_passed": read(pa / "row.json")["passed"],
        "b_passed": read(pb / "row.json")["passed"],
    }


def audit_e3_batch(folder: Path) -> list[dict[str, Any]]:
    """Read-only audit of Stage 5E-E3 pick-place and dual-handover batches."""
    plan = read(folder / "plan.json")
    rows = []
    for kind in plan["kinds"]:
        path = folder / kind
        if not (path / "native.json").is_file() or not (path / "replay.json").is_file():
            rows.append({"batch": folder.name, "kind": kind, "status": "incomplete", "passed": False})
            continue
        nat = read(path / "native.json")
        rep = read(path / "replay.json")
        u = [json.loads(line) for line in (path / "native.jsonl").read_text().splitlines()]
        v = [json.loads(line) for line in (path / "replay.jsonl").read_text().splitlines()]
        check(
            len(u) == len(v) == nat["steps"] == rep["steps"]
            and nat["jaw"] == rep["jaw"]
            and all(x["u"] == y["u"] for x, y in zip(u, v, strict=True)),
            f"control mismatch in {folder.name}/{kind}",
        )
        rec = {
            "batch": folder.name,
            "kind": kind,
            "task": nat.get("task"),
            "backend": nat.get("backend"),
            "passed": bool(nat["passed"] and rep["passed"]),
            "steps": nat["steps"],
            "channels": nat["jaw"],
            "reset_error": rep["reset_error"],
            "replay_error_mm": round(1000.0 * rep["replay_error"], 4),
            "projection_error_mm": round(1000.0 * nat["projection_error"], 3),
            "joint_excess_rad": max(nat["joint_excess_rad"], rep["joint_excess_rad"]),
            "native_s": nat["seconds"],
            "replay_s": rep["seconds"],
        }
        if kind == "dual_handover":
            rec.update(
                acquired=nat["acquired"],
                unsupported_handoff_rejected=nat["unsupported_handoff_rejected"],
                dual_support_overlap=nat["dual_support_overlap"],
                handed_over=nat["handed_over"],
                final_owner=nat["final_owner"],
                settle_drift_mm=round(1000.0 * nat["settle_drift_m"], 3),
                final_height_mm=round(1000.0 * nat["final_height_m"], 2),
            )
        else:
            rec.update(
                grasp_verified=nat["grasp_verified"],
                lift_rise_mm=round(1000.0 * nat["lift_rise_m"], 2),
                target_xy_error_mm=round(1000.0 * nat["target_xy_error_m"], 2),
                released=nat["released"],
                retreat_clearance_mm=round(1000.0 * nat["retreat_clearance_m"], 2),
            )
        rows.append(rec)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--e3", action="store_true")
    args = p.parse_args()
    data = audit_e3_batch(args.folder) if args.e3 else audit_libero_batch(args.folder)
    print(json.dumps(data, indent=2, ensure_ascii=False))
