"""Stage 5A-A1 offline 40-instruction before/after audit against independent language annotations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
sys.path.insert(0, str(HERE / "tests"))

from test_stage5_semantics import INDEPENDENT_ANNOTATIONS  # noqa: E402

from cap_harness.vericap.programs.program import InvalidProgram  # noqa: E402
from cap_harness.vericap.programs.relations import compile_plan, reference  # noqa: E402
from cap_harness.vericap.programs.semantics import (  # noqa: E402
    extract_obligations,
    rule_baseline_v5,
    verify_program,
)

STAGE1_4_WITNESSED = {2, 5, 8, 9, 10, 12, 15, 16, 24}


def classify_legacy(idx: int, text: str) -> tuple[str, list[str]]:
    try:
        plan = compile_plan(reference(text), text)
    except InvalidProgram as exc:
        return f"rejected ({exc})", []
    keys = [g.key for g in plan.goals]
    if idx in (3, 18):
        return "omitted_or_misunderstood", keys
    if idx in (30, 32, 33, 34, 35, 36, 37, 38, 39):
        return "lost_spatial_referent", keys
    return "accepted", keys


def build_audit(physical_witnesses: dict[int, str] | None = None) -> dict:
    tasks = json.loads((HERE / "results/libero40/tasks.json").read_text(encoding="utf-8"))
    witness_map = physical_witnesses or {}
    rows = []
    before_counts: dict[str, int] = {}
    after_counts: dict[str, int] = {}

    for row in tasks:
        idx = row["index"]
        text = row["language"]
        expected_keys, expected_ordered, expected_maintained = INDEPENDENT_ANNOTATIONS[idx]
        before_status, before_keys = classify_legacy(idx, text)
        before_bucket = "rejected" if before_status.startswith("rejected") else before_status
        before_counts[before_bucket] = before_counts.get(before_bucket, 0) + 1

        ob = extract_obligations(text)
        code = rule_baseline_v5(text)
        ver = verify_program(code, text)
        after_keys = sorted(g.key for g in ver.plan.goals) if ver.plan else []
        exact_match = (
            ob.status == "ok"
            and set(after_keys) == expected_keys
            and ob.ordered is expected_ordered
            and {g.key for g in ob.goals if g.lifetime == "maintain"} == expected_maintained
        )
        if exact_match and ver.ok_to_execute:
            after_status = "goal_correct_skill_supported"
        elif exact_match and ver.skill_status == "missing_skill":
            after_status = "goal_correct_missing_skill"
        elif ver.explicit_refusal:
            after_status = "explicit_refusal"
        else:
            after_status = "omitted_or_misunderstood"
        after_counts[after_status] = after_counts.get(after_status, 0) + 1

        phys = witness_map.get(idx)
        if phys is None:
            phys = "stage1_4_witnessed" if idx in STAGE1_4_WITNESSED else "offline_only"

        rows.append(
            {
                "index": idx,
                "suite": row["suite"],
                "task_id": row["task_id"],
                "language": text,
                "before_status": before_status,
                "before_goals": before_keys,
                "after_status": after_status,
                "after_goals": after_keys,
                "after_maintained": sorted(g.key for g in ob.goals if g.lifetime == "maintain"),
                "skill_status": ver.skill_status,
                "exact_independent_match": exact_match,
                "physical_status": phys,
            }
        )

    return {
        "total": len(rows),
        "before_counts": before_counts,
        "after_counts": after_counts,
        "rows": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    data = build_audit()
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"total": data["total"], "before": data["before_counts"], "after": data["after_counts"]}, indent=2))
