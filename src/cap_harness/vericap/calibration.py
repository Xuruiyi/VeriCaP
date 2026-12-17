"""Fit support for retainable outcomes on independent development layouts."""

from collections import defaultdict
from dataclasses import asdict

from .evidence import DECISION_PROTOCOLS, Requirement
from .release import features_compatible, matching_pairs

_OUTCOME_FIELDS = (
    "holding", "stage_protected", "protection_window", "protected_role",
    "ticks", "handoff", "evaluation_terminal",
)


def calibrate(training: dict, validation: dict, *, min_layouts: int, max_false_acceptance: float) -> dict:
    if min_layouts < 1 or not 0 <= max_false_acceptance <= 1:
        raise ValueError("invalid calibration limits")
    trained = {tuple(layout) for layout in training["layouts"]}
    held_out = {tuple(layout) for layout in validation["layouts"]}
    if not held_out or trained & held_out:
        raise ValueError("calibration layout must be independent of the training pool")
    records = []
    for pair in validation["pairs"]:
        for row in pair:
            if row.get("technical_missing") or row.get("protocol") not in DECISION_PROTOCOLS or not row.get("requirement"):
                continue
            records.append({
                **{k: row[k] for k in ("scope", "caller", "features", "requirement", "layout_id", "protocol")},
                "outcome": {k: row.get(k) for k in _OUTCOME_FIELDS},
            })
    result = {
        "training_layouts": len(trained), "validation_layouts": len(held_out),
        "minimum_layouts": min_layouts, "max_false_acceptance": max_false_acceptance,
        "records": records,
    }
    return {**training, "calibration": result}


def calibration_support(pool: dict, scope: str, caller: str, features: dict, requirement: Requirement, *,
                        protocol=None) -> dict:
    """Reapply the query to held-out continuations, counting each layout once."""
    layouts = defaultdict(dict)
    for row in pool.get("calibration", {}).get("records", []):
        if (
            row["scope"] != scope or not features_compatible(row["features"], features)
            or (protocol is not None and row.get("protocol", "pick-place-v3") != protocol)
        ):
            continue
        observed = Requirement(**row["requirement"])
        if observed.handoff_kind != requirement.handoff_kind or observed.target_relation != requirement.target_relation:
            continue
        if "outcome" not in row:
            # Older pools record only the aggregate for this exact caller and requirement.
            if row["caller"] == caller and row["requirement"] == asdict(requirement) and row["eligible"]:
                return {"eligible": True, "legacy_same_caller": row["accepted_layouts"]}
            continue
        outcome = row["outcome"]
        if requirement.acceptable(outcome) is not True:
            continue
        failed = outcome["evaluation_terminal"] is not True
        partition = "same_caller" if row["caller"] == caller else "held_out_caller"
        for key in ("all", partition):
            by_layout = layouts[key]
            layout = row["layout_id"]
            by_layout[layout] = by_layout.get(layout, False) or failed

    result = {
        key: {"accepted_layouts": len(layouts[key]), "failed_continuations": sum(layouts[key].values())}
        for key in ("all", "same_caller", "held_out_caller")
    }
    calibration = pool.get("calibration", {})
    minimum = calibration.get("minimum_layouts", 1)
    accepted = result["all"]["accepted_layouts"]
    compatible_pool = {"pairs": [
        pair for pair in pool.get("pairs", []) if all(
            row.get("requirement")
            and row["requirement"].get("target_relation") == requirement.target_relation
            and row["requirement"].get("handoff_kind", "vertical") == requirement.handoff_kind
            for row in pair
        )
    ]}
    result["eligible"] = (
        accepted >= minimum
        and result["all"]["failed_continuations"] / accepted <= calibration["max_false_acceptance"]
        and len(matching_pairs(compatible_pool, scope, features, caller, direct=False, requirement=requirement,
                               protocol=protocol)) >= minimum
    )
    return result


def calibrated_for(pool: dict, scope: str, caller: str, features: dict, requirement: Requirement, *,
                   protocol=None) -> bool:
    return calibration_support(pool, scope, caller, features, requirement, protocol=protocol)["eligible"]


def deployment_risk(rows: list[dict]) -> dict:
    """Estimate continuation risk for one frozen, unforced policy on independent layouts.

    Each row represents the realized dispatch on one registered layout. A selected
    action has a public action ID, implementation, and suffix. An abstention
    remains in the full denominator.
    """
    layouts = set()
    actions = defaultdict(lambda: {"selected": 0, "accepted": 0, "continued_false": 0, "unknown": 0})
    unselected = 0
    for row in rows:
        layout = row["layout"]
        if layout in layouts:
            raise ValueError("deployment calibration needs one selected outcome per layout")
        layouts.add(layout)
        if row.get("forced", False):
            raise ValueError("forced candidates cannot calibrate a deployed policy")
        action = row.get("action")
        if action is None:
            unselected += 1
            continue
        key = action, row["implementation"], row["suffix"]
        selected = actions[key]
        selected["selected"] += 1
        if row["accepted"] is not True:
            continue
        selected["accepted"] += 1
        selected["continued_false"] += row["terminal"] is False
        selected["unknown"] += row["terminal"] is None
    accepted = sum(a["accepted"] for a in actions.values())
    failed = sum(a["continued_false"] for a in actions.values())
    unknown = sum(a["unknown"] for a in actions.values())
    return {
        "registered": len(layouts), "unselected": unselected, "accepted": accepted,
        "selected_without_accepted_suffix": len(layouts) - unselected - accepted,
        "continued_false": failed, "unknown": unknown,
        "risk_bounds": [failed / accepted, (failed + unknown) / accepted] if accepted else [0, 1],
        "actions": [{"action": a, "implementation": i, "suffix": s, **counts}
                    for (a, i, s), counts in sorted(actions.items())],
    }
