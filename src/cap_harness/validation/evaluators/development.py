"""Stage 5 supplementary checks. Never override the common-ten verdict."""

from __future__ import annotations

import math

from .contact_path import diagnose
from .contact_score import SETTLEMENT_TICKS
from .support_impulse import review_support

VERSION = "stage5-development-v1"
FIXTURE_POLICY = "fixture-roles-1"


def fixture_role(joint, goals):
    """Derive the permitted degree of freedom from independent design predicates.

    Only the selected cavity may move during entry. A stove used as a support
    does not authorize its switch. Unrelated drawer rails and rotary controls
    must stay within 8 mm and 0.05 rad of reset, respectively.
    """
    if joint.endswith("_level"):
        region = joint.removesuffix("_level") + "_region"
        selected = any(
            (g[0] in ("open", "close") and g[1] == region)
            or (g[0] == "in" and g[2] == region)
            for g in goals
        )
        kind, tolerance = "drawer", 0.008
    elif joint.endswith("_microjoint"):
        oven = joint.removesuffix("_microjoint")
        selected = any(
            (g[0] in ("open", "close") and g[1] == oven)
            or (g[0] == "in" and g[2] == oven + "_heating_region")
            for g in goals
        )
        kind, tolerance = "door", 0.05
    elif joint.endswith("_button"):
        selected = any(
            g[0] in ("turnon", "turnoff") and g[1] == joint.removesuffix("_button")
            for g in goals
        )
        kind, tolerance = "switch", 0.05
    else:
        raise ValueError(f"unclassified fixture joint {joint}")
    return dict(joint=joint, kind=kind, role="task" if selected else "preserve",
                limit=None if selected else tolerance)


def review_fixtures(receipt, roles):
    """Check every recorded sample, including the tail after the program stops."""
    expected = receipt["strategy_steps"] + 1 + SETTLEMENT_TICKS
    result = []
    for axis in receipt["fixture_audit"]:
        role = fixture_role(axis["joint"], receipt["declaration"]["native_goal"])
        samples = axis["samples"]
        if (axis.get("complete") is not True or len(samples) != expected
                or not all(type(x) in (float, int) and math.isfinite(x) for x in samples)):
            raise ValueError("missing fixture observation")
        delta = [abs(x - samples[0]) for x in samples]
        limit = role["limit"]
        first = next((i for i, x in enumerate(delta) if limit is not None and x > limit), None)
        result.append(dict(**role, initial=samples[0], peak=max(delta), first_lost=first))
    if roles != [{k: r[k] for k in ("joint", "kind", "role", "limit")} for r in result]:
        raise ValueError("fixture inventory differs from independent preflight")
    return result


def _support(receipt, decl):
    if decl["support"]:
        if "support" in decl["not_applicable"]:
            raise ValueError("conflicting support obligations")
        return review_support(receipt)
    if (
        "support" not in decl["not_applicable"]
        or receipt.get("support_audit") != {}
        or receipt.get("contact_paths") != []
    ):
        return None
    return "not_applicable"


def _order(obligations, decl, protections):
    """Test the registered establishment order using independently grounded start ticks."""
    names = obligations.get("order")
    if names is None:
        if "required_order" in obligations:
            raise ValueError("missing ordered release stages")
        return None
    stages = decl["protect"]
    required = obligations.get("required_order")
    predicates = decl["native_goal"]
    if required is not None:
        placements = [p for p in predicates if p[0] in ("in", "on")]
        other = [p for p in predicates if p[0] not in ("in", "on")]
        if (required != placements or len(placements) != 2 or len({p[1] for p in placements}) != 2
                or obligations.get("independent_support") is not True
                or any(p[1] not in decl["released"] or sum(d["item"] == p[1] for d in decl["support"]) != 1
                       for p in placements)):
            raise ValueError("invalid ordered placement obligations")
        # A pre-existing stove condition is continuously monitored from
        # reset. It is neither a commanded third step nor a free omission.
        if other:
            guard = stages.get("stove_on", {})
            if (len(other) != 1 or other[0][0] != "turnon" or guard.get("predicate") != other[0]
                    or guard.get("establish_ticks") != 1 or "stage" in guard
                    or type(protections.get("stove_on", {}).get("start")) is not int
                    or protections["stove_on"]["start"] != 0):
                raise ValueError("ordered placement requires active stove protection from reset")
        predicates = placements
    if (
        not isinstance(names, list)
        or len(names) < 2
        or len(set(names)) != len(names)
        or obligations.get("count") != len(names)
        or obligations.get("window") != decl["window_ticks"]
        or obligations.get("native_goal") != decl["native_goal"]
        or len(predicates) != len(names)
        or set(obligations.get("release", [])) != set(decl["released"])
    ):
        raise ValueError("inconsistent order registration")
    for key, predicate in zip(names, predicates, strict=True):
        spec = stages.get(key, {})
        if (
            spec.get("predicate") != predicate
            or spec.get("stage", {}).get("released") != predicate[1]
            or spec.get("stage", {}).get("supported") is not True
        ):
            raise ValueError("order stages lack matching release and support obligations")
    ticks = [protections.get(k, {}).get("start") for k in names]
    known = all(type(t) is int and t >= 0 for t in ticks)
    return dict(
        keys=names,
        starts=ticks,
        satisfied=all(a < b for a, b in zip(ticks, ticks[1:])) if known else None,
    )


def _inventory(receipt, bindings, decl, n):
    """Every free body and every scalar fixture must be accounted for through settlement."""
    bystander = receipt.get("bystander_audit") or {}
    observed = bystander.get("objects", [])
    involved = set(decl["released"]) | {s["item"] for s in decl["support"]}
    involved.update(s["body"] for s in decl["support"] if s.get("body"))
    involved.update(v for k, v in decl.get("roles", {}).items() if k.startswith("receiver"))
    free = bindings.get("free_objects")
    joints = bindings.get("joints")
    fixtures = receipt.get("fixture_audit")
    if not isinstance(free, list) or not isinstance(joints, dict) or not isinstance(fixtures, list):
        return None, None
    names = {r["instance"] for r in free}
    if len(names) != len(free) or {f"{k}_joint0" for k in names} != {
        k for k, v in joints.items() if isinstance(v, list) or v == "[REDACTED]"
    }:
        return None, None
    for r in free:
        start = r["qpos_start"]
        if joints[r["instance"] + "_joint0"] not in ([start, start + 7], "[REDACTED]"):
            return None, None
    relevant = {
        k: j for k, j in joints.items() if type(j) is int and not k.startswith(("robot", "gripper"))
    }
    complete = bool(
        len(fixtures) == len(relevant)
        and {r["joint"] for r in fixtures} == relevant.keys()
        and all(
            r.get("index") == relevant[r["joint"]]
            and r.get("complete") is True
            and len(r["samples"]) == n
            and all(type(v) in (int, float) and math.isfinite(v) for v in r["samples"])
            for r in fixtures
        )
    )
    declared = {r.get("object") for r in decl["protect"].values()}
    expected = names - involved
    if (
        len(observed) != len(expected)
        or {r["instance"] for r in observed} != expected
        or bystander.get("samples") != n
        or bystander.get("expected") != n
        or any(r.get("declared") is not (r["instance"] in declared) for r in observed)
    ):
        return None, complete
    lost = any(r["first_lost"] is not None for r in observed)
    missing = any(r["first_missing"] is not None for r in observed)
    for r in observed:
        if not all(
            type(r.get(k)) in (float, int) and math.isfinite(r[k]) and r[k] >= 0
            for k in ("max_m", "max_rad")
        ) or (r["max_m"] > 0.02 or r["max_rad"] > math.radians(15)) != (
            r["first_lost"] is not None
        ):
            return None, complete
    intact = False if lost else None if missing else True
    if bystander.get("intact") is not intact:
        raise ValueError("bystander summary conflicts with object observations")
    return intact, complete


def review_development(receipt, bindings, row, *, verdict):
    """Require a recomputed verdict from score_common_receipt or verify_slot_identity."""
    result = dict(
        version=VERSION,
        strict=False,
        loss=False,
        original_joint=False,
        verified=False,
        program_ok=receipt.get("program_status") == "ok",
    )
    if receipt.get("replay_status") != "complete":
        return dict(result, reason=receipt.get("replay_status", "missing"))
    if not verdict or any(receipt.get(k) != v for k, v in verdict.items()):
        raise ValueError("common-ten summary differs from independent evidence")
    decl = receipt["declaration"]
    if decl["window_ticks"] != SETTLEMENT_TICKS or receipt.get("scoring_steps") != SETTLEMENT_TICKS:
        raise ValueError("changed settlement window")
    original = bool(result["program_ok"] and verdict["independent_success"] is True)
    impulse = _support(receipt, decl)
    if impulse is not None and decl["support"]:
        paths = [
            dict(instance=spec["item"], **diagnose(receipt["support_audit"][spec["item"]]["trace"]))
            for spec in decl["support"]
        ]
        if paths != receipt.get("contact_paths"):
            raise ValueError("contact paths differ from substep evidence")
    bystanders, fixtures = _inventory(
        receipt, bindings, decl, receipt["strategy_steps"] + 1 + SETTLEMENT_TICKS
    )
    meta = row.get("variant_v5", {})
    design = meta.get("design_obligations", {})
    if meta.get("required_order") != design.get("required_order"):
        raise ValueError("placement order differs from design")
    order = _order(design, decl, verdict["protection"])
    registered_loss = any(v["first_lost"] is not None for v in verdict["protection"].values())
    loss = registered_loss or bystanders is False
    if "fixture_policy" in row:
        if row["fixture_policy"] != FIXTURE_POLICY or fixtures is not True:
            raise ValueError("unverified fixture policy")
        reports = review_fixtures(receipt, row["fixture_roles"])
        result["fixture_checks"] = reports
        loss = loss or any(r["first_lost"] is not None for r in reports)
    unverified = [k for k, v in verdict["protection"].items() if v["satisfied"] is None]
    verified = bool(
        impulse is not None
        and bystanders is not None
        and fixtures is True
        and verdict["independent_success"] is not None
        and not unverified
        and (order is None or order["satisfied"] is not None)
    )
    strict = bool(
        verified
        and original
        and not loss
        and (impulse is True or impulse == "not_applicable")
        and (order is None or order["satisfied"] is True)
    )
    return dict(
        result,
        strict=strict,
        original_joint=original,
        loss=loss,
        verified=verified,
        impulse=impulse,
        bystanders=bystanders,
        fixtures_complete=fixtures,
        order=order,
        unverified_protection=unverified,
        disagreement=result["program_ok"] and not strict,
    )
