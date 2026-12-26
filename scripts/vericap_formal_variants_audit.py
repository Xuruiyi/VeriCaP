"""Static development checks only. No environment, saved layout, policy or author."""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from functools import lru_cache
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import numpy as np
from vericap_expansion import registration
from vericap_formal_variants import AXES, PAIRS, base_text, design, schedule, spec
from vericap_variants_v5 import scale_geometry

from cap_harness.validation.evaluators.bddl_declarations import (
    VERIFIED_REGION_SURFACES,
    parse_bddl_text,
)
from cap_harness.validation.evaluators.scene_audit import spatial_precondition
from cap_harness.vericap.programs.recovery_audit import (
    verified_variant_digest,
    verify_fixture_scale,
)
from cap_harness.vericap.programs.semantics import extract_obligations, verify_program

# Ground the public compiler's roles in separately parsed BDDL facts. These names
# stay on the development evaluation side, never in the policy or model prompt.
TYPES = {
    "white_mug": "porcelain_mug",
    "yellow_white_mug": "white_yellow_mug",
    "red_mug": "red_coffee_mug",
    "bowl": "akita_black_bowl",
    "book": "black_book",
    "stove": "flat_stove",
    "caddy": "desk_caddy",
}
SOURCES = {
    "next_to(cookies_box)": ("on", "main_table_next_to_box_region"),
    "next_to(plate)": ("on", "main_table_next_to_plate_region"),
    "next_to(ramekin)": ("on", "main_table_next_to_ramekin_region"),
    "between(plate,ramekin)": ("on", "main_table_between_plate_ramekin_region"),
    "from(table_center)": ("on", "main_table_table_center"),
    "on(cabinet_top)": ("on", "wooden_cabinet_1_top_side"),
    "on(cookies_box)": ("on", "cookies_1"),
    "on(stove)": ("on", "flat_stove_1_cook_region"),
    "on(ramekin)": ("on", "glazed_rim_porcelain_ramekin_1"),
    "in(top_drawer)": ("in", "wooden_cabinet_1_top_region"),
}
RECEIVERS = {
    ("on", "stove"): "flat_stove_1_cook_region",
    ("in", "basket"): "basket_1_contain_region",
    ("in", "microwave"): "microwave_1_heating_region",
    ("in", "back_compartment"): "desk_caddy_1_back_contain_region",
    ("on", "wine_rack"): "wine_rack_1_top_region",
    ("front_of", "stove_front"): "main_table_stove_front_region",
    ("left_of", "plate"): "living_room_table_plate_left_region",
    ("right_of", "plate"): "living_room_table_plate_right_region",
    ("right_of", "caddy"): "study_table_desk_caddy_right_region",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def _one(items, role):
    require(len(items) == 1, f"ambiguous or missing binding for {role}: {items}")
    return items[0]


def _resolve(entity, parsed, native, *, receiver=""):
    role = entity.role
    types = parsed.objects | parsed.fixtures
    if (receiver, role) in RECEIVERS:
        return RECEIVERS[receiver, role]
    if role.endswith("_drawer") or role == "cabinet_top":
        owner = _one([k for k, v in types.items() if v.endswith("_cabinet")], role)
        suffix = "top_side" if role == "cabinet_top" else role.split("_")[0] + "_region"
        return owner + "_" + suffix
    side = role.split("_")[0] if role in {"left_plate", "right_plate"} else None
    if side:
        role = "plate"
    matches = sorted(k for k, v in types.items() if v == TYPES.get(role, role))
    if entity.instance_slot:
        require(
            role == "moka_pot" and len(matches) == 2 and entity.instance_slot in (1, 2),
            "invalid set binding",
        )
        return matches[entity.instance_slot - 1]
    if entity.qualifiers:
        side = _one(entity.qualifiers, role)
    if side:
        require(side in {"left", "right"} and len(matches) == 2, "ambiguous side")
        ranges = {}
        for item in matches:
            where = _one(
                [p[2] for p in parsed.init_predicates if p[1] == item and p[0] == "on"], role
            )
            ranges[item] = _one(native["regions"][where]["ranges"], item)
        left, right = sorted(matches, key=lambda k: ranges[k][1])
        require(ranges[right][1] - ranges[left][3] >= 0.035, "overlapping side labels")
        return left if side == "left" else right
    if entity.spatial_ref:
        pred, ref = SOURCES[entity.spatial_ref.spec]
        matches = [k for k in matches if (pred, k, ref) in parsed.init_predicates]
    return _one(matches, entity.label)


def _obligation_signature(ob):
    return (
        [{k: v for k, v in row.items() if k != "evidence_span"} for row in ob.compile_records()],
        ob.ordered,
        ob.causal_edges,
        ob.conditions,
    )


@lru_cache(maxsize=512)
def _public(text):
    ob = extract_obligations(text)
    require(
        ob.status == "ok" and ob.goals and not ob.unknown_roles and not ob.unexplained_tokens,
        f"unresolved public instruction: {text}",
    )
    # Construct only an AST witness for the compiler. No rule or learned actor.
    source = []
    for g in ob.goals:
        args = [repr(g.subject.label)]
        if g.target:
            args.append(repr(g.target.label))
        if g.verb == "place":
            args.append(f"relation={g.relation!r}")
        source.append(f"{g.verb}({', '.join(args)})")
    check = verify_program("\n".join(source), text)
    require(check.permission_ok and check.coverage_ok, check.summary_error())
    return ob, None if check.ok_to_execute else check.summary_error()


def _reference_check(native, parsed, meta):
    if "reference_item" not in meta:
        return
    # Test declared region centres where available. Dynamic supports and actual
    # sibling positions still need the signed settled-state preflight.
    points = {}
    for pred in parsed.init_predicates:
        if pred[0] != "on":
            continue
        ranges = native["regions"].get(pred[2], {}).get("ranges")
        if ranges:
            x1, y1, x2, y2 = _one(ranges, pred[1])
            points[pred[1]] = ((x1 + x2) / 2, (y1 + y2) / 2)
    check = spatial_precondition(meta["instruction"], points, meta["reference_item"])
    require(check["valid"], f"nominal reference mismatch {check}")


def check_goals(parsed, native, meta, decl):
    ob, blocked = _public(meta["instruction"])
    protected = decl["protect"].values()
    predicted = []
    release = set()
    for goal in ob.goals:
        subject = _resolve(goal.subject, parsed, native)
        if goal.verb in ("open", "close", "turn_on"):
            pred = (goal.verb.replace("_", ""), subject)
            fixture = _one(
                [k for k in parsed.fixtures if subject == k or subject.startswith(k + "_")], subject
            )
            release.add(fixture)
            if goal.lifetime == "maintain":
                require(
                    any(
                        x.get("predicate") == list(pred)
                        and x.get("establish_ticks") == 3
                        and x.get("stage", {}).get("released") == fixture
                        for x in protected
                    ),
                    "missing continuing fixture protection",
                )
            if goal.verb == "open" and pred not in parsed.goal_predicates:
                # Insertion implies opening. A subsequent close supersedes it.
                require(
                    any(p[0] == "in" and p[2] == subject for p in parsed.goal_predicates)
                    and (
                        ("close", subject) in parsed.goal_predicates
                        or any(x.get("predicate") == list(pred) for x in protected)
                    ),
                    "missing drawer access duty",
                )
                continue
        else:
            release.add(subject)
            require(
                goal.verb == ("push" if goal.relation == "front_of" else "place"),
                "unsupported task verb",
            )
            target = _resolve(goal.target, parsed, native, receiver=goal.relation)
            pred = ("in" if goal.relation == "in" else "on", subject, target)
        predicted.append(pred)
    for p in parsed.goal_predicates:
        if p[0] == "turnon" and p in parsed.init_predicates:
            release.add(p[1])
            require(
                any(x.get("predicate") == list(p) and x["establish_ticks"] == 1 for x in protected),
                "missing stove protection from start",
            )
            predicted.append(p)
    require(
        Counter(predicted) == Counter(parsed.goal_predicates), "public and native targets differ"
    )
    if ob.ordered or "required_order" in meta:
        placements = [list(g) for g in predicted if g[0] in {"on", "in"}]
        details = meta.get("design_obligations", {})
        require(
            ob.ordered
            and len(placements) == 2
            and placements == meta.get("required_order") == details.get("required_order")
            and placements == [p for p in decl["native_goal"] if p[0] in {"on", "in"}]
            and details.get("native_goal") == decl["native_goal"]
            and details.get("window") == decl["window_ticks"]
            and details.get("count") == len(placements)
            and details.get("release") == decl["released"]
            and details.get("independent_support") is True
            and [decl["protect"][k]["predicate"] for k in details.get("order", [])] == placements,
            "public and independently scored order differ",
        )
    require(
        decl["native_goal"] == native["goal_state"] == [list(p) for p in parsed.goal_predicates],
        "native goal mismatch",
    )
    placed = [p[1] for p in predicted if p[0] in ("on", "in")]
    require(
        Counter(placed) == Counter(x["item"] for x in decl["support"])
        and release == set(decl["released"]) == set(decl["release_arms"])
        and decl["window_ticks"] == 10
        and all(x["minimum_weight_fraction"] == 0.5 for x in decl["support"])
        and bool(placed) == ("support" not in decl["not_applicable"]),
        "support or release mismatch",
    )
    for pred in predicted:
        if pred[0] not in {"on", "in"}:
            continue
        _, item, target = pred
        body, geom, verified = VERIFIED_REGION_SURFACES.get(
            target, (target, None, target in parsed.objects)
        )
        spec = _one([x for x in decl["support"] if x["item"] == item], item)
        require(
            verified
            and spec["body"] == (None if geom else body)
            and spec["geoms"] == ([geom] if geom else []),
            "wrong support surface",
        )
        if len(predicted) > 1:
            require(
                any(
                    x.get("predicate") == list(pred)
                    and x.get("stage", {}).get("supported") is True
                    and x["stage"].get("released") == item
                    for x in protected
                ),
                "missing prior placement protection",
            )
        peers = {k for k, kind in parsed.objects.items() if kind == parsed.objects[item]} - set(
            placed
        )
        require(peers <= {x.get("object") for x in protected}, "missing same-class protection")
    _reference_check(native, parsed, meta)
    return [g.key for g in ob.goals], blocked


def check_position(base, current, shift):
    old, new = base["regions"], current["regions"]
    names = [k for k in old.keys() | new.keys() if old.get(k) != new.get(k)]
    if not shift:
        require(not names, "unregistered position change")
        return
    region = _one(names, "moved region")
    before, after = old[region], new[region]
    delta = np.subtract(after["ranges"], before["ranges"])
    require(
        region.endswith("_" + shift["region"])
        and np.any(delta)
        and np.allclose(delta, [[shift["dx_m"], shift["dy_m"]] * 2], rtol=0, atol=1e-7)
        and before == dict(after, ranges=before["ranges"])
        and [p[1] for p in base["initial_state"] if p[-1] == region] == [shift["instance"]],
        "ineffective or confounded position change",
    )


@lru_cache(maxsize=8)
def _asset(kind, instances, fixture):
    """Build the LIBERO bodies only. No environment, MjData, state, render or steps."""
    from libero.envs.objects import get_object_fn
    import mujoco
    from robosuite.models.base import MujocoXML

    root = ET.Element("mujoco")
    assets = SimpleNamespace(asset=ET.SubElement(root, "asset"))
    world = ET.SubElement(root, "worldbody")
    for name in instances:
        obj = get_object_fn(kind)(name=name, **({"joints": None} if fixture else {}))
        MujocoXML.merge_assets(assets, obj)
        world.append(obj.get_obj())
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def check_geometry(parsed, meta):
    target = meta["scale_object"]
    objects = parsed.objects | parsed.fixtures
    kind = objects[target]
    if target in parsed.objects:
        require(any(g[1] == target for g in parsed.goal_predicates), "scaled inactive subject")
    peers = tuple(k for k, v in objects.items() if v == kind)
    before = _asset(kind, peers, target in parsed.fixtures)
    model = deepcopy(before)
    evidence = scale_geometry(model, meta, parsed.goal_predicates)
    verify_fixture_scale(meta, {"geometry_scale": evidence})
    body = model.body(meta.get("scale_body", target + "_main")).id
    owned = model.geom_bodyid == body
    contact = owned & ((model.geom_contype != 0) | (model.geom_conaffinity != 0))
    scale = meta["scale_xyz"][0]
    require(
        0 < scale != 1
        and contact.any()
        and evidence["changed_ids"] == np.flatnonzero(owned).tolist()
        and np.any(model.geom_size[contact] != before.geom_size[contact])
        and np.allclose(model.geom_size[owned], before.geom_size[owned] * scale)
        and np.allclose(model.geom_aabb[owned], before.geom_aabb[owned] * scale),
        "no physical geometry change",
    )
    for field in ("geom_size", "geom_pos", "geom_rbound", "geom_aabb"):
        require(
            np.array_equal(getattr(model, field)[~owned], getattr(before, field)[~owned]),
            "unrelated geometry changed",
        )
    require(
        np.array_equal(model.body_mass, before.body_mass)
        and np.array_equal(model.body_inertia, before.body_inertia),
        "inertial properties changed",
    )
    evidence["collision_geoms"] = int(contact.sum())
    return evidence


def _static(item, folder, original, geometry):
    from libero.envs.bddl_utils import robosuite_parse_problem

    raw = base_text(item["index"])
    meta, decl = spec(item, raw, folder, tag="substitute")
    require("seed" not in meta, "substitute must have no seed")
    verified_variant_digest(meta)
    path = folder / meta["bddl_relpath"]
    native = robosuite_parse_problem(str(path))
    parsed = parse_bddl_text(path.read_text())
    if original is None:
        original = native
    require(
        " ".join(native["language_instruction"]) == meta["instruction"].lower(),
        "native language differs",
    )
    require(
        all(native[k] == original[k] for k in ("initial_state", "fixtures", "objects")),
        "modified inventory or initial facts",
    )
    known = parsed.objects.keys() | parsed.fixtures.keys() | native["regions"].keys()
    require(
        set(parsed.obj_of_interest) <= known
        and all(set(p[1:]) <= known for p in parsed.goal_predicates),
        "undeclared object or region",
    )
    check_position(original, native, meta.get("shift"))
    goals, blocked = check_goals(parsed, native, meta, decl)
    baseline = _obligation_signature(_public(parse_bddl_text(raw).language)[0])
    current = _obligation_signature(_public(meta["instruction"])[0])
    axes = item["axes"]
    require((baseline != current) == ("Task" in axes), "incorrect obligation change")
    if "Semantic" in axes:
        prior = item["transform"].get("task_replacement", [parse_bddl_text(raw).language])[0]
        require(_obligation_signature(_public(prior)[0]) == current, "paraphrase changed duties")
    if "Environment" in axes:
        require(
            meta["camera_dx_m"] != 0 and np.isfinite(meta["camera_dx_m"]), "missing camera shift"
        )
    row = dict(
        key=item["key"],
        index=item["index"],
        axes=axes,
        level=item["level"],
        instruction=meta["instruction"],
        goals=goals,
        native=decl["native_goal"],
        released=decl["released"],
        support=decl["support"],
        protection=list(decl["protect"]),
        compiled=blocked is None,
        blocker=blocked,
    )
    if "required_order" in meta:
        row["design_obligations"] = meta["design_obligations"]
    for field in ("shift", "camera_dx_m"):
        if field in meta:
            row[field] = meta[field]
    if "Object" in axes:
        target = meta["scale_object"]
        family = (parsed.objects | parsed.fixtures)[target]
        peers = list((parsed.objects | parsed.fixtures).values()).count(family)
        key = f"{target}:{meta.get('scale_body', 'main')}:{meta['scale_xyz'][0]}:{peers}"
        report = check_geometry(parsed, meta)
        require(geometry.setdefault(key, report) == report, "inconsistent geometry")
        row["geometry"] = key
    return row, original


def inspect_static(out):
    out.mkdir(parents=True, exist_ok=False)
    trials = [([], 1)] + [
        (list(a), level) for level in (1, 2) for a in [*((v,) for v in AXES), *PAIRS]
    ]
    geometry, results, failed = {}, [], []
    with TemporaryDirectory(dir=out) as tmp, (out / "checks.jsonl").open("x") as stream:
        for index in range(40):
            original = None
            for axes, level in trials:
                try:
                    item = design(index, axes, level)
                    row, original = _static(item, Path(tmp), original, geometry)
                    results.append(row)
                except (ValueError, KeyError, AssertionError, TypeError) as exc:
                    row = dict(
                        index=index, axes=axes, level=level, error=f"{type(exc).__name__}: {exc}"
                    )
                    failed.append(row)
                print(json.dumps(row), file=stream)
    blocked = [r["key"] for r in results if not r["compiled"]]
    with (out / "geometry.json").open("x") as stream:
        json.dump(geometry, stream)
    for stage in ("5C", "6"):
        rows = schedule(stage)
        if stage == "5C":
            registration(
                rows,
                version="demo",
                accepted_version="demo",
                candidate="pending",
                accepted_candidate="pending",
            )
        else:
            require(
                len(rows) == len({r["slot"] for r in rows}) == 400
                and Counter((r["index"], r["group"]) for r in rows)
                == {(i, group): 5 if group == "Original" else 1 for i in range(40) for group in ("Original", *AXES)},
                "invalid stage six demonstration",
            )
        with (out / f"slots-{stage}.jsonl").open("x") as stream:
            for row in rows:
                print(json.dumps(row), file=stream)
    summary = dict(
        scope="unseeded static developer substitutes only",
        total=40 * len(trials),
        checked=len(results),
        counts=Counter(len(r["axes"]) for r in results),
        geometry_rows=sum("geometry" in r for r in results),
        position_roles=Counter(r["shift"]["role"] for r in results if "shift" in r),
        compiled=len(results) - len(blocked),
        blocked=blocked,
        errors=failed,
        resets=0,
        steps=0,
        author_requests=0,
    )
    with (out / "summary.json").open("x") as stream:
        json.dump(summary, stream, indent=2)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    result = inspect_static(parser.parse_args().output)
    print({k: v if not isinstance(v, list) else len(v) for k, v in result.items()})
    if result["blocked"] or result["errors"]:
        raise SystemExit(1)
