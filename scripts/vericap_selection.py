"""Seal the R15 paired ranking study. This entry point never resets a simulator."""

from __future__ import annotations

import argparse
from copy import deepcopy
import itertools
import json
from pathlib import Path

from vericap_program_pilot import BASE, read
from vericap_variants_v5 import (
    _sha256_json,
    _sha256_text,
    transform_replace_language,
    transform_replace_section,
)

from cap_harness.validation.evaluators.bddl_declarations import (
    generate_declaration_from_bddl,
    parse_bddl_text,
)
from cap_harness.validation.evaluators.common_declarations import common_declaration
from cap_harness.vericap.programs.recovery_audit import compute_variant_params_digest

ROOT = Path("results/vericap-formal/selection")
PRIVATE = ROOT / "private"
ORIGINALS = BASE / "r14_v21_retention40"
BDDL = Path("third_party/LIBERO-PRO/libero/libero/bddl_files")
PREFIX = "r15_selection_v1"
FAMILIES = ("entry", "occlusion", "packing", "contact")
ARMS = ("current_only", "successor_aware")
POSITIVE = ("wide", "boundary", "successor")
NEGATIVE = ("opening_missing", "infeasible_budget")
SPLITS = ("dev", "held")
WAVES = [("dev", c) for c in NEGATIVE] + list(itertools.product(SPLITS, POSITIVE))
PLANNERS = {arm: f"v5+rank={arm}+no-recovery" for arm in ARMS}


def require(test, message):
    if not test:
        raise ValueError(message)


def write(path, data):
    with path.open("x", encoding="utf8") as output:
        json.dump(data, output, ensure_ascii=False, indent=2, allow_nan=False)
        output.write("\n")


def check_exposure(design, exposure):
    records = exposure["records"]
    require(exposure["coverage"]["complete"] and exposure["prior_missing"] == 0
            and not exposure["skipped_dirs"] and len(records) == exposure["total_records"],
            "incomplete exposure inventory")
    seeds = {item["seed"] for item in design}
    require(len(seeds) == len(design) and not seeds.intersection(r.get("seed") for r in records),
            "seed reuse")
    require([tuple(item[k] for k in ("split", "family")) for item in design]
            == list(itertools.product(SPLITS, FAMILIES)), "caller allocation")
    require(len({item["template"] for item in design}) == len(design), "repeated caller")


def changed_bddl(item, text):
    """Modify only the actual task, retaining every object, fixture and reset predicate."""
    old = parse_bddl_text(text)
    before = [list(g) for g in old.goal_predicates]
    goals = item["goals"]
    change = item["change"]
    if change == "remove_close":
        valid = len(before) == 2 and goals == [g for g in before if g[0] != "close"] and len(goals) == 1
    elif change == "ordered":
        valid = len(before) == 2 and goals == before[::-1] and all(g[0] in ("on", "in") for g in goals)
    elif change == "add_goal":
        valid = len(before) == 1 and len(goals) == 2 and goals[:-1] == before and goals[-1] not in before
    else:
        raise ValueError("unknown intervention")
    require(valid and old.language != item["instruction"], "unchanged or invalid successor")
    predicates = " ".join("(" + " ".join([head.capitalize(), *args]) + ")" for head, *args in goals)
    result = transform_replace_section(
        transform_replace_language(text, item["instruction"]), ":goal", f"(:goal (And {predicates}))"
    )
    parsed = parse_bddl_text(result)
    require(parsed.language == item["instruction"] and [list(g) for g in parsed.goal_predicates] == goals
            and parsed.init_predicates == old.init_predicates and parsed.fixtures == old.fixtures
            and parsed.objects == old.objects, "changed layout or declaration")
    return result


def make_variant(item, text, key, private):
    changed = changed_bddl(item, text)
    relpath = f"scenes/{key}.bddl"
    path = private / relpath
    with path.open("x", encoding="utf8") as stream:
        stream.write(changed)
    scope = "dev-variant:" + PREFIX + "_" + key
    report = generate_declaration_from_bddl(scope, path)
    decl = report.declaration
    require(report.status == "generated_verified" and decl["native_goal"] == item["goals"]
            and decl["window_ticks"] == 10, f"unverified declaration {key}")
    obligations = dict(native_goal=item["goals"], window=10, release=decl["released"])
    if item["change"] == "ordered":
        keys = ["placed_" + g[1] for g in item["goals"]]
        require(all(decl["protect"][k]["predicate"] == g and decl["protect"][k]["stage"]["supported"]
                    for k, g in zip(keys, item["goals"], strict=True)), "missing release stages")
        obligations.update(order=keys, count=2, independent_support=True)
    variant = dict(
        template=item["template"], condition="successor", axes=["Task"], transforms=["task_change"],
        task_change=item["change"], instruction=item["instruction"], seed=item["seed"],
        variant_id=PREFIX + "_" + key, variant_params_version=2, bddl_relpath=relpath,
        bddl_sha256=_sha256_text(changed), declaration_scope=scope, declaration_sha256=_sha256_json(decl),
        design_obligations=obligations,
    )
    variant["variant_params_sha256"] = compute_variant_params_digest(variant)
    return variant, decl


def schedule(callers):
    """Four independent pairs per wave. Each pair gets the same GPU and budget."""
    groups = []
    for index, (split, condition) in enumerate(WAVES):
        base = [r for r in callers if r["split"] == split]
        rows = []
        for j in range(8):
            caller = base[j % 4]
            arm = ARMS[(index + j % 4 + j // 4) % 2]
            limit = {"boundary": caller["boundary"], "infeasible_budget": 49}.get(condition, 2200)
            row = deepcopy(caller["changed"] if condition == "successor" else caller["original"])
            pair = f"F{index:02d}_{j % 4}"
            row.update(case=f"{pair}_{arm}", pair=pair, rank=arm, planner=PLANNERS[arm],
                       split=split, family=caller["family"], condition=condition,
                       arm="rule", prereg_budget_limit=limit, keyframes=True, slot=0)
            if condition == "opening_missing":
                row["fault"] = condition
            rows.append(row)
        groups.append(rows)
    return groups


def public_summary(material):
    groups = material["groups"]
    rows = list(itertools.chain.from_iterable(groups))
    pos = [r for r in rows if r["condition"] in POSITIVE]
    neg = [r for r in rows if r["condition"] in NEGATIVE]
    return dict(
        seal_sha256=_sha256_json(material), schema=PREFIX, exposure_records=material["exposure_records"],
        layouts=len(material["callers"]), preflights=len({r["reset_check"] for r in rows}),
        positive=len(pos), negative=len(neg), groups=len(groups), group_size=len(groups[0]),
        control_max=sum(r["prereg_budget_limit"] for r in pos),
        negative_control_max=sum(r["prereg_budget_limit"] for r in neg),
        settlement_max=len(rows) * 10, reset_ticks_max=10 * (len(rows) * 2 + 16), author_calls_max=0,
    )


def seal():
    design = read(PRIVATE / "design.json")
    exposure = read(ROOT.parent / "startup/exposure-v2.json")
    check_exposure(design, exposure)
    prototypes = read(ORIGINALS / "plan.json")["rows"]
    (PRIVATE / "scenes").mkdir()
    callers = []
    declarations = {}
    for i, item in enumerate(design):
        proto, = (r for r in prototypes if r["case"] == item["template"])
        ep = dict(proto["episode"], seed=item["seed"])
        require(ep["init_mode"] == "seeded" and ep["benchmark"] == "libero-pro"
                and ep["max_steps"] == 2200 and ep["suite"] in {"libero_10", "libero_goal", "libero_spatial"},
                "development input only")
        old = read(ORIGINALS / proto["case"] / "0000/row.json")
        require(old["development"]["strict"] is True, "invalid historical calibration")
        # Integer ceiling to the next 10 ticks at 105% of the v21 retained control count.
        boundary = ((105 * old["steps"] + 999) // 1000) * 10
        require(50 < boundary < 2200, "invalid boundary")
        source, = (p for p in (BDDL / ep["suite"]).glob("*.bddl")
                   if parse_bddl_text(p.read_text()).language == proto["instruction"])
        text = source.read_text()
        decl = common_declaration(f'libero-pro:{ep["suite"]}:{ep["task_id"]}')
        require([list(g) for g in parse_bddl_text(text).goal_predicates] == decl["native_goal"],
                "original declaration mismatch")
        variant, modified = make_variant(item, text, f"S{i}", PRIVATE)
        declarations[modified["scope"]] = modified
        original = dict(episode=ep, template=proto["case"], index=proto["index"],
                        instruction=proto["instruction"], reset_check=f"O{i}")
        change = dict(original, instruction=item["instruction"], variant_v5=variant, reset_check=f"S{i}")
        records = [r for r in exposure["records"] if (r.get("suite"), r.get("task_id"))
                   == (ep["suite"], ep["task_id"])]
        callers.append(dict(
            split=item["split"], family=item["family"], boundary=boundary, historical_steps=old["steps"],
            source=str(source), source_sha256=_sha256_text(text), declaration=decl, original=original,
            changed=change, history=dict(template_records=len(records),
                same_language=sum(r.get("instruction") == item["instruction"] for r in records),
                actual=sum(r["exposure_class"] == "actual_exposure" for r in records),
                assets=sorted({a for r in records for a in r.get("assets", [])})),
        ))
    bundle = dict(declaration_version=2, registry_kind="dev_variants_only", count=len(declarations),
                  declarations=declarations, bundle_sha256=_sha256_json(declarations))
    material = dict(callers=callers, groups=schedule(callers), design=design, bundle=bundle,
                    exposure_records=exposure["total_records"], schema=PREFIX)
    write(PRIVATE / "registration.json", material)
    write(ROOT / "seal.json", public_summary(material))
    return verify()


def verify():
    material = read(PRIVATE / "registration.json")
    require(public_summary(material) == read(ROOT / "seal.json") and material["schema"] == PREFIX
            and material["design"] == read(PRIVATE / "design.json")
            and material["groups"] == schedule(material["callers"]), "registration drift")
    for item, caller in zip(material["design"], material["callers"], strict=True):
        text = Path(caller["source"]).read_text()
        variant = caller["changed"]["variant_v5"]
        path = PRIVATE / variant["bddl_relpath"]
        decl = generate_declaration_from_bddl(variant["declaration_scope"], path)
        require(caller["source_sha256"] == _sha256_text(text)
                and path.read_text() == changed_bddl(item, text)
                and decl.status == "generated_verified"
                and decl.declaration == material["bundle"]["declarations"][variant["declaration_scope"]],
                "source or successor declaration drift")
        require(common_declaration(caller["declaration"]["scope"]) == caller["declaration"],
                "original obligations changed")
    return material


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("seal", "verify"))
    args = parser.parse_args()
    print(public_summary(seal() if args.action == "seal" else verify()))
