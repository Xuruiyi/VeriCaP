"""Development-only ordered pairs. Vary the second payload, hold the layout seed fixed."""

from copy import deepcopy
import json
import sys

from vericap_program_pilot import BASE, run, snapshot
from vericap_variants_v5 import (
    _sha256_json,
    _sha256_text,
    transform_replace_language,
    transform_replace_section,
)

from cap_harness.artifacts import atomic_json
from cap_harness.validation.evaluators.bddl_declarations import generate_declaration_from_bddl
from cap_harness.vericap.programs.recovery_audit import (
    compute_snapshot_digest,
    compute_variant_params_digest,
)


def register():
    out = BASE / "r6_order_reserved"
    src = BASE / "r5_combinations"
    out.mkdir()
    (out / "scenes").mkdir()
    original = next(
        r
        for r in json.loads((src / "plan.json").read_text())["rows"]
        if r["case"] == "soup_cheese_0_restricted_rule"
    )
    text = (src / original["variant_v5"]["bddl_relpath"]).read_text()
    rows = []
    declarations = {}
    for order in (["cream_cheese", "tomato_sauce"], ["tomato_sauce", "cream_cheese"]):
        labels = {"cream_cheese": "cream cheese box", "tomato_sauce": "tomato sauce"}
        instruction = f"put the {labels[order[0]]} in the basket and then put the {labels[order[1]]} in the basket"
        for enlarged in (False, True):
            row = deepcopy(original)
            case = order[0] + ("_larger_second" if enlarged else "_standard")
            rel = f"scenes/{case}.bddl"
            expected = [["in", role + "_1", "basket_1_contain_region"] for role in order]
            goals = " ".join(f"(In {item} {region})" for _, item, region in expected)
            bddl = transform_replace_section(
                transform_replace_language(text, instruction),
                ":goal",
                "(:goal (And " + goals + "))",
            )
            (out / rel).write_text(bddl)
            scope = "dev-variant:r6_" + case
            report = generate_declaration_from_bddl(scope, out / rel)
            decl = report.declaration
            keys = ["placed_" + r + "_1" for r in order]
            assert report.status == "generated_verified" and decl["native_goal"] == expected
            assert all(k in decl["protect"] for k in keys) and len(decl["support"]) == 2
            declarations[scope] = decl
            row.pop("paired_with", None)
            row.update(case=case, arm="rule", planner="v5", instruction=instruction, condition=case)
            row.pop("expected_initial", None)
            row["episode"]["seed"] = 69700404
            v = row["variant_v5"]
            v.update(
                bddl_sha256=_sha256_text(bddl),
                bddl_relpath=rel,
                instruction=instruction,
                condition=case,
                seed=69700404,
                variant_id="r6_" + case,
                declaration_scope=scope,
                declaration_sha256=_sha256_json(decl),
                axes=["Task", "Object"] if enlarged else ["Task"],
                design_obligations=dict(
                    order=keys,
                    count=2,
                    window=10,
                    native_goal=expected,
                    release=[r + "_1" for r in order],
                    independent_support=True,
                ),
            )
            if enlarged:
                v.update(scale_object=order[1] + "_1", scale_xyz=[1.06] * 3)
            v["variant_params_sha256"] = compute_variant_params_digest(v)
            rows.append(row)
    digest = _sha256_json(declarations)
    atomic_json(
        out / "dev-declarations.json",
        dict(
            declaration_version=2,
            registry_kind="dev_variants_only",
            count=len(rows),
            bundle_sha256=digest,
            declarations=declarations,
        ),
    )
    snapshot(out)
    plan = dict(
        version=out.name,
        rows=rows,
        identity_version=3,
        jobs=4,
        devices="OSMesa CPU",
        phase="dev",
        author="rule",
        planner="v5",
        model_limit=0,
        max_model_attempts=0,
        dev_declarations_sha256=digest,
        snapshot_sha256=compute_snapshot_digest(out / "code"),
        order_check="first stable released and supported tick, strict order",
    )
    atomic_json(out / "design.json", plan)
    plan["reset_source"] = "r6_order"
    prior = json.loads((BASE / "r6_order" / "plan.json").read_text())
    for row, old in zip(rows, prior["rows"], strict=True):
        if row != {k: v for k, v in old.items() if k != "expected_initial"}:
            raise ValueError("changed regression input")
        row["expected_initial"] = old["expected_initial"]
    assert rows[0]["expected_initial"] == rows[2]["expected_initial"]
    atomic_json(out / "plan.json", plan)
    return out, plan


if __name__ == "__main__":
    folder, plan = register()
    sys.exit(run(folder, plan, 4))
