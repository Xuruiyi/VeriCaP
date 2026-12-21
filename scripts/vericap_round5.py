"""Stage 5 only. Build and independently reset the prospective paired development scenes."""

from concurrent.futures import ProcessPoolExecutor
import json
import os
import sys
import time

import numpy as np
from PIL import Image
from vericap_aspire_worker import Episode, initial_state, seed_reset
from vericap_program_pilot import BASE, CASES, development_lane, run, snapshot
from vericap_variants_v5 import (
    TEMPLATES,
    _sha256_json,
    _sha256_text,
    development_adapter_v5,
    transform_replace_language,
    transform_replace_section,
    transform_shift_region,
)

from cap_harness.artifacts import atomic_json
from cap_harness.validation.evaluators.bddl_declarations import generate_declaration_from_bddl
from cap_harness.validation.evaluators.scene_audit import free_joints, spatial_precondition
from cap_harness.vericap.programs.recovery_audit import (
    compute_snapshot_digest,
    compute_variant_params_digest,
    initial_state_digest,
)

ROOT = BASE / "r5_combinations"
MODEL = "claude-sonnet-5-5-low"
SCENES = {
    "soup_cheese": ("r4_soup_cheese", "tomato_sauce_init_region"),
    "cheese_butter": ("two_cans_basket", "butter_init_region"),
    "oven": ("r4_oven", "porcelain_mug_init_region"),
    "lower_close": ("r4_lower_close", "akita_black_bowl_init_region"),
    "bowl_between": ("r4_bowl_between", "plate_region"),
    "bowl_next_plate": ("pilot_bowl_next_plate", "plate_region"),
}


def task(caller, hard):
    if caller in ("soup_cheese", "cheese_butter"):
        box = "cream_cheese" if caller == "soup_cheese" else "butter"
        role = "cream cheese box" if box == "cream_cheese" else box
        items = [box + "_1"] + (["tomato_sauce_1"] if hard else [])
        text = "put the " + role + (" and the tomato sauce" if hard else "") + " in the basket"
        return text, items + ["basket_1"], [f"In {i} basket_1_contain_region" for i in items]
    if caller in ("oven", "lower_close"):
        if caller == "oven":
            text = "put the white mug in the microwave"
            obj, fixture, region = "porcelain_mug_1", "microwave_1", "microwave_1_heating_region"
        else:
            text = "put the black bowl in the bottom drawer of the cabinet"
            obj, fixture, region = (
                "akita_black_bowl_1",
                "white_cabinet_1",
                "white_cabinet_1_bottom_region",
            )
        close = fixture if caller == "oven" else region
        return (
            text + (" and close it" if hard else ""),
            [obj, fixture],
            ([f"In {obj} {region}"] + ([f"Close {close}"] if hard else [])),
        )
    ref = "between the plate and the ramekin" if caller == "bowl_between" else "next to the plate"
    target, region = ("stove", "flat_stove_1_cook_region") if hard else ("plate", "plate_1")
    return (
        f"pick up the black bowl {ref} and place it on the {target}",
        ["akita_black_bowl_1", region],
        [f"On akita_black_bowl_1 {region}"],
    )


def build(folder):
    folder.mkdir()
    (folder / "scenes").mkdir()
    rows, declarations = [], {}
    for caller, (template, region) in SCENES.items():
        suite, task_id, index = CASES[caller]
        source = TEMPLATES[template]
        if caller == "cheese_butter":
            source = next(source.parent.glob("LIVING_ROOM_SCENE2*cream_cheese*butter*.bddl"))
        for layout, shift in enumerate((-0.012, 0.012)):
            seed = 69700000 + 100 * index + layout
            ep = Episode(task_id, seed, suite=suite, max_steps=2200)
            text = transform_shift_region(source.read_text(), region, shift)
            for hard in (False, True):
                instruction, items, goals = task(caller, hard)
                bddl = transform_replace_language(text, instruction)
                bddl = transform_replace_section(
                    bddl,
                    ":obj_of_interest",
                    "(:obj_of_interest\n    " + "\n    ".join(items) + "\n  )",
                )
                bddl = transform_replace_section(
                    bddl,
                    ":goal",
                    "(:goal\n    (And " + " ".join(f"({g})" for g in goals) + ")\n  )",
                )
                cond = "restricted" if hard else "open"
                name = f"{caller}_{layout}_{cond}"
                rel = f"scenes/{name}.bddl"
                (folder / rel).write_text(bddl)
                scope = "dev-variant:r5_" + name
                rep = generate_declaration_from_bddl(scope, folder / rel)
                if rep.status != "generated_verified":
                    raise ValueError((name, rep.status, rep.review_flags))
                decl = rep.declaration
                assert decl["native_goal"] == [g.lower().split() for g in goals]
                declarations[scope] = decl
                meta = dict(
                    template=caller,
                    variant_id="r5_" + name,
                    seed=seed,
                    condition=cond,
                    axes=["Position", "Task"],
                    shift=[region, shift],
                    instruction=instruction,
                    bddl_relpath=rel,
                    bddl_sha256=_sha256_text(bddl),
                    declaration_scope=scope,
                    declaration_sha256=_sha256_json(decl),
                    variant_params_version=2,
                )
                if caller in ("bowl_between", "bowl_next_plate"):
                    meta["reference_item"] = decl["support"][0]["item"]
                meta["variant_params_sha256"] = compute_variant_params_digest(meta)
                row = dict(
                    case=name,
                    slot=0,
                    index=index,
                    episode=ep.identity(),
                    planner="v5-agy",
                    template=caller,
                    layout=layout,
                    instruction=instruction,
                    arm="auto_model",
                    condition=cond,
                    variant_v5=meta,
                    keyframes=True,
                )
                rows.append(row)
                if hard:
                    rows.append(
                        dict(
                            row,
                            case=name + "_rule",
                            planner="v5",
                            arm="rule_control",
                            paired_with=name,
                        )
                    )
    bundle = dict(
        declaration_version=2,
        registry_kind="dev_variants_only",
        count=len(declarations),
        bundle_sha256=_sha256_json(declarations),
        declarations=declarations,
    )
    atomic_json(folder / "dev-declarations.json", bundle)
    return dict(
        version=folder.name,
        phase="dev",
        rows=rows,
        jobs=8,
        devices="OSMesa CPU",
        model=MODEL,
        author="agy 1.6.1 low",
        model_limit=3,
        max_model_attempts=72,
        identity_version=3,
        planner="v5-agy",
        dev_declarations_sha256=bundle["bundle_sha256"],
    )


def inspect(row, root=ROOT):
    before = time.monotonic()
    ep = Episode(**row["episode"])
    assert ep.init_mode == "seeded" and 69700000 <= ep.seed < 69704000
    path = root / "check" / row["case"] / "0000"
    path.mkdir(parents=True)
    gate_row = dict(row, case="check/" + row["case"])
    adapter = development_adapter_v5(root, gate_row, "check")(
        camera_width=ep.width,
        camera_height=ep.height,
        horizon=ep.horizon,
        init_mode=ep.init_mode,
        continue_on_success=True,
        defer_images=True,
    )
    try:
        seed_reset(ep.seed)
        adapter.reset((ep.suite, ep.task_id), ep.seed)
        state = initial_state(adapter, ep)
        view = adapter.get_observation().cameras["agentview"]
        Image.fromarray(view.rgb).save(path / "initial.png")
        valid = np.isfinite(view.depth_m) & (view.depth_m > 0.0)
        if (
            not valid.any()
            or adapter.check_success()
            or not np.isfinite(state["qpos"] + state["qvel"]).all()
        ):
            raise ValueError(row["case"])
        from cap_harness.validation.evaluators.common_physics import physics_env

        model = physics_env(adapter).sim.model
        positions = {name: state["qpos"][i:i + 3] for name, i in free_joints(model).items()}
        scope = row["variant_v5"]["declaration_scope"]
        decl = json.loads((root / "dev-declarations.json").read_text())["declarations"][scope]
        spatial = spatial_precondition(row["instruction"], positions, decl["support"][0]["item"])
        record = dict(
            spatial=spatial,
            case=row["case"],
            state=state,
            digest=initial_state_digest(state),
            valid_depth=int(valid.sum()),
            wall_s=time.monotonic() - before,
        )
        atomic_json(path / "initial.json", record)
        return record
    finally:
        adapter.close()


def gate():
    plan = build(ROOT)
    atomic_json(ROOT / "design.json", plan)
    with development_lane(), ProcessPoolExecutor(8) as pool:
        results = list(pool.map(inspect, [r for r in plan["rows"] if r["arm"] == "auto_model"]))
    if invalid := [r["case"] for r in results if not r["spatial"]["valid"]]:
        raise ValueError(f"settled scene contradicts spatial instruction: {invalid}")
    check = {r["case"]: r["digest"] for r in results}
    for case, digest in check.items():
        if case.endswith("_restricted"):
            assert digest == check[case.removesuffix("_restricted") + "_open"]
    assert len(set(check.values())) == 12
    atomic_json(ROOT / "gate.json", check)


def main():
    plan = json.loads((ROOT / "design.json").read_text())
    check = json.loads((ROOT / "gate.json").read_text())
    assert len(plan["rows"]) == 36 and len(check) == 24 and len(set(check.values())) == 12
    assert not (ROOT / "plan.json").exists()
    regression = json.loads((BASE / "r5_reg_a" / "summary.json").read_text())
    assert regression["n"] == 12 and all(
        r["status"] == "complete" and not r["lost"] and not r["protection_unverified"]
        for r in regression["rows"]
    )
    for row in plan["rows"]:
        row["expected_initial"] = check[row.get("paired_with", row["case"])]
    snapshot(ROOT)
    plan["snapshot_sha256"] = compute_snapshot_digest(ROOT / "code")
    atomic_json(ROOT / "plan.json", plan)
    os.environ.update(VERICAP_GEMINI_MODEL=MODEL, VERICAP_AUTO_MODEL_EFFORT="low")
    return run(ROOT, plan, plan["jobs"])


if __name__ == "__main__":
    sys.exit({"gate": gate, "run": main}[sys.argv[1]]())
