"""Host-only development variants from the original two-can BDDL."""

from dataclasses import replace
from pathlib import Path
import re

import numpy as np
from vericap_program_pilot import registration

from cap_harness.artifacts import atomic_json
from cap_harness.libero.adapter import LiberoAdapter
from cap_harness.libero.registry import extract_language_from_bddl_text
from cap_harness.validation.common_replay import common_declaration
from cap_harness.vericap.programs.relations import compile_plan, reference

TEMPLATE = Path(
    "third_party/LIBERO-PRO/libero/libero/bddl_files/libero_10/LIVING_ROOM_SCENE2_put_both_the_alphabet_soup_and_the_tomato_sauce_in_the_basket.bddl"
)
AXES = ("Position", "Object", "Semantic", "Environment", "Task")
COMBINED = ("Position", "Object", "Semantic", "Environment", "Task")


def shift(text, role, delta):
    pattern = rf"({role}_init_region\s+\(:target living_room_table\)\s+\(:ranges\s*\(\s*\()([^()]+)"

    def translate(m):
        v = np.array(list(map(float, m[2].split())))
        v[::2] += delta
        return m[1] + " ".join(map(str, v))

    changed, n = re.subn(pattern, translate, text)
    if n != 1:
        raise ValueError("missing or duplicate sampling region")
    return changed


def validate(text, contract):
    instruction = extract_language_from_bddl_text(text)
    plan = compile_plan(reference(instruction), instruction)
    goals = [["in", r.subject + "_1", r.target + "_1_contain_region"] for r in plan.goals]
    physical = [
        ["in", *pair] for pair in re.findall(r"\(In (\w+) (\w+)\)", text.split("(:goal")[-1])
    ]
    if goals != contract["native_goal"] or goals != physical or plan.ordered:
        raise ValueError("instruction, predicates and independent obligations disagree")
    selected = set(contract["released"])
    protected = {p["object"] for p in contract["protect"].values() if "object" in p}
    if (
        selected & protected
        or selected != {g[1] for g in goals}
        or (selected | protected)
        != {
            f"{name}_1"
            for name in [
                "alphabet_soup",
                "tomato_sauce",
                "cream_cheese",
                "ketchup",
                "milk",
                "orange_juice",
                "butter",
            ]
        }
    ):
        raise ValueError("missing release or protection")
    return instruction


def generate(template, axes, seed):
    if not set(axes) <= set(AXES):
        raise ValueError("unknown dimension")
    rng = np.random.default_rng(seed)
    params = dict(axes=axes, seed=seed, rng=rng.bit_generator.state)
    text = template
    if "Position" in axes:
        params["soup_dx"] = float(rng.uniform(0.012, 0.025))
        text = shift(text, "alphabet_soup", params["soup_dx"])
    if "Object" in axes:
        params["tint"] = rng.uniform(0.60, 0.83, 3).tolist()
    if "Environment" in axes:
        params["obstacle_dx"] = float(rng.uniform(-0.038, -0.020))
        text = shift(text, "ketchup", params["obstacle_dx"])
        params["camera_dx"] = float(rng.uniform(0.009, 0.018))
    single = "Task" in axes
    if single:
        text = text.replace("    tomato_sauce_1\n    basket_1", "    basket_1").replace(
            " (In tomato_sauce_1 basket_1_contain_region)", ""
        )
        text = re.sub(
            r"\(:language [^)]+\)", "(:language put the alphabet soup in the basket)", text
        )
    if "Semantic" in axes:
        items = "the soup can" if single else "the soup can and the sauce can"
        wording = rng.choice(["place", "move", "set"]) + " " + items + " into the basket"
        text = re.sub(r"\(:language [^)]+\)", f"(:language {wording})", text)
    case = "single_paired" if single else "double"
    contract = common_declaration(
        "libero-pro:libero_practice:0" if single else "libero-pro:libero_10:0"
    )
    params.update(case=case, contract=contract, instruction=validate(text, contract))
    return text, params


def variants(folder, start):
    root = folder / "scenes"
    root.mkdir()
    template = TEMPLATE.read_text()
    (root / "template.bddl").write_text(template)
    plan = dict(
        rows=[],
        invalid=[],
        planner="shared",
        phase="dev",
        seed=start,
        pairs="all against base; identical placement seed",
        repetitions=1,
    )
    for i, axes in enumerate([(), *((a,) for a in AXES), COMBINED]):
        name = "combined" if len(axes) > 1 else next(iter(axes), "base")
        try:
            text, params = generate(template, axes, start + i)
        except ValueError as exc:
            plan["invalid"].append(dict(case=name, axes=axes, seed=start + i, reason=str(exc)))
            continue
        (root / f"{name}.bddl").write_text(text)
        row = registration([params["case"]], start, 1, "shared")["rows"][0]
        plan["rows"].append(dict(row, case=name, variant=params))
    return plan


def development_adapter(folder, row, phase):
    """Restore each intervention on the host before the ten settlement ticks."""
    params = row["variant"]
    bddl = folder / "scenes" / (row["case"] + ".bddl")
    if validate(bddl.read_text(), params["contract"]) != params["instruction"]:
        raise ValueError("changed BDDL")

    class Generated(LiberoAdapter):
        def reset(self, task_ref, seed):
            if self.init_mode != "seeded":
                raise ValueError("generated layouts are procedural only")
            base = self.registry.resolve(task_ref)
            return super().reset(
                replace(base, bddl_path=bddl, language=params["instruction"]), seed
            )

        def _settle(self, env):
            model = env.env.sim.model
            changes = {}
            if "camera_dx" in params:
                idx = model.camera_name2id("agentview")
                before = model.cam_pos[idx].copy()
                model.cam_pos[idx, 0] += params["camera_dx"]
                changes["camera"] = [before.tolist(), model.cam_pos[idx].tolist()]
            if "tint" in params:
                ids = {
                    int(model.geom_matid[i])
                    for i, n in enumerate(model.geom_names)
                    if n and n.startswith("alphabet_soup_1") and model.geom_matid[i] >= 0
                }
                if not ids:
                    raise ValueError("no visible material")
                for idx in sorted(ids):
                    before = model.mat_rgba[idx].copy()
                    model.mat_rgba[idx, :3] *= params["tint"]
                    changes[f"material_{idx}"] = [before.tolist(), model.mat_rgba[idx].tolist()]
            super()._settle(env)
            data = env.env.sim.data
            for obj in ("alphabet_soup", "ketchup", "tomato_sauce", "basket"):
                changes[obj] = data.get_joint_qpos(obj + "_1_joint0").tolist()
            path = folder / row["case"] / "0000"
            atomic_json(path / (phase + "-variant.json"), changes)
            if phase == "replay":
                import json

                if changes != json.loads((path / "native-variant.json").read_text()):
                    raise ValueError("intervention not reproduced")

    return Generated


def review(folder):
    """Rebuild switches and check both reset receipts and public appearance."""
    from PIL import Image
    from vericap_development_report import report
    from vericap_program_pilot import read
    from vericap_program_report import check, extract

    summary = report(folder)
    plan = read(folder / "plan.json")
    template = (folder / "scenes" / "template.bddl").read_text()
    evidence = {}
    for row in plan["rows"]:
        name = row["case"]
        scene = folder / name / "0000"
        config = row["variant"]
        text, rebuilt = generate(template, config["axes"], config["seed"])
        check(
            config == rebuilt and text == (folder / "scenes" / f"{name}.bddl").read_text(),
            "regeneration",
        )
        record, header, controls = extract(folder, row)
        check(
            record["instruction"] == config["instruction"]
            and config["contract"] == read(scene / "score.json")["declaration"],
            "changed obligations",
        )
        observed = read(scene / "native-variant.json")
        check(
            observed == read(scene / "replay-variant.json") and not header["goal"], "invalid reset"
        )
        with Image.open(scene / "views" / "0000-agentview.png") as image:
            frame = np.asarray(image)
        if name == "base":
            original = observed
            base_frame = frame
            base_controls = controls
            origin = header
        changed = int(np.any(frame != base_frame, axis=-1).sum())
        dx = {
            item: 1000 * (observed[item][0] - original[item][0])
            for item in ("alphabet_soup", "ketchup")
        }
        check(
            abs(dx["alphabet_soup"] - 1000 * config.get("soup_dx", 0.0)) < 0.1,
            "soup did not shift as requested",
        )
        check(abs(dx["ketchup"] - 1000 * config.get("obstacle_dx", 0.0)) < 0.1, "obstacle shift")
        if "tint" in config:
            check(
                changed > 0
                and any(k.startswith("material_") and a[0] != a[1] for k, a in observed.items()),
                "missing appearance change",
            )
        if "camera_dx" in config:
            left, right = observed["camera"]
            check(abs(right[0] - left[0] - config["camera_dx"]) < 1e-7, "camera placement")
        if name in ("Task", "Semantic", "Object"):
            check(
                all(origin[k] == header[k] for k in ("qpos", "qvel", "controller", "layout_state")),
                "changed layout",
            )
        n = min(len(base_controls), len(controls))
        different = np.flatnonzero(np.max(abs(base_controls[:n] - controls[:n]), axis=1) > 1e-6)
        evidence[name] = dict(
            axes=config["axes"],
            changed_pixels=changed,
            dx_mm=dx,
            first_change=int(different[0] + 1) if len(different) else None,
            obligations=config["contract"]["native_goal"],
        )
    return dict(summary=summary, interventions=evidence, invalid=plan["invalid"])


if __name__ == "__main__":
    import json
    import sys

    print(json.dumps(review(Path(sys.argv[1])), indent=2))
