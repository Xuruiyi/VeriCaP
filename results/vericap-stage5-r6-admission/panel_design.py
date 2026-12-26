"""Prospective development design. This module has no dispatcher or simulation calls.

The static lock consists of assignments and scene transforms. Do not reset any
of the 100 new episodes until the operator authorizes starting the panel.
"""

from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import sys

from vericap_program_pilot import CASES, ORIGINAL_40_CASES, read

from cap_harness.vericap.programs.author_settings import author_settings
from cap_harness.vericap.programs.recovery_audit import compute_snapshot_digest

ROOT = Path(__file__).resolve().parent
SINGLES = {
    "Position": [5, 9, 10, 14, 20, 28, 30, 38],
    "Object": [4, 7, 11, 17, 22, 25, 33, 39],
    "Semantic": [3, 8, 12, 15, 23, 26, 31, 32],
    "Task": [0, 1, 13, 19, 24, 27, 34, 36],
    "Environment": [2, 6, 16, 18, 21, 29, 35, 37],
}
PAIRS = [
    (4, 13),
    (9, 20),
    (1, 34),
    (11, 38),
    (22, 10),
    (7, 24),
    (17, 28),
    (8, 36),
    (26, 32),
    (19, 30),
]
PAIRED_COMBOS = [1, 24, 36, 19]
# Planner never sees the generator table, template, seed, axis, or the evaluator's bindings.
SHIFT = {
    1: "chocolate_pudding_init_region",
    4: "cream_cheese_init_region",
    5: "alphabet_soup_init_region",
    9: "black_book_init_region",
    10: "akita_black_bowl_region",
    11: "wine_bottle_region",
    13: "cream_cheese_region",
    14: "wine_bottle_region",
    20: "target_object_region",
    28: "target_object_region",
    30: "next_to_box_region",
    34: "plate_region",
    38: "table_center",
}
SCALE = {
    4: "cream_cheese_1",
    7: "cream_cheese_1",
    10: "akita_black_bowl_1",
    11: "wine_bottle_1",
    13: "cream_cheese_1",
    17: "akita_black_bowl_1",
    22: "cream_cheese_1",
    24: "tomato_sauce_1",
    25: "milk_1",
    28: "tomato_sauce_1",
    33: "akita_black_bowl_1",
    39: "akita_black_bowl_1",
}
# Assign a new physical duty by changing a target, receiver or count. Use
# the existing versioned transformations where they already specify the task.
CHANGES = {
    0: "pilot_mugs_plates",
    1: "r4_mug_pudding",
    8: "r4_lower_close",
    13: "r4_cheese_bowl",
    19: "r4_open_middle",
    24: "pilot_single",
    34: "r4_bowl_between",
}
CUSTOM = {
    7: (
        "put both the cream cheese and the tomato sauce in the basket",
        ["cream_cheese_1", "tomato_sauce_1", "basket_1"],
        [
            ["in", "cream_cheese_1", "basket_1_contain_region"],
            ["in", "tomato_sauce_1", "basket_1_contain_region"],
        ],
    ),
    27: (
        "put the tomato sauce and the chocolate pudding in the basket",
        ["tomato_sauce_1", "chocolate_pudding_1", "basket_1"],
        [
            ["in", "tomato_sauce_1", "basket_1_contain_region"],
            ["in", "chocolate_pudding_1", "basket_1_contain_region"],
        ],
    ),
    30: (
        "put the black bowl next to the cookies box on the stove",
        ["akita_black_bowl_1", "flat_stove_1_cook_region"],
        [["on", "akita_black_bowl_1", "flat_stove_1_cook_region"]],
    ),
    36: (
        "put the black bowl next to the plate on top of the cabinet",
        ["akita_black_bowl_1", "wooden_cabinet_1_top_side"],
        [["on", "akita_black_bowl_1", "wooden_cabinet_1_top_side"]],
    ),
}
WORDS = {
    3: "turn on the stove and place the moka pot on it",
    8: "place the black bowl in the bottom drawer of the cabinet and close it",
    9: "place the book in the back compartment of the caddy",
    10: "place the bowl on the plate",
    12: "open the top drawer and place the bowl inside",
    15: "push the plate in front of the stove",
    20: "place the orange juice in the basket",
    22: "place the cream cheese box in the basket",
    23: "place the bbq sauce in the basket",
    26: "place the salad dressing in the basket",
    31: "place the black bowl from the top drawer of the cabinet on the plate",
    32: "place the black bowl on the ramekin onto the plate",
}
COMBO_WORDS = {
    8: "place the black bowl on top of the cabinet without moving the wine bottle",
    36: "place the black bowl next to the plate on top of the cabinet",
}
BENCH = {
    "transfer": {
        "cases": ["Panda", "IIWA", "UR5e", "PhysX"],
        "cube": [0.012, -0.148, 0.025],
        "target": [-0.010, -0.012, 0.025],
    },
    "handover": {
        "cases": ["dual_handover", "dual_handover_probe_frame_missing"],
        "bar_center": [0.003, -0.108, 0.022],
        "handover_pos": [-0.004, 0.005, 0.210],
    },
    "insertion": {
        "cases": ["Panda_socket", "Panda_socket_offset"],
        "cube": [-0.008, -0.146, 0.025],
        "target": [0.009, -0.015, 0.025],
        "center_offsets_m": [[0.0012, 0.0], [-0.0145, 0.0]],
    },
    "mobile": {
        "cases": ["start_a", "start_b"],
        "poses": [
            {
                "base_init_xy": [1.806, -0.968],
                "block_init_xy": [2.054, -0.455],
                "pad_init_xy": [2.294, -0.455],
                "seed": 71360001,
            },
            {
                "base_init_xy": [2.574, -0.968],
                "block_init_xy": [2.266, -0.445],
                "pad_init_xy": [2.026, -0.445],
                "seed": 71360002,
            },
        ],
    },
}


def recipe(i, axes, n):
    result = {}
    if "Task" in axes:
        if i in CHANGES:
            result.update(template_transform=CHANGES[i])
        else:
            result.update(task_replacement=CUSTOM[i])
    if "Position" in axes:
        result.update(
            region=SHIFT[i], shift_mm=[(1 if i % 2 or i == 34 else -1) * [8, 12, 16][n % 3], 0]
        )
    if "Object" in axes:
        result.update(instance=SCALE[i], scale=[0.96, 1.04, 0.94, 1.06][n % 4])
    if "Semantic" in axes:
        result.update(paraphrase=(COMBO_WORDS if "Task" in axes else WORDS)[i])
    if "Environment" in axes:
        result.update(camera="agentview", camera_dx_mm=[-14, 12, 16, -12][n % 4])
    return result


def prospective():
    rows = []

    def add(i, group, axes, n, paired):
        name = ORIGINAL_40_CASES[i]
        suite, task, index = CASES[name]
        assert index == i and suite != "libero_practice"
        key = f"{group}_{n:02d}"
        seed = 71300000 + {"Original": 0, "Single": 10000, "Combination": 20000}[group] + n
        rows.append(
            dict(
                key=key,
                group=group,
                template=name,
                index=i,
                suite=suite,
                task_id=task,
                axes=axes,
                model="v5-codex",
                rule_control="v5" if paired else None,
                seed=seed,
                transform=recipe(i, axes, n),
            )
        )

    for i in range(40):
        add(i, "Original", [], i, False)
    for i in range(40):
        (axis,) = [k for k, ids in SINGLES.items() if i in ids]
        add(i, "Single", [axis], i, axis in ("Task", "Semantic"))
    for k, (pair, indices) in enumerate(zip(combinations(SINGLES, 2), PAIRS, strict=True)):
        for j, index in enumerate(indices):
            add(index, "Combination", list(pair), k * 2 + j, index in PAIRED_COMBOS)
    return rows


def validate(rows):
    assert len(rows) == len({r["seed"] for r in rows}) == len({r["key"] for r in rows}) == 100
    assert Counter(r["group"] for r in rows) == {"Original": 40, "Single": 40, "Combination": 20}
    assert len([r for r in rows if r["rule_control"]]) == 20
    singles = [r for r in rows if r["group"] == "Single"]
    assert {r["index"] for r in singles} == set(range(40))
    for axis in SINGLES:
        ids = [r["index"] for r in singles if r["axes"] == [axis]]
        assert len(ids) == 8 and Counter(i // 10 for i in ids) == dict.fromkeys(range(4), 2)
    combos = [r for r in rows if r["group"] == "Combination"]
    assert len({r["index"] for r in combos}) == 20
    assert Counter(r["index"] // 10 for r in combos) == dict.fromkeys(range(4), 5)
    assert Counter(tuple(r["axes"]) for r in combos) == dict.fromkeys(combinations(SINGLES, 2), 2)
    assert len({k for g in BENCH.values() for k in g["cases"]}) == 10
    for r in rows:
        axes = r["axes"]
        tr = r["transform"]
        if "Object" in axes:
            assert tr["scale"] != 1 and tr["instance"]
        if "Environment" in axes:
            assert tr["camera_dx_mm"]
        if "Position" in axes:
            assert tr["region"] and any(tr["shift_mm"])
        if "Semantic" in axes:
            assert tr["paraphrase"]
        if "Task" in axes:
            assert bool(tr.get("task_replacement")) != bool(tr.get("template_transform"))


if __name__ == "__main__":
    name = sys.argv[1]
    dst = ROOT / name
    snap = read(dst / "candidate.json")["snapshot_sha256"]
    assert compute_snapshot_digest(dst / "code") == snap
    rows = prospective()
    validate(rows)
    lock = dict(
        snapshot=snap,
        stage="prospective-only",
        issued=0,
        resets=0,
        model_requests=0,
        budget=dict(
            model_slots=100,
            rule_slots=20,
            platform_controls=10,
            model_attempts_max=300,
            timeout_s=180,
            current_image_per_request=1,
            episode_cap=3,
            control_limit=2200,
            hz=20,
            settlement=10,
            libero_max_per_side=264000,
            libero_settlement=1200,
        ),
        actor=author_settings("v5-codex"),
        channel="codex_cli",
        placement="seeded-clearance-v3",
        quota="Check actual 10080-minute service window before author. Stop on missing receipt, isolation fault or quota. No promise of request count from a percentage.",
        series="Original then Single in template order, then combination pair order. Each paired rule follows its model on the exact same reset and declaration. Then ten new self-built controls. Never swap a failed seed.",
        prereq="Operator must resume explicitly. Check snapshot, exposure, initial validity, effective interventions, and the subscription before a first episode. Do not pool results with the prerequisites.",
        score="common-ten-v2 plus support-impulse-1 for independently supported loads. Explicit declaration of no support for pure fixture use. Preserve protection and fixture-roles-1 through settlement. No shared-path exemptions. Contact-path-1 separate.",
        pass_lines=dict(
            original=38, single=36, each_axis=7, combination=18, rule_pairs=20, platform_matches=10
        ),
        expansion_rule="../vericap-stage5-r6/5c-preregistration.json",
        rows=rows,
        platforms=BENCH,
    )
    with (dst / "panel-lock.json").open("x") as f:
        json.dump(lock, f, indent=2, ensure_ascii=False)
    print("Prospective design only, zero issued. Groups 40/40/20 + 20 + 10")
