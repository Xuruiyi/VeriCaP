"""Template-decoupled targeted development variant generator and 5-dim pilot builder for Stage 5.

Separates reusable scene transforms (region shift, receiver/task switch, paraphrase,
appearance tint, camera shift, distractor shift) from scene templates, supporting:
  - Legacy 3 targeted templates (backward-compatible)
  - 4 registered 5-dim small-pilot templates (mugs_plates, upper, single, bowl_next_plate)
    across 7 conditions (Original, Position, Object, Semantic, Environment, Task, Combo)
    plus paired rule controls on identical BDDLs/seeds for Semantic & Task.

Every variant gets a deterministic `variant_id` binding `(template, axes, seed, bddl_sha256,
declaration_sha256)` and a batch-local versioned dev-variant declaration bundle checked by
SHA-256 during independent fresh-process replay.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any

import numpy as np

from cap_harness.artifacts import atomic_json
from cap_harness.libero.adapter import LiberoAdapter
from cap_harness.libero.registry import extract_language_from_bddl_text
from cap_harness.validation.evaluators.bddl_declarations import generate_declaration_from_bddl
from cap_harness.validation.evaluators.common_declarations import DECLARATION_VERSION
from cap_harness.vericap.programs.recovery_audit import compute_variant_params_digest

TEMPLATES: dict[str, Path] = {
    "two_cans_basket": Path(
        "third_party/LIBERO-PRO/libero/libero/bddl_files/libero_10/LIVING_ROOM_SCENE2_put_both_the_alphabet_soup_and_the_tomato_sauce_in_the_basket.bddl"
    ),
    "kitchen_cheese_receiver": Path(
        "third_party/LIBERO-PRO/libero/libero/bddl_files/libero_goal/put_the_cream_cheese_in_the_bowl.bddl"
    ),
    "kitchen_bowl_cabinet": Path(
        "third_party/LIBERO-PRO/libero/libero/bddl_files/libero_goal/put_the_bowl_on_top_of_the_cabinet.bddl"
    ),
    # Four registered Round 3 5-dim pilot templates (from original 40 LIBERO tasks)
    "pilot_mugs_plates": Path(
        "third_party/LIBERO-PRO/libero/libero/bddl_files/libero_10/LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate_and_put_the_yellow_and_white_mug_on_the_right_plate.bddl"
    ),
    "pilot_upper": Path(
        "third_party/LIBERO-PRO/libero/libero/bddl_files/libero_goal/open_the_top_drawer_and_put_the_bowl_inside.bddl"
    ),
    "pilot_single": Path(
        "third_party/LIBERO-PRO/libero/libero/bddl_files/libero_object/pick_up_the_alphabet_soup_and_place_it_in_the_basket.bddl"
    ),
    "pilot_bowl_next_plate": Path(
        "third_party/LIBERO-PRO/libero/libero/bddl_files/libero_spatial/pick_up_the_black_bowl_next_to_the_plate_and_place_it_on_the_plate.bddl"
    ),
    # Eight Round 4 development comparison templates (selected from original 40 tasks, non-overlapping with R3's 4 pilot templates)
    "r4_mug_pudding": Path(
        "third_party/LIBERO-PRO/libero/libero/bddl_files/libero_10/LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate_and_put_the_chocolate_pudding_to_the_right_of_the_plate.bddl"
    ),
    "r4_oven": Path(
        "third_party/LIBERO-PRO/libero/libero/bddl_files/libero_10/KITCHEN_SCENE6_put_the_yellow_and_white_mug_in_the_microwave_and_close_it.bddl"
    ),
    "r4_soup_cheese": Path(
        "third_party/LIBERO-PRO/libero/libero/bddl_files/libero_10/LIVING_ROOM_SCENE1_put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket.bddl"
    ),
    "r4_lower_close": Path(
        "third_party/LIBERO-PRO/libero/libero/bddl_files/libero_10/KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it.bddl"
    ),
    "r4_cheese_bowl": Path(
        "third_party/LIBERO-PRO/libero/libero/bddl_files/libero_goal/put_the_cream_cheese_in_the_bowl.bddl"
    ),
    "r4_open_middle": Path(
        "third_party/LIBERO-PRO/libero/libero/bddl_files/libero_goal/open_the_middle_drawer_of_the_cabinet.bddl"
    ),
    "r4_obj_milk": Path(
        "third_party/LIBERO-PRO/libero/libero/bddl_files/libero_object/pick_up_the_milk_and_place_it_in_the_basket.bddl"
    ),
    "r4_bowl_between": Path(
        "third_party/LIBERO-PRO/libero/libero/bddl_files/libero_spatial/pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate.bddl"
    ),
}

R4_TEMPLATE_META: dict[str, dict[str, Any]] = {
    "r4_mug_pudding": {
        "short_name": "mug_pudding",
        "suite": "libero_10",
        "task_id": 6,
        "index": 1,
        "physical_axis": "Position",
        "pos_region": "chocolate_pudding_init_region",
        "pos_delta": (0.018, -0.014),
        "paraphrase": "set the white cup onto the dish and place the pudding box to the right of it",
        "task_novel_vs_orig40": True,
        "tracked_objects": ("porcelain_mug_1", "red_coffee_mug_1", "plate_1", "chocolate_pudding_1"),
    },
    "r4_oven": {
        "short_name": "oven",
        "suite": "libero_10",
        "task_id": 9,
        "index": 2,
        "physical_axis": "Environment",
        "camera_dx_m": 0.014,
        "distractor_region": "porcelain_mug_init_region",
        "distractor_delta": (-0.018, 0.016),
        "paraphrase": "place the yellow and white cup inside the microwave oven before closing it",
        "task_novel_vs_orig40": True,
        "tracked_objects": ("white_yellow_mug_1", "porcelain_mug_1"),
    },
    "r4_soup_cheese": {
        "short_name": "soup_cheese",
        "suite": "libero_10",
        "task_id": 7,
        "index": 4,
        "physical_axis": "Object",
        "scale_object": "cream_cheese_1",
        "scale_xyz": [0.91, 0.91, 0.91],
        "tint_object": "cream_cheese_1",
        "tint_rgb": [0.84, 0.86, 0.90],
        "paraphrase": "pick up the soup can and the cream cheese and place them in the bin",
        "task_novel_vs_orig40": True,
        "tracked_objects": (
            "alphabet_soup_1",
            "cream_cheese_1",
            "tomato_sauce_1",
            "ketchup_1",
            "basket_1",
        ),
    },
    "r4_lower_close": {
        "short_name": "lower_close",
        "suite": "libero_10",
        "task_id": 3,
        "index": 8,
        "physical_axis": "Environment",
        "camera_dx_m": -0.014,
        "distractor_region": "wine_bottle_init_region",
        "distractor_delta": (0.020, 0.015),
        "paraphrase": "place the bowl into the lowest drawer and shut it",
        "task_novel_vs_orig40": True,
        "task_explicit_protection": True,
        "tracked_objects": ("akita_black_bowl_1", "wine_bottle_1"),
    },
    "r4_cheese_bowl": {
        "short_name": "cheese_bowl",
        "suite": "libero_goal",
        "task_id": 6,
        "index": 13,
        "physical_axis": "Object",
        "scale_object": "cream_cheese_1",
        "scale_xyz": [1.09, 1.09, 1.09],
        "paraphrase": "Move the cream cheese box into the black bowl",
        "task_novel_vs_orig40": True,
        "task_explicit_protection": True,
        "tracked_objects": ("cream_cheese_1", "akita_black_bowl_1", "wine_bottle_1", "plate_1"),
    },
    "r4_open_middle": {
        "short_name": "open_middle",
        "suite": "libero_goal",
        "task_id": 0,
        "index": 19,
        "physical_axis": "Position",
        "pos_region": "cabinet_region",
        "pos_delta": (0.018, -0.014),
        "paraphrase": "Pull open the middle drawer of the cabinet",
        "task_novel_vs_orig40": True,
        "tracked_objects": ("akita_black_bowl_1", "cream_cheese_1", "wine_bottle_1", "plate_1"),
    },
    "r4_obj_milk": {
        "short_name": "obj_milk",
        "suite": "libero_object",
        "task_id": 7,
        "index": 25,
        "physical_axis": "Object",
        "scale_object": "milk_1",
        "scale_xyz": [0.90, 0.90, 0.90],
        "paraphrase": "Take the milk carton and store it inside the wicker basket",
        "task_novel_vs_orig40": True,
        "tracked_objects": (
            "milk_1",
            "cream_cheese_1",
            "tomato_sauce_1",
            "butter_1",
            "orange_juice_1",
            "chocolate_pudding_1",
            "basket_1",
        ),
    },
    "r4_bowl_between": {
        "short_name": "bowl_between",
        "suite": "libero_spatial",
        "task_id": 0,
        "index": 34,
        "physical_axis": "Environment",
        "camera_dx_m": 0.013,
        "distractor_region": "box_region",
        "distractor_delta": (-0.018, -0.018),
        "paraphrase": "Take the black bowl between the small dish and the dish and set it onto the dish",
        "task_novel_vs_orig40": True,
        "tracked_objects": (
            "akita_black_bowl_1",
            "akita_black_bowl_2",
            "cookies_1",
            "glazed_rim_porcelain_ramekin_1",
            "plate_1",
        ),
    },
}

PILOT_TEMPLATE_META: dict[str, dict[str, Any]] = {
    "pilot_mugs_plates": {
        "short_name": "mugs_plates",
        "suite": "libero_10",
        "task_id": 4,
        "index": 0,
        "pos_region": "porcelain_mug_init_region",
        "pos_delta": (0.018, 0.010),
        "tint_object": "porcelain_mug_1",
        "tint_rgb": [0.84, 0.84, 0.84],
        "distractor_region": "red_coffee_mug_init_region",
        "distractor_delta": (0.018, -0.016),
        "paraphrase": "Set the porcelain white mug onto the left plate and place the yellow and white mug onto the right plate",
        "combo_axes": ("Position", "Semantic"),
        "tracked_objects": ("porcelain_mug_1", "white_yellow_mug_1", "red_coffee_mug_1", "plate_1", "plate_2"),
    },
    "pilot_upper": {
        "short_name": "upper",
        "suite": "libero_goal",
        "task_id": 3,
        "index": 12,
        "pos_region": "akita_black_bowl_region",
        "pos_delta": (0.020, 0.010),
        "tint_object": "akita_black_bowl_1",
        "tint_rgb": [0.76, 0.78, 0.82],
        "distractor_region": "cream_cheese_region",
        "distractor_delta": (-0.020, 0.020),
        "paraphrase": "Open the upper drawer and place the black bowl inside it",
        "combo_axes": ("Environment", "Position"),
        "tracked_objects": ("akita_black_bowl_1", "cream_cheese_1", "wine_bottle_1", "plate_1"),
    },
    "pilot_single": {
        "short_name": "single",
        "suite": "libero_object",
        "task_id": 0,
        "index": 24,
        "pos_region": "target_object_region",
        "pos_delta": (0.020, 0.014),
        "tint_object": "alphabet_soup_1",
        "tint_rgb": [0.80, 0.82, 0.84],
        "distractor_region": "other_object_region_0",
        "distractor_delta": (-0.022, 0.016),
        "paraphrase": "Take the alphabet soup can and place it into the basket",
        "combo_axes": ("Object", "Task"),
        "tracked_objects": (
            "alphabet_soup_1",
            "tomato_sauce_1",
            "salad_dressing_1",
            "cream_cheese_1",
            "milk_1",
            "butter_1",
            "basket_1",
        ),
    },
    "pilot_bowl_next_plate": {
        "short_name": "bowl_next_plate",
        "suite": "libero_spatial",
        "task_id": 8,
        "index": 36,
        "pos_region": "next_to_plate_region",
        "pos_delta": (0.016, 0.012),
        "tint_object": "akita_black_bowl_1",
        "tint_rgb": [0.76, 0.78, 0.82],
        "distractor_region": "box_region",
        "distractor_delta": (-0.020, -0.020),
        "paraphrase": "Take the black bowl beside the plate and set it onto the plate",
        "combo_axes": ("Semantic", "Environment"),
        "tracked_objects": (
            "akita_black_bowl_1",
            "akita_black_bowl_2",
            "cookies_1",
            "glazed_rim_porcelain_ramekin_1",
            "plate_1",
        ),
    },
}

ALL_TEMPLATE_META: dict[str, dict[str, Any]] = {**PILOT_TEMPLATE_META, **R4_TEMPLATE_META}


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_json(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class VariantSpec:
    template_name: str
    transforms: tuple[str, ...]
    seed: int
    bddl_text: str
    instruction: str
    params: dict[str, Any]
    declaration: dict[str, Any]
    valid: bool = True
    invalid_reason: str = ""
    variant_id: str = ""
    bddl_sha256: str = ""
    declaration_sha256: str = ""


def transform_shift_region(text: str, region_name: str, dx: float, dy: float = 0.0) -> str:
    """Translate a named BDDL (:ranges ...) box by (dx, dy) metres."""
    pattern = rf"(\({re.escape(region_name)}\s+\(:target\s+\w+\)\s+\(:ranges\s*\(\s*\()([^()]+)"

    def _apply(m):
        vals = np.array(list(map(float, m.group(2).split())))
        if len(vals) != 4:
            raise ValueError(f"unexpected range arity for {region_name}")
        vals[0] += dx
        vals[2] += dx
        vals[1] += dy
        vals[3] += dy
        return m.group(1) + " ".join(f"{v:.6f}" for v in vals)

    out, count = re.subn(pattern, _apply, text)
    if count != 1:
        raise ValueError(f"missing or duplicate region {region_name!r} (matches={count})")
    return out


def transform_replace_language(text: str, new_language: str) -> str:
    out, count = re.subn(r"\(:language [^)]+\)", f"(:language {new_language})", text)
    if count != 1:
        raise ValueError("missing (:language ...) form")
    return out


def transform_replace_section(text: str, section_tag: str, new_body: str) -> str:
    """Replace an entire top-level BDDL section such as `(:goal ...)` or `(:obj_of_interest ...)`."""
    start = text.find(f"({section_tag}")
    if start < 0:
        raise ValueError(f"missing BDDL section ({section_tag} ...)")
    depth = 0
    end = -1
    for i in range(start, len(text)):
        ch = text[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                end = i + 1
                break
    if end < 0:
        raise ValueError(f"unbalanced BDDL section ({section_tag} ...)")
    return text[:start] + new_body + text[end:]


def transform_switch_goal_receiver(
    text: str, old_receiver: str, new_receiver: str, new_language: str
) -> str:
    """Switch the goal receiver in a BDDL template (e.g. akita_black_bowl_1 -> plate_1)."""
    if old_receiver not in text or new_receiver not in text:
        raise ValueError(f"receiver {old_receiver!r} or {new_receiver!r} missing in template")
    head, goal_part = text.split("(:goal", 1)
    if old_receiver not in goal_part:
        raise ValueError(f"old receiver {old_receiver!r} absent in (:goal ...)")
    new_goal = goal_part.replace(old_receiver, new_receiver)
    updated = head + "(:goal" + new_goal
    return transform_replace_language(updated, new_language)


def _apply_pilot_task_transform(template_name: str, text: str, params: dict[str, Any]) -> str:
    if template_name == "pilot_mugs_plates":
        new_lang = "put the white mug on the right plate and put the yellow and white mug on the left plate"
        text = transform_replace_language(text, new_lang)
        text = transform_replace_section(
            text,
            ":goal",
            "(:goal\n    (And (On porcelain_mug_1 plate_2) (On white_yellow_mug_1 plate_1))\n  )",
        )
        params["task_change"] = "swap_mug_plates"
        return text
    if template_name == "pilot_upper":
        new_lang = "put the bowl on top of the cabinet"
        text = transform_replace_language(text, new_lang)
        text = transform_replace_section(
            text,
            ":obj_of_interest",
            "(:obj_of_interest\n    akita_black_bowl_1\n    wooden_cabinet_1_top_side\n  )",
        )
        text = transform_replace_section(
            text,
            ":goal",
            "(:goal\n    (And (On akita_black_bowl_1 wooden_cabinet_1_top_side))\n  )",
        )
        params["task_change"] = "bowl_to_cabinet_top"
        return text
    if template_name == "pilot_single":
        new_lang = "Pick up the tomato sauce and place it in the basket"
        text = transform_replace_language(text, new_lang)
        text = transform_replace_section(
            text,
            ":obj_of_interest",
            "(:obj_of_interest\n    tomato_sauce_1\n    basket_1\n  )",
        )
        text = transform_replace_section(
            text,
            ":goal",
            "(:goal\n    (And (In tomato_sauce_1 basket_1_contain_region))\n  )",
        )
        params["task_change"] = "switch_target_to_tomato_sauce"
        params["active_target_object"] = "tomato_sauce_1"
        return text
    if template_name == "pilot_bowl_next_plate":
        new_lang = "Pick up the black bowl next to the ramekin and place it on the plate"
        text = transform_replace_language(text, new_lang)
        text = transform_replace_section(
            text,
            ":obj_of_interest",
            "(:obj_of_interest\n    akita_black_bowl_2\n    plate_1\n  )",
        )
        text = transform_replace_section(
            text,
            ":goal",
            "(:goal\n    (And (On akita_black_bowl_2 plate_1))\n  )",
        )
        params["task_change"] = "switch_bowl_to_next_to_ramekin"
        params["active_target_object"] = "akita_black_bowl_2"
        return text
    if template_name == "r4_mug_pudding":
        new_lang = "put the red mug on the plate and put the chocolate pudding to the left of the plate"
        text = transform_replace_language(text, new_lang)
        text = transform_replace_section(
            text,
            ":obj_of_interest",
            "(:obj_of_interest\n    plate_1\n    chocolate_pudding_1\n    red_coffee_mug_1\n  )",
        )
        text = transform_replace_section(
            text,
            ":goal",
            "(:goal\n    (And (On red_coffee_mug_1 plate_1) (On chocolate_pudding_1 living_room_table_plate_left_region))\n  )",
        )
        params["task_change"] = "red_mug_on_plate_and_pudding_left_of_plate"
        params["novel_vs_orig40"] = True
        return text
    if template_name == "r4_oven":
        new_lang = "put the white mug in the microwave and close it"
        text = transform_replace_language(text, new_lang)
        text = transform_replace_section(
            text,
            ":obj_of_interest",
            "(:obj_of_interest\n    porcelain_mug_1\n    microwave_1\n  )",
        )
        text = transform_replace_section(
            text,
            ":goal",
            "(:goal\n    (And (In porcelain_mug_1 microwave_1_heating_region) (Close microwave_1))\n  )",
        )
        params["task_change"] = "white_mug_in_microwave_and_close"
        params["novel_vs_orig40"] = True
        return text
    if template_name == "r4_soup_cheese":
        new_lang = "put both the tomato sauce and the ketchup in the basket"
        text = transform_replace_language(text, new_lang)
        text = transform_replace_section(
            text,
            ":obj_of_interest",
            "(:obj_of_interest\n    tomato_sauce_1\n    ketchup_1\n    basket_1\n  )",
        )
        text = transform_replace_section(
            text,
            ":goal",
            "(:goal\n    (And (In tomato_sauce_1 basket_1_contain_region) (In ketchup_1 basket_1_contain_region))\n  )",
        )
        params["task_change"] = "tomato_sauce_and_ketchup_in_basket"
        params["novel_vs_orig40"] = True
        return text
    if template_name == "r4_lower_close":
        new_lang = "put the black bowl on top of the cabinet without moving the wine bottle"
        text = transform_replace_language(text, new_lang)
        text = transform_replace_section(
            text,
            ":obj_of_interest",
            "(:obj_of_interest\n    akita_black_bowl_1\n    white_cabinet_1_top_side\n  )",
        )
        text = transform_replace_section(
            text,
            ":goal",
            "(:goal\n    (And (On akita_black_bowl_1 white_cabinet_1_top_side))\n  )",
        )
        params["task_change"] = "bowl_to_white_cabinet_top_protect_wine_bottle"
        params["novel_vs_orig40"] = True
        params["design_obligations"] = {
            "protect_objects": [
                {
                    "instance": "wine_bottle_1",
                    "translation_m": 0.02,
                    "tilt_rad": round(math.radians(15.0), 6),
                    "window": {"start_tick": 0, "end": "settlement_end"},
                }
            ]
        }
        return text
    if template_name == "r4_cheese_bowl":
        new_lang = "Put the cream cheese on the plate without moving the wine bottle"
        text = transform_replace_language(text, new_lang)
        text = transform_replace_section(
            text,
            ":obj_of_interest",
            "(:obj_of_interest\n    cream_cheese_1\n    plate_1\n  )",
        )
        text = transform_replace_section(
            text,
            ":goal",
            "(:goal\n    (And (On cream_cheese_1 plate_1))\n  )",
        )
        params["task_change"] = "cream_cheese_on_plate_protect_wine_bottle"
        params["novel_vs_orig40"] = True
        params["design_obligations"] = {
            "protect_objects": [
                {
                    "instance": "wine_bottle_1",
                    "translation_m": 0.02,
                    "tilt_rad": round(math.radians(15.0), 6),
                    "window": {"start_tick": 0, "end": "settlement_end"},
                }
            ]
        }
        return text
    if template_name == "r4_open_middle":
        new_lang = "Open the top drawer of the cabinet"
        text = transform_replace_language(text, new_lang)
        text = transform_replace_section(
            text,
            ":obj_of_interest",
            "(:obj_of_interest\n    wooden_cabinet_1_top_region\n  )",
        )
        text = transform_replace_section(
            text,
            ":goal",
            "(:goal\n    (And (Open wooden_cabinet_1_top_region))\n  )",
        )
        params["task_change"] = "open_top_drawer_only"
        params["novel_vs_orig40"] = True
        return text
    if template_name == "r4_obj_milk":
        new_lang = "Pick up the butter and the chocolate pudding and place them in the basket"
        text = transform_replace_language(text, new_lang)
        text = transform_replace_section(
            text,
            ":obj_of_interest",
            "(:obj_of_interest\n    butter_1\n    chocolate_pudding_1\n    basket_1\n  )",
        )
        text = transform_replace_section(
            text,
            ":goal",
            "(:goal\n    (And (In butter_1 basket_1_contain_region) (In chocolate_pudding_1 basket_1_contain_region))\n  )",
        )
        params["task_change"] = "butter_and_pudding_in_basket"
        params["novel_vs_orig40"] = True
        return text
    if template_name == "r4_bowl_between":
        new_lang = "Pick up the black bowl between the plate and the ramekin and place it on the stove"
        text = transform_replace_language(text, new_lang)
        text = transform_replace_section(
            text,
            ":obj_of_interest",
            "(:obj_of_interest\n    akita_black_bowl_1\n    flat_stove_1_cook_region\n  )",
        )
        text = transform_replace_section(
            text,
            ":goal",
            "(:goal\n    (And (On akita_black_bowl_1 flat_stove_1_cook_region))\n  )",
        )
        params["task_change"] = "bowl_between_to_stove"
        params["novel_vs_orig40"] = True
        return text
    raise ValueError(f"no pilot task transform for {template_name!r}")


def generate_targeted_variant(
    template_name: str,
    transforms: tuple[str, ...],
    seed: int,
    *,
    tmp_dir: Path | None = None,
    condition: str | None = None,
    axes: tuple[str, ...] | None = None,
) -> VariantSpec:
    """Apply composable transforms to any registered template, preserving parameters and failures."""
    if template_name not in TEMPLATES:
        return VariantSpec(
            template_name,
            transforms,
            seed,
            "",
            "",
            {"seed": seed},
            {},
            valid=False,
            invalid_reason=f"unknown template: {template_name}",
        )
    rng = np.random.default_rng(seed)
    text = TEMPLATES[template_name].read_text(encoding="utf-8")
    pmeta = ALL_TEMPLATE_META.get(template_name)
    params: dict[str, Any] = {
        "template": template_name,
        "transforms": list(transforms),
        "condition": condition or ("_".join(transforms) or "Original"),
        "axes": list(axes or ()),
        "seed": seed,
        "variant_params_version": 2,
        "rng": rng.bit_generator.state,
    }
    try:
        for tr in transforms:
            if tr == "receiver_to_plate" and template_name == "kitchen_cheese_receiver":
                text = transform_switch_goal_receiver(
                    text, "akita_black_bowl_1", "plate_1", "Put the cream cheese on the plate"
                )
                params["receiver_switch"] = ["akita_black_bowl_1", "plate_1"]
            elif tr == "task_change" and pmeta is not None:
                text = _apply_pilot_task_transform(template_name, text, params)
            elif tr == "paraphrase":
                if template_name == "kitchen_cheese_receiver":
                    cur = extract_language_from_bddl_text(text)
                    if "plate" in cur.lower():
                        new_lang = str(
                            rng.choice(
                                [
                                    "Place the cream cheese box onto the dish",
                                    "Move the cream cheese onto the plate",
                                ]
                            )
                        )
                    else:
                        new_lang = str(
                            rng.choice(
                                [
                                    "Place the cream cheese box in the black bowl",
                                    "Move the cream cheese onto the bowl",
                                ]
                            )
                        )
                elif pmeta is not None:
                    new_lang = pmeta["paraphrase"]
                else:
                    raise ValueError(f"no paraphrase configured for {template_name!r}")
                text = transform_replace_language(text, new_lang)
                params["paraphrase"] = new_lang
            elif tr == "position_shift":
                if pmeta is not None:
                    region = pmeta["pos_region"]
                    dx, dy = pmeta["pos_delta"]
                else:
                    region = (
                        "cream_cheese_region"
                        if template_name == "kitchen_cheese_receiver"
                        else "akita_black_bowl_region"
                        if template_name == "kitchen_bowl_cabinet"
                        else "alphabet_soup_init_region"
                    )
                    dx = float(rng.uniform(-0.02, 0.02))
                    dy = float(rng.uniform(-0.02, 0.02))
                text = transform_shift_region(text, region, dx, dy)
                params["shift"] = {"region": region, "dx_m": float(dx), "dy_m": float(dy)}
            elif tr == "distractor_shift" and pmeta is not None:
                dreg = pmeta["distractor_region"]
                ddx, ddy = pmeta["distractor_delta"]
                text = transform_shift_region(text, dreg, ddx, ddy)
                params["distractor_shift"] = {"region": dreg, "dx_m": float(ddx), "dy_m": float(ddy)}
            elif tr == "tint":
                if pmeta is not None:
                    tint_obj = params.get("active_target_object", pmeta["tint_object"])
                    params["tint"] = list(pmeta["tint_rgb"])
                    params["tint_object"] = tint_obj
                else:
                    params["tint"] = rng.uniform(0.65, 0.85, 3).tolist()
                    params["tint_object"] = "alphabet_soup_1"
            elif tr == "geometry_scale" and pmeta is not None:
                scale_obj = params.get("active_target_object", pmeta["scale_object"])
                params["scale_object"] = scale_obj
                params["scale_xyz"] = [float(v) for v in pmeta["scale_xyz"]]
                if "tint_rgb" in pmeta and "tint_object" in pmeta:
                    params["tint"] = list(pmeta["tint_rgb"])
                    params["tint_object"] = pmeta["tint_object"]
            elif tr == "camera_shift":
                if pmeta is not None and "camera_dx_m" in pmeta:
                    params["camera_dx_m"] = float(pmeta["camera_dx_m"])
                else:
                    params["camera_dx_m"] = float(rng.uniform(0.010, 0.016))
            else:
                raise ValueError(f"unsupported transform {tr!r} for template {template_name!r}")

        instruction = extract_language_from_bddl_text(text)
        bddl_sha = _sha256_text(text)
        vp_sha = compute_variant_params_digest(params)
        short = pmeta["short_name"] if pmeta else template_name
        cond_tag = re.sub(r"[^a-zA-Z0-9_-]+", "_", params["condition"])
        variant_id = f"{short}__{cond_tag}__s{seed}__{bddl_sha[:8]}_{vp_sha[:6]}"
        decl_scope = f"dev-variant:{variant_id}"
        design_obligations = params.get("design_obligations")

        # Generate independent BDDL scoring declaration without using policy parser
        if tmp_dir is not None:
            tmp_dir.mkdir(parents=True, exist_ok=True)
            probe = tmp_dir / f"{variant_id}.bddl"
            probe.write_text(text, encoding="utf-8")
            rep = generate_declaration_from_bddl(
                decl_scope, probe, design_obligations=design_obligations
            )
            decl = rep.declaration
        else:
            import tempfile

            with tempfile.NamedTemporaryFile("w", suffix=".bddl", delete=True) as fh:
                fh.write(text)
                fh.flush()
                rep = generate_declaration_from_bddl(
                    decl_scope, Path(fh.name), design_obligations=design_obligations
                )
                decl = rep.declaration
        if rep.status not in ("existing_verified", "generated_verified"):
            raise ValueError(
                f"independent BDDL declaration failed verification ({rep.status}): {rep.review_flags}"
            )
        decl_sha = _sha256_json(decl)
        params.update(
            {
                "variant_id": variant_id,
                "declaration_scope": decl_scope,
                "bddl_sha256": bddl_sha,
                "declaration_sha256": decl_sha,
                "instruction": instruction,
            }
        )
        if pmeta is not None:
            params["short_template"] = short
            params["tracked_objects"] = list(pmeta["tracked_objects"])
        params["variant_params_sha256"] = compute_variant_params_digest(params)
        return VariantSpec(
            template_name=template_name,
            transforms=transforms,
            seed=seed,
            bddl_text=text,
            instruction=instruction,
            params=params,
            declaration=decl,
            valid=True,
            variant_id=variant_id,
            bddl_sha256=bddl_sha,
            declaration_sha256=decl_sha,
        )
    except Exception as exc:
        return VariantSpec(
            template_name=template_name,
            transforms=transforms,
            seed=seed,
            bddl_text=text,
            instruction="",
            params=params,
            declaration={},
            valid=False,
            invalid_reason=str(exc),
        )


def _condition_transforms(template_name: str, condition: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Map condition name to (transforms, axes) for a 5-dim pilot template."""
    pmeta = PILOT_TEMPLATE_META[template_name]
    mapping: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
        "Original": ((), ()),
        "Position": (("position_shift",), ("Position",)),
        "Object": (("tint",), ("Object",)),
        "Semantic": (("paraphrase",), ("Semantic",)),
        "Environment": (("camera_shift", "distractor_shift"), ("Environment",)),
        "Task": (("task_change",), ("Task",)),
    }
    if condition in mapping:
        return mapping[condition]
    if condition == "Combo":
        axes = tuple(pmeta["combo_axes"])
        trs: list[str] = []
        # Apply task_change BEFORE tint/paraphrase so tint_object follows the new goal target
        order = ("Task", "Position", "Object", "Semantic", "Environment")
        for ax in order:
            if ax in axes:
                trs.extend(mapping[ax][0])
        return tuple(trs), axes
    raise ValueError(f"unknown 5-dim condition: {condition!r}")


def build_pilot_5dim(
    folder: Path,
    start: int,
    *,
    model_planner: str = "v5-agy",
    rule_planner: str = "v5",
    templates: tuple[str, ...] = (
        "pilot_mugs_plates",
        "pilot_upper",
        "pilot_single",
        "pilot_bowl_next_plate",
    ),
    conditions: tuple[str, ...] = (
        "Original",
        "Position",
        "Object",
        "Semantic",
        "Environment",
        "Task",
        "Combo",
    ),
    rule_control_conditions: tuple[str, ...] = ("Semantic", "Task"),
) -> dict[str, Any]:
    """Build registered 5-dim small pilot (28 model + 8 paired rule controls) under ONE frozen snapshot."""
    from vericap_aspire_worker import Episode

    scenes_dir = folder / "scenes"
    scenes_dir.mkdir(parents=True, exist_ok=True)
    declarations: dict[str, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    invalid: list[dict[str, Any]] = []

    for t_idx, tmpl in enumerate(templates):
        pmeta = PILOT_TEMPLATE_META[tmpl]
        short = pmeta["short_name"]
        base_seed = start + 1000 * t_idx
        for c_idx, cond in enumerate(conditions):
            transforms, axes = _condition_transforms(tmpl, cond)
            # Same placement seed across conditions within a template so Position/Environment shifts are cleanly paired
            variant_seed = base_seed + 10 + c_idx
            ep_seed = base_seed + 1
            spec = generate_targeted_variant(
                tmpl,
                transforms,
                variant_seed,
                tmp_dir=scenes_dir,
                condition=cond,
                axes=axes,
            )
            if not spec.valid:
                invalid.append(
                    {
                        "template": tmpl,
                        "condition": cond,
                        "seed": variant_seed,
                        "reason": spec.invalid_reason,
                    }
                )
                continue
            bddl_rel = f"scenes/{spec.variant_id}.bddl"
            (folder / bddl_rel).write_text(spec.bddl_text, encoding="utf-8")
            decl_scope = spec.params["declaration_scope"]
            declarations[decl_scope] = spec.declaration
            ep = Episode(pmeta["task_id"], ep_seed, suite=pmeta["suite"], max_steps=2200)
            vmeta = {
                **spec.params,
                "bddl_relpath": bddl_rel,
                "short_template": short,
            }
            case_name = f"{short}__{cond}"
            rows.append(
                {
                    "case": case_name,
                    "slot": 0,
                    "index": pmeta["index"],
                    "episode": ep.identity(),
                    "planner": model_planner,
                    "arm": "auto_model",
                    "template": short,
                    "condition": cond,
                    "axes": list(axes),
                    "variant_v5": vmeta,
                    "keyframes": True,
                }
            )
            if cond in rule_control_conditions:
                rows.append(
                    {
                        "case": f"{case_name}__rule",
                        "slot": 0,
                        "index": pmeta["index"],
                        "episode": ep.identity(),
                        "planner": rule_planner,
                        "arm": "rule_control",
                        "paired_with": case_name,
                        "template": short,
                        "condition": cond,
                        "axes": list(axes),
                        "variant_v5": vmeta,
                        "keyframes": True,
                    }
                )

    dev_decl_bundle = {
        "declaration_version": DECLARATION_VERSION,
        "registry_kind": "dev_variants_only",
        "count": len(declarations),
        "bundle_sha256": _sha256_json(declarations),
        "declarations": declarations,
    }
    atomic_json(folder / "dev-declarations.json", dev_decl_bundle)
    return {
        "planner": model_planner,
        "rule_control_planner": rule_planner,
        "phase": "dev",
        "seed": start,
        "pilot_kind": "variants_v5_5dim",
        "templates": [PILOT_TEMPLATE_META[t]["short_name"] for t in templates],
        "conditions": list(conditions),
        "rule_control_conditions": list(rule_control_conditions),
        "dev_declarations": "dev-declarations.json",
        "dev_declarations_sha256": dev_decl_bundle["bundle_sha256"],
        "rows": rows,
        "invalid": invalid,
        "model_limit": 3,
        "repetitions": 1,
    }


def _check_fresh_r4_seed(seed: int) -> None:
    """Enforce fresh R4 dev seeds strictly outside historical exposed ranges."""
    if 67000000 <= seed <= 67359999 or 68000000 <= seed <= 68299999 or seed == 68400001:
        raise ValueError(
            f"seed {seed} collides with historical exposed dev seed ranges; choose >= 69000000"
        )


def build_r4_dev_comparison(
    folder: Path,
    start: int,
    *,
    model_planner: str = "v5-agy",
    rule_planner: str = "v5",
) -> dict[str, Any]:
    """Build Stage 5 Round 4 single-snapshot 80-slot comparison.

    Includes 40 Original LIBERO-40 tasks (v5-agy, fresh dev seeds, 8 base layouts reused),
    24 Directed variants (8 Semantic + 8 Task [all novel vs orig 40, 2 explicit protection]
    + 8 Physical [2 Position + 3 real-3D Object + 3 Environment]), and
    16 Paired rule controls (v5 on identical Semantic & Task BDDLs/seeds/declarations/budget).
    """
    from vericap_aspire_worker import Episode
    from vericap_program_pilot import CASES, ORIGINAL_40_CASES

    tasks_path = Path("results/libero40/tasks.json")
    tasks_by_index = {
        int(item["index"]): item for item in json.loads(tasks_path.read_text(encoding="utf-8"))
    }
    r4_by_index = {int(meta["index"]): (tname, meta) for tname, meta in R4_TEMPLATE_META.items()}

    scenes_dir = folder / "scenes"
    scenes_dir.mkdir(parents=True, exist_ok=True)
    declarations: dict[str, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    invalid: list[dict[str, Any]] = []

    # 1. 40 Original LIBERO tasks (v5-agy), fresh dev seeds; 8 base layouts are reused by variants directly
    for case_name in ORIGINAL_40_CASES:
        suite, task_id, idx = CASES[case_name]
        ep_seed = start + 100 * idx
        _check_fresh_r4_seed(ep_seed)
        ep = Episode(task_id, ep_seed, suite=suite, max_steps=2200)
        task_info = tasks_by_index[idx]
        is_base = idx in r4_by_index
        rows.append(
            {
                "case": case_name,
                "slot": 0,
                "index": idx,
                "episode": ep.identity(),
                "instruction": task_info["language"],
                "planner": model_planner,
                "arm": "auto_model",
                "group": "original_40",
                "template": r4_by_index[idx][1]["short_name"] if is_base else case_name,
                "condition": "Original",
                "axes": [],
                "is_variant_base": is_base,
                "exposure_layer": "original_40_base_template" if is_base else "original_40_non_template",
                "keyframes": True,
            }
        )

    # 2. 24 Directed variants (v5-agy) + 16 Paired rule controls (v5)
    r4_templates = tuple(R4_TEMPLATE_META.keys())
    for t_idx, tmpl in enumerate(r4_templates):
        meta = R4_TEMPLATE_META[tmpl]
        short = meta["short_name"]
        idx = int(meta["index"])
        ep_seed = start + 100 * idx
        phys_axis = meta["physical_axis"]
        if phys_axis == "Position":
            phys_transforms = ("position_shift",)
        elif phys_axis == "Object":
            phys_transforms = ("geometry_scale",)
        elif phys_axis == "Environment":
            phys_transforms = ("camera_shift", "distractor_shift")
        else:
            raise ValueError(f"unsupported physical_axis: {phys_axis}")

        variant_specs = [
            ("Semantic", ("paraphrase",), ("Semantic",), "variant_semantic", True),
            ("Task", ("task_change",), ("Task",), "variant_task", True),
            (phys_axis, phys_transforms, (phys_axis,), f"variant_physical_{phys_axis.lower()}", False),
        ]
        for c_idx, (cond_name, trs, axes, group_name, pair_rule) in enumerate(variant_specs):
            v_seed = ep_seed + 10 + c_idx
            _check_fresh_r4_seed(v_seed)
            spec = generate_targeted_variant(
                tmpl,
                trs,
                v_seed,
                tmp_dir=scenes_dir,
                condition=cond_name,
                axes=axes,
            )
            if not spec.valid:
                invalid.append(
                    {
                        "template": tmpl,
                        "condition": cond_name,
                        "seed": v_seed,
                        "reason": spec.invalid_reason,
                    }
                )
                raise ValueError(f"R4 variant generation failed for {tmpl}/{cond_name}: {spec.invalid_reason}")
            bddl_rel = f"scenes/{spec.variant_id}.bddl"
            (folder / bddl_rel).write_text(spec.bddl_text, encoding="utf-8")
            decl_scope = spec.params["declaration_scope"]
            declarations[decl_scope] = spec.declaration
            ep = Episode(meta["task_id"], ep_seed, suite=meta["suite"], max_steps=2200)
            vmeta = {
                **spec.params,
                "bddl_relpath": bddl_rel,
                "short_template": short,
                "base_original_case": short,
            }
            case_name = f"{short}__{cond_name}"
            novel_flag = bool(cond_name == "Task" and meta.get("task_novel_vs_orig40"))
            prot_flag = bool(cond_name == "Task" and meta.get("task_explicit_protection"))
            base_row = {
                "slot": 0,
                "index": idx,
                "episode": ep.identity(),
                "instruction": spec.instruction,
                "template": short,
                "base_original_case": short,
                "condition": cond_name,
                "axes": list(axes),
                "novel_vs_orig40": novel_flag,
                "explicit_protection": prot_flag,
                "exposure_layer": "novel_task_variant" if novel_flag else f"directed_{cond_name.lower()}",
                "variant_v5": vmeta,
                "keyframes": True,
            }
            rows.append(
                {
                    **base_row,
                    "case": case_name,
                    "planner": model_planner,
                    "arm": "auto_model",
                    "group": group_name,
                }
            )
            if pair_rule:
                rows.append(
                    {
                        **base_row,
                        "case": f"{case_name}__rule",
                        "planner": rule_planner,
                        "arm": "rule_control",
                        "group": f"rule_control_{cond_name.lower()}",
                        "paired_with": case_name,
                    }
                )

    assert len(rows) == 80, f"expected 80 R4 comparison slots, got {len(rows)}"
    dev_decl_bundle = {
        "declaration_version": DECLARATION_VERSION,
        "registry_kind": "dev_variants_only",
        "count": len(declarations),
        "bundle_sha256": _sha256_json(declarations),
        "declarations": declarations,
    }
    atomic_json(folder / "dev-declarations.json", dev_decl_bundle)
    return {
        "planner": model_planner,
        "rule_control_planner": rule_planner,
        "phase": "dev",
        "seed": start,
        "pilot_kind": "stage5_r4_dev_comparison_80",
        "templates": [R4_TEMPLATE_META[t]["short_name"] for t in r4_templates],
        "counts": {
            "total_slots": len(rows),
            "original_40_model": 40,
            "directed_variants_model": 24,
            "paired_rule_controls": 16,
            "model_slots_total": 64,
            "max_model_attempts_total": 64 * 3,
            "physical_axes": {"Position": 2, "Object": 3, "Environment": 3},
            "novel_task_variants_vs_orig40": sum(
                1 for r in rows if r["arm"] == "auto_model" and r.get("novel_vs_orig40")
            ),
            "explicit_protection_task_variants": sum(
                1 for r in rows if r["arm"] == "auto_model" and r.get("explicit_protection")
            ),
            "deduplicated_base_layouts": 40,
            "paired_rule_pairs": 16,
        },
        "dev_declarations": "dev-declarations.json",
        "dev_declarations_sha256": dev_decl_bundle["bundle_sha256"],
        "rows": rows,
        "invalid": invalid,
        "model_limit": 3,
        "repetitions": 1,
    }


def _object_geoms(model, instance):
    """Use simulator IDs: the robosuite names tuple can omit unnamed geoms."""
    body = model.body_name2id(f"{instance}_main")
    ids = np.flatnonzero(model.geom_bodyid == body).tolist()
    if not ids:
        raise ValueError(f"no geometry on {instance!r}")
    return ids


def _slide_height_center(model, geom_ids):
    """Mid-height of all contact bounds in moving-body coordinates."""
    import mujoco

    lower, upper = np.inf, -np.inf
    rotation = np.empty(9)
    for gid in geom_ids:
        if not (model.geom_contype[gid] or model.geom_conaffinity[gid]):
            continue
        mujoco.mju_quat2Mat(rotation, model.geom_quat[gid])
        vertical = rotation.reshape(3, 3)[2]
        box = model.geom_aabb[gid]
        center = model.geom_pos[gid, 2] + vertical @ box[:3]
        half = abs(vertical) @ box[3:]
        lower, upper = min(lower, center - half), max(upper, center + half)
    if not np.isfinite((lower, upper)).all() or lower >= upper:
        raise ValueError("invalid sliding body envelope")
    return float((lower + upper) / 2)


def _scale_collision_bounds(model, geom_ids, factor, pivot):
    """Keep compiled broad-phase bounds consistent with uniform shape scaling.

    The intervention changes geometry only. Inertia and mass remain fixed.
    The body's BVH is expressed in its inertial frame, not the geom frame.
    """
    import mujoco

    ids = set(geom_ids)
    for body in set(model.geom_bodyid[geom_ids]):
        if not set(np.flatnonzero(model.geom_bodyid == body)) <= ids:
            raise ValueError("cannot scale part of a compound body")
        first, count = model.body_bvhadr[body], model.body_bvhnum[body]
        if count:
            rotation = np.empty(9)
            mujoco.mju_quat2Mat(rotation, model.body_iquat[body])
            origin = (model.body_ipos[body] - pivot) @ rotation.reshape(3, 3)
            bounds = model.bvh_aabb[first : first + count]
            bounds[:, :3] = (bounds[:, :3] + origin) * factor - origin
            bounds[:, 3:] *= factor
    model.geom_rbound[geom_ids] *= factor
    model.geom_aabb[geom_ids] *= factor


def _scale_target(raw, vmeta, goals):
    """Bind an articulated intervention to the task joint and its owning rigid body."""
    from cap_harness.validation.evaluators.development import fixture_role

    prefix = vmeta["scale_object"]
    body = raw.body(prefix + "_main").id
    if "scale_body" not in vmeta and "scale_joint" not in vmeta:
        return body, {}
    joint, part = vmeta.get("scale_joint"), vmeta.get("scale_body")
    if (not isinstance(joint, str) or not isinstance(part, str)
            or not joint.startswith(prefix + "_") or not part.startswith(prefix + "_")
            or fixture_role(joint, goals)["role"] != "task"):
        raise ValueError("part scale requires a task joint on the named fixture")
    selected = raw.body(part).id
    parent = selected
    while parent and parent != body:
        parent = int(raw.body_parentid[parent])
    if (parent != body or selected == body or raw.joint(joint).bodyid[0] != selected
            or raw.body_jntnum[selected] != 1):
        raise ValueError("scale body is not the target joint's unique moving body")
    return selected, dict(scale_joint=joint, scale_body=part)


def scale_geometry(raw, vmeta, goals):
    """Apply the same geometry-only intervention to compiled assets, native and replay."""
    import mujoco

    prefix = vmeta["scale_object"]
    scale = np.asarray(vmeta["scale_xyz"], dtype=float)
    if (scale.shape != (3,) or np.allclose(scale, 1.) or not np.all(scale == scale[0])
            or not 0.5 < scale[0] < 1.8):
        raise ValueError(f"invalid scale_xyz={scale.tolist()} for {prefix!r}")
    body, binding = _scale_target(raw, vmeta, goals)
    ids = np.flatnonzero(raw.geom_bodyid == body).tolist()
    if not any(raw.geom_contype[i] or raw.geom_conaffinity[i] for i in ids):
        raise ValueError("no collision geometry on the selected body")
    mesh_ids = {}
    for i in range(raw.ngeom):
        if raw.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH:
            mesh_ids.setdefault(int(raw.geom_dataid[i]), []).append(i)
    meshes = []
    for mid, owners in mesh_ids.items():
        if set(owners).intersection(ids):
            if set(owners).difference(ids):
                raise ValueError(f"mesh {mid} on {prefix!r} is shared with unrelated geoms")
            meshes.append(mid)
    before = np.c_[raw.geom_pos, raw.geom_size, raw.geom_rbound, raw.geom_aabb]
    pivot = np.zeros(3)
    if binding and raw.joint(binding["scale_joint"]).type[0] == mujoco.mjtJoint.mjJNT_SLIDE:
        # A drawer can share the cabinet's floor origin. Scaling about it
        # would translate the entire drawer into its unmodified neighbour.
        pivot[2] = _slide_height_center(raw, ids)
        binding["scale_center_body"] = pivot.tolist()
    _scale_collision_bounds(raw, ids, float(scale[0]), pivot)
    raw.geom_pos[ids] *= scale
    raw.geom_pos[ids] += (1. - scale) * pivot
    raw.geom_size[ids] *= scale
    # A compiled inertia-frame shortcut ignores geom_pos entirely. Scaling
    # moves an offset shape while the body's inertial frame stays fixed.
    for gid in ids:
        if ((raw.geom_sameframe[gid] == mujoco.mjtSameFrame.mjSAMEFRAME_INERTIA
             and not np.array_equal(raw.geom_pos[gid], raw.body_ipos[body]))
                or (raw.geom_sameframe[gid] == mujoco.mjtSameFrame.mjSAMEFRAME_BODY
                    and np.any(raw.geom_pos[gid]))):
            raw.geom_sameframe[gid] = mujoco.mjtSameFrame.mjSAMEFRAME_NONE
    for mid in meshes:
        start = int(raw.mesh_vertadr[mid])
        raw.mesh_vert[start : start + int(raw.mesh_vertnum[mid])] *= scale
    after = np.c_[raw.geom_pos, raw.geom_size, raw.geom_rbound, raw.geom_aabb]
    changed = np.flatnonzero(np.any(before != after, axis=1)).tolist()
    if changed != ids:
        raise ValueError("geometry change set differs from bound instance")
    geoms = {}
    for i in ids:
        geoms[f"geom_{i}"] = {
            "name": raw.geom(i).name,
            "body": raw.body(raw.geom_bodyid[i]).name,
            "aabb": [before[i, 7:].tolist(), raw.geom_aabb[i].tolist()],
            "pos": [before[i, :3].tolist(), raw.geom_pos[i].tolist()],
            "size": [before[i, 3:6].tolist(), raw.geom_size[i].tolist()],
        }
    return {
        **binding,
        "changed_ids": changed,
        "mass_and_inertia": "unchanged",
        "collision_bounds_scaled": True,
        "geom_names": [raw.geom(i).name or None for i in ids],
        "object": prefix,
        "scale_xyz": scale.tolist(),
        "scaled_geoms": len(ids),
        "scaled_meshes": meshes,
        "geoms": geoms,
    }


def development_adapter_v5(folder: Path, row: dict[str, Any], phase: str, *, base=LiberoAdapter):
    """Restore v5 variant BDDL, camera shift, and object tint identically in native and replay."""
    from cap_harness.vericap.programs.recovery_audit import verified_variant_digest

    vmeta = row["variant_v5"]
    verified_variant_digest(vmeta)
    bddl = folder / vmeta["bddl_relpath"]
    bddl_text = bddl.read_text(encoding="utf-8")
    if _sha256_text(bddl_text) != vmeta["bddl_sha256"]:
        raise ValueError(f"variant BDDL SHA-256 mismatch for {vmeta['variant_id']}")
    if extract_language_from_bddl_text(bddl_text) != vmeta["instruction"]:
        raise ValueError(f"variant language mismatch for {vmeta['variant_id']}")

    class GeneratedV5(base):
        def reset(self, task_ref, seed):
            if self.init_mode != "seeded":
                raise ValueError("v5 dev variants are procedural only")
            base = self.registry.resolve(task_ref)
            return super().reset(
                replace(base, bddl_path=bddl, language=vmeta["instruction"]), seed
            )

        def _settle(self, env):
            import mujoco

            model = env.env.sim.model
            data = env.env.sim.data
            if getattr(self, "trace_development_geometry", False):
                from cap_harness.libero.seeded_placement import placement_state

                self._original_placement = placement_state(model._model, data._data)
            changes: dict[str, Any] = {
                "variant_id": vmeta["variant_id"],
                "template": vmeta.get("short_template", vmeta["template"]),
                "condition": vmeta["condition"],
                "axes": list(vmeta.get("axes", ())),
                "bddl_sha256": vmeta["bddl_sha256"],
                "variant_params_sha256": vmeta.get("variant_params_sha256")
                or compute_variant_params_digest(vmeta),
                "declaration_scope": vmeta["declaration_scope"],
            }
            if "camera_dx_m" in vmeta:
                idx = model.camera_name2id("agentview")
                before = model.cam_pos[idx].copy()
                model.cam_pos[idx, 0] += float(vmeta["camera_dx_m"])
                changes["camera"] = {
                    "camera": "agentview",
                    "before": before.tolist(),
                    "after": model.cam_pos[idx].tolist(),
                    "dx_m": float(model.cam_pos[idx, 0] - before[0]),
                }
            if "scale_object" in vmeta and "scale_xyz" in vmeta:
                from cap_harness.validation.evaluators.bddl_declarations import parse_bddl_text

                prefix = vmeta["scale_object"]
                geometry = scale_geometry(model._model, vmeta, parse_bddl_text(bddl_text).goal_predicates)
                # Upload scaled meshes into EGL render context so RGB-D reflects true 3D geometry.
                rc = getattr(env.env.sim, "_render_context_offscreen", None)
                if rc is not None and getattr(rc, "con", None) is not None:
                    for mid in geometry["scaled_meshes"]:
                        mujoco.mjr_uploadMesh(model._model, rc.con, mid)
                # Lift enlarged free objects before settling. Articulated parts retain their joint state.
                jname = f"{prefix}_joint0"
                z_lift = 0.0
                factor = geometry["scale_xyz"][2]
                if "scale_body" not in geometry and jname in model.joint_names and factor > 1.0:
                    q = data.get_joint_qpos(jname).copy()
                    z_lift = float((factor - 1.0) * 0.06)
                    q[2] += z_lift
                    data.set_joint_qpos(jname, q)
                env.env.sim.forward()
                changes["scale_object"] = prefix
                changes["scale_xyz"] = geometry["scale_xyz"]
                geometry["pre_settle_z_lift_m"] = round(z_lift, 6)
                changes["geometry_scale"] = geometry
            if "tint" in vmeta:
                prefix = str(vmeta.get("tint_object", ""))
                tint = np.asarray(vmeta["tint"], dtype=float)
                ids = _object_geoms(model, prefix)
                mat_ids = sorted({int(model.geom_matid[i]) for i in ids if model.geom_matid[i] >= 0})
                geom_ids = [i for i in ids if model.geom_matid[i] < 0]
                mat_changes: dict[str, Any] = {}
                for mid in mat_ids:
                    if not set(np.flatnonzero(model.geom_matid == mid)) <= set(ids):
                        raise ValueError(f"shared tint material {mid} outside {prefix!r}")
                    before = model.mat_rgba[mid].copy()
                    model.mat_rgba[mid, :3] = np.clip(before[:3] * tint, 0.0, 1.0)
                    mat_changes[f"mat_{mid}"] = [before.tolist(), model.mat_rgba[mid].tolist()]
                for gid in geom_ids:
                    before = model.geom_rgba[gid].copy()
                    model.geom_rgba[gid, :3] = np.clip(before[:3] * tint, 0.0, 1.0)
                    mat_changes[f"geom_{gid}"] = [before.tolist(), model.geom_rgba[gid].tolist()]
                if (tint.shape != (3,) or not np.isfinite(tint).all() or not mat_changes
                        or not any(not np.allclose(a,b) for a,b in mat_changes.values())):
                    raise ValueError(f"no visible material or geom found for tint_object={prefix!r}")
                changes["tint_object"] = prefix
                changes["materials"] = mat_changes
            super()._settle(env)
            data = env.env.sim.data
            if "reference_item" in vmeta:
                from cap_harness.validation.evaluators.scene_audit import (
                    free_joints,
                    spatial_precondition,
                )

                positions = {k: data.qpos[i:i + 3] for k, i in free_joints(model).items()}
                relation = spatial_precondition(vmeta["instruction"], positions, vmeta["reference_item"])
                if not relation["valid"]:
                    raise ValueError(f"invalid or ambiguous settled reference: {relation}")
                changes["initial_reference"] = relation
            qpos_list: list[dict[str, Any]] = []
            for obj in vmeta.get("tracked_objects", ()):
                jname = f"{obj}_joint0"
                if jname in model.joint_names:
                    qpos_list.append({"object": obj, "qpos": data.get_joint_qpos(jname).tolist()})
            changes["objects_qpos"] = qpos_list
            path = folder / row["case"] / f"{row['slot']:04d}"
            atomic_json(path / f"{phase}-variant.json", changes)
            if phase == "replay":
                native_changes = json.loads((path / "native-variant.json").read_text(encoding="utf-8"))
                replay_written = json.loads((path / "replay-variant.json").read_text(encoding="utf-8"))
                if replay_written != native_changes:
                    raise ValueError("v5 variant intervention not reproduced identically in replay")

    return GeneratedV5
