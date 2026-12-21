"""Versioned independent endpoint obligations for benchmark task scopes."""

from copy import deepcopy

from .contact_score import SETTLEMENT_TICKS

DECLARATION_VERSION = 2


def _on_surface(item, body=None, *, geoms=()):
    return {"item": item, "body": body, "geoms": list(geoms), "minimum_weight_fraction": 0.5}


def _task(released=(), *, support=(), protect=None):
    return {"released": list(released), "support": list(support), "protect": protect or {}}


def _preserve_relation(predicate):
    return {"predicate": list(predicate), "establish_ticks": 3}


def _preserve_object(object_name, *, translation_m, tilt_rad):
    return {"object": object_name, "translation_m": translation_m, "tilt_rad": tilt_rad}


def _stack(upper, lower):
    return _task(
        [upper, lower],
        support=[_on_surface(upper, lower), _on_surface(lower, "wooden_tray_1")],
        protect={"established_nesting": _preserve_relation(("on", upper, lower))},
    )


PAN = "chefmate_8_frypan_1"
BOTTLE = "ketchup_1"
TASKS = {
    "libero-pro:libero_90:8": _task(
        ["akita_black_bowl_1"],
        support=[_on_surface("akita_black_bowl_1", geoms=["wooden_cabinet_1_g16"])],
        protect={"opened_top_drawer": _preserve_relation(("open", "wooden_cabinet_1_top_region"))},
    ),
    "libero-pro:libero_90:28": _task(),
    "libero-pro:libero_90:32": _task(
        [BOTTLE], support=[_on_surface(BOTTLE, geoms=["white_cabinet_1_g16"])],
    ),
    "libero-pro:libero_90:40": _task([PAN], support=[_on_surface(PAN, "wooden_two_layer_shelf_1")]),
    "libero-pro:libero_90:41": _task([PAN], support=[_on_surface(PAN, "wooden_two_layer_shelf_1")]),
    "libero-pro:libero_90:42": _task([PAN], support=[_on_surface(PAN, "wooden_two_layer_shelf_1")]),
    "libero-pro:libero_90:63": _stack("akita_black_bowl_1", "akita_black_bowl_2"),
    "libero-pro:libero_90:64": _stack("akita_black_bowl_2", "akita_black_bowl_1"),
    "libero-pro:libero_90:77": _task(["black_book_1"], support=[_on_surface("black_book_1", "desk_caddy_1")]),
    "libero-pro:libero_goal:2": _task(
        ["wine_bottle_1"], support=[_on_surface("wine_bottle_1", "wooden_cabinet_1")],
    ),
    "libero-pro:libero_object_swap:0": _task(
        ["alphabet_soup_1"], support=[_on_surface("alphabet_soup_1", "basket_1")],
        protect={"distractor": _preserve_object("tomato_sauce_1", translation_m=.02, tilt_rad=.2617993877991494)},
    ),
    "robosuite:pick_place_single:0": _task(["Milk"], support=[_on_surface("Milk", "bin2")]),
    "robosuite:pick_place_single:1": _task(["Cereal"], support=[_on_surface("Cereal", "bin2")]),
    "robosuite:cube_stack:0": _task(
        ["cubeA"], support=[_on_surface("cubeA", "cubeB")],
        protect={"lower_cube": _preserve_object("cubeB", translation_m=.02, tilt_rad=.2617993877991494)},
    ),
}


def _in(item, receiver, region, *, final_predicate=(), surface=None):
    return _task([item], support=[surface or _on_surface(item, receiver)]) | {
        "native_goal": [["in", item, region], *([list(final_predicate)] if final_predicate else [])],
        "roles": {"item": item, "receiver": receiver},
    }


def _on(item, receiver, region):
    return _task([item], support=[_on_surface(item, receiver)]) | {
        "native_goal": [["on", item, region]],
        "roles": {"item": item, "receiver": receiver},
    }


# Region identifiers come from the vendored benchmark's BDDL files. Support
# names bind the physical receiver, while the native predicate binds its target region.
_GOALS = {
    "libero-pro:libero_90:8": [
        ["open", "wooden_cabinet_1_top_region"], ["in", "akita_black_bowl_1", "wooden_cabinet_1_top_region"],
    ],
    "libero-pro:libero_90:28": [["close", "white_cabinet_1_top_region"]],
    "libero-pro:libero_90:32": [["in", BOTTLE, "white_cabinet_1_top_region"]],
    "libero-pro:libero_90:40": [["in", PAN, "wooden_two_layer_shelf_1_top_region"]],
    "libero-pro:libero_90:41": [["on", PAN, "wooden_two_layer_shelf_1_top_side"]],
    "libero-pro:libero_90:42": [["in", PAN, "wooden_two_layer_shelf_1_bottom_region"]],
    "libero-pro:libero_90:63": [
        ["on", "akita_black_bowl_1", "akita_black_bowl_2"], ["in", "akita_black_bowl_2", "wooden_tray_1_contain_region"],
    ],
    "libero-pro:libero_90:64": [
        ["on", "akita_black_bowl_2", "akita_black_bowl_1"], ["in", "akita_black_bowl_1", "wooden_tray_1_contain_region"],
    ],
    "libero-pro:libero_90:77": [["in", "black_book_1", "desk_caddy_1_back_contain_region"]],
    "libero-pro:libero_goal:2": [["on", "wine_bottle_1", "wooden_cabinet_1_top_side"]],
    "libero-pro:libero_object_swap:0": [["in", "alphabet_soup_1", "basket_1_contain_region"]],
    "robosuite:pick_place_single:0": [["in_target_bin", "Milk", 0]],
    "robosuite:pick_place_single:1": [["in_target_bin", "Cereal", 2]],
    "robosuite:cube_stack:0": [["stack", "cubeA", "cubeB"]],
}

_ROLES = {
    "libero-pro:libero_90:8": {"item": "akita_black_bowl_1", "drawer": "wooden_cabinet_1"},
    "libero-pro:libero_90:28": {"drawer": "white_cabinet_1"},
    "libero-pro:libero_90:32": {"item": BOTTLE, "drawer": "white_cabinet_1"},
    "libero-pro:libero_90:40": {"item": PAN, "receiver": "wooden_two_layer_shelf_1"},
    "libero-pro:libero_90:41": {"item": PAN, "receiver": "wooden_two_layer_shelf_1"},
    "libero-pro:libero_90:42": {"item": PAN, "receiver": "wooden_two_layer_shelf_1"},
    "libero-pro:libero_90:63": {"upper": "akita_black_bowl_1", "lower": "akita_black_bowl_2", "receiver": "wooden_tray_1"},
    "libero-pro:libero_90:64": {"upper": "akita_black_bowl_2", "lower": "akita_black_bowl_1", "receiver": "wooden_tray_1"},
    "libero-pro:libero_90:77": {"item": "black_book_1", "receiver": "desk_caddy_1"},
    "libero-pro:libero_goal:2": {"item": "wine_bottle_1", "receiver": "wooden_cabinet_1"},
    "libero-pro:libero_object_swap:0": {"item": "alphabet_soup_1", "receiver": "basket_1", "distractor": "tomato_sauce_1"},
    "robosuite:pick_place_single:0": {"item": "Milk", "receiver": "bin2"},
    "robosuite:pick_place_single:1": {"item": "Cereal", "receiver": "bin2"},
    "robosuite:cube_stack:0": {"upper": "cubeA", "lower": "cubeB"},
}

_ADDED = {
    "libero-pro:libero_novel:5": _on("tomato_sauce_1", "plate_1", "plate_1") | {
        "protect": {"other_can": _preserve_object("alphabet_soup_1", translation_m=.02, tilt_rad=.2617993877991494)},
        "roles": {"item": "tomato_sauce_1", "receiver": "plate_1", "other": "alphabet_soup_1"},
    },
    "libero-pro:libero_novel:6": _on("chocolate_pudding_1", "wooden_cabinet_1", "wooden_cabinet_1_top_side"),
    "libero-pro:libero_novel:7": _on("red_coffee_mug_1", "yellow_plate_1", "yellow_plate_1") | {
        "protect": {"other_mug": _preserve_object("white_yellow_mug_1", translation_m=.02, tilt_rad=.2617993877991494)},
        "roles": {"item": "red_coffee_mug_1", "receiver": "yellow_plate_1", "other": "white_yellow_mug_1"},
    },
    "libero-pro:libero_novel:8": _task(
        ["white_cabinet_1"], protect={"other_can": _preserve_object("tomato_sauce_1", translation_m=.02, tilt_rad=.2617993877991494)}
    ) | {"native_goal": [["close", "white_cabinet_1_middle_region"]], "roles": {"drawer":"white_cabinet_1","other":"tomato_sauce_1"}},
    "libero-pro:libero_novel:9": _task(
        ["butter_1", "milk_1"], support=[_on_surface("butter_1", "plate_1"), _on_surface("milk_1", "wooden_tray_1")]
    ) | {"native_goal":[["on","butter_1","plate_1"],["in","milk_1","wooden_tray_1_contain_region"]],
         "roles":{"first":"butter_1","second":"milk_1","plate":"plate_1","tray":"wooden_tray_1"}},
    "libero-pro:libero_novel:0": _on("milk_1", "plate_1", "plate_1"),
    "libero-pro:libero_novel:1": _in("red_coffee_mug_1", "wooden_tray_1", "wooden_tray_1_contain_region"),
    "libero-pro:libero_novel:2": _on("alphabet_soup_1", "wooden_two_layer_shelf_1", "wooden_two_layer_shelf_1_top_side"),
    "libero-pro:libero_novel:3": _task(
        ["white_cabinet_1"], protect={"stationary_mug":_preserve_object("red_coffee_mug_1", translation_m=.02, tilt_rad=.2617993877991494)}
    ) | {"native_goal": [["open", "white_cabinet_1_bottom_region"]], "roles":{"drawer":"white_cabinet_1","distractor":"red_coffee_mug_1"}},
    "libero-pro:libero_novel:4": _task(
        ["butter_1","chocolate_pudding_1"], support=[_on_surface(obj, "wooden_tray_1") for obj in ("butter_1","chocolate_pudding_1")]
    ) | {"native_goal":[["in",obj,"wooden_tray_1_contain_region"] for obj in ("butter_1","chocolate_pudding_1")],
        "roles":{"first":"butter_1","second":"chocolate_pudding_1","receiver":"wooden_tray_1"}},

    "libero-pro:libero_90:5": _in(
        "chocolate_pudding_1", "wooden_cabinet_1", "wooden_cabinet_1_top_region",
        final_predicate=("close", "wooden_cabinet_1_top_region"),
        surface=_on_surface("chocolate_pudding_1", geoms=["wooden_cabinet_1_g16"]),
    ),
    "libero-pro:libero_90:31": _on("akita_black_bowl_1", "white_cabinet_1", "white_cabinet_1_top_side"),
    "libero-pro:libero_90:57": _in("cream_cheese_1", "wooden_tray_1", "wooden_tray_1_contain_region"),
    "libero-pro:libero_90:74": _in("black_book_1", "desk_caddy_1", "desk_caddy_1_left_contain_region"),
    "libero-pro:libero_90:87": _on("yellow_book_2", "wooden_two_layer_shelf_1", "wooden_two_layer_shelf_1_top_side"),
    "robosuite:cube_restack:0": _task(
        ["cubeB", "cubeA"], support=[_on_surface("cubeB", "cubeA"), _on_surface("cubeA", geoms=["table_collision"])],
    ) | {"native_goal": [["restack", "cubeB", "cubeA"]], "roles": {"upper": "cubeB", "lower": "cubeA"}},
    "robosuite:nut_assembly:0": _task(
        ["SquareNut"], support=[_on_surface("SquareNut", "peg1", geoms=["table_collision"])],
    ) | {
        "native_goal": [["on_peg", "SquareNut", "peg1"]],
        "roles": {"item": "SquareNut", "peg": "peg1"},
        "physical": {
            # Collision hole and slab thickness from square-nut.xml.
            "seated_square_nut": {"item": "SquareNut", "peg": "peg1", "hole_half_width_m": .02275,
                                  "slab_half_height_m": .01},
        },
    },
    "robosuite:spill_wipe:0": _task() | {
        "native_goal": [["all_markers_wiped"]],
        "roles": {"tool_arm": "primary", "surface_geom": "table_collision", "regions": "arena.markers"},
        "physical": {"wiped_by_tool": {"surface_geom": "table_collision"}},
    },
    "robosuite:two_arm_handover:0": _task(["hammer"]) | {
        "native_goal": [["receiver_holds_elevated_handle", "hammer"]],
        "roles": {"item": "hammer", "giver": "primary", "receiver": "secondary"},
        "release_arms": {"hammer": ["primary"]},
        "physical": {"handed_over_handle": {"clearance_m": .1}},
    },
}

_STAGES = {
    "libero-pro:libero_90:8": {
        "opened_top_drawer": {"dag_stage": "open_drawer", "dag_relation": "open", "released": "wooden_cabinet_1"},
    },
    **{
        f"libero-pro:libero_90:{task}": {
            "established_nesting": {
                "dag_stage": "nest", "dag_relation": "stack",
                "released": _ROLES[f"libero-pro:libero_90:{task}"]["upper"], "supported": True,
            },
        } for task in (63, 64)
    },
}


def common_declaration(scope, *, version=DECLARATION_VERSION, include_generated=True):
    """Return a fresh task declaration to freeze before its evaluation."""
    if version not in (1, DECLARATION_VERSION):
        raise ValueError(f"unsupported common declaration version {version}")
    if scope in TASKS:
        task = deepcopy(TASKS[scope])
    elif version == DECLARATION_VERSION and scope in _ADDED:
        task = deepcopy(_ADDED[scope])
    elif version == DECLARATION_VERSION and scope == "libero-pro:libero_practice:0":
        # Same objects as the two-can scene. The second can must now stay put.
        from .libero40 import _basket

        task = _basket("alphabet_soup", others="cream_cheese ketchup milk orange_juice butter tomato_sauce")
    elif version == DECLARATION_VERSION and scope == "libero-pro:libero_practice:1":
        # Only the bowl's sampling region moved. Keep the original opening obligation.
        from .libero40 import ADDITIONAL_TASKS

        task = deepcopy(ADDITIONAL_TASKS["libero-pro:libero_goal:3"])
    elif version == DECLARATION_VERSION and scope == "libero-pro:libero_practice:2":
        # Unscripted novel combination: cream cheese box placed onto plate, bowl protected.
        from .libero40 import _contract

        task = _contract(("on", "cream_cheese_1", "plate_1"), distractors=["akita_black_bowl_1"])
    elif version == DECLARATION_VERSION and scope in (
        "libero-pro:libero_practice:3",
        "libero-pro:libero_practice:4",
    ):
        # Same-goal two-method mug transfer (clear vs rim-obstructed), protecting distractors.
        from .libero40 import _contract

        task = _contract(
            ("on", "porcelain_mug_1", "plate_1"),
            distractors=["red_coffee_mug_1", "chocolate_pudding_1"],
        )
    elif version == DECLARATION_VERSION and scope in (
        "libero-pro:libero_practice:5",
        "libero-pro:libero_practice:9",
    ):
        # Held-out / 5D butter->plate practice scenes, bowl protected.
        from .libero40 import _contract

        task = _contract(("on", "butter_1", "plate_1"), distractors=["akita_black_bowl_1"])
    elif version == DECLARATION_VERSION and scope == "libero-pro:libero_practice:6":
        # Held-out receiver-binding combination: moka pot placed onto plate (stove also present).
        from .libero40 import _contract

        task = _contract(("on", "moka_pot_1", "plate_1"))
    elif version == DECLARATION_VERSION and scope in (
        "libero-pro:libero_practice:7",
        "libero-pro:libero_practice:8",
        "libero-pro:libero_practice:10",
    ):
        # Stage 5D second-caller / new-layout cream_cheese->plate scenes, bowl protected.
        from .libero40 import _contract

        task = _contract(("on", "cream_cheese_1", "plate_1"), distractors=["akita_black_bowl_1"])
    elif version == DECLARATION_VERSION and scope in (
        "libero-pro:libero_practice:11",
        "libero-pro:libero_practice:15",
        "libero-pro:libero_practice:16",
    ):
        # Stage 5D / 5A-A3 cream_cheese->plate with wine_bottle + bowl protected.
        from .libero40 import _contract

        task = _contract(
            ("on", "cream_cheese_1", "plate_1"),
            distractors=["akita_black_bowl_1", "wine_bottle_1"],
        )
    elif version == DECLARATION_VERSION and scope in (
        "libero-pro:libero_practice:12",
        "libero-pro:libero_practice:13",
    ):
        # Stage 5D R3 second-caller butter->plate with wine_bottle + bowl protected.
        from .libero40 import _contract

        task = _contract(
            ("on", "butter_1", "plate_1"),
            distractors=["akita_black_bowl_1", "wine_bottle_1"],
        )
    elif version == DECLARATION_VERSION and scope == "libero-pro:libero_practice:14":
        # Stage 5D R3 third-caller alphabet_soup->plate with wine_bottle + bowl protected.
        from .libero40 import _contract

        task = _contract(
            ("on", "alphabet_soup_1", "plate_1"),
            distractors=["akita_black_bowl_1", "wine_bottle_1"],
        )
    elif version == DECLARATION_VERSION and scope.startswith("dev-variant:"):
        import hashlib
        import json
        import os
        from pathlib import Path

        reg_path_str = os.environ.get("VERICAP_DEV_DECLARATIONS", "")
        if not reg_path_str:
            raise ValueError(f"no dev-variant declaration registry configured for {scope}")
        reg_path = Path(reg_path_str)
        if not reg_path.is_file():
            raise ValueError(f"missing dev-variant declaration registry: {reg_path}")
        bundle = json.loads(reg_path.read_text(encoding="utf-8"))
        if (
            not isinstance(bundle, dict)
            or bundle.get("registry_kind") != "dev_variants_only"
            or bundle.get("declaration_version") != DECLARATION_VERSION
        ):
            raise ValueError(f"invalid or version-mismatched dev-variant registry: {reg_path}")
        decls = bundle.get("declarations")
        if not isinstance(decls, dict):
            raise ValueError(f"malformed dev-variant declarations table: {reg_path}")
        raw = json.dumps(decls, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        actual_sha = hashlib.sha256(raw).hexdigest()
        if bundle.get("bundle_sha256") != actual_sha:
            raise ValueError(f"dev-variant declaration registry SHA-256 mismatch: {reg_path}")
        if scope not in decls:
            raise ValueError(f"no registered dev-variant declaration for {scope}")
        decl = deepcopy(decls[scope])
        if decl.get("declaration_version") != DECLARATION_VERSION or decl.get("scope") != scope:
            raise ValueError(f"invalid dev-variant declaration entry for {scope}")
        return decl
    elif version == DECLARATION_VERSION:
        from .libero40 import ADDITIONAL_TASKS

        if scope in ADDITIONAL_TASKS:
            task = deepcopy(ADDITIONAL_TASKS[scope])
        elif include_generated:
            from .bddl_declarations import load_registered_bddl_declarations

            generated = load_registered_bddl_declarations()
            if scope not in generated:
                raise ValueError(f"no registered common scoring declaration for {scope}")
            return deepcopy(generated[scope])
        else:
            raise ValueError(f"no registered common scoring declaration for {scope}")
    else:
        raise ValueError(f"no registered common scoring declaration for {scope}")
    if version == DECLARATION_VERSION:
        task["declaration_version"] = version
        if scope in TASKS:
            task.update(native_goal=deepcopy(_GOALS[scope]), roles=deepcopy(_ROLES[scope]))
        task.setdefault("physical", {})
        task.setdefault("release_arms", {})
        for item in task["released"]:
            task["release_arms"].setdefault(item, ["primary"])
        for name, boundary in _STAGES.get(scope, {}).items():
            task["protect"][name]["stage"] = deepcopy(boundary)
        task["not_applicable"] = [
            field for field in ("released", "support", "protect", "physical") if not task[field]
        ]
    return {"scope": scope, "window_ticks": SETTLEMENT_TICKS, "goal": "native", **task}
