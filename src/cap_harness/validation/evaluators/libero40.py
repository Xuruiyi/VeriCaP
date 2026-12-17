"""Independent v2 role bindings for the four unperturbed LIBERO suites.

These are evaluator declarations, never policy inputs. Suite IDs are from the
installed benchmark's default order. The dataset index is deliberately absent.
The existing libero_goal:2 declaration remains in common_declarations.
"""

from math import radians

from .common_declarations import _on_surface, _preserve_object, _preserve_relation, _task

_BOWL = "akita_black_bowl_1"
_STOVE = "flat_stove_1"
_ON = ("turnon", _STOVE)
_COOK = "flat_stove_1_cook_region"
_TOP = "wooden_cabinet_1_top_region"
_BOTTOM = "white_cabinet_1_bottom_region"
_BASKET = "basket_1_contain_region"
_YELLOW = "white_yellow_mug_1"
_MUG_ON_PLATE = ("on", "porcelain_mug_1", "plate_1")
_BOWL_ON_PLATE = ("on", _BOWL, "plate_1")

# Values list the actual load-bearing body (or a more specific collision geom)
# for each BDDL target region. A site predicate alone does not establish support.
_SURFACES = {
    _BASKET: ("basket_1", None),
    _COOK: (_STOVE, "flat_stove_1_collision_burner"),
    _TOP: ("wooden_cabinet_1", "wooden_cabinet_1_g16"),
    _BOTTOM: ("white_cabinet_1", "white_cabinet_1_g38"),
    "microwave_1_heating_region": ("microwave_1", "microwave_1_g7"),
    "wooden_cabinet_1_top_side": ("wooden_cabinet_1", None),
    "living_room_table_plate_right_region": ("living_room_table", None),
    "main_table_stove_front_region": ("table", "table_collision"),
    "desk_caddy_1_back_contain_region": ("desk_caddy_1", None),
    "wine_rack_1_top_region": ("wine_rack_1", None),
}


def _established(predicate, name, released, *, supported=False):
    stage = {"dag_stage": name, "dag_relation": name, "released": released}
    if supported:
        stage["supported"] = True
    return _preserve_relation(predicate) | {"stage": stage}


def _contract(*goals, distractors=(), opening=False, already_on=False):
    """Protect each completed placement in either execution order."""
    support, released, roles, protect = [], [], {}, {}
    placements = [p for p in goals if p[0] in {"on", "in"}]
    for i, predicate in enumerate(placements, 1):
        _, item, target = predicate
        body, geom = _SURFACES.get(target, (target, None))
        support.append(_on_surface(item, body) if geom is None else _on_surface(item, geoms=[geom]))
        released.append(item)
        suffix = str(i) if len(placements) > 1 else ""
        roles["item" + suffix] = item
        roles["receiver" + suffix] = body
        if len(goals) > 1:
            name = f"placed_{item}"
            protect[name] = _established(predicate, name, item, supported=True)

    if opening:
        # The Goal language requires opening the top drawer. Its BDDL goal
        # omits Open, so the independent relation must also hold at the end.
        protect["opened_top_drawer"] = _established(
            ("open", _TOP), "opened_top_drawer", "wooden_cabinet_1"
        )
        roles["drawer"] = "wooden_cabinet_1"
        released.append(roles["drawer"])
    for verb, target, *_ in goals:
        if verb in ("close", "open"):
            fixture = target.removesuffix("_bottom_region").removesuffix("_middle_region")
            roles["fixture"] = fixture
            released.append(fixture)
        elif verb == "turnon":
            roles["stove"] = target
            released.append(target)
            if already_on:
                # The two-pot scene starts with the burner on.
                protect["stove_on"] = {"predicate": list(_ON), "establish_ticks": 1}
            elif placements:
                protect["stove_on"] = _established(_ON, "stove_on", target)

    for i, name in enumerate(distractors, 1):
        roles[f"distractor{i}"] = name
        protect[f"preserve_{name}"] = _preserve_object(name, translation_m=.02, tilt_rad=radians(15))
    return _task(released, support=support, protect=protect) | {
        "native_goal": [list(p) for p in goals],
        "roles": roles,
    }


def _basket(*items, others):
    goals = [("in", item + "_1", _BASKET) for item in items]
    return _contract(*goals, distractors=[name + "_1" for name in others.split()])


_LONG = {
    0: _basket("alphabet_soup", "tomato_sauce", others="cream_cheese ketchup milk orange_juice butter"),
    1: _basket("cream_cheese", "butter", others="alphabet_soup tomato_sauce ketchup milk orange_juice"),
    2: _contract(_ON, ("on", "moka_pot_1", _COOK)),
    3: _contract(("close", _BOTTOM), ("in", _BOWL, _BOTTOM)),
    4: _contract(_MUG_ON_PLATE, ("on", _YELLOW, "plate_2"), distractors=["red_coffee_mug_1"]),
    5: _contract(("in", "black_book_1", "desk_caddy_1_back_contain_region")),
    6: _contract(
        _MUG_ON_PLATE,
        ("on", "chocolate_pudding_1", "living_room_table_plate_right_region"),
        distractors=["red_coffee_mug_1"],
    ),
    7: _basket("alphabet_soup", "cream_cheese", others="tomato_sauce ketchup"),
    8: _contract(("on", "moka_pot_1", _COOK), ("on", "moka_pot_2", _COOK), _ON, already_on=True),
    9: _contract(
        ("in", _YELLOW, "microwave_1_heating_region"),
        ("close", "microwave_1"),
        distractors=["porcelain_mug_1"],
    ),
}
_GOAL = {
    0: _contract(("open", "wooden_cabinet_1_middle_region")),
    1: _contract(("on", _BOWL, _COOK)),
    3: _contract(("in", _BOWL, _TOP), opening=True),
    4: _contract(("on", _BOWL, "wooden_cabinet_1_top_side")),
    5: _contract(("on", "plate_1", "main_table_stove_front_region")),
    6: _contract(("on", "cream_cheese_1", _BOWL)),
    7: _contract(_ON),
    8: _contract(_BOWL_ON_PLATE),
    9: _contract(("on", "wine_bottle_1", "wine_rack_1_top_region")),
}
_OBJECT = {
    0: _basket("alphabet_soup", others="salad_dressing cream_cheese milk tomato_sauce butter"),
    1: _basket("cream_cheese", others="alphabet_soup milk tomato_sauce butter orange_juice"),
    2: _basket("salad_dressing", others="ketchup alphabet_soup cream_cheese milk tomato_sauce"),
    3: _basket("bbq_sauce", others="chocolate_pudding ketchup salad_dressing alphabet_soup cream_cheese"),
    4: _basket("ketchup", others="bbq_sauce salad_dressing alphabet_soup cream_cheese milk"),
    5: _basket("tomato_sauce", others="milk butter orange_juice chocolate_pudding bbq_sauce"),
    6: _basket("butter", others="tomato_sauce orange_juice chocolate_pudding bbq_sauce ketchup"),
    7: _basket("milk", others="cream_cheese tomato_sauce butter orange_juice chocolate_pudding"),
    8: _basket("chocolate_pudding", others="orange_juice bbq_sauce ketchup salad_dressing alphabet_soup"),
    9: _basket("orange_juice", others="butter chocolate_pudding bbq_sauce ketchup salad_dressing"),
}
_SPATIAL = {
    i: _contract(_BOWL_ON_PLATE, distractors=["akita_black_bowl_2"]) for i in range(10)
}

ADDITIONAL_TASKS = {
    f"libero-pro:{suite}:{task_id}": contract
    for suite, bindings in (
        ("libero_10", _LONG),
        ("libero_goal", _GOAL),
        ("libero_object", _OBJECT),
        ("libero_spatial", _SPATIAL),
    )
    for task_id, contract in bindings.items()
}
