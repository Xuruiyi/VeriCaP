"""Development-only LIBERO transformations. No policy, saved states, or runtime launch."""

from __future__ import annotations

from functools import lru_cache
from itertools import combinations
from pathlib import Path
import re

from vericap_program_pilot import CASES, ORIGINAL_40_CASES
from vericap_variants_v5 import (
    _sha256_json,
    _sha256_text,
    transform_replace_language,
    transform_replace_section,
    transform_shift_region,
)

from cap_harness.libero.adapter import ProceduralRegistry
from cap_harness.libero.registry import extract_language_from_bddl_text
from cap_harness.validation.evaluators.bddl_declarations import (
    generate_declaration_from_bddl,
    parse_bddl_text,
)
from cap_harness.validation.evaluators.common_declarations import common_declaration
from cap_harness.vericap.programs.expansion import AXES, ORIGINAL_LAYOUTS
from cap_harness.vericap.programs.recovery_audit import compute_variant_params_digest

PAIRS = tuple(combinations(AXES, 2))
BOWL, STOVE, MIDDLE = "akita_black_bowl_1", "flat_stove_1", "wooden_cabinet_1_middle_region"
LIGHT = ("turnon", STOVE)
BURNER = STOVE + "_cook_region"
PLATE = ("on", BOWL, "plate_1")
RACK = ("on", "wine_bottle_1", "wine_rack_1_top_region")
TOP = ("on", BOWL, "wooden_cabinet_1_top_side")
PUSH = ("on", "plate_1", "main_table_stove_front_region")
MUG_RIGHT = ("on", "white_yellow_mug_1", "study_table_desk_caddy_right_region")


@lru_cache(maxsize=1)
def _registry():
    return ProceduralRegistry()


@lru_cache(maxsize=40)
def base_text(index):
    if type(index) is not int or not 0 <= index < len(ORIGINAL_40_CASES):
        raise ValueError("expected an original development template")
    return _registry().resolve(CASES[ORIGINAL_40_CASES[index]][:2]).bddl_path.read_text()


def _basket(parsed, high):
    targets = [p[1] for p in parsed.goal_predicates]
    food = [v for v in parsed.objects if v not in targets and v != "basket_1"]
    # Keep one payload in level one. Rebind both payloads in level two.
    pair = (food[0], food[1]) if high else (targets[0], food[-1])
    a, b = (parsed.objects[item].replace("_", " ") for item in pair)
    return f"put the {a} and the {b} in the basket", [
        ("in", item, "basket_1_contain_region") for item in pair
    ]


def _task(name, parsed, high):
    """Authoring data only. Goals and instructions are cross-checked separately."""
    goals = list(parsed.goal_predicates)
    if "basket_1" in parsed.objects:
        return _basket(parsed, high)
    if "akita_black_bowl_2" in parsed.objects:
        # Keep the source qualification. Changing the receiving surface without
        # checking for the sibling already occupying it produces impossible tasks.
        text = parsed.language.lower()
        if high:
            return "turn on the stove and open the middle drawer and " + text, [
                LIGHT,
                ("open", MIDDLE),
                *goals,
            ]
        return "turn on the stove and " + text, [LIGHT, *goals]
    if name == "mugs_plates":
        if high:
            return "put the red mug on the left plate and put the white mug on the right plate", [
                ("on", "red_coffee_mug_1", "plate_1"),
                ("on", "porcelain_mug_1", "plate_2"),
            ]
        return (
            "put the white mug on the right plate and put the yellow and white mug on the left plate",
            [("on", "porcelain_mug_1", "plate_2"), ("on", "white_yellow_mug_1", "plate_1")],
        )
    if name == "mug_pudding":
        mug = "red" if high else "white"
        return (
            f"put the {mug} mug on the plate and put the chocolate pudding to the left of the plate",
            [
                ("on", "red_coffee_mug_1" if high else "porcelain_mug_1", "plate_1"),
                ("on", "chocolate_pudding_1", "living_room_table_plate_left_region"),
            ],
        )
    if name == "oven":
        if high:
            return "put the white mug in the microwave", [
                ("in", "porcelain_mug_1", "microwave_1_heating_region")
            ]
        return "put the yellow and white mug in the microwave", [goals[0]]
    if name == "stove_pot":
        if high:
            return "turn on the stove", [LIGHT]
        return "put the moka pot on the stove", [("on", "moka_pot_1", BURNER)]
    if name == "two_pots":
        # The control is initially on. Keep its continuous protection in both arms.
        side = "right" if high else "left"
        target = next(g[1] for g in parsed.init_predicates if f"pot_{side}_" in g[-1])
        return f"put the {side} moka pot on the stove", [("on", target, BURNER), LIGHT]
    if name == "lower_close":
        roof = ("on", BOWL, "white_cabinet_1_top_side")
        if high:
            return (
                "put the black bowl in the bottom drawer and close it and put the wine bottle on the rack",
                [*goals, RACK],
            )
        return "put the black bowl on top of the cabinet", [roof]
    if name == "slot":
        right = "put the yellow and white mug to the right of the caddy"
        if high:
            return "put the book in the back compartment of the caddy and " + right, [
                *goals,
                MUG_RIGHT,
            ]
        return right, [MUG_RIGHT]
    if name == "upper":
        text = "open the bottom drawer and put the bowl inside"
        cavity = ("in", BOWL, "wooden_cabinet_1_bottom_region")
        if high:
            return text + " and turn on the stove", [cavity, LIGHT]
        return text, [cavity]
    if name == "open_middle":
        if high:
            return "open the middle drawer and put the bowl inside", [("in", BOWL, MIDDLE)]
        return "open the middle drawer and put the wine bottle on the rack", [*goals, RACK]
    if name == "rotate":
        if high:
            return "turn on the stove and put the bowl on it and put the wine bottle on the rack", [
                LIGHT,
                ("on", BOWL, BURNER),
                RACK,
            ]
        return "turn on the stove and put the cream cheese on the bowl", [
            LIGHT,
            ("on", "cream_cheese_1", BOWL),
        ]
    if name == "push":
        text = "turn on the stove and push the plate to the front of the stove"
        if high:
            return text + " and put the wine bottle on the rack", [LIGHT, PUSH, RACK]
        return text, [LIGHT, PUSH]
    placement, goal = {
        "plate": ("put the bowl on the stove", ("on", BOWL, BURNER)),
        "wine_rack": (
            "put the wine bottle on top of the cabinet",
            ("on", "wine_bottle_1", TOP[-1]),
        ),
        "cheese_bowl": ("put the cream cheese on the plate", ("on", "cream_cheese_1", "plate_1")),
        "wine_cabinet": ("put the wine bottle on the rack", RACK),
        "bowl_stove": ("put the bowl on the plate", PLATE),
        "bowl_cabinet": (
            "put the bowl on top of the cabinet and put the wine bottle on the rack",
            TOP,
        ),
    }[name]
    targets = [goal, RACK] if name == "bowl_cabinet" else [goal]
    return (
        ("turn on the stove and " + placement, [LIGHT, *targets]) if high else (placement, targets)
    )


def _paraphrase(text, high):
    """First tier changes the action phrase. Second tier also rewords referents."""
    text = text.lower()
    if text.startswith("pick "):
        text = re.sub(r"^pick (?:up )?(.+) and place it ", r"place \1 ", text)
    else:
        text = re.sub(r"\bput\b", "place", text)
    text = text.replace("turn on", "switch on").replace("push the", "slide the")
    text = text.replace("open the middle layer of the drawer", "open the middle drawer")
    if high:
        for src, dst in [
            ("place ", "set "),
            ("switch on", "turn on"),
            ("slide the", "push the"),
            ("akita black bowl", "black bowl"),
            ("the bowl", "the black bowl"),
            ("yellow and white mug", "white and yellow mug"),
            ("the white mug", "the porcelain mug"),
            ("red mug", "red coffee mug"),
            ("moka pot", "coffee pot"),
            ("basket", "bin"),
            ("stove", "cooktop"),
            ("front of the cooktop", "front of the stove"),
            ("wine bottle", "bottle of wine"),
            ("the rack", "the wine rack"),
            ("the book", "the black book"),
            ("back compartment", "rear compartment"),
            ("microwave", "microwave oven"),
            ("top layer of the drawer", "upper drawer"),
            ("middle drawer", "middle drawer of the cabinet"),
            ("bottom drawer of the cabinet", "lower drawer"),
            ("top of the drawer", "top surface of the cabinet"),
            ("close it", "shut it"),
        ]:
            text = text.replace(src, dst)
        if "between" not in text and "next to" not in text:
            text = text.replace("plate", "dish")
    return text


def _position(parsed, goals):
    placements = {p[1]: p[-1] for p in parsed.init_predicates if p[0] == "on"}
    for role, subjects in (
        ("subject", [g[1] for g in goals]),
        ("receiver", [g[2] for g in goals if len(g) == 3]),
        (
            "bystander",
            ["plate_1" if any(g[0] == "open" for g in goals) else "cream_cheese_1", "moka_pot_1"],
        ),
    ):
        for item in subjects:
            if item not in parsed.objects or item not in placements:
                continue
            for owner in parsed.fixtures:
                if owner in {
                    "main_table",
                    "kitchen_table",
                    "study_table",
                    "living_room_table",
                    "floor",
                } and placements[item].startswith(owner + "_"):
                    return item, role, placements[item].removeprefix(owner + "_")
    raise ValueError("no shiftable free body")


def _object(parsed, goals, high):
    # Keep the original subject for a combined change if it is still active.
    primary = parsed.goal_predicates[0][1]
    if primary == MIDDLE and any(MIDDLE in g for g in goals):
        return dict(
            instance="wooden_cabinet_1",
            scale_joint="wooden_cabinet_1_middle_level",
            scale_body="wooden_cabinet_1_cabinet_middle",
            scale=0.98 if high else 0.99,
        )
    if (parsed.goal_predicates == (LIGHT,) or len(goals) == 1) and LIGHT in goals:
        return dict(
            instance=STOVE,
            scale_joint=STOVE + "_button",
            scale_body=STOVE + "_button",
            scale=0.98 if high else 0.99,
        )
    item = next(g[1] for g in goals if g[1] in parsed.objects)
    return dict(instance=item, scale=0.947 if high else 0.973)


def _new_task(name, parsed, high):
    """Alternatives for previously registered development goals, independent of scores."""
    if name in ("two_pots", "slot"):
        if name == "two_pots":
            words = ["put the left moka pot on the stove", "put the right moka pot on the stove"]
            targets = [("on", "moka_pot_2", BURNER), ("on", "moka_pot_1", BURNER)]
            preserve = [LIGHT]
        else:
            words = [
                "put the book in the back compartment of the caddy",
                "put the yellow and white mug to the right of the caddy",
            ]
            targets = [parsed.goal_predicates[0], MUG_RIGHT]
            preserve = []
        if high:
            words.reverse()
            targets.reverse()
        return " then ".join(words), [*targets, *preserve]
    if name == "mugs_plates":
        mugs = ["red_coffee_mug_1", "white_yellow_mug_1"]
        noun = ["red mug", "yellow and white mug"]
        if high:
            mugs.reverse()
            noun.reverse()
        return f"put the {noun[0]} on the left plate and put the {noun[1]} on the right plate", [
            ("on", mugs[0], "plate_1"),
            ("on", mugs[1], "plate_2"),
        ]
    if name == "mug_pudding":
        return (
            "put the red mug on the plate and put the chocolate pudding to the right of the plate",
            [("on", "red_coffee_mug_1", "plate_1"), parsed.goal_predicates[1]],
        )
    if "basket_1" in parsed.objects:
        targets = [p[1] for p in parsed.goal_predicates]
        food = [k for k in parsed.objects if k not in targets and k != "basket_1"]
        if len(food) == 2:
            pair = (targets[1], food[1]) if high else (targets[0], food[0])
        else:
            pair = (food[-2], food[-1]) if high else (targets[0], food[0])
        a, b = (parsed.objects[k].replace("_", " ") for k in pair)
        return f"put the {a} and the {b} in the basket", [
            ("in", k, "basket_1_contain_region") for k in pair
        ]
    if "akita_black_bowl_2" in parsed.objects:
        if high:
            return "turn on the stove and open the top drawer and " + parsed.language.lower(), [
                LIGHT,
                ("open", "wooden_cabinet_1_top_region"),
                *parsed.goal_predicates,
            ]
        return "open the middle drawer and " + parsed.language.lower(), [
            ("open", MIDDLE),
            *parsed.goal_predicates,
        ]
    return {
        "lower_close": (
            "put the black bowl on top of the cabinet and close the bottom drawer",
            [("on", BOWL, "white_cabinet_1_top_side"), ("close", "white_cabinet_1_bottom_region")],
        ),
        "plate": (
            "put the bowl on the stove and put the wine bottle on the rack",
            [("on", BOWL, BURNER), RACK],
        ),
        "cheese_bowl": (
            "put the cream cheese on top of the cabinet",
            [("on", "cream_cheese_1", TOP[-1])],
        ),
        "push": (
            "turn on the stove and push the plate to the front of the stove and put the bowl on top of the cabinet",
            [LIGHT, PUSH, TOP],
        ),
        "bowl_stove": ("put the bowl on top of the cabinet", [TOP]),
    }[name]


def _new_semantic(text, high):
    previous = _paraphrase(text, high)
    if not high:
        return previous.replace("place ", "set ")
    return (
        previous.replace("set ", "place ")
        .replace("push the dish to the front of", "slide the dish in front of")
        .replace("open the middle drawer of the cabinet", "pull open the middle drawer")
    )


def recipe(index, axes, level, *, revision="v2"):
    if (
        type(level) is not int
        or level not in (1, 2)
        or len(axes) > 2
        or len(set(axes)) != len(axes)
        or set(axes).difference(AXES)
    ):
        raise ValueError("invalid axes or intensity")
    parsed = parse_bddl_text(base_text(index))
    name = ORIGINAL_40_CASES[index]
    high = level == 2
    text, goals = parsed.language, parsed.goal_predicates
    # Alternate single-axis settings compose at their registered intensity
    # when neither axis changes the task or its target roles.
    # v5 is confined to the four intensity/axis cells left without an
    # independent match after dev29. It never replaces the v2 task goals.
    if (revision not in ("v2", "v3", "v4", "v5")
            or (revision == "v3" and (not axes or (len(axes) == 2 and "Task" in axes)))
            or (revision == "v4" and list(axes) != ["Position"])
            or (revision == "v5" and not (
                (high and set(axes) == {"Semantic", "Task"})
                or (not high and set(axes) in ({"Semantic"}, {"Position", "Task"},
                                              {"Position", "Environment"}))
            ))):
        raise ValueError("unsupported development revision")
    alternative = revision == "v3"
    changes = {"revision": revision} if revision != "v2" else {}
    if "Task" in axes:
        text, goals = (_new_task if alternative else _task)(name, parsed, high)
        targets = list(dict.fromkeys(x for g in goals for x in g[1:]))
        changes["task_replacement"] = [text, targets, [list(g) for g in goals]]
        if alternative and name in ("two_pots", "slot"):
            changes["required_order"] = [list(g) for g in goals if g[0] in ("in", "on")]
    if "Position" in axes:
        instance, role, region = _position(parsed, goals)
        sign = -1 if region in {"between_plate_ramekin_region", "next_to_plate_region"} else 1
        if revision in ("v4", "v5"):
            sign = -sign
        changes.update(
            region=region,
            shift_mm=[0, 18 if high else 9] if alternative else [sign * (18 if high else 9), 0],
            shift_instance=instance,
            shift_role=role,
        )
    if "Object" in axes:
        changes.update(_object(parsed, goals, high))
        if alternative:
            if "scale_body" in changes:
                raise ValueError("articulated enlargement is not registered")
            changes["scale"] = 1.053 if high else 1.027
    if "Semantic" in axes:
        if revision == "v5" and not high:
            changes["paraphrase"], count = re.subn(r"\bplace\b", "move", _paraphrase(text, False))
            if not count:
                raise ValueError("no placement verb to rephrase")
        else:
            changes["paraphrase"] = (_new_semantic if alternative or revision == "v5" else _paraphrase)(text, high)
    if "Environment" in axes:
        changes.update(
            camera="agentview", camera_dx_mm=(-1 if alternative else 1) * (21 if high else 11)
        )
    return changes


def design(index, axes, level):
    transform = recipe(index, axes, level)
    name = ORIGINAL_40_CASES[index]
    suite, task, _ = CASES[name]
    group = "Original" if not axes else axes[0] if len(axes) == 1 else "Combination"
    key = f"{index:02d}_{'_'.join(axes) or 'Original'}_{level}"
    return dict(
        key=key,
        group=group,
        index=index,
        template=name,
        suite=suite,
        task_id=task,
        axes=list(axes),
        level=level,
        transform=transform,
    )


# Five ranks per batch from the v3 public design. Each pair occurs twice,
# once per level, and each suite supplies five combinations overall.
COMBO_RANKS = ((0, 1, 3, 5, 8), (2, 4, 6, 7, 9), (0, 2, 4, 5, 7), (1, 3, 6, 8, 9))


def single_level(index, axis):
    rank, batch = divmod(index, 4)
    return 1 + (rank + batch + AXES.index(axis)) % 2


def schedule(stage):
    """Unseeded slots only. Layout tokens denote pending independent allocation."""
    rows = []

    def add(i, axes, level, batch, repeat):
        item = design(i, axes, level)
        key = f"demo_{stage}_{repeat}_{item['key']}"
        row = dict(
            item,
            key=key,
            task=item["template"],
            batch=batch,
            layout=key,
            slot=key,
            arm="model",
            allocation="pending",
        )
        rows.append(row)
        if len(axes) == 2:
            rows.append(dict(row, slot=key + "_rule", arm="rule"))

    groups = ((), *((axis,) for axis in AXES))
    if stage == "5C":
        for b in range(4):
            templates = [j * 4 + b for j in range(10)]
            for cycle in range(6):
                for j, i in enumerate(templates):
                    axes = groups[(cycle + j) % 6]
                    if axes:
                        add(i, axes, single_level(i, axes[0]), b + 1, 0)
                if cycle:
                    j = COMBO_RANKS[b][cycle - 1]
                    add(templates[j], PAIRS[(j + b) % 10], 1 + j % 2, b + 1, 0)
    elif stage == "6":
        # Five waves: each template has one original and one rotating axis.
        for wave in range(ORIGINAL_LAYOUTS):
            for i in range(40):
                add(i, (), 1 + (wave + i) % 2, wave + 1, wave)
                axis = AXES[(i + wave) % len(AXES)]
                add(i, (axis,), single_level(i, axis), wave + 1, wave)
    else:
        raise ValueError("unknown development stage")
    return rows


def transform(text, item):
    """Bind the submitted transform to its base, axes and strength before applying it."""
    i, axes, level, tr = (item[k] for k in ("index", "axes", "level", "transform"))
    if base_text(i) != text or recipe(i, axes, level, revision=tr.get("revision", "v2")) != tr:
        raise ValueError("changed base or intervention")
    if item["template"] != ORIGINAL_40_CASES[i] or CASES[item["template"]] != (
        item["suite"],
        item["task_id"],
        i,
    ):
        raise ValueError("mismatched development template identity")
    old = parse_bddl_text(text)
    changes = {}
    if "Task" in axes:
        language, targets, goals = tr["task_replacement"]
        text = transform_replace_language(text, language)
        text = transform_replace_section(
            text, ":obj_of_interest", "(:obj_of_interest\n    " + "\n    ".join(targets) + "\n  )"
        )
        goal = " ".join("(" + p[0].capitalize() + " " + " ".join(p[1:]) + ")" for p in goals)
        text = transform_replace_section(text, ":goal", "(:goal\n    (And " + goal + ")\n  )")
        changes["task_change"] = goals
        if "required_order" in tr:
            changes["required_order"] = tr["required_order"]
    if "Position" in axes:
        dx, dy = [v * 0.001 for v in tr["shift_mm"]]
        text = transform_shift_region(text, tr["region"], dx, dy)
        changes["shift"] = dict(
            region=tr["region"],
            dx_m=dx,
            dy_m=dy,
            instance=tr["shift_instance"],
            role=tr["shift_role"],
        )
    if "Object" in axes:
        changes.update(scale_object=tr["instance"], scale_xyz=[tr["scale"]] * 3)
        if "scale_body" in tr:
            changes.update(scale_body=tr["scale_body"], scale_joint=tr["scale_joint"])
    if "Semantic" in axes:
        if tr["paraphrase"].lower() == extract_language_from_bddl_text(text).lower():
            raise ValueError("empty paraphrase")
        text = transform_replace_language(text, tr["paraphrase"])
        changes["paraphrase"] = tr["paraphrase"]
    if "Environment" in axes:
        changes["camera_dx_m"] = tr["camera_dx_mm"] * 0.001
    after = parse_bddl_text(text)
    if (
        after.init_predicates != old.init_predicates
        or after.fixtures != old.fixtures
        or after.objects != old.objects
        or (set(after.goal_predicates) != set(old.goal_predicates) or "required_order" in changes)
        != ("Task" in axes)
    ):
        raise ValueError("incorrect scene or task change")
    if "akita_black_bowl_2" in old.objects:
        changes["reference_item"] = next(
            g[1] for g in after.goal_predicates if g[1].startswith("akita_black_bowl_")
        )
    return text, changes


def _normalize_declaration(decl):
    # The original curated and generated upper-drawer declarations name the
    # same protected stage differently. Compare the actual predicate and window.
    result = {k: v for k, v in decl.items() if k not in {"scope", "roles", "protect"}}
    protect = {}
    for name, spec in decl["protect"].items():
        key, value = name, dict(spec)
        if key.startswith("opened_"):
            key = "opened_" + value["predicate"][1]
            value["stage"] = dict(value["stage"], dag_stage=key, dag_relation=key)
        protect[key] = value
    return dict(result, protect=protect)


def ordered_obligations(decl, order):
    """Bind the ordered placements to independently established release and support."""
    expected = [g for g in decl["native_goal"] if g[0] in {"on", "in"}]
    if (
        len(order) != 2
        or expected != order
        or len({g[1] for g in order}) != 2
        or decl["window_ticks"] != 10
    ):
        raise ValueError("inconsistent ordered placements")
    names = []
    for pred in order:
        matches = [k for k, v in decl["protect"].items() if v.get("predicate") == pred]
        if len(matches) != 1:
            raise ValueError("missing or duplicate placement protection")
        stage = decl["protect"][matches[0]].get("stage", {})
        if (
            not matches[0].startswith("placed_")
            or stage.get("released") != pred[1]
            or stage.get("supported") is not True
            or pred[1] not in decl["released"]
            or sum(s["item"] == pred[1] for s in decl["support"]) != 1
        ):
            raise ValueError("missing ordered placement support or release")
        names.append(matches[0])
    return dict(
        native_goal=decl["native_goal"],
        window=10,
        release=decl["released"],
        count=2,
        independent_support=True,
        order=names,
        required_order=order,
    )


def spec(item, raw, staging, *, tag):
    """Create a v2 BDDL/metadata/declaration bundle under a fresh name."""
    text, changes = transform(raw, item)
    identifier = tag + "_" + item["key"]
    if not re.fullmatch(r"[A-Za-z0-9_-]+", identifier):
        raise ValueError("invalid variant identifier")
    scope = "dev-variant:" + identifier
    rel = Path("scenes") / (identifier + ".bddl")
    path = Path(staging) / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        f.write(text)
    report = generate_declaration_from_bddl(scope, path)
    if report.status != "generated_verified" or report.review_flags:
        raise ValueError((identifier, report.review_flags))
    decl = report.declaration
    original = common_declaration(f"libero-pro:{item['suite']}:{item['task_id']}")
    if "required_order" in changes:
        changes["design_obligations"] = ordered_obligations(decl, changes["required_order"])
    if (
        _normalize_declaration(original) != _normalize_declaration(decl)
        or "required_order" in changes
    ) != ("Task" in item["axes"]):
        raise ValueError("unregistered obligation change")
    if "Task" not in item["axes"]:
        decl = dict(original, scope=scope)
    meta = dict(
        variant_id=identifier,
        template=item["template"],
        axes=item["axes"],
        condition=item["group"],
        transforms=item["axes"],
        variant_params_version=2,
        bddl_relpath=str(rel),
        bddl_sha256=_sha256_text(text),
        declaration_scope=scope,
        declaration_sha256=_sha256_json(decl),
        instruction=extract_language_from_bddl_text(text),
        **changes,
    )
    if "seed" in item:
        meta["seed"] = item["seed"]
    meta["variant_params_sha256"] = compute_variant_params_digest(meta)
    return meta, decl
