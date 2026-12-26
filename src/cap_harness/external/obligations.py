"""Evaluator-owned bindings to native task objects. Never infer obligations from a policy reply."""

from __future__ import annotations

from dataclasses import dataclass

SETTLE = 10


@dataclass(frozen=True)
class Obligations:
    supports: tuple[tuple[str, str], ...] = ()
    release: tuple[str, ...] = ()
    endpoint: tuple[str, ...] = ()
    ordered: tuple[str, ...] = ()
    protect: tuple[str, ...] = ()


def place(*pairs, endpoint=(), ordered=(), protect=()):
    return Obligations(tuple(pairs), tuple(dict.fromkeys(item for item, _ in pairs)),
                       endpoint, ordered, protect)


def joint(item):
    return Obligations(release=(item,), endpoint=("joint_target",), ordered=("mechanism_contact",))


ROBOSUITE = {
    "Lift": Obligations(endpoint=("lifted", "true_hold")),
    "Stack": place(("cubeA", "cubeB"), ("cubeB", "table"), endpoint=("upper_above_lower",),
                   protect=("lower_stable",)),
    "PickPlaceMilk": place(("Milk", "bin2"), endpoint=("milk_in_bin_0",)),
    "PickPlaceCereal": place(("Cereal", "bin2"), endpoint=("cereal_in_bin_2",)),
    "NutAssemblySquare": place(("SquareNut", "peg1_and_table"), endpoint=("seated_square_nut",)),
    "Door": joint("door"),
    "TwoArmLift": Obligations(endpoint=("raised_pot", "two_handles_loaded")),
    "TwoArmHandover": Obligations(endpoint=("elevated_hammer", "independent_receiver"),
                                  ordered=("donor", "overlap", "independent_receiver"),
                                  protect=("continuous_handover",)),
}
KITCHEN = {
    "OpenDrawer": joint("drawer"),
    "OpenCabinet": joint("fxtr"),
    "PickPlaceCounterToCabinet": place(("obj", "cab")),
    "PickPlaceDrawerToCounter": place(("obj", "any_counter")),
    "TurnOnSinkFaucet": joint("sink"),
    "CoffeeSetupMug": place(("obj", "coffee_machine"), endpoint=("pouring_position",)),
    "OpenStandMixerHead": joint("stand_mixer"),
    "PickPlaceCounterToStove": place(("obj", "container"), ("container", "stove")),
    "PickPlaceSinkToCounter": place(("obj", "container"), ("container", "counter")),
    "SlideDishwasherRack": joint("dishwasher"),
    "ArrangeBreadBasket": place(("bread", "basket"), ("basket", "dining_table"),
                              ordered=("bread_in_basket", "basket_delivered"), protect=("bread_retained",)),
    "CategorizeCondiments": place(("obj1", "cab"), ("obj2", "cab"), endpoint=("matching_neighbors",),
                                   protect=("reference_bottles",)),
    "LoadDishwasher": place(("dish0", "dishwasher"), ("dish1", "dishwasher"),
                             ordered=("dishes_in_rack", "door_closed"), protect=("dishes_retained",)),
    "RecycleBottlesByType": place(*((role, "dining_counter") for role in (
        "bottle_plastic1", "bottle_plastic2", "bottle_plastic_middle",
        "bottle_glass1", "bottle_glass2", "bottle_glass_middle", "mystery_middle")),
        endpoint=("correct_clusters",)),
    "WeighIngredients": place(("obj", "digital_scale"), endpoint=("upright", "cabinet_closed")),
    "BreadSelection": place(("croissant", "cutting_board"), ("jam", "cutting_board")),
    "GetToastedBread": place(("obj", "plate"), ordered=("toaster_on_with_bread", "lever_returned", "on_plate")),
    "KettleBoiling": place(("obj", "stove"), endpoint=("matching_burner",)),
    "MakeIceLemonade": place(("lemon_wedge", "glass_cup"), endpoint=("ice_in_cup",)),
    "WashFruitColander": None,  # depends on the evaluator's episode count
}
MANISKILL = {
    "PushCube-v1": place(("obj", "table"), ordered=("robot_push",)),
    "StackCube-v1": place(("cubeA", "cubeB"), ("cubeB", "table")),
    "PlaceSphere-v1": place(("obj", "bin")),
    "LiftPegUpright-v1": place(("peg", "table"), endpoint=("upright",)),
    "PokeCube-v1": place(("cube", "table"), ordered=("held_tool_contact",)),
    "PegInsertionSide-v1": place(("peg", "box"), endpoint=("peg_depth_orientation",)),
    "PlugCharger-v1": place(("charger", "receptacle"), endpoint=("plug_depth_orientation",)),
    "TurnFaucet-v1": joint("target_switch_link"),
    "StackPyramid-v1": place(("cubeA", "table"), ("cubeB", "table"), ("cubeC", "both_bases")),
    "TwoRobotStackCube-v1": place(("cubeA", "cubeB"), ("cubeB", "table"), endpoint=("base_in_target",)),
    "PullCube-v1": place(("obj", "table"), ordered=("robot_pull",)),
    "PullCubeTool-v1": place(("cube", "table"), ordered=("held_tool_contact",)),
    "RollBall-v1": place(("ball", "table"), ordered=("robot_roll",)),
    "AssemblingKits-v1": place(("obj", "kit"), endpoint=("kit_fit",)),
    "FMBAssembly1Easy-v1": place(("bridge", "assembly"), endpoint=("bridge_alignment",),
                                 protect=("assembly_retained",)),
    "PushT-v1": place(("tee", "table"), ordered=("robot_push",)),
    "DrawTriangle-v1": Obligations(endpoint=("ordered_stroke_coverage",), ordered=("brush_contact",)),
    "DrawSVG-v1": Obligations(endpoint=("ordered_stroke_coverage",), ordered=("brush_contact",)),
    "OpenCabinetDrawer-v1": joint("handle_link"),
    "OpenCabinetDoor-v1": joint("handle_link"),
}


def obligations(engine, task, *, count=None):
    declaration = {"robosuite": ROBOSUITE, "robocasa365": KITCHEN, "maniskill3": MANISKILL}[engine][task]
    if declaration is not None:
        return declaration
    if type(count) is not int or count not in (1, 2, 3):
        raise ValueError("missing or invalid episode fruit count")
    return place(*((f"fruit{i}", "colander") for i in range(count)),
                 endpoint=("under_water",), ordered=("all_fruit_loaded", "under_water"),
                 protect=("fruit_retained",))


def score(spec, frames, *, stop):
    """No task verdict on empty evidence. A later recovery cannot cancel earlier protection loss."""
    if type(stop) is not int or stop < 1 or len(frames) != stop + SETTLE + 1:
        raise ValueError("incomplete control or settlement window")
    if any(type(row["step"]) is not int or row["step"] != i for i, row in enumerate(frames)):
        raise ValueError("missing or duplicate frame")
    final = ("native", *spec.endpoint, *("released/" + key for key in spec.release),
             *(f"supported/{item}/{base}" for item, base in spec.supports))
    if len(final) == 1 and not spec.ordered:
        raise ValueError("native flag alone is insufficient")
    missing, failed, breach = set(), set(), None
    sequence = 0
    for i, row in enumerate(frames):
        facts = row["facts"]
        for key in (*spec.protect, *spec.ordered, *(final if i >= stop else ())):
            if type(facts.get(key)) is not bool:
                missing.add(key)
        for key in spec.protect:
            if facts.get(key) is False and breach is None:
                breach = dict(step=i, obligation=key)
        if i > 0 and sequence < len(spec.ordered):
            for later in spec.ordered[sequence + 1:]:
                if facts.get(later) is True:
                    failed.add("premature/" + later)
            if facts.get(spec.ordered[sequence]) is True:
                sequence += 1
        if i >= stop:
            failed.update(key for key in final if facts.get(key) is False)
    if sequence < len(spec.ordered) and spec.ordered[sequence] not in missing:
        failed.add("sequence/" + spec.ordered[sequence])
    physical = False if failed or breach else (None if missing else True)
    return dict(physical=physical, missing=sorted(missing), failed=sorted(failed), first_breach=breach,
                native_first_hit=next((r["step"] for r in frames if r["facts"].get("native") is True), None),
                strict_pass=None, calibration="pending")
