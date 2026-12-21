"""Stage 5A-A1 tests: independent 40-instruction audit, counterexamples, equivalences, and transfer.

The INDEPENDENT_ANNOTATIONS table below is strictly a test oracle derived from
public language strings alone. It is never imported by any policy, compiler, or solver.
"""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import pytest

from cap_harness.vericap.programs.capabilities import (
    capability_from_arm_spec,
    libero_panda_capability,
)
from cap_harness.vericap.programs.program import InvalidProgram
from cap_harness.vericap.programs.relations import LIBERO_ARM, compile_plan, reference
from cap_harness.vericap.programs.semantics import (
    extract_obligations,
    rule_baseline_v5,
    verify_program,
)

HERE = Path(__file__).resolve().parents[1]
TASKS = json.loads((HERE / "results/libero40/tasks.json").read_text(encoding="utf-8"))

# Independently annotated expected semantic obligations from the 40 public language strings.
# Format per index: (expected_goal_keys_set, ordered, maintained_goal_keys_set)
INDEPENDENT_ANNOTATIONS: dict[int, tuple[set[str], bool, set[str]]] = {
    0: ({"place:on(white_mug,left_plate)", "place:on(yellow_white_mug,right_plate)"}, False, set()),
    1: ({"place:on(white_mug,plate)", "place:right_of(chocolate_pudding,plate)"}, False, set()),
    2: ({"place:in(yellow_white_mug,microwave)", "close(microwave)"}, False, set()),
    3: ({"turn_on(stove)", "place:on(moka_pot,stove)"}, False, {"turn_on(stove)"}),
    4: ({"place:in(alphabet_soup,basket)", "place:in(cream_cheese,basket)"}, False, set()),
    5: ({"place:in(alphabet_soup,basket)", "place:in(tomato_sauce,basket)"}, False, set()),
    6: ({"place:on(moka_pot#1,stove)", "place:on(moka_pot#2,stove)"}, False, set()),
    7: ({"place:in(cream_cheese,basket)", "place:in(butter,basket)"}, False, set()),
    8: ({"place:in(bowl,bottom_drawer)", "close(bottom_drawer)"}, False, set()),
    9: ({"place:in(book,back_compartment)"}, False, set()),
    10: ({"place:on(bowl,plate)"}, False, set()),
    11: ({"place:on(wine_bottle,wine_rack)"}, False, set()),
    12: ({"open(top_drawer)", "place:in(bowl,top_drawer)"}, False, {"open(top_drawer)"}),
    13: ({"place:on(cream_cheese,bowl)"}, False, set()),
    14: ({"place:on(wine_bottle,cabinet_top)"}, False, set()),
    15: ({"push(plate,stove_front)"}, False, set()),
    16: ({"turn_on(stove)"}, False, set()),
    17: ({"place:on(bowl,stove)"}, False, set()),
    18: ({"place:on(bowl,cabinet_top)"}, False, set()),
    19: ({"open(middle_drawer)"}, False, set()),
    20: ({"place:in(orange_juice,basket)"}, False, set()),
    21: ({"place:in(ketchup,basket)"}, False, set()),
    22: ({"place:in(cream_cheese,basket)"}, False, set()),
    23: ({"place:in(bbq_sauce,basket)"}, False, set()),
    24: ({"place:in(alphabet_soup,basket)"}, False, set()),
    25: ({"place:in(milk,basket)"}, False, set()),
    26: ({"place:in(salad_dressing,basket)"}, False, set()),
    27: ({"place:in(butter,basket)"}, False, set()),
    28: ({"place:in(tomato_sauce,basket)"}, False, set()),
    29: ({"place:in(chocolate_pudding,basket)"}, False, set()),
    30: ({"place:on(bowl@next_to(cookies_box),plate)"}, False, set()),
    31: ({"place:on(bowl@in(top_drawer),plate)"}, False, set()),
    32: ({"place:on(bowl@on(ramekin),plate)"}, False, set()),
    33: ({"place:on(bowl@on(stove),plate)"}, False, set()),
    34: ({"place:on(bowl@between(plate,ramekin),plate)"}, False, set()),
    35: ({"place:on(bowl@on(cookies_box),plate)"}, False, set()),
    36: ({"place:on(bowl@next_to(plate),plate)"}, False, set()),
    37: ({"place:on(bowl@next_to(ramekin),plate)"}, False, set()),
    38: ({"place:on(bowl@from(table_center),plate)"}, False, set()),
    39: ({"place:on(bowl@on(cabinet_top),plate)"}, False, set()),
}


def test_reproduce_legacy_baseline_known_defects():
    """Confirm legacy reference() still reproduces the documented Stage 5 entry defects."""
    # Task 3 dropped moka pot
    p3 = compile_plan(reference(TASKS[3]["language"]), TASKS[3]["language"])
    assert [g.key for g in p3.goals] == ["rotate(stove,on)"]
    # Task 18 merged cabinet_top into top_drawer
    p18 = compile_plan(reference(TASKS[18]["language"]), TASKS[18]["language"])
    assert [g.key for g in p18.goals] == ["place(bowl,top_drawer)"]
    # Task 34/36/38 lost initial spatial referents
    for idx in (34, 36, 38):
        p = compile_plan(reference(TASKS[idx]["language"]), TASKS[idx]["language"])
        assert [g.key for g in p.goals] == ["place(bowl,plate)"]
    # Task 0, 1, 4, 7, 13 rejected outright
    for idx in (0, 1, 4, 7, 13):
        with pytest.raises(InvalidProgram):
            compile_plan(reference(TASKS[idx]["language"]), TASKS[idx]["language"])


@pytest.mark.parametrize("index", list(range(40)))
def test_all_40_instructions_match_independent_annotations(index):
    text = TASKS[index]["language"]
    expected_keys, expected_ordered, expected_maintained = INDEPENDENT_ANNOTATIONS[index]
    ob = extract_obligations(text)
    assert ob.status == "ok", f"index {index} failed: {ob.reason}"
    assert {g.key for g in ob.goals} == expected_keys
    assert ob.ordered is expected_ordered
    assert {g.key for g in ob.goals if g.lifetime == "maintain"} == expected_maintained

    # Stage 5 rule baseline compiles cleanly and passes independent verification
    code = rule_baseline_v5(text)
    ver = verify_program(code, text)
    assert ver.permission_ok and ver.coverage_ok and ver.ok_to_execute
    assert ver.plan is not None
    assert {g.key for g in ver.plan.goals} == expected_keys


def test_counterexample_3_vs_16_stove_and_moka_pot():
    t3 = TASKS[3]["language"]
    t16 = TASKS[16]["language"]

    # Correct & equivalent forms for 3
    for good in (
        'turn_on("stove")\nplace("moka_pot", "stove")',
        'activate("stove")\nput_on("moka_pot", "stove")',
        'place("moka_pot", "stove")\nturn_on("stove")',  # unconstrained order permitted
    ):
        v = verify_program(good, t3)
        assert v.ok_to_execute, f"rejected valid equivalent for 3: {v.summary_error()}"

    # Error: task 3 missing moka pot
    v_miss = verify_program('turn_on("stove")', t3)
    assert v_miss.permission_ok and not v_miss.coverage_ok
    assert any("moka_pot" in m for m in v_miss.missing_goals)

    # Correct & equivalent forms for 16
    for good in ('turn_on("stove")', 'activate("stove")'):
        assert verify_program(good, t16).ok_to_execute

    # Error: task 16 adding unrequested moka pot
    v_extra = verify_program('turn_on("stove")\nplace("moka_pot", "stove")', t16)
    assert v_extra.permission_ok and not v_extra.coverage_ok
    assert any("moka_pot" in m for m in v_extra.extra_goals)


def test_counterexample_18_vs_12_cabinet_top_vs_top_drawer():
    t18 = TASKS[18]["language"]
    t12 = TASKS[12]["language"]

    # Correct & equivalent for 18 (cabinet_top surface)
    for good in (
        'place("bowl", "cabinet_top")',
        'put_on("bowl", "cabinet_top")',
        'place("bowl", "top_of_drawer", relation="on")',
    ):
        assert verify_program(good, t18).ok_to_execute

    # Errors for 18: putting inside top_drawer or opening top_drawer
    v_drawer = verify_program('place("bowl", "top_drawer")', t18)
    assert not v_drawer.coverage_ok and v_drawer.relation_mismatches
    v_open = verify_program('open_drawer("top_drawer")\nplace("bowl", "top_drawer")', t18)
    assert not v_open.coverage_ok

    # Correct & equivalent for 12 (open + in top_drawer, including conditional park)
    for good in (
        'open_drawer("top_drawer")\nplace("bowl", "top_drawer")',
        'clearance("base", "4")\nopen("top_drawer")\nput_in("bowl", "top_drawer")',
        'if not clear("drawer_corridor", "bowl"):\n    park("bowl")\nopen_drawer("top_drawer")\nplace("bowl", "top_drawer")',
    ):
        v = verify_program(good, t12)
        assert v.ok_to_execute, v.summary_error()

    # Errors for 12: missing open, wrong order, or merging into cabinet_top
    assert not verify_program('place("bowl", "top_drawer")', t12).coverage_ok
    assert not verify_program('place("bowl", "top_drawer")\nopen_drawer("top_drawer")', t12).coverage_ok
    assert not verify_program('open_drawer("top_drawer")\nplace("bowl", "cabinet_top")', t12).coverage_ok


def test_counterexamples_34_36_38_spatial_referents():
    t34 = TASKS[34]["language"]
    t36 = TASKS[36]["language"]
    t38 = TASKS[38]["language"]

    # Equivalent ways to express spatial referent on 34 (including swapped anchor order in between)
    for good in (
        'b = select("bowl", "between", "plate", "ramekin")\nplace(b, "plate")',
        'b = select("bowl", "between", "ramekin", "plate")\nput_on(b, "plate")',
        'place("bowl", "plate", source="between(plate,ramekin)")',
        'place("bowl@between(ramekin,plate)", "plate")',
    ):
        v = verify_program(good, t34)
        assert v.ok_to_execute, v.summary_error()

    # Equivalent ways for 36 and 38
    assert verify_program('b = select("bowl", "beside", "plate")\nplace(b, "plate")', t36).ok_to_execute
    assert verify_program('place("bowl", "plate", source="next_to(plate)")', t36).ok_to_execute
    assert verify_program('b = select("bowl", "from", "table_center")\nplace(b, "plate")', t38).ok_to_execute

    # Errors: dropping spatial referent OR selecting wrong spatial referent
    for text in (t34, t36, t38):
        v_drop = verify_program('place("bowl", "plate")', text)
        assert not v_drop.coverage_ok and v_drop.referent_mismatches

    v_wrong = verify_program('b = select("bowl", "next_to", "ramekin")\nplace(b, "plate")', t36)
    assert not v_wrong.coverage_ok and v_wrong.referent_mismatches


def test_counterexamples_0_and_1_multi_object_and_relations():
    t0 = TASKS[0]["language"]
    t1 = TASKS[1]["language"]

    # Task 0: correct & equivalent (reordered)
    for good in (
        'place("white_mug", "left_plate")\nplace("yellow_white_mug", "right_plate")',
        'put_on("yellow_white_mug", "right_plate")\nput_on("white_mug", "left_plate")',
    ):
        assert verify_program(good, t0).ok_to_execute

    # Task 0 errors: swapped plates, omitted second mug, merged plate
    assert not verify_program(
        'place("white_mug", "right_plate")\nplace("yellow_white_mug", "left_plate")', t0
    ).coverage_ok
    assert not verify_program('place("white_mug", "left_plate")', t0).coverage_ok
    assert not verify_program(
        'place("white_mug", "plate")\nplace("yellow_white_mug", "plate")', t0
    ).coverage_ok

    # Task 1: correct & equivalent
    for good in (
        'place("white_mug", "plate")\nplace("chocolate_pudding", "plate", relation="right_of")',
        'prefer_order("chocolate_pudding", "white_mug")\nplace_right_of("chocolate_pudding", "plate")\nput_on("white_mug", "plate")',
    ):
        assert verify_program(good, t1).ok_to_execute

    # Task 1 errors: putting pudding ON plate instead of right_of plate, or dropping second item
    v_on = verify_program('place("white_mug", "plate")\nplace("chocolate_pudding", "plate")', t1)
    assert not v_on.coverage_ok and v_on.relation_mismatches
    assert not verify_program('place("white_mug", "plate")', t1).coverage_ok


def test_counterexamples_4_7_13_mixed_packages_and_bowl_receiver():
    t4 = TASKS[4]["language"]
    t7 = TASKS[7]["language"]
    t13 = TASKS[13]["language"]

    # 4: can + box (either order)
    assert verify_program('place("cream_cheese", "basket")\nplace("alphabet_soup", "basket")', t4).ok_to_execute
    assert not verify_program('place("alphabet_soup", "basket")', t4).coverage_ok

    # 7: two boxes
    assert verify_program('put_in("butter", "basket")\nput_in("cream_cheese", "basket")', t7).ok_to_execute
    assert not verify_program('put_in("cream_cheese", "basket")', t7).coverage_ok

    # 13: box on/in bowl (both 'on' and 'in' equivalent for bowl receiver)
    assert verify_program('place("cream_cheese", "bowl", relation="on")', t13).ok_to_execute
    assert verify_program('put_in("cream_cheese", "bowl")', t13).ok_to_execute
    assert not verify_program('place("cream_cheese", "basket")', t13).coverage_ok


def test_separate_understood_but_missing_skill_from_program_errors():
    # Understood goal, NO registered skill for book onto plate
    text = "put the book on the plate"
    v = verify_program('place("book", "plate")', text)
    assert v.permission_ok and v.coverage_ok and v.goal_understood
    assert v.skill_status == "missing_skill"
    assert not v.ok_to_execute
    assert v.plan is not None and [g.key for g in v.plan.goals] == ["place:on(book,plate)"]
    assert v.missing_skills

    # Understood goal, NO gripper on fixed-tool arm
    fixed_arm = replace(LIBERO_ARM, gripper_indices=())
    fixed_cap = capability_from_arm_spec(fixed_arm, path_planner=libero_panda_capability().path_planner)
    v_cap = verify_program('place("bowl", "plate")', "put the bowl on the plate", capability=fixed_cap)
    assert v_cap.permission_ok and v_cap.coverage_ok and v_cap.goal_understood
    assert v_cap.skill_status == "missing_skill"
    assert any("gripper" in m for m in v_cap.missing_skills)


def test_permission_and_safety_rejections():
    text = "put the bowl on the plate"
    for bad in (
        "import os\nplace('bowl', 'plate')",
        "eval('place(\"bowl\",\"plate\")')",
        "reset()\nplace('bowl', 'plate')",
        "for i in range(2):\n    place('bowl', 'plate')",
        'clearance("world", "3")\nplace("bowl", "plate")',
        'clearance("base", "99")\nplace("bowl", "plate")',
        "place(unknown_var, 'plate')",
        'if os.path.exists("x"):\n    park("bowl")\nplace("bowl", "plate")',
    ):
        v = verify_program(bad, text)
        assert not v.permission_ok and not v.ok_to_execute


def test_unseen_phrasings_and_novel_role_combinations_transfer():
    # Unseen phrasings not copied from the 40 instructions
    cases = [
        (
            "place the ceramic cup onto the dish on the left",
            'place("white_mug", "left_plate")',
            "supported",
        ),
        (
            "move the butter onto the plate",
            'put_on("butter", "plate")',
            "supported",
        ),
        (
            "put the soup can on the plate",
            'place("alphabet_soup", "plate")',
            "supported",
        ),
        (
            "put both the milk carton and the ketchup bottle into the basket",
            'place("milk", "basket")\nplace("ketchup", "basket")',
            "supported",
        ),
        (
            "open the middle drawer and place the bowl inside",
            'open_drawer("middle_drawer")\nplace("bowl", "middle_drawer")',
            "supported",
        ),
        (
            "put the bowl on top of the cabinet",
            'put_on("bowl", "cabinet_top")',
            "supported",
        ),
        (
            "place the tomato sauce in the bowl",
            'put_in("tomato_sauce", "bowl")',
            "supported",
        ),
        (
            "put the bowl on the plate then place the cream cheese in the basket",
            'place("bowl", "plate")\nplace("cream_cheese", "basket")',
            "supported",
        ),
        (
            "put the mug into the basket",
            'place("mug", "basket")',
            "missing_skill",
        ),
    ]
    for phrasing, code, expected_status in cases:
        v = verify_program(code, phrasing)
        assert v.permission_ok and v.coverage_ok and v.goal_understood, (
            f"failed {phrasing!r}: {v.summary_error()}"
        )
        assert v.skill_status == expected_status

    # Explicit order enforced on "then"
    seq = "put the bowl on the plate then place the cream cheese in the basket"
    v_rev = verify_program('place("cream_cheese", "basket")\nplace("bowl", "plate")', seq)
    assert not v_rev.coverage_ok and v_rev.order_errors

    # Negation rejected cleanly
    neg = "do not put the bowl on the plate"
    assert verify_program('unsupported("negation")', neg).coverage_ok
    assert not verify_program('place("bowl", "plate")', neg).coverage_ok


def test_stage5_round1_audit_counterexamples_fixed():
    """Reproduce and verify fixes for all 6 independent-audit A1 counterexamples."""
    # 1. Task 0 omitting second 'put' (verb gapping)
    ce1 = "put the white mug on the left plate and the yellow and white mug on the right plate"
    v_full = verify_program(
        'place("white_mug", "left_plate")\nplace("yellow_white_mug", "right_plate")', ce1
    )
    assert v_full.ok_to_execute
    assert verify_program(
        'put_on("yellow_white_mug", "right_plate")\nput_on("white_mug", "left_plate")', ce1
    ).ok_to_execute
    # Reject white-only, swapped plates, or omitted second mug
    assert not verify_program('place("white_mug", "right_plate")', ce1).coverage_ok
    assert not verify_program('place("white_mug", "left_plate")', ce1).coverage_ok
    assert not verify_program(
        'place("white_mug", "right_plate")\nplace("yellow_white_mug", "left_plate")', ce1
    ).coverage_ok

    # 2. Coordinated open top drawer and bottom drawer
    ce2 = "open the top drawer and the bottom drawer"
    assert verify_program('open_drawer("top_drawer")\nopen_drawer("bottom_drawer")', ce2).ok_to_execute
    assert verify_program('open("bottom_drawer")\nopen("top_drawer")', ce2).ok_to_execute
    v_ce2_drop = verify_program('open_drawer("top_drawer")', ce2)
    assert not v_ce2_drop.coverage_ok and v_ce2_drop.error_category == "understanding_error"

    # 3. Known + unknown object in coordinated list (must NOT silently drop apple!)
    ce3 = "put the cream cheese and the apple in the basket"
    v_ce3_drop = verify_program('place("cream_cheese", "basket")', ce3)
    assert not v_ce3_drop.coverage_ok
    assert any("apple" in m for m in v_ce3_drop.missing_goals)
    v_ce3_full = verify_program('place("cream_cheese", "basket")\nplace("apple", "basket")', ce3)
    assert v_ce3_full.permission_ok and v_ce3_full.coverage_ok and v_ce3_full.goal_understood
    assert v_ce3_full.skill_status == "missing_skill"
    assert v_ce3_full.error_category == "unresolvable_binding"
    assert "apple" in v_ce3_full.ungrounded_roles
    assert not v_ce3_full.ok_to_execute

    # 4. Quantity = 3 black bowls (must retain all 3 and flag skill limit, never shrink to 1!)
    ce4 = "put three black bowls on the plate"
    assert not verify_program('place("bowl", "plate")', ce4).coverage_ok
    assert not verify_program('place("bowl#1", "plate")\nplace("bowl#2", "plate")', ce4).coverage_ok
    v_ce4_full = verify_program(
        'place("bowl#1", "plate")\nplace("bowl#2", "plate")\nplace("bowl#3", "plate")', ce4
    )
    assert v_ce4_full.permission_ok and v_ce4_full.coverage_ok and v_ce4_full.goal_understood
    assert v_ce4_full.skill_status == "missing_skill"
    assert v_ce4_full.error_category == "missing_capability"
    assert not v_ce4_full.ok_to_execute

    # 5. Trailing pick after placement (must NOT drop pick up the book!)
    ce5 = "put the black bowl on the plate then pick up the book"
    assert not verify_program('place("bowl", "plate")', ce5).coverage_ok
    v_ce5_full = verify_program('place("bowl", "plate")\npick("book")', ce5)
    assert v_ce5_full.permission_ok and v_ce5_full.coverage_ok and v_ce5_full.goal_understood
    assert v_ce5_full.skill_status == "missing_skill"
    assert v_ce5_full.error_category == "missing_capability"
    assert not verify_program('pick("book")\nplace("bowl", "plate")', ce5).coverage_ok

    # 6. Temporary open -> place inside -> final close (distinguished from Task 12 maintain & Task 8 close)
    ce6 = "open the top drawer then put the bowl inside and close it"
    ob6 = extract_obligations(ce6)
    assert ob6.status == "ok" and ob6.ordered is True
    lifetimes = {g.key: g.lifetime for g in ob6.goals}
    assert lifetimes == {
        "open(top_drawer)": "temporary",
        "place:in(bowl,top_drawer)": "final",
        "close(top_drawer)": "final",
    }
    assert verify_program(
        'open_drawer("top_drawer")\nput_in("bowl", "top_drawer")\nclose_drawer("top_drawer")', ce6
    ).ok_to_execute
    assert not verify_program('open_drawer("top_drawer")\nput_in("bowl", "top_drawer")', ce6).coverage_ok
    # Explicit keep-open + close remains a rejected contradiction
    ob_conflict = extract_obligations("keep the top drawer open and close it")
    assert ob_conflict.status == "unsupported_scope"


def test_heldout_unseen_paraphrases_and_conflict_diagnostics():
    """Held-out unseen paraphrases & novel role combinations kept separate from the 40 + 6 dev items."""
    heldout_cases = [
        # (instruction, valid_code, equivalent_code, bad_code, expected_skill_status)
        (
            "place the butter onto the plate and the cream cheese into the basket",
            'place("butter", "plate")\nplace("cream_cheese", "basket")',
            'put_in("cream_cheese", "basket")\nput_on("butter", "plate")',
            'place("butter", "plate")',
            "supported",
        ),
        (
            "open the top drawer, put the bowl inside, and shut it",
            'open_drawer("top_drawer")\nput_in("bowl", "top_drawer")\nclose_drawer("top_drawer")',
            'open("top_drawer")\nplace("bowl", "top_drawer", relation="in")\nclose("top_drawer")',
            'close_drawer("top_drawer")\nput_in("bowl", "top_drawer")',
            "supported",
        ),
        (
            "move the moka pot onto the plate",
            'place("moka_pot", "plate")',
            'put_on("moka_pot", "plate")',
            'place("moka_pot", "stove")',
            "supported",
        ),
        (
            "put the red mug on the stove",
            'place("red_mug", "stove")',
            'put_on("red_mug", "stove")',
            'place("white_mug", "stove")',
            "supported",
        ),
        (
            "close the top drawer and the bottom drawer",
            'close_drawer("top_drawer")\nclose_drawer("bottom_drawer")',
            'close("bottom_drawer")\nclose("top_drawer")',
            'close_drawer("top_drawer")',
            "supported",
        ),
        (
            "put the bowl on the left plate",
            'place("bowl", "left_plate")',
            'put_on("bowl", "left_plate")',
            'place("bowl", "right_plate")',
            "supported",
        ),
        (
            "move the banana onto the left plate",
            'place("banana", "left_plate")',
            'put_on("banana", "left_plate")',
            'place("bowl", "left_plate")',
            "missing_skill",
        ),
        (
            "pick up the wine bottle from the stove and place it on the plate",
            'place("wine_bottle", "plate", source="from(stove)")',
            'b = select("wine_bottle", "from", "stove")\nput_on(b, "plate")',
            'place("wine_bottle", "plate")',
            "supported",
        ),
    ]
    for instr, good, equiv, bad, expected_status in heldout_cases:
        v1 = verify_program(good, instr)
        v2 = verify_program(equiv, instr)
        v_bad = verify_program(bad, instr)
        assert v1.permission_ok and v1.coverage_ok and v1.skill_status == expected_status, (
            f"good failed on {instr!r}: {v1.summary_error()}"
        )
        assert v2.permission_ok and v2.coverage_ok and v2.skill_status == expected_status, (
            f"equiv failed on {instr!r}: {v2.summary_error()}"
        )
        assert not v_bad.coverage_ok
        assert v_bad.conflict_report is not None and v_bad.conflict_report["clause_spans"]


def test_stage5_round2_audit_counterexamples_and_disagreement_resolution():
    """Verify all Stage 5 Round 2 independent-review A1 counterexamples and model-rule reconciliation."""
    # 1. Temporal 'before closing' binds both actions, enforces order, and rejects dropping close
    ce_before = "put the bowl on the plate before closing the top drawer"
    ob_b = extract_obligations(ce_before)
    assert ob_b.status == "ok" and ob_b.ordered is True
    assert [g.key for g in ob_b.goals] == ["place:on(bowl,plate)", "close(top_drawer)"]
    assert ("place:on(bowl,plate)", "close(top_drawer)") in ob_b.causal_edges
    assert verify_program('place("bowl", "plate")\nclose_drawer("top_drawer")', ce_before).ok_to_execute
    assert not verify_program('place("bowl", "plate")', ce_before).coverage_ok
    assert not verify_program('close_drawer("top_drawer")\nplace("bowl", "plate")', ce_before).coverage_ok

    # Leading temporal 'before closing X, do Y' reverses execution order properly
    ce_lead = "before closing the top drawer, put the bowl on the plate"
    assert verify_program('place("bowl", "plate")\nclose_drawer("top_drawer")', ce_lead).ok_to_execute
    assert not verify_program('close_drawer("top_drawer")\nplace("bowl", "plate")', ce_lead).coverage_ok

    # 2. Separable 'switch ... on' + 'set ... on it'
    ce_switch = "switch the stove on and set the moka pot on it"
    assert verify_program(rule_baseline_v5(ce_switch), ce_switch).ok_to_execute
    assert verify_program('turn_on("stove")\nput_on("moka_pot", "stove")', ce_switch).ok_to_execute
    assert not verify_program('turn_on("stove")', ce_switch).coverage_ok

    # 3. Ordinal/spatial qualifier 'leftmost' must NEVER degrade to generic bowl
    ce_leftmost = "put the leftmost bowl on the plate"
    assert not verify_program('place("bowl", "plate")', ce_leftmost).coverage_ok
    assert verify_program('b = select("bowl", "leftmost")\nplace(b, "plate")', ce_leftmost).ok_to_execute
    assert verify_program('place("bowl[leftmost]", "plate")', ce_leftmost).ok_to_execute
    assert not verify_program('b = select("bowl", "rightmost")\nplace(b, "plate")', ce_leftmost).coverage_ok

    # 4. Unfamiliar color qualifier 'blue' must NEVER degrade to generic mug or plate
    ce_blue_mug = "put the blue mug on the plate"
    assert not verify_program('place("mug", "plate")', ce_blue_mug).coverage_ok
    assert not verify_program('place("white_mug", "plate")', ce_blue_mug).coverage_ok
    v_blue = verify_program('place("blue_mug", "plate")', ce_blue_mug)
    assert v_blue.permission_ok and v_blue.coverage_ok and v_blue.goal_understood
    assert v_blue.skill_status == "missing_skill" and v_blue.error_category == "unresolvable_binding"
    assert not v_blue.ok_to_execute

    ce_blue_plate = "put the bowl on the blue plate"
    assert not verify_program('place("bowl", "plate")', ce_blue_plate).coverage_ok
    v_bp = verify_program('place("bowl", "blue_plate")', ce_blue_plate)
    assert v_bp.goal_understood and v_bp.error_category == "unresolvable_binding" and not v_bp.ok_to_execute

    # 5. Plural pronoun 'them' binds FULL object set (butter AND milk)
    ce_them = "pick up the butter and the milk and place them in the basket"
    ob_t = extract_obligations(ce_them)
    assert ob_t.status == "ok"
    assert {g.key for g in ob_t.goals} == {"place:in(butter,basket)", "place:in(milk,basket)"}
    assert verify_program('put_in("butter", "basket")\nput_in("milk", "basket")', ce_them).ok_to_execute
    assert not verify_program('put_in("milk", "basket")', ce_them).coverage_ok
    # Plural 'them' with unsupported capability preserves FULL goal and reports missing_capability
    ce_them_unsup = "pick up the book and the red mug and place them in the basket"
    v_tu = verify_program('put_in("book", "basket")\nput_in("red_mug", "basket")', ce_them_unsup)
    assert v_tu.goal_understood and v_tu.skill_status == "missing_skill" and v_tu.error_category == "missing_capability"
    assert not verify_program('put_in("red_mug", "basket")', ce_them_unsup).coverage_ok

    # 6. Continuous protection clauses ('without moving', 'while keeping ... still', 'do not move')
    ce_prot = "put the bowl on the plate without moving the wine bottle"
    ob_p = extract_obligations(ce_prot)
    assert ob_p.status == "ok" and "preserve:wine_bottle" in ob_p.protect
    assert verify_program('protect("wine_bottle")\nplace("bowl", "plate")', ce_prot).ok_to_execute
    assert verify_program('place("bowl", "plate")', ce_prot).ok_to_execute
    # Moving the protected object is rejected as a contradiction
    assert extract_obligations("put the wine bottle on the plate without moving the wine bottle").status == "unsupported_scope"
    # Pure negative scope still rejected
    assert not verify_program('place("bowl", "plate")', "do not put the bowl on the plate").coverage_ok

    # 7. Model-rule disagreement resolution: rule parse failure cannot veto a valid text-grounded model program,
    #    and model cannot self-declare completeness or fabricate evidence spans
    novel_phrase = "ignite the stove and rest the moka pot atop it"
    assert extract_obligations(novel_phrase).status == "ambiguous"  # rule parser does not know 'ignite'
    v_ok = verify_program(
        'turn_on("stove", evidence="ignite the stove")\nput_on("moka_pot", "stove", evidence="rest the moka pot atop it")',
        novel_phrase,
    )
    assert v_ok.ok_to_execute and v_ok.resolution == "model_text_grounded_override"
    # Omitted second goal is caught and rejected
    v_omit = verify_program('turn_on("stove", evidence="ignite the stove")', novel_phrase)
    assert not v_omit.coverage_ok and v_omit.resolution == "disagreement_rejected"
    # Fabricated evidence span not in instruction is rejected
    v_fab = verify_program(
        'turn_on("stove", evidence="turn on the stove")\nput_on("moka_pot", "stove")',
        novel_phrase,
    )
    assert not v_fab.coverage_ok
    # Dropping a trailing unsupported action clause ('and wipe the table') is caught and rejected
    assert not verify_program(
        'put_in("cream_cheese", "basket")',
        "put the cream cheese in the basket and wipe the table",
    ).coverage_ok


def test_stage5_r3_heldout_validation_paraphrases_and_single_relation_changes():
    """Fresh held-out validation set (never read by prompts, generator, or runtime solver)."""
    # Verify runtime semantics/solver/author_backend never import tests!
    for mod_path in (
        HERE / "src/cap_harness/vericap/programs/semantics.py",
        HERE / "src/cap_harness/vericap/programs/solver_v5.py",
        HERE / "src/cap_harness/vericap/programs/author_backend.py",
    ):
        text = mod_path.read_text(encoding="utf-8")
        assert "test_stage5_semantics" not in text
        assert "INDEPENDENT_ANNOTATIONS" not in text

    # Equivalent paraphrases & single-relation variations kept separate from dev regressions
    validation_matrix = [
        # (instruction, valid_program, equiv_program, wrong_program, expected_skill_status)
        (
            "set the white mug onto the dish on the left and the yellow cup onto the dish on the right",
            'place("white_mug", "left_plate")\nplace("yellow_white_mug", "right_plate")',
            'put_on("yellow_white_mug", "right_plate")\nput_on("white_mug", "left_plate")',
            'place("white_mug", "right_plate")\nplace("yellow_white_mug", "left_plate")',
            "supported",
        ),
        (
            "pull open the top drawer before placing the bowl inside",
            'open_drawer("top_drawer")\nput_in("bowl", "top_drawer")',
            'open("top_drawer")\nplace("bowl", "top_drawer", relation="in")',
            'put_in("bowl", "top_drawer")\nopen_drawer("top_drawer")',
            "supported",
        ),
        (
            "transfer the soup can into the bin while keeping the tomato sauce still",
            'protect("tomato_sauce")\nput_in("alphabet_soup", "basket")',
            'place("alphabet_soup", "basket")',
            'put_in("tomato_sauce", "basket")',
            "supported",
        ),
        (
            "set the butter to the left of the right plate",
            'place_left_of("butter", "right_plate")',
            'place("butter", "right_plate", relation="left_of")',
            'place_right_of("butter", "right_plate")',
            "supported",
        ),
        (
            "switch the stove off",
            'turn_off("stove")',
            'deactivate("stove")',
            'turn_on("stove")',
            "missing_skill",
        ),
        (
            "pick up the rightmost bowl and put it on the cabinet top",
            'b = select("bowl", "rightmost")\nput_on(b, "cabinet_top")',
            'place("bowl[rightmost]", "cabinet_top")',
            'put_on("bowl", "cabinet_top")',
            "supported",
        ),
        (
            "move the purple bowl onto the plate",
            'place("purple_bowl", "plate")',
            'b = select("bowl", "purple")\nplace(b, "plate")',
            'place("bowl", "plate")',
            "missing_skill",
        ),
    ]
    for instr, good, equiv, wrong, expected_skill in validation_matrix:
        v1 = verify_program(good, instr)
        v2 = verify_program(equiv, instr)
        v_bad = verify_program(wrong, instr)
        assert v1.permission_ok and v1.coverage_ok and v1.skill_status == expected_skill, (
            f"good failed on {instr!r}: {v1.summary_error()}"
        )
        assert v2.permission_ok and v2.coverage_ok and v2.skill_status == expected_skill, (
            f"equiv failed on {instr!r}: {v2.summary_error()}"
        )
        assert not v_bad.coverage_ok, f"wrong program erroneously passed on {instr!r}"


def test_r4_a1_independent_annotations_for_r3_counterexamples_and_contrastive_attributes():
    """R4 A1: direction reversal, receiver swap, dropped conditions, and contrastive vs inherent attributes.

    Independent test-only annotations (never read by semantics/solver/prompts) testing
    correct, equivalent, and wrong programs on every R3 counterexample.
    """
    r4_counterexample_annotations = [
        # 1. Direction reversal under model_text_grounded_override ('ignite ... left of plate')
        (
            "ignite the stove and place the butter to the left of the plate",
            'turn_on("stove")\nplace_left_of("butter", "plate")',
            'turn_on("stove", evidence="ignite the stove")\nplace("butter", "plate", relation="left_of", evidence="place the butter to the left of the plate")',
            [
                'turn_on("stove")\nplace_right_of("butter", "plate")',
                'turn_on("stove")\nplace_right_of("butter", "plate", evidence="place the butter to the left of the plate")',
                'turn_on("stove")\nput_on("butter", "plate")',
            ],
            "supported",
        ),
        # 2. Swapped receivers across clauses under model_text_grounded_override
        (
            "ignite the stove and place the butter on the plate and the milk in the basket",
            'turn_on("stove")\nput_on("butter", "plate")\nput_in("milk", "basket")',
            'turn_on("stove")\nput_in("milk", "basket")\nput_on("butter", "plate")',
            [
                'turn_on("stove")\nput_in("butter", "basket")\nput_on("milk", "plate")',
                'turn_on("stove")\nput_on("butter", "plate")',
                'turn_on("stove")\nput_on("plate", "butter")\nput_in("milk", "basket")',
            ],
            "supported",
        ),
        # 3. Grounded conditional 'only if' (top drawer)
        (
            "put the bowl on the plate only if the top drawer is open",
            'if is_open("top_drawer"):\n    place("bowl", "plate")',
            'if not is_closed("top_drawer"):\n    put_on("bowl", "plate")',
            [
                'place("bowl", "plate")',
                'if not is_open("top_drawer"):\n    place("bowl", "plate")',
                'if is_open("bottom_drawer"):\n    place("bowl", "plate")',
            ],
            "supported",
        ),
        # 4. Grounded conditional 'unless' (top drawer)
        (
            "put the bowl on the plate unless the top drawer is open",
            'if not is_open("top_drawer"):\n    place("bowl", "plate")',
            'if is_closed("top_drawer"):\n    put_on("bowl", "plate")',
            [
                'place("bowl", "plate")',
                'if is_open("top_drawer"):\n    place("bowl", "plate")',
            ],
            "supported",
        ),
        # 5. Qualified receiver 'rightmost plate'
        (
            "put the butter on the rightmost plate",
            'p = select("plate", "rightmost")\nplace("butter", p)',
            'put_on("butter", "plate[rightmost]")',
            [
                'place("butter", "plate")',
                'p = select("plate", "leftmost")\nplace("butter", p)',
            ],
            "supported",
        ),
        # 6. Inherent non-contrastive attributes ('porcelain' on white_mug, 'black' on bowl)
        (
            "Set the porcelain white mug onto the left plate and place the yellow and white mug onto the right plate",
            'm = select("white_mug", "porcelain")\nplace(m, "left_plate")\nplace("yellow_white_mug", "right_plate")',
            'put_on("yellow_white_mug", "right_plate")\nput_on("white_mug", "left_plate")',
            [
                'place("white_mug", "right_plate")\nplace("yellow_white_mug", "left_plate")',
            ],
            "supported",
        ),
        (
            "Open the upper drawer and place the black bowl inside it",
            'open_drawer("top_drawer")\nb = select("bowl", "black")\nput_in(b, "top_drawer")',
            'open_drawer("top_drawer")\nput_in("bowl", "top_drawer")',
            [
                'put_in("bowl", "top_drawer")\nopen_drawer("top_drawer")',
            ],
            "supported",
        ),
    ]
    for instr, good, equiv, wrongs, exp_skill in r4_counterexample_annotations:
        vg = verify_program(good, instr)
        ve = verify_program(equiv, instr)
        assert vg.permission_ok and vg.coverage_ok and vg.skill_status == exp_skill, (
            f"good failed on {instr!r}: {vg.summary_error()}"
        )
        assert ve.permission_ok and ve.coverage_ok and ve.skill_status == exp_skill, (
            f"equiv failed on {instr!r}: {ve.summary_error()}"
        )
        for bad in wrongs:
            vb = verify_program(bad, instr)
            assert not vb.ok_to_execute and not vb.coverage_ok, (
                f"wrong program erroneously accepted on {instr!r}: {bad!r} -> {vb.resolution}"
            )

    # Ambiguous / unsupported conditional clauses preserve condition & reject unconditional execution!
    for cond_instr in (
        "put the bowl on the plate only if the drawer is open",
        "put the bowl on the plate unless the drawer is open",
        "put the bowl on the plate only if the indicator light is green",
    ):
        ob = extract_obligations(cond_instr)
        assert ob.status != "ok" and len(ob.conditions) == 1
        assert not verify_program('place("bowl", "plate")', cond_instr).ok_to_execute
        assert verify_program('ambiguous("drawer level unspecified")', cond_instr).resolution == "refusal_accepted"

    # Contrastive 'black' / 'porcelain' distinguishing instances MUST be preserved (never globally stripped)!
    contrast_bw = "put the black bowl on the plate and the white bowl in the basket"
    assert not verify_program('place("bowl", "plate")\nput_in("white_bowl", "basket")', contrast_bw).coverage_ok
    v_bw = verify_program('b = select("bowl", "black")\nplace(b, "plate")\nput_in("white_bowl", "basket")', contrast_bw)
    assert v_bw.coverage_ok and not v_bw.ok_to_execute  # preserved & flagged unresolvable_binding

    contrast_pg = "put the porcelain mug on the left plate and the glass mug on the right plate"
    assert not verify_program('place("white_mug", "left_plate")\nplace("glass_mug", "right_plate")', contrast_pg).coverage_ok
    assert not verify_program('place("mug", "left_plate")\nplace("glass_mug", "right_plate")', contrast_pg).coverage_ok

    # Non-inherent 'porcelain' on bowl or 'black' on plate MUST NEVER be dropped!
    assert not verify_program('place("bowl", "plate")', "put the porcelain bowl on the plate").coverage_ok
    assert not verify_program('place("bowl", "plate")', "put the bowl on the black plate").coverage_ok
