import pytest

from cap_harness.vericap.programs.semantics import (
    SpatialRef,
    extract_obligations,
    rule_baseline_v5,
    verify_program,
)


@pytest.mark.parametrize("text,source", [
    ("take black bowl next to ramekin and place on plate", "next_to(ramekin)"),
    ("lift bowl from stove and set on plate", "from(stove)"),
    ("lift bowl from cabinet and put on plate", "from(cabinet_top)"),
    ("grab the bowl from the cookie box then put onto the plate", "from(cookies_box)"),
    ("pick up the bowl not between the ramekin and the plate and place it on the plate",
     "not_between(plate,ramekin)"),
])
def test_pick_binding_persists(text, source):
    parsed = extract_obligations(text)
    assert [g.key for g in parsed.goals] == [f"place:on(bowl@{source},plate)"]
    assert verify_program(rule_baseline_v5(text), text).ok_to_execute
    assert not verify_program('place("bowl", "plate")', text).ok_to_execute


def test_negated_source_does_not_authorize_the_positive_or_action_negation():
    text = "pick the bowl not between the plate and the ramekin and place it on the plate"
    assert not verify_program(rule_baseline_v5(text.replace("not ","")), text).ok_to_execute
    for other in (text.replace("plate and the ramekin","plate and the plate"),
                  text.replace("and place", "and do not place"), "do not pick the bowl"):
        assert extract_obligations(other).status != "ok"
    assert SpatialRef.parse("not_between(ramekin,plate)").spec == "not_between(plate,ramekin)"
