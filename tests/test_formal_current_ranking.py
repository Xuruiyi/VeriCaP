"""Offline R15 ranking choices for both author paths. Neither solver nor transport runs."""
import json
from types import SimpleNamespace

import pytest
from vericap_astra_subscription import ACTOR, CHANNEL, PolicyBridge
import vericap_program_policy as policy

from cap_harness.vericap.programs import solver_v5


@pytest.mark.parametrize("planner", ["v5", "v5-astra"])
@pytest.mark.parametrize("selection,expected", [
    ("", "current_only"), ("+no-recovery", "current_only"),
    ("+rank=current_only", "current_only"),
    ("+rank=successor_aware", "successor_aware"), ("+rank=fixed_baseline", "fixed_baseline"),
    ("+lookahead=on", "successor_aware"), ("+lookahead=off", "current_only"),
])
def test_current_policy_defaults_and_explicit_modes(monkeypatch, planner, selection, expected):
    messages = []
    observed = []

    def inspect(bot, instruction, author, **config):
        observed.append((isinstance(author, PolicyBridge), config["ranking_mode"],
                         config["successor_lookahead"], config["allow_model_recovery"],
                         config["rank_whole_layout"]))
        return True

    monkeypatch.setattr(policy, "connected_robot", lambda *_a, **_kw: SimpleNamespace(limit=2200))
    monkeypatch.setattr(solver_v5, "solve_v5", inspect)
    options = dict(ACTOR, channel=CHANNEL) if planner == "v5-astra" else {}
    policy.main(SimpleNamespace(send=messages.append), planner+selection, "example", 2200,
                json.dumps(options))
    assert messages == [("end", "ok", None)]
    assert observed == [(planner == "v5-astra", expected, expected == "successor_aware",
                         selection != "+no-recovery", selection in ("", "+no-recovery"))]


def test_adjacent_layout_needs_shared_space_and_ready_peers():
    from dataclasses import replace

    from cap_harness.vericap.programs.capabilities import libero_panda_capability
    from cap_harness.vericap.programs.semantics import compile_program, rule_baseline_v5
    from cap_harness.vericap.programs.skills import default_skill_registry

    text = "put the white mug on the plate and put the chocolate pudding to the right of the plate"
    plan = compile_program(rule_baseline_v5(text), text)
    cup, box = plan.goals

    def select(a=plan, *, joint=True):
        decision = default_skill_registry().select_candidates(
            list(a.goals), set(), a, libero_panda_capability(), successor_lookahead=False,
            rank_whole_layout=joint)
        assert decision is not None
        return decision.chosen

    assert select().primary_goal == box
    assert select().successor_constraints["protect_low_adjacent_clearance"] is True
    assert select(joint=False).primary_goal == cup
    assert select(replace(plan, ordered=True)).primary_goal == cup
    assert select(replace(plan, preferred_order=(cup.subject.role,))).primary_goal == cup
    assert select(replace(plan, causal_edges=((cup.key, box.key),))).primary_goal == cup
    other = replace(box, target=replace(box.target, instance_slot="other"))
    assert select(replace(plan, goals=(cup, other))).primary_goal == cup
    assert select(replace(plan, goals=(cup, replace(box, relation="left_of")))).primary_goal.subject == box.subject


def test_burner_can_be_cleared_only_if_the_source_bowl_is_ready():
    from dataclasses import replace

    from cap_harness.vericap.programs.capabilities import libero_panda_capability
    from cap_harness.vericap.programs.semantics import compile_program, rule_baseline_v5
    from cap_harness.vericap.programs.skills import default_skill_registry

    text = "turn on the stove and open the middle drawer and pick the bowl on the stove and place it on the plate"
    plan = compile_program(rule_baseline_v5(text), text)
    light, drawer, place = plan.goals

    def first(p):
        return default_skill_registry().select_candidates(
            list(p.goals), set(), p, libero_panda_capability(), successor_lookahead=False,
            rank_whole_layout=True).chosen.primary_goal

    assert first(plan) == place
    assert first(replace(plan, ordered=True)) == light
    assert first(replace(plan, causal_edges=((drawer.key, place.key),))) == drawer
