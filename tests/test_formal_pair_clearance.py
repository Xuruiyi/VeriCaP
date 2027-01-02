"""Dual-cup clearance candidate. Synthetic unit checks; no control endpoint."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from cap_harness.vericap.programs import solver_v5
from cap_harness.vericap.programs.capabilities import libero_panda_capability
from cap_harness.vericap.programs.semantics import EntityRef, GoalSpec, ProgramPlan
from cap_harness.vericap.programs.skills import default_skill_registry, independent_mug_pair


def plan():
    goals = tuple(
        GoalSpec("place", EntityRef(mug), EntityRef(plate), "on")
        for mug, plate in (("white_mug", "left_plate"), ("yellow_white_mug", "right_plate"))
    )
    return ProgramPlan("fixture", goals, False)


def rank(p, hints, *, ordinary=True, lookahead=False):
    return default_skill_registry().select_candidates(
        list(p.goals),
        set(),
        p,
        libero_panda_capability(),
        scene_hints=hints,
        successor_lookahead=lookahead,
        rank_whole_layout=ordinary,
    )


def observe(monkeypatch, p, ordinary=True, lookahead=False):
    monkeypatch.setattr(solver_v5, "Scene", lambda _frame: object())
    s = solver_v5.SolverV5.__new__(solver_v5.SolverV5)
    s.frame = object()
    s.goal = p
    s.defer_rim_clearance_to_backtrack = False
    s.rank_whole_layout = ordinary
    s.successor_lookahead = lookahead
    s.bot = SimpleNamespace(event=lambda *_a, **_kw: None)
    s.stationary_mugs = {"red_mug"}
    s.cup_profiles = {}
    s._bind_mug_by_role = lambda _scene, role: (role, role)
    s._detect_mug_handle = lambda _scene, _cup, _key: (np.array([0.0, 1.0]), None)
    s._mug_rim_corridor_obstacles = lambda _scene, _cup, _side, angle=0.0: (
        0 if angle == np.deg2rad(-30.0) else 40
    )
    hints = s._compute_scene_hints(list(p.goals))
    assert len(hints) == len(p.goals)
    return hints


@pytest.mark.parametrize(
    ("ordinary", "lookahead", "free"),
    [(True, False, True), (False, True, False), (False, False, False)],
)
def test_alternate(monkeypatch, ordinary, lookahead, free):
    p = plan()
    hints = observe(monkeypatch, p, ordinary, lookahead)
    assert all(h["rim_obstructed"] is not free for h in hints.values())
    chosen = rank(p, hints, ordinary=ordinary, lookahead=lookahead).chosen
    assert chosen.skill.name == ("mug_rim_transfer" if free else "mug_handle_transfer")


@pytest.mark.parametrize(
    "overrides",
    [
        {"ordered": True},
        {"preferred_order": ("white_mug",)},
        {"causal_edges": (("a", "b"),)},
        {"is_recovery": True},
        {"approaches": {"white_mug": "side"}},
        {"grasp_sides": {"yellow_white_mug": "rim"}},
        {"avoid_sides": {"white_mug": ("left",)}},
        {"directives": ("explicit",)},
    ],
)
def test_preserve_overrides(monkeypatch, overrides):
    p = replace(plan(), **overrides)
    assert not independent_mug_pair(p, list(p.goals))
    hints = observe(monkeypatch, p)
    assert all(h["rim_obstructed"] for h in hints.values())
    plain = rank(p, hints, ordinary=False).chosen
    patched = rank(p, hints).chosen
    assert (plain.primary_goal.key, plain.score, plain.skill.name) == (
        patched.primary_goal.key,
        patched.score,
        patched.skill.name,
    )


def test_clear_peer_and_single_cup(monkeypatch):
    p = plan()
    hints = {"white_mug": {"rim_obstructed": True}, "yellow_white_mug": {"rim_obstructed": False}}
    assert rank(p, hints).chosen.primary_goal.subject.role == "yellow_white_mug"
    assert rank(p, hints, ordinary=False).chosen.skill.name == "mug_handle_transfer"
    assert (
        rank(p, hints, ordinary=False, lookahead=True).chosen.primary_goal.subject.role
        == "yellow_white_mug"
    )
    one = replace(p, goals=p.goals[:1])
    assert not independent_mug_pair(one, list(one.goals))
    assert observe(monkeypatch, one) == observe(monkeypatch, one, False)
    assert rank(one, hints).chosen.skill.name == "mug_handle_transfer"
    for other in [
        replace(p.goals[1], target=p.goals[0].target),
        replace(p.goals[1], lifetime="temporary"),
        replace(p.goals[1], condition=object()),
    ]:
        assert not independent_mug_pair(p, [p.goals[0], other])
