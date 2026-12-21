"""Regression tests for the instruction-only program path, without simulator resets."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from cap_harness.libero.registry import LiberoSuiteRegistry
from cap_harness.validation.evaluators.common_declarations import common_declaration
from cap_harness.vericap.programs.execution import Blocked, Execution, solve
from cap_harness.vericap.programs.geometry import drawer_sweep, footprints, lid_offset, pack
from cap_harness.vericap.programs.program import Goal, InvalidProgram, compile_goal, grammar

HERE = Path(__file__).resolve().parents[1]
BOTH = "Put both the alphabet soup and the tomato sauce in the basket"
ONE = "Put the alphabet soup in the basket"
CLOSE = "Place the bowl in the bottom drawer and shut it"
SOUP = 'place("alphabet_soup", "basket")'
SAUCE = 'place("tomato_sauce", "basket")'


@pytest.mark.parametrize("i", [5, 8, 10, 12, 24, 28])
def test_compiler_covers_original_instructions(i):
    text = json.loads((HERE / "results/libero40/tasks.json").read_text())[i]["language"]
    goal = compile_goal(grammar(text), text)
    assert compile_goal(goal.source(), text) == goal


def test_composition_and_order():
    assert compile_goal(SOUP, ONE).items == ("alphabet_soup",)
    assert compile_goal(SOUP + "\n" + SAUCE, BOTH).items == ("alphabet_soup", "tomato_sauce")
    assert compile_goal(grammar(CLOSE), CLOSE).close_after
    text = "Move the sauce can then the soup can into the basket"
    assert compile_goal(grammar(text), text).ordered
    with pytest.raises(InvalidProgram):
        compile_goal(SOUP + "\n" + SAUCE, text)


@pytest.mark.parametrize(
    "source, instruction",
    [
        ("import os", ONE),
        ("place(get_secret(), 'basket')", ONE),
        ("robot.move(1)", ONE),
        ("while True: pass", ONE),
        ("place('bowl', receiver='basket')", ONE),
        ("place('bowl','plate')", ONE),
        ("close_drawer('bottom_drawer')", CLOSE),
        ("place('bowl','bottom_drawer')", CLOSE),
        (SOUP, BOTH),
        (SOUP + "\n" + SAUCE, ONE),
        (SOUP + "\n" + SOUP, BOTH),
        (SOUP, "Do not put the alphabet soup in the basket"),
    ],
)
def test_no_partial_goals_or_arbitrary_code(source, instruction):
    with pytest.raises(InvalidProgram):
        compile_goal(source, instruction)


def test_seeded_practice_does_not_change_old_scoring():
    registry = LiberoSuiteRegistry()
    single, clear = [registry.resolve(("libero_practice", i)) for i in (0, 1)]
    assert not registry.get_init_states(single)
    assert not registry.get_init_states(clear)
    assert compile_goal(grammar(single.language), single.language).items == ("alphabet_soup",)
    assert compile_goal(grammar(clear.language), clear.language).open_first
    paired = common_declaration("libero-pro:libero_practice:0")
    assert paired["released"] == ["alphabet_soup_1"]
    assert "tomato_sauce_1" in {p["object"] for p in paired["protect"].values()}
    assert len(common_declaration("libero-pro:libero_10:0")["released"]) == 2
    original = common_declaration("libero-pro:libero_goal:3")
    moved = common_declaration("libero-pro:libero_practice:1")
    assert original | {"scope": moved["scope"]} == moved


def test_packing_depends_on_following_item_and_observed_offset():
    bin_ = SimpleNamespace(span=np.array([0.156, 0.168]))
    can = SimpleNamespace(span=np.array([0.064, 0.068]))
    (center,), _ = next(footprints(bin_, [can], []))
    assert not center.any()
    (first, second), _ = next(footprints(bin_, [can, can], []))
    assert np.linalg.norm(first - second) > 0.064
    assert not list(footprints(bin_, [can], [(center, 0.032)]))
    actual = first * 1.12
    (adjusted,), _ = max(footprints(bin_, [can], [(actual, 0.032)]), key=lambda x: x[1])
    assert np.linalg.norm(adjusted - actual) > 0.064
    assert not np.allclose(second, adjusted)
    assert not list(footprints(SimpleNamespace(span=np.array([0.075, 0.09])), [can], []))


def test_no_feasible_route_if_budget_exhausted(monkeypatch):
    from cap_harness.vericap.programs import geometry

    monkeypatch.setattr(geometry.groceries, "_grasp", lambda *a: (np.zeros(3), np.eye(3), 0))
    monkeypatch.setattr(geometry.Route, "extend", lambda self, *args: self)
    bot = SimpleNamespace(p=None, R=None, q=None, limit=2200, steps=2199)
    package = SimpleNamespace(
        span=np.array([0.064, 0.068]), name="soup", kind="can", top=np.array([0.3, 0, 0.1])
    )
    bin_ = SimpleNamespace(span=np.array([0.156, 0.168]), top=np.array([0.5, 0.25, 0.15]))
    assert pack(bot, bin_, [package], [], None) is None


def test_drawer_decision_comes_from_geometry():
    roof, bar = np.array([0.69, -0.25, 0.21]), np.array([0.69, -0.13, 0.18])
    rim = SimpleNamespace(center=np.array([0.58, 0.0, 0.04]), radius=0.055)
    assert drawer_sweep(rim, roof, bar, 1) < 0
    rim.center[1] = 0.21
    assert drawer_sweep(rim, roof, bar, 1) > 0


def test_lid_requires_visible_geometry():
    bin_ = SimpleNamespace(top=np.zeros(3), span=np.array([0.16, 0.16]))
    blank = SimpleNamespace(xyz=np.zeros((18, 18, 3)))
    assert lid_offset(blank, bin_, np.zeros(2), 0.032) is None
    x, y = np.mgrid[-0.02:0.021:0.002, -0.02:0.021:0.002]
    patch = SimpleNamespace(xyz=np.stack((x, y, x * 0 - 0.05), axis=-1))
    assert np.allclose(lid_offset(patch, bin_, np.zeros(2), 0.032), 0)


class PublicRobot:
    limit, steps = 2200, 0
    p, R = np.zeros(3), np.eye(3)

    def observe(self):
        return self.steps

    def hold(self, n):
        self.steps += n

    def event(self, name, **kwargs):
        pass


def test_bounded_repair_without_reset_or_rewriting_a_goal(monkeypatch):
    seen = []

    def execute(self):
        seen.append((self.goal, self.frame))
        if len(seen) == 1:
            self.completed["placed"] = 0
            self.occupied["alphabet_soup"] = (np.zeros(2), 0.03)
            raise Blocked("occluded", ("observe_again",))
        assert "alphabet_soup" in self.occupied

    def author(request, frame):
        assert set(request) == {"prompt", "instruction", "turn", "completed", "reason", "remaining"}
        if request["turn"] == 2:
            assert request["completed"] == {"placed": 0}
        return ("?", SOUP + "\n" + SAUCE, "observe_again()")[request["turn"]]

    monkeypatch.setattr(Execution, "execute", execute)
    assert solve(PublicRobot(), BOTH, author)
    goal = Goal(("alphabet_soup", "tomato_sauce"), "basket")
    assert seen == [(goal, 0), (goal, 5)]


def test_no_repeated_unchanged_failure():
    calls = []

    def author(request, frame):
        calls.append(request["turn"])
        return "unsupported()"

    assert not solve(PublicRobot(), ONE, author)
    assert calls == [0, 1]
