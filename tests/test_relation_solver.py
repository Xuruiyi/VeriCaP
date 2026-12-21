"""Public solver contracts and evidence lifetimes."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from cap_harness.vericap.programs.program import InvalidProgram
from cap_harness.vericap.programs.relations import (
    LIBERO_ARM,
    Fact,
    Reading,
    SceneState,
    compile_plan,
    public_request,
    reference,
)

PAIR = "put both the alphabet soup and the tomato sauce in the basket"
SINGLE = "put the alphabet soup in the basket"


def test_public_wire_and_successors():
    def request(key):
        bot = SimpleNamespace(task_id=key, seed=key, limit=2200, steps=0)
        return public_request(PAIR, bot, 0, {}, "", "")

    assert request(7) == request(33)
    assert "task_id" not in request(7)
    one, two = [compile_plan(reference(text), text) for text in (SINGLE, PAIR)]
    assert len(one.goals) == 1 and len(two.pending(SceneState())) == 2
    with pytest.raises(InvalidProgram):
        compile_plan(reference(SINGLE), PAIR)
    text = "put the bowl on the plate then place the alphabet soup in the basket"
    plan = compile_plan(reference(text), text)
    assert plan.ordered and [g.target for g in plan.goals] == ["plate", "basket"]


def test_observation_lifetime():
    state = SceneState()
    initial = Reading("rim", (0.5, 0.0, 0.0), 0, 0.004)
    state.measure("bowl", initial)
    state.facts.update(
        near=Fact(True, ("bowl", "plate"), 0),
        grasp=Fact(False, ("near",), 0),
        lit=Fact(True, ("oven",), 0),
    )
    state.invalidate("bowl")
    state.measure("bowl", replace(initial, xyz_m=(0.4, 0.1, 0.1), step=60))
    assert state.bindings["bowl"] == initial != state.latest["bowl"]
    assert (
        state.facts["lit"].value and state.facts["near"].value is state.facts["grasp"].value is None
    )


def test_distinct_channels():
    fixed = replace(LIBERO_ARM, gripper_indices=())
    six = replace(
        LIBERO_ARM, joints=LIBERO_ARM.joints[:6], limits=LIBERO_ARM.limits[:6], gripper_indices=(6,)
    )
    assert fixed.width == six.width == 7 and six.grip(1) == -1
    with pytest.raises(ValueError):
        fixed.grip(1)


def test_temporary_versus_maintained_access_and_checked_geometry():
    keep = "open the top drawer and put the bowl inside"
    close = "put the bowl in the bottom drawer and shut it"
    plan = compile_plan('clearance("base","3")\n' + reference(keep), keep)
    assert plan.goals[0].lifetime == "maintain" and plan.clearance_m == 0.003
    assert [r.verb for r in compile_plan(reference(close), close).goals] == ["place", "close"]
    for call in (
        'clearance("world","3")',
        'clearance("base","9")',
        "reset()",
        'clearance("base",1)',
    ):
        with pytest.raises(InvalidProgram):
            compile_plan(call + "\n" + reference(keep), keep)


def test_bounded_author_and_preserving_scene(monkeypatch):
    from cap_harness.vericap.programs.shared import Blocked, Solver, solve

    bot = SimpleNamespace(
        limit=100,
        steps=0,
        p=np.zeros(3),
        R=np.eye(3),
        observe=lambda: 0,
        event=lambda *_a, **_k: None,
    )
    bot.hold = lambda n: setattr(bot, "steps", bot.steps + n)
    turns = []

    def execute(self):
        self.completed["first"] = 0
        raise Blocked("same", ("rescan",))

    def author(req, frame):
        turns.append(req)
        return reference(PAIR) if len(turns) == 1 else 'rescan("base","5")'

    monkeypatch.setattr(Solver, "execute", execute)
    assert not solve(bot, PAIR, author) and bot.steps == 5
    assert len(turns) == 2 and turns[1]["completed"] == {"first": 0}


@pytest.mark.parametrize(
    "text",
    [
        "put the book on the plate",
        "turn on the stove and push the plate to the front",
        "put the mug into the basket",
        "put the bowl in the drawer without closing it",
    ],
)
def test_reject_unsupported_or_partial_request(text):
    with pytest.raises(InvalidProgram):
        compile_plan(reference(text), text)


@pytest.mark.parametrize(
    "instruction,skill",
    [
        (PAIR, "cylinders"),
        ("put the bowl on the plate", "place_rim"),
        ("open the top drawer and put the bowl inside", "pull"),
        ("place the mug in the microwave and close it", "insert"),
        ("put the book in the back compartment of the caddy", "insert"),
        ("push the plate to the front of the stove", "contact"),
        ("turn on the stove", "contact"),
    ],
)
def test_skill_and_capture_time(instruction, skill, monkeypatch):
    from cap_harness.vericap.programs.shared import Solver

    log = []
    bot = SimpleNamespace(
        limit=2200,
        steps=0,
        p=np.zeros(3),
        R=np.eye(3),
        observe=lambda: None,
        event=lambda key, **kwargs: log.append((key, kwargs)),
    )
    plan = compile_plan(reference(instruction), instruction)
    solver = Solver(bot, plan, None)

    def stub(*args):
        log.append((skill, args))

    stub.__name__ = skill
    monkeypatch.setattr(solver, skill, stub)
    solver.advance(plan.pending(solver.scene))
    assert log[0][1]["execute"] == log[1][0] == skill
    bot.steps = 42
    solver.measure("x", "cap", (0.5, 0.1, 0.07), 0.005)
    assert solver.scene.latest["x"].step == 0
    solver.refresh("moved")
    solver.measure("x", "cap", (0.5, 0.1, 0.11), 0.005)
    assert solver.scene.latest["x"].step == 42
