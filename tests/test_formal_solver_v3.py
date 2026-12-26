from types import SimpleNamespace

import numpy as np
import pytest

from cap_harness.vericap.programs.semantics import rule_baseline_v5
from cap_harness.vericap.programs.solver_v5 import SolverBlocked, SolverV5, solve_v5


@pytest.mark.parametrize(("instruction", "cost"), [
    ("open the middle drawer", 5),
    ("put the alphabet soup in the basket", 0),
])
@pytest.mark.parametrize("extra", [-6, -1, 0, 1])
def test_initial_gripper_cost_is_reserved_before_control(monkeypatch, instruction, cost, extra):
    events = []
    bot = SimpleNamespace(p=np.zeros(3), R=np.eye(3), steps=3, limit=3+50+cost+extra,
                          observe=lambda: SimpleNamespace(depth=np.ones((8, 8))),
                          event=lambda name, **kwargs: events.append((name, kwargs)))

    def opening(ticks):
        bot.steps += ticks

    def stop_before_skill(*_args):
        raise SolverBlocked("dispatched", category="search_exhausted")

    bot.open = opening
    monkeypatch.setattr(SolverV5, "_compute_scene_hints", stop_before_skill)
    assert not solve_v5(bot, instruction, lambda *_: rule_baseline_v5(instruction), allow_model_recovery=False)
    blocked = [payload["category"] for name, payload in events if name == "blocked"]
    assert blocked == ["budget_exhausted" if extra < 0 else "search_exhausted"]
    assert bot.steps == 3 + (cost if extra >= 0 else 0)


def test_lateral_approach_travels_away_from_protected_ray_and_respects_obstructions():
    from cap_harness.vericap.libero40.groceries import Package
    from cap_harness.vericap.programs.capabilities import libero_panda_capability
    from cap_harness.vericap.programs.geometry import lateral_box_pickup

    profile = SimpleNamespace(radius=.044, origin=np.array([1., 0., .5]), lift_occlusion=lambda *_: .95)
    box = Package("food", "box", np.array([.4, .1, .04]), np.array([.078, .046]))
    cup = np.array([.28, .04, .15])
    start = box.top - [0., 0., .013]
    cap = libero_panda_capability()
    table = np.array([[.4, .15, 0.]])

    def plan(cloud):
        return lateral_box_pickup(box, start, cup, profile, cloud, 0., cap)

    pinch, entry, approach, departure = plan(table)
    assert entry[-1][1] > pinch[1] > start[1] > cup[1]
    assert departure[0][2] > pinch[2] and departure[-1][1] == entry[-1][1]
    assert pinch[2] + approach > box.top[2] + .01
    # Obstacle intersecting the low loaded trajectory, above the measured top.
    assert plan(np.vstack([table, departure[-1]])) is None
    assert plan(np.empty((0, 3))) is None
    profile.lift_occlusion = lambda *_: .0
    assert plan(table) is None
