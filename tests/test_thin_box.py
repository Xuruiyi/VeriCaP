"""Admission, release parity and post-release observation for the Panda fallback."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from cap_harness.vericap.libero40.groceries import Package
from cap_harness.vericap.libero40.motion import ReleaseUnconfirmed, down, release_for_retreat
from cap_harness.vericap.programs.capabilities import libero_panda_capability
from cap_harness.vericap.programs.geometry import BoxPinch
from cap_harness.vericap.programs.semantics import EntityRef, GoalSpec, ProgramPlan
from cap_harness.vericap.programs.thin_core import select
from cap_harness.vericap.programs.thin_live import Live, matches


def arm():
    output = []

    def state(width):
        return SimpleNamespace(
            joint_positions={"primary": np.zeros(7)},
            joint_velocities={"primary": np.ones(7) * 0.0001},
            gripper_positions={"primary": width},
            end_effector_poses={"primary": SimpleNamespace(as_matrix=lambda: np.eye(4))},
        )

    def send(q, g):
        output.append((q.copy(), g))
        return state(0.98 if bot.release_pending and bot.genuine else 0.5)

    bot = Live(state(0.99), send, None, lambda _event: None)
    return bot, output


def shape(height=0.016875, width=0.04):
    part = Package("package", "box", np.array([0.0, 0.0, height]), np.array([0.074, width]))
    guard = BoxPinch(part, 0.0, 0.0, libero_panda_capability())
    grip = part.top + [-0.024, 0.0, -0.011]
    return guard, (grip, down(np.pi / 2), 0), part.top[None, :]


def test_original_and_fallback():
    guard, pick, cloud = shape()
    assert guard.adjust(pick, cloud) is None
    choice, profile = select(guard, pick, cloud)
    assert profile is not None and choice[0][2] == profile.p[2]
    assert select(guard, pick, np.empty((0, 3))) == (None, None)
    assert select(guard, (guard.part.top, pick[1], 0), cloud) == (None, None)
    guard, pick, cloud = shape(0.0186)
    old = guard.adjust(pick, cloud)
    choice, profile = select(guard, pick, cloud)
    assert old is not None and profile is None
    assert all(np.array_equal(a, b) for a, b in zip(old, choice, strict=True))


@pytest.mark.parametrize("width", [0.035, 0.045])
def test_wrong_aperture(width):
    guard, pick, cloud = shape(width=width)
    assert select(guard, pick, cloud) == (None, None)


def test_single_final_box_only():
    bot, _ = arm()
    part = shape()[0].part
    goal = GoalSpec("place", EntityRef("package"), EntityRef("basket"), "in")
    plan = ProgramPlan("fixture", (goal,), False)

    def allowed(p=plan, receiver="basket", method="top"):
        return matches(bot, p, (goal,), [part], receiver, method)

    assert allowed()
    assert not any(
        [
            allowed(replace(plan, is_recovery=True)),
            allowed(receiver="wooden_tray"),
            allowed(method="tilted"),
            allowed(replace(plan, goals=(goal, goal))),
        ]
    )
    bot.dq[:] = 0.0
    assert not allowed()


@pytest.mark.parametrize("ticks", [18, 19])
@pytest.mark.parametrize("genuine", [True, False])
def test_opening_and_return(ticks, genuine):
    bot, sent = arm()
    bot.step(np.ones(7) * 0.05)
    assert max(sent[-1][0]) == 0.05
    bot.thin_active = True
    bot.genuine = genuine
    bot.width = 0.99
    bot.begin_load()
    for _ in range(ticks):
        bot.step(bot.q)
    assert bot.empty_opening == 0.99 and bot.last_open_step == -1
    assert release_for_retreat(bot, empty=0.99, ticks=18) == genuine
    if genuine:
        bot.phase = None
        bot.step(np.ones(7) * 0.05)
        assert max(sent[-1][0]) <= 0.04 and sent[-1][1] == 1.0
        with pytest.raises(ReleaseUnconfirmed):
            bot.step(bot.q, 0.0)
    else:
        with pytest.raises(ReleaseUnconfirmed):
            bot.step(bot.q)
