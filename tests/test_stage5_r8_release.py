"""A commanded opening is not a release measurement."""

from types import SimpleNamespace

import numpy as np
import pytest

from cap_harness.vericap.libero40 import bowls, bowls_reacquire, groceries, kitchen_common
from cap_harness.vericap.libero40.kitchen_vision import Unresolved
from cap_harness.vericap.libero40.motion import (
    ReleaseUnconfirmed,
    Robot,
    check_open_for_retreat,
    down,
)
from cap_harness.vericap.programs.semantics import rule_baseline_v5
from cap_harness.vericap.programs.solver_v5 import SolverV5, solve_v5

HELD = 0.8083465789091193
RELEASED = 0.9760647262050868


class Hand:
    def __init__(self, after, held=HELD):
        self.width = self.empty_opening = 1.0
        self.p = np.array([0.48, 0.16, 0.24])
        self.q = np.zeros(7)
        self.R = down()
        self.grip = 1.0
        self.after = after
        self.held = held
        self.calls = []
        self.steps = 0

    def move(self, p, *args, **kwargs):
        self.p = p
        self.calls.append("move")
        return True

    def close(self, *a):
        self.calls.append("close")
        self.grip = 0.0
        self.width = self.held
        return self.width

    def open(self, *a):
        self.calls.append("open")
        self.grip = 1.0
        self.width = self.after
        return 1.0  # a command acknowledgement is not the measured position

    def event(self, *a, **kw):
        pass

    def hold(self, *a):
        self.calls.append("hold")


@pytest.mark.parametrize(
    ("empty", "loaded", "after", "expected"),
    [
        (1.0, HELD, HELD, False),
        (1.0, HELD, RELEASED, True),
        (None, 0.13, 0.98, False),
        (1.0, np.nan, 0.98, False),
        (1.0, 0.94, 0.96, False),
        (1.0, 0.05, 0.80, False),
        (0.80, 0.4, 0.97, False),
        (1.0, 0.74, 1.1, False),
        (1.0, 0.77, np.nan, False),
    ],
)
def test_gate_uses_three_independent_measurements(empty, loaded, after, expected):
    bot = Hand(after)
    bot.open()
    assert check_open_for_retreat(bot, empty=empty, loaded=loaded) is expected


@pytest.mark.parametrize("after", [HELD, None, np.nan, RELEASED])
def test_can_held_at_real_width_must_not_rise_after_failed_open(after):
    bot = Hand(after)
    item = SimpleNamespace(name="alphabet_soup", kind="can", top=np.array([0.40, 0.1, 0.11]))
    ok = groceries._transport(
        bot,
        item,
        np.array([0.53, 0.2, 0.16]),
        0.021568,
        None,
        grasp_plan=(np.array([0.4, 0.1, 0.08]), down(), 0),
        on_lift=lambda *_: np.array([0.0, 0.0, 0.032]),
    )
    assert ok is (after == RELEASED)
    assert bot.calls.count("open") == 1
    if not ok:
        assert bot.calls[-1] == "open" and bot.release_unconfirmed
        assert bot.p[2] == pytest.approx(0.213568)


@pytest.mark.parametrize("width", [HELD, 0.580672, 0.12, np.nan])
def test_kitchen_let_go_blocks_retreat(width):
    bot = Hand(width, width)
    bot.close()
    with pytest.raises(Unresolved, match="unconfirmed"):
        kitchen_common.let_go(bot, bot.p, bot.R)
    assert bot.calls[-1] == "open" and bot.release_unconfirmed


def test_bowl_rim_motion_stops_before_retract(monkeypatch):
    bot = Hand(0.08, 0.08)
    plan = bowls.Transfer(down(), bot.p, bot.p, 0.3, 0)
    monkeypatch.setattr(bowls, "_plan", lambda *a, **kw: plan)
    assert not bowls.transfer(bot, None, SimpleNamespace(center=bot.p, normal=[0, 0, 1]), bot.p)
    assert bot.calls[-1] == "open" and bot.release_unconfirmed


def test_bowl_side_motion_stops_before_retract(monkeypatch):
    bot = Hand(0.08, 0.08)
    points = np.zeros((2, 2, 3))
    camera = SimpleNamespace(xyz=points)
    lip = SimpleNamespace(center=bot.p, normal=np.array([0.0, 0.0, 1.0]))
    monkeypatch.setattr(bowls_reacquire, "_workspace", lambda f: np.ones((2, 2), bool))
    monkeypatch.setattr(bowls_reacquire, "_side_route", lambda *a, **kw: [(bot.p, bot.R)] * 7)
    monkeypatch.setattr(bowls_reacquire, "plate_surface", lambda _: bot.p)
    monkeypatch.setattr(bowls_reacquire, "_level_route", lambda *a, **kw: [(bot.p, bot.R)] * 3)
    bot.observe = lambda: camera
    assert not bowls_reacquire.right_and_place(bot, camera, lip, bot.p)
    assert bot.calls[-1] == "open" and bot.release_unconfirmed


def test_release_fault_latches_before_any_retreat_regrasp_or_suffix(monkeypatch):
    def state(width):
        return SimpleNamespace(
            joint_positions={"primary": np.zeros(7)},
            joint_velocities={"primary": np.zeros(7)},
            gripper_positions={"primary": width},
            end_effector_poses={"primary": SimpleNamespace(as_matrix=lambda: np.eye(4))},
        )

    log, issued, turns, pending = [], [], [], []

    def send(q, grip):
        issued.append(grip)
        return state(HELD)

    bot = Robot(state(1.0), send, lambda *_: SimpleNamespace(xyz=np.zeros((2, 2, 3))), log.append)
    bot.after_control = lambda: pending.append(bot.release_pending)

    def dispatch(self):
        bot.close(2)
        bot.open(3)
        pytest.fail("unverified opening returned")

    monkeypatch.setattr(SolverV5, "execute", dispatch)

    def author(req, frame):
        turns.append(req["turn"])
        return rule_baseline_v5(req["instruction"])

    assert not solve_v5(bot, "put the alphabet soup in the basket", author)
    assert turns == [0] and issued == [0.0, 0.0, 1.0, 1.0, 1.0]
    assert pending == [False, False, True, True, True]
    assert log[-1]["reason"] == "release_unconfirmed"
    with pytest.raises(ReleaseUnconfirmed):
        bot.close()
    with pytest.raises(ReleaseUnconfirmed):
        bot.step(bot.q)
    assert bot.steps == 5


@pytest.mark.parametrize("before", [HELD, 0.580672, 0.08, 0.21])
@pytest.mark.parametrize("reported", ["unchanged", "partial", "missing", "normal"])
def test_grip_release_withdrawal_chain(before, reported):
    after = {"unchanged": before, "partial": before + 0.035, "missing": None, "normal": 0.975}[
        reported
    ]
    bot = Hand(after, before)
    bot.close()
    if reported == "normal":
        kitchen_common.let_go(bot, bot.p, bot.R)
        assert "move" in bot.calls[bot.calls.index("open") + 1 :]
    else:
        with pytest.raises(Unresolved):
            kitchen_common.let_go(bot, bot.p, bot.R)
        assert bot.calls[-1] == "open" and bot.release_unconfirmed
