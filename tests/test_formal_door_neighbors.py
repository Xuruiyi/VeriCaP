"""Public stand-ins for the implicit protection contract around a hinged leaf."""

from dataclasses import replace
from types import SimpleNamespace as NS

import numpy as np
import pytest

from cap_harness.vericap.programs import solver_v5 as sv
from cap_harness.vericap.programs.semantics import compile_program, rule_baseline_v5

PLACE = "put the white mug in the microwave and close it"


def setup(monkeypatch, text=PLACE, *, explicit=False):
    plan = compile_program(rule_baseline_v5(text), text)
    if explicit:
        plan = replace(plan, protect=(*plan.protect, "preserve:yellow_white_mug"))
    frame = NS(xyz=np.ones((2, 3, 3)), depth=np.ones((2, 3)))
    events = []
    bot = NS(p=np.zeros(3), R=np.eye(3), steps=0, observe=lambda *_: frame,
             event=lambda event, **kw: events.append(dict(event=event, **kw)))
    cups = {"white": NS(xy=np.array([.62, .01]), z=.126, radius=.045),
            "yellow": NS(xy=np.array([.32, -.13]), z=.112, radius=.051)}
    monkeypatch.setattr(sv, "Scene", lambda _: frame)
    monkeypatch.setattr(sv.SolverV5, "_detect_mugs_all_colors", lambda self, _: cups)
    monkeypatch.setattr(sv.CupProfile, "bind", lambda *_: None)
    return sv.SolverV5(bot, plan, frame), cups, events


@pytest.mark.parametrize("explicit", [False, True])
def test_one_opening_baseline_detects_a_transient_before_completion(monkeypatch, explicit):
    s, cups, events = setup(monkeypatch, explicit=explicit)
    s.check_opening_protection()
    role = "yellow_white_mug"
    assert set(s.protected_baselines) == {role}
    assert sum(e["event"] == "protection_baseline" for e in events) == 1
    s.bot.steps = 1
    cups["white"].xy[0] -= .05
    s.monitor_control()
    s.bot.steps = 2
    cups["yellow"].xy[0] += .019
    with pytest.raises(sv.SolverBlocked, match="protection violated"):
        s.monitor_control()
    cups["yellow"].xy[0] -= .019
    assert s.protection_losses == {role: 2}
    with pytest.raises(sv.SolverBlocked, match="prior protection loss"):
        s.execute()


def test_missing_neighbor_cannot_be_forgotten_after_open(monkeypatch):
    s, cups, _ = setup(monkeypatch)
    s.check_opening_protection()
    del cups["yellow"]
    s.bot.steps = 1
    with pytest.raises(sv.SolverBlocked, match="unobserved"):
        s.monitor_control()
    assert s.recovery_barrier() == "protection_unverified"


def test_only_target_does_not_create_phantom_neighbor(monkeypatch):
    s, cups, _ = setup(monkeypatch)
    del cups["yellow"]
    s.check_opening_protection()
    assert not s.stationary_mugs and not s.protected_baselines


def test_ambiguous_inventory_stops_before_motion(monkeypatch):
    s, _, _ = setup(monkeypatch)

    def ambiguous(_):
        raise sv.Unresolved("ambiguous mug colour")

    monkeypatch.setattr(s, "_detect_mugs_all_colors", ambiguous)
    with pytest.raises(sv.SolverBlocked, match="ambiguous"):
        s.check_opening_protection()
    assert s.bot.steps == 0


def test_standalone_close_has_no_authorized_payload(monkeypatch):
    s, _, _ = setup(monkeypatch, "close the microwave")
    s.check_opening_protection()
    assert set(s.protected_baselines) == {"white_mug", "yellow_white_mug"}


def test_visible_loop_blocks_sweep_when_cylinder_is_clear():
    events = []
    bot = NS(event=lambda name, **fields: events.append((name, fields)))
    oven = NS(hinge=np.zeros(2), door=np.array([.20, 0.]))
    cup = NS(xy=np.array([.11, .082]), z=.115, radius=.04)
    xyz = np.array([[[.11, .022, .068], [.11, .034, .070]]])
    scene = NS(x=xyz[..., 0], y=xyz[..., 1], z=xyz[..., 2], table=0., room=np.ones((1, 2), bool), xyz=xyz)
    with pytest.raises(sv.SolverBlocked, match="visible protrusion"):
        sv._check_door_clearance(bot, scene, oven, cup, -1.5)
    assert events[0][1]["margin"] > 0 and events[1][1]["margin"] < 0
    scene.room[0, 0] = False
    sv._check_door_clearance(bot, scene, oven, cup, -1.5)


def test_extra_opening_does_not_reserve_a_return_to_closed():
    offset = np.array([.204, -.207])
    assert sv.swing_margin(offset, .050, .228, -2.06, end_angle=-1.44) > .09
    assert sv.swing_margin(offset, .050, .228, -2.06) < 0
    assert sv.swing_margin(np.array([-.03, -.18]), .050, .228, -2.06, end_angle=-1.44) < 0
