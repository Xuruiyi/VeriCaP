"""Public, procedural RGB-D. No resets, policy service, or simulator state."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from cap_harness.vericap.libero40.kitchen_vision import Scene, Unresolved
from cap_harness.vericap.libero40.vision import Frame
from cap_harness.vericap.programs import public_binding as binding
from cap_harness.vericap.programs.capabilities import libero_panda_capability
from cap_harness.vericap.programs.semantics import compile_program, rule_baseline_v5, verify_program
from cap_harness.vericap.programs.solver_v5 import SolverBlocked, SolverV5

LEFT = "put the left moka pot on the stove"
RIGHT = "set the right coffee pot on the cooktop"
CUP = "put the yellow and white mug to the right of the caddy"
BOOK = "put the book in the back compartment of the caddy"
BOTH = BOOK + " and " + CUP


def plan(text):
    return compile_program(rule_baseline_v5(text), text)


@pytest.mark.parametrize("a,b", [
    (LEFT, "set the left coffee pot on the cooktop"),
    (RIGHT, "place the right moka pot on the stove"),
    (CUP, "set the white and yellow mug to the right of the desk caddy"),
    (BOTH, "place the black book in the rear compartment of the caddy and " + CUP),
])
def test_equivalence_preserves_obligations_and_requires_ik(a, b):
    first, second = plan(a), plan(b)
    assert [g.key for g in first.goals] == [g.key for g in second.goals]
    assert first.protect == second.protect
    cap = replace(libero_panda_capability(), path_planner=None, ik_solver=None)
    assert not verify_program(rule_baseline_v5(a), a, capability=cap).ok_to_execute


@pytest.mark.parametrize("text,code", [
    (LEFT, rule_baseline_v5(RIGHT)),
    (RIGHT, 'place("moka_pot", "stove")'),
    (LEFT, 'place("moka_pot#1", "stove")'),
    (LEFT, 'protect("moka_pot[left]")\n' + rule_baseline_v5(LEFT)),
    (RIGHT, 'protect("moka_pot")\n' + rule_baseline_v5(RIGHT)),
    ("put both moka pots on the stove", rule_baseline_v5(LEFT)),
    (BOTH, rule_baseline_v5(CUP)),
    (BOTH, rule_baseline_v5(BOOK)),
    (CUP, 'place_left_of("yellow_white_mug", "caddy")'),
    (CUP, 'place_right_of("yellow_white_mug", "back_compartment")'),
    (CUP, 'place_right_of("red_mug", "caddy")'),
])
def test_wrong_or_missing_obligation(text, code):
    assert not verify_program(code, text).ok_to_execute


@pytest.mark.parametrize("text", [
    "put the nearest moka pot on the stove",
    "put the left moka pot on the plate",
    "put both left moka pots on the stove",
    "put the left moka pot on the stove without moving the left moka pot",
    "put the mug on the caddy",
    "put the book in the caddy",
    "put the mug to the right of the plate",
    "put the butter to the right of the caddy",
])
def test_no_new_unbound_pairings(text):
    assert not verify_program(rule_baseline_v5(text), text).ok_to_execute


def table():
    x, y = np.mgrid[.2:.85:.002, -.42:.42:.002]
    z = np.zeros_like(x)
    return Frame(np.full((*x.shape, 3), [120, 90, 70], np.uint8), np.dstack((x, y, z)), np.ones_like(x))


def patch(f, mask, height, color):
    f.xyz[:, :, 2][mask] = height
    f.rgb[mask] = color


def pots(centers=((.68, .05), (.56, .25)), *, lit=True):
    f = table()
    x, y, _ = f.xyz.transpose(2, 0, 1)
    dx, dy = x - .32, y + .18
    patch(f, np.hypot(dx, dy) < .044, .021, 22)
    patch(f, (abs(dx) < .036) & (abs(dy) < .011), .055, 22)
    patch(f, np.hypot(dx - .152, dy) < .061, .028, [245, 32, 30] if lit else 130)
    for cx, cy in centers:
        r = np.hypot(x - cx, y - cy)
        base = .028 if cy < 0 else 0.
        patch(f, r < .04, base + .132, 215)
        patch(f, r < .008, base + .149, 20)
        patch(f, (abs(x - cx) < .008) & (abs(y - cy + .069) < .012), base + .12, 20)
    return f


def caddy_frame(mug=(.68, 0.), *, dx=0., dy=0., occupied=False):
    f = table()
    x, y, _ = f.xyz.transpose(2, 0, 1)
    u, v = x - .38 - dx, y + .14 - dy
    walls = ((abs(u + .067) < .007) & (abs(v) < .21))
    walls |= ((abs(u) < .07) & (abs(v - .205) < .005))
    walls |= ((abs(u - .067) < .007) & (v > .07) & (v < .21))
    patch(f, walls, .177, [36, 25, 24])
    patch(f, abs(np.hypot(x - mug[0], y - mug[1]) - .046) < .003, .111, [180, 165, 47])
    if occupied:
        patch(f, (abs(u) < .023) & (abs(v - .31) < .031), .054, 130)
    return f


def session(text, f):
    bot = SimpleNamespace(p=np.zeros(3), R=np.eye(3), steps=0, limit=2200,
                          observe=lambda: f, event=lambda *_a, **_kw: None)
    return SolverV5(bot, plan(text), f)


@pytest.mark.parametrize("text,y", [(LEFT, .05), (RIGHT, .25)])
def test_opposite_binding_stays_fixed_during_lift_and_on_release(text, y, monkeypatch):
    f = pots()
    old = Scene.pots
    monkeypatch.setattr(Scene, "pots", lambda s: list(reversed(old(s))))
    s = session(text, f)
    s.check_opening_protection()
    pair = s.fixtures["pot_pair"]
    assert pair.source[1] == pytest.approx(y, abs=.003)
    assert pair.other[1] == pytest.approx(.30 - y, abs=.003)
    assert np.allclose(next(iter(s.protected_baselines.values())), pair.other)
    after = pots([pair.other[:2], pair.burner[:2]])
    s.bot.observe = lambda: after
    s.bot.steps = 1
    s.monitor_control()
    assert pair.landing(Scene(after))[:2] == pytest.approx(pair.burner[:2], abs=.003)
    with pytest.raises(Unresolved):
        pair.landing(Scene(pots([pair.other[:2]])))
    with pytest.raises(Unresolved):
        pair.grasp(Scene(after))


def test_implicit_and_explicit_complement_have_same_baseline():
    p = plan(LEFT)
    assert p.protect == plan(LEFT + " without moving the right moka pot").protect
    assert "preserve:moka_pot[right]" in p.protect
    assert "preserve:moka_pot[right]" not in plan("put both moka pots on the stove").protect


@pytest.mark.parametrize("centers", [
    [(.41, .04)], [(.32, .12), (.65, .128)], [(.41, .06), (.65, .17), (.53, .34)]
])
def test_missing_tied_or_extra_pots_stop_before_open(centers):
    s = session(LEFT, pots(centers))
    with pytest.raises(SolverBlocked):
        s.check_opening_protection()
    assert s.bot.steps == 0


def test_monitor_rejects_lost_depth_and_stores_displacement():
    s = session(LEFT, pots())
    s.check_opening_protection()
    s.bot.observe = lambda: pots([(.56, .278)])
    s.bot.steps = 1
    with pytest.raises(SolverBlocked) as err:
        s.monitor_control()
    assert err.value.category == "protection_violated"
    assert s.protection_losses["moka_pot[right]"] == 1
    s = session(LEFT, pots())
    s.check_opening_protection()
    lost = pots()
    lost.depth[lost.xyz[:, :, 1] > .14] = 0.
    s.bot.observe = lambda: lost
    s.bot.steps = 1
    with pytest.raises(SolverBlocked) as err:
        s.monitor_control()
    assert err.value.category == "insufficient_evidence"
    assert s.protection_gap == ("moka_pot[right]", 1)


def test_missing_burner_and_contradictory_depth_refused():
    with pytest.raises(SolverBlocked):
        session(LEFT, pots(lit=False)).check_opening_protection()
    for text, f in [(RIGHT, pots()), (CUP, caddy_frame())]:
        f.depth[:] = 0.
        with pytest.raises(SolverBlocked):
            session(text, f).check_opening_protection()


def test_target_moves_with_rim_and_requires_support_clearance_and_book_if_named():
    origins = []
    for offset in (0., .055):
        f = caddy_frame(dx=offset, dy=offset)
        s = session(CUP, f)
        s.check_opening_protection()
        scene = Scene(f)
        cup = scene.mugs()["yellow"]
        anchor, target = binding.adjacent_target(s, scene, cup)
        assert target[1] > anchor.edge_y + cup.radius + .04
        origins.append(target)
        after = Scene(caddy_frame(mug=target[:2], dx=offset, dy=offset))
        placed = after.mugs()["yellow"]
        assert binding.adjacent_effect(after, cup, placed, anchor, target)[0] is True
        elevated = replace(placed, z=placed.z + .04)
        assert not binding.adjacent_effect(after, cup, elevated, anchor, target)[0]
        wrong = replace(placed, xy=anchor.center[:2])
        assert not binding.adjacent_effect(after, cup, wrong, anchor, target)[0]
        assert binding.adjacent_effect(scene, cup, placed, anchor, target)[0] is None
    assert origins[1] - origins[0] == pytest.approx([.055, .055, 0.], abs=.003)
    for text, f in [(BOTH, caddy_frame()), (CUP, caddy_frame(occupied=True))]:
        with pytest.raises(SolverBlocked):
            session(text, f).check_opening_protection()


def test_empty_rear_wall_or_small_patch_cannot_substitute_for_edge():
    f = table()
    fixture = SimpleNamespace(bay=np.array([.38, -.14, 0.]), divider=.105, rim=.18)
    x, y, _ = f.xyz.transpose(2, 0, 1)
    patch(f, (abs(x - .349) < .007) & (abs(y + .14) < .06), .15, 125)
    patch(f, (abs(x - .39) < .01) & (abs(y + .14) < .012), .15, 125)
    with pytest.raises(Unresolved):
        binding._slot_edge(Scene(f), fixture)
    patch(f, (abs(x - .39) < .011) & (abs(y + .14) < .054), .15, 125)
    assert binding._slot_edge(Scene(f), fixture) == pytest.approx([.39, -.14, .15], abs=.003)


def test_release_requires_current_open_evidence():
    bot = SimpleNamespace(steps=150, width=.98, release_verified_at=128, last_open_step=111)
    assert binding.released(bot, 100)
    assert not binding.released(bot, 120)
    bot.release_pending = True
    assert not binding.released(bot, 100)
