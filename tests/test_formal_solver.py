"""Counterexamples for public measurements and carried paths in the formal candidate."""
from dataclasses import replace
from types import SimpleNamespace as NS

import numpy as np
import pytest

from cap_harness.vericap.libero40.groceries import Package
from cap_harness.vericap.libero40.kitchen_vision import Circle, CupProfile
from cap_harness.vericap.libero40.motion import down
from cap_harness.vericap.libero40.vision import Frame
from cap_harness.vericap.programs.capabilities import libero_panda_capability
from cap_harness.vericap.programs.carried_planner import conservative_clearance
from cap_harness.vericap.programs.geometry import (
    cup_approach,
    fit_cylinder_bin,
    footprints,
    plate_finger_sweep,
    refine_bin_rim,
)
from cap_harness.vericap.programs.semantics import compile_program
from cap_harness.vericap.programs.solver_v5 import SolverV5, _matching_box_top


def _cup_frame():
    y, x = np.mgrid[0:40, 0:40]
    xyz = np.stack((np.full_like(x, .30, dtype=float), (x-20)*.0025, .16-y*.003), axis=-1)
    origin = np.array([1.1, 0., .54])
    depth = np.linalg.norm(xyz - origin, axis=2)
    rgb = np.full_like(xyz, [180, 0, 0], dtype=np.uint8)
    return Frame(rgb, xyz, depth, origin), Circle(np.array([.3, 0.]), .16, .045)


def _cover(frame, occlusion):
    depth = frame.depth.copy()
    depth[occlusion] -= .060
    origin = frame.camera_origin
    xyz = origin + (frame.xyz - origin) * (depth / frame.depth)[:, :, None]
    return replace(frame, xyz=xyz, depth=depth)


def test_protect_and_implicit_preservation_share_unchanged_opening(monkeypatch):
    frame, stationary = _cup_frame()
    moving = Circle(np.array([.55, .16]), .135, .04)
    monkeypatch.setattr(SolverV5, "_detect_mugs_all_colors", lambda *_: {"red": stationary, "white": moving})
    command = 'place("white_mug", "plate")'
    baselines = []
    for code in (command, command + '\nprotect("red_mug")'):
        log = []
        bot = NS(p=np.zeros(3), R=np.eye(3), steps=0, event=lambda name, **kw: log.append(name))
        solver = SolverV5(bot, compile_program(code, "put the white mug on the plate"), frame)
        solver.check_opening_protection()
        assert solver._explicit_protected_roles() == ["red_mug"]
        assert log.count("protection_baseline") == 1
        assert solver.cup_profiles["red_mug"].displacement(frame) is not None
        baselines.append(solver.protected_baselines["red_mug"])
    np.testing.assert_array_equal(*baselines)


def test_corner_shadow_does_not_certify_motion_missing_depth_or_another_colour():
    original, cup = _cup_frame()
    profile = CupProfile.bind(original, cup)
    rows, cols = profile.samples[0][0]
    cover = np.zeros(original.depth.shape, bool)
    cover[rows[:-28], cols[:-28]] = True
    y, x = rows[-28], cols[-28]
    cover[y-1, x] = False
    cover[y, x-1:x+2] = False
    cover[y-1, x+1] = True
    observed = _cover(original, cover)
    rgb = observed.rgb.copy()
    rgb[y, x] = [108, 0, 0]
    observed = replace(observed, rgb=rgb)
    assert np.allclose(profile.visible_upper_wall(observed), 0.)
    other = rgb.copy()
    other[y, x] = [108, 90, 0]
    assert profile.visible_upper_wall(replace(observed, rgb=other)) is None
    shifted = replace(observed, xyz=observed.xyz + [.004, 0., 0.])
    hidden = _cover(original, np.ones_like(cover))
    for bad in [shifted, hidden, replace(observed, depth=None), replace(observed, rgb=np.zeros_like(rgb))]:
        assert profile.displacement(bad) is None
        assert profile.visible_upper_wall(bad) is None


def test_approach_keeps_empty_crossing_above_rim_rays():
    frame, cup = _cup_frame()
    profile = CupProfile.bind(frame, cup)
    tool = libero_panda_capability().tool_envelope_m
    start = np.array([.55, -.20, .22])
    end = np.array([.53, .15, .19])
    entry = cup_approach([profile], start, end, tool)
    assert len(entry) == 2 and entry[0][2] == entry[1][2] > start[2]
    assert not cup_approach([profile], start, end * [1, -1, 1], tool)
    assert not cup_approach([], start, end, tool)


def _basket_scene(span):
    z = .16
    center = np.array([.5, .2, z])
    segments = []
    for axis in (0, 1):
        for sign in (-1., 1.):
            x = np.full(200, sign * span[axis] / 2)
            y = np.linspace(-.06, .06, len(x))
            cloud = np.column_stack((x, y, np.zeros_like(x)))
            if axis:
                cloud = cloud[:, [1, 0, 2]]
            segments.extend(cloud)
    xyz = np.array(segments).reshape(-1, 1, 3) + center
    return Frame(np.zeros_like(xyz), xyz, np.ones(xyz.shape[:2])), Package("bin", "bin", center, span - .002)


def test_cylinder_refit_respects_wall_error_and_the_first_measured_can():
    parts = [Package(name, "can", np.zeros(3), np.full(2, .065)) for name in ("a", "b")]
    frame, narrow = _basket_scene(np.array([.156, .170]))
    best = lambda basket: max(m for _, m in footprints(basket, parts, []))
    assert conservative_clearance(best(narrow))[0] < 0
    measured = fit_cylinder_bin(frame, narrow, parts, [])
    assert conservative_clearance(best(measured))[0] > 0
    assert fit_cylinder_bin(frame, measured, parts, []) is None
    assert fit_cylinder_bin(replace(frame, depth=None), narrow, parts, []) is None
    assert fit_cylinder_bin(frame, narrow, parts[:1], [(np.zeros(2), np.ones(2))]) is None
    centered = [(np.zeros(2), .0325)]
    assert not any(conservative_clearance(m)[0] > 0 for _, m in footprints(measured, parts[:1], centered))
    # An isolated external point on the thin rim is not a new wall.
    frame.xyz[65, 0, 0] -= .003
    assert np.allclose(measured.span, refine_bin_rim(frame, narrow).span)
    frame, narrow = _basket_scene(np.array([.148, .155]))
    measured = fit_cylinder_bin(frame, narrow, parts, [])
    assert conservative_clearance(best(measured))[0] < 0


def test_short_end_between_jaws_requires_two_separated_views_and_consistent_offsets():
    p = np.array([.6, .1, .22])
    part = Package("butter", "box", np.array([.6, .1, .04]), np.array([.074, .038]))
    grasp = part.top + [.024, 0., -.011]
    expected = p + part.top - grasp
    y, z = np.mgrid[-.017:.017:24j, -.020:-.004:16j]
    xyz = expected + np.stack((np.full_like(y, .037), y, z), axis=2)
    main = Frame(np.zeros_like(xyz), xyz, np.ones_like(y), np.array([1., 0., .5]))
    wrist = replace(main, camera_origin=np.array([.7, .1, .35]))
    views = {"agentview": main, "robot0_eye_in_hand": wrist}
    bot = NS(p=p, R=down(np.pi/2), steps=0, width=.49, grip=0., observe=views.get, event=lambda *a, **k: None)
    solver = SolverV5(bot, compile_program('put_in("butter","basket")', "put the butter in the basket"), main)

    def fit():
        return solver._check_package_load(part, grasp, None, None, bot.R)

    assert np.allclose(fit(), 0.)
    assert solver.carried_fit.camera == "paired_jaw_end"
    for invalid in [main, replace(wrist, xyz=xyz + [.005, 0, 0]), replace(wrist, depth=None),
                    replace(wrist, xyz=xyz - [0, 0, .06]), replace(wrist, xyz=xyz * [1, 1, 0])]:
        views["robot0_eye_in_hand"] = invalid
        assert fit() is None
        assert solver.recovery_barrier() == "payload_unresolved"
    views["robot0_eye_in_hand"] = wrist
    bot.width = .82
    assert fit() is None


def test_wrist_lid_must_corroborate_the_free_edge_and_fill_the_surface():
    from cap_harness.vericap.programs.transfer_evidence import LoadFit, confirm_opposite_lid

    hand = np.array([.6, .1, .22])
    expected = hand + [-.025, 0., .006]
    part = Package("box", "box", expected, np.array([.074, .038]))
    x, y = np.mgrid[-.037:.009:72j, -.019:.019:32j]
    xyz = expected + np.stack((x, y, x * .015), axis=-1)
    main = np.array([1.10, 0., .6])
    wrist = Frame(np.zeros_like(xyz), xyz, np.ones_like(x), hand + [0., 0., .1])
    end = LoadFit(np.zeros(3), .003, "agentview", 310)

    def fit(frame):
        return confirm_opposite_lid(frame, part, expected, hand, down(np.pi/2), end, main)

    assert np.array_equal(fit(wrist).correction(), np.zeros(3))
    for bad in (replace(wrist, depth=np.where(abs(y) > .010, 1., 0.)),
                replace(wrist, camera_origin=main), replace(wrist, depth=None),
                replace(wrist, xyz=xyz + [.006, 0., 0.]), replace(wrist, xyz=xyz - [0., 0., .005])):
        assert fit(bad) is None


def test_open_drawer_approach_rejects_neighbor_under_finger_shoulder():
    from cap_harness.vericap.libero40.bowls import _rail_clear

    touch = np.zeros(3)
    pre = np.array([0., 0., -.080])
    adjacent = np.array([[.0, .060, -.033]])
    assert not _rail_clear(adjacent, touch, pre, np.eye(3))
    assert _rail_clear(adjacent + [.04, 0., 0.], touch, pre, np.eye(3))


def test_alternate_bin_entry_keeps_the_other_package_and_wall_clear():
    from cap_harness.vericap.programs.geometry import revised_bin_entries
    from cap_harness.vericap.programs.transfer_evidence import LoadFit

    basket = Package("basket", "bin", np.array([.5, .2, .14]), np.array([.16, .168]))
    box = Package("juice", "carton", np.array([.6, .1, .14]), np.array([.055, .06]))
    bottle = Package("dressing", "bottle", np.array([.5, .1, .14]), np.array([.03, .03]))
    pending = [box]
    fit = LoadFit(None, .012, "main", 90)
    planned = np.array([0., -.037])
    candidates = list(revised_bin_entries(basket, bottle, planned, pending, [], fit))
    assert candidates
    for shift in candidates:
        assert np.linalg.norm(shift) <= .016
        assert np.all(abs(planned + shift[:2]) + .022 + fit.error_m <= basket.span / 2 - .014)
    current = np.array([0., .027])
    fit = LoadFit(np.zeros(3), .004, "main", 90)
    occupied = [(np.array([.009, -.035]), np.full(2, .022))]
    # Moving inward with no free space left is not a solution.
    assert not list(revised_bin_entries(basket, box, current, [], occupied, fit))
    occupied[0][0][1] -= .002
    shifts = list(revised_bin_entries(basket, box, current, [], occupied, fit))
    assert shifts and all(shift[1] < 0 for shift in shifts)
    assert all(np.max(abs(current + shift[:2] - occupied[0][0])) > .054 + .007 for shift in shifts)


@pytest.mark.parametrize(("size", "height", "expected"), [((.078, .042), .021, True),
                                                           ((.020, .020), .021, False),
                                                           ((.078, .042), .075, False),
                                                           ((.020, .020), .075, False)])
def test_same_colour_patch_must_match_measured_lid_and_height(size, height, expected):
    def patch(x, span, z):
        a, b = np.mgrid[-.5:.5:20j, -.5:.5:10j]
        xyz = np.stack((a*span[0]+x, b*span[1], np.full_like(a, z)), axis=-1)
        return NS(xyz=xyz, rgb=np.full_like(xyz, [25, 50, 150]))
    item = Package("box", "box", np.array([.3, 0., .02]), np.array([.078, .042]))
    before = patch(.3, item.span, .02)
    after = patch(.55, size, height)
    assert _matching_box_top(before, after, item, np.array([.55, 0., 0.]), thickness=.02) is expected


def test_raised_obstacle_on_open_vertical_retreat_is_not_the_receiver():
    cap = libero_panda_capability()
    c, s = np.cos(.35), np.sin(.35)
    rot = np.array([[0., 1., 0.], [c, 0., -s], [-s, 0., -c]])
    low = np.array([.4, .1, .03])
    high = low + [0., 0., .035]
    plate = low - [0., .024, .015]
    args = (high, low, rot, .042, plate, .063, cap)
    obstacle = low + [.050, .003, .009]
    assert plate_finger_sweep(np.array([obstacle]), *args)["obstacles"] == 1
    assert plate_finger_sweep(np.array([plate]), *args)["obstacles"] == 0
    assert plate_finger_sweep(np.empty((0, 3)), *args) is None
    assert plate_finger_sweep(np.array([plate]), *args[:-1], replace(cap, envelope_source="other")) is None
