from types import SimpleNamespace

import numpy as np
import pytest

from cap_harness.vericap.libero40 import kettle_release as release
from cap_harness.vericap.libero40.kitchen_vision import Unresolved
from cap_harness.vericap.libero40.motion import ReleaseUnconfirmed


@pytest.mark.parametrize("sign", [-1., 1.])
def test_second_handle_opens_away_from_first_vessel(sign):
    center = np.array([.4, .03, .15])
    direction = np.array([0., sign*.07, -.04])
    first, second = release.landing_pair((center, center+direction))
    assert np.dot(first, direction[:2]) < 0 < np.dot(second, direction[:2])
    assert np.linalg.norm(second+direction[:2]-first) > .14
    with pytest.raises(Unresolved):
        release.landing_pair((center, center))


def lid(angle=0., shift=0., valid=True):
    y, x = np.mgrid[-.05:.05:.001, -.05:.05:.001]
    r = np.hypot(x, y)
    z = np.where(r < .006, .154, .137 + np.tan(np.deg2rad(angle))*y)
    rgb = np.broadcast_to(np.where(r < .006, 12, 180)[:, :, None], (*x.shape, 3)).astype(np.uint8)
    return SimpleNamespace(rgb=rgb, xyz=np.stack([x, y+shift, z], axis=-1),
                           depth=np.full_like(z, float(valid)))


def test_release_sensor_measures_pose_and_rejects_missing_depth():
    center, angle = release.lid_pose(lid(5., .008), np.zeros(3))
    assert abs(angle-5.) < .01 and abs(center[1]-.008) < .001
    with pytest.raises(Unresolved):
        release.lid_pose(lid(valid=False), np.zeros(3))


def test_suspended_knob_correction_does_not_relax_seated_checks():
    frame = lid()
    frame.xyz[:, :, 2] -= .019
    with pytest.raises(Unresolved, match="missing distinct"):
        release.lid_pose(frame, np.zeros(3))
    center, tilt = release.lid_pose(frame, np.zeros(3), suspended=True)
    assert center[2] == pytest.approx(.135)
    assert abs(tilt) < .01


class Grip:
    width = .18
    empty_opening = .98
    release_unconfirmed = False

    def __init__(self, frames):
        self.frames = iter(frames)
        self.observed = []
        self.after_control = lambda: self.observed.append(True)

    def observe(self):
        return next(self.frames)

    def event(self, *_args, **_kw):
        pass

    def hold(self, ticks):
        assert ticks == 4

    def open(self, n, *, settle):
        assert settle
        for _ in range(n):
            self.after_control()
        self.width = .98


@pytest.mark.parametrize("bad", [lid(10.), lid(0., .022), lid(valid=False)])
def test_transient_gap_cannot_be_erased_by_a_stable_endpoint(bad):
    bot = Grip([lid()]*5 + [bad] + [lid()]*13)
    prior = bot.after_control
    with pytest.raises(ReleaseUnconfirmed):
        release.unload(bot, np.zeros(3))
    assert bot.release_unconfirmed and bot.after_control is prior and len(bot.observed) == 5


def test_full_opening_observed_and_existing_monitor_preserved():
    bot = Grip([lid(2.)]*19)
    prior = bot.after_control
    release.unload(bot, np.zeros(3))
    assert not bot.release_unconfirmed and bot.after_control is prior and len(bot.observed) == 18


@pytest.mark.parametrize(("end", "expected", "ok"), [
    ([.91, .926], 18, True),
    ([.91, .92, .923, .925], 20, True),
    ([.89, .89], 18, False),
    ([.88, .897], 18, False),
    ([.91, .919, .919], 19, False),
    ([.92, .919], 18, False),
    ([.91, .911, .912, .913, .914, .915, .916, .917], 24, False),
])
def test_near_open_motion_has_fixed_wrist_and_bounded_time(end, expected, ok):
    from cap_harness.vericap.libero40.motion import Robot, release_for_retreat

    bot = object.__new__(Robot)
    bot.width, bot.grip, bot.empty_opening = .18, 0., 1.
    bot.steps, bot.limit = 0, 26
    bot.q, bot.p = np.zeros(7), np.zeros(3)
    bot.release_pending, bot.release_unconfirmed, bot.release_verified_at = False, False, -1
    bot.last_open_step = 1
    bot._emit = lambda _record: None
    readings = iter([.5]*16 + end)

    def tick(q, grip):
        assert grip == 1. and not q.any()
        bot.steps += 1
        bot.q += .001
        bot.width = next(readings)

    bot.step = tick
    assert release_for_retreat(bot, empty=1., ticks=18, settle=True) == ok
    assert bot.steps == expected and bot.release_unconfirmed is (not ok)


@pytest.mark.parametrize(("neighbor", "outcome"), [
    ((-.088, -.051), "shift"),
    ((.088, .040), "clear"),
    ((-.060, -.070), "blocked"),
])
def test_swept_jaw_keeps_distance_to_a_visible_neighbor(neighbor, outcome):
    from cap_harness.vericap.libero40.kitchen_common import turn
    from cap_harness.vericap.libero40.motion import down
    from cap_harness.vericap.programs.capabilities import libero_panda_capability

    view = lid()
    view.xyz[:, :, :2] += np.array(neighbor)
    r = np.linalg.norm(view.xyz[:, :, :2] - neighbor, axis=-1)
    view.depth[r > .042] = 0.
    args = (view, np.zeros(3), np.array([0., -.070, .11]), turn("x", 49.)@down(),
            .20, .18, libero_panda_capability())
    if outcome == "blocked":
        with pytest.raises(Unresolved):
            release.neighbor_clearance(*args)
    else:
        shift = release.neighbor_clearance(*args)
        assert np.linalg.norm(shift) < .019
        if outcome == "shift":
            assert shift[0] > 0
        else:
            assert not shift.any()


def test_covering_the_seated_pot_does_not_free_its_space():
    from cap_harness.vericap.libero40.kitchen_common import turn
    from cap_harness.vericap.libero40.motion import down
    from cap_harness.vericap.programs.capabilities import libero_panda_capability

    seen = lid()
    near = np.array([-.088, -.051])
    seen.depth[np.linalg.norm(seen.xyz[:, :, :2], axis=-1) > .042] = 0.
    seen.xyz[:, :, :2] += near
    prior = release.prior_envelope(seen, near, 0.)
    args = (lid(), np.zeros(3), np.array([0., -.070, .11]), turn("x", 49.)@down(),
            .20, .18, libero_panda_capability())
    assert not release.neighbor_clearance(*args).any()
    assert release.neighbor_clearance(*args, prior)[0] > 0
    with pytest.raises(Unresolved):
        release.prior_envelope(lid(valid=False), near, 0.)


def test_pot_sweep_uses_public_dimensions_without_importing_the_planner():
    from cap_harness.vericap.libero40.finger_sweep import plate_finger_sweep
    from cap_harness.vericap.programs import geometry
    from cap_harness.vericap.programs.capabilities import libero_panda_capability

    cap = libero_panda_capability()
    assert geometry.plate_finger_sweep is plate_finger_sweep
    assert release.jaw_geometry(SimpleNamespace()) == (cap.envelope_source, cap.gripper_span_m)
    assert release.jaw_geometry(SimpleNamespace(capability=cap)) == release.PANDA_JAWS
    with pytest.raises(Unresolved):
        release.jaw_geometry(SimpleNamespace(arm_spec=cap.arm_spec))
    with pytest.raises(Unresolved):
        release.jaw_geometry(SimpleNamespace(capability=SimpleNamespace(envelope_source="unverified")))
