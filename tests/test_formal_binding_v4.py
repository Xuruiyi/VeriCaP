"""Camera agreement and stationary support must fail closed before action."""
from types import SimpleNamespace

import numpy as np
import pytest

from cap_harness.vericap.libero40.kitchen_vision import Unresolved
from cap_harness.vericap.libero40.motion import kinematics
from cap_harness.vericap.libero40.vision import Frame
from cap_harness.vericap.programs import caddy_support as support


def wrist(q, focal_scale=1.):
    p, r, _ = kinematics(q)
    sensor = np.eye(4)
    sensor[:3, 3] = p + r @ [.05, 0., -.097]
    sensor[:3, :3] = r @ [[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]
    focal = 48/np.tan(np.deg2rad(75.)/2)*focal_scale
    return Frame.project(SimpleNamespace(
        rgb=np.ones((96, 128, 3), np.uint8), depth_m=np.full((96, 128), .30),
        intrinsics=np.array([[focal, 0., 64], [0., focal, 48], [0., 0., 1.]]),
        camera_pose=SimpleNamespace(as_matrix=lambda: sensor),
    ))


def test_old_camera_and_wrong_focal_length_are_not_interchangeable():
    q = np.array([0., -.16, .01, -2., .1, 2.1, .7])
    frame = wrist(q)
    assert support._mount(frame, q).shape == (96, 128)
    for wrong in (wrist(q, 1.01), wrist(q + .002)):
        with pytest.raises(Unresolved, match="extrinsics"):
            support._mount(wrong, q)


def test_matching_robot_tick_is_required_even_for_observation_only():
    frame = object()
    bot = SimpleNamespace(steps=2, observe=lambda *_: pytest.fail("stale request"))
    solver = SimpleNamespace(bot=bot, frame_step=1, frame=frame)
    with pytest.raises(Unresolved, match="current"):
        support.stationary_support(solver, SimpleNamespace(frame=frame), None, None)


def test_closed_hand_cannot_trigger_observation_only_branch():
    frame = object()
    bot = SimpleNamespace(q=np.zeros(7), steps=2, width=.30, grip=0.,
                          observe=lambda *_: pytest.fail("loaded wrist requested"))
    solver = SimpleNamespace(bot=bot, frame_step=2, protected_baselines={"book": np.zeros(3)}, frame=frame)
    with pytest.raises(Unresolved, match="open-hand"):
        support.stationary_support(solver, SimpleNamespace(frame=frame), None, None)


def test_sampling_has_center_and_boundary():
    radius = .0597
    d = np.linalg.norm(support.support_samples(radius), axis=1)
    assert d.min() == 0.
    assert np.isclose(d, radius).sum() >= int(2*np.pi*radius/.003)
    assert d.max() == pytest.approx(radius)
