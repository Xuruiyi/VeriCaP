"""Adversarial public observations identified by the independent physics review."""
from dataclasses import replace

import numpy as np
import pytest

from cap_harness.vericap.libero40.groceries import Package
from cap_harness.vericap.libero40.motion import down
from cap_harness.vericap.libero40.vision import Frame
from cap_harness.vericap.programs.solver_v5 import _matching_box_top
from cap_harness.vericap.programs.transfer_evidence import fit_jaw_end


def _face(expected, camera, top, height):
    main = camera == "agentview"
    origin = np.array([1., 0., .5] if main else [.7, .1, .35])
    y, z = np.meshgrid(np.linspace(-.017, .017, 24 if main else 30), np.linspace(top-height, top, 16))
    xyz = expected + np.stack([np.full_like(z, .037), y, z], axis=-1)
    return Frame(np.full_like(xyz, 100), xyz, np.linalg.norm(xyz-origin, axis=2), origin)


@pytest.mark.parametrize(("top", "height", "allow"), [
    (-.004, .016, True), (-.016, .016, False), (-.016, .009, False),
    (-.004, .009, False), (.005, .016, False),
])
def test_both_cameras_must_verify_the_height_and_the_top(top, height, allow):
    hand = np.array([.6, .1, .22])
    expected = hand + [-.024, 0., .011]
    part = Package("butter", "box", np.array([.4, 0., .04]), np.array([.074, .038]))
    for camera in ("agentview", "robot0_eye_in_hand"):
        frame = _face(expected, camera, top, height)
        fit = fit_jaw_end(frame, part, expected, hand, camera, down(np.pi/2), .0392)
        assert (fit is not None) is allow


def test_pads_alone_and_missing_depth_cannot_establish_a_face():
    hand = np.array([.6, .1, .22])
    expected = hand + [-.024, 0., .011]
    part = Package("butter", "box", np.array([.4, 0., .04]), np.array([.074, .038]))
    frame = _face(expected, "agentview", -.004, .016)
    edge = frame.xyz.copy()
    edge[3:-3, 3:-3] = 0.
    for false_face in (replace(frame, xyz=edge), replace(frame, depth=np.zeros_like(frame.depth))):
        assert fit_jaw_end(false_face, part, expected, hand, "agentview", down(np.pi/2), .0392) is None


def _lid(center, layout):
    x, y = np.meshgrid(np.linspace(-.039, .039, 40), np.linspace(-.021, .021, 24))
    xyz = np.stack((center+x, y, np.full_like(x, .02)), axis=2)
    if layout == "corners":
        xyz[(abs(x) < .010) | (abs(y) < .005)] = 0.
    if layout == "frame":
        xyz[(abs(x) < .025) & (abs(y) < .014)] = 0.
    if layout == "sparse":
        xyz[::5, ::5] = 0.
    return Frame(np.full_like(xyz, [25, 50, 150]), xyz, np.ones_like(x))


@pytest.mark.parametrize(("layout", "allow"), [("full", True), ("sparse", True), ("corners", False), ("frame", False)])
def test_outer_dimensions_alone_do_not_identify_a_lid(layout, allow):
    part = Package("food", "box", np.array([.30, 0., .02]), np.array([.078, .042]))
    assert _matching_box_top(_lid(.30, "full"), _lid(.55, layout), part,
                             np.array([.55, 0., 0.]), thickness=.02) is allow


def test_receiver_and_palm_hits_require_positive_rise_or_rejection():
    from cap_harness.vericap.programs.capabilities import libero_panda_capability
    from cap_harness.vericap.programs.geometry import plate_release_rise

    low = np.array([.55, .10, .04])
    high = low + [0., 0., .035]
    plate = low - [0., 0., .015]
    rotation = down(np.pi / 2)
    args = (high, low, rotation, .042, plate, .065, libero_panda_capability(),
            np.array([.078, .042]), .020, np.array([0., 0., .011]), .003)
    assert plate_release_rise(np.array([plate]), *args) == 0.
    # A rim point inside the receiver cannot be dropped from the sweep.
    rim = low + [0., .048, -.006]
    assert plate_release_rise(np.array([plate, rim]), *args) > 0.
    palm = low + [0., -.088, .032]
    assert plate_release_rise(np.array([plate, palm]), *args) > 0.
    assert plate_release_rise(np.array([plate, palm + [0., 0., .025]]), *args) is None
    assert plate_release_rise(np.array([plate, low + [0., 0., .026]]), *args) is None
