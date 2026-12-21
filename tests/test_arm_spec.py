"""Robot-instance layout and synchronization regressions."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from cap_harness.contracts import ArmCommand, Pose, RobotAction, RobotState, Trajectory
from cap_harness.robosuite.codec import RobosuiteActionCodec, gripper_offsets
from cap_harness.vericap.programs.calibration import Possession, push_path
from cap_harness.vericap.programs.relations import LIBERO_ARM


def test_fixed_seven_and_six_plus_jaw():
    fixed = replace(LIBERO_ARM, gripper_indices=())
    six = replace(fixed, joints=fixed.joints[:-1], limits=fixed.limits[:-1], gripper_indices=(6,))
    specs = dict(primary=fixed, secondary=six)
    qs = {k: np.zeros(len(s.joints)) for k, s in specs.items()}
    state = RobotState(
        qs,
        qs,
        dict.fromkeys(specs, Pose([0, 0, 0], [1, 0, 0, 0], "base")),
        dict.fromkeys(specs, 1.0),
        "base",
        arm_specs=specs,
    )
    action = RobotAction(
        {"secondary": ArmCommand("joint_position", np.ones(6) * 0.02, 0.0, arm_spec=six)}
    )
    codec = RobosuiteActionCodec(
        tuple(specs), arm_action_dimensions=(7, 7), action_spec=(-np.ones(14), np.ones(14))
    )
    np.testing.assert_allclose(codec.encode(action, state), [0] * 7 + [0.4] * 6 + [1.0])
    robots = [
        SimpleNamespace(
            robot_model=SimpleNamespace(dof=n), gripper=SimpleNamespace(dof=7 - n), action_dim=7
        )
        for n in (7, 6)
    ]
    assert gripper_offsets(robots) == [13]
    assert Trajectory(
        np.zeros((1, 6)),
        0.05,
        state.joint_names["secondary"],
        "linear",
        False,
        state,
        arm="secondary",
    ).waypoints.shape == (1, 6)
    with pytest.raises(ValueError):
        ArmCommand("joint_position", np.zeros(7), arm_spec=six)


def test_handoff_and_geometry():
    state = Possession()
    assert not state.acquire("primary", both_pads=False, rise=0.05, drift=0.001)
    assert state.acquire("primary", both_pads=True, rise=0.05, drift=0.001)
    assert not state.handoff("primary", "secondary", receiver_supported=True, giver_clear=False)
    assert state.handoff("primary", "secondary", receiver_supported=True, giver_clear=True)
    path = push_path(np.zeros(3), [1.0, 0.0, 0.0], 0.1, 0.025, 0.01)
    np.testing.assert_allclose(path[3] - path[2], [0.1, 0, 0])


def test_ambiguous_channel_split_is_not_inferred_from_width():
    with pytest.raises(ValueError, match="ambiguous"):
        gripper_offsets([SimpleNamespace(action_dim=7, gripper=object())])
