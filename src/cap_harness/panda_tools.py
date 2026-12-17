"""Fixed Panda tool transforms at the solver boundary for the pinned simulation models."""

from __future__ import annotations

from dataclasses import replace
import os

import numpy as np

from cap_harness.contracts import Pose
from cap_harness.geometry import (
    invert_transform,
    matrix_to_pose,
    quaternion_wxyz_to_matrix,
)

PANDA_HAND_TO_GRIP_M = 0.097
WIPE_HAND_TO_SITE_M = 0.015 + 0.015
LEGACY_HAND_TO_TCP_M = 0.100
# grippers/{panda_gripper,wiping_gripper}.xml mount the site at -90 degrees about Z.
HAND_FROM_SITE_ROTATION = np.array([[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]])


def calibrated_tools() -> bool:
    """Only an explicit host opt-in changes existing programs."""
    return os.environ.get("CAP_HARNESS_TOOL_PROFILE") == "calibrated"


def _link7_from_hand(distance_m: float, yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0., 0.], [s, c, 0., 0.], [0., 0., 1., distance_m], [0., 0., 0., 1.]])


# PyRoki panda_description and cuRobo franka_panda.urdf solve panda_hand.
_SOLVER_HAND = _link7_from_hand(0.107, -np.pi / 4)
# robosuite robots/panda/robot.xml right_hand uses a rounded MJCF quaternion.
_SIM_HAND = _link7_from_hand(0.1065, 2 * np.arctan2(-0.383, 0.924))


def panda_hand_from_tcp(embodiment: str, *, wiping: bool = False) -> np.ndarray:
    """Map public TCP coordinates into the URDF solver's panda_hand frame."""
    if embodiment not in {"robosuite", "libero"} or (wiping and embodiment != "robosuite"):
        raise ValueError("unknown simulated Panda tool")
    hand_from_tcp = np.eye(4)
    # LIBERO reports the grip-site position but the right_hand quaternion.
    if embodiment == "robosuite":
        hand_from_tcp[:3, :3] = HAND_FROM_SITE_ROTATION
    hand_from_tcp[2, 3] = WIPE_HAND_TO_SITE_M if wiping else PANDA_HAND_TO_GRIP_M
    return invert_transform(_SOLVER_HAND) @ _SIM_HAND @ hand_from_tcp


def panda_solver_pose(target: Pose, embodiment: str, *, wiping: bool = False) -> Pose:
    """Encode one public pose for IK or pose planning, in its supplied base."""
    if embodiment not in {"robosuite", "libero"}:
        return target
    if not calibrated_tools():
        # Legacy Robosuite already applied site rotation and any wipe correction.
        offset = np.array([0., 0., -LEGACY_HAND_TO_TCP_M])
        position = target.position + quaternion_wxyz_to_matrix(target.quaternion_wxyz) @ offset
        return replace(target, position=position)
    hand_from_tcp = panda_hand_from_tcp(embodiment, wiping=wiping)
    return matrix_to_pose(target.as_matrix() @ invert_transform(hand_from_tcp), frame=target.frame)
