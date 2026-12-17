"""Offline provider payload and independent fixed-model checks. No environment reset."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from cap_harness.api import CapApi
from cap_harness.contracts import PlanningScene, PointCloud, Pose, RobotState
from cap_harness.libero.adapter import LiberoAdapter
from cap_harness.panda_tools import panda_hand_from_tcp, panda_solver_pose
from cap_harness.providers.curobo.client import CuRoboProvider
from cap_harness.providers.pyroki.client import PyRokiProvider
from cap_harness.providers.wire import encode_numpy
from cap_harness.robosuite.adapter import RobosuiteAdapter

PROFILE = "CAP_HARNESS_TOOL_PROFILE"
BASE = "robot0_base"
TARGET = Pose([.6, .12, .28], [.5, .5, -.5, .5], BASE)
SECONDARY = np.diag([-1., -1., 1., 1.])
SECONDARY[0, 3] = 1.62


def _adapter(monkeypatch, *, wiping):
    adapter = RobosuiteAdapter()
    arms = ("primary",) if wiping else ("primary", "secondary")
    adapter._metadata = SimpleNamespace(arms=arms, robots=("Panda",) * len(arms))
    gripper_type = type("WipingGripper" if wiping else "PandaGripper", (), {})
    adapter._env = SimpleNamespace(robots=[
        SimpleNamespace(action_dim=7 if wiping else 8, gripper=gripper_type()) for _ in arms
    ])
    state = RobotState(
        joint_positions={a: np.zeros(7) for a in arms},
        joint_velocities={a: np.zeros(7) for a in arms},
        gripper_positions=dict.fromkeys(arms, 1.),
        end_effector_poses=dict.fromkeys(arms, TARGET),
        base_frame=BASE,
        embodiment="robosuite",
    )
    monkeypatch.setattr(adapter, "_primary_from_secondary", lambda: SECONDARY)
    monkeypatch.setattr(adapter, "get_robot_state", lambda: state)
    return adapter


def _provider(monkeypatch, backend):
    captured = {}
    provider = PyRokiProvider() if backend == "pyroki" else CuRoboProvider()

    def post(path, payload):
        captured.update(payload)
        if "targets" in payload:
            return {
                "joint_positions_base64": {a: encode_numpy(np.zeros((2, 7))) for a in payload["targets"]},
                "dt_s": .05,
            }
        return {
            "joint_positions": [0.] * (8 if backend == "pyroki" else 7),
            "position_error_m": 0., "orientation_error_rad": 0.,
        }

    monkeypatch.setattr(provider._http, "post_json", post)
    return provider, captured


def _joint8(z, yaw):
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_euler("z", yaw).as_matrix()
    matrix[2, 3] = z
    return matrix


def _expected(target, *, calibrated, wiping, libero=False):
    site_yaw = 0 if libero else -np.pi / 2
    if not calibrated:
        return target @ np.linalg.inv(_joint8(.030 if wiping else .100, site_yaw))
    sim = _joint8(.1065, 2 * np.arctan2(-.383, .924)) @ _joint8(.030 if wiping else .097, site_yaw)
    urdf = _joint8(.107, -np.pi / 4)
    return target @ np.linalg.inv(sim) @ urdf


@pytest.mark.parametrize("backend", ["pyroki", "curobo"])
@pytest.mark.parametrize(("arm", "wiping"), [("primary", False), ("secondary", False), ("primary", True)])
@pytest.mark.parametrize("profile", ["legacy", "calibrated"])
def test_robosuite_ik_single_tool_conversion(monkeypatch, backend, arm, wiping, profile):
    monkeypatch.setenv(PROFILE, profile)
    provider, wire = _provider(monkeypatch, backend)
    adapter = _adapter(monkeypatch, wiping=wiping)
    api = CapApi(adapter, ik_providers={backend: provider})
    assert api.solve_ik(TARGET, arm=arm, backend=backend).ok

    calibrated = profile == "calibrated"
    public = TARGET.as_matrix()
    if arm == "secondary" and (backend == "pyroki" or not calibrated):
        public = np.linalg.inv(SECONDARY) @ public
    if backend == "pyroki":
        vector = wire["target_pose_wxyz_xyz"]
        actual = Pose(vector[4:], vector[:4], BASE)
    else:
        encoded = wire["target"]
        actual = Pose(encoded["position"], encoded["quaternion_wxyz"], encoded["frame"])
        if arm == "secondary" and calibrated:
            assert actual.frame == BASE
            assert wire["model"] == "dual_panda"
            np.testing.assert_array_equal(wire["base_transforms"][arm], SECONDARY)
    np.testing.assert_allclose(actual.as_matrix(), _expected(public, calibrated=calibrated, wiping=wiping), atol=1e-12)


@pytest.mark.parametrize("profile", ["legacy", "calibrated"])
def test_curobo_synchronized_public_base(monkeypatch, profile):
    monkeypatch.setenv(PROFILE, profile)
    provider, wire = _provider(monkeypatch, "curobo")
    adapter = _adapter(monkeypatch, wiping=False)
    state = adapter.get_robot_state()
    targets = {"primary": TARGET, "secondary": Pose([1., .1, .2], [1., 0., 0., 0.], BASE)}
    result = provider.plan_synchronized_motion(
        state, targets, scene=PlanningScene(PointCloud([[.2, 0., .3]], frame=BASE)),
        context=adapter.get_planning_context(),
    )
    assert result.ok
    for arm, goal in targets.items():
        encoded = wire["targets"][arm]
        hand = Pose(encoded["position"], encoded["quaternion_wxyz"], encoded["frame"])
        if profile == "calibrated":
            expected = _expected(goal.as_matrix(), calibrated=True, wiping=False)
        else:
            expected = goal.as_matrix() @ _joint8(-.100, 0.)
        np.testing.assert_allclose(hand.as_matrix(), expected, atol=1e-12)


@pytest.mark.parametrize("profile", [None, "legacy", "calibrated"])
def test_libero_tool_and_sensor_conventions(monkeypatch, profile):
    if profile is None:
        monkeypatch.delenv(PROFILE, raising=False)
    else:
        monkeypatch.setenv(PROFILE, profile)
    adapter = LiberoAdapter.__new__(LiberoAdapter)
    monkeypatch.setattr(adapter, "_base_from_world", lambda: np.eye(4))
    raw = {"robot0_eef_pos": TARGET.position, "robot0_eef_quat": np.roll(TARGET.quaternion_wxyz, -1)}
    pose = adapter._end_effector_pose(raw)
    solver = panda_solver_pose(pose, "libero")
    expected = _expected(TARGET.as_matrix(), calibrated=profile == "calibrated", wiping=False, libero=True)
    np.testing.assert_allclose(solver.as_matrix(), expected, atol=1e-12)
    assert adapter.contact_graspnet_hand_to_tcp_m == .097
    if profile == "calibrated":
        monkeypatch.setattr(adapter, "_require_env", lambda: SimpleNamespace(sim=None))
        monkeypatch.setattr(adapter, "_body_transform", lambda sim, name: TARGET.as_matrix() @ _joint8(0., -np.pi/2))
        np.testing.assert_allclose(adapter._end_effector_pose({}).as_matrix(), pose.as_matrix(), atol=1e-12)
        np.testing.assert_allclose(solver.as_matrix() @ panda_hand_from_tcp("libero"), pose.as_matrix(), atol=1e-12)


def test_unsupported_tools_and_joint_targets_keep_their_frames(monkeypatch):
    monkeypatch.setenv(PROFILE, "calibrated")
    assert panda_solver_pose(TARGET, "yam_real") is TARGET
    assert CuRoboProvider._encode_target(np.arange(7), "robosuite")["joint_positions"] == list(range(7))
    with pytest.raises(ValueError, match="unknown simulated Panda tool"):
        panda_hand_from_tcp("libero", wiping=True)
