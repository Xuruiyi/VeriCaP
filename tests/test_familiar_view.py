from types import SimpleNamespace

import numpy as np
import pytest

from cap_harness.contracts import Pose
from cap_harness.vericap.continuation import external_handle, initial_handle_visible
from cap_harness.vericap.contract_session import ContractSession
from cap_harness.vericap.release import Manifest
from cap_harness.vericap.task import task_declaration


def test_handle_gate_does_not_require_complete_width():
    ok = np.array([[0.621, 0.026, 0.170], [0.622, 0.035, 0.179], [0.625, 0.056, 0.185]])
    assert initial_handle_visible(ok, 750)
    assert not initial_handle_visible(ok, 72)
    assert not initial_handle_visible(ok - (0, 0, 0.03), 1400)
    assert not initial_handle_visible(None, 0)


@pytest.mark.parametrize("count", [0, 1, 2])
def test_unique_horizontal_bar_in_public_frame(count):
    rgb = np.full((180, 200, 3), 210, dtype=np.uint8)
    depth = np.full(rgb.shape[:2], 0.185)
    for i in range(count):
        rgb[10 + i * 60 : 28 + i * 60, 20:110] = 85
    camera = SimpleNamespace(
        rgb=rgb,
        depth_m=depth,
        intrinsics=np.diag([185, 185, 1]),
        camera_pose=Pose([0.58, 0, 0], [1, 0, 0, 0], "robot_base"),
    )
    point = external_handle(camera)
    if count == 1:
        assert np.allclose(point, [0.6089, 0.020, 0.185], atol=0.001)
    else:
        assert point is None


@pytest.mark.parametrize(
    ("child", "parent"), [("view_precision", "precision_close"), ("view_guarded", "guarded_close")]
)
def test_accepted_wrist_projection_follows_parent(child, parent):
    scope = "libero-pro:libero_90:28"
    declaration = task_declaration(scope)
    points = np.linspace([0.61, 0.034, 0.171], [0.625, 0.060, 0.185], 500)
    logs = []
    for profile in (parent, child):
        session = ContractSession(
            Manifest("study", scope, execution_profile=profile, strategy="reference"),
            declaration,
            SimpleNamespace(step_count=0, retain_diagnostics=False),
            2200,
            lambda *_: None,
        )
        session.home = Pose([0.4, 0, 0.26], [1, 0, 0, 0], "robot_base")
        session.node = "close_drawer"
        session.observations = {"handle": SimpleNamespace(points=points)}
        assert session.close_profile == parent and session.check_after_withdrawal
        log = []
        session.grip = lambda name: not log.append(name)
        session.execute = lambda poses, **kwargs: (
            not log.append([p.position.tolist() for p in poses])
        )
        session._withdraw_and_check = lambda stage, start, touch, movement, orientation: (
            not log.append(start.tolist())
        )
        assert session.articulate(session.stages[session.node])
        logs.append(log)
    assert logs[0] == logs[1]


def test_failed_reacquisition_stops_before_motion():
    scope = "libero-pro:libero_90:28"
    ctx = ContractSession(
        Manifest("study", scope, execution_profile="view_precision", strategy="reference"),
        task_declaration(scope),
        SimpleNamespace(step_count=0, retain_diagnostics=False),
        2200,
        lambda *_: None,
    )
    ctx.node = "close_drawer"
    ctx.home = Pose([0.4, 0, 0.26], [1, 0, 0, 0], "robot_base")
    ctx.observations = {"handle": SimpleNamespace(points=np.full((72, 3), 0.14))}
    seen = []

    def call(name, camera):
        seen.append(name)
        return SimpleNamespace(
            cameras={camera: SimpleNamespace(camera_pose=SimpleNamespace(frame="other"))}
        )

    ctx.call = call
    assert not ctx.articulate(ctx.stages[ctx.node])
    assert seen == ["get_observation"]
    assert ctx.failure["reason"] == "top_handle_geometry_unknown"
