from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from test_api import FakeAdapter
import vericap_contact_panel as panel

from cap_harness.api import CapApi
from cap_harness.contracts import Pose
from cap_harness.vericap import mechanisms
from cap_harness.vericap.continuation import external_handle, nested_bottom_offset, track_segment


def test_backplane_supported_bar():
    depth = np.full((120, 300), 0.185)
    rgb = np.full((*depth.shape, 3), 210, dtype=np.uint8)
    camera = SimpleNamespace(
        depth_m=depth,
        rgb=rgb,
        intrinsics=np.diag([185, 185, 1]),
        camera_pose=Pose([0.5, 0, 0], [1, 0, 0, 0], "robot_base"),
    )
    rgb[20:37, 100:190] = 80
    assert external_handle(camera, separate_rail=True) is None
    rgb[37:53, 110:117] = 80
    rgb[50:54, 35:144] = 80
    assert external_handle(camera, separate_rail=True) is None
    rgb[50:54, 144:255] = 80
    assert external_handle(camera) is None
    assert external_handle(camera, separate_rail=True) is not None
    rgb[20:37, 200:290] = 80
    rgb[50:54, 255:300] = 80
    rgb[20:37, 0:90] = 80
    # Without a uniquely supported bar, abstain.
    rgb[20:37] = 80
    assert external_handle(camera, separate_rail=True) is None
    depth[:] = np.nan
    assert external_handle(camera, separate_rail=True) is None


def test_bottom_only_from_aligned_nested_rims():
    original = np.array([[0, 0, 0.025], [0.04, 0.05, 0.05], [0.092, 0.09, 0.068]])
    nested = original + [0, 0, 0.018]
    assert nested_bottom_offset(original, nested) == pytest.approx(0.018)
    assert nested_bottom_offset(original, nested + [0.021, 0, 0]) is None
    assert nested_bottom_offset(original, nested + [0, 0, 0.010]) is None
    assert nested_bottom_offset(original, None) is None
    for arm in ("nested_base", "nested_slow", "nested_soft"):
        assert track_segment(arm, "nested_lift")
        assert not track_segment(arm, "nested_lower")
    assert track_segment("drawer_lift", "drawer_lift")
    assert not track_segment("drawer_lift", "drawer_lower")


@pytest.mark.parametrize(
    "limit", [(0, -0.01), (0, 0.051), (0.1,), (0.1, np.nan), (0.1, False), "x"]
)
def test_invalid_descent_limit_issues_nothing(limit):
    adapter = FakeAdapter()
    assert not CapApi(adapter).move_to_joints(np.ones(7), descent_limit=limit).ok
    assert not adapter.executed


def test_descent_limit_uses_measured_height_and_scales_together():
    adapter = FakeAdapter()
    api = CapApi(adapter)
    goal = np.arange(7) * 0.01
    assert api.move_to_joints(goal, descent_limit=(0.02, 0.018), tolerance=0.001).ok
    np.testing.assert_allclose(adapter.executed[0].arms["primary"].target, goal * 0.3)
    assert len(adapter.executed) == 4
    assert api.move_to_joints(-goal, descent_limit=(-0.01, 0.018)).ok
    assert len(adapter.executed) == 5


def test_transfer_requires_complete_distinct_and_causal_evidence(monkeypatch):
    monkeypatch.setattr(mechanisms, "verdict", lambda r: r["passed"])
    monkeypatch.setattr(mechanisms, "segment_effect", lambda a, b, s: b["changed"])
    monkeypatch.setattr(mechanisms, "valid_successor", lambda a, b: b["protected"])
    a = dict(task="source", seed=1, passed=False)
    b = dict(a, passed=True, changed=True, protected=True)

    def decide(row, expected=(1,), target="other"):
        return mechanisms.transfer_switch(target, "source", "lift", [(a, row)], expected=expected)[
            "enabled"
        ]

    assert decide(b)
    assert not decide(b, (1, 2))
    assert not decide(dict(b, changed=False))
    assert not decide(dict(b, protected=False))
    with pytest.raises(ValueError):
        decide(b, target="source")


@pytest.mark.parametrize("n", [1, 2, 3])
def test_panel_order_and_size(n):
    packages = {t: dict(keys=list(range(10))) for t in panel.TASKS}
    r = {a: dict.fromkeys(panel.TASKS, a) for a in "abc"[:n]}
    jobs = panel.schedule(r, packages)
    assert len({tuple(j) for j in jobs}) == 50 * n
    assert [j[0] for j in jobs[:n]] == list(r)
    assert jobs[n][0] == list(r)[1 % n]
    if n > 1:
        with pytest.raises(ValueError):
            panel.schedule(dict(r, b=r["a"]), packages)


def test_zero_actions_only_hold_affected_candidate(monkeypatch):
    monkeypatch.setattr(panel, "verdict", lambda r: r.get("passed"))
    assert panel.assess_pair({"passed": False}, {}) == dict(
        change="abstain", passing=False, hold=True
    )


@pytest.mark.parametrize(
    "changes, expected, steady",
    [([0.0, 0.0], 2, True), ([0.005, 0.003, 0.001, 0.0, 0.0], 4, True), ([0.01] * 6, 6, False)],
)
def test_before_open_requires_two_quiet_observations(changes, expected, steady):
    from cap_harness.vericap.contract_session import ContractSession

    s = object.__new__(ContractSession)
    s.events = []
    s.recorder = SimpleNamespace(step_count=0)
    s.deadline = 100
    adapter = FakeAdapter()
    api = CapApi(adapter)

    def call(name, *args):
        if name == "step":
            s.recorder.step_count += 1
        result = getattr(api, name)(*args)
        if name == "get_robot_state":
            result = replace(result, gripper_positions=0.09 + sum(changes[: s.recorder.step_count]))
        return result

    s.call = call
    assert s.settle_before_opening()
    assert len(adapter.executed) == expected
    assert all(a.arms["primary"].gripper_position == 0 for a in adapter.executed)
    assert s.events[-1]["steady"] is steady
