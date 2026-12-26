"""C17 synthetic IPC and receipt checks. Does not instantiate any simulation."""

from copy import deepcopy
import json
from types import SimpleNamespace

import numpy as np
import pytest

from cap_harness.external import public_transfer as t


def spec(name):
    names = t.JOINTS[name]
    physx = name == "PhysX"
    return dict(
        joints=names,
        limits=[[-2.0, 2.0]] * len(names),
        frame="table",
        period_s=0.05,
        gripper_indices=[len(names)],
        tool="panda_hand_tcp" if physx else "PandaGripper",
        hold="absolute_joint_position" if physx else "current_joint_position",
        open_command=1.0 if physx else -1.0,
        closed_command=-1.0 if physx else 1.0,
    )


def frame(case):
    pose = np.diag([1.0, -1.0, -1.0, 1.0])
    pose[:3, 3] = [0.016, -0.118, 0.78] if case == "PhysX" else [0.016, -0.178, 0.76]
    k = np.array([[351.087957, 0, 160], [0, 351.087957, 160], [0, 0, 1.0]])
    rgb = np.full((320, 320, 3), 128, dtype=np.uint8)
    rgb[60:108, 159:207] = [50, 100, 225]
    rgb[125:149, 94:118] = [235, 45, 45]
    depth = np.full((320, 320), pose[2, 3], np.float32)
    depth[60:108, 159:207] -= 0.004
    depth[125:149, 94:118] -= 0.05
    return SimpleNamespace(rgb=rgb, depth=depth, K=k, T=pose)


@pytest.mark.parametrize("case", list(t.JOINTS))
def test_body_layout_and_sensor_are_matched(case):
    t.check_spec(case, spec(case))
    t.check_frame(frame(case), case)
    for other in t.JOINTS:
        if other != case:
            with pytest.raises(ValueError, match="embodiment"):
                t.check_spec(case, spec(other))
    for bad in (
        dict(frame="world"),
        dict(period_s=0.04),
        dict(gripper_indices=[]),
        dict(tool="another"),
        dict(open_command=0.5),
    ):
        with pytest.raises(ValueError, match="embodiment"):
            t.check_spec(case, dict(spec(case), **bad))
    broken = frame(case)
    broken.T[1, 3] += 0.005
    with pytest.raises(ValueError, match="camera"):
        t.check_frame(broken, case)


def test_cross_frame_location_missing_and_changed_target():
    from vericap_formal_marker import marker, pregrasp_reference

    first = frame("Panda")
    bound = marker(first)
    current = pregrasp_reference(first, bound)
    assert current["target_radius"] < 0.01
    second = deepcopy(first)
    second.rgb = np.roll(second.rgb, 3, axis=0)
    second.depth = np.roll(second.depth, 3, axis=0)
    with pytest.raises(ValueError):
        pregrasp_reference(second, bound)
    lost = deepcopy(first)
    lost.depth[:] = 0
    with pytest.raises(ValueError):
        pregrasp_reference(lost, bound)
    swapped = deepcopy(first)
    swapped.T[1, 3] += 0.003
    with pytest.raises(ValueError):
        pregrasp_reference(swapped, bound)


@pytest.mark.parametrize("case", list(t.JOINTS))
def test_reconstruct_command_and_refuse_extra_fields(tmp_path, case):
    first = frame(case)
    public = dict(spec=spec(case), instruction=t.INSTRUCTION, limit=t.LIMIT, base_xy=[-0.5, 0.0])
    np.savez_compressed(tmp_path / "view.npz", **vars(first))
    packet = t.public_frame((first.rgb, first.depth, first.K, first.T))
    j = len(t.JOINTS[case])
    q0 = np.zeros(j)
    q1 = np.linspace(0.0, 0.035, j)
    u = np.r_[q1, -1.0].astype(np.float32) if case == "PhysX" else np.r_[20.0 * q1, 1.0]
    program = dict(
        frames=[dict(file="view.npz", step=0)],
        result=dict(steps=1, policy_pid=918, exchanges=4, public={}, ok=False, reason="test only"),
    )
    requests = [
        dict(step=0, id=1, op="observe", value=None),
        dict(step=0, id=2, op="ik", value=[0.1, 0.2, 0.12]),
        dict(step=0, id=3, op="move", value=[*q1, 0.0]),
        dict(step=1, id=4, op="stop", value=dict(steps=1, public={}, ok=False, reason="test only")),
    ]
    replies = [dict(id=i, value=v) for i, v in enumerate([public, packet, q1.tolist(), 1])]

    def check():
        for name, rows in (("requests", requests), ("replies", replies)):
            (tmp_path / (name + ".jsonl")).write_text("".join(json.dumps(r) + "\n" for r in rows))
        return t._wire(tmp_path, case, program, public, [dict(u=u, q=q1)], q0, 1)

    _, candidate = check()
    np.testing.assert_array_equal(candidate["joint_solution"], q1)
    u[0] += 0.1
    with pytest.raises(ValueError, match="physical control"):
        check()
    u[0] = 0.0
    public["target_zone"] = [1.0, 1.0]
    with pytest.raises(ValueError, match="transcript"):
        check()
    public.pop("target_zone")
    replies[1]["value"]["T"][0][3] += 0.003
    with pytest.raises(ValueError, match="camera reply"):
        check()


def test_public_required_even_with_physical_winner():
    with pytest.raises(KeyError):
        t.verify_transfer(None, "Panda", {}, dict(passed=True), dict(passed=True), 1)


def test_physx_camera_file_round_trips_to_json_precision(tmp_path):
    item = frame("PhysX")
    item.K = item.K.astype(np.float32)
    np.savez_compressed(tmp_path / "view.npz", **vars(item))
    program = dict(frames=[dict(file="view.npz", step=0)])
    [(step, decoded)] = t._frames(tmp_path, "PhysX", program)
    assert step == 0 and decoded.K.dtype == np.float64 and decoded.depth.dtype == np.float32
    np.testing.assert_array_equal(decoded.K, np.asarray(item.K.tolist()))
