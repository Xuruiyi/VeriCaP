"""Tests of isolation, motion, adjudication and stopping without benchmark resets."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from cap_harness.vericap.libero40.motion import (
    HIGH,
    LOW,
    cartesian_path,
    down,
    kinematics,
    solve_ik,
    travel_budget,
)
from cap_harness.vericap.libero40.vision import Frame

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from vericap_libero40 import development_seed
from vericap_libero40_batch import run_stream, snapshot, verify
from vericap_libero40_gate import (
    DOMAINS,
    adjudicate,
    digest,
    fresh_keys,
    identities,
    program_files,
    verify_chair,
)
from vericap_libero40_layouts import same_placement
from vericap_libero40_learn import compile_lesson
from vericap_libero40_policy import family

ROOT = Path(__file__).resolve().parents[1]


def test_calibrated_fk_and_axes():
    q = np.array([0.0, -0.161037389, 0.0, -2.44459747, 0.0, 2.2267522, np.pi / 4])
    p, R, jacobian = kinematics(q)
    np.testing.assert_allclose(p, [0.45153533943, 0.0, 0.26127947573], atol=1e-10)
    np.testing.assert_allclose(R[:, 2], [-0.05677733148, 0.0, -0.99838686621], atol=1e-10)
    for i in range(7):
        nudged, rotation, _ = kinematics(q + np.eye(7)[i] * 1e-7)
        approx = np.r_[nudged - p, Rotation.from_matrix(rotation @ R.T).as_rotvec()] / 1e-7
        np.testing.assert_allclose(approx, jacobian[:, i], atol=5e-7)
    for yaw in np.linspace(-np.pi, np.pi, 8):
        hand = down(yaw)
        np.testing.assert_allclose(hand[:, 2], [0, 0, -1])
        assert abs(np.dot(hand[:, 1], [np.cos(yaw), np.sin(yaw), 0.0])) == pytest.approx(1.0)
        assert np.linalg.det(hand) == pytest.approx(1.0)


def test_motion_is_preflighted_and_joint_travel_sets_timeout():
    q = np.array([0.0, -0.16, 0.0, -2.44, 0.0, 2.22, 0.785])
    p, R, _ = kinematics(q)
    goal = np.array([0.55, -0.12, 0.2])
    path = cartesian_path(p, R, q, goal, down())
    assert np.all((path >= LOW) & (path <= HIGH))
    assert np.allclose(kinematics(path[-1])[0], goal, atol=0.00005)
    assert travel_budget(path, np.linalg.norm(goal - p), 0.012) >= 180
    assert travel_budget(np.array([q, q + np.eye(7)[6] * 1.6]), 0, 0.012) > 210
    assert solve_ik([4.0, 1.0, 0.0], R, q) is None


def test_depth_projects_pixel_centres():
    frame = Frame.project(
        SimpleNamespace(
            rgb=np.zeros((2, 2, 3), dtype=np.uint8),
            depth_m=np.ones((2, 2)),
            intrinsics=np.array([[2.0, 0.0, 1.0], [0.0, 2.0, 1.0], [0.0, 0.0, 1.0]]),
            camera_pose=SimpleNamespace(as_matrix=lambda: np.eye(4)),
        )
    )
    np.testing.assert_allclose(frame.xyz[0, 0], [-0.25, -0.25, 1.0])
    np.testing.assert_allclose(frame.xyz[1, 1], [0.25, 0.25, 1.0])


def test_program_import_boundaries_and_shared_invalidation():
    programs = {family(i) for i in range(40)}
    inputs = {key: {Path(file).stem for file in program_files(ROOT, key)} for key in programs}
    assert all({"motion", "vision", key} <= value for key, value in inputs.items())
    assert {k for k, v in inputs.items() if "bowls_vision" in v} == {"groceries", "bowls"}
    assert "kitchen_book" not in inputs["kitchen"]
    assert "kitchen_oven" not in inputs["kitchen_book"]


@pytest.mark.parametrize(
    "bad",
    [
        "import mujoco",
        "from cap_harness.validation import common_replay",
        "import os",
        "x = obj.qpos",
        "import numpy as np\nnp.load('private')",
    ],
)
def test_no_private_state_in_policy(tmp_path, bad):
    root = tmp_path / "src/cap_harness/vericap/libero40"
    root.mkdir(parents=True)
    for name in ("__init__", "motion", "vision"):
        (root / f"{name}.py").write_text("")
    (root / "policy.py").write_text(bad)
    with pytest.raises(ValueError, match=r"prohibited|private"):
        program_files(tmp_path, "policy")


def test_heldout_namespaces_never_overlap(monkeypatch):
    sequence = iter([4, 4, 8, 9, 4, 8, 9])
    monkeypatch.setattr("vericap_libero40_gate.secrets.randbelow", lambda _: next(sequence))
    used = {development_seed(0, 0), development_seed(39, 9999)}
    v = fresh_keys("validation", 3, used)
    f = fresh_keys("final", 3, used)
    assert len(used) == 8 and not set(v) & set(f)
    assert max(v) < DOMAINS["final"][0] and max(f) < DOMAINS["final"][1]
    with pytest.raises(ValueError, match="outside"):
        development_seed(0, 10000)


def test_physical_comparison_excludes_robot_and_velocity_noise():
    layout = dict(
        qpos=[0.0] * 9 + [0.1, 0.2],
        qvel=[0.0, 0.0],
        layout_state={"body_pos": [[0.0, 0.1, 0.4]], "body_quat": [[1.0, 0.0, 0.0, 0.0]]},
    )
    b = deepcopy(layout)
    b["qpos"][3] += 0.1
    b["qpos"][9] += 5e-7
    b["qvel"][1] = 1.0
    assert same_placement(layout, b)
    b["layout_state"]["body_pos"][0][1] += 0.001
    assert not same_placement(layout, b)


def marks(stage, outcomes, *, loss=None):
    return [
        dict(
            passed=x,
            stage=stage,
            slot=i,
            seed=i + 100,
            index=0,
            status="complete",
            lost={"guard": 123} if i == loss else {},
        )
        for i, x in enumerate(outcomes)
    ]


def test_nine_of_ten_with_protection_and_complete_coverage():
    r = marks("validation", [True] * 9 + [False])
    assert adjudicate(r, "validation")["qualified"]
    r[9]["lost"] = {"other": 9}
    assert not adjudicate(r, "validation")["qualified"]
    r[9].update(lost={}, status="interrupted")
    assert not adjudicate(r, "validation")["qualified"]
    with pytest.raises(ValueError, match="incomplete"):
        adjudicate(r[:-1], "validation")
    r[1]["seed"] = r[0]["seed"]
    with pytest.raises(ValueError, match="repeated"):
        adjudicate(r, "validation")


def test_final_stops_at_third_non_success_and_starts_next_task():
    issued = []
    left = marks("final", [False, True, False, True, None] + [True] * 15)
    right = marks("final", [True] * 18 + [False, False])
    for index, group in enumerate((left, right)):
        for r in group:
            r["index"] = index

    def execute(row):
        issued.append((row["index"], row["slot"]))
        return row

    first, second = [run_stream("final", work, execute) for work in (left, right)]
    assert len(first) == 5 and len(second) == 20
    assert issued[4:6] == [(0, 4), (1, 0)]
    assert adjudicate(first, "final")["omitted"] == 15
    assert not adjudicate(first, "final")["qualified"]
    assert adjudicate(second, "final")["qualified"]
    with pytest.raises(ValueError, match="third failure"):
        adjudicate(left, "final")
    assert len(run_stream("validation", left[:10], execute)) == 10


def test_final_failure_on_last_slot_counts():
    decision = adjudicate(marks("final", [False] * 2 + [True] * 17 + [False]), "final")
    assert not decision["qualified"] and decision["stopped"] and decision["omitted"] == 0


def test_freeze_requires_exact_model_effort_and_release():
    freeze = {"code": "example"}
    actor = dict(model="gpt-6.3-astra", effort="high", agent="chair", freeze=digest(freeze))
    verify_chair(actor, freeze)
    for key, val in (
        ("effort", "medium"),
        ("model", "other"),
        ("agent", ""),
        ("freeze", "unknown"),
    ):
        with pytest.raises(ValueError, match="chair"):
            verify_chair(actor | {key: val}, freeze)


def test_promotion_exports_no_seed_or_private_information():
    record = dict(
        decision="transfer_candidate",
        observed_delta_m=0.013,
        seed=123456,
        lost={"example": 44},
        private_state="should not be copied",
    )
    exported = compile_lesson(record)
    assert "0.013" in exported and "123456" not in exported and "private_state" not in exported
    with pytest.raises(ValueError, match="does not qualify"):
        compile_lesson(record | {"decision": "blocked"})


def test_source_snapshot_change_requires_affected_requalification(tmp_path):
    import hashlib
    import json

    code = snapshot(tmp_path)
    verify(tmp_path)
    tasks = [2, 4, 8, 9, 12, 13, 14, 15, 36]
    keys = identities(tmp_path, tasks, {})
    geometry = "src/cap_harness/vericap/libero40/bowls_vision.py"
    file = code / geometry
    file.write_bytes(file.read_bytes() + b"\n# amendment for verification\n")
    with pytest.raises(ValueError, match="source changed"):
        verify(tmp_path)
    index = tmp_path / "sources.json"
    files = json.loads(index.read_text())
    files[geometry] = hashlib.sha256(file.read_bytes()).hexdigest()
    index.write_text(json.dumps(files))
    new = identities(tmp_path, tasks, {})
    assert {int(i) for i in keys if keys[i] != new[i]} == {4, 8, 12, 13, 36}
    assert all(new[i] != value for i, value in identities(tmp_path, tasks, {"hz": 50}).items())
