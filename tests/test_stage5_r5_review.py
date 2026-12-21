"""Failure-focused tests for fifth-round supplemental evidence."""

from copy import deepcopy
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from vericap_program_pilot import run

from cap_harness.artifacts import redact
from cap_harness.validation.evaluators.scene_audit import BystanderAudit, spatial_precondition
from cap_harness.validation.evaluators.support_impulse import assess, review_support
from cap_harness.vericap.libero40.bowls import refine_drawer_release
from cap_harness.vericap.programs.author_backend import AuthorReply
from cap_harness.vericap.programs.semantics import normalize_author_literals, verify_program


@pytest.mark.parametrize("ref", ["next to the plate", "beside the plate", "between the ramekin and the plate"])
def test_reference_requires_unique_target(ref):
    pos = dict(plate_1=[0, 0], glazed_rim_porcelain_ramekin_1=[0.25, 0], bowl_1=[0.12, 0.04])
    assert spatial_precondition(ref, pos, "bowl_1")["valid"]
    assert not spatial_precondition(ref, pos, "bowl_2")["valid"]
    pos["bowl_2"] = [0.15, 0.05]
    assert not spatial_precondition(ref, pos, "bowl_1")["valid"]
    pos["bowl_2"] = [np.nan, 0.05]
    assert not spatial_precondition(ref, pos, "bowl_1")["valid"]


def test_unverified_predicates_are_not_approved():
    pos = dict(plate_1=[0, 0], bowl_1=[0.12, 0])
    for ref in ("between the plate and the plate", "next to the glass", "next to the missing plate",
                "next to the plate next to the plate"):
        assert not spatial_precondition(ref, pos, "bowl_1")["valid"]
    for value in (None, "unknown", [0, 0, np.inf]):
        pos["plate_1"] = value
        assert not spatial_precondition("beside the plate", pos, "bowl_1")["valid"]


def test_protection_tracks_all_samples_and_does_not_redact_object_name():
    decl = dict(released=["bowl_1"], support=[dict(item="bowl_1", body="plate_1")],
                roles={}, protect={})
    initial = np.array([0, 0, 0, 1.0, 0, 0, 0])
    observer = BystanderAudit(dict(bowl_1=7, plate_1=14, cookies_1=0), decl, initial)
    observer.observe(initial)
    assert observer.report(3)["intact"] is None
    moved = initial.copy()
    moved[0] = 0.021
    observer.observe(moved)
    observer.observe(initial)
    result = redact(observer.report(4))
    assert result["intact"] is False and len(result["objects"]) == 1
    assert result["objects"][0]["instance"] == "cookies_1"
    assert result["objects"][0]["first_lost"] == 2
    assert redact({"cookies_1": "private"})["cookies_1"] == "[REDACTED]"


def test_missing_pose_or_transient_tilt():
    decl = dict(released=[], support=[], roles={}, protect={"keep": {"object": "cup_1"}})
    initial = [0, 0, 0, 1, 0, 0, 0]
    audit = BystanderAudit({"cup_1": 0}, decl, initial)
    audit.observe([0.0] * 7)
    assert audit.report(2)["intact"] is None
    audit.observe([0, 0, 0, 0.9, 0.4, 0, 0])
    audit.observe(initial)
    assert audit.report(4)["intact"] is False


def test_support_is_not_vacuously_true_or_malformed():
    sample = dict(trapped=False, load=1, other=0, total=1, speed=0, dv=0, z=0.05, axis=[0, 0, 1])
    trace = [[sample.copy() for _ in range(25)] for _ in range(11)]
    a = dict(trace=trace, **assess(trace, 0.5))
    spec = dict(item="bowl", minimum_weight_fraction=0.5)
    receipt = dict(replay_status="complete", declaration=dict(support=[spec]))
    assert review_support(receipt) is None
    receipt["support_audit"] = dict(bowl=a)
    assert review_support(receipt) is True
    for missing in (None, {}, {"bowl": None}, {"bowl": dict(a, trace=[])}):
        assert review_support(dict(receipt, support_audit=missing)) is None
    assert review_support(dict(receipt, declaration={"support": []}, support_audit={})) is None
    assert assess(trace, float("nan"))["supported"] is None
    receipt["declaration"]["support"].append(dict(spec, item="cup"))
    assert review_support(receipt) is None
    receipt["declaration"]["support"].pop()
    for change in ({"axis": [1, 2]}, {"axis": [0, 0, 0]}, {"speed": -1}, {"trapped": None}):
        invalid = deepcopy(trace)
        invalid[-1][-1].update(change)
        assert assess(invalid, 0.5)["supported"] is None
    trace[0][0]["trapped"] = True
    with pytest.raises(ValueError, match="conflicts"):
        review_support(receipt)


def test_dsl_repairs_only_spelling_and_preserves_raw_text():
    text = "put the bowl on the plate"
    for src in ('place(“bowl”, “plate”)', "place(bowl, plate)"):
        code, meta = AuthorReply(src, src, {"author_mode": "model_direct", "raw_output": src}).as_solver_pair()
        assert meta["literal_normalization"] and meta["original_code"] == meta["raw_output"] == src
        assert verify_program(code, text).ok_to_execute
        assert not verify_program(code, "put the bowl on the stove").ok_to_execute
    src = 'b = select("bowl","leftmost")\nplace(b,"plate")'
    assert normalize_author_literals(src) == src


@pytest.mark.parametrize("src", [
    "place(unknown, plate)", 'Here is the answer.\nplace("bowl","plate")',
    'place(bowl,plate,relation="in",relation="on")', 'f().place(bowl,plate)',
    'place(“bowl”,“plate”)\nimport os', 'place(“bowl”,“plate")',
])
def test_bad_submission_cannot_be_sliced_into_success(src):
    assert not verify_program(normalize_author_literals(src), "put the bowl on the plate").ok_to_execute


def test_drawer_release_keeps_entry_fixed_and_uses_only_measured_floor():
    x, y = np.meshgrid(np.linspace(-0.08, 0.08, 110), np.linspace(0.062, 0.16, 100))
    z = np.where(y < 0.077, 0.071, 0.012)
    frame = SimpleNamespace(xyz=np.stack([x, y, z], axis=-1))
    target = np.array([0.0, 0.131, 0.068])
    bar, closed = np.array([0, 0.041, 0.037]), np.array([0, 0.192, 0.107])
    result, offset = refine_drawer_release(frame, bar, closed, 0.055, target, 0.008)
    assert result[1] - offset == pytest.approx(0.123)
    assert target[1] < result[1] <= closed[1] - 0.055
    assert bar[2] <= result[2] < target[2]
    frame.xyz[y > 0.08, 2] = np.nan
    assert refine_drawer_release(frame, bar, closed, 0.055, target, 0.008)[0][2] == target[2]


def test_outage_does_not_overwrite_completed_or_block_replay(tmp_path, monkeypatch):
    from cap_harness.vericap.programs import recovery_audit as audit
    row = dict(case="finished", slot=0, planner="v5-agy")
    plan = dict(rows=[row, dict(row, case="new")], identity_version=3, planner="v5-agy")
    root = tmp_path / "finished/0000"
    root.mkdir(parents=True)
    entry = dict(phase="finished", status="failed", author_mode="model_direct")
    (root / "author_attempts.jsonl").write_text((json.dumps(entry) + "\n") * 2)
    (root / "row.json").write_text(json.dumps(dict(passed=True, status="complete")))
    monkeypatch.setattr(audit, "inspect_slot", lambda p, **kw: SimpleNamespace(
        status="complete" if p == root else "unstarted", delivery_ambiguous=False))
    monkeypatch.setattr(audit, "verify_slot_identity", lambda *_a, **_kw: None)
    run(tmp_path, plan, 1, resume=True)
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert [r["status"] for r in summary["rows"]] == ["complete", "not_started"]
