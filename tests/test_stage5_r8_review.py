"""Stopped-panel counterexamples, using only static evidence or test doubles."""

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
from PIL import Image
import pytest
import vericap_author_quota as quota
import vericap_codex_author as author

from cap_harness.vericap.libero40 import kitchen_slide as slide
from cap_harness.vericap.libero40.kitchen_vision import CupProfile, Scene, Unresolved
from cap_harness.vericap.libero40.motion import down
from cap_harness.vericap.libero40.vision import Frame
from cap_harness.vericap.programs import insertion
from cap_harness.vericap.programs.semantics import compile_program, rule_baseline_v5, verify_program
from cap_harness.vericap.programs.solver_v5 import SolverV5

BOWL = "Pick the akita black bowl between the plate and the ramekin and place it on the plate"
CODE = 'b = select("bowl", "between", "plate", "ramekin")\nplace(b, "plate", relation="on", qualifier="akita black")'


def test_compound_alias_preserves_spatial_reference_and_rejects_unrequested_changes():
    assert compile_program(CODE, BOWL).goals == compile_program(rule_baseline_v5(BOWL), BOWL).goals
    for change in ("", "black", "blue", "akita", "blue and black"):
        assert not verify_program(CODE, BOWL.replace("akita black", change)).ok_to_execute
    for wrong in (
        CODE.replace("ramekin", "stove"),
        CODE.replace("akita black", "red"),
        CODE.replace("between", "next_to"),
        CODE.replace('b, "plate"', 'b, "stove"'),
    ):
        assert not verify_program(wrong, BOWL).ok_to_execute
    multiple = "put the akita black bowl on the plate and the blue bowl on the stove"
    assert not verify_program(
        'place("bowl","plate")\nplace("bowl","stove")', multiple
    ).ok_to_execute


def window(age=0, remaining=78):
    ts = (datetime.now(timezone.utc) - timedelta(seconds=age)).isoformat()
    return dict(
        rate_limits={
            "weekly": dict(window_minutes=10080, remaining_percent=remaining),
            "event_timestamp": ts,
        }
    )


def test_refresh_before_reservation_without_extending_observation(monkeypatch):
    old, fresh = window(885), window()
    readings = iter([old, fresh, old, old, old])
    monkeypatch.setattr(quota, "_read_status", lambda: next(readings))
    monkeypatch.setattr(quota.shutil, "disk_usage", lambda *_: NS(free=40 * 1024**3))
    assert quota.quota()["timestamp"] == fresh["rate_limits"]["event_timestamp"]
    with pytest.raises(quota.QuotaUnavailable, match="expiring_window"):
        quota.quota()
    assert quota.quota(reserve_seconds=0)["timestamp"] == old["rate_limits"]["event_timestamp"]


@pytest.mark.parametrize(
    "age,remaining,reason",
    [(901, 78, "stale"), (-70, 78, "future"), (0, 1, "weekly_pause"), (0, 95.01, "weekly_reset_stop"),
     (0, True, "invalid")],
)
def test_local_refusal_before_attempt(monkeypatch, tmp_path, age, remaining, reason):
    monkeypatch.setattr(quota, "_read_status", lambda: window(age, remaining))
    monkeypatch.setattr(author, "JOURNAL", tmp_path)
    monkeypatch.setattr(author, "sandbox", lambda *_: ([], None))
    monkeypatch.setattr(author, "check_login", lambda *_: None)
    monkeypatch.setattr(author, "_submit", lambda *_: pytest.fail("unexpected transport"))
    client = author.CodexAuthor(before_submission=quota.quota)
    with pytest.raises(author.AuthorAttemptError, match=reason):
        client.generate({"turn": 0}, np.zeros((4, 4, 3), np.uint8))
    assert not client.ledger.exists() and not client.sent


def _previous_ledger(tmp_path):
    if author.PREVIOUS.is_file():
        return author.PREVIOUS
    path = tmp_path / "previous-attempts.jsonl"
    retired = list(author.RETIRED_INPUTS.items())
    rows = []
    for aid, req, view, status, uncertain in (
        ("2b096ac75c5243e8b46d9999c376c3c4", retired[0][0], retired[0][1], "failed", True),
        ("prior-1", retired[1][0], retired[1][1], "interrupted", True),
        ("prior-2", "req-2", "view-2", "failed", False),
        ("prior-3", "req-3", "view-3", "succeeded", False),
        ("prior-4", "req-4", "view-4", "succeeded", False),
        ("prior-5", "req-5", "view-5", "succeeded", False),
    ):
        base = dict(attempt_id=aid, request_sha256=req, view_sha256=view, turn=1, attempt_number=1)
        rows.append(dict(base, phase="started", status="started"))
        rows.append(dict(base, phase="finished", status=status, delivery_uncertain=uncertain))
    path.write_text("\n".join(map(json.dumps, rows)) + "\n", encoding="utf-8")
    return path


@pytest.mark.parametrize(
    "request_id,view", [(author.STOPPED_REQUEST, "other"), ("other", author.STOPPED_VIEW)]
)
def test_capacity_timeout_cannot_be_reissued_in_another_book(request_id, view, tmp_path):
    with pytest.raises(author.AuthorAttemptError, match="retired"):
        author.book(
            tmp_path / "test-book",
            dict(phase="started", purpose="episode", request_sha256=request_id, view_sha256=view),
            previous=_previous_ledger(tmp_path),
        )


def test_capacity_error_and_partial_stream_are_not_a_terminal():
    events = [dict(type="turn.started"), dict(type="error", message="model at capacity")]
    audit = author.audit_output("\n".join(map(json.dumps, events)))
    result = author.classify(audit, timed_out=True)
    assert result["failure_class"] == "service_error" and result["delivery_uncertain"]
    assert audit["usage_unknown"] and audit["usage"] is None


def test_jamb_and_swept_volume_with_reverse_ik():
    zero, eye = np.zeros(3), np.eye(3)
    move = insertion.Insertion(
        "handle",
        zero,
        eye,
        zero,
        zero,
        np.array([0.0, 0.25, 0.0]),
        eye,
        0.09,
        0.01,
        0.003,
        NS(shelf=zero),
    )
    cup = NS(radius=0.04, z=0.08, xy=np.array([0.0, 0.065]))
    with pytest.raises(Unresolved):
        insertion.cavity_sweep(move, np.empty((0, 3)), cup, 0.09)
    hits = insertion.cavity_sweep(move, np.array([[0.0, 0.1, -0.08], [0.0, 0.25, 0.07]]), cup, 0.09)
    assert hits[0]["palm"] and hits[0]["cup"]
    assert all(not h["cup"] for h in hits[2:])
    with pytest.raises(Unresolved, match="loaded return"):
        move._check_return(NS(steps=0, limit=100), NS(extend=lambda *a: None))
    with pytest.raises(Unresolved, match="loaded return"):
        move._check_return(NS(steps=0, limit=100), NS(extend=lambda *a: NS(ticks=95)))


def public_frame(case, step, camera="agentview"):
    path = Path(
        f"validation-artifacts/vericap-programs/r8j_panel/Original_{case}/0000/views/{step:04d}-{camera}"
    )
    if not path.with_suffix(".npz").exists():
        pytest.skip("requires previously exposed public frame")
    with Image.open(path.with_suffix(".png")) as img, np.load(path.with_suffix(".npz")) as data:
        return Frame.project(
            NS(
                rgb=np.asarray(img),
                depth_m=data["depth"],
                intrinsics=data["K"],
                camera_pose=NS(as_matrix=lambda: data["T"]),
            )
        )


def test_visible_jamb_triggers_lateral_refit_without_changing_depth(monkeypatch):
    scene = Scene(public_frame("02", 233))
    cup = scene.mugs()["yellow"]
    move = insertion.handle_insertion(scene, insertion.door.measure_oven(scene), close=True)
    cloud = scene.xyz[scene.room]
    height = cup.z - scene.table
    hits = insertion.cavity_sweep(move, cloud, cup, height)
    assert hits[0]["palm"] and hits[1]["palm"]
    monkeypatch.setattr(insertion.Insertion, "predict", lambda *_: None)
    choice = insertion.fit_cavity(
        NS(event=lambda *a, **kw: None), move, cloud, cup, height, [scene.mugs()["white"]], 600
    )
    assert 0 < choice.release[0] - move.release[0] < 0.02
    assert np.array_equal(choice.release[1:], move.release[1:])
    assert not any(any(h.values()) for h in insertion.cavity_sweep(choice, cloud, cup, height))


def test_lift_risk_changes_ranking_only_among_clear_headings():
    frame = public_frame("00", 449)
    text = "put the white mug on the left plate and put the yellow and white mug on the right plate"
    plan = compile_program(rule_baseline_v5(text), text)
    solver = SolverV5(
        NS(steps=449, p=np.zeros(3), R=down(), event=lambda *a, **kw: None), plan, frame
    )
    opening = public_frame("00", 0)
    red = solver._detect_mugs_all_colors(Scene(opening))["red"]
    solver.stationary_mugs = ("red_mug",)
    solver.cup_profiles["red_mug"] = CupProfile.bind(opening, red)
    scene = Scene(frame)
    cup = scene.mugs()["yellow"]
    options = solver._rim_options(scene, cup, 1, plan.goals[1], travel=0.20)
    assert options[0][0] != 0.0 and all(n < 35 for _, n in options)
    assert (0.0, 0) in options


@pytest.mark.parametrize("fault", ["closed", "budget", "wrist", "ik", "none"])
def test_interrupted_push_lifts_vertically_only_after_wrist_confirmation(monkeypatch, fault):
    view = public_frame("15", 951)
    wrist = public_frame("15", 951, "robot0_eye_in_hand")
    start = np.array([0.6029, 0.2584, 0.01255])
    moves, holds = [], []
    bot = NS(
        p=start,
        R=down(),
        grip=1.0,
        width=0.3 if fault == "closed" else 0.98,
        steps=951,
        limit=1100 if fault == "budget" else 2200,
        hold=lambda n=8: holds.append(n),
        event=lambda *a, **kw: None,
        observe=lambda cam="agentview": wrist if cam == "robot0_eye_in_hand" else view,
    )
    monkeypatch.setattr(slide, "route", lambda *_: fault != "ik")
    monkeypatch.setattr(slide, "goto", lambda _, p, *a, **kw: moves.append(p))
    if fault == "wrist":
        monkeypatch.setattr(slide, "wrist_rim", lambda *_: False)
    if fault == "none":
        slide.unload_push(bot, start)
        assert len(moves) == 1 and np.allclose(moves[0], [*start[:2], 0.164]) and holds == [1, 8]
    else:
        with pytest.raises(Unresolved):
            slide.unload_push(bot, start)
        assert not moves
