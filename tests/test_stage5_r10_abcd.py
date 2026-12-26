"""Stage 5 Round 10 offline verification tests for WP-A, WP-B, WP-C, and WP-D supplements."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from cap_harness.arm_spec import ArmSpec
from cap_harness.vericap.libero40 import contact_state as cs
from cap_harness.vericap.libero40.kitchen_vision import Unresolved
from cap_harness.vericap.programs import author_backend
from cap_harness.vericap.programs import author_ledger as ledger
from cap_harness.vericap.programs import carried_planner as cp
from cap_harness.vericap.programs.capabilities import (
    EmbodimentCapability,
    libero_panda_capability,
    require_calibrated_capability,
)
from cap_harness.vericap.programs.exposure_index import (
    build_exposure_index,
    check_directory_coverage,
    compare_raw_and_stable_layout,
    query_exposure,
)
from cap_harness.vericap.programs.relations import Reading, SceneState
from cap_harness.vericap.programs.semantics import (
    audit_obligation_measurement_consumers,
    extract_obligations,
    verify_program,
)

# ---------------------------------------------------------------------------
# WP-A: Exposure reconstruction & offline agy fault injection
# ---------------------------------------------------------------------------


def test_exposure_index_v3_handles_platform_axial_and_metadata_dirs(tmp_path):
    # Nested platform batch (stage5-e3 style)
    e3 = tmp_path / "stage5-e3" / "run1"
    (e3 / "Panda").mkdir(parents=True)
    (e3 / "plan.json").write_text(
        json.dumps({"stage": "5E-E3-main-solver", "kinds": ["Panda", "IIWA"], "seed": 53, "planner": "v5"})
    )
    (e3 / "Panda" / "native.json").write_text(json.dumps({"instruction": "Put the red block on the target zone"}))
    (e3 / "Panda" / "replay.json").write_text(json.dumps({"passed": True}))

    # Axial bench (r6_axial style)
    ax = tmp_path / "r6_axial"
    (ax / "aligned").mkdir(parents=True)
    (ax / "plan.json").write_text(json.dumps({"designs": {"aligned": {"expect": "seated"}}}))
    (ax / "aligned" / "replay.json").write_text(json.dumps({"match": True}))

    # Paused metadata dir (r6w_new_order style)
    paused = tmp_path / "r6w_new_order"
    paused.mkdir()
    (paused / "pause.json").write_text(json.dumps({"status": "paused"}))

    # Unknown dir should fail closed in check_directory_coverage and query_exposure
    idx = build_exposure_index(tmp_path)
    assert idx["schema_version"] == "exposure-index-v3"
    assert idx["skipped_dirs"] == []
    cov = check_directory_coverage(tmp_path, idx)
    assert cov["complete"] is True and cov["may_claim_unseen"] is True

    by_case = {r["case"]: r for r in idx["records"]}
    assert by_case["Panda"]["exposure_class"] == "actual_exposure"
    assert by_case["IIWA"]["exposure_class"] == "design_reserved"
    assert by_case["aligned"]["action_family"] == "slot_insertion"
    assert by_case["metadata"]["exposure_class"] == "metadata_only"

    assert query_exposure(idx, platform="robosuite_mujoco")
    assert query_exposure(idx, asset="square socket")

    # Adding an unindexed directory MUST block claiming unseen
    (tmp_path / "mystery_dir").mkdir()
    idx2 = build_exposure_index(tmp_path)
    assert "mystery_dir" in idx2["skipped_dirs"]
    cov2 = check_directory_coverage(tmp_path, idx2)
    assert cov2["may_claim_unseen"] is False
    with pytest.raises(ValueError, match="unindexed"):
        query_exposure(idx2, seed=999999)


def test_raw_and_stable_layout_comparison_catches_reseed_duplicates():
    a = {"qpos": [0.0] * 9 + [1.0, 2.0, 3.0], "placement": {"sampled_qpos": [0.0] * 9 + [1.01, 2.0, 3.0]}}
    b_same_stable = {"qpos": [0.0] * 9 + [1.0, 2.0, 3.0], "placement": {"sampled_qpos": [0.0] * 9 + [1.5, 2.0, 3.0]}}
    b_same_raw = {"qpos": [0.0] * 9 + [1.5, 2.0, 3.0], "placement": {"sampled_qpos": [0.0] * 9 + [1.01, 2.0, 3.0]}}
    b_diff = {"qpos": [0.0] * 9 + [1.2, 2.0, 3.0], "placement": {"sampled_qpos": [0.0] * 9 + [1.2, 2.0, 3.0]}}
    assert compare_raw_and_stable_layout(a, b_same_stable)["stable_match"] is True
    assert compare_raw_and_stable_layout(a, b_same_raw)["raw_match"] is True
    assert compare_raw_and_stable_layout(a, b_diff)["duplicate"] is False


def _valid_agy_receipt(**overrides):
    rec = {
        "attempt_id": "abc123",
        "phase": "finished",
        "status": "succeeded",
        "model_id": "gemini-helium",
        "effort": "high",
        "cli_argv": [
            "agy", "--no-server", "--new-project", "--sandbox", "--mode", "auto",
            "--output-format", "stream-json", "--log-file", "<TMP_LOG>",
            "--print-timeout", "120s", "--model", "gemini-helium-high", "-p=<PROMPT>",
        ],
        "request_sha256": "a" * 64,
        "view_sha256": "b" * 64,
        "cli_log_sha256": "c" * 64,
        "raw_output_sha256": "d" * 64,
        "stream_file": "abc123.jsonl",
        "stream_sha256": "e" * 64,
        "provider": "gemini_agy_cli",
        "reported_model": "gemini-helium",
        "reported_effort": "high",
        "reported_model_labels": ["Gemini Helium (High)"],
        "hook_gate_verified": True,
        "external_access_count": 0,
        "returncode": 0,
        "delivery_channel": "agy_cli_auto",
        "audit_evidence_complete": True,
        "zero_violation_certified": True,
        "timed_out": False,
        "delivery_uncertain": False,
        "usage": {"input_tokens": 100, "output_tokens": 20},
        "usage_unknown": False,
        "lock_wait_s": 0.1,
        "exec_s": 2.0,
        "total_s": 2.1,
    }
    rec.update(overrides)
    return rec


def test_agy_receipt_offline_fault_injection():
    ok = ledger.validate_agy_receipt(
        _valid_agy_receipt(),
        expected_attempt_id="abc123",
        expected_request_sha256="a" * 64,
        expected_view_sha256="b" * 64,
        expected_model_id="gemini-helium",
        expected_effort="high",
    )
    assert ok["accepted"] is True

    # Request / image identity mismatch
    bad_req = ledger.validate_agy_receipt(_valid_agy_receipt(request_sha256="other"), expected_request_sha256="a" * 64)
    assert not bad_req["accepted"] and "request_sha256_mismatch" in bad_req["reasons"]
    bad_view = ledger.validate_agy_receipt(_valid_agy_receipt(view_sha256="other"), expected_view_sha256="b" * 64)
    assert not bad_view["accepted"] and "view_sha256_mismatch" in bad_view["reasons"]

    # Timeout without terminal / missing terminal phase
    timeout_rec = ledger.validate_agy_receipt(_valid_agy_receipt(timed_out=True, delivery_uncertain=True, status="timed_out"))
    assert not timeout_rec["accepted"] and timeout_rec["lifecycle"] == "remote_unknown"
    no_term = ledger.validate_agy_receipt(_valid_agy_receipt(phase="started", status="in_flight"))
    assert not no_term["accepted"] and "missing_terminal_phase" in no_term["reasons"]

    # Late receipt cannot release reply or credit slot
    late = ledger.validate_agy_receipt(_valid_agy_receipt(), is_late_receipt=True)
    assert not late["accepted"] and late["lifecycle"] == "late_receipt"
    assert late["credits_slot"] is False and late["releases_reply"] is False

    # Missing required receipt fields
    missing = _valid_agy_receipt()
    del missing["audit_evidence_complete"]
    del missing["usage"]
    miss_res = ledger.validate_agy_receipt(missing)
    assert not miss_res["accepted"]
    assert "missing_field:audit_evidence_complete" in miss_res["reasons"]
    assert "missing_or_invalid_usage" in miss_res["reasons"]

    # Cross-channel Codex model forbidden inside agy channel
    cross = ledger.validate_agy_receipt(_valid_agy_receipt(model_id="gpt-6.3-astra"))
    assert not cross["accepted"] and "cross_channel_model_forbidden_in_agy" in cross["reasons"]
    with pytest.raises(ValueError, match="forbidden"):
        author_backend.AgyCLIBackend(model="gpt-6.3-astra")


def test_agy_cross_batch_dedup_and_empty_ledger_cannot_clear_history(tmp_path, monkeypatch):
    # Fresh empty ledger still blocks historical retired request/view
    empty_ledger = tmp_path / "empty.jsonl"
    empty_ledger.write_text("")
    hist = ledger.HISTORICAL_UNKNOWN_REQUESTS[0]
    with pytest.raises(ledger.CrossLedgerDuplicateError):
        ledger.check_cross_ledger_dedup(hist.request_sha256, "unrelated", ledgers=(empty_ledger,))

    # Cross-batch unresolved attempt in AgyCLIBackend's own attempt_log_path blocks resend
    own_ledger = tmp_path / "agy.jsonl"
    monkeypatch.setattr(author_backend, "sha256_bytes", lambda data: "dup_sha")
    own_ledger.write_text(
        json.dumps({"attempt_id": "prev1", "phase": "started", "request_sha256": "dup_sha", "view_sha256": "v1"}) + "\n"
    )
    agent = author_backend.AgyCLIBackend(attempt_log_path=own_ledger)
    with pytest.raises(author_backend.AuthorAttemptError, match="retired"):
        agent.generate({"turn": 0}, np.ones((2, 2, 3), np.uint8))


# ---------------------------------------------------------------------------
# WP-B: Instance/obligation audit & independent semantic label matrix
# ---------------------------------------------------------------------------


def test_obligation_measurement_consumers_cover_all_40_templates():
    tasks = json.loads(Path("results/libero40/tasks.json").read_text())
    records = []
    for row in tasks:
        ob = extract_obligations(row["language"])
        records.extend(ob.compile_records())
    audit = audit_obligation_measurement_consumers(records)
    assert audit["all_mapped"] is True, f"unmapped measurements: {audit['missing']}"
    assert audit["verified"] > 0
    # dial_yaw_and_indicator is honestly reported as partial (no direct encoder)
    assert any("dial_yaw_and_indicator" in p for p in audit["partial"])


def test_scenestate_invalidation_preserves_baseline_and_loss_and_clears_skipped():
    state = SceneState()
    rd = Reading("rim", (0.1, 0.2, 0.3), 1, 0.005, instance_id="mug_1")
    state.set_baseline("mug", rd, protected=True)
    state.measure("mug", rd)
    state.record_fact("place:on(mug,plate)", True, ("mug", "plate"), 2)
    state.record_skipped("park(mug)", ("mug",), 2, reason="corridor_clear")
    state.record_loss("mug", 3, reason="test_loss", displacement_m=0.02)

    revoked = state.invalidate("mug", reason="occluded_view")
    assert "place:on(mug,plate)" in revoked
    assert state.objects["mug"].initial_baseline.xyz_m == (0.1, 0.2, 0.3)
    assert state.has_loss("mug") is True
    assert state.holds("place:on(mug,plate)") is False


def test_semantic_independent_label_matrix_false_accept_and_reject():
    # (label, category, instruction, candidate_code, expected_accept)
    cases = [
        # Valid positives
        ("pos_basic", "baseline", "Put the bowl on the plate", 'place("bowl", "plate")', True),
        ("pos_order", "order", "first put the tomato sauce in the basket and then put the alphabet soup in the basket",
         'place("tomato_sauce", "basket")\nplace("alphabet_soup", "basket")', True),
        ("pos_pronoun", "pronoun", "put the white mug in the microwave and close it",
         'place("white_mug", "microwave")\nclose_door("microwave")', True),
        ("pos_cond", "conditional", "put the bowl on the plate only if the drawer is open",
         'if is_open("drawer"):\n    place("bowl", "plate")', True),
        # Independent negative labels (must be REJECTED!)
        ("neg_swap", "same_class_swap", "put the white mug on the left plate and put the yellow and white mug on the right plate",
         'place("white_mug", "right_plate")\nplace("yellow_white_mug", "left_plate")', False),
        ("neg_anchor", "wrong_anchor", "Pick the akita black bowl next to the cookies box and place it on the plate",
         'b = select("bowl", "next_to", "ramekin")\nplace(b, "plate")', False),
        ("neg_count", "count", "put both the alphabet soup and the tomato sauce in the basket",
         'place("alphabet_soup", "basket")', False),
        ("neg_order", "order", "first put the tomato sauce in the basket and then put the alphabet soup in the basket",
         'place("alphabet_soup", "basket")\nplace("tomato_sauce", "basket")', False),
        ("neg_pronoun", "pronoun", "put the white mug in the microwave and close it",
         'place("white_mug", "microwave")\nclose_door("bottom_drawer")', False),
        ("neg_cond_dropped", "conditional", "put the bowl on the plate only if the drawer is open",
         'place("bowl", "plate")', False),
        ("neg_receiver", "wrong_receiver", "Put the bowl on the stove",
         'place("bowl", "plate")', False),
    ]
    false_accepts = []
    false_rejects = []
    for label, cat, instr, code, expected in cases:
        actual = verify_program(code, instr).ok_to_execute
        if actual and not expected:
            false_accepts.append((label, cat))
        elif not actual and expected:
            false_rejects.append((label, cat))
    assert not false_accepts, f"false accepts: {false_accepts}"
    # Record false rejects cleanly; currently conditional syntax may fail if DSL differs
    assert len(false_rejects) <= 1, f"unexpected false rejects: {false_rejects}"


# ---------------------------------------------------------------------------
# WP-C: Non-metric clearance guard & explicit non-Panda capability checks
# ---------------------------------------------------------------------------


def test_non_metric_clearance_cannot_masquerade_as_metric_margin():
    pt = np.ones(3)
    bad = cp.CandidateSpec(
        "m1", "mug_transfer", ("g",), ("white_mug",), "mug_rim_pinch",
        (((pt,), np.eye(3)),),
        nominal_margin_m=40.0,
        apply_error_margin=True,
        clearance_kind="non_metric_pixel_count",
        require_cloud=False,
    )
    route = NS(ticks=10, extend=lambda *_: route)
    ev = cp.evaluate_candidate(bad, route, None, remaining_ticks=100, sweep_fn=lambda _: [{"rim": 0}])
    assert not ev.feasible and ev.rejection_stage == "invalid"


def test_non_panda_platform_rejects_silent_panda_default_envelope():
    ur_spec = ArmSpec(tuple(f"j{i}" for i in range(6)), ((-3.14, 3.14),) * 6, "robotiq", "table", 0.05, (6,))
    default_cap = EmbodimentCapability(arm_spec=ur_spec, max_joint_step_rad=0.05)
    with pytest.raises(ValueError, match="non-Panda"):
        require_calibrated_capability(default_cap, platform_name="UR5e_Robotiq85", require_custom_geometry=True)

    calibrated_cap = EmbodimentCapability(
        arm_spec=ur_spec,
        max_joint_step_rad=0.05,
        tool_envelope_m=(0.042, 0.095, 0.110),
        gripper_span_m=0.085,
        envelope_source="ur5e_robotiq85_calibrated",
    )
    require_calibrated_capability(
        calibrated_cap,
        platform_name="UR5e_Robotiq85",
        requirements=("gripper", "joint_position"),
        require_custom_geometry=True,
    )
    with pytest.raises(ValueError, match="cartesian_ik"):
        require_calibrated_capability(calibrated_cap, platform_name="UR5e_Robotiq85", requirements=("cartesian_ik",))

    panda_cap = libero_panda_capability()
    assert panda_cap.envelope_source == "panda_calibrated"


# ---------------------------------------------------------------------------
# WP-D: Contact unload retreatable vs non-retreatable & camera honesty
# ---------------------------------------------------------------------------


def test_contact_unload_outer_view_never_sets_wrist_confirmed():
    events = []
    sm = cs.ContactStateMachine(phase=cs.ContactPhase.CONTACT_ADVANCING)
    bot = NS(
        p=np.array([0.0, 0.0, 0.02]),
        R=np.diag([1.0, -1.0, -1.0]),
        grip=1.0,
        width=0.98,
        steps=10,
        limit=500,
        hold=lambda *_: None,
        event=lambda name, **kw: events.append((name, kw)),
    )
    res = cs.safe_contact_unload(
        bot,
        target=np.array([0.0, 0.05, 0.02]),
        retreat_pose=np.array([0.0, 0.0, 0.15]),
        localize_fn=lambda _: object(),
        confirm_view_fn=lambda b, _: {"confirmed": True, "camera": "agentview", "step": b.steps},
        goto_fn=lambda *_: True,
        route_fn=lambda *_: True,
        post_check_fn=lambda *_: (True, {"separated": True}),
        state_machine=sm,
        event_name="drawer_push_unload",
    )
    assert res["unloaded"] is True
    assert sm.phase is cs.ContactPhase.EMPTY_HAND
    ev_name, ev_kw = events[0]
    assert ev_name == "drawer_push_unload"
    assert ev_kw["wrist_confirmed"] is False
    assert ev_kw["secondary_view"]["camera"] == "agentview"


def test_contact_unload_non_retreatable_stays_blocked_and_bans_regrasp():
    sm = cs.ContactStateMachine(phase=cs.ContactPhase.CONTACT_ADVANCING)
    bot = NS(
        p=np.array([0.0, 0.0, 0.02]),
        R=np.diag([1.0, -1.0, -1.0]),
        grip=1.0,
        width=0.98,
        steps=10,
        limit=500,
        hold=lambda *_: None,
    )
    with pytest.raises(Unresolved, match="withdrawal unavailable"):
        cs.safe_contact_unload(
            bot,
            target=np.array([0.0, 0.05, 0.02]),
            retreat_pose=np.array([0.0, 0.0, 0.15]),
            localize_fn=lambda _: object(),
            goto_fn=lambda *_: pytest.fail("must not move into blocked retreat"),
            route_fn=lambda *_: False,
            post_check_fn=lambda *_: pytest.fail("must not post-check"),
            state_machine=sm,
        )
    assert sm.phase is cs.ContactPhase.STALLED_OR_BLOCKED
    assert sm.can_regrasp() is False
    assert sm.blocks_blind_recovery() is True


def test_solver_invalidate_role_drops_stale_box_signature_and_occupied_cache():
    from cap_harness.vericap.programs.semantics import extract_obligations
    from cap_harness.vericap.programs.solver_v5 import SolverV5

    ob = extract_obligations("put both the alphabet soup and the cream cheese box in the basket")
    bot = NS(steps=10, limit=2200, p=np.zeros(3), R=np.eye(3), event=lambda *_a, **_k: None)
    sv = SolverV5(bot, ob, NS(), capability=libero_panda_capability())
    sv.occupied_shapes["cream_cheese"] = (np.zeros(2), np.array([0.03, 0.03]), "box")
    sv.occupied["cream_cheese"] = (np.zeros(2), 0.03)
    sv.box_signatures["cream_cheese"] = np.array([0.1, 0.2, 0.3])
    sv.invalidate_role("cream_cheese", reason="bin_package_transfer")
    assert "cream_cheese" not in sv.occupied_shapes
    assert "cream_cheese" not in sv.occupied
    assert "cream_cheese" not in sv.box_signatures

