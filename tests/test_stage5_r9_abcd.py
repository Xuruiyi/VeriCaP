"""Comprehensive Stage 5 Round 9 verification tests covering Work Packages A, B, C, and D."""

from __future__ import annotations

import ast
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
import vericap_author_quota as quota
import vericap_codex_author as author

from cap_harness.vericap.libero40.motion import down
from cap_harness.vericap.programs import (
    author_ledger,
    carried_planner,
    contact_state,
    exposure_index,
    recovery_policy,
)
from cap_harness.vericap.programs.capabilities import libero_panda_capability
from cap_harness.vericap.programs.geometry import Route
from cap_harness.vericap.programs.relations import Reading, SceneState
from cap_harness.vericap.programs.semantics import (
    classify_failure_kind,
    extract_obligations,
    verify_program,
)

# ---------------------------------------------------------------------------
# Work Package A: Author lifecycle, cross-ledger dedup, quota, corruption, late receipts
# ---------------------------------------------------------------------------


def test_wp_a_all_four_historical_unknowns_retained_and_blocked():
    assert len(author_ledger.HISTORICAL_UNKNOWN_REQUESTS) == 4
    ids = {e.attempt_id for e in author_ledger.HISTORICAL_UNKNOWN_REQUESTS}
    assert ids == {
        "2b096ac75c5243e8b46d9999c376c3c4",
        "240ca9f9a6ff46bbbf6fbf5d52f77c43",
        "b47e57419b154173a3b1f12f986c3790",
        "0d85fee12ba54629bc742c0862471f20",
    }
    for entry in author_ledger.HISTORICAL_UNKNOWN_REQUESTS:
        assert entry.charged is True
        assert entry.remote_terminal == "unknown"
        assert entry.usage_status == "unknown"
        with pytest.raises(author_ledger.CrossLedgerDuplicateError):
            author_ledger.check_cross_ledger_dedup(entry.request_sha256, "unused_view")
        with pytest.raises(author_ledger.CrossLedgerDuplicateError):
            author_ledger.check_cross_ledger_dedup("unused_req", entry.view_sha256)
        with pytest.raises(author_ledger.CrossLedgerDuplicateError):
            author_ledger.check_cross_ledger_dedup("u", "v", attempt_id=entry.attempt_id)


def test_wp_a_real_historical_ledgers_are_read_only_and_immutable():
    rep = author_ledger.verify_historical_immutability()
    for name, info in rep["ledgers"].items():
        if info["present"]:
            assert info["sha256_ok"] is True, f"ledger {name} changed!"
    with pytest.raises(author.AuthorAttemptError, match="read-only"):
        author.book(author.STOPPED_R8_LEDGER, {"phase": "started"})
    with pytest.raises(author.AuthorAttemptError, match="read-only"):
        author.book(author.CLOSED_LEDGER, {"phase": "started"})


def test_wp_a_ledger_corruption_truncation_and_identity_conflict(tmp_path):
    # Truncated line without trailing newline
    trunc = tmp_path / "trunc.jsonl"
    trunc.write_text('{"attempt_id":"a","phase":"started"}')
    with pytest.raises(author_ledger.LedgerIntegrityError, match="truncated"):
        author_ledger.verify_ledger_integrity(trunc)

    # Corrupted JSON
    bad = tmp_path / "bad.jsonl"
    bad.write_text("{not json\n")
    with pytest.raises(author_ledger.LedgerIntegrityError, match="corrupted"):
        author_ledger.verify_ledger_integrity(bad)

    # Duplicate JSON key
    dup = tmp_path / "dup.jsonl"
    dup.write_text('{"attempt_id":"a","phase":"started","phase":"finished"}\n')
    with pytest.raises(author_ledger.LedgerIntegrityError, match="duplicate"):
        author_ledger.verify_ledger_integrity(dup)

    # Identity conflict between started and finished
    conflict = tmp_path / "conflict.jsonl"
    conflict.write_text(
        json.dumps({"attempt_id": "a1", "phase": "started", "request_sha256": "r1"}) + "\n"
        + json.dumps({"attempt_id": "a1", "phase": "finished", "request_sha256": "r2"}) + "\n"
    )
    with pytest.raises(author_ledger.LedgerIntegrityError, match="identity conflict"):
        author_ledger.verify_ledger_integrity(conflict)

    # Cross-ledger dedup catches unresolved entry in another ledger file
    other = tmp_path / "other.jsonl"
    other.write_text(
        json.dumps({"attempt_id": "x9", "phase": "started", "request_sha256": "rx", "view_sha256": "vx"}) + "\n"
    )
    with pytest.raises(author_ledger.CrossLedgerDuplicateError):
        author_ledger.check_cross_ledger_dedup("rx", "other_view", ledgers=(other,))
    with pytest.raises(author_ledger.CrossLedgerDuplicateError):
        author_ledger.check_cross_ledger_dedup("other_req", "vx", ledgers=(other,))


def test_wp_a_late_receipt_reconciliation_never_credits_or_releases(tmp_path):
    tid = "01a2938c-a822-7b31-85da-d6cd1c499e51"
    rec = {
        "attempt_id": "a" * 32,
        "phase": "finished",
        "delivery_uncertain": True,
        "timed_out": True,
        "events": [{"type": "thread.started", "thread_id": tid}],
    }
    sp = tmp_path / f"{'a' * 32}.jsonl"
    # 1. Still unknown (no terminal)
    sp.write_text(
        json.dumps({"type": "thread.started", "thread_id": tid}) + "\n"
        + json.dumps({"type": "turn.started"}) + "\n"
        + json.dumps({"type": "error"}) + "\n"
    )
    out = author_ledger.classify_stream_receipt(rec, sp)
    assert out["status"] == "remote_unknown"
    assert author_ledger.classify_attempt_lifecycle(rec, stream_path=sp) is author_ledger.AttemptLifecycleState.REMOTE_UNKNOWN

    # 2. Late completion flagged for review only — never releases reply or credits slot!
    sp.write_text(
        json.dumps({"type": "thread.started", "thread_id": tid}) + "\n"
        + json.dumps({"type": "turn.started"}) + "\n"
        + json.dumps({"type": "turn.completed", "usage": {"input_tokens": 10, "output_tokens": 2}}) + "\n"
    )
    late = author_ledger.classify_stream_receipt(rec, sp)
    assert late["status"] == "late_completion_requires_review"
    assert late["credits_slot"] is False and late["releases_reply"] is False
    assert author_ledger.classify_attempt_lifecycle(rec, stream_path=sp) is author_ledger.AttemptLifecycleState.LATE_RECEIPT

    # 3. Late failure flagged for review with unknown usage
    sp.write_text(
        json.dumps({"type": "thread.started", "thread_id": tid}) + "\n"
        + json.dumps({"type": "turn.started"}) + "\n"
        + json.dumps({"type": "turn.failed"}) + "\n"
    )
    assert author_ledger.classify_stream_receipt(rec, sp)["status"] == "late_failure_usage_unknown_requires_review"

    # 4. Forbidden tool item -> isolation anomaly
    sp.write_text(
        json.dumps({"type": "thread.started", "thread_id": tid}) + "\n"
        + json.dumps({"type": "item.completed", "item": {"type": "command_execution"}}) + "\n"
    )
    assert author_ledger.classify_attempt_lifecycle(rec, stream_path=sp) is author_ledger.AttemptLifecycleState.ISOLATION_ANOMALY

    # 5. Thread mismatch -> identity conflict
    sp.write_text(
        json.dumps({"type": "thread.started", "thread_id": "11111111-1111-1111-1111-111111111111"}) + "\n"
    )
    assert author_ledger.classify_stream_receipt(rec, sp)["status"] == "identity_conflict"


def test_wp_a_quota_typed_errors_and_phase_metadata(monkeypatch):
    now = datetime.now(timezone.utc)
    with pytest.raises(quota.QuotaUnavailable) as exc_info:
        quota.check_window({}, now)
    assert exc_info.value.reason_code == "missing_rate_limits"
    assert exc_info.value.error_class == "SchemaError"

    good = {
        "rate_limits": {
            "weekly": {"window_minutes": 10080, "remaining_percent": 75.0},
            "event_timestamp": (now - timedelta(seconds=10)).isoformat(),
        }
    }
    monkeypatch.setattr(quota, "_read_status", lambda: good)
    monkeypatch.setattr(quota.shutil, "disk_usage", lambda *_: NS(free=50 * 1024**3))
    res = quota.quota_check(reserve_seconds=60, phase="submit")
    assert res["phase"] == "submit" and res["refreshed"] is False and res["remaining"] == 75.0

    # Disk too low
    monkeypatch.setattr(quota.shutil, "disk_usage", lambda *_: NS(free=1 * 1024**3))
    with pytest.raises(quota.QuotaUnavailable) as low_disk:
        quota.quota_check()
    assert low_disk.value.reason_code == "storage_reserve" and low_disk.value.error_class == "LowDisk"


def test_wp_a_exposure_index_builder_and_query(tmp_path):
    batch = tmp_path / "b1"
    slot = batch / "oven" / "0000"
    slot.mkdir(parents=True)
    (batch / "plan.json").write_text(json.dumps({
        "planner": "v5",
        "snapshot_sha256": "abc123def456",
        "rows": [{"case": "oven", "slot": 0, "episode": {"suite": "libero_10", "task_id": 9, "seed": 999, "init_mode": "seeded"}, "instruction": "put the mug in the microwave"}],
    }))
    (slot / "row.json").write_text(json.dumps({"development": {"strict": True}}))
    idx = exposure_index.build_exposure_index(tmp_path)
    assert idx["total_records"] == 1 and idx["by_family"] == {"hinged_cavity": 1}
    assert exposure_index.query_exposure(idx, seed=999, suite="libero_10", task_id=9)
    assert exposure_index.query_exposure(idx, instruction="PUT the mug IN the microwave")
    assert not exposure_index.query_exposure(idx, seed=1000)


# ---------------------------------------------------------------------------
# Work Package B: Obligations, failure taxonomy, unified state & all 8 counterexamples
# ---------------------------------------------------------------------------


def test_wp_b_obligation_records_and_failure_taxonomy():
    ob = extract_obligations("Open the top drawer then place the akita black bowl in the top drawer")
    recs = ob.compile_records()
    action_recs = [r for r in recs if r["kind"] == "action"]
    assert len(action_recs) == 2
    assert any(r["verb"] == "open" for r in action_recs)
    assert any(r["required_measurements"] for r in action_recs)
    assert classify_failure_kind("understanding_error") == "semantic_mismatch"
    assert classify_failure_kind("missing_capability") == "capability_missing"
    assert classify_failure_kind("insufficient_evidence") == "insufficient_observation"
    assert classify_failure_kind("geometric_conflict") == "geometric_infeasible"


def test_wp_b_all_eight_counterexamples():
    # 1. Equivalent object identity swap / receiver swap
    assert not verify_program(
        'place("white_mug", "right_plate")', "Put the white mug on the left plate"
    ).ok_to_execute
    # 2. Occlusion & reappearance (stale reading cannot satisfy is_fresh)
    st = SceneState()
    st.set_baseline("red_mug", Reading("base", (0.1, 0.2, 0.1), 0, 0.018), protected=True)
    st.measure("red_mug", Reading("rim", (0.1, 0.2, 0.1), 5, 0.018))
    assert st.is_fresh("red_mug", current_step=6, max_age_steps=10)
    st.mark_visibility("red_mug", "occluded", step=10, reason="foreground")
    assert not st.is_fresh("red_mug")
    assert len(st.observation_gaps) == 1
    st.measure("red_mug", Reading("rim", (0.1, 0.2, 0.1), 20, 0.018))
    assert st.is_fresh("red_mug", current_step=21, max_age_steps=10)

    # 3. Object moved then returned to origin: baseline write-once & loss CANNOT be cleared
    with pytest.raises(ValueError, match="immutable baseline"):
        st.set_baseline("red_mug", Reading("base", (0.9, 0.9, 0.1), 25, 0.018), protected=True)
    st.record_loss("red_mug", 12, reason="displaced", displacement_m=0.045)
    st.measure("red_mug", Reading("rim", (0.1, 0.2, 0.1), 26, 0.018))
    st.invalidate("red_mug", reason="post_recovery")
    assert st.has_loss("red_mug") is True

    # 4. Multi-item task with only 1 of 2 completed
    multi_ver = verify_program(
        'place("alphabet_soup", "basket")',
        "Put both the alphabet soup and the tomato sauce in the basket",
    )
    assert not multi_ver.ok_to_execute and multi_ver.failure_kind == "semantic_mismatch"

    # 5. Conditional untriggered branch NEVER produces completed/True fact
    st.record_skipped("place:on(bowl,plate)", ("bowl", "plate"), 30)
    assert "place:on(bowl,plate)" in st.skipped
    assert not st.holds("place:on(bowl,plate)")
    assert st.facts["place:on(bowl,plate)"].status == "skipped"
    assert st.facts["place:on(bowl,plate)"].value is None
    # Proper conditional DSL accepted; wrong polarity rejected; canonical equivalence accepted
    cond_instr = "Put the bowl on the plate only if the top drawer is open"
    assert verify_program('if is_open("top_drawer"):\n    place("bowl", "plate")', cond_instr).ok_to_execute
    assert verify_program('if not is_closed("top_drawer"):\n    place("bowl", "plate")', cond_instr).ok_to_execute
    assert not verify_program('if not is_open("top_drawer"):\n    place("bowl", "plate")', cond_instr).ok_to_execute
    assert not verify_program('place("bowl", "plate")', cond_instr).ok_to_execute

    # 6. Wrong spatial referent
    assert not verify_program(
        'b = select("bowl", "between", "stove", "ramekin")\nplace(b, "plate")',
        "Put the bowl between the plate and the ramekin on the plate",
    ).ok_to_execute

    # 7. Stale measurement reuse after recovery / invalidation
    st.measure("bowl", Reading("rim", (0.2, 0.3, 0.05), 31, 0.01))
    st.record_fact("place:on(bowl,plate)", True, ("bowl",), 32, source="agentview")
    assert st.holds("place:on(bowl,plate)")
    st.invalidate("bowl", reason="recovery_rescan")
    assert not st.holds("place:on(bowl,plate)")
    assert not st.is_fresh("bowl")
    assert st.facts["place:on(bowl,plate)"].invalidation_reason == "recovery_rescan"

    # 8. False rejection / false acceptance checks on aliases, contrastive colors & negations
    assert verify_program(
        'b = select("bowl", "between", "plate", "ramekin")\nplace(b, "plate", relation="on", qualifier="akita black")',
        "Pick the akita black bowl between the plate and the ramekin and place it on the plate",
    ).ok_to_execute
    assert not verify_program(
        'place("bowl", "plate")\nplace("bowl", "stove")',
        "Put the white bowl on the plate and the black bowl on the stove",
    ).ok_to_execute
    assert not verify_program(
        'place("bowl", "bottom_drawer", relation="in")\nclose_drawer("bottom_drawer")',
        "Put the bowl in the bottom drawer and do not close the drawer",
    ).ok_to_execute
    # Ensure independent evaluator never imports semantics.py
    for eval_path in (
        Path("src/cap_harness/validation/evaluators/development.py"),
        Path("src/cap_harness/validation/evaluators/common_declarations.py"),
    ):
        tree = ast.parse(eval_path.read_text(encoding="utf-8"))
        imports = [
            ast.dump(n) for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))
        ]
        assert not any("semantics" in imp for imp in imports), f"{eval_path} must not depend on semantics.py"


# ---------------------------------------------------------------------------
# Work Package C: Shared carried planner screening, error margins & ranking modes
# ---------------------------------------------------------------------------


def test_wp_c_conservative_clearance_and_error_bounds():
    signed, err = carried_planner.conservative_clearance(
        0.012, trans_err_m=0.003, angular_err_rad=0.05, load_radius_m=0.08,
        tracking_err_m=0.002, discretization_err_m=0.0,
    )
    assert signed == pytest.approx(0.003) and err == pytest.approx(0.009)
    signed2, _ = carried_planner.conservative_clearance(
        0.012, trans_err_m=0.003, angular_err_rad=0.10, load_radius_m=0.08,
        tracking_err_m=0.002, discretization_err_m=0.0,
    )
    assert signed2 == pytest.approx(-0.001)


def test_wp_c_shared_screening_separates_generation_filtering_ranking_and_attribution():
    cap = replace(
        libero_panda_capability(),
        path_planner=lambda p0, R0, q0, p, R: np.array([q0, q0 + 0.05]),
    )
    route = Route(np.zeros(3), down(), np.zeros(7), 0, cap)
    pts = (np.array([0.0, 0.0, 0.2]), np.array([0.1, 0.0, 0.2]), np.array([0.1, 0.0, 0.1]))
    c_fixed = carried_planner.CandidateSpec(
        "c_fixed_tight_successor", "bin_pack", ("a", "b"), ("a", "b"), "pack_a_first",
        legs=((pts, down()),), nominal_margin_m=0.030, successor_margin_m=0.005, visibility_risk=0.8,
        overhead_ticks=30,
    )
    c_better = carried_planner.CandidateSpec(
        "c_successor_friendly", "bin_pack", ("a", "b"), ("b", "a"), "pack_b_first",
        legs=((pts, down()),), nominal_margin_m=0.025, successor_margin_m=0.022, visibility_risk=0.0,
        overhead_ticks=30,
    )
    c_bad_sweep = carried_planner.CandidateSpec(
        "c_blocked", "bin_pack", ("a", "b"), ("a", "b"), "blocked",
        legs=((pts, down()),), nominal_margin_m=0.050, successor_margin_m=0.050, overhead_ticks=30,
    )
    cloud = np.array([[0.1, 0.1, 0.1]])

    def sweep(spec):
        if spec.candidate_id == "c_blocked":
            return [{"palm": 5}, {"palm": 0}, {"palm": 0}]
        return [{"palm": 0}, {"palm": 0}, {"palm": 0}]

    sel_fixed = carried_planner.select_candidate(
        [c_fixed, c_better, c_bad_sweep], route, cloud, caller="bin_pack",
        remaining_ticks=500, ranking_mode="fixed_baseline", sweep_fn=sweep,
    )
    sel_cur = carried_planner.select_candidate(
        [c_fixed, c_better, c_bad_sweep], route, cloud, caller="bin_pack",
        remaining_ticks=500, ranking_mode="current_only", sweep_fn=sweep,
    )
    sel_succ = carried_planner.select_candidate(
        [c_fixed, c_better, c_bad_sweep], route, cloud, caller="bin_pack",
        remaining_ticks=500, ranking_mode="successor_aware", sweep_fn=sweep,
    )
    # All three share identical hard-filtering (c_blocked rejected in every mode!)
    for sel in (sel_fixed, sel_cur, sel_succ):
        assert sel.feasible_count == 2 and sel.rejected_by_stage == {"entry_sweep": 1}
    assert sel_fixed.chosen.candidate.candidate_id == "c_fixed_tight_successor"
    assert sel_cur.chosen.candidate.candidate_id == "c_fixed_tight_successor"
    assert sel_succ.chosen.candidate.candidate_id == "c_successor_friendly"

    # Missing cloud conservatively marks occlusion/insufficient_observation, never proves impossible!
    sel_miss = carried_planner.select_candidate(
        [c_better], route, np.empty((0, 3)), caller="bin_pack",
        remaining_ticks=500, sweep_fn=sweep,
    )
    assert sel_miss.chosen is None
    assert sel_miss.failure_attribution["status"] == "insufficient_observation"
    assert sel_miss.failure_attribution["proves_physical_impossibility"] is False


# ---------------------------------------------------------------------------
# Work Package D: Contact state machine, safe unload reuse & layered recovery
# ---------------------------------------------------------------------------


def test_wp_d_contact_state_machine_safety_guards():
    sm = contact_state.ContactStateMachine()
    assert sm.can_regrasp() and not sm.blocks_blind_recovery()

    # Cannot enter CONFIRMED_RELEASED without BOTH open_verified and object_evidence
    with pytest.raises(contact_state.InvalidContactTransition):
        sm.transition(
            contact_state.ContactPhase.CONFIRMED_RELEASED, step=1,
            evidence={"open_verified": True, "object_evidence": False},
        )
    with pytest.raises(contact_state.InvalidContactTransition):
        sm.transition(
            contact_state.ContactPhase.CONFIRMED_RELEASED, step=1,
            evidence={"open_verified": False, "object_evidence": True},
        )

    # OPEN_UNCONFIRMED blocks retreat/empty_hand/regrasp/blind recovery
    sm.transition(contact_state.ContactPhase.OPEN_UNCONFIRMED, step=5, target_role="bowl")
    assert sm.blocks_blind_recovery() and not sm.can_regrasp()
    with pytest.raises(contact_state.InvalidContactTransition):
        sm.transition(contact_state.ContactPhase.EMPTY_HAND, step=6)
    sm.transition(
        contact_state.ContactPhase.CONFIRMED_RELEASED, step=10,
        evidence={"open_verified": True, "object_evidence": True},
    )
    assert sm.can_regrasp() and not sm.blocks_blind_recovery()

    # Stall detection prevents resuming contact_advancing directly from stalled_or_blocked
    sm.transition(contact_state.ContactPhase.CONTACT_ADVANCING, step=11, target_role="plate")
    assert not sm.record_progress(0.020, step=12)
    assert not sm.record_progress(0.0199, step=13)
    assert sm.record_progress(0.0198, step=14)
    assert sm.phase is contact_state.ContactPhase.STALLED_OR_BLOCKED
    with pytest.raises(contact_state.InvalidContactTransition):
        sm.transition(contact_state.ContactPhase.CONTACT_ADVANCING, step=15)


def test_wp_d_safe_contact_unload_records_secondary_view_and_guards_retreat():
    sm = contact_state.ContactStateMachine(phase=contact_state.ContactPhase.CONTACT_ADVANCING, target_role="drawer")
    holds, moves, events = [], [], []
    bot = NS(
        steps=100, limit=1000, grip=0.0, width=0.1,
        p=np.array([0.4, 0.2, 0.08]), R=down(),
        hold=lambda n=8: holds.append(n),
        event=lambda name, **kw: events.append((name, kw)),
    )
    out = contact_state.safe_contact_unload(
        bot,
        target=np.array([0.4, 0.3, 0.08]),
        localize_fn=lambda b: {"xyz": b.p.copy()},
        confirm_view_fn=lambda b, obj: {"confirmed": True, "camera": "wrist"},
        post_check_fn=lambda b, obj: (True, {"residual": 0.004}),
        retreat_pose=np.array([0.4, 0.14, 0.08]),
        min_budget_ticks=40,
        require_open_jaw=False,
        require_downward_wrist=False,
        max_contact_z=None,
        state_machine=sm,
        event_name="drawer_push_unload",
        role="bottom_drawer",
        goto_fn=lambda b, p, rot, spd: moves.append(p.tolist()),
        route_fn=lambda b, poses: True,
    )
    assert out["unloaded"] is True and holds == [1, 8] and len(moves) == 1
    assert sm.last_secondary_view == {"step": 100, "confirmed": True, "camera": "wrist"}
    assert sm.phase is contact_state.ContactPhase.EMPTY_HAND


def test_wp_d_layered_recovery_priority_and_barriers():
    # Protection loss or contact barrier always forces SAFE_STOP even if model allowed
    d_loss = recovery_policy.select_recovery_decision(
        reason="moved", category="protection_violated", barrier="protection_lost",
        recoverable=False, digest="d1", seen_digests=set(), steps_before=10, steps_now=20,
        remaining_ticks=500, historical_losses=("red_mug",), allow_model_recovery=True,
        alternatives=("rescan",),
    )
    assert d_loss.layer is recovery_policy.RecoveryLayer.SAFE_STOP

    # Pre-motion sensor unavailable -> LOCAL_ADJUST stationary reread
    d_l1 = recovery_policy.select_recovery_decision(
        reason="depth_missing", category="sensor_unavailable", barrier=None,
        recoverable=True, digest="d2", seen_digests=set(), steps_before=10, steps_now=10,
        remaining_ticks=500, observation_retry_available=True, allow_model_recovery=True,
        alternatives=("observe",),
    )
    assert d_l1.layer is recovery_policy.RecoveryLayer.LOCAL_ADJUST

    # Pre-motion with alternative candidate -> CHANGE_METHOD_OR_ORDER
    d_l3 = recovery_policy.select_recovery_decision(
        reason="rim_blocked", category="geometric_conflict", barrier=None,
        recoverable=True, digest="d3", seen_digests=set(), steps_before=10, steps_now=10,
        remaining_ticks=500, has_alternative_candidate=True, allow_model_recovery=True,
    )
    assert d_l3.layer is recovery_policy.RecoveryLayer.CHANGE_METHOD_OR_ORDER

    # Post-motion insufficient evidence with deterministic resolve -> REMEASURE_AND_RESOLVE before model!
    d_l2 = recovery_policy.select_recovery_decision(
        reason="occluded", category="insufficient_evidence", barrier=None,
        recoverable=True, digest="d4", seen_digests=set(), steps_before=10, steps_now=20,
        remaining_ticks=500, deterministic_resolve_available=True, allow_model_recovery=True,
        alternatives=("observe",),
    )
    assert d_l2.layer is recovery_policy.RecoveryLayer.REMEASURE_AND_RESOLVE

    # Only falls through to MODEL_PATCH when deterministic exhausted AND channel available
    d_l4 = recovery_policy.select_recovery_decision(
        reason="unresolved", category="insufficient_evidence", barrier=None,
        recoverable=True, digest="d5", seen_digests=set(), steps_before=10, steps_now=20,
        remaining_ticks=500, deterministic_resolve_available=False, allow_model_recovery=True,
        author_channel_available=True, alternatives=("rescan",),
    )
    assert d_l4.layer is recovery_policy.RecoveryLayer.MODEL_PATCH

    # Blocked author channel -> SAFE_STOP (never fake model call!)
    d_blocked = recovery_policy.select_recovery_decision(
        reason="unresolved", category="insufficient_evidence", barrier=None,
        recoverable=True, digest="d6", seen_digests=set(), steps_before=10, steps_now=20,
        remaining_ticks=500, deterministic_resolve_available=False, allow_model_recovery=True,
        author_channel_available=False, alternatives=("rescan",),
    )
    assert d_blocked.layer is recovery_policy.RecoveryLayer.SAFE_STOP
