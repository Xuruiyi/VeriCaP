"""Offline counterexamples found during the R9 review."""

from dataclasses import replace
import json
import shutil
from types import SimpleNamespace as NS

import numpy as np
import pytest
import vericap_codex_author as codex
from vericap_libero40_gate import LIBRARY, program_files

from cap_harness.vericap.libero40 import contact_state as cs
from cap_harness.vericap.libero40.kitchen_vision import Unresolved
from cap_harness.vericap.programs import author_backend
from cap_harness.vericap.programs import author_ledger as ledger
from cap_harness.vericap.programs import carried_planner as cp
from cap_harness.vericap.programs.exposure_index import build_exposure_index, query_exposure
from cap_harness.vericap.programs.geometry import footprints
from cap_harness.vericap.programs.relations import Reading, SceneState
from cap_harness.vericap.programs.semantics import verify_program


def test_host_proposal_is_checked_in_its_actual_bundle(tmp_path):
    target = tmp_path / LIBRARY
    shutil.copytree(LIBRARY, target, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copyfile(target / "kitchen_oven.py", target / "oven_support.py")
    shutil.copyfile("scripts/vericap_libero40_proposals/inclined.py", target / "kitchen_oven.py")
    assert LIBRARY + "oven_support.py" in program_files(tmp_path, "kitchen_oven")


def test_sealed_book_denied_before_login(monkeypatch):
    monkeypatch.setattr(codex, "sandbox", lambda *_: pytest.fail("unexpected sandbox"))
    with pytest.raises(codex.AuthorAttemptError, match="read-only"):
        codex.CodexAuthor().generate({"turn": 0}, np.ones((2, 2, 3), np.uint8))


def test_retired_view_is_blocked_across_channels(monkeypatch):
    monkeypatch.setattr(
        author_backend, "sha256_bytes", lambda _: ledger.HISTORICAL_UNKNOWN_REQUESTS[-1].view_sha256
    )
    agent = author_backend.AgyCLIBackend()
    monkeypatch.setattr(agent, "_record_attempt", lambda *_: pytest.fail("unexpected queue entry"))
    with pytest.raises(author_backend.AuthorAttemptError, match="retired"):
        agent.generate({"turn": 0}, np.ones((2, 2, 3), np.uint8))


def test_duplicate_and_missing_history_must_not_be_ignored(tmp_path):
    old = tmp_path / "a"
    old.write_text('{"phase":"started","attempt_id":"123"}\n')
    with pytest.raises(ledger.LedgerIntegrityError, match="duplicate"):
        ledger.summarize_ledgers((old, old))
    with pytest.raises(ledger.LedgerIntegrityError, match="missing"):
        ledger.summarize_ledgers((tmp_path / "missing",))
    old.write_text(
        '{"phase":"started","attempt_id":"123","turn":0}\n{"phase":"finished","attempt_id":"123"}\n'
    )
    with pytest.raises(ledger.LedgerIntegrityError, match="identity"):
        ledger.summarize_ledgers((old,))
    old.write_text('{"phase":"started","attempt_id":"123","v":1e400}\n')
    with pytest.raises(ledger.LedgerIntegrityError):
        ledger.read_ledger_strict(old)


@pytest.mark.parametrize(
    "middle", [[], ["turn.started", "turn.started"], ["turn.started", "bogus"]]
)
def test_incomplete_or_conflicting_turn_cannot_be_used_as_terminal(tmp_path, middle):
    thread = dict(type="thread.started", thread_id="01a2938c-a822-7b31-85da-d6cd1c499e51")
    rows = [
        thread,
        *[dict(type=k) for k in middle],
        dict(type="turn.completed", usage=dict(input_tokens=5, output_tokens=2)),
    ]
    stream = tmp_path / "example.jsonl"
    stream.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert (
        ledger.classify_stream_receipt(dict(attempt_id="example", events=[thread]), stream)[
            "status"
        ]
        == "identity_conflict"
    )


def test_exposure_covers_preflight_only_and_position_controls(tmp_path):
    group = tmp_path / "dev/position-controls"
    folder = group / "check/neutral/0000"
    folder.mkdir(parents=True)
    (folder / "initial.json").write_text('{"digest":"initial"}')
    (group / "reset-plan.json").write_text('{"rows":[{"case":"neutral","episode":{"seed":17}}]}')
    index = build_exposure_index(tmp_path)
    hits = query_exposure(index, initial_state_sha256="initial")
    assert len(hits) == 1 and hits[0]["source_status"] == "preflight_reset"
    with pytest.raises(ValueError, match="lock"):
        build_exposure_index(tmp_path, extra_locks=(tmp_path / "missing",))


def test_readings_do_not_change_identity_or_revive_occluded_evidence():
    state = SceneState()
    rd = Reading("rim", (0.4, 0.1), 10, 0.002, instance_id="one", version=99)
    state.set_baseline("cup", rd)
    current = state.measure("cup", rd)
    assert current.version > state.objects["cup"].initial_baseline.version
    assert not state.is_fresh("cup", current_step=9, max_age_steps=3)
    for wrong in (
        replace(rd, instance_id="two"),
        replace(rd, valid=False),
        replace(rd, xyz_m=(float("nan"), 0.1)),
        replace(rd, step=9),
    ):
        with pytest.raises(ValueError):
            state.measure("cup", wrong)
    state.record_fact("placed", True, ("cup",), 10)
    state.mark_visibility("cup", "occluded", step=11)
    assert not state.objects["cup"].readings["rim"].valid
    assert not state.summary()["facts_true"]
    with pytest.raises(ValueError):
        state.measure("cup", rd)


def test_compile_records_on_actual_verification_wire():
    result = verify_program('place("bowl","plate")', "Put the bowl on the plate").to_dict()
    assert result["failure_kind"] == "none"
    assert "gripper:release_aperture" in result["obligations"][0]["required_measurements"]


@pytest.mark.parametrize("mode", cp.RANKING_MODES)
def test_shared_hard_checks_apply_before_any_ranking(mode):
    pt = np.ones(3)
    spec = cp.CandidateSpec(
        "a",
        "bin_pack",
        ("g",),
        ("a",),
        "pick",
        (((pt,), np.eye(3)),),
        nominal_margin_m=0.02,
        apply_error_margin=True,
    )
    route = NS(ticks=10, extend=lambda *_: route)

    def choose(item, **kw):
        return cp.select_candidate(
            [item],
            route,
            np.ones((1, 3)),
            caller="bin_pack",
            remaining_ticks=100,
            ranking_mode=mode,
            **kw,
        )

    assert not choose(spec).chosen
    sweep = lambda _: [{"load": 0}]
    assert choose(spec, sweep_fn=sweep).chosen
    assert not choose(spec, sweep_fn=sweep, require_loaded_return=True).chosen
    for bad in (
        replace(spec, successor_margin_m=0.005),
        replace(spec, trans_err_m=np.nan),
        replace(spec, return_from_leg=4),
        replace(spec, overhead_ticks=-1),
    ):
        assert not choose(bad, sweep_fn=sweep).chosen
    for hits in (None, np.nan, -1, 0.1):
        assert not choose(spec, sweep_fn=lambda _: [{"palm": hits}]).chosen


def test_tight_unequal_cans_have_a_positive_robust_placement():
    basket = NS(span=np.array([0.156749, 0.168054]))
    cans = [NS(span=[d, d]) for d in (0.063534, 0.065567)]
    places, gap = max(footprints(basket, cans, []), key=lambda p: p[1])
    assert gap > 0.006
    assert np.linalg.norm(places[0] - places[1]) >= sum(c.span[0] / 2 for c in cans) + gap
    for xy, c in zip(places, cans, strict=True):
        assert np.min(basket.span / 2 - 0.018 - abs(xy) - c.span[0] / 2) >= gap - 1e-10


@pytest.mark.parametrize(
    "phase",
    [
        cs.ContactPhase.POSSIBLE_HOLD,
        cs.ContactPhase.VERIFIED_HOLD,
        cs.ContactPhase.OPEN_UNCONFIRMED,
        cs.ContactPhase.EVIDENCE_UNKNOWN,
        cs.ContactPhase.STALLED_OR_BLOCKED,
        cs.ContactPhase.PENDING_UNLOAD,
    ],
)
def test_no_empty_hand_from_jaw_only(phase):
    sm = cs.ContactStateMachine(phase=phase)
    assert sm.blocks_blind_recovery()
    with pytest.raises(cs.InvalidContactTransition):
        sm.transition(cs.ContactPhase.EMPTY_HAND, step=10, evidence={"open_verified": True})


def test_unload_rejects_failed_retreat_even_if_postcheck_would_pass():
    sm = cs.ContactStateMachine(phase=cs.ContactPhase.CONTACT_ADVANCING)
    bot = NS(
        p=np.zeros(3),
        R=np.diag([1.0, -1.0, -1.0]),
        grip=1.0,
        width=0.99,
        steps=1,
        limit=400,
        hold=lambda *_: None,
    )
    with pytest.raises(Unresolved, match="retreat failed"):
        cs.safe_contact_unload(
            bot,
            target=bot.p,
            retreat_pose=np.array([0, 0, 0.1]),
            localize_fn=lambda _: object(),
            goto_fn=lambda *_: False,
            route_fn=lambda *_: True,
            post_check_fn=lambda *_: pytest.fail("failed retreat"),
            state_machine=sm,
        )
    assert sm.phase is cs.ContactPhase.STALLED_OR_BLOCKED


def test_resolve_before_changing_method_and_never_repeat_identical_failure():
    from cap_harness.vericap.programs.recovery_policy import RecoveryLayer, select_recovery_decision

    options = dict(
        reason="unseen item",
        category="insufficient_evidence",
        barrier=None,
        recoverable=True,
        digest="same",
        steps_before=8,
        steps_now=8,
        remaining_ticks=100,
        deterministic_resolve_available=True,
        has_alternative_candidate=True,
    )
    assert (
        select_recovery_decision(**options, seen_digests=set()).layer
        is RecoveryLayer.REMEASURE_AND_RESOLVE
    )
    stop = select_recovery_decision(**options, seen_digests={"same"})
    assert stop.layer is RecoveryLayer.SAFE_STOP and stop.repeat_blocked


def test_receipt_unknown_does_not_become_healthy(tmp_path):
    book = tmp_path / "ledger"
    book.write_text(
        '{"attempt_id":"key","phase":"started"}\n'
        '{"attempt_id":"key","phase":"finished","delivery_uncertain":true}\n'
    )
    info = ledger.verify_ledger_integrity(book)
    assert not info["healthy"] and info["unresolved_ids"] == ["key"]
