"""Regression tests for discrepancies between R10 registration, execution and scoring."""

from dataclasses import replace
import json
from types import SimpleNamespace as NS

import numpy as np
import pytest
import vericap_libero40_trial as trial
import vericap_r10_platforms as bench

from cap_harness.vericap.libero40.kitchen_vision import Unresolved
from cap_harness.vericap.programs import author_ledger as ledger
from cap_harness.vericap.programs.author_backend import AgyCLIBackend, AuthorAttemptError
from cap_harness.vericap.programs.capabilities import (
    libero_panda_capability,
    require_calibrated_capability,
)
from cap_harness.vericap.programs.exposure_index import (
    build_exposure_index,
    check_directory_coverage,
    query_exposure,
)


def receipt():
    return dict(
        attempt_id="try",
        phase="finished",
        provider="gemini_agy_cli",
        delivery_channel="agy_cli_auto",
        model_id="gemini-helium",
        reported_model="gemini-helium",
        effort="high",
        reported_effort="high",
        reported_model_labels=["Gemini Helium (High)"],
        cli_argv=[
            "agy", "--no-server", "--new-project", "--sandbox", "--mode", "auto",
            "--output-format", "stream-json", "--log-file", "<TMP_LOG>",
            "--print-timeout", "120s", "--model", "gemini-helium-high", "-p=<PROMPT>",
        ],
        status="succeeded",
        request_sha256="a" * 64,
        view_sha256="b" * 64,
        cli_log_sha256="c" * 64,
        raw_output_sha256="d" * 64,
        stream_file="try.jsonl",
        stream_sha256="e" * 64,
        usage_unknown=False,
        timed_out=False,
        delivery_uncertain=False,
        audit_evidence_complete=True,
        hook_gate_verified=True,
        external_access_count=0,
        zero_violation_certified=True,
        returncode=0,
        lock_wait_s=0.1,
        exec_s=1.0,
        total_s=1.1,
        usage=dict(input_tokens=50, output_tokens=10, total_tokens=60),
    )


@pytest.mark.parametrize(
    "key,value",
    [
        ("reported_model", "other"),
        ("reported_effort", None),
        ("provider", "codex"),
        ("returncode", 1),
        ("external_access_count", 1),
        ("hook_gate_verified", False),
        ("exec_s", True),
        ("request_sha256", "short"),
        ("delivery_uncertain", 0),
        ("usage", dict(input_tokens=1, output_tokens=3, total_tokens=9)),
        ("usage", dict(input_tokens=1, output_tokens=3, cache_read_input_tokens=2)),
    ],
)
def test_reject_conflicting_agy_receipts(key, value):
    r = receipt()
    assert ledger.validate_agy_receipt(r)["accepted"]
    assert not ledger.validate_agy_receipt({**r, key: value})["accepted"]


def test_queue_is_not_a_charge_and_ambiguous_views_stay_blocked(tmp_path):
    f = tmp_path / "book"
    rec = receipt()

    def write(*rows):
        f.write_text("".join(json.dumps(x) + "\n" for x in rows))

    start = {**rec, "phase": "started", "status": "in_flight"}
    q = {**rec, "phase": "queued", "status": "queued"}
    write(q)
    assert ledger.summarize_ledgers((f,))["started"] == 0
    assert not ledger.verify_ledger_integrity(f)["healthy"]
    with pytest.raises(ledger.CrossLedgerDuplicateError):
        ledger.check_cross_ledger_dedup("new", rec["view_sha256"], ledgers=(f,))
    write(q, start, rec)
    assert ledger.verify_ledger_integrity(f)["healthy"]
    assert ledger.summarize_ledgers((f,))["known_total_tokens"] == 60
    ledger.check_cross_ledger_dedup("new", "other", ledgers=(f,))
    write(q, start, {**rec, "reported_effort": "low"})
    with pytest.raises(ledger.CrossLedgerDuplicateError):
        ledger.check_cross_ledger_dedup("new", rec["view_sha256"], ledgers=(f,))
    write(q, start, {**rec, "effort": "low"})
    with pytest.raises(ledger.LedgerIntegrityError):
        ledger.verify_ledger_integrity(f)


def test_agy_cannot_append_to_sealed_ledger():
    agent = AgyCLIBackend(attempt_log_path=ledger.STOPPED_R8_LEDGER_REL)
    with pytest.raises(AuthorAttemptError, match="read-only"):
        agent.generate({}, None)


def test_malformed_stream_cannot_hide_tool_or_second_terminal():
    parse = AgyCLIBackend._parse_stream_json
    assert parse('{"event":"result","result":{"response":"ok"}}\n{"event":"result"}')["issues"]
    assert parse('{"event":"init","event":"result"}')["issues"]
    assert parse('{"event":"init"')["issues"]


def test_reset_only_and_nested_platform_index(tmp_path):
    rc = tmp_path / "partial/check/a/0000"
    rc.mkdir(parents=True)
    (rc / "initial.json").write_text(json.dumps(dict(digest="reset", episode={"seed": 42})))
    index = build_exposure_index(tmp_path)
    assert query_exposure(index, seed=42)[0]["exposure_class"] == "actual_exposure"
    d = tmp_path / "partial/family"
    d.mkdir()
    (d / "plan.json").write_text(
        json.dumps({"stage": "5.10-WP-E-families", "cases": ["stack_pos"]})
    )
    assert not check_directory_coverage(tmp_path, index)["complete"]
    assert (
        query_exposure(build_exposure_index(tmp_path), platform="robosuite_mujoco")[0]["case"]
        == "stack_pos"
    )


def test_native_override_overrides_template(tmp_path):
    slot = tmp_path / "one/foo/0000"
    slot.mkdir(parents=True)
    (slot.parents[1] / "plan.json").write_text(
        json.dumps(dict(rows=[dict(case="foo", instruction="and close", expected_initial="stale")]))
    )
    (slot / "native.json").write_text(
        json.dumps(dict(instruction_override="place only", initial_state_sha256="actual"))
    )
    [r] = build_exposure_index(tmp_path)["records"]
    assert (
        r["instruction"] == "place only"
        and r["initial_mismatch"]
        and r["initial_state_sha256"] == "actual"
    )


@pytest.mark.parametrize("bad", [-1, 0, True, 2201, 1.5])
def test_invalid_control_limit_before_policy_start(bad):
    with pytest.raises(ValueError, match="budget"):
        trial._policy(None, None, 0, NS(max_steps=2200), None, None, None, control_limit=bad)


def test_unload_uses_measured_width_and_needs_readback(monkeypatch):
    b = NS(steps=295, aperture=lambda: 0.23, tcp=lambda: np.array([0.0, 0.0, 0.15]))
    bot = bench._UnloadBot(b, None, lambda *a, **kw: None)
    assert bot.width == 0.23 and bot.steps == 295
    monkeypatch.setattr(bench, "_red_view", lambda *_: None)
    assert not bot.check({})[0] and not bot.confirm({})["confirmed"]
    with pytest.raises(Unresolved):
        bench._hold(NS(joints=list, aperture=lambda: 0.23), None, 1.0, 0)


def test_bench_rejects_unordered_incomplete_or_self_defined_trace():
    b = NS(
        case="trace_pos", red_gt=lambda: None, blue_gt=lambda: None, drawer_slide_gt=lambda: None
    )

    def ok(vertices):
        return bench.evaluate_ground_truth(
            b, [dict(tcp=v) for v in vertices], dict(vertices=vertices, solver_ok=True)
        )["passed"]

    assert ok(bench.TRIANGLE)
    assert not ok(bench.TRIANGLE[::-1])
    assert not ok(bench.TRIANGLE[:3])
    assert not ok([(0, 0, 0)] * 4)


def test_bench_requires_positive_confirmation_and_exact_negative():
    b = NS(
        case="stack_pos", red_gt=lambda: None, blue_gt=lambda: None, drawer_slide_gt=lambda: None
    )
    assert not bench.evaluate_ground_truth(b, [], dict(solver_ok=False))["passed"]
    b.case = "sequence_neg_oversized"
    assert not bench.evaluate_ground_truth(
        b, [], dict(solver_ok=False, diagnosis="seq_unresolved")
    )["passed"]


def test_nonpanda_geometry_cannot_be_selected_by_substring_or_blank_label():
    cap = libero_panda_capability()
    with pytest.raises(ValueError):
        require_calibrated_capability(
            cap, platform_name="IIWA_PandaGripper", require_custom_geometry=True
        )
    for overrides in [
        dict(envelope_source=" "),
        dict(tool_envelope_m=(1.0,)),
        dict(jaw_local_half=(0.1, np.nan, 0.1)),
    ]:
        with pytest.raises(ValueError):
            replace(cap, **overrides)


def test_transit_screen_uses_observed_route_and_includes_tall_obstacles():
    start, end = np.array([0.1, 0.12, 0.08]), np.array([0.23, 0.12, 0.08])
    pt = np.array([[0.15, 0.12, 0.12], [0.15, -0.12, 0.12]])
    assert bench._payload_sweep(pt, start, end) == [{"load": 1}]
    rise = np.array([0.0, 0.0, 0.12])
    assert bench._payload_sweep(pt, start + rise, end + rise) == [{"load": 0}]
    pt[0, 2] = 0.27
    assert bench._payload_sweep(pt, start + rise, end + rise) == [{"load": 1}]
    assert bench._payload_sweep(pt[:0], start, end) is None
