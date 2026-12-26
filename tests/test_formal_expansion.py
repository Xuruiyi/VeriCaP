"""Only substitute data and controlled host doubles. No service or physics."""

from dataclasses import replace
import json

import pytest
from vericap_expansion import run_window
from vericap_expansion_drill import Substitute, synthetic_plan, synthetic_receipt

from cap_harness.vericap.programs.expansion import (
    ANOMALIES,
    LIMITS,
    checkpoint,
    roll_window,
    validate_plan,
)


@pytest.fixture
def setup(tmp_path):
    return synthetic_plan(), tmp_path / "events.jsonl", Substitute()


def events(journal):
    return [json.loads(raw) for raw in journal.read_bytes().splitlines()]


@pytest.mark.parametrize(
    "change",
    [
        {"accepted_version": "another"},
        {"accepted_candidate": "another"},
        {"stage": "7-formal"},
        {"channel": "codex_cli"},
        {"planner": "v5-codex"},
        {"author_settings": {"model": "gpt-6.3-astra", "reasoning_effort": "xhigh"}},
        {"budget": {"model_attempts_max": 660.0}},
        {"budget": {"model_attempts_max": 1560}},
        {"max_attempts": 150},
    ],
)
def test_registration_requires_exact_acceptance_identity_and_budget(setup, change):
    plan, path, host = setup
    with pytest.raises(ValueError):
        run_window({**plan, **change}, path, host=host)
    assert not path.exists()
    assert not host.issued


@pytest.mark.parametrize(
    ("index", "change"),
    [
        (0, {"planner": "v5-codex"}),
        (0, {"slot": "1"}),
        (0, {"batch": True}),
        (0, {"layout": "mock-10"}),
        (10, {"axes": ["Task"]}),
        (11, {"task": "synthetic-1-0"}),
        (51, {"layout": "other"}),
        (51, {"seed": 7}),
        (239, {"arm": "model"}),
    ],
)
def test_malformed_row_rejected_before_first_slot(setup, index, change):
    plan, path, host = setup
    plan["rows"][index].update(change)
    with pytest.raises(ValueError):
        run_window(plan, path, host=host)
    assert not path.exists()


def test_duplicate_template_and_axis_pair_even_with_correct_totals(setup):
    plan, _, _ = setup
    for row in plan["rows"][60:120]:
        if row["task"] == "synthetic-2-0":
            row["task"] = "synthetic-1-0"
    with pytest.raises(ValueError, match="disjoint templates"):
        validate_plan(plan)
    plan = synthetic_plan()
    for row in plan["rows"][52:54]:
        row["axes"] = plan["rows"][50]["axes"]
    with pytest.raises(ValueError, match="five different"):
        validate_plan(plan)


@pytest.mark.parametrize("group", LIMITS)
def test_cross_batch_stop_precedes_outage(setup, group):
    plan, _, _ = setup
    rows = plan["rows"]
    # Put the decisive failure in batch three after an admissible prefix.
    indexes = [i for i, r in enumerate(rows) if r["group"] == group and r["arm"] == "model"]
    n = LIMITS[group]
    halfway = len(indexes) // 2
    start = indexes[halfway]
    failures = set(indexes[halfway // (n - 1) - 1 : halfway : halfway // (n - 1)])
    # Synthetic history is supplied directly to the unit under test.
    history = [
        replace(
            synthetic_receipt(row),
            passed=i not in failures,
            failure=f"f-{i}" if i in failures else "",
        )
        for i, row in enumerate(rows[:start])
    ]
    assert checkpoint(history, version=plan["version"])["decision"] == "continue"
    issued, reads, log = [], [], []

    def service():
        reads.append(True)
        if len(reads) > 1:
            raise OSError("window closed after decisive failure")
        return True

    def dispatch(row):
        issued.append(row["slot"])
        return replace(synthetic_receipt(row), passed=False, failure="new-cause")

    for _ in range(2):
        result = roll_window(
            plan, history, dispatch=dispatch, persist=log.append, service_ready=service
        )
        assert result["decision"] == "stop"
        assert result["stop"] == [group]
        assert result["groups"][group]["failures"] == n
        assert result["completed"] + result["unstarted"] == 240
        assert result["requests"] + result["avoided_request_ceiling"] == 660
    assert issued == [rows[start]["slot"]]
    assert reads == [True]


def test_stop_recovery_is_read_only_and_keeps_all_unstarted(setup):
    plan, path, host = setup
    host.receipt = lambda row: replace(
        host.receipts[row["slot"]], passed=False, failure=row["slot"]
    )
    original = host.run_slot

    def run(row):
        original(row)
        host.receipts[row["slot"]] = host.receipt(row)

    host.run_slot = run
    report = run_window(plan, path, host=host)
    assert report["stop"] == ["Position"]
    assert report["unstarted"] == 235
    assert report["avoided_model_slots"] == 215
    before = path.read_bytes()
    host.service_ready = lambda: pytest.fail("service unavailable")
    assert run_window(plan, path, host=host) == report
    assert before == path.read_bytes()


def test_outage_requires_exact_review_and_fresh_service_read(setup):
    plan, path, host = setup
    ready = host.service_ready
    calls = []

    def intermittent():
        calls.append(True)
        if len(calls) == 2:
            raise TimeoutError("do not log service response")
        return ready()

    host.service_ready = intermittent
    paused = run_window(plan, path, host=host)
    assert paused["completed"] == 1
    assert paused["pause"] == ["resources"]
    assert paused["available_calls"] == 657
    assert paused["service_error"] == "TimeoutError"
    assert b"do not log" not in path.read_bytes()
    host.approved = {(paused["prefix"], "other"), ("stale", "resources"), (1, "resources")}
    assert run_window(plan, path, host=host) == paused
    assert len(calls) == 2
    host.approved = {(paused["prefix"], "resources")}
    assert run_window(plan, path, host=host)["completed"] == 20
    assert len(calls) == 21
    assert events(path)[4]["release"] == dict(prefix=paused["prefix"], reasons=["resources"])
    assert run_window(plan, path, host=host, replay_only=True)["completed"] == 20


def test_systematic_pause_cannot_clear_a_new_prefix(setup):
    plan, path, host = setup
    original = host.run_slot

    def run(row):
        original(row)
        host.receipts[row["slot"]] = replace(synthetic_receipt(row), passed=False, failure="same")

    host.run_slot = run
    first = run_window(plan, path, host=host)
    assert first["completed"] == host.reads == 3
    assert first["pause"] == ["systematic/same"]
    host.approved = {(first["prefix"], "systematic/same")}
    second = run_window(plan, path, host=host)
    assert second["completed"] == 4
    assert second["prefix"] != first["prefix"]
    assert run_window(plan, path, host=host) == second
    assert host.reads == 4


@pytest.mark.parametrize("alert", sorted(ANOMALIES))
def test_alert_pause_comes_before_live_read(setup, alert):
    plan, path, host = setup
    original = host.run_slot

    def run(row):
        original(row)
        host.receipts[row["slot"]] = replace(
            synthetic_receipt(row), alerts=(alert,), failure="mock"
        )

    host.run_slot = run
    result = run_window(plan, path, host=host)
    stats = result["groups"]["Position"]
    assert stats["wins"] == 0
    if alert in ("protection_loss", "false_accept"):
        assert stats["failures"] == 1
    else:
        assert stats["unknown"] == 1
    assert result["decision"] == "pause"
    assert alert in result["pause"]
    assert host.reads == 1


@pytest.mark.parametrize(
    "bad",
    [
        {"slot": "wrong"},
        {"version": "wrong"},
        {"requests": True},
        {"requests": -1},
        {"requests": 4, "request_ids": ("a", "b", "c", "d")},
        {"requests": 0, "request_ids": ()},
        {"request_ids": ("a", "b", "a")},
        {"request_ids": ("mock-0-0", "x", "y")},
        {"tokens": -1},
        {"queue_s": float("nan")},
    ],
)
def test_bad_receipt_stays_unsettled_and_cannot_reissue(setup, bad):
    plan, path, host = setup
    original = host.run_slot

    def run(row):
        original(row)
        if row["slot"] == "1":
            host.receipts["1"] = replace(host.receipts["1"], **bad)

    host.run_slot = run
    for _ in range(2):
        with pytest.raises(ValueError, match=r"receipt|accounting"):
            run_window(plan, path, host=host)
    assert host.issued == ["0", "1"]
    assert events(path)[-1]["event"] == "reserved"


def test_concurrent_lock_and_crash_before_receipt(setup):
    plan, path, host = setup

    def interrupted(row):
        with pytest.raises(BlockingIOError):
            run_window(plan, path, host=host)
        host.issued.append(row["slot"])
        raise TimeoutError

    host.run_slot = interrupted
    with pytest.raises(TimeoutError):
        run_window(plan, path, host=host)
    host.service_ready = lambda: pytest.fail("live read during reconciliation")
    paused = run_window(plan, path, host=host)
    assert paused["in_flight"] == "0"
    assert paused["in_flight_request_ceiling"] == 3
    assert paused["unstarted"] == 239
    assert run_window(plan, path, host=host) == paused
    replays = []

    def replay(row):
        replays.append(row["slot"])
        host.receipts[row["slot"]] = synthetic_receipt(row)

    host.replay_only = replay
    report = run_window(plan, path, host=host, replay_only=True)
    assert report["completed"] == 1 and not report["in_flight"]
    assert run_window(plan, path, host=host, replay_only=True) == report
    assert host.issued == replays == ["0"]


def test_late_terminal_recovered_without_service(setup):
    plan, path, host = setup
    original = host.run_slot

    def interrupted(row):
        original(row)
        raise InterruptedError

    host.run_slot = interrupted
    with pytest.raises(InterruptedError):
        run_window(plan, path, host=host)
    result = run_window(plan, path, host=host)
    assert result["completed"] == 1
    assert result["decision"] == "checkpoint"
    assert host.reads == 1
    assert len(host.issued) == 1


def test_post_terminal_audit_failure_blocks_next_window(setup):
    plan, path, host = setup
    original = host.review

    def fail_at_review(*args):
        if host.issued:
            raise PermissionError
        return original(*args)

    host.review = fail_at_review
    with pytest.raises(PermissionError):
        run_window(plan, path, host=host)
    assert events(path)[-1]["event"] == "terminal"
    host.review = original
    assert run_window(plan, path, host=host)["completed"] == 20
    assert host.reads == 20
    assert events(path)[-1]["event"] == "review"


def test_truncated_or_changed_source_blocks_dispatch(setup):
    plan, path, host = setup
    run_window(plan, path, host=host)
    host.receipts["2"] = replace(host.receipts["2"], tokens=1)
    with pytest.raises(ValueError, match="prefix"):
        run_window(plan, path, host=host)
    with path.open("ab") as stream:
        stream.write(b'{"event":"partial"}')
    with pytest.raises(ValueError, match="partial"):
        run_window(plan, path, host=host)
    assert host.reads == 20


def test_no_authority_means_no_dispatch(setup):
    plan, path, host = setup
    host.review = lambda *_args: None
    with pytest.raises(ValueError, match="missing prefix review"):
        run_window(plan, path, host=host)
    assert not path.read_bytes()
    assert host.reads == 0


def test_equal_length_approvals_bound_to_actual_prefix(tmp_path):
    plan = synthetic_plan()
    prefixes = []
    for k in (0, 1):
        host = Substitute()

        def run(row, host=host, k=k):
            Substitute.run_slot(host, row)
            host.receipts[row["slot"]] = replace(
                synthetic_receipt(row), tokens=k, alerts=("scoring_anomaly",)
            )

        host.run_slot = run
        path = tmp_path / f"{k}.jsonl"
        paused = run_window(plan, path, host=host)
        assert paused["completed"] == 1
        prefixes.append(paused["prefix"])
    assert prefixes[0] != prefixes[1]
    host.approved = {(prefixes[0], reason) for reason in paused["pause"]}
    assert run_window(plan, path, host=host) == paused
    assert host.reads == 1


def test_original_receipt_type_change_rejected_even_if_values_compare_equal(setup):
    plan, path, host = setup
    run_window(plan, path, host=host)
    host.receipts["1"] = replace(host.receipts["1"], verified=1)
    with pytest.raises(ValueError, match="original receipt"):
        run_window(plan, path, host=host)
    assert host.reads == 20


def test_changed_registration_and_review_refused_on_resume(setup):
    plan, path, host = setup
    run_window(plan, path, host=host)
    different = dict(plan, candidate="other", accepted_candidate="other")
    with pytest.raises(ValueError, match="registration"):
        run_window(different, path, host=host)
    altered = path.with_name("modified-copy.jsonl")
    altered.write_bytes(path.read_bytes().replace(b'"completed":20', b'"completed":21'))
    with pytest.raises(ValueError, match="review disagrees"):
        run_window(plan, altered, host=host)
    assert host.reads == 20
