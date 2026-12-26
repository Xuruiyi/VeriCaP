"""Offline-only tests. A fake transport cannot be selected by a registration."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import json
from pathlib import Path
from types import SimpleNamespace
import uuid

import numpy as np
import pytest
import vericap_astra_subscription as sub
import vericap_author_quota as quota
import vericap_r12_host as host

from cap_harness.vericap.programs.author_backend import AuthorAttemptError
from cap_harness.vericap.programs.author_settings import ASTRA_MODEL
from cap_harness.vericap.programs.relations import public_request
from cap_harness.vericap.programs.semantics import PROMPT_V5

NOW = datetime.now(timezone.utc)
VIEW = np.zeros((32, 32, 3), dtype=np.uint8)
REQUEST = public_request("put the bowl on the plate", SimpleNamespace(limit=2200, steps=0), 0, {}, "", PROMPT_V5)
ANSWER = 'place("bowl", "plate")'


def limits():
    return dict(event_timestamp=NOW.isoformat(), rate_limits=dict(
        limit_id="codex", primary_5h=dict(window_minutes=10080, remaining_percent=0.5,
                                          resets_at=int(NOW.timestamp()) + 3600), secondary_weekly=None))


def test_reported_window_not_position_or_legacy_threshold(monkeypatch):
    status = limits()
    assert list(quota.subscription_windows(status, NOW)["by_minutes"]) == ["10080"]
    status["rate_limits"]["secondary_weekly"] = dict(window_minutes=300, remaining_percent=0,
                                                     resets_at=int(NOW.timestamp()) + 50)
    with pytest.raises(quota.QuotaUnavailable, match="service_pause"):
        quota.subscription_windows(status, NOW)
    with pytest.raises(quota.QuotaUnavailable, match="stale"):
        quota.subscription_windows(limits(), NOW + timedelta(hours=1))
    reads = iter([None, None, limits()])

    def read():
        if item := next(reads):
            return item
        raise quota.QuotaUnavailable("status_read_error")

    monkeypatch.setattr(quota, "_read_status", read)
    assert quota.subscription_check(phase="submit")["reads"] == 3


def fake_launch(root, payload, png, start):
    start()
    usage = dict(input_tokens=100, output_tokens=10)
    identity = str(uuid.uuid4())
    stream = [dict(type="thread.started", thread_id=identity), dict(type="turn.started"),
              dict(type="turn.completed", usage=usage)]
    events = [*stream[:2], dict(type="item.completed", item=dict(id="item_0", type="agent_message",
                                                                 text=ANSWER)), stream[-1]]
    attrs = [
        dict(type="session_meta", id=identity, model_provider="openai", cwd="/public", cli_version="mock"),
        dict(type="turn_context", turn_id="turn-" + identity, model=ASTRA_MODEL, effort="high", cwd="/public"),
        dict(type="thread_settings_applied", thread_id=identity, model=ASTRA_MODEL, reasoning_effort="high"),
        dict(type="token_usage_record", thread_id=identity, turn_id="turn-" + identity, response_id="fake-" + identity,
             model=ASTRA_MODEL, usage=dict(usage, total_tokens=110)),
    ]
    (root / "identity.json").write_text(json.dumps(attrs))
    for key, rows in [("stream", stream), ("reply", events)]:
        (root / f"{key}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    return dict(**sub.verify_attribution(attrs, identity, usage), usage=usage, returncode=0,
                raw_output_sha256=sub.sha256_bytes(ANSWER.encode()),
                reply_sha256=sub.sha256_bytes((root / "reply.jsonl").read_bytes()))


@pytest.fixture
def backend(tmp_path, monkeypatch):
    monkeypatch.setattr(sub, "_launch", fake_launch)
    monkeypatch.setattr(sub, "subscription_check", lambda **kw: dict(kw))
    return sub.SubscriptionAuthor(ledger=tmp_path / "subscription.jsonl", registration="test",
                                  max_requests=3, opportunity="slot", authorize=lambda phase: None)


def test_concurrent_resume_once_and_no_cross_slot(backend, monkeypatch):
    with ThreadPoolExecutor(2) as pool:
        result = list(pool.map(lambda _: backend.generate(REQUEST, VIEW), range(2)))
    assert result[0] == result[1] and result[0].code == ANSWER
    assert len(sub.read_ledger_strict(backend.ledger)) == 3
    monkeypatch.setattr(sub, "subscription_check", lambda **kw: pytest.fail("online recovery"))
    assert backend.generate(REQUEST, VIEW) == result[0]
    with pytest.raises(AuthorAttemptError, match="changed"):
        backend.generate(REQUEST, VIEW + 1)
    backend.registration = "other"
    with pytest.raises(AuthorAttemptError, match="mixed"):
        backend.generate(REQUEST, VIEW)


def test_verified_not_sent_preserves_identical_queue(backend, monkeypatch):
    def reject(**kw):
        if kw["phase"] == "submit":
            raise quota.QuotaUnavailable("service_pause")
        return kw

    monkeypatch.setattr(sub, "subscription_check", reject)
    with pytest.raises(AuthorAttemptError, match="not submitted"):
        backend.generate(REQUEST, VIEW)
    queued, = sub.read_ledger_strict(backend.ledger)
    assert queued["phase"] == "queued"
    monkeypatch.setattr(sub, "subscription_check", lambda **kw: kw)
    with pytest.raises(AuthorAttemptError, match="changed"):
        backend.generate(REQUEST, VIEW + 1)
    assert backend.generate(REQUEST, VIEW).metadata["attempt_id"] == queued["attempt_id"]


def test_unknown_after_boundary_never_reissued(backend, monkeypatch):
    def interrupted(root, payload, png, start):
        start()
        raise SystemExit(137)

    monkeypatch.setattr(sub, "_launch", interrupted)
    with pytest.raises(SystemExit):
        backend.generate(REQUEST, VIEW)
    monkeypatch.setattr(sub, "_launch", fake_launch)
    with pytest.raises(AuthorAttemptError, match="possible prior"):
        backend.generate(REQUEST, VIEW)
    assert len(sub.read_ledger_strict(backend.ledger)) == 2


@pytest.mark.parametrize("idx,field,value", [(0, "model_provider", "api"), (1, "effort", "medium"),
                                              (2, "reasoning_effort", "xhigh"), (3, "model", "other"),
                                              (3, "response_id", None)])
def test_configuration_does_not_replace_attribution(backend, idx, field, value):
    meta = backend.generate(REQUEST, VIEW).metadata
    assert meta["reported_model"] is meta["reported_effort"] is None
    p = backend.ledger.parent / meta["attempt_id"] / "identity.json"
    rows = json.loads(p.read_bytes())
    rows[idx][field] = value
    p.write_text(json.dumps(rows))
    with pytest.raises(ValueError):
        backend.generate(REQUEST, VIEW)


def test_no_default_old_ledger(backend):
    with pytest.raises(ValueError):
        sub.SubscriptionAuthor(ledger=Path("/tmp/attempts-r8.jsonl"), registration="a",
                               max_requests=3, opportunity="a", authorize=lambda _: None)
    with pytest.raises(AuthorAttemptError):
        backend.generate(dict(REQUEST, seed=98100001), VIEW)
    assert not backend.ledger.exists()


def authorization(tmp_path, *, op="channel_probe", expired=False, bad_sig=False):
    key = tmp_path / "key"
    key.write_bytes(uuid.uuid4().hex.encode())
    key.chmod(0o600)
    folder = tmp_path / "panel"
    folder.mkdir()
    lock_path = folder / "lock.json"
    lock = dict(stage="5-channel-probe" if op == "channel_probe" else "5C-development-only",
                channel=sub.CHANNEL, snapshot="a" * 64, host_sha256="b" * 64,
                operator_key_sha256=host._sha256_file(key), budget=dict(model_attempts_max=3),
                ledger=str(folder / "subscription.jsonl"))
    lock_path.write_text(json.dumps(lock))
    payload = dict(issuer="operator", stage=lock["stage"], allowed_operations=[op],
                   nonce=uuid.uuid4().hex, panel_dir=str(folder), snapshot_sha256=lock["snapshot"],
                   host_sha256=lock["host_sha256"], registration_sha256=host._sha256_file(lock_path),
                   ledger=lock["ledger"], resource_envelope=lock["budget"],
                   issued_at=(NOW - timedelta(hours=1)).isoformat(),
                   expires_at=(NOW + timedelta(minutes=-1 if expired else 20)).isoformat())
    if op == "run_panel":
        path = folder / "admitted.json"
        path.write_text("{}")
        payload["admission_sha256"] = host._sha256_file(path)
    digest = hmac.new(key.read_bytes(), sub.canonical_request_bytes(payload), hashlib.sha256).hexdigest()
    auth = tmp_path / "auth.json"
    auth.write_text(json.dumps(dict(schema_version="vericap-external-auth-v1", payload=payload,
                                    signature_hmac_sha256="0" * 64 if bad_sig else digest)))
    auth.chmod(0o600)
    return dict(lock=lock, lock_path=lock_path, folder=folder, run=op == "run_panel",
                probe=op == "channel_probe", subscription=True, auth_path=auth, trust_key_path=key)


@pytest.mark.parametrize("fault", ["expired", "wrong_signature", "different_panel", "wrong_stage", "wrong_op"])
def test_scope(tmp_path, fault):
    kw = authorization(tmp_path, expired=fault == "expired", bad_sig=fault == "wrong_signature")
    if fault == "different_panel":
        kw["folder"] = tmp_path / "elsewhere"
    if fault == "wrong_stage":
        kw["lock"]["stage"] = "7-formal"
    if fault == "wrong_op":
        kw["probe"] = False
    with pytest.raises(ValueError):
        host.verify_external_authorization(**kw)


@pytest.mark.parametrize("op", ["channel_probe", "run_panel", "reset_preflight"])
def test_single_consumption_and_exact_admission(tmp_path, op):
    kw = authorization(tmp_path, op=op)

    def run(_):
        try:
            host.verify_external_authorization(**kw)
            return True
        except ValueError as exc:
            assert "consumed" in str(exc)
            return False

    with ThreadPoolExecutor(2) as pool:
        assert sum(pool.map(run, range(2))) == 1
    if op == "run_panel":
        (kw["folder"] / "admitted.json").write_text('{"change":true}')
        with pytest.raises(ValueError, match="admission"):
            host.verify_external_authorization(**kw, consume_nonce=False)


def test_audit_exact_packet_and_response(backend, tmp_path):
    from PIL import Image

    folder = tmp_path / "slot"
    (folder / "views").mkdir(parents=True)
    Image.fromarray(VIEW).save(folder / "views/0000-agentview.png")
    req = dict(instruction=REQUEST["instruction"],
               subscription=dict(opportunity="slot", registration="test", ledger=str(backend.ledger)))
    plan = dict(registration_sha256="test", ledger=str(backend.ledger), author_settings=sub.ACTOR)
    events = [dict(event="public_frame", step=0, camera="agentview", masked=False, depth_pixels=128)]
    attempts = []
    proposals = []

    def capture(record):
        attempts.append(dict(record, event="author_attempt", step=0))
        events.append(attempts[-1])

    backend.attempt_callback = capture
    for turn in range(2):
        request = dict(REQUEST, turn=turn)
        code, meta = backend(request, VIEW)
        proposal = dict(request, event="proposal", step=0, code=code, author_meta=meta)
        proposals.append(proposal)
        events.append(proposal)
    for key, rows in [("events", events), ("author_attempts", attempts)]:
        (folder / f"{key}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))

    def verify():
        sub.verify_slot(folder, req, plan, attempts, proposals, 2200)

    verify()
    proposals[-1]["code"] = "unsupported()"
    with pytest.raises(ValueError):
        verify()
    proposals[-1]["code"] = ANSWER
    Image.fromarray(VIEW + 1).save(folder / "views/0000-agentview.png")
    with pytest.raises(ValueError, match="edit"):
        verify()


def test_author_interruption_with_real_controls_is_not_restartable(tmp_path):
    from cap_harness.vericap.programs.recovery_audit import (
        DuplicateSubmissionError,
        guard_slot_submission,
    )

    (tmp_path / "issued.jsonl").write_text('{}\n' * 138)
    (tmp_path / "native.jsonl").write_text('{}\n' * 139)
    with pytest.raises(DuplicateSubmissionError, match="never restart"):
        guard_slot_submission(tmp_path, {}, plan={"channel": sub.CHANNEL}, phase="native")


def test_projection_ignores_private_session_metadata(tmp_path):
    path = tmp_path / "test.jsonl"
    path.write_text(json.dumps(dict(type="session_meta", payload=dict(id="public", account="private"))) + "\n")
    assert "private" not in str(sub.attribution(path))
    with path.open("a") as stream:
        stream.write(json.dumps(dict(type="response_item", payload=dict(type="function_call"))) + "\n")
    with pytest.raises(ValueError, match="tool"):
        sub.attribution(path)


@pytest.mark.parametrize("state,verified,pending,expected", [
    ("interrupted_prefix", True, False, "technical_missing"),
    ("needs_replay_only", True, False, "replay_only"),
    ("needs_replay_only", False, False, "technical_missing"),
    ("needs_replay_only", True, True, "hold"),
    ("complete", True, False, "read_only"),
    ("complete", False, False, "technical_missing"),
    ("unstarted", False, False, "unstarted"),
])
def test_offline_recovery_route(state, verified, pending, expected):
    from vericap_subscription_panel import disposition

    info = SimpleNamespace(status=state, delivery_ambiguous=False)
    assert disposition(info, verified=verified, pending=pending) == expected
    info.delivery_ambiguous = True
    assert disposition(info, verified=verified, pending=pending) == "hold"


def test_thread_reuse_across_distinct_responses_is_blocked(backend, monkeypatch):
    thread = backend.generate(REQUEST, VIEW).metadata["thread_id"]

    def changed(*args):
        return dict(fake_launch(*args), thread_id=thread)

    monkeypatch.setattr(sub, "_launch", changed)
    with pytest.raises(AuthorAttemptError, match="held"):
        backend.generate(dict(REQUEST, turn=1), VIEW)
    with pytest.raises(ValueError, match="unresolved"):
        sub.ledger_state(backend.ledger)


def test_registered_client_version_is_hard_gate(backend):
    backend.cli_version = "codex-cli unavailable"
    with pytest.raises(AuthorAttemptError, match="held"):
        backend.generate(REQUEST, VIEW)
    assert sub.read_ledger_strict(backend.ledger)[-1]["usage"]["input_tokens"] == 100


@pytest.mark.parametrize("conflict", ["missing_settings", "inflated_total", "boolean_count"])
def test_auditor_identity_counterexamples(backend, conflict):
    record = backend.generate(REQUEST, VIEW).metadata
    path = backend.ledger.parent / record["attempt_id"] / "identity.json"
    rows = json.loads(path.read_bytes())
    if conflict == "missing_settings":
        rows.pop(2)
    elif conflict == "inflated_total":
        rows[-1]["usage"]["total_tokens"] += 1
    else:
        rows[-1]["usage"]["input_tokens"] = True
    with pytest.raises(ValueError):
        sub.verify_attribution(rows, record["thread_id"], record["usage"])


def test_no_lane_before_authorization_or_reservation(monkeypatch, tmp_path):
    import vericap_subscription_panel as panel

    def busy():
        raise RuntimeError("no free development lane")

    subject = panel.Panel.__new__(panel.Panel)
    subject.panel = tmp_path
    subject.load_plan = lambda: {"stage": "5-integration", "rows": [{"case": "open_fixture"}]}
    subject.authorize = lambda **kw: pytest.fail("consumed a grant before obtaining a lane")
    monkeypatch.setattr(panel, "development_lane", busy)
    with pytest.raises(RuntimeError, match="no free development lane"):
        subject.run()
    assert not list(tmp_path.iterdir())


def test_rebind_refuses_source_with_any_worker_evidence(monkeypatch, tmp_path):
    import vericap_subscription_panel as panel

    monkeypatch.setattr(panel, "BASE", tmp_path)
    subject = panel.Panel.__new__(panel.Panel)
    subject.panel = tmp_path / "r15_integration_new"
    subject.lock = dict(stage="5-integration", rows=[{"key":"test"}], prior_preflight={"batch":"r15_integration_old"})
    source = tmp_path / "r15_integration_old"
    source.mkdir()
    for f in (".supervisor.lock", "admitted.json", "code", "check", "plan.json", "design.json",
              "preflight.json", "dedup.json", "dev-declarations.json", "test.reserved", "subscription.jsonl"):
        (source / f).touch()
    with pytest.raises(ValueError, match="absence"):
        subject.rebind_preflight()
