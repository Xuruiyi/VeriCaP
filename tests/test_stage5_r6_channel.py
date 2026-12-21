import json
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest
import vericap_codex_author as c


def stream():
    return [
        dict(type="thread.started", thread_id="c63c81c1-9b01-41cf-8cef-31271982d701"),
        dict(type="item.completed", item=dict(id="0", type="error", message=c.WARNING)),
        dict(type="turn.started"),
        dict(
            type="item.completed",
            item=dict(id="1", type="agent_message", text="foo()", phase="final_answer"),
        ),
        dict(
            type="turn.completed",
            usage=dict(input_tokens=3, output_tokens=2, cached_input_tokens=2),
        ),
    ]


def encode(rows):
    return "\n".join(map(json.dumps, rows)).encode()


@pytest.mark.parametrize(
    "order",
    [
        "01234",
        "0234",
        "012234",
        "01324",
        "012344",
        "012334",
        "011234",
        "02134",
        "01243",
        "1234",
        "012340",
        "01234X",
        "01X234",
        "0123",
        "0124",
    ],
)
def test_order(order):
    rows = stream()
    raw = encode([rows[int(i)] if i.isdigit() else {"type": "future.event"} for i in order])
    if order in ("01234", "0234"):
        assert c.read_completion(raw) == ("foo()", rows[-1]["usage"])
    else:
        with pytest.raises(ValueError):
            c.read_completion(raw)


@pytest.mark.parametrize(
    "usage",
    [
        {},
        None,
        False,
        [],
        {"other": 8},
        {"input_tokens": 1},
        {"input_tokens": 0, "output_tokens": 1},
        {"input_tokens": True, "output_tokens": 1},
        {"input_tokens": 3, "output_tokens": -1},
        {"input_tokens": 1, "output_tokens": 1.1},
        {"input_tokens": 1, "output_tokens": 1, "cached_input_tokens": 2},
    ],
)
def test_reject_usage(usage):
    rows = stream()
    rows[-1]["usage"] = usage
    raw = encode(rows)
    with pytest.raises(ValueError):
        c.read_completion(raw)
    assert c.audit_output(raw)["usage_unknown"]


def test_rejected_event_audit():
    rows = stream()
    rows[1]["item"]["message"] += "unexpected"
    raw = encode(rows)
    with pytest.raises(ValueError):
        c.read_completion(raw)
    audit = c.audit_output(raw)
    assert c.classify(audit) == dict(
        failure_class="local_rejection", delivery_uncertain=False, isolation_violation=False
    )
    assert audit["raw_messages"] == ["foo()"] and audit["events"] == rows
    for raw in (b'{"type":"x","type":"y"}', b"null", b"[]", b'{"type":5}', b"{"):
        assert c.audit_output(raw)["event_types"] == [["unparsed", None]]
    for it in ("unknown", "file_change", "command_execution", "web_search"):
        rows[1]["item"]["type"] = it
        assert c.classify(c.audit_output(encode(rows)))["isolation_violation"] == (it != "unknown")


def _previous_ledger(tmp_path):
    if c.PREVIOUS.is_file():
        return c.PREVIOUS
    path = tmp_path / "previous-attempts.jsonl"
    retired = list(c.RETIRED_INPUTS.items())
    rows = []
    entries = [
        ("2b096ac75c5243e8b46d9999c376c3c4", retired[0][0], retired[0][1], "failed", True),
        ("prior-1", retired[1][0], retired[1][1], "interrupted", True),
        ("prior-2", "req-2", "view-2", "failed", False),
        ("prior-3", "req-3", "view-3", "succeeded", False),
        ("prior-4", "req-4", "view-4", "succeeded", False),
        ("prior-5", "req-5", "view-5", "succeeded", False),
    ]
    for aid, req, view, status, uncertain in entries:
        base = dict(attempt_id=aid, request_sha256=req, view_sha256=view, turn=1, attempt_number=1)
        rows.append(dict(base, phase="started", status="started"))
        rows.append(dict(base, phase="finished", status=status, delivery_uncertain=uncertain))
    path.write_text("\n".join(map(json.dumps, rows)) + "\n", encoding="utf-8")
    return path


@pytest.mark.parametrize(
    "failure",
    [
        "local_rejection",
        "forbidden_action",
        "delivery_unknown",
        "service_error",
        "launch_error",
        "success",
    ],
)
def test_transport(monkeypatch, tmp_path, failure):
    monkeypatch.setattr(c, "PREVIOUS", _previous_ledger(tmp_path))
    monkeypatch.setattr(c, "JOURNAL", tmp_path)
    monkeypatch.setattr(c, "sandbox", lambda *a: ([], None))
    monkeypatch.setattr(c, "check_login", lambda *a: None)

    def run(*a, **k):
        rows = stream()
        if failure == "service_error":
            raise subprocess.CalledProcessError(
                1, [], output=b'{"type":"turn.failed"}', stderr=b"Bearer abcdefghijklmnopqrst"
            )
        if failure == "launch_error":
            raise PermissionError
        if failure == "delivery_unknown":
            raise subprocess.TimeoutExpired([], 180, output=encode(rows[:4]))
        if failure == "local_rejection":
            rows[1]["item"]["message"] = "wrong"
        if failure == "forbidden_action":
            rows[1]["item"]["type"] = "command_execution"
        k["stdout"].write(encode(rows))
        return SimpleNamespace(stdout=None, stderr=b"", returncode=0)

    monkeypatch.setattr(c.subprocess, "run", run)
    client = c.CodexAuthor()
    journal = []
    client.attempt_callback = journal.append
    args = ({"turn": 1}, np.zeros((10, 10, 3)))
    if failure == "success":
        assert client.generate(*args).code == "foo()"
    else:
        with pytest.raises(c.AuthorAttemptError):
            client.generate(*args)
        assert journal[-1]["failure_class"] == failure
        assert "abcdefghijklmnop" not in str(journal)
    assert [r["phase"] for r in journal] == ["queued", "started", "finished"]
    assert journal[-1]["isolation_violation"] == (failure == "forbidden_action")
    assert journal[-1]["delivery_uncertain"] == (failure == "delivery_unknown")
    assert journal[-1]["usage_unknown"] == (
        failure in ("launch_error", "delivery_unknown", "service_error")
    )


def test_book(tmp_path):
    ledger = tmp_path / "ledger"

    def start(i):
        return dict(
            attempt_id=str(i) if i else "2b096ac75c5243e8b46d9999c376c3c4",
            phase="started",
            request_sha256=str(i),
            view_sha256=str(i),
        )

    ledger.write_bytes(
        encode([start(0), dict(start(0), phase="finished", status="failed")]) + b"\n"
    )
    for i in range(1, 8):
        with pytest.raises(c.AuthorAttemptError):
            c.book(ledger, start(0))
        c.book(ledger, start(i))
        with pytest.raises(c.AuthorAttemptError):
            c.book(ledger, start(i + 1))
        c.book(ledger, dict(start(i), phase="finished", status="succeeded"))
    with pytest.raises(c.AuthorAttemptError):
        c.book(ledger, start(8))


def test_versioned_warning_and_tamper():
    rows = stream()
    rows[1]["item"]["severity"] = "warning"
    record = dict(
        **c.audit_output(encode(rows)), cli_argv=c.command(), usage_status="recorded", returncode=0
    )
    assert c.verify_events(record) == "foo()"
    for field in ("usage", "events", "cli_argv", "raw_messages", "event_types"):
        with pytest.raises(ValueError):
            c.verify_events({**record, field: []})
    rows[1]["item"]["severity"] = "error"
    with pytest.raises(ValueError):
        c.read_completion(encode(rows))
