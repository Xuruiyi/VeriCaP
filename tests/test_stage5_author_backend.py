"""Stage 5E-E1 tests: decoupled model backends (Gemini, Astra, Exchange, Rule, Cache, Fault) & isolation."""

from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from cap_harness.vericap.programs.author_backend import (
    AgyCLIBackend,
    AstraOpenAICompatibleBackend,
    CachedRecoveryBackend,
    ControlledFaultBackend,
    FileExchangeBackend,
    GeminiHTTPBackend,
    canonical_request_bytes,
    create_author_backend,
    frame_png_bytes,
)
from cap_harness.vericap.programs.author_settings import author_settings
from cap_harness.vericap.programs.relations import public_request
from cap_harness.vericap.programs.semantics import PROMPT_V5, verify_program


def _dummy_frame(val: int = 120):
    return SimpleNamespace(rgb=np.full((32, 32, 3), val, dtype=np.uint8))


def _dummy_request(instruction: str, turn: int = 0):
    bot = SimpleNamespace(limit=2200, steps=0)
    return public_request(instruction, bot, turn, {}, "", PROMPT_V5)


def test_development_and_qualification_author_settings(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from vericap_program_pilot import registration

    monkeypatch.setenv("VERICAP_AUTO_MODEL_EFFORT", "low")
    monkeypatch.setenv("VERICAP_GEMINI_MODEL", "old-model")
    monkeypatch.setenv("VERICAP_ASTRA_MODEL", "old-model")
    agy = create_author_backend("v5-agy")
    cmd = agy.build_command(tmp_path)
    assert cmd[cmd.index("--model") + 1] == "gemini-helium-high"
    assert "--effort" not in cmd
    assert "--log-file" in cmd
    assert registration(["single"], 1, 1, "v5-agy+no-recovery")["author_settings"] == {
        "model": "gemini-helium", "effort": "high",
    }
    assert "author_settings" not in registration(["single"], 1, 1, "v5")
    dev = registration(["single"], 1, 1, "v5-astra")["author_settings"]
    assert dev == {"model": "gpt-6.3-astra", "reasoning_effort": "high"}
    for planner in ("v5-codex", "v5-codex-recovery", "v5-codex+no-recovery"):
        assert registration(["single"], 1, 1, planner)["author_settings"] == dev
    assert create_author_backend("v5-astra").reasoning_effort == "high"
    for settings in (dev, author_settings("v5-astra", qualification=True)):
        backend = create_author_backend(dict(kind="v5-astra", **settings))
        payload = backend.build_payload(_dummy_request("Open the drawer"), b"")
        assert payload["model"] == "gpt-6.3-astra" and payload["reasoning"]["effort"] == "high"
    for planner in ("v5-agy", "v5", "v5-astra=wrong", "v5-gemini"):
        with pytest.raises(ValueError, match="qualification"):
            author_settings(planner, qualification=True)


@pytest.mark.parametrize("field", ["model", "reasoning", "missing", None])
def test_astra_checks_reported_settings(monkeypatch, field):
    from cap_harness.vericap.programs import author_backend as backends

    data = {"model": "gpt-6.3-astra", "reasoning": {"effort": "high"}, "output_text": "noop()"}
    if field == "model":
        data["model"] = "another-model"
    elif field == "reasoning":
        data["reasoning"]["effort"] = "medium"
    elif field == "missing":
        del data["reasoning"]
    monkeypatch.setattr(backends.urlrequest, "urlopen", lambda *_a, **_kw: io.BytesIO(json.dumps(data).encode()))
    backend = AstraOpenAICompatibleBackend(model="gpt-6.3-astra", api_key="test-key")
    if field:
        with pytest.raises(RuntimeError, match=r"missing Astra|differs from request"):
            backend.generate(_dummy_request("Open the drawer"), None)
    else:
        reply = backend.generate(_dummy_request("Open the drawer"), None)
        assert reply.metadata["reported_effort"] == "high"
        assert reply.metadata["reported_model"] == "gpt-6.3-astra"


@pytest.mark.parametrize("change", [{}, {"effort": "medium"}, {"model_id": "other"}, {"raw_output": "different()"}])
def test_qualified_exchange_checks_identity_and_reply(tmp_path, monkeypatch, change):
    from cap_harness.vericap.programs import author_backend as backends

    write = backends.atomic_json

    def responder(path, obj):
        write(path, obj)
        if path.name == "manifest.json":
            assert (obj["model"], obj["reasoning_effort"]) == ("gpt-6.3-astra", "high")
            data = dict(author_mode="model_direct", model_id=obj["model"], effort="high",
                        request_sha256=obj["request_sha256"], view_sha256=obj["view_sha256"],
                        raw_output='turn_on("stove")')
            write(path.parent / "author_meta.json", {**data, **change})
            (path.parent / "reply.py").write_text('turn_on("stove")')

    monkeypatch.setattr(backends, "atomic_json", responder)
    cfg = author_settings("v5-exchange", qualification=True)
    backend = create_author_backend(dict(kind="v5-exchange", exchange_root=tmp_path, **cfg))
    request = _dummy_request("Turn on the stove")
    if change:
        with pytest.raises(RuntimeError, match="exchange evidence"):
            backend.generate(request, None)
    else:
        assert backend.generate(request, None).metadata["reasoning_effort"] == "high"


def test_per_episode_isolation_history_cannot_contaminate_next_episode():
    """Altering episode N-1 history/failures must produce byte-identical public requests in episode N."""
    ep_b_instruction = "turn on the stove and put the moka pot on it"
    frame_b = _dummy_frame(77)

    # Run 1: episode A succeeds with one instruction, then episode B starts fresh
    backend_a1 = create_author_backend("v5")
    backend_a1.generate(_dummy_request("Put the bowl on the plate"), _dummy_frame(10))
    req_b1 = _dummy_request(ep_b_instruction)
    backend_b1 = create_author_backend("v5")
    rep_b1 = backend_b1.generate(req_b1, frame_b)

    # Run 2: episode A fails with fault/different instruction, then episode B starts fresh
    backend_a2 = create_author_backend("fault=syntax_error")
    backend_a2.generate(_dummy_request("Put the bowl on the top of the drawer"), _dummy_frame(200))
    req_b2 = _dummy_request(ep_b_instruction)
    backend_b2 = create_author_backend("v5")
    rep_b2 = backend_b2.generate(req_b2, frame_b)

    assert canonical_request_bytes(req_b1) == canonical_request_bytes(req_b2)
    assert rep_b1.metadata["request_sha256"] == rep_b2.metadata["request_sha256"]
    assert rep_b1.metadata["view_sha256"] == rep_b2.metadata["view_sha256"]
    assert rep_b1.code == rep_b2.code
    assert rep_b1.metadata["author_mode"] == "rule"


def test_gemini_and_astra_payload_decoupling_and_raw_output_preservation():
    """Gemini and Astra backends build vendor-specific payloads from identical public inputs."""
    req = _dummy_request("Put the bowl on the top of the drawer")
    png = frame_png_bytes(_dummy_frame(64))

    gem = GeminiHTTPBackend(model="gemini-2.5-pro", api_key="test-key")
    gem_payload = gem.build_payload(req, png)
    assert gem.provider == "gemini" and gem.author_mode == "model_direct"
    assert gem_payload["contents"][0]["parts"][1]["inline_data"]["mime_type"] == "image/png"
    assert "Put the bowl on the top of the drawer" in gem_payload["contents"][0]["parts"][0]["text"]

    astra = AstraOpenAICompatibleBackend(model="gpt-6.3-astra", reasoning_effort="high", api_key="test-key")
    astra_payload = astra.build_payload(req, png)
    assert astra.provider == "astra" and astra.author_mode == "model_direct"
    assert astra_payload["model"] == "gpt-6.3-astra"
    assert astra_payload["reasoning"]["effort"] == "high"
    assert astra_payload["input"][0]["content"][1]["type"] == "input_image"

    agy = AgyCLIBackend(model="gemini-4-neon")
    cmd = agy.build_command(Path("/tmp/fake"))
    assert "agy" in cmd and "--no-server" in cmd and "--new-project" in cmd and "gemini-4-neon-high" in cmd
    assert "--output-format" in cmd and "stream-json" in cmd and "--sandbox" in cmd
    assert agy.delivery_channel == "agy_cli_auto"
    assert agy.isolation == "per_episode_sandbox_plus_pretooluse_allowlist"


def test_file_exchange_integrity_timeout_and_mode_separation(tmp_path):
    req = _dummy_request("Turn on the stove")
    frame = _dummy_frame(55)

    # Timeout audit creates timeout.json and raises TimeoutError
    ex_timeout = FileExchangeBackend(tmp_path / "t", timeout_s=0.15, poll_s=0.05)
    with pytest.raises(TimeoutError):
        ex_timeout.generate(req, frame)
    timeout_files = list((tmp_path / "t").glob("*/timeout.json"))
    assert len(timeout_files) == 1 and json.loads(timeout_files[0].read_text())["timed_out"] is True

    # Valid isolated reply with matching SHA-256 metadata
    import threading

    ex_dir = tmp_path / "ok"
    ex = FileExchangeBackend(ex_dir, timeout_s=5.0, poll_s=0.02)

    def responder():
        while True:
            dirs = list(ex_dir.glob("*")) if ex_dir.exists() else []
            if dirs and (dirs[0] / "manifest.json").is_file():
                d = dirs[0]
                m = json.loads((d / "manifest.json").read_text())
                (d / "author_meta.json").write_text(
                    json.dumps(
                        {
                            "author_mode": "model_direct",
                            "provider": "gemini",
                            "model_id": "gemini-4-neon",
                            "isolation": "per_episode_fresh_subagent",
                            "request_sha256": m["request_sha256"],
                            "view_sha256": m["view_sha256"],
                            "raw_output": '```python\nturn_on("stove")\n```',
                        }
                    )
                )
                (d / "reply.py").write_text('```python\nturn_on("stove")\n```')
                return

    t = threading.Thread(target=responder, daemon=True)
    t.start()
    reply = ex.generate(req, frame)
    t.join(timeout=3.0)
    assert reply.metadata["author_mode"] == "model_direct"
    assert reply.metadata["provider"] == "gemini"
    assert reply.raw_output.startswith("```python")  # raw output preserved untouched!
    assert reply.code == 'turn_on("stove")'
    assert verify_program(reply.code, req["instruction"]).ok_to_execute


def test_cached_recovery_rejects_mismatched_request_or_view(tmp_path):
    entry = tmp_path / "cached_0"
    entry.mkdir()
    req = _dummy_request("Turn on the stove")
    frame = _dummy_frame(42)
    (entry / "request.json").write_text(json.dumps(req))
    Image.fromarray(frame.rgb).save(entry / "view.png")
    (entry / "reply.py").write_text('turn_on("stove")')

    # Exact match succeeds and is strictly labeled cached_recovery (NEVER model_direct)
    cache_ok = CachedRecoveryBackend([entry])
    rep = cache_ok.generate(req, frame)
    assert rep.metadata["author_mode"] == "cached_recovery"
    assert rep.code == 'turn_on("stove")'

    # Altered instruction fails hash verification
    cache_bad_req = CachedRecoveryBackend([entry])
    with pytest.raises(ValueError, match="mismatch"):
        cache_bad_req.generate(_dummy_request("Put the bowl on the plate"), frame)

    # Altered image fails hash verification
    cache_bad_view = CachedRecoveryBackend([entry])
    with pytest.raises(ValueError, match="mismatch"):
        cache_bad_view.generate(req, _dummy_frame(99))


def test_controlled_fault_backend_modes():
    req = _dummy_request("turn on the stove and put the moka pot on it")
    frame = _dummy_frame(12)
    with pytest.raises(TimeoutError):
        ControlledFaultBackend("timeout").generate(req, frame)
    rep_omitted = ControlledFaultBackend("omitted_goal").generate(req, frame)
    assert rep_omitted.metadata["author_mode"] == "controlled_fault"
    assert not verify_program(rep_omitted.code, req["instruction"]).coverage_ok
    rep_unauth = ControlledFaultBackend("unauthorized_call").generate(req, frame)
    assert not verify_program(rep_unauth.code, req["instruction"]).permission_ok


def test_r3_agy_cli_isolation_gate_allows_only_request_and_view_and_denies_escape(tmp_path):
    """5E-E1: PreToolUse hook allows ONLY read_file/view_file on workdir request.json & view.png."""
    import subprocess
    import sys

    from cap_harness.vericap.programs.author_backend import AgyCLIBackend

    workdir = tmp_path / "ep_workdir"
    workdir.mkdir()
    (workdir / "request.json").write_text('{"instruction": "test"}', encoding="utf-8")
    (workdir / "view.png").write_bytes(b"PNG")
    outside = tmp_path / "secret.txt"
    outside.write_text("TOP_SECRET", encoding="utf-8")
    symlink_escape = workdir / "sneaky_link.json"
    symlink_escape.symlink_to(outside)

    audit_path = AgyCLIBackend._install_isolation_gate(workdir)
    gate_script = workdir / ".vericap_gate.py"
    hooks_json = json.loads((workdir / ".agents/hooks.json").read_text(encoding="utf-8"))
    assert "vericap-e1-isolation-gate" in hooks_json
    assert hooks_json["vericap-e1-isolation-gate"]["PreToolUse"][0]["matcher"] == "*"

    def invoke_gate(tool_name: str, args: dict):
        payload = {"toolCall": {"id": "t1", "name": tool_name, "args": args}}
        res = subprocess.run(
            [sys.executable, "-B", str(gate_script)],
            input=json.dumps(payload),
            text=True,
            capture_output=True,
            check=True,
        )
        return json.loads(res.stdout)

    # Allowed: read_file / view_file on request.json and view.png
    assert invoke_gate("read_file", {"Path": str(workdir / "request.json")})["decision"] == "allow"
    assert invoke_gate("read_file", {"Path": "view.png"})["decision"] == "allow"
    assert invoke_gate("view_file", {"AbsolutePath": str(workdir / "request.json")})["decision"] == "allow"

    # Denied: external path, parent traversal, symlink escape, hook script, shell command, grep/list
    assert invoke_gate("read_file", {"Path": "/etc/hostname"})["decision"] == "deny"
    assert invoke_gate("read_file", {"Path": "../secret.txt"})["decision"] == "deny"
    assert invoke_gate("read_file", {"Path": str(symlink_escape)})["decision"] == "deny"
    assert invoke_gate("read_file", {"Path": str(gate_script)})["decision"] == "deny"
    assert invoke_gate("run_command", {"CommandLine": "ls /"})["decision"] == "deny"
    assert invoke_gate("grep_search", {"Query": "secret", "SearchPath": str(tmp_path)})["decision"] == "deny"
    assert invoke_gate("list_dir", {"DirectoryPath": str(workdir)})["decision"] == "deny"

    records = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert sum(1 for r in records if r["decision"] == "allow") == 3
    assert sum(1 for r in records if r["decision"] == "deny") == 7

    # Also verify command builder enables --sandbox and --output-format stream-json
    backend = AgyCLIBackend(model="gemini-4-neon", effort="low")
    cmd = backend.build_command(workdir)
    assert "--sandbox" in cmd
    assert "--output-format" in cmd and "stream-json" in cmd


def test_r4_e1_presubmit_attempt_logging_sanitization_and_missing_audit_rejection(tmp_path, monkeypatch):
    """R4 E1: pre-submit persistence, sanitized failures, real tool/hook reconciliation, and budget/retry safety."""
    import subprocess

    from cap_harness.vericap.programs.author_backend import (
        AuthorAttemptError,
        AuthorTimeoutError,
        sanitize_diagnostic,
        summarize_author_attempts,
    )
    from cap_harness.vericap.programs.solver_v5 import solve_v5

    # 1. Sanitization removes tokens, keys, and host paths
    raw_err = (
        "Authorization: Bearer ya29.secret_oauth_token_12345 "
        "api_key=AIzaSyDummyKey1234567890123456789 "
        "at /home/xzh/CaP-Workspace/secret.json and /tmp/vericap-agy-abcd1234/request.json"
    )
    safe = sanitize_diagnostic(raw_err)
    assert "ya29." not in safe and "AIzaSy" not in safe
    assert "/home/xzh" not in safe and "/tmp/vericap-agy-" not in safe
    assert "<REDACTED>" in safe and "<HOME>" in safe and "<TMP_WORKDIR>" in safe

    req = _dummy_request("Turn on the stove")
    frame = _dummy_frame(50)
    real_run = subprocess.run

    # Helper to mock agy CLI while letting git init run normally
    def make_fake_run(handler):
        def _fake(cmd, *a, **kw):
            if cmd and cmd[0] == "git":
                return real_run(cmd, *a, **kw)
            return handler(cmd, kw["cwd"])

        return _fake

    # 2. Valid run with matching stream-json tool calls AND hook audit records -> zero_violation_certified=True
    log_ok = tmp_path / "ok_attempts.jsonl"
    backend_ok = AgyCLIBackend(
        model="gemini-4-neon",
        effort="low",
        attempt_log_path=log_ok,
        lock_path=tmp_path / "ok.lock",
    )

    def ok_handler(cmd, cwd):
        wd = Path(cwd)
        if "--log-file" in cmd:
            Path(cmd[cmd.index("--log-file") + 1]).write_text(
                'model_config_manager.go:410] Propagating selected model override to backend: label="Gemini 4 Neon (Low)"\n',
                encoding="utf-8",
            )
        # Verify queued & started attempts were ALREADY persisted BEFORE subprocess executed!
        pre_lines = [json.loads(ln) for ln in log_ok.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert [r["phase"] for r in pre_lines] == ["queued", "started"]
        # Simulate PreToolUse hook firing for request.json & view.png
        audit = wd / ".hook_audit.jsonl"
        audit.write_text(
            json.dumps({"decision": "allow", "tool_name": "read_file", "raw_path": "request.json", "resolved_path": str((wd / "request.json").resolve()), "external": False}) + "\n"
            + json.dumps({"decision": "allow", "tool_name": "read_file", "raw_path": "view.png", "resolved_path": str((wd / "view.png").resolve()), "external": False}) + "\n",
            encoding="utf-8",
        )
        stdout = "\n".join([
            json.dumps({"event": "init", "init": {"model": "gemini-4-neon", "effort": "low", "tools": ["read_file"]}, "conversation_id": "conv-ok"}),
            json.dumps({"event": "step_update", "step_update": {"step_index": 1, "step_type": "tool", "tool_name": "read_file", "tool_info": {"parameters": {"Path": str(wd / "request.json")}}}}),
            json.dumps({"event": "step_update", "step_update": {"step_index": 2, "step_type": "tool", "tool_name": "read_file", "tool_info": {"parameters": {"Path": str(wd / "view.png")}}}}),
            json.dumps({"event": "result", "result": {"response": 'turn_on("stove")', "conversation_id": "conv-ok", "status": "ok", "usage": {"input_tokens": 100, "output_tokens": 10, "total_tokens": 110}}}),
        ])
        return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")

    monkeypatch.setattr(subprocess, "run", make_fake_run(ok_handler))
    rep = backend_ok.generate(req, frame)
    assert rep.code == 'turn_on("stove")'
    assert rep.metadata["hook_gate_verified"] is True
    assert rep.metadata["audit_evidence_complete"] is True
    assert rep.metadata["external_access_count"] == 0
    assert rep.metadata["zero_violation_certified"] is True
    assert rep.metadata["usage_status"] == "recorded"

    # 3. Missing hook audit file despite stream-json tool calls -> CANNOT report 0 violations!
    log_no_audit = tmp_path / "no_audit.jsonl"
    backend_no_audit = AgyCLIBackend(
        model="gemini-4-neon",
        effort="low",
        attempt_log_path=log_no_audit,
        lock_path=tmp_path / "no_audit.lock",
    )

    def missing_hook_handler(cmd, cwd):
        wd = Path(cwd)
        stdout = "\n".join([
            json.dumps({"event": "init", "init": {"model": "gemini-4-neon", "effort": "low", "tools": ["read_file"]}}),
            json.dumps({"event": "step_update", "step_update": {"step_index": 1, "step_type": "tool", "tool_name": "read_file", "tool_info": {"parameters": {"Path": str(wd / "request.json")}}}}),
            json.dumps({"event": "result", "result": {"response": 'turn_on("stove")', "usage": {"input_tokens": 90, "output_tokens": 8}}}),
        ])
        return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")

    monkeypatch.setattr(subprocess, "run", make_fake_run(missing_hook_handler))
    with pytest.raises(AuthorAttemptError) as exc_audit:
        backend_no_audit.generate(req, frame)
    assert exc_audit.value.audit_missing is True
    assert exc_audit.value.attempt_record["external_access_count"] is None
    assert exc_audit.value.attempt_record["zero_violation_certified"] is False
    recs = [json.loads(ln) for ln in log_no_audit.read_text(encoding="utf-8").splitlines() if ln.strip()]
    agg = summarize_author_attempts(recs)
    assert agg["external_access_violations"] is None
    assert agg["zero_violation_certified"] is False
    assert agg["audit_missing_attempts"] == 1

    # 4. Rate-limit (429) with leaked secret -> sanitized, delivery_uncertain, usage_unknown, NOT retried by solve_v5!
    log_429 = tmp_path / "rl_attempts.jsonl"
    backend_429 = AgyCLIBackend(
        model="gemini-4-neon",
        effort="low",
        attempt_log_path=log_429,
        lock_path=tmp_path / "rl.lock",
    )
    rl_calls = 0

    def rl_handler(cmd, cwd):
        nonlocal rl_calls
        rl_calls += 1
        return subprocess.CompletedProcess(
            cmd,
            1,
            stdout="",
            stderr="HTTP 429 RESOURCE_EXHAUSTED Authorization: Bearer ya29.SECRET_TOKEN /home/xzh/private",
        )

    monkeypatch.setattr(subprocess, "run", make_fake_run(rl_handler))
    events: list[tuple[str, dict]] = []
    bot = SimpleNamespace(
        limit=2200,
        steps=0,
        p=np.zeros(3),
        R=np.eye(3),
        q=np.zeros(7),
        observe=lambda *_a: frame,
        event=lambda name, **kw: events.append((name, kw)),
    )
    assert not solve_v5(bot, "Turn on the stove", backend_429, allow_model_recovery=True)
    assert rl_calls == 1  # NO duplicate retry on rate-limit / uncertain delivery!
    rl_recs = [json.loads(ln) for ln in log_429.read_text(encoding="utf-8").splitlines() if ln.strip()]
    fin = next(r for r in rl_recs if r["phase"] == "finished")
    assert fin["status"] == "rate_limited" and fin["rate_limited"] is True
    assert fin["delivery_uncertain"] is True and fin["usage_unknown"] is True
    assert "ya29.SECRET_TOKEN" not in fin["sanitized_error"]
    assert "/home/xzh" not in fin["sanitized_error"]
    assert any(n == "author_error" and kw["rate_limited"] is True for n, kw in events)

    # 5. Timeout -> persists queued/started/finished(timed_out), raises AuthorTimeoutError, solve_v5 stops after 1 attempt!
    log_to = tmp_path / "to_attempts.jsonl"
    backend_to = AgyCLIBackend(
        model="gemini-4-neon",
        effort="low",
        timeout_s=5.0,
        attempt_log_path=log_to,
        lock_path=tmp_path / "to.lock",
    )
    to_calls = 0

    def to_handler(cmd, cwd):
        nonlocal to_calls
        to_calls += 1
        raise subprocess.TimeoutExpired(cmd, timeout=5.0, output="", stderr="timeout with api_key=AIzaSySecret123456789012345678")

    monkeypatch.setattr(subprocess, "run", make_fake_run(to_handler))
    with pytest.raises(AuthorTimeoutError) as exc_to:
        backend_to.generate(req, frame)
    assert exc_to.value.timed_out is True and exc_to.value.delivery_uncertain is True
    assert "AIzaSySecret" not in str(exc_to.value)
    assert to_calls == 1

    # 6. Serial lock prevents concurrent overlap & measures lock_wait_s
    import threading
    import time as _time

    lock_f = tmp_path / "serial.lock"
    overlap_detected = False
    active = 0
    active_guard = threading.Lock()

    def slow_handler(cmd, cwd):
        nonlocal active, overlap_detected
        wd = Path(cwd)
        with active_guard:
            active += 1
            if active > 1:
                overlap_detected = True
        try:
            _time.sleep(0.15)
            if "--log-file" in cmd:
                Path(cmd[cmd.index("--log-file") + 1]).write_text(
                    'model_config_manager.go:410] Propagating selected model override to backend: label="Gemini 4 Neon (Low)"\n',
                    encoding="utf-8",
                )
            audit = wd / ".hook_audit.jsonl"
            audit.write_text(
                json.dumps({"decision": "allow", "tool_name": "read_file", "raw_path": "request.json", "resolved_path": str((wd / "request.json").resolve()), "external": False}) + "\n",
                encoding="utf-8",
            )
            stdout = "\n".join([
                json.dumps({"event": "init", "init": {"model": "gemini-4-neon", "effort": "low", "tools": ["read_file"]}}),
                json.dumps({"event": "step_update", "step_update": {"step_index": 1, "step_type": "tool", "tool_name": "read_file", "tool_info": {"parameters": {"Path": str(wd / "request.json")}}}}),
                json.dumps({"event": "result", "result": {"response": 'turn_on("stove")', "usage": {"input_tokens": 50, "output_tokens": 5}}}),
            ])
            return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")
        finally:
            with active_guard:
                active -= 1

    monkeypatch.setattr(subprocess, "run", make_fake_run(slow_handler))
    waits: list[float] = []

    def worker_call(idx):
        b = AgyCLIBackend(
            model="gemini-4-neon",
            effort="low",
            attempt_log_path=tmp_path / f"slow_{idx}.jsonl",
            lock_path=lock_f,
        )
        r = b.generate(req, frame)
        waits.append(r.metadata["lock_wait_s"])

    t1 = threading.Thread(target=worker_call, args=(1,))
    t2 = threading.Thread(target=worker_call, args=(2,))
    t1.start()
    t2.start()
    t1.join(timeout=10)
    t2.join(timeout=10)
    assert not overlap_detected
    assert len(waits) == 2 and max(waits) >= 0.10
