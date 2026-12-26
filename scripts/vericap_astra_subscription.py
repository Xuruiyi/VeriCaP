"""Isolated ChatGPT subscription author and read-only receipt verification.

Each request gets a private CLI home. Only selected attribution fields survive
from the rollout. The prompt, single image, raw answer and terminal usage live
beside the stage ledger, outside the author mount.
"""
from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import uuid

from vericap_aspire_author import sandbox
from vericap_author_quota import subscription_check
from vericap_codex_author import (
    _append,
    _submit,
    audit_output,
    check_login,
    check_retired,
    command,
    read_completion,
    verify_stream_file,
)

from cap_harness.vericap.programs.author_backend import (
    AuthorAttemptError,
    AuthorBackend,
    AuthorReply,
    RuleAuthorBackend,
    _strip_code_fences,
    canonical_request_bytes,
    frame_png_bytes,
    sha256_bytes,
    validate_public_request_payload,
)
from cap_harness.vericap.programs.author_ledger import _strict_json_line, read_ledger_strict
from cap_harness.vericap.programs.author_settings import author_settings

ACTOR = author_settings("v5-astra", qualification=True)
CHANNEL = "codex_subscription"
TIMEOUT = 180


def subscription_command():
    # Ephemeral exec only reports a thread ID. Keep the temporary rollout for
    # attribution until this request has been reconciled, never reuse it.
    args = command()
    args.remove("--ephemeral")
    return args


def attribution(path):
    """Whitelist only the settings actually applied and response usage identities."""
    rows = []
    with path.open("rb") as stream:
        for line in stream:
            record = _strict_json_line(line)
            kind, data = record["type"], record["payload"]
            if kind == "event_msg":
                kind = data.get("type")
            if kind == "session_meta":
                keys = ("id", "cli_version", "model_provider", "cwd")
            elif kind == "turn_context":
                keys = ("turn_id", "model", "effort", "cwd")
            elif kind == "thread_settings_applied":
                settings = data["thread_settings"]
                data = dict(thread_id=data["thread_id"], model=settings.get("model"),
                            reasoning_effort=settings.get("reasoning_effort"))
                keys = tuple(data)
            elif kind == "token_usage_record":
                keys = ("thread_id", "turn_id", "response_id", "model", "usage")
            elif kind in {"model_reroute", "model_rerouted", "model_switch", "model_changed"}:
                raise ValueError("rerouted author")
            elif kind == "response_item" and data.get("type") in {
                "function_call", "custom_tool_call", "web_search_call", "image_generation_call",
                "computer_call", "local_shell_call",
            }:
                raise ValueError("unexpected tool request")
            else:
                continue
            rows.append(dict(type=kind, **{k: data.get(k) for k in keys}))
    return rows


def verify_attribution(rows, thread, usage):
    def only(kind):
        matches = [r for r in rows if r["type"] == kind]
        if len(matches) != 1:
            raise ValueError("missing or ambiguous " + kind)
        return matches[0]

    session = only("session_meta")
    context = only("turn_context")
    token = only("token_usage_record")
    applied = only("thread_settings_applied")
    billed = {**usage, "total_tokens": usage["input_tokens"] + usage["output_tokens"]}
    if (session["id"] != thread or session["model_provider"] != "openai"
            or not session["cli_version"] or context["cwd"] != "/public" or session["cwd"] != "/public"
            or token["thread_id"] != thread or not token["response_id"]
            or token["turn_id"] != context["turn_id"] or not token["turn_id"]
            or token["model"] != ACTOR["model"] or context["model"] != token["model"]
            or context["effort"] != ACTOR["reasoning_effort"]
            or applied["thread_id"] != thread or applied["model"] != token["model"]
            or applied["reasoning_effort"] != context["effort"]
            or canonical_request_bytes(token["usage"]) != canonical_request_bytes(billed)):
        raise ValueError("inconsistent session, model, effort or response usage")
    # No model/effort echo in CLI stdout. Record observed evidence by source.
    return dict(response_id=token["response_id"], turn_id=context["turn_id"], thread_id=thread,
                cli_version=session["cli_version"], usage_model=token["model"],
                turn_effort=context["effort"], reported_model=None, reported_effort=None)


def verify_receipt(folder, record):
    """Recompute the solver input from the archived CLI receipt and metering event."""
    root = folder / str(uuid.UUID(record["attempt_id"])).replace("-", "")
    packet = (root / "request.json").read_bytes()
    image = (root / "view.png").read_bytes()
    validate_public_request_payload(_strict_json_line(packet), image)
    events = (root / "reply.jsonl").read_bytes()
    raw, usage = read_completion(events)
    audit = audit_output(events)
    verify_stream_file(root / "stream.jsonl", audit["events"])
    thread = audit["events"][0]["thread_id"]
    observed = verify_attribution(json.loads((root / "identity.json").read_bytes()), thread, usage)
    expected = dict(**observed, usage=usage, cli_argv=subscription_command(), model_id=ACTOR["model"],
                    reasoning_effort=ACTOR["reasoning_effort"], delivery_channel=CHANNEL, provider="codex",
                    author_mode="model_direct", request_sha256=sha256_bytes(packet),
                    view_sha256=sha256_bytes(image), raw_output_sha256=sha256_bytes(raw.encode()),
                    reply_sha256=sha256_bytes(events), isolation_violation=False, delivery_uncertain=False,
                    status="succeeded", phase="finished", timeout_s=TIMEOUT, returncode=0)
    if any(k not in record or record[k] != v for k, v in expected.items()):
        raise ValueError("subscription receipt mismatch")
    return raw


def ledger_state(path):
    """Strictly serial journal. An unmatched start always blocks the next send."""
    rows = read_ledger_strict(path) if path.is_file() else []
    by_turn = {}
    active = None
    ids = set()
    seen = {key: set() for key in ("thread_id", "turn_id", "response_id")}
    for row in rows:
        key = (row["opportunity"], row["turn"])
        if row["phase"] == "queued":
            if active or key in by_turn or row["attempt_id"] in ids or row["status"] != "queued":
                raise ValueError("duplicate or unresolved request")
            ids.add(row["attempt_id"])
            active = row
            by_turn[key] = [row]
            continue
        if active is None or any(row.get(k) != v for k, v in active.items() if k not in ("phase", "status")):
            raise ValueError("journal identity changed")
        if active["phase"] == "queued" and row["phase"] == "started" and row["status"] == "started":
            active = row
        elif active["phase"] == "started" and row["phase"] == "finished":
            if row["status"] != "succeeded" or row["delivery_uncertain"] or row["isolation_violation"]:
                raise ValueError("unresolved or rejected delivery")
            for name, values in seen.items():
                if not row.get(name) or row[name] in values:
                    raise ValueError(f"duplicate or missing {name}")
                values.add(row[name])
            active = None
        else:
            raise ValueError("out-of-order delivery")
        by_turn[key].append(row)
    return by_turn, active


def _launch(root, payload, png, check):
    with tempfile.TemporaryDirectory(prefix="vericap-subscription-") as tmp:
        scratch = Path(tmp)
        packet = scratch / "input"
        packet.mkdir()
        (packet / "assets.json").write_text('{"view.png":{"media_type":"image/png"}}')
        (packet / "view.png").write_bytes(png)
        base, _ = sandbox(packet, scratch, Path.home() / ".codex/auth.json")
        check_login(base)
        if (packet / "view.png").read_bytes() != png:
            raise ValueError("image changed before submission")
        check()
        result = None
        try:
            result = _submit(base + subscription_command(), payload, root / "stream.jsonl")
            raw, usage = read_completion(result.stdout)
            (root / "reply.jsonl").write_bytes(result.stdout)
        except (OSError, subprocess.SubprocessError, ValueError, RuntimeError) as exc:
            raw_stream = result.stdout if result is not None else getattr(exc, "stdout", None)
            audit = audit_output(raw_stream)
            # Do not retain credentials, unrecognized payloads or tool arguments.
            error = dict(event_types=audit["event_types"], usage=audit["usage"],
                         error_type=type(exc).__name__, returncode=getattr(exc, "returncode", None))
            if audit["raw_messages"] and all(isinstance(m, str) for m in audit["raw_messages"]):
                error["raw_messages"] = audit["raw_messages"]
            (root / "failure.json").write_text(json.dumps(error, allow_nan=False))
            raise
        finally:
            for i, trace in enumerate((scratch / "home/.codex/sessions").rglob("rollout-*.jsonl")):
                attrs = attribution(trace)
                target = root / ("identity.json" if not i else f"extra-identity-{i}.json")
                target.write_text(json.dumps(attrs, allow_nan=False))
        verify_stream_file(root / "stream.jsonl", audit_output(result.stdout)["events"])
        if (root / "extra-identity-1.json").exists():
            raise ValueError("multiple CLI sessions")
        rows = json.loads((root / "identity.json").read_bytes())
        thread = audit_output(result.stdout)["events"][0]["thread_id"]
        observed = verify_attribution(rows, thread, usage)
        return dict(**observed, usage=usage, raw_output_sha256=sha256_bytes(raw.encode()),
                    reply_sha256=sha256_bytes(result.stdout), returncode=result.returncode)


class SubscriptionAuthor(AuthorBackend):
    author_mode = "model_direct"
    provider = "codex"
    model_id = ACTOR["model"]
    delivery_channel = CHANNEL
    isolation = "bwrap-public-image-no-tools"
    attempt_callback = None

    def __init__(self, *, ledger, opportunity, registration, max_requests, authorize, cli_version=None,
                 recovery_only=False):
        self.ledger = Path(ledger)
        if (not self.ledger.is_absolute() or self.ledger.resolve() != self.ledger
                or self.ledger.name != "subscription.jsonl" or not opportunity or not registration
                or type(max_requests) is not int or max_requests < 1 or not callable(authorize)):
            raise ValueError("missing registered subscription boundary")
        self.opportunity = opportunity
        self.registration = registration
        self.max_requests = max_requests
        self.cli_version = cli_version
        self.recovery_only = recovery_only
        self.authorize = authorize

    def generate(self, request, frame):
        png = frame_png_bytes(frame)
        validate_public_request_payload(request, png)
        payload = canonical_request_bytes(request)
        turn = request["turn"]
        if type(turn) is not int or turn not in range(3):
            raise AuthorAttemptError("invalid author opportunity")
        if self.recovery_only and turn == 0:
            return RuleAuthorBackend().generate(request, frame)
        base = dict(opportunity=self.opportunity, registration=self.registration, turn=turn,
                    model_id=self.model_id, reasoning_effort=ACTOR["reasoning_effort"],
                    author_mode=self.author_mode, delivery_channel=CHANNEL, provider=self.provider,
                    request_sha256=sha256_bytes(payload), view_sha256=sha256_bytes(png),
                    cli_argv=subscription_command(), timeout_s=TIMEOUT, attempt_number=turn + 1)
        check_retired(base["request_sha256"], base["view_sha256"])
        directory = self.ledger.parent
        key = (self.opportunity, turn)
        with (directory / "subscription.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            history, active = ledger_state(self.ledger)
            if any(rows[0]["registration"] != self.registration for rows in history.values()):
                raise AuthorAttemptError("mixed registrations")
            if active and (active["phase"] != "queued" or key not in history or history[key][-1] != active):
                raise AuthorAttemptError("possible prior submission")
            if key in history:
                if any(history[key][0].get(k) != v for k, v in base.items()):
                    raise AuthorAttemptError("changed input or prefix")
                if not active:
                    final = history[key][-1]
                    raw = verify_receipt(directory, final)
                    return self._reply(request, png, raw, final)
            if any((self.opportunity, i) not in history for i in range(int(self.recovery_only), turn)):
                raise AuthorAttemptError("missing request prefix")
            if sum(len(v) >= 2 for v in history.values()) >= self.max_requests:
                raise AuthorAttemptError("registered request budget exhausted")
            self.authorize("reserve")
            if not active:
                subscription_check(phase="reserve")
                active = dict(base, attempt_id=uuid.uuid4().hex, queued_at=time.time(),
                              phase="queued", status="queued")
                root = directory / active["attempt_id"]
                root.mkdir(mode=0o700)
                (root / "request.json").write_bytes(payload)
                (root / "view.png").write_bytes(png)
                self._record(active)
            root = directory / active["attempt_id"]
            if (root / "request.json").read_bytes() != payload or (root / "view.png").read_bytes() != png:
                raise AuthorAttemptError("registered packet changed")
            started = None

            def start():
                nonlocal started
                window = subscription_check(phase="submit")
                self.authorize("submit")
                now = time.time()
                started = dict(active, phase="started", status="started", quota_checked=window,
                               started_at=now, queue_s=now - active["queued_at"])
                self._record(started)

            try:
                result = _launch(root, payload, png, start)
                if self.cli_version and "codex-cli " + result["cli_version"] != self.cli_version:
                    raise ValueError("CLI version changed")
                for values in history.values():
                    if len(values) == 3 and any(values[-1][k] == result[k] for k in
                                                ("thread_id", "turn_id", "response_id")):
                        raise ValueError("duplicate subscription session")
                now = time.time()
                final = dict(started, **result, phase="finished", status="succeeded", finished_at=now,
                             latency_s=now - started["started_at"], usage_status="recorded",
                             delivery_uncertain=False, isolation_violation=False, usage_unknown=False)
                raw = verify_receipt(directory, final)
            except (OSError, subprocess.SubprocessError, TypeError, KeyError, ValueError, RuntimeError) as exc:
                if started is None:
                    raise AuthorAttemptError("not submitted: " + type(exc).__name__,
                                             attempt_record=dict(active, submitted=False,
                                                                 delivery_uncertain=False)) from exc
                observed_usage = None
                if (root / "reply.jsonl").is_file():
                    observed_usage = audit_output((root / "reply.jsonl").read_bytes())["usage"]
                elif (root / "failure.json").is_file():
                    observed_usage = json.loads((root / "failure.json").read_bytes()).get("usage")
                failure = dict(started, phase="finished", status="failed", finished_at=time.time(),
                               delivery_uncertain=True, usage=observed_usage, usage_unknown=observed_usage is None,
                               timed_out=isinstance(exc, subprocess.TimeoutExpired), failure_type=type(exc).__name__)
                self._record(failure)
                raise AuthorAttemptError("delivery held for reconciliation", attempt_record=failure) from exc
            self._record(final)
            return self._reply(request, png, raw, final)

    def _record(self, row):
        with self.ledger.open("a+", encoding="utf-8") as stream:
            stream.seek(0, os.SEEK_END)
            _append(stream, row)
        if self.attempt_callback:
            self.attempt_callback(row)

    @classmethod
    def _reply(cls, request, png, raw, record):
        public = {k: v for k, v in record.items() if k not in {"opportunity", "registration", "quota_checked"}}
        meta = AuthorBackend._base_meta(cls, request, png, raw_output=raw, extra=public)
        return AuthorReply(raw, _strip_code_fences(raw), meta)


class PolicyBridge:
    """An anonymous request to the supervisor. The policy has no ledger paths."""

    model_id = ACTOR["model"]
    reasoning_effort = ACTOR["reasoning_effort"]
    author_mode = "model_direct"
    delivery_channel = CHANNEL
    attempt_callback = None  # the supervisor journals each phase before replying

    def __init__(self, channel):
        self.channel = channel

    def __call__(self, request, frame):
        self.channel.send(("subscription", request, sha256_bytes(frame_png_bytes(frame))))
        ok, reply = self.channel.recv()
        if not ok:
            raise AuthorAttemptError("subscription request held", attempt_record=reply)
        return reply


def check_public_turn(request, *, instruction, step, limit, expected_turn):
    from cap_harness.vericap.programs.semantics import PROMPT_V5, RECOVERY_PROMPT_V5

    if (request["instruction"] != instruction or request["turn"] != expected_turn
            or request["remaining"] != limit - step or abs(request["time_s"] - 0.05 * step) > 1e-6
            or request["prompt"] != (RECOVERY_PROMPT_V5 if step else PROMPT_V5)
            or (not expected_turn and (step or request["completed"] or request["reason"]))):
        raise ValueError("unregistered subscription turn")


def verify_slot(folder, req, plan, attempts, proposals, limit):
    """No online operations. Reconcile delivered calls, the immutable ledger, and camera pixels."""
    import numpy as np
    from PIL import Image

    ledger = Path(plan["ledger"])
    identity = req["subscription"]
    if (identity["registration"] != plan["registration_sha256"] or identity["ledger"] != str(ledger)
            or plan["author_settings"] != ACTOR or ledger.name != "subscription.jsonl"
            or identity["opportunity"] != str(folder.relative_to(ledger.parent))
            or not 1 <= len(proposals) <= 3):
        raise ValueError("unregistered subscription opportunity")
    history, _ = ledger_state(ledger)
    rows = [r for (slot, _turn), values in history.items() if slot == identity["opportunity"] for r in values]
    fixed = int(plan.get("stage") == "5-recovery")
    if len(rows) != (len(proposals) - fixed) * 3 or len(attempts) != len(rows):
        raise ValueError("missing subscription identity")
    journal = folder / "author_attempts.jsonl"
    logged = [_strict_json_line(line) for line in journal.read_bytes().splitlines()] if journal.exists() else []
    if logged != attempts or rows != [{k: v for k, v in a.items() if k not in ("step", "event")} for a in attempts]:
        raise ValueError("divergent slot and subscription ledgers")
    events = [_strict_json_line(line) for line in (folder / "events.jsonl").read_bytes().splitlines()]
    position = 0
    if fixed:
        first = proposals[0]
        packet = {k: v for k, v in first.items() if k not in ("step", "event", "author_meta", "code")}
        check_public_turn(packet, instruction=req["instruction"], step=first["step"], limit=limit, expected_turn=0)
        position = events.index(json.loads(canonical_request_bytes(first)))
        with Image.open(folder / "views/0000-agentview.png") as image:
            code, meta = RuleAuthorBackend()(packet, np.asarray(image))
        if (first["code"] != code or any(first["author_meta"].get(k) != v for k, v in meta.items()
                                         if k != "latency_s")):
            raise ValueError("recovery opening is not the registered rule")
    for index, proposal in enumerate(proposals[fixed:]):
        turn = index + fixed
        record = rows[index * 3 + 2]
        if plan.get("cli_version") and "codex-cli " + record["cli_version"] != plan["cli_version"]:
            raise ValueError("wrong client version")
        raw = verify_receipt(ledger.parent, record)
        step = proposal["step"]
        request = {k: v for k, v in proposal.items() if k not in ("step", "event", "author_meta", "code")}
        check_public_turn(request, instruction=req["instruction"], step=step, limit=limit, expected_turn=turn)
        queued = events.index(attempts[3 * index], position)
        frames = [e for e in events[:queued] if e["event"] == "public_frame" and e["camera"] == "agentview"]
        if (not frames or frames[-1]["step"] != step or frames[-1]["masked"] is not False
                or frames[-1]["depth_pixels"] <= 0 or record["turn"] != turn
                or record["registration"] != identity["registration"]
                or events[queued:queued + 3] != attempts[index * 3:index * 3 + 3]
                or any(e["step"] != step for e in events[queued:queued + 3])):
            raise ValueError("no current unmasked frame or divergent author events")
        position = events.index(json.loads(canonical_request_bytes(proposal)), queued + 3)
        with Image.open(folder / f"views/{step:04d}-agentview.png") as image:
            png = frame_png_bytes(np.asarray(image))
        reply = SubscriptionAuthor._reply(request, png, raw, record)
        code, meta = reply.as_solver_pair()
        if (record["request_sha256"] != sha256_bytes(canonical_request_bytes(request))
                or record["view_sha256"] != sha256_bytes(png)
                or proposal["code"] != code or proposal["author_meta"] != meta):
            raise ValueError("unregistered edit of subscription response, request or image")
