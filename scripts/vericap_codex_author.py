"""One development DSL submission via the isolated, tool-free Codex CLI."""

from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time
import uuid

from vericap_aspire_author import CLIENT_FEATURES_OFF, network_environment, sandbox
from vericap_author_quota import QuotaUnavailable

from cap_harness.vericap.programs.author_backend import (
    AuthorAttemptError,
    AuthorBackend,
    AuthorReply,
    RuleAuthorBackend,
    _strip_code_fences,
    canonical_request_bytes,
    frame_png_bytes,
    sanitize_diagnostic,
    sha256_bytes,
)
from cap_harness.vericap.programs.author_ledger import (
    STOPPED_R8_LEDGER_SHA256,
    AttemptLifecycleState,
    CrossLedgerDuplicateError,
    check_cross_ledger_dedup,
    classify_attempt_lifecycle,
    read_ledger_strict,
)
from cap_harness.vericap.programs.author_settings import ASTRA_MODEL, DEVELOPMENT_EFFORT

# The closed R6 ledger must match exactly the unresolved inputs from that release.
R6_RETIRED_INPUTS = {
    "92a4a7fd6a4999263030ea27925d75ada3960048ea86b93abc45de8fd7dd7a22": "93448f269d86251297ed7046bae8fc1d55640619c2b4dbbbe930b710d778feb9",
    "e12b33d3e6d7878e98b5b6026ae606d2ba1919c3879b03ce5a50f90c2c073c3b": "8f6079ae668bb4d53ea0285a7e3261a28ab558a4fe2c686a6bee105b125f2d93",
}

# Later quarantines block both ordinary and recovery authors, without rewriting R6.
RETIRED_INPUTS = {
    **R6_RETIRED_INPUTS,
    # R15 dev8 validation, CLI failed after starting. Billing and delivery remain unknown.
    "92b0b246c1d99346dbe837ad3a7d7ef3d0177fd5dcd3d30b0fa7d3588ad724a1": "2ac2fba902c4164a433a979328f5bcbef5dffbf92220b0f90fffe46e57745c16",
    # R15 dev18 validation, metered but no complete, accepted reply archive.
    "b844b4a60aeeb2e7997a1774b22ce363a12deee5228b0da659204e91ea50f447": "d791245dbbf55faf929f34c30e4c5983dea9d0bd602c2b63193c01bd41f8d5ae",
    # R15 dev19 validation, metered but not admitted for control.
    "fb6737d3c32448aca27b218dc10314a78e4bcd3f885542d571354e8171a27664": "0bdcc612de5f15afb9781aa9f328f2822653ef0998cd11ba4293221483100786",
    # R15 dev20 validation, the CLI completed but the frozen transport gate rejected the turn.
    "465c2f29e67efa855158fb21d418f4305c5faa564c8f017eefdb3d72ca8cb134": "d98026b2691649e41c02bec8ed4b11e46e9f77fa85dc80d3f8db1037d9cb2575",
    "15000bdab9b6f386b220fccb68ca5e967dec9c093f8c38ada29e4b5090594f05": "309db81408cc786046658df816091775d0d3f947764811837207ffa4fbca1178",
}
RETIRED_ATTEMPT_SHA256 = "62a9ea034437d8dfa234c3ebc14ec5b1d231c55d07ab885164a2d7c573ad0573"
DEV19_ATTEMPT_SHA256 = "f237480e80879820a850f7e2b3faa00f8bde78dcd05c48781a0acfaf4114bd78"
DEV20_ATTEMPT_SHA256 = "d7b5391c439dfdb97ee096f4eb9fdf479d8c1a335ac826c465f3c2131c8e5768"
DEV21_ATTEMPT_SHA256 = "6e76bddffb1f9887e9289ab075dd0aad659b73aa053d09d6a935b29af6580b1b"
PREVIOUS = Path("results/vericap-stage5-r6-supplement/attempts.jsonl")
JOURNAL = Path("validation-artifacts/vericap-programs/.codex-author")


# The interrupted stream never delivered a service identity. Keep it immutable,
# separately charged, and fail closed on any late event or changed history.
CLOSED_LEDGER = JOURNAL / "attempts.jsonl"
CLOSED_DIGEST = "92a0ce0bf75d394bf61732585a558fdde7d982160959a7ca4666232d7d6e8f94"
INTERRUPTED_ID = "b47e57419b154173a3b1f12f986c3790"
INTERRUPTED_REQUEST = "70005f4610ba275595396faf5a995ae21f5fd271d465a4927c43f8e0260ee183"
INTERRUPTED_VIEW = "d5866503ae18fc03f1bb0fa0fb649e41c414b473fe472894b025600b0837c182"
ACTIVE_NAME = "attempts-r8.jsonl"
STOPPED_R8_LEDGER = JOURNAL / ACTIVE_NAME
# Disjoint from the two older charges checked against PREVIOUS. The timeout
# also retires the image shared with the successful first turn.
STOPPED_REQUEST = "944322fa4fab7f720abc23f6187c560356f3576c1997b019d183aca0a127bdff"
STOPPED_VIEW = "822099f20e3026a012e497e7c07027a2ac0214e89867bd170963ee3daaf271ee"


def stopped_recovery():
    """Verify the stopped r8 ledger remains strictly immutable and unresolved."""
    raw = STOPPED_R8_LEDGER.read_bytes()
    if sha256_bytes(raw) != STOPPED_R8_LEDGER_SHA256:
        raise AuthorAttemptError("stopped r8 author ledger changed")
    rows = [json.loads(line) for line in raw.splitlines()]
    last = rows[-1]
    if (
        last["attempt_id"] != "0d85fee12ba54629bc742c0862471f20"
        or last["phase"] != "finished"
        or last["status"] != "failed"
        or last.get("delivery_uncertain") is not True
        or last.get("usage_unknown") is not True
        or last["request_sha256"] != STOPPED_REQUEST
        or last["view_sha256"] != STOPPED_VIEW
    ):
        raise AuthorAttemptError("inconsistent stopped r8 delivery record")
    return rows


def closed_recovery():
    raw = CLOSED_LEDGER.read_bytes()
    if sha256_bytes(raw) != CLOSED_DIGEST:
        raise AuthorAttemptError("interrupted author ledger changed")
    rows = [json.loads(line) for line in raw.splitlines()]
    last = rows[-1]
    if (last["attempt_id"] != INTERRUPTED_ID or last["phase"] != "started"
            or last["purpose"] != "recovery" or last["request_sha256"] != INTERRUPTED_REQUEST
            or last["view_sha256"] != INTERRUPTED_VIEW
            or CLOSED_LEDGER.with_name(INTERRUPTED_ID + ".jsonl").read_bytes()):
        raise AuthorAttemptError("late or inconsistent interrupted delivery")
    return rows


def check_retired(request_digest, view_digest, *, attempt_id=None, extra_ledgers=()):
    if attempt_id and sha256_bytes(attempt_id.replace("-", "").lower().encode()) in (
        RETIRED_ATTEMPT_SHA256, DEV19_ATTEMPT_SHA256, DEV20_ATTEMPT_SHA256, DEV21_ATTEMPT_SHA256
    ):
        raise AuthorAttemptError("retired attempt")
    if (request_digest in RETIRED_INPUTS or view_digest in RETIRED_INPUTS.values()
            or request_digest in (INTERRUPTED_REQUEST, STOPPED_REQUEST)
            or view_digest in (INTERRUPTED_VIEW, STOPPED_VIEW)):
        raise AuthorAttemptError("retired request or view")
    try:
        check_cross_ledger_dedup(
            request_digest,
            view_digest,
            attempt_id=attempt_id,
            ledgers=tuple(extra_ledgers),
        )
    except CrossLedgerDuplicateError as exc:
        raise AuthorAttemptError(f"retired request or view ({exc})") from exc


def command():
    args = [
        "/client/codex",
        "-a",
        "never",
        "exec",
        "--ephemeral",
        "--ignore-user-config",
        "--ignore-rules",
        "--skip-git-repo-check",
        "--sandbox",
        "read-only",
        "-C",
        "/public",
        "--model",
        ASTRA_MODEL,
        "-c",
        f'model_reasoning_effort="{DEVELOPMENT_EFFORT}"',
        "-c",
        'model_provider="openai"',
        "-c",
        'forced_login_method="chatgpt"',
        "-c",
        'web_search="disabled"',
        "-c",
        'cli_auth_credentials_store="file"',
        "--enable",
        "skip_host_skill_discovery",
        "--json",
        "--no-subagents",
    ]
    for flag in CLIENT_FEATURES_OFF:
        args.extend(("--disable", flag))
    return [*args, "-i", "/public/view.png", "-"]


WARNING = (
    "Under-development features enabled: skip_host_skill_discovery. "
    "Under-development features are incomplete and may behave unpredictably. "
    "To suppress this warning, set `suppress_unstable_features_warning = true` in /author/.codex/config.toml."
)
ACTIONS = {
    "command_execution",
    "file_change",
    "mcp_tool_call",
    "web_search",
    "collab_tool_call",
    "image_generation",
    "view_image",
    "tool_call",
    "dynamic_tool_call",
}
USAGE_FIELDS = {
    "input_tokens",
    "output_tokens",
    "cached_input_tokens",
    "cache_write_input_tokens",
    "reasoning_output_tokens",
}


def valid_usage(u):
    return (
        isinstance(u, dict)
        and u.keys() <= USAGE_FIELDS
        and all(type(n) is int and n >= 0 for n in u.values())
        and u.get("input_tokens", 0) > 0
        and u.get("output_tokens", 0) > 0
        and u.get("cached_input_tokens", 0) <= u["input_tokens"]
        and u.get("reasoning_output_tokens", 0) <= u["output_tokens"]
    )


def _object(pairs):
    if len(pairs) != len(dict(pairs)):
        raise ValueError("duplicate field")
    return dict(pairs)


def _invalid(_):
    raise ValueError("invalid number")


def _finite(text):
    v = float(text)
    if not math.isfinite(v):
        raise ValueError("nonfinite number")
    return v


def _decode(line):
    event = json.loads(
        line, object_pairs_hook=_object, parse_constant=_invalid, parse_float=_finite
    )
    if not isinstance(event, dict) or not isinstance(event.get("type"), str):
        raise ValueError("bad event")
    return event


def read_completion(stdout):
    """One CLI thread, optional exact startup notice, then one tool-free turn."""
    events = [_decode(line) for line in stdout.splitlines() if line.strip()]
    seen = set()
    answer = None
    state = "initial"
    for e in events:
        kind = e["type"]
        item = e.get("item")
        if isinstance(item, dict) and isinstance(item.get("type"), str) and item["type"] in ACTIONS:
            raise PermissionError("forbidden tool event")
        if kind in ("turn.failed", "error"):
            raise RuntimeError("Codex service error")
        if (
            state == "initial"
            and kind == "thread.started"
            and set(e) == {"type", "thread_id"}
            and isinstance(e["thread_id"], str)
            and e["thread_id"].strip()
        ):
            state = "thread"
        elif state in ("thread", "warned") and e == {"type": "turn.started"}:
            state = "turn"
        elif kind == "item.completed" and set(e) == {"type", "item"} and isinstance(item, dict):
            identity = item.get("id")
            if not isinstance(identity, str) or not identity or identity in seen:
                raise ValueError("invalid item identity")
            seen.add(identity)
            warning = dict(id=identity, type="error", message=WARNING)
            if state == "thread" and item in (warning, dict(warning, severity="warning")):
                state = "warned"
            elif (
                state == "turn"
                and item.get("type") in ("agent_message", "reasoning")
                and isinstance(item.get("text"), str)
                and item["text"].strip()
                and item.keys() <= {"id", "type", "text", "phase"}
            ):
                if item["type"] == "agent_message":
                    if item.get("phase", "final_answer") != "final_answer":
                        raise ValueError("nonfinal message")
                    answer = item["text"]
                    state = "answered"
            else:
                raise ValueError("unexpected Codex item")
        elif (
            state == "answered"
            and kind == "turn.completed"
            and set(e) == {"type", "usage"}
            and valid_usage(e["usage"])
        ):
            state = "done"
        else:
            raise ValueError("invalid Codex event sequence")
    if state != "done":
        raise ValueError("incomplete Codex receipt")
    return answer, events[-1]["usage"]


def audit_output(stdout):
    """Scan the entire stream even after rejection. Never infer zero usage."""
    items, raw, uses, events = [], [], [], []
    for line in (stdout or b"").splitlines():
        if not line.strip():
            continue
        try:
            event = _decode(line)
        except (ValueError, TypeError, RecursionError):
            text = line.decode(errors="replace") if isinstance(line, bytes) else line
            event = {"type": "unparsed", "diagnostic": sanitize_diagnostic(text)}
        kind = event["type"]
        item = event.get("item")
        it = item.get("type") if isinstance(item, dict) else None
        items.append([kind, it if isinstance(it, str) else None])
        if kind == "item.completed" and it == "agent_message":
            raw.append(item.get("text"))
        if kind == "turn.completed":
            uses.append(event.get("usage"))
        if kind in ("turn.failed", "error") or (isinstance(it, str) and it in ACTIONS):
            # Do not archive arbitrary service diagnostics or tool argument payloads.
            event = {
                "type": kind,
                "diagnostic": sanitize_diagnostic(str(event.get("message", ""))),
            }
            if it:
                event["item"] = {"type": it}
        events.append(event)
    usage = uses[0] if len(uses) == 1 and valid_usage(uses[0]) else None
    return dict(
        event_types=items, usage=usage, usage_unknown=usage is None, raw_messages=raw, events=events
    )


def classify(evidence, *, timed_out=False, launch_error=False):
    types = evidence["event_types"]
    forbidden = any(it in ACTIONS for _, it in types)
    service = any(k in ("error", "turn.failed") for k, _ in types)
    terminal = sum(k in ("turn.completed", "turn.failed") for k, _ in types) == 1
    category = (
        "forbidden_action"
        if forbidden
        else "service_error"
        if service
        else "launch_error"
        if launch_error
        else "local_rejection"
        if terminal and not timed_out
        else "delivery_unknown"
    )
    return dict(
        failure_class=category,
        isolation_violation=forbidden,
        delivery_uncertain=not launch_error and (timed_out or not terminal),
    )


def check_login(base):
    result = subprocess.run(
        base + ["/client/codex", "login", "status"],
        env=network_environment(),
        timeout=20,
        capture_output=True,
    )
    if result.returncode or b"Logged in using ChatGPT" not in result.stdout + result.stderr:
        raise AuthorAttemptError("local ChatGPT login required")


def reviewed_probe(path, last, rec):
    review = path.with_name("probe-review.json")
    if not review.is_file() or not rec.get("probe"):
        return False
    decision = json.loads(review.read_text())
    return (
        decision["previous"] == last["attempt_id"]
        and decision["next_probe"] == rec["probe"]
        and last.get("failure_class") == "local_rejection"
        and not last["delivery_uncertain"]
        and not last["isolation_violation"]
        and verify_events(last) == decision["verified_output"]
    )


def verify_events(record):
    data = "\n".join(map(json.dumps, record["events"]))
    audit = audit_output(data)
    if (
        not record["events"]
        or any(record.get(k) != v for k, v in audit.items())
        or not valid_usage(record.get("usage"))
    ):
        raise ValueError("invalid Codex event audit")
    raw, usage = read_completion(data)
    if (
        record["returncode"] != 0
        or record["usage_status"] != "recorded"
        or record["cli_argv"] != command()
        or record["raw_messages"] != [raw]
        or record["usage"] != usage
    ):
        raise ValueError("unverified Codex receipt")
    return raw


def verify_stream_file(path, events, *, reconnects=0):
    """Reconcile the persisted thread, turn and usage before releasing a reply."""
    rows = [_decode(line) for line in path.read_bytes().splitlines()]
    expected = [e for e in events if e["type"] in ("thread.started", "turn.started", "turn.completed")]
    if ([r["type"] for r in expected] != ["thread.started", "turn.started", "turn.completed"]
            or rows != expected[:2] + [{"type": "error"}] * reconnects + expected[2:]):
        raise ValueError("missing or divergent service receipt")
    if str(uuid.UUID(rows[0]["thread_id"])) != rows[0]["thread_id"] or not valid_usage(rows[-1]["usage"]):
        raise ValueError("invalid service identity or usage")


def _append(stream, rec):
    line = json.dumps(rec, allow_nan=False) + "\n"
    pos = stream.tell()
    stream.write(line)
    stream.flush()
    os.fsync(stream.fileno())
    stream.seek(pos)
    if stream.read() != line:
        raise AuthorAttemptError("attempt journal readback failed")


def book(path, rec, *, previous=None, recovery_limit=8):
    """Called under the process-wide Codex lock. A started attempt is never refunded."""
    prior = []
    if previous is not None:
        if previous.resolve() == path.resolve():
            raise AuthorAttemptError("the closed ledger is read-only")
        prior = read_ledger_strict(previous)
        if (
            len(prior) != 12
            or {r["request_sha256"]: r["view_sha256"] for r in prior if r.get("delivery_uncertain")}
            != R6_RETIRED_INPUTS
        ):
            raise AuthorAttemptError("historical charges do not match")
    if path.resolve() == CLOSED_LEDGER.resolve():
        raise AuthorAttemptError("the interrupted ledger is read-only")
    if path.resolve() == STOPPED_R8_LEDGER.resolve():
        raise AuthorAttemptError("the stopped r8 ledger is read-only")
    interrupted = []
    if path.resolve() == CLOSED_LEDGER.with_name(ACTIVE_NAME).resolve():
        if previous is None or previous.resolve() != PREVIOUS.resolve():
            raise AuthorAttemptError("missing closed recovery history")
        archived = closed_recovery()
        prior.extend(archived[:-1])
        interrupted.append(archived[-1])
    with path.open("a+", encoding="utf-8") as f:
        rows = prior + read_ledger_strict(path)
        f.seek(0, os.SEEK_END)
        starts = [r for r in rows if r["phase"] == "started"]
        if not starts or starts[0]["attempt_id"] != "2b096ac75c5243e8b46d9999c376c3c4":
            raise AuthorAttemptError("missing historical charge")
        identity = (
            "request_sha256",
            "view_sha256",
            "attempt_id",
            "model_id",
            "reasoning_effort",
            "cli_argv",
            "purpose",
            "turn",
            "attempt_number",
        )
        if rec["phase"] == "started":
            check_retired(rec["request_sha256"], rec["view_sha256"], attempt_id=rec.get("attempt_id"))
            if not rec.get("attempt_id"):
                raise AuthorAttemptError("missing attempt id")
            if (
                len(rows) != 2 * len(starts)
                or len({r["attempt_id"] for r in starts}) != len(starts)
                or any(
                    a["phase"] != "started"
                    or b["phase"] != "finished"
                    or any(a.get(k) != b.get(k) for k in identity)
                    for a, b in zip(rows[::2], rows[1::2], strict=True)
                )
            ):
                raise AuthorAttemptError("incomplete author ledger")
            last = rows[-1]
            recovery = rec.get("purpose", "recovery") == "recovery"
            charged = interrupted + [r for r in starts if r.get("purpose", "recovery") == "recovery"]
            if (recovery and recovery_limit is not None and len(charged) >= recovery_limit) or (
                (previous is not None or len(starts) > 1)
                and (
                    last["status"] != "succeeded"
                    or last.get("delivery_uncertain")
                    or last.get("isolation_violation")
                )
                and not reviewed_probe(path, last, rec)
            ):
                raise AuthorAttemptError("author ledger stopped")
            if any(rec["attempt_id"] == r["attempt_id"] for r in starts + interrupted) or (
                recovery
                and any(
                    rec["request_sha256"] == r["request_sha256"]
                    or rec["view_sha256"] == r["view_sha256"]
                    for r in charged
                )
            ):
                raise AuthorAttemptError("duplicate submission blocked")
        elif (
            rec["phase"] != "finished"
            or rows[-1]["phase"] != "started"
            or any(rows[-1].get(k) != rec.get(k) for k in identity)
        ):
            raise AuthorAttemptError("attempt mismatch")
        _append(f, rec)


def _receive(stream, receipt):
    """Persist service identity and terminal metadata as each line arrives.

    Only the in-memory verifier receives the full stream. No tool arguments,
    model text, credentials or service diagnostics enter the progress file.
    """
    chunks = []
    with stream:
        for line in stream:
            chunks.append(line)
            try:
                event = _decode(line)
            except (ValueError, TypeError, RecursionError):
                continue
            kind = event["type"]
            if kind == "thread.started" and isinstance(event.get("thread_id"), str):
                try:
                    identity = str(uuid.UUID(event["thread_id"]))
                except ValueError:
                    continue
                _append(receipt, dict(type=kind, thread_id=identity))
            elif kind in ("turn.started", "turn.completed", "turn.failed", "error"):
                row = dict(type=kind)
                if kind == "turn.completed" and valid_usage(event.get("usage")):
                    row["usage"] = event["usage"]
                _append(receipt, row)
    return b"".join(chunks)


def _submit(args, payload, receipt_path):
    with receipt_path.open("x+", encoding="utf-8") as receipt, ThreadPoolExecutor(1) as pool:
        reader, writer = os.pipe()
        received = pool.submit(_receive, os.fdopen(reader, "rb"), receipt)
        try:
            with os.fdopen(writer, "wb") as output:
                result = subprocess.run(
                    args,
                    input=payload,
                    stdout=output,
                    stderr=subprocess.PIPE,
                    timeout=180,
                    env=network_environment(),
                    check=True,
                )
        except subprocess.SubprocessError as exc:
            exc.output = received.result() or getattr(exc, "output", None)
            raise
        result.stdout = received.result() or result.stdout
        return result


class CodexAuthor(AuthorBackend):
    author_mode = "model_direct"
    provider = "codex"
    model_id = ASTRA_MODEL
    delivery_channel = "codex_cli"
    isolation = "bwrap-public-image-no-tools"

    def __init__(self, *, recovery_only=False, before_submission=None, recovery_limit=8):
        self.recovery_only = recovery_only
        self.before_submission = before_submission
        self.recovery_limit = recovery_limit
        self.attempt_callback = None
        self.sent = 0
        self.ledger = JOURNAL / ACTIVE_NAME

    def generate(self, request, frame):
        if self.recovery_only and request["turn"] == 0:
            return RuleAuthorBackend().generate(request, frame)
        if self.sent >= (2 if self.recovery_only else 3):
            raise AuthorAttemptError("Codex request bound reached")
        png = frame_png_bytes(frame)
        if not png:
            raise AuthorAttemptError("current public view missing")
        payload = canonical_request_bytes(request)
        request_digest, view_digest = sha256_bytes(payload), sha256_bytes(png)
        check_retired(request_digest, view_digest)
        if self.ledger.resolve() == STOPPED_R8_LEDGER.resolve():
            raise AuthorAttemptError("the stopped r8 ledger is read-only")
        args = command()
        rec = dict(
            attempt_id=uuid.uuid4().hex,
            probe=request.get("probe"),
            purpose="recovery" if self.recovery_only else "episode",
            turn=request["turn"],
            model_id=self.model_id,
            reasoning_effort=DEVELOPMENT_EFFORT,
            author_mode=self.author_mode,
            delivery_channel=self.delivery_channel,
            request_sha256=request_digest,
            view_sha256=view_digest,
            cli_argv=args,
            timeout_s=180,
            attempt_number=self.sent + 1,
        )
        emit = self.attempt_callback or (lambda _r: None)
        queued = time.monotonic()
        queued_record = dict(rec, phase="queued", status="queued")
        with tempfile.TemporaryDirectory(prefix="vericap-author-") as tmp:
            root = Path(tmp)
            packet = root / "input"
            packet.mkdir()
            (packet / "assets.json").write_text('{"view.png":{"media_type":"image/png"}}')
            (packet / "view.png").write_bytes(png)
            base, _ = sandbox(packet, root, Path.home() / ".codex/auth.json")
            self.ledger.parent.mkdir(parents=True, exist_ok=True)
            with self.ledger.with_name("attempts.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                check_login(base)
                if self.before_submission is not None:
                    try:
                        window = self.before_submission()
                    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
                        reason = str(exc) if isinstance(exc, QuotaUnavailable) else type(exc).__name__
                        err_cls = exc.error_class if isinstance(exc, QuotaUnavailable) else type(exc).__name__
                        quota_meta = {
                            "quota_reason": reason,
                            "quota_error_class": err_cls,
                            "lifecycle_state": AttemptLifecycleState.NOT_SUBMITTED.value,
                            "submitted": False,
                        }
                        raise AuthorAttemptError(
                            f"subscription quota unavailable or paused ({reason}; class={err_cls})",
                            attempt_record=quota_meta,
                        ) from exc
                    rec["quota_checked"] = window
                    queued_record["quota_checked"] = window

                def persist(row):
                    book(self.ledger, row, previous=PREVIOUS, recovery_limit=self.recovery_limit)
                    if row["phase"] == "started":
                        emit(queued_record)
                    emit(row)

                start = time.monotonic()
                rec.update(queue_s=start - queued, started_at=time.time())
                persist(dict(rec, phase="started", status="started"))
                self.sent += 1
                result = None
                try:
                    receipt = self.ledger.parent / (rec["attempt_id"] + ".jsonl")
                    result = _submit(base + args, payload, receipt)
                    raw, _ = read_completion(result.stdout)
                    verify_stream_file(receipt, audit_output(result.stdout)["events"])
                except (
                    OSError,
                    subprocess.SubprocessError,
                    RecursionError,
                    TypeError,
                    KeyError,
                    ValueError,
                    RuntimeError,
                ) as exc:
                    stdout = getattr(exc, "stdout", None) if result is None else result.stdout
                    evidence = audit_output(stdout)
                    failure = dict(
                        rec,
                        **evidence,
                        phase="finished",
                        status="failed",
                        finished_at=time.time(),
                        latency_s=time.monotonic() - start,
                        **classify(
                            evidence,
                            timed_out=isinstance(exc, subprocess.TimeoutExpired),
                            launch_error=result is None and isinstance(exc, OSError),
                        ),
                        stderr=sanitize_diagnostic(
                            (
                                getattr(exc, "stderr", None)
                                or (result.stderr if result else b"")
                                or b""
                            ).decode(errors="replace")
                        ),
                        usage_status="missing" if evidence["usage_unknown"] else "recorded",
                        timed_out=isinstance(exc, subprocess.TimeoutExpired),
                        returncode=result.returncode
                        if result
                        else getattr(exc, "returncode", None),
                        failure_type=type(exc).__name__,
                    )
                    failure["lifecycle_state"] = classify_attempt_lifecycle(failure, stream_path=receipt).value
                    persist(failure)
                    raise AuthorAttemptError(
                        failure["failure_class"], attempt_record=failure
                    ) from None
                rec.update(
                    latency_s=time.monotonic() - start,
                    finished_at=time.time(),
                    **audit_output(result.stdout),
                    returncode=result.returncode,
                    stderr=sanitize_diagnostic((result.stderr or b"").decode(errors="replace")),
                    usage_status="recorded",
                    delivery_uncertain=False,
                    isolation_violation=False,
                    reported_model=None,
                    reported_effort=None,
                    lifecycle_state=AttemptLifecycleState.SERVICE_TERMINAL.value,
                )
                persist(dict(rec, phase="finished", status="succeeded"))
        meta = self._base_meta(request, png, raw_output=raw, extra=rec)
        return AuthorReply(raw, _strip_code_fences(raw), meta)
