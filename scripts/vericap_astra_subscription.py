"""Isolated ChatGPT subscription author and read-only receipt verification.

Each request gets a private CLI home. Only selected attribution fields survive
from the rollout. The prompt, single image, raw answer and terminal usage live
beside the stage ledger, outside the author mount.
"""
from __future__ import annotations

import fcntl
import io
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import uuid

from vericap_aspire_author import sandbox
from vericap_author_quota import subscription_check
from vericap_codex_author import (
    _append,
    _decode,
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
            elif kind == "task_started":
                keys = ("turn_id",)
            elif kind == "response_item" and data.get("type") == "message" and data.get("role") == "assistant":
                content = data.get("content")
                answer = None
                if (isinstance(content, list) and len(content) == 1 and isinstance(content[0], dict)
                        and content[0].get("type") == "output_text"):
                    answer = content[0].get("text")
                rows.append(dict(type="assistant_output", phase=data.get("phase"),
                                 final_sha256=sha256_bytes(answer.encode()) if isinstance(answer, str) else None))
                continue
            elif kind == "task_complete":
                answer = data.get("last_agent_message")
                rows.append(dict(type=kind, turn_id=data.get("turn_id"),
                                 final_sha256=sha256_bytes(answer.encode()) if isinstance(answer, str) else None))
                continue
            elif kind in {"turn_aborted", "task_failed"}:
                raise ValueError("unsuccessful author turn")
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


def verify_attribution(rows, thread, usage, *, recovered_output=None):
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
    if recovered_output is not None:
        start, message, terminal = map(only, ("task_started", "assistant_output", "task_complete"))
        digest = sha256_bytes(recovered_output.encode())
        if (not rows.index(start) < rows.index(message) < rows.index(terminal)
                or start["turn_id"] != context["turn_id"] or terminal["turn_id"] != context["turn_id"]
                or message["phase"] not in (None, "final_answer")
                or message["final_sha256"] != digest or terminal["final_sha256"] != digest):
            raise ValueError("reconnected answer differs from rollout")
    # No model/effort echo in CLI stdout. Record observed evidence by source.
    return dict(response_id=token["response_id"], turn_id=context["turn_id"], thread_id=thread,
                cli_version=session["cli_version"], usage_model=token["model"],
                turn_effort=context["effort"], reported_model=None, reported_effort=None)


VIEW_FIELD = "current_view_mean_rgb_rows_top_to_bottom_columns_left_to_right"


def subscription_packet(request, png):
    """Bind a coarse public colour map to the single image actually sent to the author."""
    import numpy as np
    from PIL import Image

    validate_public_request_payload(request, png)
    with Image.open(io.BytesIO(png)) as image:
        if image.format != "PNG" or image.mode != "RGB" or min(image.size) < 3:
            raise AuthorAttemptError("invalid current RGB view")
        rgb = np.asarray(image)
    h, w = rgb.shape[:2]
    grid = []
    for i in range(3):
        row = []
        for j in range(3):
            tile = rgb[i*h//3:(i+1)*h//3, j*w//3:(j+1)*w//3]
            row.append((tile.sum(axis=(0, 1), dtype=np.int64) // (tile.shape[0]*tile.shape[1])).tolist())
        grid.append(row)
    return canonical_request_bytes({**request, VIEW_FIELD: grid})


_RETRY = re.compile(r"Reconnecting\.\.\. ([1-5])/5 \((.+)\)", re.DOTALL)
_FALLBACK = "Falling back from WebSockets to HTTPS transport. "
_DISCONNECT = "stream disconnected before completion: "
_HTTPS_NOTICE = {"[redacted HTTPS connection]": {"connection"},
                 "[redacted HTTPS timeout]": {"timeout"},
                 "[redacted HTTPS connection timeout]": {"connection", "timeout"}}


def _transport_reason(reason, line):
    """Classify before redaction. Only the enclosing CLI event establishes a retry."""
    if (not reason.strip() or not " ".join(reason.splitlines()).isprintable()
            or set(_error_signals(line)) - {"connection", "timeout"}):
        raise ValueError("conflicting service signal")
    if reason == "request timed out":
        return reason
    if reason.startswith(_DISCONNECT) and reason[len(_DISCONNECT):].strip():
        return _DISCONNECT + "[redacted]"
    return "[redacted]"


def _subscription_completion(stdout, progress):
    """Check the complete delivery, including the independently read progress pipe."""
    try:
        return _ordered_completion(stdout, progress)
    except ValueError:
        # Some CLI versions print proxy-specific HTTPS notices with a
        # different retry counter. Never infer an answer from a notice.
        return _connection_delivery(stdout, progress)


def _connection_delivery(stdout, progress):
    """Resolve the observed fallback shape without parsing private diagnostic prose.

    Keep the answer, usage, item IDs, and complete event order. All other
    validation still runs, including two rollout text digests on both reads.
    """
    lines = [line for line in stdout.splitlines(keepends=True) if line.strip()]
    events = [_decode(line) for line in lines]
    switches = [i for i, event in enumerate(events) if event.get("type") == "item.completed"
                and isinstance(event.get("item"), dict) and event["item"].get("type") == "error"
                and event["item"].get("severity") == "warning"
                and str(event["item"].get("message")).startswith(_FALLBACK)]
    if len(switches) != 1 or not 1 <= len(lines) - switches[0] - 3 <= 5:
        raise ValueError("missing unique HTTPS handover")
    index = switches[0]
    if events[-2].get("type") != "item.completed" or events[-1].get("type") != "turn.completed":
        raise ValueError("incomplete HTTPS delivery")
    counts = []
    for i in range(index + 1, len(lines) - 2):
        event = events[i]
        if (set(event) != {"type", "message"} or event["type"] != "error"
                or not isinstance(event["message"], str)):
            raise ValueError("unexpected HTTPS item")
        signals = set(_error_signals(lines[i]))
        if not signals or not signals <= {"connection", "timeout"}:
            raise ValueError("unattributed HTTPS notice")
        counter = re.match(r"Reconnecting\.\.\.\s*(\d+)/(\d+)\b", event["message"])
        if counter:
            counts.append((int(counter[1]), int(counter[2])))
        event["message"] = next(text for text, kinds in _HTTPS_NOTICE.items() if kinds == signals)
        lines[i] = canonical_request_bytes(event) + b"\n"
    if counts:
        first = counts[0][0]
        limit = counts[0][1]
        # CLI can omit its first notice. In that case require a complete
        # contiguous suffix ending at the advertised limit, not a lone gap.
        # Unnumbered HTTPS connection diagnostics can precede the
        # service's own numbered series. They are counted by the pipe,
        # but never supply an inferred retry number.
        if (first not in (1, 2)
                or (len(counts) != len(lines) - index - 3 and first != 1)
                or (first == 2 and (len(counts) < 2 or counts[-1][0] != limit))
                or counts[-1][0] > limit or counts != [(first + i, limit) for i in range(len(counts))]):
            raise ValueError("inconsistent fallback counter")
    return _ordered_completion(b"".join(lines), progress)


def _ordered_completion(stdout, progress):
    """Check CLI transport notices before passing the complete turn to the strict parser.

    Only the diagnostic suffix is private. Preserve the actual model output bytes,
    item order and the reconnect count recorded by the independent pipe reader.
    """
    ordinary, archive = [], []
    in_prefix = fallback = False
    retries = last = https_notices = 0
    seen = set()
    for line in stdout.splitlines(keepends=True):
        if not line.strip():
            archive.append(line)
            continue
        event = _decode(line)
        item = event.get("item")
        if isinstance(item, dict) and event["type"] == "item.completed":
            ident = item.get("id")
            if not isinstance(ident, str) or not ident or ident in seen:
                raise ValueError("invalid subscription item identity")
            seen.add(ident)
        if in_prefix and event["type"] == "error" and set(event) == {"type", "message"}:
            message = event["message"]
            match = _RETRY.fullmatch(message) if isinstance(message, str) else None
            if fallback:
                https_notices += 1
                if https_notices > 5:
                    raise ValueError("excess HTTPS notices")
                if not match and isinstance(message, str) and _error_signals(line):
                    match = re.fullmatch(r"Reconnecting\.\.\. ([1-5])/5\b(.+)", message, re.DOTALL)
            if match:
                number = int(match[1])
                if number not in ((last + 1,) if last or fallback else (1, 2)):
                    raise ValueError("nonconsecutive reconnect notices")
                last = number
                event["message"] = f"Reconnecting... {last}/5 ({_transport_reason(match[2], line)})"
            else:
                # Some HTTPS diagnostics have no sequence number. Keep them
                # distinct from numbered retries and retain no private text.
                if not fallback or not isinstance(message, str) or message.startswith("Reconnecting..."):
                    raise ValueError("unrecognized transport error")
                signals = _HTTPS_NOTICE.get(message, set(_error_signals(line)))
                if not signals or not signals <= {"connection", "timeout"}:
                    raise ValueError("unrecognized HTTPS diagnostic")
                event["message"] = next(text for text, kinds in _HTTPS_NOTICE.items() if kinds == signals)
            retries += 1
        elif (in_prefix and not fallback and last == 5 and event["type"] == "item.completed"
              and set(event) == {"type", "item"} and isinstance(item, dict)
              and set(item) == {"id", "type", "severity", "message"}
              and item["type"] == "error" and item["severity"] == "warning"
              and isinstance(item["message"], str) and item["message"].startswith(_FALLBACK)):
            # The exact warning type, transport switch and ordered 5/5 prefix
            # establish the transition. Its private diagnostic can vary by proxy.
            reason = _transport_reason(item["message"][len(_FALLBACK):], line)
            item["message"] = _FALLBACK + reason
            fallback = True
            last = 0
        else:
            in_prefix = event == {"type": "turn.started"}
            ordinary.append(line)
            archive.append(line)
            continue
        archive.append(canonical_request_bytes(event) + b"\n")
    body = b"".join(ordinary)
    raw, usage = read_completion(body)
    events = audit_output(body)["events"]
    verify_stream_file(progress, events, reconnects=retries)
    return raw, usage, events[0]["thread_id"], b"".join(archive), retries


def verify_receipt(folder, record):
    """Recompute the solver input from the archived CLI receipt and metering event."""
    check_retired(record["request_sha256"], record["view_sha256"], attempt_id=record["attempt_id"])
    root = folder / str(uuid.UUID(record["attempt_id"])).replace("-", "")
    packet = (root / "request.json").read_bytes()
    image = (root / "view.png").read_bytes()
    public = _strict_json_line(packet)
    public.pop(VIEW_FIELD, None)
    if subscription_packet(public, image) != packet:
        raise ValueError("missing or inconsistent public RGB map")
    events = (root / "reply.jsonl").read_bytes()
    raw, usage, thread, stored, retries = _subscription_completion(events, root / "stream.jsonl")
    if stored != events:
        raise ValueError("unexpected unredacted service diagnostics")
    observed = verify_attribution(json.loads((root / "identity.json").read_bytes()), thread, usage,
                                  recovered_output=raw if retries else None)
    expected = dict(**observed, usage=usage, cli_argv=subscription_command(), model_id=ACTOR["model"],
                    reasoning_effort=ACTOR["reasoning_effort"], delivery_channel=CHANNEL, provider="codex",
                    author_mode="model_direct", request_sha256=sha256_bytes(packet),
                    view_sha256=sha256_bytes(image), raw_output_sha256=sha256_bytes(raw.encode()),
                    reply_sha256=sha256_bytes(events), isolation_violation=False, delivery_uncertain=False,
                    status="succeeded", phase="finished", timeout_s=TIMEOUT, returncode=0)
    if any(k not in record or record[k] != v for k, v in expected.items()):
        raise ValueError("subscription receipt mismatch")
    return raw


def _exhausted_transports(info):
    """Both transports reached 5/5, ending in a CLI failure or local timeout."""
    expired = info.get("error_type") == "TimeoutExpired" and info.get("returncode") is None
    failed = info.get("error_type") == "CalledProcessError" and info.get("returncode") == 1
    if not (expired or failed) or info.get("usage") is not None or info.get("raw_messages"):
        return False
    kinds = info.get("event_types", [])
    details = info.get("event_metadata", [])
    warning = ["item.completed", "error"]
    error = ["error", None]
    for first in (1, 2):
        numbers = list(range(first, 6))
        expected = ([["thread.started", None], warning, ["turn.started", None]]
                    + [error] * len(numbers) + [warning] + [error] * 5)
        if failed:
            expected += [error, ["turn.failed", None]]
        if kinds != expected or len(details) != len(numbers) + 7 + int(failed):
            continue
        switch = len(numbers) + 1
        if (details[0] != dict(line=1, id="item_0", severity="warning")
                or details[switch] != dict(line=switch + 2, id="item_1", severity="warning", transport_fallback=True)):
            return False
        for i, metadata in enumerate(details[1:], 1):
            if i == switch:
                continue
            counter = numbers[i-1] if i < switch else i - switch if i <= switch + 5 else None
            if (metadata.get("line") != i + 2 or metadata.get("transport") != ("initial" if i < switch else "https")
                    or metadata.get("exact_fields") is not True or metadata.get("string_message") is not True
                    or metadata.get("reconnect", False) != counter
                    or set(metadata["signals"]) - {"connection", "timeout"}):
                return False
        return True
    return False


def _network_interruption(root, record):
    """Only an identified transport failure before any answer can be retransmitted."""
    path = root / "failure.json"
    if (not path.is_file() or not (root/"identity.json").is_file() or not (root/"stream.jsonl").is_file()
            or (root/"reply.jsonl").exists() or (root/"extra-identity-1.json").exists()
            or record.get("metered_completion") or record.get("usage") is not None):
        return False
    info = _strict_json_line(path.read_bytes())
    exhausted = _exhausted_transports(info)
    if ((not exhausted and not info.get("last_signals")) or set(info["signals"]) - {"connection", "timeout"}
            or not set(info["last_signals"]) <= {"connection", "timeout"}
            or info.get("raw_messages") or info.get("usage") is not None):
        return False
    events = info["event_types"]
    if not events or any(kind not in {"thread.started", "turn.started", "error", "turn.failed", "item.completed"}
                         or (item != "error" if kind == "item.completed" else item is not None)
                         for kind, item in events):
        return False
    kinds = [kind for kind, _ in events]
    if (kinds.count("thread.started") != 1 or kinds[0] != "thread.started" or kinds.count("turn.started") != 1
            or "turn.failed" in kinds[:-1]):
        return False
    if record.get("timed_out"):
        if kinds[-1] != "error" or info["error_type"] != "TimeoutExpired":
            return False
    elif kinds[-1] != "turn.failed" or not info.get("returncode") or info["error_type"] != "CalledProcessError":
        return False
    progress = [_decode(line) for line in (root/"stream.jsonl").read_bytes().splitlines()]
    if ([e["type"] for e in progress] != [kind for kind in kinds if kind != "item.completed"]
            or [e["type"] for e in progress[:2]] != ["thread.started", "turn.started"]):
        return False
    attrs = json.loads((root/"identity.json").read_bytes())
    if attrs and attrs[-1].get("type") == "task_complete":
        end = attrs.pop()
        if (kinds[-1] != "turn.failed" or "final_sha256" not in end or end["final_sha256"] is not None
                or not end.get("turn_id") or [a["turn_id"] for a in attrs if a["type"] == "task_started"] != [end["turn_id"]]):
            return False
    elif exhausted and not info["last_signals"] and not record.get("timed_out"):
        return False
    by_type = {a["type"]: a for a in attrs}
    if len(attrs) != 4 or set(by_type) != {"session_meta", "task_started", "turn_context", "thread_settings_applied"}:
        return False
    meta, ctx, settings = (by_type[k] for k in ("session_meta", "turn_context", "thread_settings_applied"))
    return bool(meta["id"] == progress[0]["thread_id"] == settings["thread_id"]
                and meta["model_provider"] == "openai" and meta["cwd"] == ctx["cwd"] == "/public"
                and meta["cli_version"] and ctx["turn_id"] and by_type["task_started"]["turn_id"] == ctx["turn_id"]
                and ctx["model"] == settings["model"] == ACTOR["model"]
                and ctx["effort"] == settings["reasoning_effort"] == ACTOR["reasoning_effort"])


def _wait_for_network(authorize):
    """Read-only connectivity check. Keep the simulator parked at the interrupted call."""
    delay = 2
    while True:
        authorize("reserve")
        try:
            with urlopen(Request("https://chatgpt.com/", method="HEAD"), timeout=12):
                return
        except HTTPError as exc:
            exc.close()
            if exc.code in (401, 403, 405):
                return  # TLS route is back. The isolated CLI still has to authenticate.
        except OSError:
            pass
        time.sleep(delay)
        delay = min(60, delay * 2)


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
            check_retired(row["request_sha256"], row["view_sha256"], attempt_id=row["attempt_id"])
            if row["attempt_id"] in ids or row["status"] != "queued":
                raise ValueError("duplicate or unresolved request")
            if active and active["status"] == "network_interrupted":
                if (row.get("retry_of") != active["attempt_id"]
                        or any(row[k] != active[k] for k in ("opportunity", "turn", "registration",
                                                             "request_sha256", "view_sha256", "cli_argv"))):
                    raise ValueError("changed network retry")
            elif active or key in by_turn or "retry_of" in row:
                raise ValueError("duplicate or unresolved request")
            ids.add(row["attempt_id"])
            active = row
            by_turn.setdefault(key, []).append(row)
            continue
        if active is None or any(row.get(k) != v for k, v in active.items() if k not in ("phase", "status")):
            raise ValueError("journal identity changed")
        if active["phase"] == "queued" and row["phase"] == "started" and row["status"] == "started":
            active = row
        elif active["phase"] == "started" and row["phase"] == "finished":
            if row["status"] == "network_interrupted":
                root = path.parent / row["attempt_id"]
                if (not _network_interruption(root, row)
                        or row["failure_sha256"] != sha256_bytes((root/"failure.json").read_bytes())
                        or row["request_sha256"] != sha256_bytes((root/"request.json").read_bytes())
                        or row["view_sha256"] != sha256_bytes((root/"view.png").read_bytes())):
                    raise ValueError("unverified network interruption")
                active = row
                by_turn[key].append(row)
                continue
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


def _error_signals(stream):
    """Keep only coarse CLI signals. They cannot establish delivery or authorize a retry."""
    seen = set()
    for line in (stream or b"").splitlines():
        try:
            row = json.loads(line)
        except (ValueError, RecursionError):
            continue
        if not isinstance(row, dict):
            continue
        if row.get("type") == "item.completed":
            row = row.get("item")
            if not isinstance(row, dict) or row.get("type") != "error":
                continue
        elif row.get("type") not in ("error", "turn.failed"):
            continue
        detail = row.get("error")
        if not isinstance(detail, dict):
            detail = {}
        for text in (row.get("message"), row.get("code"), detail.get("message"), detail.get("code")):
            if not isinstance(text, str):
                continue
            for name, pattern in (
                ("rate_limit", r"rate[ _-]?limit|too many requests|\b429\b|quota exceeded|usage limit"),
                ("authentication", r"unauthorized|authentication failed|\b401\b|invalid (?:api key|token)"),
                ("permission", r"forbidden|permission denied|\b403\b|access denied"),
                ("service", r"\b(?:http(?:/[\d.]+)?|status(?:[ _-]?code)?)\s*[:=]?\s*(?!401|403|429)[45]\d\d\b"
                            r"|service unavailable|internal server error|bad gateway|gateway timeout"),
                ("conflict", r"turn[._ ]failed|model[ _-]?(?:rerout|switch|changed)|tool[ _-]?call"),
                ("connection", r"stream disconnected|connection (?:refused|reset)|error sending request"),
                ("timeout", r"timed? out|timeout"),
            ):
                if re.search(pattern, text, re.IGNORECASE):
                    seen.add(name)
    return sorted(seen)


def _failure_items(stream):
    """Retain bounded item metadata for reconciliation without diagnostic bodies or tool arguments."""
    items = []
    transport = "initial"
    for index, line in enumerate((stream or b"").splitlines()):
        try:
            event = _decode(line)
        except (ValueError, RecursionError):
            continue
        if event["type"] == "error":
            message = event.get("message")
            match = _RETRY.fullmatch(message) if isinstance(message, str) else None
            items.append(dict(line=index, reconnect=int(match[1]) if match else None,
                              signals=_error_signals(line), transport=transport,
                              string_message=isinstance(message, str),
                              exact_fields=set(event) == {"type", "message"}))
            continue
        item = event.get("item")
        if not isinstance(item, dict) or event["type"] != "item.completed":
            continue
        entry = dict(line=index)
        if isinstance(item.get("id"), str) and re.fullmatch(r"item_[0-9]{1,12}", item["id"]):
            entry["id"] = item["id"]
        if item.get("phase") in ("final_answer", "commentary"):
            entry["phase"] = item["phase"]
        if item.get("severity") in ("warning", "error"):
            entry["severity"] = item["severity"]
        if isinstance(item.get("message"), str) and item["message"].startswith(_FALLBACK):
            entry["transport_fallback"] = True
            transport = "https"
        items.append(entry)
    return items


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
            if result.returncode != 0:
                raise ValueError("nonzero CLI exit")
            raw, usage, thread, stored, retries = _subscription_completion(result.stdout, root / "stream.jsonl")
            (root / "reply.jsonl").write_bytes(stored)
        except (OSError, subprocess.SubprocessError, ValueError, RuntimeError) as exc:
            raw_stream = result.stdout if result is not None else getattr(exc, "stdout", None)
            audit = audit_output(raw_stream)
            lines = (raw_stream or b"").strip().splitlines()
            # Do not retain credentials, unrecognized payloads or tool arguments.
            error = dict(event_types=audit["event_types"], usage=audit["usage"], signals=_error_signals(raw_stream),
                         last_signals=_error_signals(lines[-1]) if lines else [],
                         event_metadata=_failure_items(raw_stream),
                         error_type=type(exc).__name__,
                         returncode=result.returncode if result is not None else getattr(exc, "returncode", None))
            # Do not preserve exception text, URLs or server responses.
            trace = exc.__traceback__
            while trace:
                if trace.tb_frame.f_code.co_filename == __file__:
                    error["reader_line"] = trace.tb_lineno
                trace = trace.tb_next
            if audit["raw_messages"] and all(isinstance(m, str) for m in audit["raw_messages"]):
                error["raw_messages"] = audit["raw_messages"]
            (root / "failure.json").write_text(json.dumps(error, allow_nan=False))
            raise
        finally:
            for i, trace in enumerate((scratch / "home/.codex/sessions").rglob("rollout-*.jsonl")):
                attrs = attribution(trace)
                target = root / ("identity.json" if not i else f"extra-identity-{i}.json")
                target.write_text(json.dumps(attrs, allow_nan=False))
        if (root / "extra-identity-1.json").exists():
            raise ValueError("multiple CLI sessions")
        rows = json.loads((root / "identity.json").read_bytes())
        observed = verify_attribution(rows, thread, usage, recovered_output=raw if retries else None)
        return dict(**observed, usage=usage, raw_output_sha256=sha256_bytes(raw.encode()),
                    reply_sha256=sha256_bytes(stored), returncode=result.returncode)


class SubscriptionAuthor(AuthorBackend):
    author_mode = "model_direct"
    provider = "codex"
    model_id = ACTOR["model"]
    delivery_channel = CHANNEL
    isolation = "bwrap-public-image-no-tools"
    attempt_callback = None

    def __init__(self, *, ledger, opportunity, registration, max_requests, authorize, cli_version=None,
                 recovery_only=False, network_retry=False):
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
        self.network_retry = network_retry
        self.authorize = authorize

    def generate(self, request, frame):
        while True:
            reply = self._generate(request, frame)
            if reply is not None:
                return reply
            _wait_for_network(self.authorize)

    def _generate(self, request, frame):
        png = frame_png_bytes(frame)
        payload = subscription_packet(request, png)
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
            retry = active and self.network_retry and active["status"] == "network_interrupted"
            if active and ((not retry and active["phase"] != "queued") or key not in history or history[key][-1] != active):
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
            started_counts = {k: len(v[1::3]) for k, v in history.items()}
            used = sum(started_counts.values())
            local = sum(n for (slot, _), n in started_counts.items() if slot == self.opportunity)
            if used >= self.max_requests or local >= 3:
                raise AuthorAttemptError("registered request budget exhausted")
            self.authorize("reserve")
            if retry:
                base["retry_of"] = active["attempt_id"]
                active = None
            if not active:
                subscription_check(phase="reserve")
                active = dict(base, attempt_id=uuid.uuid4().hex, queued_at=time.time(),
                              phase="queued", status="queued")
                check_retired(active["request_sha256"], active["view_sha256"], attempt_id=active["attempt_id"])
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
                    if values[-1]["status"] == "succeeded" and any(values[-1][k] == result[k] for k in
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
                metered_completion = False
                if (root / "reply.jsonl").is_file():
                    observed_usage = audit_output((root / "reply.jsonl").read_bytes())["usage"]
                elif (root / "failure.json").is_file():
                    observed_usage = json.loads((root / "failure.json").read_bytes()).get("usage")
                if observed_usage is not None and not (root / "extra-identity-1.json").exists():
                    try:
                        progress = [_decode(line) for line in (root / "stream.jsonl").read_bytes().splitlines()]
                        threads = [e["thread_id"] for e in progress if e["type"] == "thread.started"]
                        terminals = [e for e in progress if e["type"] in ("turn.completed", "turn.failed")]
                        if (len(threads) == 1 and terminals == [dict(type="turn.completed", usage=observed_usage)]
                                and progress[-1] == terminals[0]):
                            verify_attribution(json.loads((root / "identity.json").read_bytes()),
                                               threads[0], observed_usage)
                            metered_completion = True
                    except (OSError, KeyError, ValueError, TypeError):
                        pass
                failure = dict(started, phase="finished", status="failed", finished_at=time.time(),
                               delivery_uncertain=True, usage=observed_usage, usage_unknown=observed_usage is None,
                               metered_completion=metered_completion,
                               timed_out=isinstance(exc, subprocess.TimeoutExpired), failure_type=type(exc).__name__)
                if (self.network_retry and local + 1 < 3 and used + 1 < self.max_requests
                        and _network_interruption(root, failure)):
                    failure.update(status="network_interrupted",
                                   failure_sha256=sha256_bytes((root/"failure.json").read_bytes()))
                    self._record(failure)
                    return None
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


def _zero_step_session(prefix, request, limit):
    """A verified program creates a session even if planning stalled before control."""
    established = False
    accepted = None
    turns = 0
    decision = None
    for event in prefix:
        kind = event["event"]
        if kind == "proposal":
            if event["step"] != 0 or event["turn"] != turns:
                raise ValueError("out-of-order zero-step proposal")
            turns += 1
            decision = None
            accepted = None
        elif kind == "verification":
            if established or not turns or event["step"] != 0:
                raise ValueError("out-of-order zero-step verification")
            if event.get("ok_to_execute") is True:
                accepted = event["plan"]
                if not accepted or accepted.get("instruction") != request["instruction"]:
                    raise ValueError("missing verified zero-step plan")
        elif kind == "program":
            if not accepted or established or event != dict(accepted, event="program", step=0):
                raise ValueError("unverified zero-step program")
            established = True
            decision = None
        elif kind == "recovery_decision":
            decision = event
    if established:
        if (turns != request["turn"] or not decision or decision["step"] != 0 or decision.get("layer") != "model_patch"
                or decision.get("action") != "bounded_model_patch" or decision.get("blocked_by_barrier")
                or decision.get("repeat_blocked") or decision.get("historical_losses")
                or decision.get("remaining_ticks") != limit or decision.get("reason") != request["reason"]
                or decision.get("category") != request.get("failure_category")
                or "remaining_goals" not in request):
            raise ValueError("unregistered zero-step recovery")
    elif accepted or "remaining_goals" in request:
        raise ValueError("missing zero-step session")
    return established


def check_public_turn(request, *, instruction, step, limit, expected_turn, prefix=()):
    from cap_harness.vericap.programs.semantics import PROMPT_V5, RECOVERY_PROMPT_V5

    recovery = step > 0 or (expected_turn and _zero_step_session(prefix, request, limit))
    if (request["instruction"] != instruction or request["turn"] != expected_turn
            or request["remaining"] != limit - step or abs(request["time_s"] - 0.05 * step) > 1e-6
            or request["prompt"] != (RECOVERY_PROMPT_V5 if recovery else PROMPT_V5)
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
    groups = [values for (slot, _turn), values in history.items() if slot == identity["opportunity"]]
    rows = [r for values in groups for r in values]
    fixed = int(plan.get("stage") == "5-recovery")
    if (len(groups) != len(proposals) - fixed or len(attempts) != len(rows) or len(rows) > 9
            or any(len(g) % 3 or g[-1]["status"] != "succeeded" for g in groups)
            or (len(rows) != 3 * len(groups) and plan.get("network_retry") != "same-slot-v1")):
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
    offset = 0
    for index, proposal in enumerate(proposals[fixed:]):
        turn = index + fixed
        group = groups[index]
        record = group[-1]
        if plan.get("cli_version") and "codex-cli " + record["cli_version"] != plan["cli_version"]:
            raise ValueError("wrong client version")
        raw = verify_receipt(ledger.parent, record)
        step = proposal["step"]
        request = {k: v for k, v in proposal.items() if k not in ("step", "event", "author_meta", "code")}
        queued = events.index(attempts[offset], position)
        check_public_turn(request, instruction=req["instruction"], step=step, limit=limit, expected_turn=turn,
                          prefix=events[:queued] if not step and turn else ())
        frames = [e for e in events[:queued] if e["event"] == "public_frame" and e["camera"] == "agentview"]
        if (not frames or frames[-1]["step"] != step or frames[-1]["masked"] is not False
                or frames[-1]["depth_pixels"] <= 0 or record["turn"] != turn
                or record["registration"] != identity["registration"]
                or events[queued:queued + len(group)] != attempts[offset:offset + len(group)]
                or any(e["step"] != step for e in events[queued:queued + len(group)])):
            raise ValueError("no current unmasked frame or divergent author events")
        offset += len(group)
        position = events.index(json.loads(canonical_request_bytes(proposal)), queued + len(group))
        with Image.open(folder / f"views/{step:04d}-agentview.png") as image:
            png = frame_png_bytes(np.asarray(image))
        reply = SubscriptionAuthor._reply(request, png, raw, record)
        code, meta = reply.as_solver_pair()
        if (record["request_sha256"] != sha256_bytes(subscription_packet(request, png))
                or record["view_sha256"] != sha256_bytes(png)
                or proposal["code"] != code or proposal["author_meta"] != meta):
            raise ValueError("unregistered edit of subscription response, request or image")
