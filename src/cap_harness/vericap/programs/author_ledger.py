"""Author channel lifecycle state machine, immutable history, cross-ledger dedup, and reconciliation.

Never infers remote non-execution or zero token usage for unknown deliveries,
never releases an answer from a late receipt, and never modifies historical ledgers.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from enum import Enum
import hashlib
import json
import math
from pathlib import Path
from typing import Any
import uuid


class AttemptLifecycleState(str, Enum):
    """Mutually distinct lifecycle states for one author submission attempt."""

    RESERVED_LOCAL = "reserved_local"
    NOT_SUBMITTED = "not_submitted"
    SUBMITTED = "submitted"
    SERVICE_TERMINAL = "service_terminal"
    LOCAL_TIMEOUT = "local_timeout"
    REMOTE_UNKNOWN = "remote_unknown"
    LATE_RECEIPT = "late_receipt"
    ISOLATION_ANOMALY = "isolation_anomaly"


class LedgerIntegrityError(ValueError):
    """Raised on corrupted, truncated, conflicting, or tampered author ledgers."""


class CrossLedgerDuplicateError(ValueError):
    """Raised when an attempt ID, request digest, or view digest hits a retired/unknown record."""


@dataclass(frozen=True)
class HistoricalUnknownEntry:
    """Immutable charge record for a submission whose remote terminal or usage is unknown."""

    attempt_id: str
    ledger_relpath: str
    purpose: str
    turn: int
    request_sha256: str
    view_sha256: str
    local_status: str
    failure_class: str | None
    charged: bool = True
    remote_terminal: str = "unknown"
    usage_status: str = "unknown"
    stream_relpath: str | None = None
    stream_sha256: str | None = None
    note: str = ""


# Verified immutable historical ledger SHA-256 digests on disk.
R6_SUPP_LEDGER_REL = "results/vericap-stage5-r6-supplement/attempts.jsonl"
R6_SUPP_LEDGER_SHA256 = "5c8f44199bc3aafbdb73c8b77c0d06e2c21b8fbe107652064f647328a7222414"

CLOSED_R7_LEDGER_REL = "validation-artifacts/vericap-programs/.codex-author/attempts.jsonl"
CLOSED_R7_LEDGER_SHA256 = "92a0ce0bf75d394bf61732585a558fdde7d982160959a7ca4666232d7d6e8f94"

STOPPED_R8_LEDGER_REL = "validation-artifacts/vericap-programs/.codex-author/attempts-r8.jsonl"
STOPPED_R8_LEDGER_SHA256 = "60741ada572d08d1c5d3612712f290cfd3b072f4ac6d3f1a63b360e7f6bc9e77"
STOPPED_R11_LEDGER_REL = "validation-artifacts/vericap-programs/.agy-author/attempts-r11.jsonl"
STOPPED_R11_LEDGER_SHA256 = "bdd94522777fbf7e1a0cf340cd33c7458e4b4f139a32b73d0e961953d6e61e89"
STOPPED_R12_PROBE_LEDGER_REL = "validation-artifacts/vericap-programs/.agy-author/attempts-r12-probe.jsonl"
STOPPED_R12_PROBE_LEDGER_SHA256 = "03ec850d90d4c287521e53a4b2ca8eb651a0686b16be8239f0f042b4f81953c1"

SEALED_HISTORY_LEDGER_SPECS: tuple[tuple[str, str, str], ...] = (
    ("r6_supp", R6_SUPP_LEDGER_REL, R6_SUPP_LEDGER_SHA256),
    ("closed_r7", CLOSED_R7_LEDGER_REL, CLOSED_R7_LEDGER_SHA256),
    ("stopped_r8", STOPPED_R8_LEDGER_REL, STOPPED_R8_LEDGER_SHA256),
    ("stopped_r11", STOPPED_R11_LEDGER_REL, STOPPED_R11_LEDGER_SHA256),
    ("stopped_r12_probe", STOPPED_R12_PROBE_LEDGER_REL, STOPPED_R12_PROBE_LEDGER_SHA256),
)
SEALED_HISTORY_RELS: tuple[str, ...] = tuple(rel for _, rel, _ in SEALED_HISTORY_LEDGER_SPECS)

# Verified completed historical probe charges (2 attempts, 36,735 total tokens known).
# Permanently retired from reuse even if the caller omits attempts-r12-probe.jsonl.
HISTORICAL_RETIRED_PROBE_DIGESTS: tuple[dict[str, Any], ...] = (
    {
        "attempt_id": "ea73f78463e943f5bfb4a15ffd40ae80",
        "ledger_relpath": STOPPED_R12_PROBE_LEDGER_REL,
        "purpose": "r12_channel_probe",
        "turn": 0,
        "request_sha256": "b9ed049be4e4824f0f400ea0dc5fad1a367a92973f5b49e47b4095a1d46320ff",
        "view_sha256": "d6b8b99900a6df8472e57879dd25841e15401312bb11fab93327a4d1ee9ed1b3",
        "total_tokens": 20948,
    },
    {
        "attempt_id": "c4cef17a49e344bbacba6e2f1b74b12b",
        "ledger_relpath": STOPPED_R12_PROBE_LEDGER_REL,
        "purpose": "r12_channel_probe",
        "turn": 0,
        "request_sha256": "cfef80165d7c7cefa34fe7ad31f21992221921c6fbd1731b58de96d6d201f826",
        "view_sha256": "0294ccc4e6afb837e817d84500fe5252749ada9474e672bd38d27566fd29d8e5",
        "total_tokens": 15787,
    },
)

# All four verified historical requests with unknown remote terminal and/or unknown usage.
# Charges are permanently retained. Zero usage is NEVER inferred.
HISTORICAL_UNKNOWN_REQUESTS: tuple[HistoricalUnknownEntry, ...] = (
    HistoricalUnknownEntry(
        attempt_id="2b096ac75c5243e8b46d9999c376c3c4",
        ledger_relpath=R6_SUPP_LEDGER_REL,
        purpose="recovery",
        turn=1,
        request_sha256="92a4a7fd6a4999263030ea27925d75ada3960048ea86b93abc45de8fd7dd7a22",
        view_sha256="93448f269d86251297ed7046bae8fc1d55640619c2b4dbbbe930b710d778feb9",
        local_status="failed",
        failure_class=None,
        note="r6-supp isolated guard rejection; remote terminal and usage unconfirmed",
    ),
    HistoricalUnknownEntry(
        attempt_id="240ca9f9a6ff46bbbf6fbf5d52f77c43",
        ledger_relpath=R6_SUPP_LEDGER_REL,
        purpose="recovery",
        turn=1,
        request_sha256="e12b33d3e6d7878e98b5b6026ae606d2ba1919c3879b03ce5a50f90c2c073c3b",
        view_sha256="8f6079ae668bb4d53ea0285a7e3261a28ab558a4fe2c686a6bee105b125f2d93",
        local_status="interrupted",
        failure_class="delivery_unknown",
        note="r6-supp interrupted submission; remote terminal and usage unconfirmed",
    ),
    HistoricalUnknownEntry(
        attempt_id="b47e57419b154173a3b1f12f986c3790",
        ledger_relpath=CLOSED_R7_LEDGER_REL,
        purpose="recovery",
        turn=1,
        request_sha256="70005f4610ba275595396faf5a995ae21f5fd271d465a4927c43f8e0260ee183",
        view_sha256="d5866503ae18fc03f1bb0fa0fb649e41c414b473fe472894b025600b0837c182",
        local_status="started",
        failure_class="delivery_unknown",
        stream_relpath="validation-artifacts/vericap-programs/.codex-author/b47e57419b154173a3b1f12f986c3790.jsonl",
        stream_sha256=hashlib.sha256(b"").hexdigest(),
        note="r8 recovery dangling started with empty stream; remote terminal and usage unknown",
    ),
    HistoricalUnknownEntry(
        attempt_id="0d85fee12ba54629bc742c0862471f20",
        ledger_relpath=STOPPED_R8_LEDGER_REL,
        purpose="episode",
        turn=1,
        request_sha256="944322fa4fab7f720abc23f6187c560356f3576c1997b019d183aca0a127bdff",
        view_sha256="822099f20e3026a012e497e7c07027a2ac0214e89867bd170963ee3daaf271ee",
        local_status="failed",
        failure_class="service_error",
        stream_relpath="validation-artifacts/vericap-programs/.codex-author/0d85fee12ba54629bc742c0862471f20.jsonl",
        stream_sha256="69a424da8b977076d27ba0091c3bfe2cf23b8b280e642b98bb8faa17d980232b",
        note="r8j Original_34 capacity error + 180.130s local timeout; no terminal event",
    ),
)

IDENTITY_FIELDS: tuple[str, ...] = (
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

FORBIDDEN_TOOL_ITEMS: frozenset[str] = frozenset(
    {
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
)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _valid_usage(u: Any) -> bool:
    allowed = {
        "input_tokens",
        "output_tokens",
        "cached_input_tokens",
        "cache_write_input_tokens",
        "reasoning_output_tokens",
    }
    return (
        isinstance(u, dict)
        and u.keys() <= allowed
        and all(type(n) is int and n >= 0 for n in u.values())
        and u.get("input_tokens", 0) > 0
        and u.get("output_tokens", 0) > 0
        and u.get("cached_input_tokens", 0) <= u["input_tokens"]
        and u.get("reasoning_output_tokens", 0) <= u["output_tokens"]
    )


def _strict_json_line(line: bytes | str) -> dict[str, Any]:
    def _no_dups(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out = dict(pairs)
        if len(pairs) != len(out):
            raise LedgerIntegrityError("duplicate JSON key in ledger line")
        return out

    def _no_const(tok: str) -> Any:
        raise LedgerIntegrityError(f"invalid JSON constant: {tok}")

    def _finite(text):
        value = float(text)
        if not math.isfinite(value):
            raise LedgerIntegrityError("nonfinite number in ledger")
        return value

    obj = json.loads(line, object_pairs_hook=_no_dups, parse_constant=_no_const, parse_float=_finite)
    if not isinstance(obj, dict):
        raise LedgerIntegrityError("ledger line is not a JSON object")
    return obj


def read_ledger_strict(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL ledger strictly, failing closed on corruption or truncated trailing lines."""
    raw = path.read_bytes()
    if not raw:
        return []
    if not raw.endswith(b"\n"):
        raise LedgerIntegrityError(f"truncated trailing line in ledger: {path.name}")
    rows: list[dict[str, Any]] = []
    for idx, line in enumerate(raw.splitlines(), 1):
        if not line.strip():
            raise LedgerIntegrityError(f"blank line {idx} in ledger: {path.name}")
        try:
            row = _strict_json_line(line)
        except (ValueError, TypeError, RecursionError) as exc:
            raise LedgerIntegrityError(f"corrupted JSON at line {idx} in {path.name}: {exc}") from exc
        if not isinstance(row.get("attempt_id"), str) or not row["attempt_id"] or "phase" not in row:
            raise LedgerIntegrityError(f"missing attempt_id/phase at line {idx} in {path.name}")
        rows.append(row)
    return rows


def verify_ledger_integrity(path: Path) -> dict[str, Any]:
    """Validate pairing, identity consistency, and uniqueness of an entire append-only ledger."""
    return _check_pairs(read_ledger_strict(path))


def _usage_known(record):
    usage = record.get("usage")
    validator = _valid_agy_usage if record.get("provider") == "gemini_agy_cli" else _valid_usage
    return not record.get("usage_unknown") and validator(usage)


def _check_pairs(rows):
    queued = {}
    starts: dict[str, dict[str, Any]] = {}
    finished: dict[str, dict[str, Any]] = {}
    anomalies: list[str] = []
    conflicts: list[str] = []
    for idx, row in enumerate(rows):
        aid = row["attempt_id"]
        phase = row["phase"]
        if phase == "queued" and row.get("provider") == "gemini_agy_cli":
            if aid in queued or aid in starts or row.get("delivery_channel") != "agy_cli_auto":
                conflicts.append(f"invalid agy queue for {aid} at line {idx + 1}")
            queued[aid] = row
        elif phase == "started":
            if aid in queued or row.get("provider") == "gemini_agy_cli":
                q = queued.get(aid)
                if not q or any(q.get(k) != row.get(k) for k in (*IDENTITY_FIELDS,"effort","provider","delivery_channel")):
                    conflicts.append(f"queue identity conflict for {aid} at line {idx + 1}")
            if aid in starts:
                conflicts.append(f"duplicate started for {aid} at line {idx + 1}")
            starts[aid] = row
        elif phase == "finished":
            if aid not in starts:
                conflicts.append(f"orphan finished without started for {aid} at line {idx + 1}")
            elif aid in finished:
                conflicts.append(f"duplicate finished for {aid} at line {idx + 1}")
            else:
                s = starts[aid]
                fields = IDENTITY_FIELDS
                if aid in queued:
                    fields += ("provider","delivery_channel","effort")
                for key in fields:
                    if (key in s) != (key in row) or s.get(key) != row.get(key):
                        conflicts.append(f"identity conflict for {aid} field {key}")
                finished[aid] = row
            if row.get("isolation_violation"):
                anomalies.append(f"isolation_anomaly:{aid}")
        else:
            conflicts.append(f"unexpected phase {phase!r} for {aid} at line {idx + 1}")
    unresolved = [aid for aid, row in finished.items()
                  if row.get("delivery_uncertain") or not _usage_known(row)
                  or (aid in queued and not validate_agy_receipt(row)["accepted"])]
    reserved = sorted(queued.keys() - starts.keys())
    dangling = sorted(set(starts) - set(finished))
    if conflicts:
        raise LedgerIntegrityError("; ".join(conflicts))
    return {
        "rows": len(rows),
        "started": len(starts),
        "finished": len(finished),
        "dangling_ids": dangling,
        "queued_only_ids": reserved,
        "isolation_anomalies": anomalies,
        "unresolved_ids": unresolved,
        "healthy": not reserved and not dangling and not anomalies and not unresolved,
    }


def classify_stream_receipt(record: dict[str, Any], stream_path: Path) -> dict[str, Any]:
    """Read-only reconciliation of a persisted stream file against a ledger record.

    Never releases an answer, never modifies billing, and never credits a slot.
    """
    if not stream_path.is_file():
        return {
            "status": "remote_unknown",
            "lifecycle": AttemptLifecycleState.REMOTE_UNKNOWN.value,
            "reason": "stream_file_missing",
        }
    if stream_path.name != f"{record['attempt_id']}.jsonl":
        return {
            "status": "identity_conflict",
            "lifecycle": AttemptLifecycleState.ISOLATION_ANOMALY.value,
            "reason": "stream_filename_mismatch",
        }
    raw = stream_path.read_bytes()
    if not raw:
        return {
            "status": "remote_unknown",
            "lifecycle": AttemptLifecycleState.REMOTE_UNKNOWN.value,
            "reason": "empty_stream",
        }
    if not raw.endswith(b"\n"):
        return {
            "status": "remote_unknown",
            "lifecycle": AttemptLifecycleState.REMOTE_UNKNOWN.value,
            "reason": "truncated_stream",
        }
    try:
        rows = [_strict_json_line(line) for line in raw.splitlines()]
    except (ValueError, TypeError, LedgerIntegrityError) as exc:
        return {
            "status": "corrupted_stream",
            "lifecycle": AttemptLifecycleState.REMOTE_UNKNOWN.value,
            "reason": f"parse_error:{type(exc).__name__}",
        }
    if not rows:
        return {
            "status": "remote_unknown",
            "lifecycle": AttemptLifecycleState.REMOTE_UNKNOWN.value,
            "reason": "empty_stream",
        }
    # Check thread identity against any archived thread.started event
    first = rows[0]
    if first.get("type") != "thread.started" or not isinstance(first.get("thread_id"), str):
        return {
            "status": "identity_conflict",
            "lifecycle": AttemptLifecycleState.ISOLATION_ANOMALY.value,
            "reason": "missing_or_invalid_thread_started",
        }
    try:
        canonical_tid = str(uuid.UUID(first["thread_id"]))
    except ValueError:
        return {
            "status": "identity_conflict",
            "lifecycle": AttemptLifecycleState.ISOLATION_ANOMALY.value,
            "reason": "non_uuid_thread_id",
        }
    archived_events = record.get("events") or []
    archived_threads = [
        e.get("thread_id") for e in archived_events if isinstance(e, dict) and e.get("type") == "thread.started"
    ]
    if first["thread_id"] != canonical_tid or (archived_threads and archived_threads != [canonical_tid]):
        return {
            "status": "identity_conflict",
            "lifecycle": AttemptLifecycleState.ISOLATION_ANOMALY.value,
            "reason": "thread_id_mismatch",
        }
    # Detect forbidden tool actions anywhere in the stream
    for row in rows:
        item = row.get("item")
        if isinstance(item, dict) and item.get("type") in FORBIDDEN_TOOL_ITEMS:
            return {
                "status": "late_isolation_anomaly",
                "lifecycle": AttemptLifecycleState.ISOLATION_ANOMALY.value,
                "reason": f"forbidden_item:{item.get('type')}",
            }
    kinds = [r.get("type") for r in rows]
    terminals = [r for r in rows if r.get("type") in ("turn.completed", "turn.failed")]
    if (kinds.count("thread.started") != 1 or kinds.count("turn.started") > 1
            or any(k not in ("thread.started", "turn.started", "turn.completed", "turn.failed", "error")
                   for k in kinds)
            or (terminals and (kinds[1] != "turn.started" or rows[-1] is not terminals[0]))):
        return {"status": "identity_conflict", "lifecycle": AttemptLifecycleState.ISOLATION_ANOMALY.value,
                "reason": "unexpected_turn_sequence"}
    if not terminals:
        return {
            "status": "remote_unknown",
            "lifecycle": AttemptLifecycleState.REMOTE_UNKNOWN.value,
            "reason": "no_terminal_event",
            "thread_id": canonical_tid,
            "event_count": len(rows),
        }
    if len(terminals) > 1:
        return {
            "status": "identity_conflict",
            "lifecycle": AttemptLifecycleState.ISOLATION_ANOMALY.value,
            "reason": "multiple_terminal_events",
            "thread_id": canonical_tid,
        }
    term = terminals[0]
    was_uncertain = bool(record.get("delivery_uncertain")) or record.get("phase") == "started"
    if term["type"] == "turn.completed":
        if not _valid_usage(term.get("usage")):
            return {
                "status": "late_completion_invalid_usage_requires_review",
                "lifecycle": AttemptLifecycleState.LATE_RECEIPT.value if was_uncertain else AttemptLifecycleState.REMOTE_UNKNOWN.value,
                "reason": "invalid_terminal_usage",
                "thread_id": canonical_tid,
            }
        if was_uncertain:
            return {
                "status": "late_completion_requires_review",
                "lifecycle": AttemptLifecycleState.LATE_RECEIPT.value,
                "reason": "terminal_arrived_after_local_close",
                "thread_id": canonical_tid,
                "late_usage": dict(term["usage"]),
                "credits_slot": False,
                "releases_reply": False,
            }
        return {
            "status": "service_terminal",
            "lifecycle": AttemptLifecycleState.SERVICE_TERMINAL.value,
            "thread_id": canonical_tid,
            "usage": dict(term["usage"]),
        }
    # turn.failed
    if was_uncertain:
        return {
            "status": "late_failure_usage_unknown_requires_review",
            "lifecycle": AttemptLifecycleState.LATE_RECEIPT.value,
            "reason": "turn_failed_after_local_close",
            "thread_id": canonical_tid,
            "credits_slot": False,
            "releases_reply": False,
        }
    return {
        "status": "service_terminal",
        "lifecycle": AttemptLifecycleState.SERVICE_TERMINAL.value,
        "reason": "turn_failed",
        "thread_id": canonical_tid,
    }


def classify_attempt_lifecycle(
    record: dict[str, Any],
    *,
    stream_path: Path | None = None,
) -> AttemptLifecycleState:
    """Map one attempt record (+ optional stream file) to its exact AttemptLifecycleState."""
    if record.get("isolation_violation"):
        return AttemptLifecycleState.ISOLATION_ANOMALY
    phase = record.get("phase")
    if phase == "queued":
        return AttemptLifecycleState.RESERVED_LOCAL
    if phase == "not_submitted" or record.get("failure_class") in ("quota_refused", "launch_error"):
        return AttemptLifecycleState.NOT_SUBMITTED
    if stream_path is not None and (phase == "started" or record.get("delivery_uncertain")):
        reconciled = classify_stream_receipt(record, stream_path)
        if reconciled["lifecycle"] in (
            AttemptLifecycleState.LATE_RECEIPT.value,
            AttemptLifecycleState.ISOLATION_ANOMALY.value,
        ):
            return AttemptLifecycleState(reconciled["lifecycle"])
    if phase == "started":
        if record.get("delivery_uncertain"):
            return AttemptLifecycleState.REMOTE_UNKNOWN
        return AttemptLifecycleState.SUBMITTED
    if record.get("timed_out") and not record.get("delivery_uncertain"):
        return AttemptLifecycleState.LOCAL_TIMEOUT
    if record.get("delivery_uncertain"):
        if record.get("timed_out"):
            return AttemptLifecycleState.REMOTE_UNKNOWN
        return AttemptLifecycleState.REMOTE_UNKNOWN
    if phase == "finished":
        if record.get("provider") == "gemini_agy_cli":
            return AttemptLifecycleState(validate_agy_receipt(record)["lifecycle"])
        return AttemptLifecycleState.SERVICE_TERMINAL
    return AttemptLifecycleState.REMOTE_UNKNOWN


def check_cross_ledger_dedup(
    request_sha256: str,
    view_sha256: str,
    *,
    attempt_id: str | None = None,
    ledgers: tuple[Path, ...] = (),
) -> None:
    """Block reuse of ANY historical unknown/retired request, view image, or attempt ID across ledgers."""
    for entry in HISTORICAL_UNKNOWN_REQUESTS:
        if attempt_id is not None and attempt_id == entry.attempt_id:
            raise CrossLedgerDuplicateError(
                f"duplicate attempt_id matching historical unknown {entry.attempt_id}"
            )
        if request_sha256 == entry.request_sha256:
            raise CrossLedgerDuplicateError(
                f"request digest matches historical unknown {entry.attempt_id}"
            )
        if view_sha256 == entry.view_sha256:
            raise CrossLedgerDuplicateError(
                f"view digest matches historical unknown {entry.attempt_id}"
            )
    for retired in HISTORICAL_RETIRED_PROBE_DIGESTS:
        rid = retired["attempt_id"]
        if attempt_id is not None and attempt_id == rid:
            raise CrossLedgerDuplicateError(
                f"duplicate attempt_id matching retired probe {rid}"
            )
        if request_sha256 == retired["request_sha256"]:
            raise CrossLedgerDuplicateError(
                f"request digest matches retired probe {rid}"
            )
        if view_sha256 == retired["view_sha256"]:
            raise CrossLedgerDuplicateError(
                f"view digest matches retired probe {rid}"
            )
    for ledger in ledgers:
        if not ledger.is_file():
            raise LedgerIntegrityError(f"missing required ledger: {ledger.name}")
        rows = read_ledger_strict(ledger)
        info = _check_pairs(rows)
        blocked = set(info["queued_only_ids"] + info["unresolved_ids"] + info["dangling_ids"])
        blocked.update(r["attempt_id"] for r in rows if r.get("isolation_violation"))
        for row in rows:
            aid = row["attempt_id"]
            if attempt_id is not None and aid == attempt_id:
                raise CrossLedgerDuplicateError(
                    f"duplicate attempt_id {aid} already recorded in {ledger.name}"
                )
            if aid in blocked:
                if row.get("request_sha256") == request_sha256:
                    raise CrossLedgerDuplicateError(
                        f"request digest matches unresolved {aid} in {ledger.name}"
                    )
                if row.get("view_sha256") == view_sha256:
                    raise CrossLedgerDuplicateError(
                        f"view digest matches unresolved {aid} in {ledger.name}"
                    )


def verify_historical_immutability(repo_root: Path | None = None) -> dict[str, Any]:
    """Read-only verification of all sealed historical ledgers and the 4 unknown requests."""
    root = Path.cwd() if repo_root is None else Path(repo_root)
    checks: dict[str, Any] = {}
    for label, rel, expected in SEALED_HISTORY_LEDGER_SPECS:
        p = root / rel
        if not p.is_file():
            checks[label] = {"present": False, "sha256_ok": None}
            continue
        raw = p.read_bytes()
        digest = _sha256(raw)
        checks[label] = {
            "present": True,
            "bytes": len(raw),
            "sha256": digest,
            "expected_sha256": expected,
            "sha256_ok": digest == expected,
        }
    entries_out = []
    for entry in HISTORICAL_UNKNOWN_REQUESTS:
        stream_state = None
        if entry.stream_relpath is not None:
            sp = root / entry.stream_relpath
            if sp.is_file():
                sraw = sp.read_bytes()
                s_sha = _sha256(sraw)
                stream_state = {
                    "present": True,
                    "bytes": len(sraw),
                    "sha256_ok": s_sha == entry.stream_sha256,
                    "reconciled": classify_stream_receipt(
                        {
                            "attempt_id": entry.attempt_id,
                            "phase": entry.local_status,
                            "delivery_uncertain": True,
                            "events": [],
                        },
                        sp,
                    )["status"],
                }
            else:
                stream_state = {"present": False}
        entries_out.append(
            {
                "attempt_id": entry.attempt_id,
                "ledger": entry.ledger_relpath,
                "purpose": entry.purpose,
                "charged": entry.charged,
                "remote_terminal": entry.remote_terminal,
                "usage_status": entry.usage_status,
                "request_sha256": entry.request_sha256,
                "view_sha256": entry.view_sha256,
                "stream": stream_state,
            }
        )
    return {
        "ledgers": checks,
        "unknown_count": len(HISTORICAL_UNKNOWN_REQUESTS),
        "unknown_requests": entries_out,
    }


def summarize_ledgers(paths: tuple[Path, ...]) -> dict[str, Any]:
    """Summarize total charges, known tokens, unknown usage counts, and lifecycle states."""
    lifecycle = Counter()
    total_started = 0
    total_finished = 0
    total_unknown_usage = 0
    total_unknown_delivery = 0
    known_input = 0
    known_output = 0
    seen_ids: set[str] = set()
    historical_unknown_ids = {e.attempt_id for e in HISTORICAL_UNKNOWN_REQUESTS}
    for p in paths:
        if not p.is_file():
            raise LedgerIntegrityError(f"missing required ledger: {p.name}")
        rows = read_ledger_strict(p)
        _check_pairs(rows)
        starts = {r["attempt_id"]: r for r in rows if r["phase"] == "started"}
        ends = {r["attempt_id"]: r for r in rows if r["phase"] == "finished"}
        for aid, srow in starts.items():
            if aid in seen_ids:
                raise LedgerIntegrityError(f"duplicate attempt across ledgers: {aid}")
            seen_ids.add(aid)
            total_started += 1
            if aid not in ends:
                total_unknown_delivery += 1
                total_unknown_usage += 1
                sp = p.with_name(f"{aid}.jsonl")
                state = classify_attempt_lifecycle(
                    dict(srow, delivery_uncertain=aid in historical_unknown_ids),
                    stream_path=sp if sp.is_file() else None,
                )
                lifecycle[state.value] += 1
                continue
            erow = ends[aid]
            total_finished += 1
            sp = p.with_name(f"{aid}.jsonl")
            state = classify_attempt_lifecycle(erow, stream_path=sp if sp.is_file() else None)
            lifecycle[state.value] += 1
            if erow.get("delivery_uncertain") or state is AttemptLifecycleState.REMOTE_UNKNOWN:
                total_unknown_delivery += 1
            usage = erow.get("usage")
            if not _usage_known(erow):
                total_unknown_usage += 1
            else:
                known_input += usage["input_tokens"]
                known_output += usage["output_tokens"]
    return {
        "unique_attempts": len(seen_ids),
        "started": total_started,
        "finished": total_finished,
        "unknown_delivery": total_unknown_delivery,
        "unknown_usage": total_unknown_usage,
        "known_input_tokens": known_input,
        "known_output_tokens": known_output,
        "known_total_tokens": known_input + known_output,
        "lifecycle_counts": dict(sorted(lifecycle.items())),
    }


AGY_REQUIRED_RECEIPT_FIELDS: tuple[str, ...] = (
    "attempt_id",
    "phase",
    "status",
    "model_id",
    "effort",
    "cli_argv",
    "request_sha256",
    "view_sha256",
    "cli_log_sha256",
    "raw_output_sha256",
    "stream_file",
    "stream_sha256",
    "provider",
    "delivery_channel",
    "audit_evidence_complete",
    "zero_violation_certified",
    "reported_model",
    "reported_effort",
    "reported_model_labels",
    "hook_gate_verified",
    "external_access_count",
    "returncode",
    "timed_out",
    "delivery_uncertain",
    "usage_unknown",
    "lock_wait_s",
    "exec_s",
    "total_s",
)


def _validate_agy_cli_argv(argv: Any, expected_model_id: Any, expected_effort: Any) -> list[str]:
    if not isinstance(argv, list) or not argv or not all(isinstance(x, str) for x in argv):
        return ["invalid_cli_argv"]
    import re

    errs: list[str] = []
    if argv[0] != "agy":
        errs.append("cli_argv_not_agy")
    zero_flags = {"--no-server", "--new-project", "--disable-slash-commands", "--sandbox"}
    value_flags = {"--mode", "--output-format", "--log-file", "--print-timeout", "--model", "--effort"}
    cross_tokens = ("gpt-", "codex", "claude", "opus", "sonnet", "astra", "o1", "o3", "o4")
    seen_flags: dict[str, str | bool] = {}
    saw_prompt = False
    i = 1
    while i < len(argv):
        tok = argv[i]
        if tok in zero_flags:
            if tok in seen_flags:
                errs.append(f"cli_argv_duplicate:{tok}")
            seen_flags[tok] = True
            i += 1
        elif tok in value_flags:
            if tok in seen_flags:
                errs.append(f"cli_argv_duplicate:{tok}")
            if i + 1 >= len(argv) or not argv[i + 1].strip():
                errs.append(f"cli_argv_missing_value:{tok}")
                i += 1
                continue
            val = argv[i + 1]
            if any(ct in val.lower() for ct in cross_tokens):
                errs.append("cli_argv_cross_channel_model")
            seen_flags[tok] = val
            i += 2
        elif tok.startswith("-p="):
            if saw_prompt:
                errs.append("cli_argv_duplicate:-p")
            if len(tok) <= 3 or not tok[3:].strip():
                errs.append("cli_argv_empty_prompt")
            saw_prompt = True
            i += 1
        else:
            errs.append(f"cli_argv_unexpected_token:{tok}")
            i += 1
    for flag in ("--no-server", "--new-project", "--sandbox"):
        if flag not in seen_flags:
            errs.append(f"cli_argv_missing:{flag}")
    if seen_flags.get("--mode") != "auto":
        errs.append("cli_argv_bad_mode")
    if seen_flags.get("--output-format") != "stream-json":
        errs.append("cli_argv_bad_output_format")
    timeout_val = seen_flags.get("--print-timeout")
    if not isinstance(timeout_val, str) or not re.fullmatch(r"[1-9][0-9]*s", timeout_val):
        errs.append("cli_argv_missing_timeout")
    elif int(timeout_val[:-1]) > 150:
        errs.append("cli_argv_timeout_exceeds_bound")
    if not saw_prompt:
        errs.append("cli_argv_missing_prompt")
    if "--log-file" not in seen_flags:
        errs.append("cli_argv_missing_log_file")
    cli_model = seen_flags.get("--model")
    if not isinstance(cli_model, str):
        errs.append("cli_argv_missing_model")
    else:
        cli_low = cli_model.lower()
        if not cli_low.startswith("gemini-") or any(ct in cli_low for ct in cross_tokens):
            errs.append("cli_argv_cross_channel_model")
        exp_mid = str(expected_model_id or "").strip()
        exp_eff = str(expected_effort or "").strip().lower()
        effort_val = seen_flags.get("--effort")
        if exp_eff in ("low", "medium", "high", "xhigh"):
            exact_slug = f"{exp_mid}-{exp_eff}"
            if cli_model == exact_slug:
                if effort_val is not None and str(effort_val).lower() != exp_eff:
                    errs.append("cli_argv_effort_mismatch")
            elif cli_model == exp_mid and str(effort_val or "").lower() == exp_eff:
                pass
            else:
                errs.append("cli_argv_model_mismatch")
        elif cli_model != exp_mid:
            errs.append("cli_argv_model_mismatch")
    if "--effort" in seen_flags and str(seen_flags["--effort"]).lower() != str(expected_effort or "").strip().lower():
        errs.append("cli_argv_effort_mismatch")
    return errs


def _validate_agy_labels(labels: Any, expected_effort: Any, expected_model_id: Any = None) -> list[str]:
    if not isinstance(labels, list) or not labels or not all(isinstance(x, str) and x.strip() for x in labels):
        return ["missing_reported_model_labels"]
    import re

    label_re = re.compile(r"^(.*?)\s*\((None|Low|Medium|High|XHigh|Max)\)\s*$", re.IGNORECASE)
    cross_tokens = ("gpt", "codex", "claude", "opus", "sonnet", "astra", "openai", "anthropic")
    found: set[str] = set()
    exp_mid = str(expected_model_id or "").strip().lower()
    for lbl in labels:
        m = label_re.match(lbl.strip())
        if not m:
            return ["unparsed_reported_model_label"]
        prefix = m.group(1).strip()
        norm_prefix = re.sub(r"[^a-z0-9]+", "-", prefix.lower()).strip("-")
        if any(ct in norm_prefix for ct in cross_tokens):
            return ["cross_channel_reported_model_label"]
        if exp_mid and norm_prefix != exp_mid:
            return ["reported_label_model_mismatch"]
        found.add(m.group(2).lower())
    exp = str(expected_effort or "").strip().lower()
    if found != {exp}:
        return ["reported_label_effort_mismatch"]
    return []


def _valid_agy_usage(u: Any) -> bool:
    allowed = {
        "input_tokens",
        "output_tokens",
        "thinking_tokens",
        "total_tokens",
        "cached_input_tokens",
        "cache_read_tokens",
        "cache_read_input_tokens",
        "cache_creation_input_tokens",
    }
    if (
        not isinstance(u, dict)
        or not (u.keys() <= allowed)
        or not all(type(n) is int and n >= 0 for n in u.values())
        or u.get("input_tokens", 0) <= 0
        or u.get("output_tokens", 0) <= 0
    ):
        return False
    if "total_tokens" in u and u["total_tokens"] != u["input_tokens"] + u["output_tokens"]:
        return False
    if any(
        u.get(key, 0) > u["input_tokens"]
        for key in (
            "cached_input_tokens",
            "cache_read_tokens",
            "cache_read_input_tokens",
            "cache_creation_input_tokens",
        )
    ):
        return False
    return not ("thinking_tokens" in u and u["thinking_tokens"] > u["output_tokens"])


def validate_agy_receipt(
    record: dict[str, Any],
    *,
    expected_attempt_id: str | None = None,
    expected_request_sha256: str | None = None,
    expected_view_sha256: str | None = None,
    expected_model_id: str | None = None,
    expected_effort: str | None = None,
    is_late_receipt: bool = False,
) -> dict[str, Any]:
    """Fail-closed validation for an agy/Google-channel attempt receipt.

    Checks required fields, identity digests, model/effort match (never allowing
    Codex models inside the agy channel), usage integrity, timeout/no-terminal
    handling, and late-receipt rejection.
    """
    reasons: list[str] = []
    if not isinstance(record, dict):
        return {"accepted": False, "lifecycle": AttemptLifecycleState.REMOTE_UNKNOWN.value, "reasons": ["receipt_not_dict"]}
    for key in AGY_REQUIRED_RECEIPT_FIELDS:
        if key not in record or record[key] is None or (isinstance(record[key], str) and not record[key].strip()):
            reasons.append(f"missing_field:{key}")
    if record.get("provider") != "gemini_agy_cli" or record.get("delivery_channel") != "agy_cli_auto":
        reasons.append("wrong_agy_channel")
    for key in ("attempt_id","request_sha256","view_sha256","model_id","effort"):
        if not isinstance(record.get(key),str):
            reasons.append(f"invalid_identity:{key}")
    for key in ("timed_out","delivery_uncertain","usage_unknown"):
        if type(record.get(key)) is not bool:
            reasons.append(f"invalid_flag:{key}")
    model = str(record.get("model_id") or "").lower()
    if not model.startswith("gemini-"):
        reasons.append("unexpected_agy_model")
    for key in ("request_sha256", "view_sha256", "cli_log_sha256", "raw_output_sha256", "stream_sha256"):
        digest = record.get(key)
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            reasons.append(f"invalid_digest:{key}")
    aid_str = record.get("attempt_id")
    if isinstance(aid_str, str) and record.get("stream_file") != f"{aid_str}.jsonl":
        reasons.append("invalid_stream_file_name")
    allowed_reported_models = {record.get("model_id")}
    if isinstance(record.get("model_id"), str) and isinstance(record.get("effort"), str):
        allowed_reported_models.add(f"{record['model_id']}-{record['effort']}")
    if (record.get("reported_model") not in allowed_reported_models
            or record.get("reported_effort") != record.get("effort")):
        reasons.append("reported_identity_mismatch")
    reasons.extend(_validate_agy_labels(record.get("reported_model_labels"), record.get("effort"), record.get("model_id")))
    reasons.extend(_validate_agy_cli_argv(record.get("cli_argv"), record.get("model_id"), record.get("effort")))
    ext_cnt = record.get("external_access_count")
    rc = record.get("returncode")
    if (
        record.get("rate_limited")
        or record.get("audit_missing")
        or type(ext_cnt) is not int
        or ext_cnt != 0
        or type(rc) is not int
        or rc != 0
        or record.get("hook_gate_verified") is not True
    ):
        reasons.append("conflicting_terminal_evidence")
    if model.startswith(("gpt-", "codex", "o1", "o3", "o4")):
        reasons.append("cross_channel_model_forbidden_in_agy")
    if expected_attempt_id is not None and record.get("attempt_id") != expected_attempt_id:
        reasons.append("attempt_id_mismatch")
    if expected_request_sha256 is not None and record.get("request_sha256") != expected_request_sha256:
        reasons.append("request_sha256_mismatch")
    if expected_view_sha256 is not None and record.get("view_sha256") != expected_view_sha256:
        reasons.append("view_sha256_mismatch")
    if expected_model_id is not None and record.get("model_id") != expected_model_id:
        reasons.append("model_id_mismatch")
    if expected_effort is not None and record.get("effort") != expected_effort:
        reasons.append("effort_mismatch")
    if is_late_receipt or record.get("late_receipt"):
        return {
            "accepted": False,
            "lifecycle": AttemptLifecycleState.LATE_RECEIPT.value,
            "reasons": [*reasons, "late_receipt_cannot_release_reply"],
            "credits_slot": False,
            "releases_reply": False,
        }
    if record.get("phase") != "finished":
        return {
            "accepted": False,
            "lifecycle": AttemptLifecycleState.REMOTE_UNKNOWN.value,
            "reasons": [*reasons, "missing_terminal_phase"],
        }
    if record.get("timed_out") or record.get("delivery_uncertain"):
        return {
            "accepted": False,
            "lifecycle": AttemptLifecycleState.REMOTE_UNKNOWN.value,
            "reasons": [*reasons, "timeout_or_delivery_uncertain"],
        }
    if record.get("isolation_violation"):
        return {
            "accepted": False,
            "lifecycle": AttemptLifecycleState.ISOLATION_ANOMALY.value,
            "reasons": [*reasons, "isolation_violation"],
        }
    if record.get("status") == "succeeded":
        if record.get("audit_evidence_complete") is not True or record.get("zero_violation_certified") is not True:
            reasons.append("audit_not_certified")
        usage = record.get("usage")
        if record.get("usage_unknown") or not isinstance(usage, dict) or not _valid_agy_usage(usage):
            reasons.append("missing_or_invalid_usage")
        for timing in ("lock_wait_s", "exec_s", "total_s"):
            val = record.get(timing)
            if type(val) not in (int,float) or val < 0 or val > 1e12 or not math.isfinite(val):
                reasons.append(f"invalid_timing:{timing}")
    else:
        reasons.append(f"non_success_status:{record.get('status')}")
    return {
        "accepted": not reasons,
        "lifecycle": AttemptLifecycleState.SERVICE_TERMINAL.value if not reasons else AttemptLifecycleState.REMOTE_UNKNOWN.value,
        "reasons": reasons,
    }
