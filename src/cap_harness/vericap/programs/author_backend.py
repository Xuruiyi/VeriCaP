"""Decoupled, per-episode isolated model author backends (Gemini, Astra, Exchange, Rule, Cache, Fault).

Every backend receives strictly public request JSON + RGB observation and returns
untouched raw output alongside structured provenance metadata. No backend leaks
vendor specifics into the compiler or solver, and no episode shares state with a
previous episode.
"""

from __future__ import annotations

import base64
from collections.abc import Callable
from dataclasses import dataclass, field
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile
import time
from typing import Any
import unicodedata
from urllib import error as urlerror
from urllib import request as urlrequest
import uuid

import numpy as np
from PIL import Image

from cap_harness.artifacts import atomic_json

from .author_settings import (
    AGY_DEVELOPMENT_EFFORT,
    AGY_MODEL,
    ASTRA_MODEL,
    FORMAL_EFFORT,
    author_settings,
)
from .program import InvalidProgram
from .semantics import _strip_code_fences, normalize_author_literals, rule_baseline_v5


def canonical_request_bytes(request: dict[str, Any]) -> bytes:
    return json.dumps(request, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode(
        "utf-8"
    )


def frame_png_bytes(frame: Any) -> bytes:
    if frame is None:
        return b""
    rgb = frame.rgb if hasattr(frame, "rgb") else frame
    arr = np.asarray(rgb, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?i)(authorization\s*[:=]\s*bearer\s+)[^\s,;\"']+"), r"\1<REDACTED>"),
    (re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._\-~+/=]{12,}"), r"\1<REDACTED>"),
    (re.compile(r"\b(?:AIza[0-9A-Za-z_\-]{20,}|ya29\.[0-9A-Za-z_\-.]{12,}|sk-[A-Za-z0-9_\-]{16,})\b"), "<REDACTED_KEY>"),
    (re.compile(r"(?i)((?:api[_-]?key|access[_-]?token|refresh[_-]?token|oauth[_-]?token|cookie|secret|password|key)\s*[=:]\s*)[^\s,&;\"']+"), r"\1<REDACTED>"),
    (re.compile(r"/tmp/vericap-agy-[A-Za-z0-9_\-]+"), "<TMP_WORKDIR>"),
    (re.compile(r"/home/[A-Za-z0-9._\-]+"), "<HOME>"),
    (re.compile(r"/root(?=/|\b)"), "<HOME>"),
)

_RATE_LIMIT_RE = re.compile(
    r"(?i)(?:\b429\b|resource[_\s-]?exhausted|rate[_\s-]?limit|too many requests|quota exceeded|capacity exceeded)"
)


REPO_ROOT = Path(__file__).resolve().parents[4]
ALLOWED_AGY_TOOLS: frozenset[str] = frozenset({"read_file", "view_file"})
_ALLOWED_SUBPROCESS_ENV_KEYS: frozenset[str] = frozenset(
    {
        "PATH",
        "HOME",
        "USER",
        "LOGNAME",
        "SHELL",
        "LANG",
        "LANGUAGE",
        "TERM",
        "TMPDIR",
        "TMP",
        "TEMP",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "NO_PROXY",
        "FTP_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
        "no_proxy",
        "ftp_proxy",
        "XDG_CONFIG_HOME",
        "XDG_DATA_HOME",
        "XDG_CACHE_HOME",
        "XDG_RUNTIME_DIR",
        "DBUS_SESSION_BUS_ADDRESS",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "REQUESTS_CA_BUNDLE",
    }
)


def _sanitized_agy_env() -> dict[str, str]:
    """Return a minimal allowlisted environment for agy CLI subprocesses."""
    env: dict[str, str] = {}
    for key, val in os.environ.items():
        if key in _ALLOWED_SUBPROCESS_ENV_KEYS or key.startswith("LC_"):
            env[key] = val
    return env


_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
_ALLOWED_PUBLIC_REQUEST_FIELDS = frozenset(
    {
        "instruction",
        "remaining",
        "turn",
        "completed",
        "reason",
        "prompt",
        "arm",
        "time_s",
        "failure_category",
        "alternatives",
        "failure_evidence",
        "remaining_goals",
        "conflict_report",
    }
)
_ALLOWED_ARM_KEYS = frozenset(
    {
        "joints",
        "limits",
        "tool",
        "frame",
        "period_s",
        "gripper_indices",
        "open_command",
        "closed_command",
        "hold",
    }
)
_ALLOWED_CONFLICT_REPORT_KEYS = frozenset(
    {
        "clause_spans",
        "evidence_checks",
        "extra_goals",
        "instruction",
        "missing_goals",
        "order_errors",
        "proposed_goals",
        "proposed_refusal",
        "referent_mismatches",
        "relation_mismatches",
        "rule_goals",
        "rule_reason",
        "rule_status",
        "unexplained_requirements",
        "unexplained_tokens",
        "ungrounded_proposed_goals",
        "unknown_roles",
    }
)
_ALLOWED_CLAUSE_SPAN_KEYS = frozenset(
    {"clause", "verb", "targets", "subject", "subjects", "target", "relation"}
)
_ALLOWED_EVIDENCE_CHECK_KEYS = frozenset({"clause", "evidence_span", "goal", "grounded"})
_ALLOWED_FAILURE_EVIDENCE_KEYS = frozenset(
    {
        "bowl_xy",
        "bowls",
        "camera",
        "conflict_report",
        "contact_phase",
        "count",
        "coverage_errors",
        "diagnosis",
        "displacement_3d_m",
        "displacement_xy_m",
        "edge_points",
        "end_xy",
        "error_category",
        "evidence_source",
        "expected_color",
        "facing",
        "goal",
        "handle_xy",
        "item",
        "kind",
        "label",
        "margin_m",
        "method",
        "missing",
        "missing_skills",
        "near",
        "object_evidence",
        "observed_at",
        "obstacle_points",
        "occupied",
        "open_verified",
        "opening",
        "opening_step",
        "pending",
        "permission_errors",
        "plate_count",
        "protected_role",
        "recoverable",
        "ref_xy",
        "reobserved",
        "residual",
        "resolution",
        "retreated",
        "rim",
        "role",
        "secondary_view",
        "side",
        "skill_status",
        "spatial_ref",
        "stage",
        "stale",
        "subject",
        "target",
        "tilted_risk",
        "top_risk",
        "verdict",
        "visible",
        "visible_bowls",
        "visible_plates",
        "width",
        "y_gap_m",
    }
)
_FORBIDDEN_REQUEST_KEYS = frozenset(
    {
        "scene",
        "seed",
        "suite",
        "task_id",
        "directory",
        "dir",
        "group",
        "test_label",
        "condition",
        "split",
        "case",
        "batch",
        "path",
        "filepath",
        "checkpoint",
        "snapshot",
        "expected_initial",
        "ground_truth",
        "answer",
        "bddl",
    }
)
_FORBIDDEN_TEXT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("probe_seed_label", re.compile(r"(?i)public[-_/ ]?dev[-_/ ]?probe[-_/ ]?seed|channel[-_/ ]?probe|dev[-_/ ]?drill|test[-_/ ]?label|future[-_/ ]?130")),
    ("artifact_path", re.compile(r"(?i)validation-artifacts|results/vericap-stage5|/home/|(?:/var)?/tmp/vericap-")),
    ("benchmark_suite", re.compile(r"(?i)\blibero[._\-/ ]?(?:10|90|spatial|object|goal|pro|practice)\b")),
    ("split_case_label", re.compile(r"(?i)\b(?:Original|Single|Combination)[_/\- ]?\d+\b")),
    ("seed_literal", re.compile(r"(?i)\bseed(?:[_\s:=]+\d+|\d{5,})")),
    ("private_label", re.compile(
        r"(?i)\b(?:scene|case|group|batch|seed|suite|split|path|dir(?:ectory)?|task[_ -]?id|test[_ -]?label)"
        r"""["']?\s*[:=]"""
    )),
    ("local_path", re.compile(r"""(?:^|[\s"'(=])(?:[A-Za-z]:[\\/]|(?:~|\.\.?)?/)[\w.-]""")),
    ("private_key_mention", re.compile(r"(?i)\btask_id\b|\bground_truth\b")),
)
_SCI_NUM_RE = re.compile(r"(?<![A-Za-z0-9_])[+-]?\d+(?:\.\d+)?[eE][+-]?\d+(?![A-Za-z0-9_])")
_DOT_FLOAT_RE = re.compile(r"(?<![A-Za-z0-9_])[+-]?(\d+\.\d+)(?![A-Za-z0-9_])")
_EIGHT_DIGIT_RE = re.compile(r"(?<!\d)(\d{8})(?!\d)")
_NINE_PLUS_DIGIT_RE = re.compile(r"(?<!\d)(\d{9,})(?!\d)")
_HEX_SEED_RE = re.compile(r"(?<![A-Za-z0-9_])0[xX]([0-9a-fA-F]{6,8})(?![A-Za-z0-9_])")
_B64_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9+/=])([A-Za-z0-9+/]{16,}={0,2})(?![A-Za-z0-9+/=])")
_ZERO_FRAC_PREFIX_RE = re.compile(r"(?<![A-Za-z0-9_.])0\.$")
_FORBIDDEN_PNG_CHUNKS = frozenset({b"tEXt", b"zTXt", b"iTXt", b"eXIf"})
_HOMOGLYPH_MAP = str.maketrans(
    {
        "\u0430": "a", "\u0435": "e", "\u043e": "o", "\u0440": "p", "\u0441": "c",
        "\u0443": "y", "\u0445": "x", "\u0456": "i", "\u0455": "s", "\u0458": "j",
        "\u0410": "A", "\u0412": "B", "\u0415": "E", "\u041a": "K", "\u041c": "M",
        "\u041d": "H", "\u041e": "O", "\u0420": "P", "\u0421": "C", "\u0422": "T",
        "\u0423": "Y", "\u0425": "X",
        "\u03b1": "a", "\u03b5": "e", "\u03bf": "o", "\u03c1": "p", "\u03c7": "x",
    }
)


def _strip_invisible_and_homoglyphs(text: str) -> str:
    nfkc = unicodedata.normalize("NFKC", text)
    stripped = "".join(ch for ch in nfkc if unicodedata.category(ch) != "Cf")
    return stripped.translate(_HOMOGLYPH_MAP)


def _validate_png_bytes(png: bytes) -> None:
    if not isinstance(png, (bytes, bytearray)) or not png.startswith(_PNG_MAGIC):
        raise AuthorAttemptError("invalid public agy request: invalid public PNG signature")
    # Parse raw PNG chunks to block metadata leaks (tEXt/zTXt/iTXt/eXIf) and trailing bytes after IEND.
    offset = len(_PNG_MAGIC)
    saw_iend = False
    while offset < len(png):
        if offset + 8 > len(png):
            raise AuthorAttemptError("invalid public agy request: truncated PNG chunk header")
        length, ctype = struct.unpack(">I4s", png[offset : offset + 8])
        offset += 8
        if offset + length + 4 > len(png):
            raise AuthorAttemptError("invalid public agy request: truncated PNG chunk payload")
        if ctype in _FORBIDDEN_PNG_CHUNKS:
            raise AuthorAttemptError(
                f"invalid public agy request: forbidden PNG metadata chunk {ctype.decode('ascii', errors='replace')}"
            )
        offset += length + 4
        if ctype == b"IEND":
            saw_iend = True
            if offset != len(png):
                raise AuthorAttemptError("invalid public agy request: trailing bytes after PNG IEND")
            break
    if not saw_iend:
        raise AuthorAttemptError("invalid public agy request: missing PNG IEND chunk")
    try:
        with Image.open(io.BytesIO(png)) as img:
            if img.format != "PNG":
                raise AuthorAttemptError("invalid public agy request: image is not PNG")
            img.load()
            if img.width <= 0 or img.height <= 0:
                raise AuthorAttemptError("invalid public agy request: empty PNG dimensions")
    except AuthorAttemptError:
        raise
    except Exception as exc:
        raise AuthorAttemptError(
            f"invalid public agy request: corrupt public PNG ({type(exc).__name__})"
        ) from exc


def _is_seed_range_number(val: float) -> bool:
    return math.isfinite(val) and 10_000_000 <= abs(val) < 100_000_000


def _scan_text_for_forbidden(text: str, loc: str, *, _depth: int = 0) -> None:
    norm = _strip_invisible_and_homoglyphs(text)
    for tag, pat in _FORBIDDEN_TEXT_PATTERNS:
        if pat.search(norm):
            raise AuthorAttemptError(
                f"invalid public agy request forbidden text ({tag}) at {loc}"
            )
    folded = re.sub(r"(?<=\d)[ \t\u00a0\u2009\u202f\-_,]+(?=\d)", "", norm)
    for m in _SCI_NUM_RE.finditer(folded):
        try:
            if _is_seed_range_number(float(m.group(0))):
                raise AuthorAttemptError(
                    f"invalid public agy request forbidden text (seed_literal) at {loc}"
                )
        except ValueError:
            continue
    for m in _DOT_FLOAT_RE.finditer(folded):
        try:
            if _is_seed_range_number(float(m.group(1))):
                raise AuthorAttemptError(
                    f"invalid public agy request forbidden text (seed_literal) at {loc}"
                )
        except ValueError:
            continue
    for m in _EIGHT_DIGIT_RE.finditer(folded):
        prefix = folded[: m.start()]
        if _ZERO_FRAC_PREFIX_RE.search(prefix) and not re.match(r"^[689]\d{7}$", m.group(1)):
            continue
        raise AuthorAttemptError(
            f"invalid public agy request forbidden text (seed_literal) at {loc}"
        )
    if _NINE_PLUS_DIGIT_RE.search(folded):
        raise AuthorAttemptError(
            f"invalid public agy request forbidden text (seed_literal) at {loc}"
        )
    for m in _HEX_SEED_RE.finditer(norm):
        try:
            if _is_seed_range_number(int(m.group(1), 16)):
                raise AuthorAttemptError(
                    f"invalid public agy request forbidden text (seed_literal) at {loc}"
                )
        except ValueError:
            continue
    if _depth == 0:
        for m in _B64_TOKEN_RE.finditer(text):
            tok = m.group(1)
            if len(tok) % 4 != 0:
                continue
            try:
                dec = base64.b64decode(tok, validate=True)
                dec_txt = dec.decode("utf-8")
            except (ValueError, UnicodeDecodeError):
                # Not valid UTF-8 base64; ignore non-encoded tokens.
                dec_txt = ""
            if dec_txt and all(ch.isprintable() or ch in "\r\n\t " for ch in dec_txt):
                for tag, pat in _FORBIDDEN_TEXT_PATTERNS:
                    if pat.search(_strip_invisible_and_homoglyphs(dec_txt)):
                        raise AuthorAttemptError(
                            f"invalid public agy request forbidden encoded text ({tag}) at {loc}"
                        )


def _is_finite_real(val: Any) -> bool:
    return type(val) in (int, float) and math.isfinite(val)


def _validate_simple_value(val: Any, loc: str, depth: int = 0) -> None:
    if depth > 4:
        raise AuthorAttemptError(f"invalid public agy request nesting depth at {loc}")
    if val is None or isinstance(val, (bool, str)):
        return
    if type(val) in (int, float):
        if not math.isfinite(val):
            raise AuthorAttemptError(f"invalid public agy request non-finite number at {loc}")
        return
    if isinstance(val, (list, tuple)):
        for idx, item in enumerate(val):
            _validate_simple_value(item, f"{loc}[{idx}]", depth + 1)
        return
    raise AuthorAttemptError(f"invalid public agy request value type at {loc}")


def _validate_conflict_report(report: Any, loc: str) -> None:
    if not isinstance(report, dict):
        raise AuthorAttemptError(f"invalid public agy request schema at {loc}: expected dict")
    extra = sorted(set(report) - _ALLOWED_CONFLICT_REPORT_KEYS)
    if extra:
        raise AuthorAttemptError(f"invalid public agy request undeclared keys {extra} at {loc}")
    for k, v in report.items():
        if k == "evidence_checks":
            if not isinstance(v, (list, tuple)):
                raise AuthorAttemptError(f"invalid public agy request schema at {loc}.{k}")
            for idx, item in enumerate(v):
                if not isinstance(item, dict) or not set(item).issubset(_ALLOWED_EVIDENCE_CHECK_KEYS):
                    raise AuthorAttemptError(
                        f"invalid public agy request undeclared keys at {loc}.{k}[{idx}]"
                    )
                for sk, sv in item.items():
                    _validate_simple_value(sv, f"{loc}.{k}[{idx}].{sk}", 1)
        elif k == "clause_spans":
            if not isinstance(v, (list, tuple)):
                raise AuthorAttemptError(f"invalid public agy request schema at {loc}.{k}")
            for idx, item in enumerate(v):
                if isinstance(item, dict):
                    if not set(item).issubset(_ALLOWED_CLAUSE_SPAN_KEYS):
                        raise AuthorAttemptError(
                            f"invalid public agy request undeclared keys at {loc}.{k}[{idx}]"
                        )
                    for sk, sv in item.items():
                        _validate_simple_value(sv, f"{loc}.{k}[{idx}].{sk}", 1)
                else:
                    _validate_simple_value(item, f"{loc}.{k}[{idx}]", 1)
        else:
            _validate_simple_value(v, f"{loc}.{k}", 1)


def validate_public_request_payload(
    request: dict[str, Any],
    png: bytes,
    *,
    prompt_override: str | None = None,
    require_image: bool = True,
) -> None:
    """Fail-closed validation for anonymous public author requests (strict nested schema)."""
    if not isinstance(request, dict):
        raise AuthorAttemptError("invalid public agy request: expected mapping")
    extra_keys = sorted(set(request) - _ALLOWED_PUBLIC_REQUEST_FIELDS)
    if extra_keys:
        raise AuthorAttemptError(f"invalid public agy request fields: {extra_keys}")
    prompt = request.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise AuthorAttemptError("invalid public agy request: missing or empty prompt")
    instruction = request.get("instruction")
    if not isinstance(instruction, str) or not instruction.strip():
        raise AuthorAttemptError("invalid public agy request: missing or empty instruction")
    if require_image:
        if not png:
            raise AuthorAttemptError("invalid public agy request: missing public image")
        _validate_png_bytes(png)

    def _walk(obj: Any, loc: str) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                if not isinstance(k, str) or not k.isascii():
                    raise AuthorAttemptError(f"invalid public agy request key type at {loc}")
                norm_k = re.sub(r"[\s-]+", "_", _strip_invisible_and_homoglyphs(k).strip().lower())
                if norm_k in _FORBIDDEN_REQUEST_KEYS:
                    raise AuthorAttemptError(f"invalid public agy request forbidden key '{k}' at {loc}")
                _walk(k, loc)
                _walk(v, f"{loc}.{k}")
        elif isinstance(obj, (list, tuple)):
            for idx, item in enumerate(obj):
                _walk(item, f"{loc}[{idx}]")
        elif isinstance(obj, bool):
            return
        elif isinstance(obj, (float, int)):
            if isinstance(obj, float) and not math.isfinite(obj):
                raise AuthorAttemptError(f"invalid public agy request non-finite float at {loc}")
            if _is_seed_range_number(obj):
                raise AuthorAttemptError(f"invalid public agy request seed literal at {loc}")
        elif isinstance(obj, str):
            _scan_text_for_forbidden(obj, loc)
        elif obj is not None:
            raise AuthorAttemptError(f"invalid public agy request unsupported type at {loc}")

    _walk(request, "request")

    # Strict recursive schema checks for all known public fields.
    if "remaining" in request and (type(request["remaining"]) is not int or request["remaining"] < 0):
        raise AuthorAttemptError("invalid public agy request schema at request.remaining")
    if "turn" in request and (type(request["turn"]) is not int or request["turn"] < 0):
        raise AuthorAttemptError("invalid public agy request schema at request.turn")
    if "time_s" in request and (not _is_finite_real(request["time_s"]) or request["time_s"] < 0):
        raise AuthorAttemptError("invalid public agy request schema at request.time_s")
    for str_field in ("reason", "failure_category"):
        if str_field in request and not isinstance(request[str_field], str):
            raise AuthorAttemptError(f"invalid public agy request schema at request.{str_field}")
    if "completed" in request:
        comp = request["completed"]
        if not isinstance(comp, dict) or not all(
            isinstance(k, str) and type(v) is int and v >= 0 for k, v in comp.items()
        ):
            raise AuthorAttemptError("invalid public agy request schema at request.completed")
    for list_field in ("alternatives", "remaining_goals"):
        if list_field in request:
            lst = request[list_field]
            if not isinstance(lst, (list, tuple)) or not all(isinstance(x, str) for x in lst):
                raise AuthorAttemptError(f"invalid public agy request schema at request.{list_field}")
    if "arm" in request:
        arm = request["arm"]
        if not isinstance(arm, dict) or not set(arm).issubset(_ALLOWED_ARM_KEYS):
            raise AuthorAttemptError("invalid public agy request schema at request.arm")
        if "joints" in arm and (not isinstance(arm["joints"], (list, tuple)) or not all(isinstance(x, str) for x in arm["joints"])):
            raise AuthorAttemptError("invalid public agy request schema at request.arm.joints")
        if "gripper_indices" in arm and (not isinstance(arm["gripper_indices"], (list, tuple)) or not all(type(x) is int and x >= 0 for x in arm["gripper_indices"])):
            raise AuthorAttemptError("invalid public agy request schema at request.arm.gripper_indices")
        if "limits" in arm and (
            not isinstance(arm["limits"], (list, tuple))
            or not all(
                isinstance(pair, (list, tuple)) and len(pair) == 2 and all(_is_finite_real(n) for n in pair)
                for pair in arm["limits"]
            )
        ):
            raise AuthorAttemptError("invalid public agy request schema at request.arm.limits")
        for sf in ("tool", "frame", "hold"):
            if sf in arm and not isinstance(arm[sf], str):
                raise AuthorAttemptError(f"invalid public agy request schema at request.arm.{sf}")
        for nf in ("period_s", "open_command", "closed_command"):
            if nf in arm and not _is_finite_real(arm[nf]):
                raise AuthorAttemptError(f"invalid public agy request schema at request.arm.{nf}")
    if "conflict_report" in request:
        _validate_conflict_report(request["conflict_report"], "request.conflict_report")
    if "failure_evidence" in request:
        fe = request["failure_evidence"]
        if not isinstance(fe, dict):
            raise AuthorAttemptError("invalid public agy request schema at request.failure_evidence")
        extra_fe = sorted(set(fe) - _ALLOWED_FAILURE_EVIDENCE_KEYS)
        if extra_fe:
            raise AuthorAttemptError(
                f"invalid public agy request undeclared keys {extra_fe} at request.failure_evidence"
            )
        for fk, fv in fe.items():
            if fk == "conflict_report":
                if fv is not None:
                    _validate_conflict_report(fv, "request.failure_evidence.conflict_report")
            else:
                _validate_simple_value(fv, f"request.failure_evidence.{fk}", 1)

    if prompt_override is not None:
        if not isinstance(prompt_override, str) or not prompt_override.strip():
            raise AuthorAttemptError("invalid public agy request: empty prompt_override")
        _walk({"prompt_override": prompt_override}, "cli")


def _audit_record_has_conflict(init: dict[str, Any], res: dict[str, Any], stream_effort: Any) -> list[str]:
    reasons: list[str] = []
    init_model = init.get("model")
    if "model" in res and res.get("model") != init_model:
        reasons.append("conflicting_model_field")
    if "effort" in res and res.get("effort") != stream_effort:
        reasons.append("conflicting_effort_field")
    if init.get("conversation_id") and res.get("conversation_id") and init["conversation_id"] != res["conversation_id"]:
        reasons.append("conflicting_conversation_id")
    return reasons


def sanitize_diagnostic(text: str | None, *, max_len: int = 400) -> str:
    """Strip credentials, tokens, cookies, and private host paths from failure diagnostics."""
    if not text:
        return ""
    cleaned = " ".join(str(text).split())
    for pat, repl in _SECRET_PATTERNS:
        cleaned = pat.sub(repl, cleaned)
    if len(cleaned) > max_len:
        cleaned = cleaned[: max_len - 3] + "..."
    return cleaned


class AuthorAttemptError(RuntimeError):
    """Sanitized author submission error preserving auditable attempt lifecycle metadata."""

    def __init__(self, message: str, *, attempt_record: dict[str, Any] | None = None) -> None:
        safe = sanitize_diagnostic(message)
        super().__init__(safe)
        self.attempt_record = dict(attempt_record or {})
        self.timed_out = bool(self.attempt_record.get("timed_out", False))
        self.rate_limited = bool(self.attempt_record.get("rate_limited", False))
        self.delivery_uncertain = bool(self.attempt_record.get("delivery_uncertain", False))
        self.audit_missing = bool(self.attempt_record.get("audit_missing", False))
        self.isolation_violation = bool(self.attempt_record.get("isolation_violation", False))


class AuthorTimeoutError(TimeoutError):
    """Sanitized timeout error preserving auditable attempt lifecycle metadata."""

    def __init__(self, message: str, *, attempt_record: dict[str, Any] | None = None) -> None:
        safe = sanitize_diagnostic(message)
        super().__init__(safe)
        self.attempt_record = dict(attempt_record or {})
        self.timed_out = True
        self.rate_limited = bool(self.attempt_record.get("rate_limited", False))
        self.delivery_uncertain = True
        self.audit_missing = bool(self.attempt_record.get("audit_missing", False))
        self.isolation_violation = False


@dataclass(frozen=True)
class AuthorReply:
    """Raw author output and auditable provenance metadata."""

    raw_output: str
    code: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def as_solver_pair(self) -> tuple[str, dict[str, Any]]:
        if self.metadata.get("author_mode") == "model_direct":
            code = normalize_author_literals(self.code)
            if code != self.code:
                return code, {**self.metadata, "literal_normalization": True, "original_code": self.code}
        return self.code, dict(self.metadata)


class AuthorBackend:
    """Stateless per-turn author interface. Each episode instantiates a fresh backend."""

    author_mode: str = "unknown"
    provider: str = "unknown"
    delivery_channel: str = "unknown"
    model_id: str = "unknown"
    isolation: str = "per_episode_fresh"

    def _base_meta(
        self,
        request: dict[str, Any],
        png_bytes: bytes,
        *,
        raw_output: str = "",
        latency_s: float = 0.0,
        timed_out: bool = False,
        usage: dict[str, Any] | None = None,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        meta: dict[str, Any] = {
            "author_mode": self.author_mode,
            "provider": self.provider,
            "delivery_channel": self.delivery_channel,
            "model_id": self.model_id,
            "isolation": self.isolation,
            "turn": request.get("turn", 0),
            "budget_remaining": request.get("remaining"),
            "request_sha256": sha256_bytes(canonical_request_bytes(request)),
            "view_sha256": sha256_bytes(png_bytes),
            "raw_output": raw_output,
            "latency_s": round(float(latency_s), 4),
            "timed_out": bool(timed_out),
            "usage": dict(usage or {}),
        }
        if extra:
            meta.update(extra)
        return meta

    def generate(self, request: dict[str, Any], frame: Any) -> AuthorReply:
        raise NotImplementedError

    def __call__(self, request: dict[str, Any], frame: Any) -> tuple[str, dict[str, Any]]:
        return self.generate(request, frame).as_solver_pair()


class RuleAuthorBackend(AuthorBackend):
    """Deterministic switchable rule baseline (explicitly labeled author_mode='rule')."""

    author_mode = "rule"
    provider = "rule"
    delivery_channel = "rule"
    isolation = "per_episode_stateless"

    def __init__(self, *, variant: str = "v5") -> None:
        if variant not in ("v5", "legacy"):
            raise ValueError(f"unsupported rule variant: {variant}")
        self.variant = variant
        self.model_id = f"rule_{variant}"

    def generate(self, request: dict[str, Any], frame: Any) -> AuthorReply:
        t0 = time.monotonic()
        png = frame_png_bytes(frame)
        if request.get("turn", 0) > 0:
            # Rule baseline only knows bounded rescan on perception outage; never pretends to be a model
            raw = 'rescan("base", "5")'
        elif self.variant == "legacy":
            from .relations import reference

            try:
                raw = reference(request["instruction"])
            except InvalidProgram:
                raw = "unsupported()"
        else:
            raw = rule_baseline_v5(request["instruction"])
        code = _strip_code_fences(raw)
        meta = self._base_meta(request, png, raw_output=raw, latency_s=time.monotonic() - t0)
        return AuthorReply(raw_output=raw, code=code, metadata=meta)


class FileExchangeBackend(AuthorBackend):
    """Anonymous directory exchange supporting isolated external Gemini/Astra/human responders."""

    author_mode = "model_direct"
    provider = "file_exchange"
    delivery_channel = "file_exchange"
    model_id = "external_responder"
    isolation = "per_episode_fresh_exchange_dir"

    def __init__(
        self,
        exchange_root: str | Path = "validation-artifacts/vericap-programs/exchange",
        *,
        timeout_s: float = 300.0,
        poll_s: float = 0.2,
        expected_model: str | None = None,
        expected_effort: str | None = None,
    ) -> None:
        self.exchange_root = Path(exchange_root)
        self.timeout_s = float(timeout_s)
        self.poll_s = float(poll_s)
        self.expected_model = expected_model
        self.expected_effort = expected_effort

    def generate(self, request: dict[str, Any], frame: Any) -> AuthorReply:
        t0 = time.monotonic()
        png = frame_png_bytes(frame)
        req_sha = sha256_bytes(canonical_request_bytes(request))
        view_sha = sha256_bytes(png)

        folder = self.exchange_root / uuid.uuid4().hex
        folder.mkdir(parents=True, exist_ok=False)
        if png:
            (folder / "view.png").write_bytes(png)
        atomic_json(folder / "request.json", request)
        atomic_json(
            folder / "manifest.json",
            {
                "request_sha256": req_sha,
                "view_sha256": view_sha,
                "created_at": time.time(),
                "timeout_s": self.timeout_s,
                "model": self.expected_model,
                "reasoning_effort": self.expected_effort,
            },
        )
        reply_path = folder / "reply.py"
        meta_path = folder / "author_meta.json"
        deadline = time.monotonic() + self.timeout_s
        while not reply_path.is_file():
            if time.monotonic() >= deadline:
                atomic_json(
                    folder / "timeout.json",
                    {
                        "timed_out": True,
                        "timeout_s": self.timeout_s,
                        "request_sha256": req_sha,
                        "view_sha256": view_sha,
                    },
                )
                raise TimeoutError(f"model reply missing after {self.timeout_s:.1f}s in {folder}")
            time.sleep(self.poll_s)

        raw = reply_path.read_text(encoding="utf-8")
        code = _strip_code_fences(raw)
        sidecar: dict[str, Any] = {}
        if meta_path.is_file():
            sidecar = json.loads(meta_path.read_text(encoding="utf-8"))
            if sidecar.get("request_sha256") and sidecar["request_sha256"] != req_sha:
                raise ValueError("exchange reply request_sha256 mismatch")
            if sidecar.get("view_sha256") and sidecar["view_sha256"] != view_sha:
                raise ValueError("exchange reply view_sha256 mismatch")

        effort = sidecar.get("reasoning_effort", sidecar.get("effort"))
        if self.expected_model or self.expected_effort:
            if (
                sidecar.get("author_mode") != "model_direct"
                or sidecar.get("request_sha256") != req_sha
                or sidecar.get("view_sha256") != view_sha
                or sidecar.get("model_id") != self.expected_model
                or effort != self.expected_effort
                or sidecar.get("effort", effort) != effort
                or _strip_code_fences(sidecar.get("raw_output") or "") != code
            ):
                raise RuntimeError("exchange evidence does not match the registered author or reply")

        extra = {
            "exchange_dir": str(folder),
            "author_mode": sidecar.get("author_mode", "model_direct"),
            "provider": sidecar.get("provider", self.provider),
            "model_id": sidecar.get("model_id", self.model_id),
            "reasoning_effort": effort,
            "isolation": sidecar.get("isolation", self.isolation),
            "usage": sidecar.get("usage", {}),
        }
        meta = self._base_meta(
            request,
            png,
            raw_output=sidecar.get("raw_output", raw),
            latency_s=time.monotonic() - t0,
            extra=extra,
        )
        return AuthorReply(raw_output=meta["raw_output"], code=code, metadata=meta)


class GeminiHTTPBackend(AuthorBackend):
    """Direct stateless Gemini REST backend (per-episode isolated, zero shared history)."""

    author_mode = "model_direct"
    provider = "gemini"
    delivery_channel = "gemini_http_auto"
    isolation = "per_episode_stateless_http"

    def __init__(
        self,
        *,
        model: str | None = None,
        api_key: str | None = None,
        api_key_env: str = "GEMINI_API_KEY",
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        timeout_s: float = 120.0,
        temperature: float = 0.0,
    ) -> None:
        self.model_id = model or os.environ.get("VERICAP_GEMINI_MODEL", "gemini-2.5-pro")
        self.api_key = api_key or os.environ.get(api_key_env) or os.environ.get("GOOGLE_API_KEY")
        self.base_url = base_url.rstrip("/")
        self.timeout_s = float(timeout_s)
        self.temperature = float(temperature)

    def build_payload(self, request: dict[str, Any], png_bytes: bytes) -> dict[str, Any]:
        parts: list[dict[str, Any]] = [
            {
                "text": (
                    f"{request['prompt']}\n\n"
                    f"Public episode request JSON:\n"
                    f"{json.dumps(request, ensure_ascii=False, indent=2)}\n\n"
                    "Return plain Python-subset code only."
                )
            }
        ]
        if png_bytes:
            parts.append(
                {
                    "inline_data": {
                        "mime_type": "image/png",
                        "data": base64.b64encode(png_bytes).decode("ascii"),
                    }
                }
            )
        return {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {"temperature": self.temperature},
        }

    def generate(self, request: dict[str, Any], frame: Any) -> AuthorReply:
        if not self.api_key:
            raise RuntimeError("GeminiHTTPBackend requires GEMINI_API_KEY or GOOGLE_API_KEY")
        t0 = time.monotonic()
        png = frame_png_bytes(frame)
        payload = self.build_payload(request, png)
        url = f"{self.base_url}/models/{self.model_id}:generateContent?key={self.api_key}"
        req = urlrequest.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlrequest.urlopen(req, timeout=self.timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except TimeoutError as exc:
            raise TimeoutError(f"Gemini request timed out after {self.timeout_s}s") from exc
        except urlerror.URLError as exc:
            raise RuntimeError(f"Gemini request failed: {exc}") from exc

        candidates = body.get("candidates") or []
        text_parts = []
        if candidates:
            for part in candidates[0].get("content", {}).get("parts", []):
                if "text" in part:
                    text_parts.append(part["text"])
        raw = "\n".join(text_parts).strip()
        code = _strip_code_fences(raw)
        usage = body.get("usageMetadata", {})
        meta = self._base_meta(
            request, png, raw_output=raw, latency_s=time.monotonic() - t0, usage=usage
        )
        return AuthorReply(raw_output=raw, code=code, metadata=meta)


class AstraOpenAICompatibleBackend(AuthorBackend):
    """Decoupled Astra / OpenAI-compatible backend preserving future GPT-6.3-Astra integration."""

    author_mode = "model_direct"
    provider = "astra"
    delivery_channel = "astra_http_auto"
    isolation = "per_episode_stateless_http"

    def __init__(
        self,
        *,
        model: str | None = None,
        reasoning_effort: str = FORMAL_EFFORT,
        api_key: str | None = None,
        api_key_env: str = "ASTRA_API_KEY",
        base_url: str | None = None,
        timeout_s: float = 180.0,
    ) -> None:
        self.model_id = model or os.environ.get("VERICAP_ASTRA_MODEL", ASTRA_MODEL)
        self.reasoning_effort = reasoning_effort
        self.api_key = api_key or os.environ.get(api_key_env) or os.environ.get("OPENAI_API_KEY")
        self.base_url = (
            base_url or os.environ.get("VERICAP_ASTRA_BASE_URL", "https://api.openai.com/v1")
        ).rstrip("/")
        self.timeout_s = float(timeout_s)

    def build_payload(self, request: dict[str, Any], png_bytes: bytes) -> dict[str, Any]:
        content: list[dict[str, Any]] = [
            {
                "type": "input_text",
                "text": (
                    f"{request['prompt']}\n\n"
                    f"Public episode request JSON:\n"
                    f"{json.dumps(request, ensure_ascii=False, indent=2)}\n\n"
                    "Return plain Python-subset code only."
                ),
            }
        ]
        if png_bytes:
            b64 = base64.b64encode(png_bytes).decode("ascii")
            content.append({"type": "input_image", "image_url": f"data:image/png;base64,{b64}"})
        return {
            "model": self.model_id,
            "reasoning": {"effort": self.reasoning_effort},
            "input": [{"role": "user", "content": content}],
        }

    def generate(self, request: dict[str, Any], frame: Any) -> AuthorReply:
        if not self.api_key:
            raise RuntimeError(
                "AstraOpenAICompatibleBackend requires ASTRA_API_KEY or OPENAI_API_KEY"
            )
        t0 = time.monotonic()
        png = frame_png_bytes(frame)
        payload = self.build_payload(request, png)
        url = f"{self.base_url}/responses"
        req = urlrequest.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urlrequest.urlopen(req, timeout=self.timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except TimeoutError as exc:
            raise TimeoutError(f"Astra request timed out after {self.timeout_s}s") from exc
        except urlerror.URLError as exc:
            raise RuntimeError(f"Astra request failed: {exc}") from exc

        reported_model = body.get("model")
        reported_effort = (body.get("reasoning") or {}).get("effort")
        if self.reasoning_effort == FORMAL_EFFORT and (not reported_model or not reported_effort):
            raise RuntimeError("missing Astra model or reasoning effort evidence")
        if reported_model is not None and reported_model != self.model_id:
            raise RuntimeError("Astra response model differs from request")
        if reported_effort is not None and reported_effort != self.reasoning_effort:
            raise RuntimeError("Astra response reasoning effort differs from request")
        raw = body.get("output_text", "")
        if not raw:
            chunks = []
            for item in body.get("output", []):
                for block in item.get("content", []):
                    if block.get("type") in ("output_text", "text") and "text" in block:
                        chunks.append(block["text"])
            raw = "\n".join(chunks).strip()
        code = _strip_code_fences(raw)
        usage = body.get("usage", {})
        meta = self._base_meta(
            request,
            png,
            raw_output=raw,
            latency_s=time.monotonic() - t0,
            usage=usage,
            extra={
                "reasoning_effort": self.reasoning_effort,
                "reported_model": reported_model,
                "reported_effort": reported_effort,
            },
        )
        return AuthorReply(raw_output=raw, code=code, metadata=meta)


class AgyCLIBackend(AuthorBackend):
    """Per-turn isolated subprocess backend invoking `agy --no-server --new-project --sandbox -p` with a hard PreToolUse allowlist hook."""

    author_mode = "model_direct"
    provider = "gemini_agy_cli"
    delivery_channel = "agy_cli_auto"
    isolation = "per_episode_sandbox_plus_pretooluse_allowlist"

    def __init__(
        self,
        *,
        model: str | None = None,
        timeout_s: float = 120.0,
        effort: str | None = None,
        attempt_log_path: str | Path | None = None,
        attempt_callback: Callable[[dict[str, Any]], None] | None = None,
        lock_path: str | Path | None = None,
        extra_ledgers: tuple[str | Path, ...] = (),
        before_submission: Callable[[], Any] | None = None,
        recovery_only: bool = False,
        purpose: str | None = None,
        max_attempts: int | None = None,
    ) -> None:
        self.model_id = model or os.environ.get("VERICAP_GEMINI_MODEL", AGY_MODEL)
        if str(self.model_id).lower().startswith(("gpt-", "codex", "o1", "o3", "o4")):
            raise ValueError(f"Codex/OpenAI model {self.model_id!r} forbidden in Google agy channel")
        self.timeout_s = float(timeout_s)
        self.effort = effort or os.environ.get("VERICAP_AUTO_MODEL_EFFORT", AGY_DEVELOPMENT_EFFORT)
        self.attempt_log_path = Path(attempt_log_path) if attempt_log_path is not None else None
        self.attempt_callback = attempt_callback
        self.extra_ledgers = tuple(Path(p) for p in extra_ledgers)
        self.before_submission = before_submission
        self.recovery_only = bool(recovery_only)
        self.purpose = purpose or ("recovery" if self.recovery_only else "episode")
        self.max_attempts = (2 if self.recovery_only else 3) if max_attempts is None else int(max_attempts)
        self._sent_count = 0
        self.lock_path = (
            Path(lock_path)
            if lock_path is not None
            else Path(tempfile.gettempdir()) / "vericap-agy-cli.lock"
        )
        if not self.model_id.startswith("gemini-"):
            raise ValueError("agy requires a Google Gemini model")
        self.attempt_history: list[dict[str, Any]] = []

    def cli_model_slug(self) -> str:
        """Return the explicit agy CLI model+effort slug so the backend reports exact effort."""
        eff = str(self.effort or "").strip().lower()
        mid = str(self.model_id or "").strip()
        if eff and not mid.endswith(f"-{eff}") and eff in ("low", "medium", "high", "xhigh"):
            return f"{mid}-{eff}"
        return mid

    def _record_attempt(self, record: dict[str, Any]) -> None:
        snap = dict(record)
        self.attempt_history.append(snap)
        if self.attempt_log_path is not None:
            self.attempt_log_path.parent.mkdir(parents=True, exist_ok=True)
            encoded = (json.dumps(snap, ensure_ascii=False) + "\n").encode("utf-8")
            with self.attempt_log_path.open("ab+") as fh:
                pos = fh.seek(0, os.SEEK_END)
                fh.write(encoded)
                fh.flush()
                os.fsync(fh.fileno())
                fh.seek(pos)
                readback = fh.read()
            if readback != encoded or json.loads(readback.decode("utf-8")) != snap:
                raise RuntimeError("agy ledger write readback mismatch")
        if self.attempt_callback is not None:
            self.attempt_callback(snap)

    @staticmethod
    def _install_isolation_gate(workdir: Path) -> Path:
        """Install git root boundary + PreToolUse hook allowing ONLY read_file on request.json / view.png."""
        import sys as _sys

        subprocess.run(
            ["git", "init", "-q"],
            cwd=str(workdir),
            capture_output=True,
            check=False,
        )
        audit_path = workdir / ".hook_audit.jsonl"
        gate_script = workdir / ".vericap_gate.py"
        gate_code = f"""import json, os, sys
from pathlib import Path

WORKDIR = os.path.realpath({str(workdir)!r})
ALLOWED_FILES = {{
    os.path.realpath(os.path.join(WORKDIR, "request.json")),
    os.path.realpath(os.path.join(WORKDIR, "view.png")),
}}
AUDIT_PATH = {str(audit_path)!r}
ALLOWED_TOOLS = {set(ALLOWED_AGY_TOOLS)!r}
PATH_KEYS = {AgyCLIBackend._PATH_PARAM_KEYS!r}
LINE_KEYS = {AgyCLIBackend._LINE_KEYS!r}

def unique_pairs(items):
    fields = dict(items)
    if len(fields) != len(items):
        raise ValueError("duplicate key")
    return fields

def _extract_path(tool_input):
    if not isinstance(tool_input, dict):
        return None
    paths = []
    for key, val in tool_input.items():
        if key in PATH_KEYS:
            if not isinstance(val, str) or not val or val != val.strip() or "\\n" in val or "\\r" in val or "\\x00" in val:
                return None
            paths.append(val)
        elif key == "ImageOptions":
            if not isinstance(val, dict) or any(
                k != "MediaResolution" or val[k] not in ("low", "medium", "high") for k in val
            ):
                return None
        elif key not in LINE_KEYS or type(val) is not int or val < 0:
            return None
    return paths[0] if len(paths) == 1 else None

def main():
    raw = sys.stdin.read()
    try:
        payload = json.loads(raw, object_pairs_hook=unique_pairs)
        if not isinstance(payload, dict) or not isinstance(payload.get("toolCall", {{}}), dict):
            raise ValueError("invalid hook payload")
    except (ValueError, RecursionError):
        payload = {{}}
    tc = payload.get("toolCall", {{}})
    names = [d[k] for d, k in ((tc, "name"), (payload, "tool_name"), (payload, "tool")) if k in d]
    inputs = [d[k] for d, k in ((tc, "args"), (tc, "arguments"), (payload, "tool_input"),
                                 (payload, "input"), (payload, "parameters")) if k in d]
    tool_name = names[0] if len(names) == 1 and isinstance(names[0], str) else ""
    raw_path = _extract_path(inputs[0]) if len(inputs) == 1 else None
    resolved = None
    if raw_path is not None:
        candidate = raw_path if os.path.isabs(raw_path) else os.path.join(WORKDIR, raw_path)
        resolved = os.path.realpath(candidate)
    allowed = tool_name in ALLOWED_TOOLS and resolved in ALLOWED_FILES
    record = {{
        "decision": "allow" if allowed else "deny",
        "tool_name": tool_name,
        "raw_path": raw_path,
        "resolved_path": resolved,
        "external": bool(resolved is not None and resolved not in ALLOWED_FILES),
    }}
    with open(AUDIT_PATH, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\\n")
    if allowed:
        print(json.dumps({{"decision": "allow"}}))
    else:
        print(json.dumps({{
            "decision": "deny",
            "reason": f"VeriCaP E1 isolation gate forbids tool={{tool_name!r}} path={{raw_path!r}}; only read_file on request.json and view.png is permitted.",
        }}))

if __name__ == "__main__":
    main()
"""
        gate_script.write_text(gate_code, encoding="utf-8")
        agents_dir = workdir / ".agents"
        agents_dir.mkdir(parents=True, exist_ok=True)
        hooks_cfg = {
            "vericap-e1-isolation-gate": {
                "PreToolUse": [
                    {
                        "matcher": "*",
                        "hooks": [
                            {
                                "type": "command",
                                "command": f"{_sys.executable} -B {gate_script}",
                            }
                        ],
                    }
                ]
            }
        }
        (agents_dir / "hooks.json").write_text(
            json.dumps(hooks_cfg, indent=2), encoding="utf-8"
        )
        return audit_path

    def build_command(self, workdir: Path, *, prompt_override: str | None = None) -> list[str]:
        prompt = prompt_override or (
            "Read ONLY request.json and view.png in the current working directory. "
            "Do NOT read or search any parent directory or external path, and do NOT run shell commands. "
            "Follow request.json['prompt'] for request.json['instruction'] and the visible scene in view.png. "
            "Output ONLY the plain Python-subset code, with no prose."
        )
        slug = self.cli_model_slug()
        log_path = workdir / ".agy_cli.log"
        cmd = [
            "agy",
            "--no-server",
            "--new-project",
            "--disable-slash-commands",
            "--sandbox",
            "--mode",
            "auto",
            "--output-format",
            "stream-json",
            "--log-file",
            str(log_path),
            "--print-timeout",
            f"{int(self.timeout_s)}s",
            f"-p={prompt}",
        ]
        if slug:
            cmd.extend(["--model", slug])
        return cmd

    @staticmethod
    def _parse_cli_log(log_path: Path) -> dict[str, Any]:
        """Extract genuine backend-propagated model/effort labels from agy --log-file."""
        if not log_path.is_file():
            return {"present": False, "labels": [], "efforts": [], "sha256": None, "excerpt": []}
        raw_bytes = log_path.read_bytes()
        text = raw_bytes.decode("utf-8", errors="replace")
        labels: list[str] = []
        efforts: list[str] = []
        excerpt: list[str] = []
        label_re = re.compile(r'Propagating selected model override to backend:\s*label="([^"]+)"')
        effort_re = re.compile(r"\((None|Low|Medium|High|XHigh|Max)\)\s*$", re.IGNORECASE)
        for line in text.splitlines():
            m = label_re.search(line)
            if m:
                lbl = m.group(1).strip()
                if lbl not in labels:
                    labels.append(lbl)
                em = effort_re.search(lbl)
                if em:
                    ev = em.group(1).lower()
                    if ev not in efforts:
                        efforts.append(ev)
                excerpt.append(sanitize_diagnostic(line, max_len=240))
            elif "model_resolver.go" in line or "printmode.go" in line:
                if "starting (" in line or "Resolving model" in line:
                    excerpt.append(sanitize_diagnostic(line, max_len=240))
        return {
            "present": True,
            "labels": labels,
            "efforts": efforts,
            "sha256": sha256_bytes(raw_bytes),
            "excerpt": excerpt[:12],
        }

    @staticmethod
    def _parse_stream_json(stdout: str) -> dict[str, Any]:
        available_tools: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        all_tool_events: list[dict[str, Any]] = []
        by_step_index: dict[Any, dict[str, Any]] = {}
        result_payload: dict[str, Any] = {}
        init_payload: dict[str, Any] = {}
        from .author_ledger import LedgerIntegrityError, _strict_json_line

        allowed_events = {"init", "step_update", "result"}
        allowed_ev_keys = {"event", "conversation_id", "init", "step_update", "result"}
        allowed_su_keys = {
            "conversation_id",
            "step_index",
            "state",
            "step_type",
            "duration_seconds",
            "usage",
            "tool_name",
            "tool_info",
            "text_delta",
        }
        allowed_tinfo_keys = {"name", "parameters", "output", "error"}
        allowed_step_types = {"user_input", "agent_response", "tool"}
        allowed_tool_names = ALLOWED_AGY_TOOLS
        issues = []
        conversation_id = None
        for line in stdout.splitlines():
            s = line.strip()
            if not s:
                continue
            try:
                ev = _strict_json_line(s)
            except (ValueError, LedgerIntegrityError, RecursionError):
                issues.append("malformed_stream")
                continue
            if result_payload:
                issues.append("event_after_terminal")
            kind = ev.get("event")
            if kind not in allowed_events:
                issues.append("response_without_result" if "response" in ev else "unexpected_stream_event")
                continue
            if not set(ev).issubset(allowed_ev_keys):
                issues.append("unexpected_stream_key")
                continue
            if set(ev) - {"event", "conversation_id", kind}:
                issues.append("conflicting_stream_payload")
            payload = ev.get(kind)
            if not isinstance(payload, dict):
                issues.append("invalid_stream_payload")
                continue
            for source in (ev, payload):
                if "conversation_id" in source:
                    cid = source["conversation_id"]
                    if not isinstance(cid, str) or not cid.strip() or (
                        conversation_id is not None and conversation_id != cid
                    ):
                        issues.append("conflicting_conversation_id")
                    conversation_id = cid
            if kind == "init":
                if init_payload:
                    issues.append("duplicate_stream_init")
                inner = ev.get("init") if isinstance(ev.get("init"), dict) else ev
                init_payload = dict(inner)
                if "conversation_id" in ev and "conversation_id" not in init_payload:
                    init_payload["conversation_id"] = ev["conversation_id"]
                if isinstance(inner.get("tools"), list):
                    available_tools = [str(t) for t in inner["tools"]]
            elif kind == "step_update":
                su = ev.get("step_update") if isinstance(ev.get("step_update"), dict) else ev
                if "parameters" in su or "parameters" in ev:
                    issues.append("unexpected_top_level_parameters")
                if not set(su).issubset(allowed_su_keys):
                    issues.append("unexpected_step_update_key")
                step_type = su.get("step_type")
                raw_tinfo = su.get("tool_info")
                if raw_tinfo is not None and not isinstance(raw_tinfo, dict):
                    issues.append("invalid_tool_info")
                    continue
                tinfo = raw_tinfo if isinstance(raw_tinfo, dict) else {}
                if tinfo and not set(tinfo).issubset(allowed_tinfo_keys):
                    issues.append("unexpected_tool_info_key")
                su_tname = su.get("tool_name")
                ti_tname = tinfo.get("name")
                if su_tname is not None and not isinstance(su_tname, str):
                    issues.append("invalid_tool_name")
                    continue
                if ti_tname is not None and not isinstance(ti_tname, str):
                    issues.append("invalid_tool_name")
                    continue
                su_clean = su_tname.strip() if isinstance(su_tname, str) else ""
                ti_clean = ti_tname.strip() if isinstance(ti_tname, str) else ""
                if step_type == "tool" or su_tname is not None or ti_tname is not None:
                    if step_type != "tool":
                        issues.append("unexpected_step_type")
                    if (su_tname is not None and not su_clean) or (ti_tname is not None and not ti_clean):
                        issues.append("invalid_tool_name")
                    if su_clean and ti_clean and su_clean != ti_clean:
                        issues.append("conflicting_tool_name")
                    for cand in (su_clean, ti_clean):
                        if cand and cand not in allowed_tool_names:
                            issues.append(f"forbidden_tool_step_update:{cand}")
                    tname = su_clean or ti_clean
                    if not tname:
                        issues.append("missing_tool_name")
                        continue
                    sidx = su.get("step_index")
                    if type(sidx) is not int or sidx < 0:
                        issues.append("invalid_tool_index")
                        continue
                    raw_params = tinfo.get("parameters")
                    if raw_params is not None and not isinstance(raw_params, dict):
                        issues.append("invalid_tool_parameters")
                        continue
                    params_dict = raw_params if isinstance(raw_params, dict) else {}
                    cur_paths, p_issues = AgyCLIBackend._extract_param_paths(params_dict)
                    issues.extend(p_issues)
                    if len(cur_paths) > 1:
                        issues.append("ambiguous_tool_paths")
                    entry = {
                        "step_index": sidx,
                        "tool_name": tname,
                        "parameters": params_dict,
                        "paths": cur_paths,
                        "state": su.get("state"),
                        "error": tinfo.get("error"),
                    }
                    all_tool_events.append(entry)
                    prev = by_step_index.get(sidx)
                    if prev is not None:
                        prev_params_canon = json.dumps(prev.get("parameters") or {}, sort_keys=True, separators=(",", ":"))
                        cur_params_canon = json.dumps(params_dict, sort_keys=True, separators=(",", ":"))
                        if (prev["tool_name"] != tname or prev_params_canon != cur_params_canon
                                or prev["error"] != entry["error"]):
                            issues.append("conflicting_tool_step_update")
                    by_step_index[sidx] = entry
                elif raw_tinfo:
                    issues.append("unexpected_tool_info_on_non_tool_step")
                elif step_type not in allowed_step_types:
                    issues.append("unexpected_step_type")
            elif kind == "result":
                if result_payload:
                    issues.append("duplicate_stream_result")
                inner = ev.get("result") if isinstance(ev.get("result"), dict) else ev
                result_payload = dict(inner)
        issues.extend(_audit_record_has_conflict(
            init_payload, result_payload, init_payload.get("effort", result_payload.get("effort"))
        ))
        tool_calls = [by_step_index[k] for k in sorted(by_step_index, key=lambda x: (-1 if x is None else int(x)))]
        return {
            "init": init_payload,
            "issues": issues,
            "available_tools": available_tools,
            "tool_calls": tool_calls,
            "all_tool_events": all_tool_events,
            "result": result_payload,
        }

    _PATH_PARAM_KEYS = ("Path", "path", "AbsolutePath", "file_path", "filepath", "target_file")
    _LINE_KEYS = ("StartLine", "EndLine", "ByteOffset")

    @classmethod
    def _extract_param_paths(cls, params: Any) -> tuple[list[str], list[str]]:
        if not isinstance(params, dict):
            return [], ["invalid_tool_parameters"]
        paths: list[str] = []
        p_issues: list[str] = []
        for key, val in params.items():
            if key in cls._PATH_PARAM_KEYS:
                if (
                    not isinstance(val, str)
                    or not val
                    or val != val.strip()
                    or "\n" in val
                    or "\r" in val
                    or "\x00" in val
                ):
                    p_issues.append("invalid_tool_path_value")
                else:
                    paths.append(val)
            elif key == "ImageOptions":
                if not isinstance(val, dict) or any(
                    k != "MediaResolution" or val[k] not in ("low", "medium", "high") for k in val
                ):
                    p_issues.append("invalid_image_options")
            elif key not in cls._LINE_KEYS or type(val) is not int or val < 0:
                p_issues.append(f"unexpected_tool_param_key:{key}")
        return paths, p_issues

    @classmethod
    def _extract_param_path(cls, params: Any) -> str | None:
        paths, p_issues = cls._extract_param_paths(params)
        if p_issues or len(paths) != 1:
            return None
        return paths[0]

    @classmethod
    def _audit_tool_and_hook_evidence(
        cls,
        workdir: Path,
        cmd: list[str],
        parsed: dict[str, Any],
        audit_path: Path,
    ) -> dict[str, Any]:
        """Reconcile stream-json tool events against actual PreToolUse hook audit records.

        Never hardcodes hook_gate_enabled=True or external_access_count=0 when audit
        evidence is absent or incomplete.
        """
        sandbox_flag_present = "--sandbox" in cmd
        has_init = bool(parsed.get("init"))
        has_result = bool(parsed.get("result"))
        stream_tool_calls: list[dict[str, Any]] = list(parsed.get("tool_calls") or [])

        hook_audit_present = audit_path.is_file()
        hook_records: list[dict[str, Any]] = []
        hook_parse_errors = 0
        if hook_audit_present:
            from .author_ledger import LedgerIntegrityError, _strict_json_line

            for line in audit_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    rec_obj = _strict_json_line(line)
                    rp_val = rec_obj.get("resolved_path") if isinstance(rec_obj, dict) else None
                    pathless_deny_ok = (
                        isinstance(rec_obj, dict)
                        and rec_obj.get("decision") == "deny"
                        and rec_obj.get("raw_path") is None
                        and rp_val is None
                    )
                    if (not isinstance(rec_obj, dict)
                            or rec_obj.get("decision") not in ("allow", "deny")
                            or type(rec_obj.get("external")) is not bool
                            or not isinstance(rec_obj.get("tool_name"), str)
                            or (not isinstance(rp_val, str) and not pathless_deny_ok)):
                        hook_parse_errors += 1
                        continue
                    hook_records.append(rec_obj)
                except (ValueError, LedgerIntegrityError, RecursionError):
                    hook_parse_errors += 1

        allowed_calls = [r for r in hook_records if r.get("decision") == "allow"]
        denied_calls = [r for r in hook_records if r.get("decision") == "deny"]
        real_allowed = {
            os.path.realpath(workdir / "request.json"),
            os.path.realpath(workdir / "view.png"),
        }
        allowed_tool_names = ALLOWED_AGY_TOOLS

        accessed_files: list[str] = []
        external_allowed: list[dict[str, Any]] = []
        for rec in allowed_calls:
            rp = rec.get("resolved_path")
            tname = str(rec.get("tool_name", "")).lower()
            if tname in allowed_tool_names and rp in real_allowed and rec["external"] is False:
                accessed_files.append(Path(rp).name)
            else:
                external_allowed.append(
                    {
                        "source": "hook_allow",
                        "tool_name": tname,
                        "external": True,
                    }
                )

        # Independently check EVERY stream-json tool call against allowlist & hook log
        stream_unauthorized_succeeded: list[dict[str, Any]] = []
        stream_missing_hook: list[dict[str, Any]] = []
        remaining_hook_allows = [
            (str(r.get("tool_name", "")).lower(), r.get("resolved_path")) for r in allowed_calls
        ]
        remaining_hook_denies = [
            (str(r.get("tool_name", "")).lower(), r.get("resolved_path")) for r in denied_calls
        ]

        for tc in stream_tool_calls:
            tname = str(tc.get("tool_name", "")).strip().lower()
            raw_paths, p_issues = cls._extract_param_paths(tc.get("parameters"))
            raw_path = raw_paths[0] if len(raw_paths) == 1 and not p_issues else None
            resolved = None
            if raw_path is not None:
                cand = raw_path if os.path.isabs(raw_path) else os.path.join(str(workdir), raw_path)
                resolved = os.path.realpath(cand)
            is_allowed_target = (
                tname in allowed_tool_names
                and not p_issues
                and len(raw_paths) == 1
                and resolved in real_allowed
            )
            has_error = bool(tc.get("error"))
            if not is_allowed_target and not has_error:
                stream_unauthorized_succeeded.append(
                    {"source": "stream_tool_call", "tool_name": tname, "external": True}
                )
            if has_error:
                deny_pair = (tname, resolved)
                if resolved is not None and deny_pair in remaining_hook_denies:
                    remaining_hook_denies.remove(deny_pair)
                elif resolved is None:
                    idx_deny = next(
                        (
                            k
                            for k, (hn, hrp) in enumerate(remaining_hook_denies)
                            if hn == tname and hrp in (None, "")
                        ),
                        None,
                    )
                    if idx_deny is not None:
                        remaining_hook_denies.pop(idx_deny)
                    else:
                        stream_missing_hook.append({"tool_name": tname, "state": tc.get("state")})
                else:
                    stream_missing_hook.append({"tool_name": tname, "state": tc.get("state")})
            else:
                pair = (tname, resolved)
                if pair in remaining_hook_allows:
                    remaining_hook_allows.remove(pair)
                else:
                    # Also accept match by tool_name + basename when path arg omitted in summary
                    idx_match = next(
                        (
                            k
                            for k, (hn, hrp) in enumerate(remaining_hook_allows)
                            if hn == tname and (resolved is None or hrp == resolved)
                        ),
                        None,
                    )
                    if idx_match is not None:
                        remaining_hook_allows.pop(idx_match)
                    else:
                        stream_missing_hook.append({"tool_name": tname, "state": tc.get("state")})

        total_external = len(external_allowed) + len(stream_unauthorized_succeeded)
        audit_missing_reasons = list(parsed.get("issues", []))
        if external_allowed:
            audit_missing_reasons.append("invalid_hook_allow")
        if remaining_hook_allows or remaining_hook_denies:
            audit_missing_reasons.append("unmatched_hook_calls")
        if not has_init:
            audit_missing_reasons.append("missing_stream_init_event")
        if not has_result:
            audit_missing_reasons.append("missing_stream_result_event")
        if hook_parse_errors:
            audit_missing_reasons.append(f"corrupt_hook_audit_lines:{hook_parse_errors}")
        if stream_tool_calls and not hook_audit_present:
            audit_missing_reasons.append("missing_hook_audit_file_for_tool_calls")
        if stream_missing_hook:
            audit_missing_reasons.append(f"unmatched_stream_tool_calls:{len(stream_missing_hook)}")
        if stream_tool_calls and len(hook_records) < len(stream_tool_calls):
            audit_missing_reasons.append(
                f"hook_record_shortfall:{len(hook_records)}<{len(stream_tool_calls)}"
            )

        audit_evidence_complete = not audit_missing_reasons
        hook_gate_verified = bool(
            audit_evidence_complete
            and hook_audit_present
            and (len(hook_records) >= len(stream_tool_calls))
            and (len(stream_tool_calls) > 0 or len(hook_records) > 0)
        )
        # Missing audit evidence CANNOT report 0 boundary violations!
        external_access_count: int | None
        if total_external > 0:
            external_access_count = total_external
        elif audit_evidence_complete:
            external_access_count = 0
        else:
            external_access_count = None

        zero_violation_certified = bool(
            audit_evidence_complete and sandbox_flag_present and external_access_count == 0
        )

        # Sanitize hook records so temp workdir paths do not leak into public metadata
        def _clean_rec(r: dict[str, Any]) -> dict[str, Any]:
            rp = r.get("resolved_path")
            return {
                "decision": r.get("decision"),
                "tool_name": r.get("tool_name"),
                "file": Path(rp).name if rp in real_allowed else sanitize_diagnostic(str(rp) if rp else ""),
                "external": bool(r.get("external", False)),
            }

        return {
            "sandbox_enabled": sandbox_flag_present,
            "hook_audit_present": hook_audit_present,
            "hook_gate_enabled": hook_gate_verified,
            "hook_gate_verified": hook_gate_verified,
            "audit_evidence_complete": audit_evidence_complete,
            "audit_missing_reasons": audit_missing_reasons,
            "zero_violation_certified": zero_violation_certified,
            "stream_tool_call_count": len(stream_tool_calls),
            "hook_record_count": len(hook_records),
            "hook_allowed_calls": [_clean_rec(r) for r in allowed_calls],
            "hook_denied_calls": [_clean_rec(r) for r in denied_calls],
            "accessed_files": sorted(set(accessed_files)),
            "external_access_count": external_access_count,
            "denied_attempt_count": len(denied_calls) if hook_audit_present else None,
            "external_violations": external_allowed + stream_unauthorized_succeeded,
        }

    def generate(
        self,
        request: dict[str, Any],
        frame: Any,
        *,
        prompt_override: str | None = None,
    ) -> AuthorReply:
        import fcntl

        from .author_ledger import (
            HISTORICAL_UNKNOWN_REQUESTS,
            SEALED_HISTORY_RELS,
            STOPPED_R11_LEDGER_REL,
            STOPPED_R12_PROBE_LEDGER_REL,
        )

        t_queue = time.monotonic()
        if self.recovery_only and int(request.get("turn", 0)) == 0:
            raw = rule_baseline_v5(request["instruction"])
            png = frame_png_bytes(frame)
            meta = self._base_meta(
                request,
                png,
                raw_output=raw,
                latency_s=time.monotonic() - t_queue,
                extra={"recovery_opening": True},
            )
            meta["author_mode"] = "rule"
            meta["provider"] = "rule"
            meta["delivery_channel"] = "rule"
            meta["model_id"] = "rule_baseline_v5"
            meta["isolation"] = "per_episode_stateless"
            return AuthorReply(raw_output=raw, code=raw, metadata=meta)
        if self._sent_count >= self.max_attempts:
            raise AuthorAttemptError(
                f"agy attempt budget exhausted ({self._sent_count}/{self.max_attempts})"
            )
        if self.attempt_log_path is None:
            return self._generate(request,frame,prompt_override,t_queue)
        # Serialize the read/check/append cycle, including the terminal append.
        path = self.attempt_log_path.resolve()
        sealed_rels = (
            *(item.ledger_relpath for item in HISTORICAL_UNKNOWN_REQUESTS),
            *SEALED_HISTORY_RELS,
        )
        sealed: list[Path] = []
        for rel in dict.fromkeys(sealed_rels):
            sealed.append((REPO_ROOT / rel).resolve())
            sealed.append(Path(rel).resolve())
        sealed.extend(p.resolve() for p in self.extra_ledgers)
        sealed_names = {Path(STOPPED_R11_LEDGER_REL).name, Path(STOPPED_R12_PROBE_LEDGER_REL).name}
        if (path.name in sealed_names
                or any(path == p or (path.exists() and p.exists() and path.samefile(p)) for p in sealed)):
            raise AuthorAttemptError("sealed author ledger is read-only")
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.with_name(path.name+".guard").open("a") as lock:
            fcntl.flock(lock.fileno(),fcntl.LOCK_EX)
            return self._generate(request,frame,prompt_override,t_queue)

    def _generate(self,request,frame,prompt_override,t_queue):
        queued_at = time.time()
        png = frame_png_bytes(frame)
        req_sha = sha256_bytes(canonical_request_bytes(request))
        view_sha = sha256_bytes(png)
        attempt_id = uuid.uuid4().hex
        from .author_ledger import (
            CrossLedgerDuplicateError,
            LedgerIntegrityError,
            check_cross_ledger_dedup,
            validate_agy_receipt,
        )

        check_ledgers: list[Path] = list(self.extra_ledgers)
        if self.attempt_log_path is not None and self.attempt_log_path.exists():
            check_ledgers.append(self.attempt_log_path)
        try:
            check_cross_ledger_dedup(
                req_sha,
                view_sha,
                attempt_id=attempt_id,
                ledgers=tuple(check_ledgers),
            )
        except (CrossLedgerDuplicateError, LedgerIntegrityError) as exc:
            raise AuthorAttemptError(f"retired request or view: {exc}") from exc

        # Probes share the episode wire format. Keep seeds, filenames and
        # experiment labels in the local registration, never in request.json or free text.
        validate_public_request_payload(request, png, prompt_override=prompt_override, require_image=True)

        if self.before_submission is not None:
            self.before_submission()

        self._sent_count += 1
        base_attempt: dict[str, Any] = {
            "attempt_id": attempt_id,
            "attempt_number": self._sent_count,
            "purpose": self.purpose,
            "turn": request.get("turn", 0),
            "author_mode": self.author_mode,
            "provider": self.provider,
            "delivery_channel": self.delivery_channel,
            "model_id": self.model_id,
            "effort": self.effort,
            "cli_argv": [],
            "request_sha256": req_sha,
            "view_sha256": view_sha,
            "queued_at": queued_at,
        }

        with tempfile.TemporaryDirectory(prefix="vericap-agy-") as tmp:
            workdir = Path(tmp)
            atomic_json(workdir / "request.json", request)
            if png:
                (workdir / "view.png").write_bytes(png)
            # atomic_json applies redaction. Never send a packet that differs
            # from the one whose identity was checked and charged.
            written = json.loads((workdir / "request.json").read_bytes())
            if (sha256_bytes(canonical_request_bytes(written)) != req_sha
                    or sha256_bytes((workdir / "view.png").read_bytes()) != view_sha):
                raise AuthorAttemptError("public agy packet changed before delivery")
            audit_path = self._install_isolation_gate(workdir)
            cmd = self.build_command(workdir, prompt_override=prompt_override)
            # Store sanitized argv (replacing temp log path & prompt body) consistently across all phases
            sanitized_argv = [
                "<TMP_LOG>" if i > 0 and cmd[i - 1] == "--log-file"
                else ("-p=<PROMPT>" if tok.startswith("-p=") else tok)
                for i, tok in enumerate(cmd)
            ]
            base_attempt["cli_argv"] = sanitized_argv
            # Persist pre-submit attempt BEFORE acquiring serial lock or starting CLI
            self._record_attempt({**base_attempt, "phase": "queued", "status": "queued"})
            import fcntl

            t_start = time.monotonic()
            started_at = time.time()
            lock_wait_s = 0.0
            try:
                with self.lock_path.open("a+", encoding="utf-8") as lock_fh:
                    fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
                    try:
                        t_start = time.monotonic()
                        started_at = time.time()
                        lock_wait_s = round(t_start - t_queue, 4)
                        self._record_attempt(
                            {
                                **base_attempt,
                                "phase": "started",
                                "status": "in_flight",
                                "started_at": started_at,
                                "lock_wait_s": lock_wait_s,
                            }
                        )
                        proc = subprocess.run(
                            cmd,
                            cwd=str(workdir),
                            env=_sanitized_agy_env(),
                            stdin=subprocess.DEVNULL,
                            capture_output=True,
                            text=True,
                            timeout=self.timeout_s + 15.0,
                            check=False,
                        )
                    finally:
                        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
            except subprocess.TimeoutExpired as exc:
                finished_at = time.time()
                exec_s = round(time.monotonic() - t_start, 4)
                total_s = round(time.monotonic() - t_queue, 4)
                partial_out = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
                partial_err = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
                parsed_partial = self._parse_stream_json(partial_out)
                audit_info = self._audit_tool_and_hook_evidence(workdir, cmd, parsed_partial, audit_path)
                rate_limited = bool(_RATE_LIMIT_RE.search(partial_err + " " + partial_out))
                safe_err = sanitize_diagnostic(
                    f"agy CLI timed out after {self.timeout_s}s: {partial_err or partial_out}"
                )
                term = {
                    **base_attempt,
                    "phase": "finished",
                    "status": "timed_out",
                    "started_at": started_at,
                    "finished_at": finished_at,
                    "lock_wait_s": lock_wait_s,
                    "exec_s": exec_s,
                    "total_s": total_s,
                    "returncode": None,
                    "timed_out": True,
                    "rate_limited": rate_limited,
                    "delivery_uncertain": True,
                    "usage": None,
                    "usage_status": "missing",
                    "usage_unknown": True,
                    "audit_evidence_complete": audit_info["audit_evidence_complete"],
                    "hook_gate_verified": audit_info["hook_gate_verified"],
                    "external_access_count": audit_info["external_access_count"],
                    "zero_violation_certified": False,
                    "sanitized_error": safe_err,
                }
                self._record_attempt(term)
                raise AuthorTimeoutError(safe_err, attempt_record=term) from exc

            finished_at = time.time()
            exec_s = round(time.monotonic() - t_start, 4)
            total_s = round(time.monotonic() - t_queue, 4)
            stream_bytes = proc.stdout.encode("utf-8", errors="replace")
            stream_sha = sha256_bytes(stream_bytes)
            stream_name = None
            if self.attempt_log_path is not None:
                stream_file = self.attempt_log_path.parent / f"{attempt_id}.jsonl"
                stream_file.parent.mkdir(parents=True, exist_ok=True)
                with stream_file.open("wb") as sfh:
                    sfh.write(stream_bytes)
                    sfh.flush()
                    os.fsync(sfh.fileno())
                stream_name = stream_file.name
            cli_log_path = workdir / ".agy_cli.log"
            cli_log_info = self._parse_cli_log(cli_log_path)
            cli_log_name = None
            cli_log_sha = cli_log_info["sha256"]
            if cli_log_path.is_file():
                raw_log_text = cli_log_path.read_text(encoding="utf-8", errors="replace")
                sanitized_log_lines = [
                    sanitize_diagnostic(
                        line,
                        max_len=8000 if ("label=" in line or "selected model override" in line.lower()) else 1000,
                    )
                    for line in raw_log_text.splitlines()
                ]
                sanitized_log_bytes = (
                    "\n".join(sanitized_log_lines) + ("\n" if sanitized_log_lines else "")
                ).encode("utf-8")
                cli_log_sha = sha256_bytes(sanitized_log_bytes)
                if self.attempt_log_path is not None:
                    persisted_log = self.attempt_log_path.parent / f"{attempt_id}.cli.log"
                    persisted_log.parent.mkdir(parents=True, exist_ok=True)
                    with persisted_log.open("wb") as lfh:
                        lfh.write(sanitized_log_bytes)
                        lfh.flush()
                        os.fsync(lfh.fileno())
                    cli_log_name = persisted_log.name
            parsed = self._parse_stream_json(proc.stdout)
            res = parsed["result"]
            audit_info = self._audit_tool_and_hook_evidence(workdir, cmd, parsed, audit_path)
            raw_usage = res.get("usage")
            has_usage = isinstance(raw_usage, dict) and any(
                isinstance(raw_usage.get(k), (int, float))
                for k in ("input_tokens", "output_tokens", "total_tokens")
            )
            usage = dict(raw_usage) if has_usage else {}
            usage_status = "recorded" if has_usage else "missing"

            if proc.returncode != 0:
                combined = f"{proc.stderr.strip()} {proc.stdout.strip()}".strip()
                rate_limited = bool(_RATE_LIMIT_RE.search(combined))
                # If no clean terminal result was parsed or process died mid-flight, delivery is uncertain
                delivery_uncertain = not bool(res) or rate_limited
                status = (
                    "rate_limited"
                    if rate_limited
                    else ("delivery_uncertain" if delivery_uncertain else "failed")
                )
                safe_err = sanitize_diagnostic(f"agy CLI failed ({proc.returncode}): {combined}")
                term = {
                    **base_attempt,
                    "phase": "finished",
                    "status": status,
                    "started_at": started_at,
                    "finished_at": finished_at,
                    "lock_wait_s": lock_wait_s,
                    "exec_s": exec_s,
                    "total_s": total_s,
                    "returncode": proc.returncode,
                    "timed_out": False,
                    "rate_limited": rate_limited,
                    "delivery_uncertain": delivery_uncertain,
                    "usage": usage if has_usage else None,
                    "usage_status": usage_status,
                    "usage_unknown": not has_usage,
                    "conversation_id": res.get("conversation_id") or parsed["init"].get("conversation_id"),
                    "audit_evidence_complete": audit_info["audit_evidence_complete"],
                    "hook_gate_verified": audit_info["hook_gate_verified"],
                    "external_access_count": audit_info["external_access_count"],
                    "zero_violation_certified": False,
                    "sanitized_error": safe_err,
                }
                self._record_attempt(term)
                raise AuthorAttemptError(safe_err, attempt_record=term)

            if audit_info["external_violations"]:
                safe_err = sanitize_diagnostic(
                    f"E1 isolation violation: unauthorized tool access: {audit_info['external_violations']}"
                )
                term = {
                    **base_attempt,
                    "phase": "finished",
                    "status": "isolation_violation",
                    "started_at": started_at,
                    "finished_at": finished_at,
                    "lock_wait_s": lock_wait_s,
                    "exec_s": exec_s,
                    "total_s": total_s,
                    "returncode": proc.returncode,
                    "timed_out": False,
                    "rate_limited": False,
                    "delivery_uncertain": False,
                    "usage": usage if has_usage else None,
                    "usage_status": usage_status,
                    "usage_unknown": not has_usage,
                    "conversation_id": res.get("conversation_id"),
                    "audit_evidence_complete": audit_info["audit_evidence_complete"],
                    "hook_gate_verified": False,
                    "external_access_count": audit_info["external_access_count"],
                    "zero_violation_certified": False,
                    "isolation_violation": True,
                    "sanitized_error": safe_err,
                }
                self._record_attempt(term)
                raise AuthorAttemptError(safe_err, attempt_record=term)

            if not audit_info["audit_evidence_complete"]:
                safe_err = sanitize_diagnostic(
                    f"E1 missing audit evidence ({', '.join(audit_info['audit_missing_reasons'])}); cannot certify zero violations"
                )
                term = {
                    **base_attempt,
                    "phase": "finished",
                    "status": "audit_missing",
                    "started_at": started_at,
                    "finished_at": finished_at,
                    "lock_wait_s": lock_wait_s,
                    "exec_s": exec_s,
                    "total_s": total_s,
                    "returncode": proc.returncode,
                    "timed_out": False,
                    "rate_limited": False,
                    "delivery_uncertain": not bool(res),
                    "usage": usage if has_usage else None,
                    "usage_status": usage_status,
                    "usage_unknown": not has_usage,
                    "conversation_id": res.get("conversation_id") or parsed["init"].get("conversation_id"),
                    "audit_evidence_complete": False,
                    "hook_gate_verified": False,
                    "external_access_count": None,
                    "zero_violation_certified": False,
                    "audit_missing": True,
                    "audit_missing_reasons": audit_info["audit_missing_reasons"],
                    "sanitized_error": safe_err,
                }
                self._record_attempt(term)
                raise AuthorAttemptError(safe_err, attempt_record=term)

            init = parsed["init"]
            raw = res.get("response")
            raw = raw.strip() if isinstance(raw,str) else ""
            # Effort MUST come from real service/backend log evidence, NEVER CLI args!
            stream_effort = init.get("effort", res.get("effort"))
            log_efforts = cli_log_info["efforts"]
            if len(log_efforts) > 1 or (
                stream_effort is not None and log_efforts and stream_effort != log_efforts[0]
            ):
                reported_effort = None
                audit_info["audit_evidence_complete"] = False
            elif log_efforts:
                reported_effort = log_efforts[0]
            else:
                reported_effort = stream_effort
            reported_model = init.get("model")
            res_status = str(res.get("status") or "").strip().lower()
            required_files = {"request.json", "view.png"} if png else {"request.json"}
            conflicts = _audit_record_has_conflict(init, res, stream_effort)
            if conflicts:
                audit_info["audit_missing_reasons"].extend(conflicts)
            if (not raw or res_status not in ("", "ok", "success", "succeeded")
                    or (self.model_id == AGY_MODEL and res_status != "success")
                    or res.get("error") or conflicts
                    or (self.model_id == AGY_MODEL and not required_files.issubset(audit_info["accessed_files"]))):
                audit_info["audit_evidence_complete"] = False
            term = {
                **base_attempt,
                "phase": "finished",
                "status": "succeeded",
                "reported_model": reported_model,
                "reported_effort": reported_effort,
                "reported_model_labels": cli_log_info["labels"],
                "cli_log_file": cli_log_name,
                "cli_log_sha256": cli_log_sha,
                "cli_log_excerpt": cli_log_info["excerpt"],
                "stream_file": stream_name,
                "stream_sha256": stream_sha,
                "raw_output_sha256": sha256_bytes(raw.encode("utf-8")),
                "started_at": started_at,
                "finished_at": finished_at,
                "lock_wait_s": lock_wait_s,
                "exec_s": exec_s,
                "total_s": total_s,
                "returncode": 0,
                "timed_out": False,
                "rate_limited": False,
                "delivery_uncertain": False,
                "usage": usage if has_usage else None,
                "usage_status": usage_status,
                "usage_unknown": not has_usage,
                "conversation_id": res.get("conversation_id"),
                "audit_evidence_complete": audit_info["audit_evidence_complete"],
                "hook_gate_verified": audit_info["hook_gate_verified"],
                "external_access_count": audit_info["external_access_count"],
                "zero_violation_certified": audit_info["zero_violation_certified"],
                "sanitized_error": "",
            }
            receipt_check = validate_agy_receipt(
                term,
                expected_attempt_id=attempt_id,
                expected_request_sha256=req_sha,
                expected_view_sha256=view_sha,
                expected_model_id=self.model_id,
                expected_effort=self.effort,
            )
            if not receipt_check["accepted"]:
                term["status"] = "receipt_invalid"
                term["delivery_uncertain"] = True
                term["zero_violation_certified"] = False
                term["receipt_errors"] = receipt_check["reasons"]
                self._record_attempt(term)
                raise AuthorAttemptError(
                    f"agy receipt rejected: {','.join(receipt_check['reasons'])}",
                    attempt_record=term,
                )
            self._record_attempt(term)

            extra: dict[str, Any] = {
                "attempt_id": attempt_id,
                "workdir_isolated": True,
                "sandbox_enabled": audit_info["sandbox_enabled"],
                "hook_gate_enabled": audit_info["hook_gate_verified"],
                "hook_gate_verified": audit_info["hook_gate_verified"],
                "hook_audit_present": audit_info["hook_audit_present"],
                "audit_evidence_complete": audit_info["audit_evidence_complete"],
                "audit_missing_reasons": audit_info["audit_missing_reasons"],
                "zero_violation_certified": audit_info["zero_violation_certified"],
                "isolation_mode": self.isolation,
                "allowed_files": ["request.json", "view.png"],
                "available_tools": parsed["available_tools"],
                "tool_calls": parsed["tool_calls"],
                "hook_allowed_calls": audit_info["hook_allowed_calls"],
                "hook_denied_calls": audit_info["hook_denied_calls"],
                "accessed_files": audit_info["accessed_files"],
                "external_access_count": audit_info["external_access_count"],
                "denied_attempt_count": audit_info["denied_attempt_count"],
                "lock_wait_s": lock_wait_s,
                "exec_s": exec_s,
                "usage_status": usage_status,
                "usage_unknown": not has_usage,
                "effort": self.effort,
                "cli_model": reported_model,
                "reported_effort": reported_effort,
                "reported_model_labels": cli_log_info["labels"],
                "cli_log_file": cli_log_name,
                "cli_log_sha256": cli_log_sha,
                "stream_file": stream_name,
                "stream_sha256": stream_sha,
                "raw_output_sha256": sha256_bytes(raw.encode("utf-8")),
                "conversation_id": res.get("conversation_id"),
                "cli_status": res.get("status"),
                "cli_duration_s": res.get("duration_seconds"),
                "cli_num_turns": res.get("num_turns"),
            }
        code = _strip_code_fences(raw)
        meta = self._base_meta(
            request,
            png,
            raw_output=raw,
            latency_s=total_s,
            usage=usage,
            extra=extra,
        )
        return AuthorReply(raw_output=raw, code=code, metadata=meta)


def summarize_author_attempts(attempt_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate pre-submit/started/finished attempt records without conflating missing audit with zero violations."""
    by_id: dict[str, dict[str, Any]] = {}
    for rec in attempt_records:
        aid = rec.get("attempt_id") or f"anon_{len(by_id)}"
        entry = by_id.setdefault(aid, {})
        entry.update(rec)
    attempts = list(by_id.values())
    status_counts: dict[str, int] = {}
    usage_missing = 0
    audit_missing = 0
    violations = 0
    in_flight_unterminated = 0
    input_tokens = output_tokens = thinking_tokens = total_tokens = 0
    lock_wait_total = exec_total = 0.0

    for a in attempts:
        st = str(a.get("status", "unknown"))
        status_counts[st] = status_counts.get(st, 0) + 1
        if a.get("phase") != "finished":
            in_flight_unterminated += 1
        if a.get("usage_unknown") or not a.get("usage"):
            usage_missing += 1
        else:
            u = a["usage"]
            input_tokens += int(u.get("input_tokens") or 0)
            output_tokens += int(u.get("output_tokens") or 0)
            thinking_tokens += int(u.get("thinking_tokens") or 0)
            total_tokens += int(u.get("total_tokens") or (int(u.get("input_tokens") or 0) + int(u.get("output_tokens") or 0)))
        if not a.get("audit_evidence_complete", False):
            audit_missing += 1
        ext = a.get("external_access_count")
        if ext is not None and int(ext) > 0:
            violations += int(ext)
        lock_wait_total += float(a.get("lock_wait_s") or 0.0)
        exec_total += float(a.get("exec_s") or 0.0)

    # Cannot report 0 violations when any attempt is missing audit evidence or unterminated!
    if violations > 0:
        reported_violations: int | None = violations
        zero_certified = False
    elif audit_missing == 0 and in_flight_unterminated == 0 and attempts:
        reported_violations = 0
        zero_certified = True
    else:
        reported_violations = None
        zero_certified = False

    return {
        "total_attempts": len(attempts),
        "status_counts": status_counts,
        "in_flight_unterminated": in_flight_unterminated,
        "usage_missing_attempts": usage_missing,
        "audit_missing_attempts": audit_missing,
        "external_access_violations": reported_violations,
        "zero_violation_certified": zero_certified,
        "recorded_tokens": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "thinking_tokens": thinking_tokens,
            "total_tokens": total_tokens,
        },
        "lock_wait_s_total": round(lock_wait_total, 4),
        "exec_s_total": round(exec_total, 4),
    }


class CachedRecoveryBackend(AuthorBackend):
    """Byte-exact cached replay for technical recovery; never labeled model_direct."""

    author_mode = "cached_recovery"
    provider = "cache"
    delivery_channel = "cached_recovery"
    model_id = "cached_exchange_replay"
    isolation = "byte_exact_hash_verified"

    def __init__(self, entries: list[str | Path]) -> None:
        self.entries = [Path(p) for p in entries]
        self._cursor = 0

    def generate(self, request: dict[str, Any], frame: Any) -> AuthorReply:
        t0 = time.monotonic()
        png = frame_png_bytes(frame)
        req_bytes = canonical_request_bytes(request)
        req_sha = sha256_bytes(req_bytes)
        view_sha = sha256_bytes(png)

        if self._cursor >= len(self.entries):
            raise ValueError("cached recovery exhausted")
        source = self.entries[self._cursor]
        self._cursor += 1

        cached_req = json.loads((source / "request.json").read_text(encoding="utf-8"))
        cached_req_sha = sha256_bytes(canonical_request_bytes(cached_req))
        cached_png = (source / "view.png").read_bytes() if (source / "view.png").is_file() else b""
        cached_view_sha = sha256_bytes(cached_png)
        if cached_req_sha != req_sha or cached_view_sha != view_sha:
            raise ValueError(
                f"cached model request mismatch at {source}: "
                f"req({req_sha[:8]}!={cached_req_sha[:8]}) view({view_sha[:8]}!={cached_view_sha[:8]})"
            )
        raw = (source / "reply.py").read_text(encoding="utf-8")
        code = _strip_code_fences(raw)
        meta = self._base_meta(
            request,
            png,
            raw_output=raw,
            latency_s=time.monotonic() - t0,
            extra={"cache_source": str(source)},
        )
        return AuthorReply(raw_output=raw, code=code, metadata=meta)


class ControlledFaultBackend(AuthorBackend):
    """Deterministic fault-injection backend for verification and recovery testing."""

    author_mode = "controlled_fault"
    provider = "fault"
    delivery_channel = "controlled_fault"
    isolation = "per_episode_stateless"

    def __init__(self, fault_kind: str = "rescan_only", *, opening_code: str | None = None) -> None:
        self.fault_kind = fault_kind
        self.model_id = f"fault_{fault_kind}"
        self.opening_code = opening_code

    def generate(self, request: dict[str, Any], frame: Any) -> AuthorReply:
        t0 = time.monotonic()
        png = frame_png_bytes(frame)
        turn = request.get("turn", 0)
        if turn == 0 and self.opening_code is not None:
            raw = self.opening_code
        elif self.fault_kind == "timeout":
            raise TimeoutError("controlled fault timeout")
        elif self.fault_kind == "syntax_error":
            raw = "place('bowl', "
        elif self.fault_kind == "unauthorized_call":
            raw = "import os\nplace('bowl', 'plate')"
        elif self.fault_kind == "omitted_goal":
            raw = 'turn_on("stove")'
        elif self.fault_kind == "empty_reply":
            raw = ""
        elif self.fault_kind == "rescan_only":
            raw = (
                rule_baseline_v5(request["instruction"])
                if turn == 0
                else 'rescan("base", "5")'
            )
        else:
            raise ValueError(f"unknown fault kind: {self.fault_kind}")
        code = _strip_code_fences(raw)
        meta = self._base_meta(
            request,
            png,
            raw_output=raw,
            latency_s=time.monotonic() - t0,
            extra={"fault_kind": self.fault_kind},
        )
        return AuthorReply(raw_output=raw, code=code, metadata=meta)


def create_author_backend(spec: str | dict[str, Any]) -> AuthorBackend:
    """Factory creating a fresh isolated AuthorBackend from a CLI string or config dict."""
    if isinstance(spec, dict):
        kind = spec["kind"]
        opts = {**author_settings(kind), **{k: v for k, v in spec.items() if k != "kind"}}
    elif "=" in spec:
        kind, value = spec.split("=", 1)
        opts = {"value": value}
    else:
        kind, opts = spec, author_settings(spec)

    if kind in ("rule", "rule_v5", "v5"):
        return RuleAuthorBackend(variant="v5")
    if kind in ("rule_legacy", "shared"):
        return RuleAuthorBackend(variant="legacy")
    if kind in ("exchange", "file_exchange", "v5-exchange", "shared-exchange"):
        root = opts.get("exchange_root") or os.environ.get(
            "VERICAP_EXCHANGE_DIR", "validation-artifacts/vericap-programs/exchange"
        )
        timeout_s = float(opts.get("timeout_s", os.environ.get("VERICAP_EXCHANGE_TIMEOUT_S", "300")))
        return FileExchangeBackend(
            root, timeout_s=timeout_s, expected_model=opts.get("model"), expected_effort=opts.get("reasoning_effort")
        )
    if kind in ("gemini", "gemini_http", "v5-gemini"):
        return GeminiHTTPBackend(
            model=opts.get("model") or opts.get("value"),
            api_key=opts.get("api_key"),
            timeout_s=float(opts.get("timeout_s", 120.0)),
        )
    if kind in ("agy", "agy_cli", "v5-agy", "v5-agy-recovery"):
        return AgyCLIBackend(
            attempt_log_path=opts.get("attempt_log_path"),
            extra_ledgers=tuple(opts.get("extra_ledgers", ())),
            model=opts.get("model") or opts.get("value"),
            effort=opts.get("effort"),
            timeout_s=float(opts.get("timeout_s", 120.0)),
            before_submission=opts.get("before_submission"),
            recovery_only=(kind == "v5-agy-recovery") or bool(opts.get("recovery_only", False)),
            purpose=opts.get("purpose"),
            max_attempts=opts.get("max_attempts"),
        )
    if kind in ("astra", "astra_http", "v5-astra"):
        return AstraOpenAICompatibleBackend(
            model=opts.get("model") or opts.get("value"),
            reasoning_effort=str(opts.get("reasoning_effort", FORMAL_EFFORT)),
            api_key=opts.get("api_key"),
            base_url=opts.get("base_url"),
            timeout_s=float(opts.get("timeout_s", 180.0)),
        )
    if kind in ("cache", "cached_recovery"):
        entries = opts.get("entries") or (opts["value"].split(",") if "value" in opts else [])
        return CachedRecoveryBackend(entries)
    if kind in ("fault", "controlled_fault", "v5-rescan-only"):
        fault_kind = "rescan_only" if kind == "v5-rescan-only" else (opts.get("fault_kind") or opts.get("value", "rescan_only"))
        return ControlledFaultBackend(fault_kind, opening_code=opts.get("opening_code"))
    raise ValueError(f"unknown author backend spec: {spec!r}")
