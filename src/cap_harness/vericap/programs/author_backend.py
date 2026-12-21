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
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
from typing import Any
from urllib import error as urlerror
from urllib import request as urlrequest
import uuid

import numpy as np
from PIL import Image

from cap_harness.artifacts import atomic_json

from .author_settings import (
    AGY_MODEL,
    ASTRA_MODEL,
    DEVELOPMENT_EFFORT,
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
    ) -> None:
        self.model_id = model or os.environ.get("VERICAP_GEMINI_MODEL", AGY_MODEL)
        self.timeout_s = float(timeout_s)
        self.effort = effort or os.environ.get("VERICAP_AUTO_MODEL_EFFORT", DEVELOPMENT_EFFORT)
        self.attempt_log_path = Path(attempt_log_path) if attempt_log_path is not None else None
        self.attempt_callback = attempt_callback
        self.lock_path = (
            Path(lock_path)
            if lock_path is not None
            else Path(tempfile.gettempdir()) / "vericap-agy-cli.lock"
        )
        self.attempt_history: list[dict[str, Any]] = []

    def _record_attempt(self, record: dict[str, Any]) -> None:
        snap = dict(record)
        self.attempt_history.append(snap)
        if self.attempt_log_path is not None:
            self.attempt_log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.attempt_log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(snap, ensure_ascii=False) + "\n")
                fh.flush()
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
ALLOWED_TOOLS = {{"read_file", "view_file"}}

def _extract_path(tool_input):
    if not isinstance(tool_input, dict):
        return None
    for key in ("Path", "path", "AbsolutePath", "file_path", "filepath", "target_file"):
        val = tool_input.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None

def main():
    raw = sys.stdin.read()
    try:
        payload = json.loads(raw) if raw.strip() else {{}}
    except Exception:
        payload = {{}}
    tc = payload.get("toolCall") if isinstance(payload.get("toolCall"), dict) else {{}}
    tool_name = str(
        tc.get("name")
        or payload.get("tool_name")
        or payload.get("tool")
        or ""
    ).strip().lower()
    tool_input = (
        tc.get("args")
        or tc.get("arguments")
        or payload.get("tool_input")
        or payload.get("input")
        or payload.get("parameters")
        or {{}}
    )
    raw_path = _extract_path(tool_input)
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
            "--print-timeout",
            f"{int(self.timeout_s)}s",
            f"-p={prompt}",
        ]
        if self.model_id:
            cmd.extend(["--model", self.model_id])
        if self.effort:
            cmd.extend(["--effort", self.effort])
        return cmd

    @staticmethod
    def _parse_stream_json(stdout: str) -> dict[str, Any]:
        available_tools: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        by_step_index: dict[Any, dict[str, Any]] = {}
        result_payload: dict[str, Any] = {}
        init_payload: dict[str, Any] = {}
        for line in stdout.splitlines():
            s = line.strip()
            if not s or not s.startswith("{"):
                continue
            try:
                ev = json.loads(s)
            except json.JSONDecodeError:
                continue
            if not isinstance(ev, dict):
                continue
            kind = ev.get("event")
            if kind == "init":
                inner = ev.get("init") if isinstance(ev.get("init"), dict) else ev
                init_payload = dict(inner)
                if "conversation_id" in ev and "conversation_id" not in init_payload:
                    init_payload["conversation_id"] = ev["conversation_id"]
                if isinstance(inner.get("tools"), list):
                    available_tools = [str(t) for t in inner["tools"]]
            elif kind == "step_update":
                su = ev.get("step_update") if isinstance(ev.get("step_update"), dict) else ev
                if su.get("step_type") == "tool" or su.get("tool_name"):
                    tinfo = su.get("tool_info") if isinstance(su.get("tool_info"), dict) else {}
                    tname = str(su.get("tool_name") or tinfo.get("name") or "")
                    if tname:
                        sidx = su.get("step_index")
                        entry = {
                            "step_index": sidx,
                            "tool_name": tname,
                            "parameters": tinfo.get("parameters") or {},
                            "state": su.get("state"),
                            "error": tinfo.get("error"),
                        }
                        by_step_index[sidx] = entry
            elif kind == "result":
                inner = ev.get("result") if isinstance(ev.get("result"), dict) else ev
                result_payload = dict(inner)
            elif "response" in ev and not result_payload:
                result_payload = ev
        tool_calls = [by_step_index[k] for k in sorted(by_step_index, key=lambda x: (-1 if x is None else int(x)))]
        return {
            "init": init_payload,
            "available_tools": available_tools,
            "tool_calls": tool_calls,
            "result": result_payload,
        }

    @staticmethod
    def _extract_param_path(params: Any) -> str | None:
        if not isinstance(params, dict):
            return None
        for key in ("Path", "path", "AbsolutePath", "file_path", "filepath", "target_file"):
            val = params.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
        return None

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
            for line in audit_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    hook_records.append(json.loads(line))
                except json.JSONDecodeError:
                    hook_parse_errors += 1

        allowed_calls = [r for r in hook_records if r.get("decision") == "allow"]
        denied_calls = [r for r in hook_records if r.get("decision") == "deny"]
        real_allowed = {
            os.path.realpath(workdir / "request.json"),
            os.path.realpath(workdir / "view.png"),
        }
        allowed_tool_names = {"read_file", "view_file"}

        accessed_files: list[str] = []
        external_allowed: list[dict[str, Any]] = []
        for rec in allowed_calls:
            rp = rec.get("resolved_path")
            tname = str(rec.get("tool_name", "")).lower()
            if tname in allowed_tool_names and rp in real_allowed:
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
        remaining_hook_denies = [str(r.get("tool_name", "")).lower() for r in denied_calls]

        for tc in stream_tool_calls:
            tname = str(tc.get("tool_name", "")).strip().lower()
            raw_path = cls._extract_param_path(tc.get("parameters"))
            resolved = None
            if raw_path is not None:
                cand = raw_path if os.path.isabs(raw_path) else os.path.join(str(workdir), raw_path)
                resolved = os.path.realpath(cand)
            is_allowed_target = tname in allowed_tool_names and resolved in real_allowed
            has_error = bool(tc.get("error"))
            if not is_allowed_target and not has_error:
                stream_unauthorized_succeeded.append(
                    {"source": "stream_tool_call", "tool_name": tname, "external": True}
                )
            if has_error:
                if tname in remaining_hook_denies:
                    remaining_hook_denies.remove(tname)
                elif not hook_audit_present:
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
        audit_missing_reasons: list[str] = []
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
        t_queue = time.monotonic()
        queued_at = time.time()
        png = frame_png_bytes(frame)
        req_sha = sha256_bytes(canonical_request_bytes(request))
        view_sha = sha256_bytes(png)
        attempt_id = uuid.uuid4().hex

        base_attempt: dict[str, Any] = {
            "attempt_id": attempt_id,
            "turn": request.get("turn", 0),
            "author_mode": self.author_mode,
            "provider": self.provider,
            "delivery_channel": self.delivery_channel,
            "model_id": self.model_id,
            "effort": self.effort,
            "request_sha256": req_sha,
            "view_sha256": view_sha,
            "queued_at": queued_at,
        }
        # Persist pre-submit attempt BEFORE acquiring serial lock or starting CLI
        self._record_attempt({**base_attempt, "phase": "queued", "status": "queued"})

        with tempfile.TemporaryDirectory(prefix="vericap-agy-") as tmp:
            workdir = Path(tmp)
            atomic_json(workdir / "request.json", request)
            if png:
                (workdir / "view.png").write_bytes(png)
            audit_path = self._install_isolation_gate(workdir)
            cmd = self.build_command(workdir, prompt_override=prompt_override)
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

            raw = str(res.get("response", "")).strip()
            term = {
                **base_attempt,
                "phase": "finished",
                "status": "succeeded",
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
                "cli_model": parsed["init"].get("model"),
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
    if kind in ("agy", "agy_cli", "v5-agy"):
        return AgyCLIBackend(
            model=opts.get("model") or opts.get("value"),
            effort=opts.get("effort"),
            timeout_s=float(opts.get("timeout_s", 120.0)),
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
