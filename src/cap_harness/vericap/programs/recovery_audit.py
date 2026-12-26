"""Audit and guarded recovery planner extracted from interrupted development prefixes.

Strictly preserves existing native evidence, detects issued-vs-returned tick
discrepancies, schedules replay-only for completed native slots, enforces full
slot identity (plan, snapshot, initial state, instruction, variant params, BDDL,
private/dev declarations, author, and control evidence), provides per-slot
recovery locking against concurrent duplicate submission, and rejects duplicate
submissions, version mismatches, identity mismatches, and cached request mismatches.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

from .author_backend import canonical_request_bytes, sha256_bytes


class RecoveryError(ValueError):
    """Base error for unsafe or inconsistent recovery operations."""


class DuplicateSubmissionError(RecoveryError):
    """Raised when attempting to overwrite an already finalized native or score receipt."""


class SnapshotMismatchError(RecoveryError):
    """Raised when a batch code snapshot digest differs from the registered version."""


class RegistrationMismatchError(RecoveryError):
    """Raised when a slot's artifacts disagree with the registered plan row or lack identity."""


class ModelRequestMismatchError(RecoveryError):
    """Raised when a cached model reply does not match current public request/view bytes."""


class AmbiguousDeliveryError(RecoveryError):
    """Raised when attempting native resubmission on a slot with issued != returned ticks."""


@dataclass(frozen=True)
class SlotInspection:
    slot_relpath: str
    status: str  # complete, needs_replay_only, interrupted_prefix, unstarted, corrupted
    issued_ticks: int
    returned_ticks: int
    delivery_ambiguous: bool
    has_native_json: bool
    has_score_json: bool
    recommended_action: str  # keep_complete, replay_only, rerun_native_and_replay, investigate
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot": self.slot_relpath,
            "status": self.status,
            "issued_ticks": self.issued_ticks,
            "returned_ticks": self.returned_ticks,
            "delivery_ambiguous": self.delivery_ambiguous,
            "has_native_json": self.has_native_json,
            "has_score_json": self.has_score_json,
            "recommended_action": self.recommended_action,
            "detail": self.detail,
        }


def _sha256_json(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _count_jsonl_lines(path: Path) -> int:
    if not path.is_file():
        return 0
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def _verify_public_delivery(folder: Path, reply: dict, proposal: dict, ledger: Path) -> None:
    """Match the executed suffix to the archived request, public pixels and service thread."""
    import numpy as np
    from PIL import Image
    from vericap_codex_author import verify_stream_file

    from .author_backend import frame_png_bytes
    from .semantics import _strip_code_fences, normalize_author_literals

    identity = reply["attempt_id"]
    if len(identity) != 32 or any(c not in "0123456789abcdef" for c in identity):
        raise RegistrationMismatchError("invalid delivery identity")
    submitted = [r for r in _read_jsonl(ledger) if r["attempt_id"] == identity]
    if (len(submitted) != 2 or [r["phase"] for r in submitted] != ["started", "finished"]
            or {k: v for k, v in reply.items() if k not in ("event", "step")} != submitted[1]
            or any(submitted[1].get(k) != v for k, v in submitted[0].items()
                   if k not in ("phase", "status"))):
        raise RegistrationMismatchError("slot does not match service journal")
    try:
        verify_stream_file(ledger.parent / (identity + ".jsonl"), reply["events"])
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise RegistrationMismatchError("service stream differs from journal") from exc
    request = {k: v for k, v in proposal.items() if k not in ("event", "step", "author_meta", "code")}
    step = proposal["step"]
    if (step != reply["step"] or request["turn"] != reply["turn"]
            or request["remaining"] != 2200 - step
            or request["time_s"] != step * 0.05
            or sha256_bytes(canonical_request_bytes(request)) != reply["request_sha256"]):
        raise RegistrationMismatchError("executed request differs from public packet")
    history = []
    for event in _read_jsonl(folder / "events.jsonl"):
        if event.get("attempt_id") == identity and event.get("phase") == "queued":
            break
        if event["event"] == "public_frame" and event["camera"] == "agentview":
            history.append(event)
    else:
        raise RegistrationMismatchError("missing queue marker")
    if (not history or history[-1]["step"] != step or history[-1]["masked"] is not False
            or history[-1]["depth_pixels"] <= 0):
        raise RegistrationMismatchError("no current unmasked frame for author")
    with Image.open(folder / f"views/{step:04d}-agentview.png") as image:
        pixels = frame_png_bytes(np.asarray(image))
    if sha256_bytes(pixels) != reply["view_sha256"]:
        raise RegistrationMismatchError("public image does not match delivery")
    code = _strip_code_fences(reply["raw_messages"][0])
    if normalize_author_literals(code) != proposal["code"]:
        raise RegistrationMismatchError("unregistered edit of author output")


def _strip_attempt_event_wrapper(record: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in record.items() if k not in ("event", "step")}


def _verify_agy_public_delivery(
    folder: Path,
    reply: dict[str, Any],
    proposal: dict[str, Any],
    ledger: Path,
    *,
    budget_limit: int = 2200,
) -> None:
    """Match an executed agy suffix to the archived request, public pixels, and stream receipt."""
    import numpy as np
    from PIL import Image

    from .author_backend import ALLOWED_AGY_TOOLS, AgyCLIBackend, frame_png_bytes
    from .author_ledger import (
        LedgerIntegrityError,
        _validate_agy_cli_argv,
        _validate_agy_labels,
        read_ledger_strict,
    )
    from .semantics import _strip_code_fences, normalize_author_literals

    identity = reply["attempt_id"]
    if len(identity) != 32 or any(c not in "0123456789abcdef" for c in identity):
        raise RegistrationMismatchError("invalid agy delivery identity")
    if not ledger.is_file():
        raise RegistrationMismatchError(f"missing agy ledger file: {ledger}")
    try:
        ledger_rows = read_ledger_strict(ledger)
    except (OSError, LedgerIntegrityError) as exc:
        raise RegistrationMismatchError(f"corrupt or unreadable agy ledger: {exc}") from exc
    matched = [r for r in ledger_rows if r.get("attempt_id") == identity]
    if [r.get("phase") for r in matched] != ["queued", "started", "finished"]:
        raise RegistrationMismatchError("agy delivery lifecycle missing or invalid in ledger")
    q_row, s_row, f_row = matched
    if _strip_attempt_event_wrapper(reply) != f_row:
        raise RegistrationMismatchError("agy reply differs from finished ledger record")
    for key in (
        "attempt_id",
        "request_sha256",
        "view_sha256",
        "model_id",
        "effort",
        "cli_argv",
        "purpose",
        "turn",
        "provider",
        "delivery_channel",
    ):
        if q_row.get(key) != f_row.get(key) or s_row.get(key) != f_row.get(key):
            raise RegistrationMismatchError(f"agy ledger identity conflict for field {key}")
    if f_row.get("status") != "succeeded" or f_row.get("zero_violation_certified") is not True:
        raise RegistrationMismatchError("agy delivery finished status or zero_violation_certified not verified")
    ts_keys = ("queued_at", "started_at", "finished_at")
    if any(k in q_row or k in s_row or k in f_row for k in ts_keys):
        qt, st, ft = q_row.get("queued_at"), s_row.get("started_at"), f_row.get("finished_at")
        if not all(type(x) in (int, float) and np.isfinite(x) for x in (qt, st, ft)) or not (qt <= st <= ft):
            raise RegistrationMismatchError("agy ledger timestamps missing, non-finite, or non-monotonic")
    cli_log_file = reply.get("cli_log_file")
    cli_log_sha = reply.get("cli_log_sha256")
    if not isinstance(cli_log_sha, str) or len(cli_log_sha) != 64 or any(c not in "0123456789abcdef" for c in cli_log_sha):
        raise RegistrationMismatchError("missing or invalid agy cli_log_sha256")
    if cli_log_file is not None:
        if not isinstance(cli_log_file, str) or cli_log_file != f"{identity}.cli.log" or "/" in cli_log_file or "\\" in cli_log_file or ".." in cli_log_file:
            raise RegistrationMismatchError("invalid agy cli_log_file")
        clp = (ledger.parent / cli_log_file).resolve()
        if clp.parent != ledger.parent.resolve() or not clp.is_file():
            raise RegistrationMismatchError(f"missing or escaped agy cli log file: {clp}")
        if sha256_bytes(clp.read_bytes()) != cli_log_sha:
            raise RegistrationMismatchError("agy cli log file sha256 mismatch")
    elif "cli_log_file" in f_row:
        raise RegistrationMismatchError("missing agy cli_log_file")
    if _validate_agy_cli_argv(reply.get("cli_argv"), reply.get("model_id"), reply.get("effort")):
        raise RegistrationMismatchError("invalid agy cli_argv")
    if _validate_agy_labels(reply.get("reported_model_labels"), reply.get("effort"), reply.get("model_id")):
        raise RegistrationMismatchError("invalid agy reported_model_labels")
    sfile = reply.get("stream_file")
    if not isinstance(sfile, str) or sfile != f"{identity}.jsonl" or "/" in sfile or "\\" in sfile or ".." in sfile:
        raise RegistrationMismatchError("invalid agy stream_file")
    sp = (ledger.parent / sfile).resolve()
    if sp.parent != ledger.parent.resolve() or not sp.is_file():
        raise RegistrationMismatchError(f"missing or escaped agy stream file: {sp}")
    raw_stream = sp.read_bytes()
    if sha256_bytes(raw_stream) != reply.get("stream_sha256"):
        raise RegistrationMismatchError("agy stream file sha256 mismatch")
    parsed = AgyCLIBackend._parse_stream_json(raw_stream.decode("utf-8"))
    if parsed["issues"]:
        raise RegistrationMismatchError(f"agy stream integrity issues: {parsed['issues']}")
    init_ev = parsed["init"]
    result_ev = parsed["result"]
    if not init_ev or not result_ev:
        raise RegistrationMismatchError("agy stream missing init or result event")
    if init_ev.get("model") != reply.get("reported_model"):
        raise RegistrationMismatchError("agy stream init model differs from ledger receipt")
    if str(result_ev.get("status") or "").lower() != "success":
        raise RegistrationMismatchError("agy stream result status is not success")
    if result_ev.get("usage") != reply.get("usage"):
        raise RegistrationMismatchError("agy stream usage differs from ledger receipt")
    if result_ev.get("conversation_id") != reply.get("conversation_id"):
        raise RegistrationMismatchError("agy stream conversation_id differs from ledger receipt")
    import posixpath
    import re

    tool_events = parsed.get("all_tool_events") or parsed["tool_calls"]
    if not parsed["tool_calls"] or not tool_events:
        raise RegistrationMismatchError("missing required read_file calls in agy stream")
    seen_files: set[str] = set()
    seen_parents: set[str] = set()
    allowed_tmp_roots = {
        posixpath.normpath("/tmp"),
        posixpath.normpath("/var/tmp"),
    }
    workdir_name_re = re.compile(r"^vericap-agy-[A-Za-z0-9_-]+$")
    for tc in tool_events:
        if tc.get("tool_name") not in ALLOWED_AGY_TOOLS:
            raise RegistrationMismatchError(f"forbidden tool in agy stream: {tc.get('tool_name')}")
        if tc.get("error"):
            raise RegistrationMismatchError(f"agy stream tool call reported error: {tc.get('error')}")
        paths, p_issues = AgyCLIBackend._extract_param_paths(tc.get("parameters") or {})
        if p_issues or len(paths) != 1:
            raise RegistrationMismatchError(f"unauthorized or ambiguous tool parameters in agy stream: issues={p_issues} paths={paths}")
        target = paths[0]
        if not target.startswith("/") or ".." in Path(target).parts:
            raise RegistrationMismatchError(f"unauthorized file access in agy stream: {target}")
        if posixpath.normpath(target) != target:
            raise RegistrationMismatchError(f"non-canonical file path in agy stream: {target}")
        parent = posixpath.dirname(target)
        base = posixpath.basename(target)
        if (
            posixpath.dirname(parent) not in allowed_tmp_roots
            or not workdir_name_re.fullmatch(posixpath.basename(parent))
            or base not in ("request.json", "view.png")
        ):
            raise RegistrationMismatchError(f"unauthorized file access in agy stream: {target}")
        seen_parents.add(parent)
        seen_files.add(base)
    if len(seen_parents) != 1 or seen_files != {"request.json", "view.png"}:
        raise RegistrationMismatchError(f"incomplete or mixed agy tool access: files={sorted(seen_files)} parents={sorted(seen_parents)}")
    raw_sha = reply.get("raw_output_sha256")
    if not isinstance(raw_sha, str) or len(raw_sha) != 64 or any(c not in "0123456789abcdef" for c in raw_sha):
        raise RegistrationMismatchError("missing or invalid agy raw_output_sha256")
    raw_out = str((proposal.get("author_meta") or {}).get("raw_output") or "")
    if not raw_out.strip() or not str(proposal.get("code") or "").strip():
        raise RegistrationMismatchError("empty agy output or code")
    if str(result_ev.get("response") or "").strip() != raw_out.strip():
        raise RegistrationMismatchError("agy stream response differs from proposal raw_output")
    if sha256_bytes(raw_out.encode("utf-8")) != raw_sha:
        raise RegistrationMismatchError("agy raw output digest mismatch")
    request = {k: v for k, v in proposal.items() if k not in ("event", "step", "author_meta", "code")}
    step = proposal["step"]
    if (
        step != reply["step"]
        or request["turn"] != reply["turn"]
        or request["remaining"] != budget_limit - step
        or abs(float(request["time_s"]) - step * 0.05) > 1e-6
        or sha256_bytes(canonical_request_bytes(request)) != reply["request_sha256"]
    ):
        raise RegistrationMismatchError("executed agy request differs from public packet")
    history = []
    for event in _read_jsonl(folder / "events.jsonl"):
        if event.get("attempt_id") == identity and event.get("phase") == "queued":
            break
        if event["event"] == "public_frame" and event["camera"] == "agentview":
            history.append(event)
    else:
        raise RegistrationMismatchError("missing agy queue marker")
    if (
        not history
        or history[-1]["step"] != step
        or history[-1]["masked"] is not False
        or history[-1]["depth_pixels"] <= 0
    ):
        raise RegistrationMismatchError("no current unmasked frame for agy author")
    with Image.open(folder / f"views/{step:04d}-agentview.png") as image:
        pixels = frame_png_bytes(np.asarray(image))
    if sha256_bytes(pixels) != reply["view_sha256"]:
        raise RegistrationMismatchError("public image does not match agy delivery")
    code = _strip_code_fences(raw_out)
    if normalize_author_literals(code) != proposal["code"]:
        raise RegistrationMismatchError("unregistered edit of agy author output")


_VARIANT_PARAM_KEYS: tuple[str, ...] = (
    "template",
    "short_template",
    "condition",
    "axes",
    "transforms",
    "seed",
    "variant_id",
    "bddl_sha256",
    "declaration_scope",
    "declaration_sha256",
    "instruction",
    "shift",
    "distractor_shift",
    "tint",
    "tint_object",
    "camera_dx_m",
    "scale_object",
    "scale_body",
    "scale_joint",
    "scale_factor",
    "scale_xyz",
    "design_obligations",
    "required_order",
    "reference_item",
    "variant_params_version",
    "replace_object",
    "extra_protections",
    "task_change",
    "receiver_switch",
    "paraphrase",
    "active_target_object",
)


def compute_variant_params_digest(vmeta: dict[str, Any]) -> str:
    """Deterministic SHA-256 over all immutable intervention and identity parameters of a variant."""
    payload = {k: vmeta[k] for k in _VARIANT_PARAM_KEYS if k in vmeta}
    return _sha256_json(payload)


def verify_fixture_scale(vmeta, native):
    """For articulated fixtures bind every changed geom to the declared moving body."""
    geometry = native.get("geometry_scale") or {}
    fields = {"scale_body", "scale_joint"}
    if not fields.intersection(vmeta.keys() | geometry.keys() | native.keys()):
        return
    if (fields.intersection(native) or not vmeta.get("scale_object") or not vmeta.get("scale_xyz")
            or any(not isinstance(vmeta.get(k), str) or not vmeta[k] or vmeta[k] != geometry.get(k)
                   for k in fields)
            or geometry.get("object") != vmeta["scale_object"]
            or geometry.get("collision_bounds_scaled") is not True):
        raise RegistrationMismatchError("fixture scale binding mismatch")
    changed = geometry.get("changed_ids")
    geoms = geometry.get("geoms")
    if (not isinstance(changed, list) or not changed or any(type(i) is not int or i < 0 for i in changed)
            or len(set(changed)) != len(changed) or geometry.get("scaled_geoms") != len(changed)
            or not isinstance(geoms, dict) or set(geoms) != {f"geom_{i}" for i in changed}
            or any(not isinstance(g, dict) or g.get("body") != vmeta["scale_body"] for g in geoms.values())):
        raise RegistrationMismatchError("fixture scale geometry mismatch")


def verified_variant_digest(vmeta: dict[str, Any]) -> str:
    """Old receipts used a pre-ID digest. New receipts bind the full registered inputs."""
    recorded = vmeta.get("variant_params_sha256")
    if "variant_params_version" not in vmeta:
        return recorded or compute_variant_params_digest(vmeta)
    if vmeta["variant_params_version"] != 2 or recorded != compute_variant_params_digest(vmeta):
        raise RegistrationMismatchError("variant intervention parameters differ from registration")
    return recorded


def native_evidence_digest(folder: Path) -> str:
    files = ["request.json", "issued.jsonl", "native.jsonl", "events.jsonl"]
    files.extend(n for n in ("author_attempts.jsonl", "native-variant.json") if (folder/n).is_file())
    return _sha256_json({n: hashlib.sha256((folder/n).read_bytes()).hexdigest() for n in files})


def initial_state_digest(header: dict[str, Any]) -> str:
    keys = ("qpos", "qvel", "layout_state", "controller")
    if "placement" in header:
        keys += ("placement",)
    return _sha256_json({key: header[key] for key in keys})


def expected_author_signature(planner: str | None) -> dict[str, Any] | None:
    """Map a registered planner identifier to expected author_mode / delivery_channel constraints."""
    if not planner:
        return None
    base = str(planner).split("+", 1)[0].strip()
    if base in ("v5", "grammar", "shared", "rule_v5", "rule_legacy"):
        return {
            "author_modes": {"rule"},
            "delivery_channels": {"rule"},
            "is_v5": base.startswith("v5") or base.startswith("rule_"),
        }
    if base in ("v5-codex", "v5-codex-recovery"):
        return dict(author_modes={"model_direct"}, delivery_channels={"codex_cli"}, is_v5=True)
    if base in ("v5-agy", "v5-agy-recovery"):
        return {
            "author_modes": {"model_direct"},
            "delivery_channels": {"agy_cli_auto"},
            "is_v5": True,
        }
    if base == "v5-gemini":
        return {
            "author_modes": {"model_direct"},
            "delivery_channels": {"gemini_http_auto"},
            "is_v5": True,
        }
    if base == "v5-astra":
        return {
            "author_modes": {"model_direct"},
            "delivery_channels": {"astra_http_auto"},
            "is_v5": True,
        }
    if base in ("v5-exchange", "exchange", "shared-exchange"):
        return {
            "author_modes": {"model_direct"},
            "delivery_channels": {"file_exchange"},
            "is_v5": base.startswith("v5"),
        }
    if base == "v5-rescan-only" or base.startswith("fault="):
        return {
            "author_modes": {"controlled_fault", "rule"},
            "delivery_channels": {"controlled_fault", "rule"},
            "is_v5": True,
        }
    return None


@contextmanager
def slot_recovery_lock(batch_dir: Path, case: str, slot: int):
    """Cross-process exclusive advisory lock ensuring two competing resume processes submit a slot at most once."""
    locks_dir = batch_dir / ".locks"
    locks_dir.mkdir(parents=True, exist_ok=True)
    lock_file = locks_dir / f"{case}__{slot:04d}.lock"
    with lock_file.open("a+", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield lock_file
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def compute_snapshot_digest(code_dir: Path) -> str:
    """Deterministic SHA-256 over all Python/JSON/BDDL files inside a batch code/ snapshot."""
    if not code_dir.is_dir():
        raise SnapshotMismatchError(f"missing snapshot directory: {code_dir}")
    h = hashlib.sha256()
    files = sorted(
        p for p in code_dir.rglob("*") if p.is_file() and "__pycache__" not in p.parts
    )
    if not files:
        raise SnapshotMismatchError(f"empty snapshot directory: {code_dir}")
    for file in files:
        rel = file.relative_to(code_dir).as_posix().encode("utf-8")
        h.update(rel + b"\0" + file.read_bytes() + b"\0")
    return h.hexdigest()


def inspect_slot(slot_dir: Path, *, root: Path | None = None) -> SlotInspection:
    """Inspect a single slot directory without mutating any files."""
    rel = str(slot_dir.relative_to(root)) if root is not None else str(slot_dir)
    if not slot_dir.is_dir():
        return SlotInspection(
            rel, "unstarted", 0, 0, False, False, False, "rerun_native_and_replay", "directory absent"
        )
    has_native = (slot_dir / "native.json").is_file()
    has_score = (slot_dir / "score.json").is_file()
    issued = _count_jsonl_lines(slot_dir / "issued.jsonl")
    native_lines = _count_jsonl_lines(slot_dir / "native.jsonl")
    returned = max(0, native_lines - 1) if native_lines > 0 else 0
    ambiguous = issued != returned

    if has_native and has_score:
        meta = _read_json(slot_dir / "native.json")
        score = _read_json(slot_dir / "score.json")
        if meta.get("steps") == issued == returned == score.get("replay_steps"):
            return SlotInspection(
                rel, "complete", issued, returned, False, True, True, "keep_complete", "verified"
            )
        return SlotInspection(
            rel,
            "corrupted",
            issued,
            returned,
            True,
            True,
            True,
            "investigate",
            f"step mismatch: native.json={meta.get('steps')} issued={issued} returned={returned} replay={score.get('replay_steps')}",
        )

    if has_native and not has_score:
        meta = _read_json(slot_dir / "native.json")
        if meta.get("steps") == issued == returned:
            return SlotInspection(
                rel,
                "needs_replay_only",
                issued,
                returned,
                False,
                True,
                False,
                "replay_only",
                "native execution complete; only independent replay missing",
            )
        return SlotInspection(
            rel,
            "corrupted",
            issued,
            returned,
            True,
            True,
            False,
            "investigate",
            f"native.json steps={meta.get('steps')} disagrees with issued={issued}/returned={returned}",
        )

    if issued > 0 or native_lines > 0 or (slot_dir / "request.json").is_file():
        detail = (
            f"ambiguous in-flight control ({issued} issued vs {returned} returned)"
            if ambiguous
            else f"clean interruption prefix ({issued} issued == {returned} returned)"
        )
        return SlotInspection(
            rel,
            "interrupted_prefix",
            issued,
            returned,
            ambiguous,
            False,
            False,
            "reconcile_before_rerun" if ambiguous else "rerun_native_and_replay",
            detail,
        )

    return SlotInspection(
        rel, "unstarted", 0, 0, False, False, False, "rerun_native_and_replay", "empty directory"
    )


def _expected_scope_for_row(registered_row: dict[str, Any]) -> str | None:
    if "variant_v5" in registered_row:
        return registered_row["variant_v5"].get("declaration_scope")
    ep = registered_row.get("episode") or {}
    suite = ep.get("suite")
    task_id = ep.get("task_id")
    if suite is not None and task_id is not None:
        bench = ep.get("benchmark", "libero-pro")
        return f"{bench}:{suite}:{task_id}"
    return None


def _verify_control_continuity(slot_dir: Path, expected_steps: int, ep: dict[str, Any]) -> dict:
    native_path = slot_dir / "native.jsonl"
    issued_path = slot_dir / "issued.jsonl"
    if not native_path.is_file() or not issued_path.is_file():
        raise RegistrationMismatchError(f"missing control logs in {slot_dir}")
    native_rows = _read_jsonl(native_path)
    issued_rows = _read_jsonl(issued_path)
    if not native_rows:
        raise RegistrationMismatchError(f"empty native.jsonl header in {slot_dir}")
    header, *ticks = native_rows
    if len(ticks) != len(issued_rows) or len(ticks) != expected_steps:
        raise RegistrationMismatchError(
            f"control count mismatch in {slot_dir}: native={len(ticks)} issued={len(issued_rows)} expected={expected_steps}"
        )
    if "seed" not in header:
        raise RegistrationMismatchError(f"native.jsonl header lacks seed/initial-state identity in {slot_dir}")
    if ep.get("seed") is not None and header.get("seed") != ep.get("seed"):
        raise RegistrationMismatchError(
            f"initial-state seed mismatch in {slot_dir}: header={header.get('seed')} vs registered={ep.get('seed')}"
        )
    if ep.get("init_mode") == "seeded" and header.get("selected_init_state_index") is not None:
        raise RegistrationMismatchError(f"unexpected saved init index in seeded slot {slot_dir}")
    if ep.get("init_mode") == "saved":
        index = header.get("selected_init_state_index")
        if (type(index) is not int or not 0 <= index < 5 or type(ep.get("seed")) is not int
                or type(header["seed"]) is not int or ep["seed"] != index + 1
                or type(header.get("reset_ticks")) is not int or header["reset_ticks"] != 10
                or header.get("internal_timestep") != 10):
            raise RegistrationMismatchError(f"saved index, seed or reset timing mismatch in {slot_dir}")
    for field in ("qpos", "qvel"):
        vector = header.get(field)
        if not isinstance(vector, list) or not vector or not all(
            type(v) in (int, float) and math.isfinite(v) for v in vector
        ):
            raise RegistrationMismatchError(f"missing or invalid initial {field} in {slot_dir}")
    base_ts = header.get("internal_timestep")
    if type(base_ts) is not int:
        raise RegistrationMismatchError(f"missing reset timestep in {slot_dir}")
    for step, (cmd, tick) in enumerate(zip(issued_rows, ticks, strict=True), 1):
        if not cmd.get("action") or cmd["action"] != tick.get("action"):
            raise RegistrationMismatchError(f"issued vs native action mismatch at step {step} in {slot_dir}")
        if cmd.get("before_timestep") != base_ts + step - 1 or tick.get("internal_timestep") != base_ts + step:
            raise RegistrationMismatchError(f"control timestep discontinuity at step {step} in {slot_dir}")
    return header


def _verify_saved_receipt(slot_dir, batch_dir, row, request, header, score):
    """Saved-state evaluation has five distinct reservations in each task namespace."""
    ep = row["episode"]
    index = row.get("saved_index")
    if (batch_dir is None or ep.get("init_mode") != "saved" or ep.get("benchmark") != "libero-pro"
            or type(index) is not int or not 0 <= index < 5 or type(ep.get("task_id")) is not int
            or ep["task_id"] < 0 or not isinstance(ep.get("suite"), str) or not ep["suite"].isidentifier()
            or type(ep.get("seed")) is not int or ep["seed"] != index+1
            or type(header.get("selected_init_state_index")) is not int
            or header["selected_init_state_index"] != index or ep.get("max_steps") != 2200
            or type(request.get("saved_index")) is not int or request["saved_index"] != index
            or request.get("stage") != "evaluation" or request.get("episode") != ep
            or not row.get("instruction") or request.get("instruction") != row["instruction"]
            or "variant_v5" in row or row.get("fault") or row.get("outage") or row.get("keyframes")):
        raise RegistrationMismatchError("invalid formal saved-state binding")
    reservation = batch_dir / "saved" / ep["suite"] / str(ep["task_id"]) / f"{index}.json"
    if (not reservation.is_file() or reservation.resolve() != reservation.absolute()
            or slot_dir.resolve() != slot_dir.absolute() or batch_dir.resolve() not in slot_dir.resolve().parents):
        raise RegistrationMismatchError("missing or redirected saved-state reservation")
    actual = _read_json(reservation)
    expected = dict(episode=ep, saved_index=index, folder=str(slot_dir.relative_to(batch_dir)))
    if json.dumps(actual, sort_keys=True) != json.dumps(expected, sort_keys=True):
        raise RegistrationMismatchError("saved-state reservation differs from episode")
    digest = initial_state_digest(header)
    if request.get("expected_initial") != digest or row.get("expected_initial") != digest:
        raise RegistrationMismatchError("saved-state reset differs from admitted layout")
    if score is not None and (
            type(score.get("saved_index")) is not int or score["saved_index"] != index
            or score.get("episode") != ep or score.get("replay_initial_state_sha256") != digest
            or type(score.get("reset_steps")) is not int or score["reset_steps"] != 10
            or type(score.get("pid")) is not int or type(request.get("pid")) is not int
            or min(score["pid"], request["pid"]) <= 0 or score["pid"] == request["pid"]):
        raise RegistrationMismatchError("saved-state replay identity mismatch")


def verify_slot_identity(
    slot_dir: Path,
    registered_row: dict[str, Any],
    *,
    plan: dict[str, Any] | None = None,
    batch_dir: Path | None = None,
    expected_snapshot_sha256: str | None = None,
    code_dir: Path | None = None,
    require_complete: bool = False,
    verify_existing_row: bool = False,
) -> dict[str, Any]:
    """Verify full slot identity across plan, snapshot, initial state, instruction, variant, BDDL, declarations, author, and controls.

    Refuses crediting when ANY field disagrees OR when required identity evidence is absent.
    """
    eff_snapshot = expected_snapshot_sha256 or (plan.get("snapshot_sha256") if plan else None)
    eff_code_dir = code_dir or ((batch_dir / "code") if batch_dir is not None else None)
    if eff_snapshot is not None and eff_code_dir is not None:
        actual = compute_snapshot_digest(eff_code_dir)
        if actual != eff_snapshot:
            raise SnapshotMismatchError(
                f"snapshot mismatch: expected {eff_snapshot[:12]}, got {actual[:12]}"
            )

    req_file = slot_dir / "request.json"
    if not req_file.is_file():
        if require_complete or (slot_dir / "native.json").exists() or (slot_dir / "score.json").exists():
            raise RegistrationMismatchError(f"missing request.json in {slot_dir}")
        return {"verified": True, "unstarted": True}

    req = _read_json(req_file)
    strict = bool(plan and plan.get("identity_version") in (2, 3))
    if plan and plan.get("fixture_policy"):
        if not plan["fixture_policy"] == registered_row.get("fixture_policy") == req.get("fixture_policy"):
            raise RegistrationMismatchError("fixture registration mismatch")
        if req.get("delivery_policy") != plan.get("delivery_policy"):
            raise RegistrationMismatchError("delivery registration mismatch")
    if plan and req.get("mujoco_version") != plan.get("mujoco_version"):
        raise RegistrationMismatchError("MuJoCo registration differs from native runtime")
    if plan and req.get("placement_version") != plan.get("placement_version"):
        raise RegistrationMismatchError("scene construction differs from registration")
    if strict:
        required = {"batch", "case", "slot", "planner", "snapshot_sha256"}
        if registered_row.get("instruction"):
            required.add("instruction")
        if "variant_v5" in registered_row:
            required.update(("variant_id", "bddl_sha256", "variant_params_sha256", "declaration_scope"))
        if missing := required.difference(req):
            raise RegistrationMismatchError(f"missing request identity fields: {sorted(missing)}")
    reg_ep = registered_row.get("episode")
    if req.get("episode") != reg_ep or req.get("index") != registered_row.get("index"):
        raise RegistrationMismatchError(
            f"slot request.json episode/index mismatch for {slot_dir}: "
            f"got index={req.get('index')} ep={req.get('episode')}, "
            f"expected index={registered_row.get('index')} ep={reg_ep}"
        )
    if "case" in req and req["case"] != registered_row.get("case"):
        raise RegistrationMismatchError(
            f"request.json case mismatch for {slot_dir}: {req['case']!r} != {registered_row.get('case')!r}"
        )
    if "slot" in req and req["slot"] != registered_row.get("slot"):
        raise RegistrationMismatchError(
            f"request.json slot mismatch for {slot_dir}: {req['slot']!r} != {registered_row.get('slot')!r}"
        )
    if "snapshot_sha256" in req and eff_snapshot is not None and req["snapshot_sha256"] != eff_snapshot:
        raise SnapshotMismatchError(
            f"request.json snapshot_sha256 mismatch for {slot_dir}: "
            f"{str(req['snapshot_sha256'])[:12]} != {eff_snapshot[:12]}"
        )
    if batch_dir is not None and "batch" in req and req["batch"] != batch_dir.name:
        raise RegistrationMismatchError(
            f"request.json batch mismatch for {slot_dir}: {req['batch']!r} != {batch_dir.name!r}"
        )

    eff_planner = registered_row.get("planner") or (plan.get("planner") if plan else None)
    if "planner" in req and eff_planner is not None and req["planner"] != eff_planner:
        raise RegistrationMismatchError(
            f"request.json planner mismatch for {slot_dir}: {req['planner']!r} != {eff_planner!r}"
        )

    vmeta = registered_row.get("variant_v5")
    expected_instruction = (
        vmeta.get("instruction") if isinstance(vmeta, dict) else registered_row.get("instruction")
    )
    if expected_instruction and "instruction" in req and req["instruction"] != expected_instruction:
        raise RegistrationMismatchError(
            f"request.json instruction mismatch for {slot_dir}: "
            f"{req['instruction']!r} != {expected_instruction!r}"
        )

    # Verify batch-level dev-declarations and variant BDDL when variant_v5 is registered
    expected_dev_decl: dict[str, Any] | None = None
    if isinstance(vmeta, dict):
        if strict and vmeta.get("variant_params_version") != 2:
            raise RegistrationMismatchError("missing variant parameter version")
        if "variant_id" in req and req["variant_id"] != vmeta.get("variant_id"):
            raise RegistrationMismatchError(
                f"request.json variant_id mismatch for {slot_dir}: {req['variant_id']!r} != {vmeta.get('variant_id')!r}"
            )
        if "bddl_sha256" in req and req["bddl_sha256"] != vmeta.get("bddl_sha256"):
            raise RegistrationMismatchError(f"request.json bddl_sha256 mismatch for {slot_dir}")
        if "declaration_scope" in req and req["declaration_scope"] != vmeta.get("declaration_scope"):
            raise RegistrationMismatchError(f"request.json declaration_scope mismatch for {slot_dir}")
        if "variant_params_sha256" in req:
            expected_vp_sha = verified_variant_digest(vmeta)
            if req["variant_params_sha256"] != expected_vp_sha:
                raise RegistrationMismatchError(f"request.json variant_params_sha256 mismatch for {slot_dir}")

        if batch_dir is not None:
            bddl_rel = vmeta.get("bddl_relpath")
            if bddl_rel:
                bddl_file = batch_dir / bddl_rel
                if not bddl_file.is_file():
                    raise RegistrationMismatchError(f"missing registered variant BDDL: {bddl_file}")
                actual_bddl_sha = hashlib.sha256(bddl_file.read_text(encoding="utf-8").encode("utf-8")).hexdigest()
                if actual_bddl_sha != vmeta.get("bddl_sha256"):
                    raise RegistrationMismatchError(
                        f"variant BDDL digest mismatch for {bddl_file}: {actual_bddl_sha[:12]} != {str(vmeta.get('bddl_sha256'))[:12]}"
                    )
            dev_decl_file = batch_dir / (plan.get("dev_declarations", "dev-declarations.json") if plan else "dev-declarations.json")
            if not dev_decl_file.is_file():
                raise RegistrationMismatchError("missing development declaration bundle")
            bundle = _read_json(dev_decl_file)
            decls = bundle.get("declarations") or {}
            bundle_sha = _sha256_json(decls)
            if bundle.get("bundle_sha256") != bundle_sha:
                raise RegistrationMismatchError(f"dev-declarations.json internal SHA-256 mismatch: {dev_decl_file}")
            if plan and plan.get("dev_declarations_sha256") and bundle_sha != plan["dev_declarations_sha256"]:
                raise RegistrationMismatchError(
                    f"dev-declarations.json differs from registered plan digest: {bundle_sha[:12]} != {plan['dev_declarations_sha256'][:12]}"
                )
            scope = vmeta.get("declaration_scope")
            if scope not in decls:
                raise RegistrationMismatchError(f"missing declaration {scope!r} in {dev_decl_file}")
            expected_dev_decl = decls[scope]
            if vmeta.get("declaration_sha256") and _sha256_json(expected_dev_decl) != vmeta["declaration_sha256"]:
                raise RegistrationMismatchError(f"declaration digest mismatch for {scope!r}")

    has_native = (slot_dir / "native.json").is_file()
    has_score = (slot_dir / "score.json").is_file()
    native_meta = _read_json(slot_dir / "native.json") if has_native else None
    score_meta = _read_json(slot_dir / "score.json") if has_score else None

    if require_complete and not (has_native and has_score):
        raise RegistrationMismatchError(f"slot {slot_dir} is not complete (native={has_native}, score={has_score})")

    # Variant receipts (native-variant.json / replay-variant.json)
    nv_path = slot_dir / "native-variant.json"
    rv_path = slot_dir / "replay-variant.json"
    if isinstance(vmeta, dict):
        if has_native or has_score or require_complete:
            if not nv_path.is_file():
                raise RegistrationMismatchError(f"missing native-variant.json for variant slot {slot_dir}")
            nv = _read_json(nv_path)
            for key in ("variant_id", "bddl_sha256", "declaration_scope", "condition"):
                if nv.get(key) != vmeta.get(key):
                    raise RegistrationMismatchError(
                        f"native-variant.json {key} mismatch in {slot_dir}: "
                        f"{nv.get(key)!r} != {vmeta.get(key)!r}"
                    )
            if list(nv.get("axes", ())) != list(vmeta.get("axes", ())):
                raise RegistrationMismatchError(
                    f"native-variant.json axes mismatch in {slot_dir}: {nv.get('axes')!r} != {vmeta.get('axes')!r}"
                )
            if "variant_params_sha256" in nv:
                exp_vp = verified_variant_digest(vmeta)
                if nv["variant_params_sha256"] != exp_vp:
                    raise RegistrationMismatchError(f"native-variant.json variant_params_sha256 mismatch in {slot_dir}")
            if "camera_dx_m" in vmeta:
                cam_dx = (nv.get("camera") or {}).get("dx_m")
                if cam_dx is None or abs(float(cam_dx) - float(vmeta["camera_dx_m"])) > 1e-6:
                    raise RegistrationMismatchError(f"native-variant.json camera shift mismatch in {slot_dir}")
            if "tint" in vmeta and nv.get("tint_object") != vmeta.get("tint_object"):
                raise RegistrationMismatchError(f"native-variant.json tint_object mismatch in {slot_dir}")
            verify_fixture_scale(vmeta, nv)
            if "scale_object" in vmeta:
                actual_scale_obj = nv.get("scale_object") or (nv.get("geometry_scale") or {}).get("object")
                if actual_scale_obj != vmeta.get("scale_object"):
                    raise RegistrationMismatchError(f"native-variant.json scale_object mismatch in {slot_dir}")
                geometry = nv.get("geometry_scale") or {}
                if geometry.get("scale_xyz") != vmeta.get("scale_xyz") or nv.get(
                    "scale_xyz", geometry.get("scale_xyz")
                ) != vmeta.get("scale_xyz"):
                    raise RegistrationMismatchError(f"native-variant.json scale_xyz mismatch in {slot_dir}")
            if has_score or require_complete:
                if not rv_path.is_file():
                    raise RegistrationMismatchError(f"missing replay-variant.json for scored variant slot {slot_dir}")
                rv = _read_json(rv_path)
                if rv != nv:
                    raise RegistrationMismatchError(f"replay-variant.json differs from native-variant.json in {slot_dir}")
    elif nv_path.is_file() or rv_path.is_file():
        raise RegistrationMismatchError(
            f"unexpected variant receipt found in non-variant slot {slot_dir}"
        )

    # Control continuity and initial state check when native finished
    if has_native and native_meta is not None:
        header = _verify_control_continuity(slot_dir, int(native_meta.get("steps", -1)), reg_ep or {})
        if plan and plan.get("stage") == "7-formal":
            _verify_saved_receipt(slot_dir, batch_dir, registered_row, req, header, score_meta)
        if req.get("placement_version") != header.get("placement", {}).get("version"):
            raise RegistrationMismatchError("missing or inconsistent placement evidence")
        if "initial_state_sha256" in native_meta or (plan and plan.get("identity_version") in (2, 3)):
            digest = initial_state_digest(header)
            if native_meta.get("initial_state_sha256") != digest or (
                has_score and score_meta.get("initial_state_sha256") != digest
            ):
                raise RegistrationMismatchError(f"initial state differs from recorded state in {slot_dir}")

        if plan and plan.get("identity_version") == 3:
            if registered_row.get("expected_initial") and registered_row["expected_initial"] != digest:
                raise RegistrationMismatchError(f"initial state differs from scene check in {slot_dir}")
            if req.get("identity_version") != 3 or native_meta.get("evidence_sha256") != native_evidence_digest(slot_dir):
                raise RegistrationMismatchError(f"changed native evidence in {slot_dir}")
            if has_score:
                from cap_harness.validation.evaluators.support_impulse import assess

                if score_meta.get("native_sha256") != _sha256_json(native_meta):
                    raise RegistrationMismatchError(f"changed native summary in {slot_dir}")
                if score_meta.get("receipt_sha256") != _sha256_json(
                    {k: v for k, v in score_meta.items() if k != "receipt_sha256"}
                ):
                    raise RegistrationMismatchError(f"changed terminal evidence in {slot_dir}")
                if score_meta.get("replay_status") == "complete":
                    for spec in score_meta["declaration"]["support"]:
                        audit = score_meta.get("support_audit", {}).get(spec["item"], {})
                        derived = assess(audit.get("trace", []), spec["minimum_weight_fraction"])
                        if any(audit.get(k) != v for k, v in derived.items()):
                            raise RegistrationMismatchError(f"invalid substep audit in {slot_dir}")

    # Events check: instruction & author/planner identity
    events_path = slot_dir / "events.jsonl"
    proposals: list[dict[str, Any]] = []
    attempts: list[dict[str, Any]] = []
    if events_path.is_file():
        for ev in _read_jsonl(events_path):
            if ev.get("event") == "proposal":
                proposals.append(ev)
            elif ev.get("event") == "author_attempt":
                attempts.append(ev)

    limit = registered_row.get("prereg_budget_limit")
    if req.get("prereg_budget_limit") != limit or (limit is not None and (
            type(limit) is not int or not 0 < limit <= reg_ep["max_steps"]
            or (has_native and native_meta["steps"] > limit))):
        raise RegistrationMismatchError("strategy control budget mismatch")
    if req.get("fault") != registered_row.get("fault"):
        raise RegistrationMismatchError("fault schedule mismatch")
    settings = (plan or {}).get("author_settings")
    author_kind = (eff_planner or "").partition("+")[0]
    subscription = (plan or {}).get("channel") == "codex_subscription" and author_kind == "v5-astra"
    fixed_rule = subscription and plan.get("stage") == "5-recovery"
    if subscription or "subscription" in req:
        from vericap_astra_subscription import verify_slot

        if not subscription:
            raise RegistrationMismatchError("subscription channel missing from registration")
        try:
            verify_slot(slot_dir, req, plan, attempts, proposals, limit or reg_ep["max_steps"])
        except (ValueError, KeyError, TypeError, OSError, RuntimeError) as exc:
            raise RegistrationMismatchError("unverified subscription delivery") from exc
    if author_kind in ("v5-codex", "v5-codex-recovery"):
        from .author_settings import author_settings

        if settings != author_settings(eff_planner) or settings != req.get("author_settings"):
            raise RegistrationMismatchError("unregistered Codex settings")
        recovery = author_kind == "v5-codex-recovery"
        if recovery and (not proposals or proposals[0].get("turn") != 0 or
                         proposals[0]["author_meta"].get("author_mode") != "rule" or
                         proposals[0]["author_meta"].get("delivery_channel") != "rule"):
            raise RegistrationMismatchError("missing fixed opening")
        from .semantics import rule_baseline_v5

        if recovery and proposals[0].get("code") != rule_baseline_v5(expected_instruction):
            raise RegistrationMismatchError("fixed opening differs from rule")
        model_proposals = proposals[int(recovery):]
        journal = slot_dir/"author_attempts.jsonl"
        if (attempts or journal.exists()) and _read_jsonl(journal) != attempts:
            raise RegistrationMismatchError("inconsistent Codex attempt journal")
        ids = list(dict.fromkeys(a["attempt_id"] for a in attempts))
        if len(ids) > 3-int(recovery) or len(attempts)!=3*len(ids):
            raise RegistrationMismatchError("invalid Codex attempt count")
        replies=[]
        for i,identity in enumerate(ids):
            seq=attempts[3*i:3*i+3]
            if [a["phase"] for a in seq]!=["queued","started","finished"]:
                raise RegistrationMismatchError("incomplete attempt")
            for att in seq:
                if (att.get("model_id")!=settings["model"] or att.get("reasoning_effort")!=settings["reasoning_effort"]
                        or att.get("turn")!=i+int(recovery) or att["attempt_id"]!=identity
                        or att.get("delivery_channel")!="codex_cli" or att.get("author_mode")!="model_direct"):
                    raise RegistrationMismatchError("invalid Codex attribution")
            last=seq[-1]
            args = last.get("cli_argv", [])
            if (not isinstance(args, list) or args.count("-i") != 1
                    or args[args.index("-i")+1:args.index("-i")+2] != ["/public/view.png"]
                    or args.count("--model") != 1
                    or args[args.index("--model")+1:args.index("--model")+2] != [settings["model"]]
                    or [a for a in args if a.startswith("model_reasoning_effort=")] != [f'model_reasoning_effort="{settings["reasoning_effort"]}"']
                    or any(any(a.get(k)!=last.get(k) for k in ("cli_argv","view_sha256","request_sha256"))
                           for a in seq)):
                raise RegistrationMismatchError("changed Codex request")
            if (seq[0]["status"]!="queued" or seq[1]["status"]!="started" or
                last.get("status") not in ("succeeded","failed") or
                any(a.get("attempt_number")!=i+1 or a.get("timeout_s")!=180 for a in seq)):
                raise RegistrationMismatchError("invalid Codex lifecycle")
            if last.get("status")=="failed" and (i+1<len(ids) or (plan.get("ledger") and
                    (not last.get("failure_class") or "events" not in last))):
                raise RegistrationMismatchError("missing Codex rejection audit or unexpected retry")
            if last.get("status")=="succeeded":
                from vericap_codex_author import verify_events

                try:
                    verify_events(last)
                except (ValueError,KeyError,TypeError,PermissionError,RuntimeError) as exc:
                    raise RegistrationMismatchError("invalid Codex event audit") from exc
                if (last.get("delivery_uncertain") is not False or last.get("isolation_violation") is not False
                        or not last.get("usage") or last.get("reported_model") not in (None,settings["model"])
                        or last.get("reported_effort") not in (None,settings["reasoning_effort"])):
                    raise RegistrationMismatchError("unreconciled Codex submission")
                replies.append(last)
        if len(replies)!=len(model_proposals):
            raise RegistrationMismatchError("Codex reply count mismatch")
        for reply,prop in zip(replies,model_proposals,strict=True):
            meta=prop["author_meta"]
            if reply.get("raw_messages") != [meta.get("raw_output")]:
                raise RegistrationMismatchError("Codex output differs from journal")
            if any(meta.get(k)!=reply[k] for k in ("attempt_id","model_id","reasoning_effort",
                                                    "request_sha256","view_sha256","usage","cli_argv")):
                raise RegistrationMismatchError("Codex reply mismatch")
            if (plan or {}).get("delivery_policy") == "public-receipt-1":
                _verify_public_delivery(slot_dir, reply, prop, Path(plan["ledger"]))

    if author_kind in ("v5-agy", "v5-agy-recovery") and (
        author_kind == "v5-agy-recovery" or settings is not None or (plan or {}).get("identity_version") == 3
    ):
        from .author_ledger import validate_agy_receipt
        from .author_settings import author_settings

        if settings != author_settings(eff_planner) or settings != req.get("author_settings"):
            raise RegistrationMismatchError("unregistered agy settings")
        recovery = author_kind == "v5-agy-recovery"
        if recovery and (
            not proposals
            or proposals[0].get("turn") != 0
            or proposals[0]["author_meta"].get("author_mode") != "rule"
            or proposals[0]["author_meta"].get("delivery_channel") != "rule"
        ):
            raise RegistrationMismatchError("missing fixed rule opening for v5-agy-recovery")
        from .semantics import rule_baseline_v5

        if recovery and proposals[0].get("code") != rule_baseline_v5(expected_instruction):
            raise RegistrationMismatchError("fixed opening differs from rule")
        model_proposals = proposals[int(recovery):]
        journal = slot_dir / "author_attempts.jsonl"
        if (attempts or journal.exists()) and _read_jsonl(journal) != attempts:
            raise RegistrationMismatchError("inconsistent agy attempt journal")
        ids = list(dict.fromkeys(a["attempt_id"] for a in attempts))
        if len(ids) > 3 - int(recovery) or len(attempts) != 3 * len(ids):
            raise RegistrationMismatchError("invalid agy attempt count")
        replies = []
        for i, identity in enumerate(ids):
            seq = attempts[3 * i : 3 * i + 3]
            if [a["phase"] for a in seq] != ["queued", "started", "finished"]:
                raise RegistrationMismatchError("incomplete agy attempt lifecycle")
            last = seq[-1]
            for att in seq:
                if (
                    att.get("model_id") != settings["model"]
                    or att.get("effort") != settings["effort"]
                    or att.get("turn") != i + int(recovery)
                    or att.get("attempt_id") != identity
                    or att.get("attempt_number") != i + 1
                    or att.get("provider") != "gemini_agy_cli"
                    or att.get("delivery_channel") != "agy_cli_auto"
                    or att.get("author_mode") != "model_direct"
                ):
                    raise RegistrationMismatchError("invalid agy attribution")
            last = seq[-1]
            if (
                seq[0].get("status") != "queued"
                or seq[1].get("status") != "in_flight"
                or last.get("status") not in ("succeeded", "failed")
                or any(
                    any(a.get(k) != last.get(k) for k in ("cli_argv", "view_sha256", "request_sha256"))
                    for a in seq
                )
            ):
                raise RegistrationMismatchError("invalid agy lifecycle or changed request")
            if last.get("status") == "succeeded":
                vcheck = validate_agy_receipt(
                    last,
                    expected_attempt_id=identity,
                    expected_model_id=settings["model"],
                    expected_effort=settings["effort"],
                )
                if not vcheck["accepted"]:
                    raise RegistrationMismatchError(
                        f"rejected agy receipt in {slot_dir}: {vcheck['reasons']}"
                    )
                if not (plan and plan.get("ledger")):
                    raise RegistrationMismatchError("missing required plan ledger for agy verification")
                lpath = Path(plan["ledger"])
                if not lpath.is_file():
                    raise RegistrationMismatchError(f"missing agy ledger: {lpath}")
                matched = [r for r in _read_jsonl(lpath) if r["attempt_id"] == identity]
                stripped_seq = [_strip_attempt_event_wrapper(r) for r in seq]
                if (
                    len(matched) != 3
                    or [r["phase"] for r in matched] != ["queued", "started", "finished"]
                    or stripped_seq != matched
                ):
                    raise RegistrationMismatchError("agy slot journal does not match master ledger")
                sfile = last.get("stream_file")
                if not isinstance(sfile, str) or sfile != f"{identity}.jsonl":
                    raise RegistrationMismatchError("invalid agy stream_file")
                sp = (lpath.parent / sfile).resolve()
                if sp.parent != lpath.parent.resolve() or not sp.is_file() or hashlib.sha256(sp.read_bytes()).hexdigest() != last.get("stream_sha256"):
                    raise RegistrationMismatchError("agy stream file missing, escaped, or sha256 mismatch")
                replies.append(last)
            elif i + 1 < len(ids):
                raise RegistrationMismatchError("unexpected retry after non-success agy attempt")
        if len(replies) != len(model_proposals):
            raise RegistrationMismatchError("agy reply count mismatch")
        budget_limit = int(
            registered_row.get("prereg_budget_limit")
            or (registered_row.get("episode") or {}).get("max_steps")
            or 2200
        )
        for reply, prop in zip(replies, model_proposals, strict=True):
            meta = prop["author_meta"]
            if any(
                meta.get(k) != reply.get(k)
                for k in ("attempt_id", "model_id", "effort", "request_sha256", "view_sha256", "usage")
            ):
                raise RegistrationMismatchError("agy proposal metadata differs from receipt")
            raw_sha = reply.get("raw_output_sha256")
            raw_out = str(meta.get("raw_output") or "")
            if not raw_out.strip() or not isinstance(raw_sha, str) or hashlib.sha256(raw_out.encode("utf-8")).hexdigest() != raw_sha:
                raise RegistrationMismatchError("agy raw output missing or digest mismatch")
            if (plan or {}).get("delivery_policy") == "public-receipt-1":
                if not (plan and plan.get("ledger")):
                    raise RegistrationMismatchError("missing required plan ledger for agy public delivery")
                _verify_agy_public_delivery(
                    slot_dir, reply, prop, Path(plan["ledger"]), budget_limit=budget_limit
                )

    if settings and (eff_planner or "").partition("+")[0] in {"v5-agy", "v5-agy-recovery", "v5-astra", "v5-exchange"}:
        if settings != req.get("author_settings"):
            raise RegistrationMismatchError(f"author settings differ from registration in {slot_dir}")
        effort_key = "effort" if "effort" in settings else "reasoning_effort"
        for idx_p, prop in enumerate(proposals):
            if idx_p == 0 and (author_kind == "v5-agy-recovery" or fixed_rule):
                continue
            meta = prop.get("author_meta") or {}
            if meta.get("model_id") != settings["model"] or meta.get(effort_key) != settings[effort_key]:
                raise RegistrationMismatchError(f"proposal model or effort differs from registration in {slot_dir}")
    if plan and plan.get("identity_version") == 3 and "agy" in eff_planner and author_kind != "v5-agy-recovery":
        if not attempts or any(a.get("model_id") != plan["model"] for a in attempts):
            raise RegistrationMismatchError(f"unregistered model identity in {slot_dir}")
    if expected_instruction and proposals:
        for prop in proposals:
            if prop.get("instruction") != expected_instruction:
                raise RegistrationMismatchError(
                    f"proposal instruction mismatch in {slot_dir}: "
                    f"{prop.get('instruction')!r} != {expected_instruction!r}"
                )

    author_sig = expected_author_signature(eff_planner)
    if subscription:
        author_sig = dict(author_sig, delivery_channels={"codex_subscription"})
    if author_sig is not None and (has_native or has_score or require_complete):
        if proposals:
            for index, prop in enumerate(proposals):
                if index == 0 and (author_kind in ("v5-codex-recovery", "v5-agy-recovery") or fixed_rule):
                    continue
                ameta = prop.get("author_meta") or {}
                amode = ameta.get("author_mode")
                achannel = ameta.get("delivery_channel")
                if amode not in author_sig["author_modes"]:
                    raise RegistrationMismatchError(
                        f"author_mode mismatch in {slot_dir}: got {amode!r}, expected one of {sorted(author_sig['author_modes'])} for planner {eff_planner!r}"
                    )
                if achannel is not None and achannel not in author_sig["delivery_channels"]:
                    raise RegistrationMismatchError(
                        f"delivery_channel mismatch in {slot_dir}: got {achannel!r}, expected one of {sorted(author_sig['delivery_channels'])} for planner {eff_planner!r}"
                    )
        elif attempts:
            for att in attempts:
                amode = att.get("author_mode")
                achannel = att.get("delivery_channel")
                if amode is not None and amode not in author_sig["author_modes"]:
                    raise RegistrationMismatchError(
                        f"author_attempt author_mode mismatch in {slot_dir}: {amode!r} for planner {eff_planner!r}"
                    )
                if achannel is not None and achannel not in author_sig["delivery_channels"]:
                    raise RegistrationMismatchError(
                        f"author_attempt delivery_channel mismatch in {slot_dir}: {achannel!r} for planner {eff_planner!r}"
                    )
        elif require_complete and author_sig.get("is_v5"):
            # If a v5 slot reports program=='ok' with zero proposals and no recorded planner in request.json, identity is unverified!
            if native_meta and native_meta.get("program") == "ok":
                raise RegistrationMismatchError(
                    f"missing author provenance (no proposal events) for completed v5 slot {slot_dir}"
                )
            if "planner" not in req:
                raise RegistrationMismatchError(
                    f"unidentifiable failed slot {slot_dir}: lacks both request.json['planner'] and author events"
                )

    # Independent score verification
    verdict: dict[str, Any] | None = None
    if has_score and score_meta is not None:
        from cap_harness.validation.common_replay import score_common_receipt

        for field in ("batch", "case", "slot", "planner", "mujoco_version", "placement_version",
                      "snapshot_sha256", "variant_id",
                      "bddl_sha256", "variant_params_sha256", "declaration_scope"):
            if (strict or field in score_meta) and score_meta.get(field) != req.get(field):
                raise RegistrationMismatchError(f"score.json {field} differs from request")
        if "episode" not in score_meta:
            raise RegistrationMismatchError(f"score.json missing episode identity in {slot_dir}")
        if score_meta["episode"] != reg_ep:
            raise RegistrationMismatchError(
                f"score.json episode mismatch in {slot_dir}: {score_meta['episode']} != {reg_ep}"
            )
        expected_scope = _expected_scope_for_row(registered_row)
        actual_decl = score_meta.get("declaration") or {}
        if expected_scope is not None and actual_decl.get("scope") != expected_scope:
            raise RegistrationMismatchError(
                f"score.json declaration scope mismatch in {slot_dir}: "
                f"{actual_decl.get('scope')!r} != {expected_scope!r}"
            )
        if expected_dev_decl is not None and actual_decl != expected_dev_decl:
            raise RegistrationMismatchError(
                f"score.json declaration content differs from registered dev-declarations.json in {slot_dir}"
            )
        if "snapshot_sha256" in score_meta and eff_snapshot is not None and score_meta["snapshot_sha256"] != eff_snapshot:
            raise SnapshotMismatchError(f"score.json snapshot_sha256 mismatch in {slot_dir}")
        if "planner" in score_meta and eff_planner is not None and score_meta["planner"] != eff_planner:
            raise RegistrationMismatchError(f"score.json planner mismatch in {slot_dir}")

        # Ensure VERICAP_DEV_DECLARATIONS points at batch dev-declarations.json when validating dev-variant receipt
        prev_dev_env = os.environ.get("VERICAP_DEV_DECLARATIONS")
        try:
            if isinstance(vmeta, dict) and batch_dir is not None:
                dev_decl_file = batch_dir / (plan.get("dev_declarations", "dev-declarations.json") if plan else "dev-declarations.json")
                if dev_decl_file.is_file():
                    os.environ["VERICAP_DEV_DECLARATIONS"] = str(dev_decl_file.resolve())
            verdict = score_common_receipt(score_meta)
        finally:
            if prev_dev_env is None:
                os.environ.pop("VERICAP_DEV_DECLARATIONS", None)
            else:
                os.environ["VERICAP_DEV_DECLARATIONS"] = prev_dev_env

        if native_meta is not None:
            if score_meta.get("replay_steps") != native_meta.get("steps"):
                raise RegistrationMismatchError(
                    f"score.json replay_steps ({score_meta.get('replay_steps')}) != native.json steps ({native_meta.get('steps')}) in {slot_dir}"
                )

    # Verify existing row.json agrees with recomputed verdict and native metadata
    row_path = slot_dir / "row.json"
    if verify_existing_row:
        if not row_path.is_file():
            raise RegistrationMismatchError(f"missing row.json in {slot_dir}")
        if verdict is None or native_meta is None or score_meta is None:
            raise RegistrationMismatchError(f"cannot validate row.json without complete score/native in {slot_dir}")
        row_data = _read_json(row_path)
        expected_passed = bool(verdict["independent_success"] is True and native_meta.get("program") == "ok")
        expected_lost = {
            k: entry["first_lost"]
            for k, entry in score_meta.get("protection", {}).items()
            if entry.get("first_lost") is not None
        }
        checks = [
            ("passed", row_data.get("passed"), expected_passed),
            ("independent", row_data.get("independent"), verdict["independent_success"]),
            ("status", row_data.get("status"), score_meta.get("replay_status")),
            ("program", row_data.get("program"), native_meta.get("program")),
            ("steps", row_data.get("steps"), native_meta.get("steps")),
            ("replay_steps", row_data.get("replay_steps"), score_meta.get("replay_steps")),
            ("scoring_steps", row_data.get("scoring_steps"), score_meta.get("scoring_steps")),
            ("lost", row_data.get("lost", {}), expected_lost),
        ]
        if plan and "development_review" in plan:
            from cap_harness.validation.evaluators.development import VERSION, review_development

            if plan["development_review"] != VERSION or plan.get("phase") != "dev":
                raise RegistrationMismatchError("unregistered development review")
            independent = review_development(
                score_meta, _read_json(slot_dir / "bindings.json"), registered_row, verdict=verdict
            )
            checks.append(("development", row_data.get("development"), independent))
        for field_name, got, exp in checks:
            if got != exp:
                raise RegistrationMismatchError(
                    f"row.json {field_name} mismatch in {slot_dir}: got {got!r}, expected {exp!r}"
                )

    return {
        "verified": True,
        "planner": eff_planner,
        "scope": _expected_scope_for_row(registered_row),
        "verdict": verdict,
    }


def guard_slot_submission(
    slot_dir: Path,
    registered_row: dict[str, Any],
    *,
    phase: str,
    expected_snapshot_sha256: str | None = None,
    code_dir: Path | None = None,
    plan: dict[str, Any] | None = None,
    batch_dir: Path | None = None,
    allow_reconciled_ambiguous: bool = False,
) -> SlotInspection:
    """Enforce no duplicate submission, no ambiguous-delivery rerun, exact identity, and snapshot version."""
    eff_snapshot = expected_snapshot_sha256 or (plan.get("snapshot_sha256") if plan else None)
    eff_code_dir = code_dir or ((batch_dir / "code") if batch_dir is not None else None)
    if eff_snapshot is not None and eff_code_dir is not None:
        actual = compute_snapshot_digest(eff_code_dir)
        if actual != eff_snapshot:
            raise SnapshotMismatchError(
                f"snapshot mismatch: expected {eff_snapshot[:12]}, got {actual[:12]}"
            )

    insp = inspect_slot(slot_dir)
    if phase == "native":
        if (plan or {}).get("channel") == "codex_subscription" and insp.status == "interrupted_prefix":
            raise DuplicateSubmissionError("interrupted subscription slot requires prefix review, never restart native")
        if insp.has_native_json or insp.has_score_json:
            raise DuplicateSubmissionError(
                f"refusing duplicate native submission for already-finalized slot {slot_dir}"
            )
        if insp.status == "corrupted":
            raise RecoveryError(f"refusing native submission for corrupted slot {slot_dir}: {insp.detail}")
        if insp.delivery_ambiguous and not allow_reconciled_ambiguous:
            raise AmbiguousDeliveryError(
                f"refusing native resubmission for delivery-ambiguous prefix "
                f"({insp.issued_ticks} issued vs {insp.returned_ticks} returned) at {slot_dir}; "
                "reconcile before rerunning"
            )
    elif phase == "replay":
        if insp.has_score_json:
            raise DuplicateSubmissionError(
                f"refusing duplicate replay submission for already-scored slot {slot_dir}"
            )
        if not insp.has_native_json:
            raise RecoveryError(f"cannot replay slot without native.json: {slot_dir}")
        if insp.delivery_ambiguous or insp.status == "corrupted":
            raise RecoveryError(f"cannot replay inconsistent native log: {insp.detail}")
    else:
        raise ValueError(f"unknown phase: {phase!r}")

    req_file = slot_dir / "request.json"
    if req_file.is_file() or phase == "replay":
        verify_slot_identity(
            slot_dir,
            registered_row,
            plan=plan,
            batch_dir=batch_dir,
            expected_snapshot_sha256=eff_snapshot,
            code_dir=eff_code_dir,
            require_complete=False,
            verify_existing_row=False,
        )
    return insp


def verify_cached_model_exchange(
    cached_exchange_dir: Path, current_request: dict[str, Any], current_view_png: bytes
) -> str:
    """Deliver a cached reply ONLY when public request JSON and view PNG match byte-for-byte."""
    cached_req_path = cached_exchange_dir / "request.json"
    cached_view_path = cached_exchange_dir / "view.png"
    cached_reply_path = cached_exchange_dir / "reply.py"
    if not (cached_req_path.is_file() and cached_view_path.is_file() and cached_reply_path.is_file()):
        raise ModelRequestMismatchError(f"incomplete cached exchange directory: {cached_exchange_dir}")
    cached_req = _read_json(cached_req_path)
    if sha256_bytes(canonical_request_bytes(cached_req)) != sha256_bytes(
        canonical_request_bytes(current_request)
    ):
        raise ModelRequestMismatchError("cached public request JSON differs from current request")
    if sha256_bytes(cached_view_path.read_bytes()) != sha256_bytes(current_view_png):
        raise ModelRequestMismatchError("cached view.png differs from current observation")
    return cached_reply_path.read_text(encoding="utf-8").strip()


def plan_batch_recovery(batch_dir: Path) -> dict[str, Any]:
    """Read-only batch recovery audit preserving technical missing records separately."""
    plan = _read_json(batch_dir / "plan.json")
    inspections: list[dict[str, Any]] = []
    counts = {
        "complete": 0,
        "needs_replay_only": 0,
        "interrupted_prefix": 0,
        "unstarted": 0,
        "corrupted": 0,
    }
    ambiguous_prefixes: list[dict[str, Any]] = []
    for row in plan["rows"]:
        slot_dir = batch_dir / row["case"] / f"{row['slot']:04d}"
        insp = inspect_slot(slot_dir, root=batch_dir)
        counts[insp.status] += 1
        d = insp.to_dict()
        d["case"] = row["case"]
        d["slot_index"] = row["slot"]
        inspections.append(d)
        if insp.delivery_ambiguous:
            ambiguous_prefixes.append(d)
    return {
        "batch": batch_dir.name,
        "registered_slots": len(plan["rows"]),
        "counts": counts,
        "ambiguous_delivery_prefixes": ambiguous_prefixes,
        "slots": inspections,
    }


def audit_batches_directory(base_dir: Path, *, pattern: str = "*") -> dict[str, Any]:
    """Read-only directory scanner classifying batches and slots without hardcoding batch names.

    Mutually exclusive slot outcomes:
      passed, failed, unknown, native_only, interrupted_ambiguous, interrupted_clean,
      unstarted, corrupted, identity_mismatch.
    Directories lacking plan.json or having 0 rows are classified under no_task_dirs.
    Never writes or modifies any file in base_dir.
    """
    from cap_harness.validation.common_replay import score_common_receipt

    totals: dict[str, int] = {
        "batches": 0,
        "no_task_dirs": 0,
        "planned": 0,
        "passed": 0,
        "failed": 0,
        "unknown": 0,
        "native_only": 0,
        "interrupted_ambiguous": 0,
        "interrupted_clean": 0,
        "unstarted": 0,
        "corrupted": 0,
        "identity_mismatch": 0,
        "issued_ticks": 0,
        "returned_ticks": 0,
        "replay_steps": 0,
        "settlement_steps": 0,
        "total_bytes": 0,
    }
    batches_out: list[dict[str, Any]] = []
    no_task_list: list[str] = []
    ambiguous_slots: list[dict[str, Any]] = []
    identity_mismatches: list[dict[str, Any]] = []

    prev_dev_env = os.environ.get("VERICAP_DEV_DECLARATIONS")
    try:
        for entry in sorted(base_dir.glob(pattern)):
            if not entry.is_dir():
                continue
            plan_path = entry / "plan.json"
            if not plan_path.is_file():
                totals["no_task_dirs"] += 1
                no_task_list.append(entry.name)
                continue
            plan = _read_json(plan_path)
            rows = plan.get("rows")
            if not isinstance(rows, list) or not rows:
                totals["no_task_dirs"] += 1
                no_task_list.append(entry.name)
                continue

            decl_path = entry / plan.get("dev_declarations", "dev-declarations.json")
            os.environ.pop("VERICAP_DEV_DECLARATIONS", None)
            if decl_path.is_file():
                os.environ["VERICAP_DEV_DECLARATIONS"] = str(decl_path.resolve())

            batch_bytes = sum(p.stat().st_size for p in entry.rglob("*") if p.is_file())
            bcounts: dict[str, int] = {
                "planned": len(rows),
                "passed": 0,
                "failed": 0,
                "unknown": 0,
                "native_only": 0,
                "interrupted_ambiguous": 0,
                "interrupted_clean": 0,
                "unstarted": 0,
                "corrupted": 0,
                "identity_mismatch": 0,
                "issued_ticks": 0,
                "returned_ticks": 0,
                "replay_steps": 0,
                "settlement_steps": 0,
                "bytes": batch_bytes,
            }
            slot_records: list[dict[str, Any]] = []

            for r in rows:
                slot_dir = entry / r["case"] / f"{r['slot']:04d}"
                insp = inspect_slot(slot_dir, root=entry)
                bcounts["issued_ticks"] += insp.issued_ticks
                bcounts["returned_ticks"] += insp.returned_ticks
                outcome = ""
                detail = insp.detail
                if insp.status == "unstarted":
                    outcome = "unstarted"
                elif insp.status == "needs_replay_only":
                    outcome = "native_only"
                elif insp.status == "interrupted_prefix":
                    if insp.delivery_ambiguous:
                        outcome = "interrupted_ambiguous"
                        ambiguous_slots.append(
                            {
                                "batch": entry.name,
                                "slot": insp.slot_relpath,
                                "issued_ticks": insp.issued_ticks,
                                "returned_ticks": insp.returned_ticks,
                                "detail": insp.detail,
                            }
                        )
                    else:
                        outcome = "interrupted_clean"
                elif insp.status == "corrupted":
                    outcome = "corrupted"
                else:
                    # Complete slot: check identity and derive score from score_common_receipt
                    try:
                        score = _read_json(slot_dir / "score.json")
                        native = _read_json(slot_dir / "native.json")
                        req = _read_json(slot_dir / "request.json")
                        if req.get("episode") != r.get("episode") or score.get("episode") != r.get("episode"):
                            raise RegistrationMismatchError("episode mismatch")
                        if "variant_v5" in r:
                            if (score.get("declaration") or {}).get("scope") != r["variant_v5"].get("declaration_scope"):
                                raise RegistrationMismatchError("variant declaration scope mismatch")
                        verdict = score_common_receipt(score)
                        bcounts["replay_steps"] += int(score.get("replay_steps", 0))
                        bcounts["settlement_steps"] += int(score.get("scoring_steps", 0))
                        status_str = verdict.get("score_status", score.get("score_status"))
                        if verdict.get("independent_success") is True and native.get("program") == "ok":
                            outcome = "passed"
                        elif status_str == "unknown":
                            outcome = "unknown"
                        else:
                            outcome = "failed"
                    except Exception as exc:
                        outcome = "identity_mismatch"
                        detail = f"{type(exc).__name__}: {exc}"
                        identity_mismatches.append(
                            {"batch": entry.name, "slot": insp.slot_relpath, "error": detail}
                        )
                bcounts[outcome] += 1
                slot_records.append(
                    {
                        "case": r["case"],
                        "slot": r["slot"],
                        "outcome": outcome,
                        "issued_ticks": insp.issued_ticks,
                        "returned_ticks": insp.returned_ticks,
                        "delivery_ambiguous": insp.delivery_ambiguous,
                        "detail": detail,
                    }
                )

            totals["batches"] += 1
            totals["total_bytes"] += batch_bytes
            for k in (
                "planned",
                "passed",
                "failed",
                "unknown",
                "native_only",
                "interrupted_ambiguous",
                "interrupted_clean",
                "unstarted",
                "corrupted",
                "identity_mismatch",
                "issued_ticks",
                "returned_ticks",
                "replay_steps",
                "settlement_steps",
            ):
                totals[k] += bcounts[k]
            batches_out.append(
                {
                    "batch": entry.name,
                    "planner": plan.get("planner"),
                    "snapshot_sha256": plan.get("snapshot_sha256"),
                    "counts": bcounts,
                    "slots": slot_records,
                }
            )
    finally:
        if prev_dev_env is None:
            os.environ.pop("VERICAP_DEV_DECLARATIONS", None)
        else:
            os.environ["VERICAP_DEV_DECLARATIONS"] = prev_dev_env

    return {
        "base_dir": str(base_dir),
        "pattern": pattern,
        "totals": totals,
        "no_task_dirs": no_task_list,
        "ambiguous_slots": ambiguous_slots,
        "identity_mismatches": identity_mismatches,
        "batches": batches_out,
    }
