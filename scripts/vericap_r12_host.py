"""VeriCaP R12 successor 130-slot preflight & execution host (replaces old R11 prepare/run).

Key hardening over R11:
- Unified `stage="5-initial"` across BOTH main group and neutral position controls.
- Full `panel_references` + `qpos_index` + whole-vector `sampled_qpos` verification.
- Strict geometry-only retry from frozen `lock['geometry_retries'][case]` (max 5, +1000):
  only when `reset_error == 'lateral overlap needs a different scene'` and `checks == {'reset': False}`,
  zero policy/author started, incremental `invalid_resets.json`, preserves full `design.json`
  and `preflight.json`, syncs paired rows and digests.
- `verify_runtime_gate()` runs at startup, restart, AND before every single submission:
  checks snapshot, host manifest + evaluator deps, lock, plan, declarations, exclusions, dedup,
  positions, preflight completeness, retry-seed derivation, dual READY_FOR_130 decisions with
  distinct non-empty conversation IDs, ALL 4 sealed historical ledgers, active ledger integrity,
  and service settings.
- Prevents stale terminal reuse, empty/same PID, cross-version actions, zero-step false positives,
  silent file edits, and resubmitting started-unterminated / ambiguous requests.
- Passes explicit `VERICAP_AGY_MAX_ATTEMPTS` and ALL 4 `VERICAP_HISTORICAL_LEDGERS` to children.
"""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import fcntl
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import time
from typing import Any
import uuid

import numpy as np
from PIL import Image
from vericap_aspire_worker import Episode
from vericap_author_quota import agy_quota_check
from vericap_platform_design import parameters
from vericap_program_pilot import BASE, _reconstruct_complete_row, development_lane, read
from vericap_r12_design import (
    DEFAULT_LEDGER_PATH,
    GEOM_RETRY_STEP,
    LEGACY_HISTORY_PATH,
    MAX_GEOM_RETRY_PER_SLOT,
    PANEL_ATTEMPTS_MAX,
    PRIOR_LOCKS,
    REPO,
    panel_exposure,
    validate_r12_lock,
)
from vericap_stage5_preflight import check_group, verify_reset
from vericap_variants_v5 import _sha256_json, _sha256_text

from cap_harness.artifacts import atomic_json
from cap_harness.libero.adapter import ProceduralRegistry
from cap_harness.libero.registry import extract_language_from_bddl_text
from cap_harness.validation.evaluators.bddl_declarations import parse_bddl_text
from cap_harness.validation.evaluators.common_declarations import common_declaration
from cap_harness.validation.evaluators.development import FIXTURE_POLICY, VERSION
from cap_harness.vericap.programs.author_ledger import (
    CLOSED_R7_LEDGER_REL,
    R6_SUPP_LEDGER_REL,
    STOPPED_R8_LEDGER_REL,
    STOPPED_R11_LEDGER_REL,
    _strict_json_line,
    summarize_ledgers,
    verify_historical_immutability,
    verify_ledger_integrity,
)
from cap_harness.vericap.programs.author_settings import author_settings
from cap_harness.vericap.programs.exposure_index import (
    build_exposure_index,
    check_directory_coverage,
    check_layout_dedup,
    query_exposure,
)
from cap_harness.vericap.programs.recovery_audit import (
    compute_snapshot_digest,
    compute_variant_params_digest,
    inspect_slot,
    verify_slot_identity,
)
from cap_harness.vericap.programs.semantics import verify_program

ROBOCASA_PY = REPO / ".venv-robocasa/bin/python"
MAIN_PY = Path(os.path.abspath(REPO / ".venv-libero-mj340/bin/python"))
LATERAL_OVERLAP_ERROR = "lateral overlap needs a different scene"
SEALED_HISTORY_RELS = (
    R6_SUPP_LEDGER_REL,
    CLOSED_R7_LEDGER_REL,
    STOPPED_R8_LEDGER_REL,
    STOPPED_R11_LEDGER_REL,
)
HISTORICAL_PROBE_LEDGER_RELS = (
    "validation-artifacts/vericap-programs/.agy-author/attempts-r12-probe.jsonl",
)
# Host-only design/template modules loaded from results/ outside the worker code/ snapshot.
# They remain pinned by host_manifest() / host_manifest_digest().
HOST_ONLY_RESULT_DEPS = {
    "results/vericap-stage5-r6-admission/panel_design.py": "host-only panel design specification (not imported by worker code/)",
    "results/vericap-stage5-r6-admission/panel_templates.py": "host-only variant template generator (not imported by worker code/)",
}
MAX_AUTH_TTL_S = 86400
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def _read_strict_json(path: Path) -> dict[str, Any]:
    """Parse a JSON object file while strictly rejecting duplicate keys at any depth."""
    def _pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj: dict[str, Any] = {}
        for k, v in pairs:
            if k in obj:
                raise ValueError(f"duplicate JSON key {k!r} in {path}")
            obj[k] = v
        return obj

    data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_pairs_hook)
    if not isinstance(data, dict):
        raise ValueError(f"expected JSON object in {path}")
    return data


def _is_valid_uuid(value: Any) -> bool:
    if not isinstance(value, str) or not value.strip():
        return False
    try:
        parsed = uuid.UUID(value)
    except ValueError:
        return False
    return str(parsed) == value.lower()


def _parse_tz_datetime(value: Any, label: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"missing {label}")
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"invalid {label}: {value!r}") from exc
    if dt.tzinfo is None:
        raise ValueError(f"{label} must be timezone-aware")
    return dt


def _proc_identity() -> str:
    """Return a process-instance token resilient to PID reuse across restarts."""
    pid = os.getpid()
    stat_path = Path(f"/proc/{pid}/stat")
    try:
        raw = stat_path.read_text(encoding="utf-8")
        # Field 22 (0-indexed 19 after ') ') is starttime in clock ticks.
        after_comm = raw.rsplit(")", 1)[1].split()
        starttime = after_comm[19]
        return f"{pid}:{starttime}"
    except (OSError, IndexError, ValueError):
        return f"{pid}:unknown"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _lines(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def host_manifest_files() -> list[Path]:
    return sorted(
        [
            REPO / "scripts/vericap_r12_host.py",
            REPO / "scripts/vericap_r14_probe.py",
            REPO / "scripts/vericap_aspire_worker.py",
            REPO / "scripts/vericap_variants_v5.py",
            REPO / "src/cap_harness/libero/seeded_placement.py",
            REPO / "src/cap_harness/validation/evaluators/scene_audit.py",
            REPO / "src/cap_harness/vericap/programs/solver_v5.py",
            REPO / "src/cap_harness/vericap/programs/geometry.py",
            REPO / "src/cap_harness/vericap/programs/transfer_evidence.py",
            REPO / "src/cap_harness/vericap/libero40/kitchen_vision.py",
            REPO / "scripts/vericap_r12_design.py",
            REPO / "scripts/vericap_stage5_preflight.py",
            REPO / "scripts/vericap_author_quota.py",
            REPO / "scripts/vericap_platform_design.py",
            REPO / "scripts/vericap_program_pilot.py",
            REPO / "scripts/vericap_program_policy.py",
            REPO / "scripts/vericap_libero40_trial.py",
            REPO / "scripts/vericap_migrate_v5.py",
            REPO / "scripts/vericap_robocasa_manip.py",
            REPO / "scripts/vericap_calibrate_v5.py",
            REPO / "scripts/vericap_r10_platforms.py",
            REPO / "results/vericap-stage5-r6-admission/panel_design.py",
            REPO / "results/vericap-stage5-r6-admission/panel_templates.py",
            REPO / "src/cap_harness/validation/evaluators/contact_path.py",
            REPO / "src/cap_harness/validation/evaluators/support_impulse.py",
            REPO / "src/cap_harness/validation/evaluators/development.py",
            REPO / "src/cap_harness/validation/common_replay.py",
            REPO / "src/cap_harness/validation/evaluators/common_declarations.py",
            REPO / "src/cap_harness/validation/evaluators/bddl_declarations.py",
            REPO / "src/cap_harness/vericap/programs/semantics.py",
            REPO / "src/cap_harness/vericap/programs/recovery_audit.py",
            REPO / "src/cap_harness/vericap/programs/exposure_index.py",
            REPO / "src/cap_harness/vericap/programs/author_backend.py",
            REPO / "src/cap_harness/vericap/programs/author_ledger.py",
            REPO / "src/cap_harness/vericap/programs/author_settings.py",
            REPO / "src/cap_harness/vericap/programs/calibration.py",
            REPO / "src/cap_harness/vericap/programs/capabilities.py",
        ]
    )


def host_manifest() -> dict[str, str]:
    return {str(p.relative_to(REPO)): _sha256_file(p) for p in host_manifest_files()}


def host_manifest_digest() -> str:
    return _sha256_json(host_manifest())


def historical_ledger_paths(repo_root: Path = REPO) -> tuple[Path, ...]:
    rels = SEALED_HISTORY_RELS + HISTORICAL_PROBE_LEDGER_RELS
    return tuple((repo_root / rel).resolve() for rel in rels)


def verify_dual_release(
    decision_dir: Path,
    snap_dir: Path,
    *,
    lock_path: Path,
    expected_ledger: Path,
    expected_model_slug: str = "gemini-helium-high",
) -> tuple[dict, dict, str, str]:
    main_dec = _read_strict_json(decision_dir / "main_decision.json")
    ind_dec = _read_strict_json(decision_dir / "independent_decision.json")
    if main_dec.get("decision") != "READY_FOR_130":
        raise ValueError(f"main decision not READY_FOR_130: {main_dec.get('decision')}")
    if ind_dec.get("decision") != "READY_FOR_130":
        raise ValueError(f"independent decision not READY_FOR_130: {ind_dec.get('decision')}")
    snap = compute_snapshot_digest(snap_dir)
    h_sha = host_manifest_digest()
    lock_sha = _sha256_file(lock_path)
    if not (main_dec.get("snapshot_sha256") == ind_dec.get("snapshot_sha256") == snap):
        raise ValueError("dual release snapshot_sha256 mismatch")
    if not (main_dec.get("host_sha256") == ind_dec.get("host_sha256") == h_sha):
        raise ValueError("dual release host_sha256 mismatch")
    if not (main_dec.get("model_slug") == ind_dec.get("model_slug") == expected_model_slug):
        raise ValueError("dual release model_slug mismatch")
    if not (main_dec.get("ledger") == ind_dec.get("ledger") == str(expected_ledger.resolve())):
        raise ValueError("dual release ledger mismatch")
    if not (main_dec.get("registration_sha256") == ind_dec.get("registration_sha256") == lock_sha):
        raise ValueError("dual release registration_sha256 mismatch")
    if main_dec.get("resource_envelope") != ind_dec.get("resource_envelope"):
        raise ValueError("dual release resource_envelope mismatch")
    main_cid = main_dec.get("main_conversation_id")
    rev_cid = ind_dec.get("reviewer_conversation_id")
    if not _is_valid_uuid(main_cid):
        raise ValueError("invalid or missing main_conversation_id UUID")
    if not _is_valid_uuid(rev_cid):
        raise ValueError("invalid or missing reviewer_conversation_id UUID")
    if main_cid.lower() == rev_cid.lower():
        raise ValueError("main and independent reviewer conversation IDs must differ")
    if ind_dec.get("reviewer_model") not in ("GPT-6.3-Astra high", "Gemini Helium (XHigh)"):
        raise ValueError("independent reviewer model must be GPT-6.3-Astra high or Gemini Helium (XHigh)")
    if (main_dec.get("reviewer_conversation_id") != rev_cid
            or ind_dec.get("main_conversation_id") != main_cid):
        raise ValueError("reviewer identity differs between decisions")
    if ind_dec.get("blocking_issue_ids") != [] or main_dec.get("blocking_issue_ids") != []:
        raise ValueError("unresolved or unspecified independent blockers")
    exp_sha_m = main_dec.get("exposure_sha256")
    exp_sha_i = ind_dec.get("exposure_sha256")
    if not (
        isinstance(exp_sha_m, str)
        and _HEX64_RE.fullmatch(exp_sha_m)
        and exp_sha_m == exp_sha_i
    ):
        raise ValueError("dual release exposure_sha256 missing, invalid, or mismatched")
    probe_sha_m = main_dec.get("probe_ledger_sha256")
    probe_sha_i = ind_dec.get("probe_ledger_sha256")
    if not (
        isinstance(probe_sha_m, str)
        and _HEX64_RE.fullmatch(probe_sha_m)
        and probe_sha_m == probe_sha_i
    ):
        raise ValueError("dual release probe_ledger_sha256 missing, invalid, or mismatched")
    _parse_tz_datetime(main_dec.get("reviewed_at"), "main reviewed_at")
    _parse_tz_datetime(ind_dec.get("reviewed_at"), "independent reviewed_at")
    lock = _read_strict_json(lock_path)
    if lock.get("host_sha256") != h_sha or lock.get("snapshot") != snap:
        raise ValueError("lock does not bind this host and candidate")
    if lock.get("stage") == "5-initial":
        for cid_name, cid_val in (("main_conversation_id", main_cid), ("reviewer_conversation_id", rev_cid)):
            if uuid.UUID(cid_val).int < 2**32:
                raise ValueError(f"trivial/reserved UUID not allowed for {cid_name}")
        now_utc = datetime.now(timezone.utc)
        for label, dt_val in (("main reviewed_at", main_dec.get("reviewed_at")), ("independent reviewed_at", ind_dec.get("reviewed_at"))):
            parsed_dt = _parse_tz_datetime(dt_val, label)
            if parsed_dt > now_utc + timedelta(seconds=300):
                raise ValueError(f"{label} is in the future")
        if not lock.get("exposure_sha256") or lock["exposure_sha256"] != exp_sha_m:
            raise ValueError("dual release exposure_sha256 missing or differs from lock")
        probe_path = BASE / ".agy-author/attempts-r13-probe.jsonl"
        if not probe_path.is_file() or _sha256_file(probe_path) != probe_sha_m:
            raise ValueError("dual release probe_ledger_sha256 missing or differs from on-disk probe ledger")
    elif lock.get("exposure_sha256") and lock["exposure_sha256"] != exp_sha_m:
        raise ValueError("dual release exposure_sha256 differs from lock")
    if not main_dec.get("resource_envelope") or main_dec["resource_envelope"] != lock["budget"]:
        raise ValueError("dual release resource_envelope differs from lock")
    imm = verify_historical_immutability(REPO)
    required_sealed = {"r6_supp", "closed_r7", "stopped_r8", "stopped_r11", "stopped_r12_probe"}
    if not required_sealed.issubset(imm["ledgers"]):
        raise ValueError("historical immutability check missing sealed ledger(s)")
    if not all(v.get("sha256_ok") is True for v in imm["ledgers"].values()):
        raise ValueError(f"sealed historical ledger tampered or missing: {imm['ledgers']}")
    return main_dec, ind_dec, snap, h_sha


def _is_within(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _is_within_lexical(path: Path, parent: Path) -> bool:
    abs_path = Path(os.path.abspath(str(path)))
    abs_parent = Path(os.path.abspath(str(parent)))
    try:
        abs_path.relative_to(abs_parent)
        return True
    except ValueError:
        return False


def _atomic_write_json_fsync(path: Path, data: dict[str, Any], *, mode: int = 0o600) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    raw = json.dumps(data, sort_keys=True, ensure_ascii=False, indent=2).encode("utf-8") + b"\n"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(raw)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    dir_fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def _check_and_record_auth_nonce(
    nonce_ledger_path: Path,
    *,
    forbidden_roots: list[Path],
    nonce: str,
    required_op: str,
    binding: dict[str, Any],
    attempt_phase: str | None,
    now_iso: str,
    consume_nonce: bool,
    single_use: bool = False,
) -> None:
    """Atomically verify and record an external auth nonce with flock + fsync."""
    if nonce_ledger_path.is_symlink():
        raise ValueError("external authorization nonce ledger must not be a symlink")
    abs_ledger = Path(os.path.abspath(str(nonce_ledger_path)))
    res_ledger = nonce_ledger_path.resolve()
    for root in forbidden_roots:
        if _is_within_lexical(abs_ledger, root) or _is_within(res_ledger, root):
            raise ValueError("external authorization nonce ledger must reside outside panel/decision/repo")
    if not res_ledger.parent.is_dir():
        raise ValueError(f"external authorization nonce ledger parent missing: {res_ledger.parent}")
    lock_file = res_ledger.with_name(res_ledger.name + ".lock")
    if lock_file.is_symlink():
        raise ValueError("external authorization nonce lock file must not be a symlink")
    proc_id = _proc_identity()
    if attempt_phase is not None and attempt_phase not in ("reserve", "submit"):
        raise ValueError(f"invalid attempt_phase: {attempt_phase!r}")
    lfd = os.open(lock_file, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(lfd, fcntl.LOCK_EX)
        if res_ledger.exists():
            if res_ledger.is_symlink():
                raise ValueError("external authorization nonce ledger must not be a symlink")
            state = _read_strict_json(res_ledger)
            if (
                state.get("schema_version") != "vericap-auth-nonce-ledger-v1"
                or not isinstance(state.get("nonces"), dict)
            ):
                raise ValueError("malformed external authorization nonce ledger")
        else:
            state = {"schema_version": "vericap-auth-nonce-ledger-v1", "nonces": {}}
        nonces: dict[str, Any] = state["nonces"]
        entry = nonces.get(nonce)
        if entry is not None:
            if single_use and consume_nonce:
                raise ValueError("operation credential already consumed")
            if not isinstance(entry, dict) or entry.get("binding") != binding:
                raise ValueError("external authorization nonce reused with different binding or scope")
            if required_op == "channel_probe" and not single_use:
                same_proc = entry.get("proc_id") == proc_id
                last_phase = entry.get("last_phase")
                used_count = int(entry.get("used_count", 0))
                if attempt_phase == "submit":
                    if not (same_proc and last_phase == "reserve" and used_count == 1):
                        raise ValueError("channel_probe authorization nonce replay rejected")
                    next_phase = "submit"
                elif attempt_phase is None:
                    # Compatible with single-process two-step authorize("reserve") -> authorize("submit")
                    if not (same_proc and last_phase == "reserve" and used_count == 1):
                        raise ValueError("channel_probe authorization nonce already consumed (replay rejected)")
                    next_phase = "submit"
                else:
                    raise ValueError("channel_probe authorization nonce already consumed for reserve")
                if consume_nonce:
                    entry["last_phase"] = next_phase
                    entry["used_count"] = used_count + 1
                    entry["last_used_at"] = now_iso
                    _atomic_write_json_fsync(res_ledger, state)
            # reset_preflight / run_panel allow resume & per-submit checks ONLY for identical binding
            elif consume_nonce:
                entry["used_count"] = int(entry.get("used_count", 0)) + 1
                entry["last_used_at"] = now_iso
                entry["last_proc_id"] = proc_id
                _atomic_write_json_fsync(res_ledger, state)
        elif consume_nonce:
            init_phase = attempt_phase or ("reserve" if required_op == "channel_probe" else None)
            if required_op == "channel_probe" and init_phase == "submit":
                raise ValueError("channel_probe submit phase requires prior reserve with same nonce")
            nonces[nonce] = {
                "binding": binding,
                "proc_id": proc_id,
                "last_proc_id": proc_id,
                "last_phase": init_phase,
                "used_count": 1,
                "first_used_at": now_iso,
                "last_used_at": now_iso,
            }
            _atomic_write_json_fsync(res_ledger, state)
    finally:
        os.close(lfd)


def verify_external_authorization(
    lock: dict,
    *,
    lock_path: Path,
    folder: Path | None = None,
    decision_dir: Path | None = None,
    run: bool,
    probe: bool = False,
    auth_path: Path | None = None,
    trust_key_path: Path | None = None,
    now: datetime | None = None,
    consume_nonce: bool = True,
    attempt_phase: str | None = None,
    subscription: bool = False,
) -> dict:
    """Verify an externally signed operator authorization record bound to exact digests.

    Self-edited booleans inside the lock or decision files can NEVER authorize reset/run.
    Both the authorization record and the operator trust key MUST reside outside the panel,
    decision, lock, and repository directories (neither lexical path nor resolved target),
    must not be symlinks, and the trust key must not grant group/other permissions.
    """
    raw_auth = str(auth_path) if auth_path is not None else os.environ.get("VERICAP_EXTERNAL_AUTH_PATH", "").strip()
    raw_key = str(trust_key_path) if trust_key_path is not None else os.environ.get("VERICAP_AUTH_TRUST_KEY_PATH", "").strip()
    if not raw_auth or not raw_key:
        raise ValueError("missing external authorization record or operator trust key")
    raw_a_path = Path(raw_auth)
    raw_k_path = Path(raw_key)
    if raw_a_path.is_symlink() or raw_k_path.is_symlink():
        raise ValueError("external authorization record or trust key must not be a symlink")
    abs_a_path = Path(os.path.abspath(raw_auth))
    abs_k_path = Path(os.path.abspath(raw_key))
    a_path = raw_a_path.resolve()
    k_path = raw_k_path.resolve()
    if not a_path.is_file() or not k_path.is_file():
        raise ValueError("external authorization record or operator trust key file missing")
    forbidden_roots = [REPO.resolve(), lock_path.resolve().parent]
    if folder is not None:
        forbidden_roots.append(folder.resolve())
    if decision_dir is not None:
        forbidden_roots.append(decision_dir.resolve())
    for root in forbidden_roots:
        if (
            _is_within_lexical(abs_a_path, root)
            or _is_within_lexical(abs_k_path, root)
            or _is_within(a_path, root)
            or _is_within(k_path, root)
        ):
            raise ValueError("external authorization or trust key must reside outside panel/decision/repo")
    # Walk ALL ancestors of the raw paths to block any intermediate directory symlink.
    for candidate in (abs_a_path, abs_k_path):
        for anc in candidate.parents:
            if anc.is_symlink():
                raise ValueError("external authorization or trust key must not traverse symlinks")
    k_stat = os.lstat(k_path)
    if not stat.S_ISREG(k_stat.st_mode):
        raise ValueError("external operator trust key must be a regular file")
    if (k_stat.st_mode & 0o077) != 0:
        raise ValueError("external operator trust key permissions too permissive (must have mode & 0o077 == 0)")
    a_stat = os.lstat(a_path)
    if not stat.S_ISREG(a_stat.st_mode):
        raise ValueError("external authorization record must be a regular file")
    if (a_stat.st_mode & 0o077) != 0:
        raise ValueError("external authorization record permissions too permissive (must have mode & 0o077 == 0)")
    key = k_path.read_bytes().strip()
    if len(key) < 32:
        raise ValueError("external operator trust key too short (<32 bytes)")
    envelope = _strict_json_line(a_path.read_text(encoding="utf-8"))
    if (
        not isinstance(envelope, dict)
        or envelope.get("schema_version") != "vericap-external-auth-v1"
        or not isinstance(envelope.get("payload"), dict)
        or not isinstance(envelope.get("signature_hmac_sha256"), str)
        or len(envelope["signature_hmac_sha256"]) != 64
    ):
        raise ValueError("malformed external authorization envelope")
    payload = envelope["payload"]
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    expected_sig = hmac.new(key, canonical, hashlib.sha256).hexdigest()
    if not hmac.compare_digest(envelope["signature_hmac_sha256"], expected_sig):
        raise ValueError("invalid external authorization signature")
    required_op = "channel_probe" if probe else ("run_panel" if run else "reset_preflight")
    stage = "5-channel-probe" if probe else "5-initial"
    if subscription:
        stage = lock.get("stage")
        if (stage not in {"5-channel-probe", "5-integration", "5-recovery", "5-validation", "5-initial",
                          "5C-development-only", "6-qualification", "7-formal"}
                or probe != (stage == "5-channel-probe") or (probe and run)
                or lock.get("channel") != "codex_subscription"):
            raise ValueError("invalid subscription operation")
        if run and (folder is None or payload.get("admission_sha256") != _sha256_file(folder / "admitted.json")):
            raise ValueError("operation does not bind this admission")
    ops = payload.get("allowed_operations")
    if (
        payload.get("issuer") != "operator"
        or payload.get("stage") != stage
        or not isinstance(ops, list)
        or ops != [required_op]
        or not isinstance(payload.get("nonce"), str)
        or not payload["nonce"].strip()
    ):
        raise ValueError("external authorization scope/operation mismatch")
    if folder is None or payload.get("panel_dir") != str(folder.resolve()):
        raise ValueError("external authorization bound to a different panel")
    if (
        payload.get("snapshot_sha256") != lock.get("snapshot")
        or payload.get("host_sha256") != lock.get("host_sha256")
        or payload.get("registration_sha256") != _sha256_file(lock_path)
        or payload.get("ledger") != str(Path(lock["ledger"]).resolve())
        or payload.get("resource_envelope") != lock.get("budget")
    ):
        raise ValueError("external authorization digest or budget binding mismatch")
    try:
        issued = datetime.fromisoformat(str(payload["issued_at"]).replace("Z", "+00:00"))
        expires = datetime.fromisoformat(str(payload["expires_at"]).replace("Z", "+00:00"))
    except (KeyError, ValueError, TypeError) as exc:
        raise ValueError("external authorization invalid timestamp") from exc
    if issued.tzinfo is None or expires.tzinfo is None:
        raise ValueError("external authorization timestamps must be timezone-aware")
    ttl_s = (expires - issued).total_seconds()
    if not (0 < ttl_s <= MAX_AUTH_TTL_S):
        raise ValueError(f"external authorization TTL out of range (must be 0 < ttl <= {MAX_AUTH_TTL_S}s)")
    cur = now or datetime.now(timezone.utc)
    if not (issued <= cur < expires):
        raise ValueError("external authorization not yet valid or expired")
    if hashlib.sha256(key).hexdigest() != lock.get("operator_key_sha256"):
        raise ValueError("external authorization key differs from registration")
    # Derive nonce ledger strictly from the trust key directory so env swaps cannot replay nonces.
    nonce_ledger_path = k_path.parent / ".vericap-auth-nonces.json"
    if nonce_ledger_path.is_symlink() or any(anc.is_symlink() for anc in nonce_ledger_path.parents):
        raise ValueError("external authorization nonce ledger must not be or traverse a symlink")
    binding = {
        "operation": required_op,
        "stage": payload["stage"],
        "panel_dir": str(folder.resolve()),
        "snapshot_sha256": payload["snapshot_sha256"],
        "host_sha256": payload["host_sha256"],
        "registration_sha256": payload["registration_sha256"],
        "ledger": payload["ledger"],
        "resource_envelope": payload["resource_envelope"],
        "admission_sha256": payload.get("admission_sha256"),
    }
    _check_and_record_auth_nonce(
        nonce_ledger_path,
        forbidden_roots=forbidden_roots,
        nonce=payload["nonce"].strip(),
        required_op=required_op,
        binding=binding,
        attempt_phase=attempt_phase,
        now_iso=cur.isoformat(),
        consume_nonce=consume_nonce,
        single_use=subscription,
    )
    return payload


def _require_authorization(
    lock: dict,
    main: dict,
    independent: dict,
    *,
    run: bool,
    lock_path: Path | None = None,
    folder: Path | None = None,
    decision_dir: Path | None = None,
    auth_path: Path | None = None,
    trust_key_path: Path | None = None,
) -> dict:
    """A review verdict or self-edited booleans alone grant neither a reset nor a submission."""
    if (lock.get("stage") != "5-initial" or lock.get("authorized_to_reset") is not True
            or (run and lock.get("authorized_to_run") is not True)
            or any(d.get("launch_authorized") is not True for d in (main, independent))):
        raise ValueError("panel has no explicit authorization for this operation")
    if not __debug__ or main.get("resource_envelope") != lock["budget"]:
        raise ValueError("incomplete launch resource envelope or disabled assertions")
    if lock_path is None:
        raise ValueError("missing registration lock_path for external authorization verification")
    return verify_external_authorization(
        lock,
        lock_path=lock_path,
        folder=folder,
        decision_dir=decision_dir,
        run=run,
        auth_path=auth_path,
        trust_key_path=trust_key_path,
    )


def _verify_panel_binding(payload: dict, folder: Path, *, run: bool) -> None:
    if payload.get("panel_dir") != str(folder.resolve()):
        raise ValueError("external authorization bound to a different panel")
    if run and payload.get("admission_sha256") != _sha256_file(folder / "admitted.json"):
        raise ValueError("external authorization does not cover this admission")


def verify_frozen_sources(code: Path) -> None:
    """The host imports working-tree helpers while the worker imports code/."""
    for path in host_manifest_files():
        rel = path.relative_to(REPO)
        target = code / rel
        if rel.parts[0] == "results":
            if target.is_file():
                if path.read_bytes() != target.read_bytes():
                    raise ValueError(f"host and worker results sources differ: {rel}")
            elif rel.as_posix() not in HOST_ONLY_RESULT_DEPS:
                raise ValueError(f"unexpected results dependency absent from snapshot: {rel}")
        elif not target.is_file() or path.read_bytes() != target.read_bytes():
            raise ValueError(f"host and worker sources differ: {rel}")
    # Also verify every snapshot file under src/, scripts/, configs/ matches the working tree.
    for top in ("src", "scripts", "configs"):
        sub = code / top
        if not sub.is_dir():
            continue
        for snap_file in sorted(sub.rglob("*")):
            if not snap_file.is_file() or "__pycache__" in snap_file.parts:
                continue
            rel = snap_file.relative_to(code)
            repo_file = REPO / rel
            if not repo_file.is_file() or repo_file.read_bytes() != snap_file.read_bytes():
                raise ValueError(f"snapshot file differs from working tree: {rel}")
    # Also detect extra un-snapshotted .py files added to host/worker imported trees.
    allowed_extra_scripts = {
        "scripts/audit_vericap_contract.py",
        "scripts/check_batch_equivalence.py",
    }
    for pkg in ("src/cap_harness/vericap", "src/cap_harness/validation", "src/cap_harness/libero"):
        pkg_dir = REPO / pkg
        if pkg_dir.is_dir():
            for repo_py in sorted(pkg_dir.rglob("*.py")):
                if "__pycache__" in repo_py.parts:
                    continue
                rel = repo_py.relative_to(REPO)
                if not (code / rel).is_file():
                    raise ValueError(f"working tree has un-snapshotted source file: {rel}")
    scripts_dir = REPO / "scripts"
    if scripts_dir.is_dir():
        for repo_py in sorted(scripts_dir.glob("*.py")):
            rel = repo_py.relative_to(REPO)
            if rel.as_posix() not in allowed_extra_scripts and not (code / rel).is_file():
                raise ValueError(f"working tree has un-snapshotted script file: {rel}")


def _initial_files(plan: dict) -> set[str]:
    required = set()
    for r in plan["rows"]:
        if r["arm"] != "model":
            continue
        root = f"check/{r['case']}/0000/"
        required.update((root + "initial.json", root + "initial.png"))
        if r["axes"]:
            required.add(root + "check-variant.json")
        if "Position" in r["axes"]:
            neutral = "position-controls/" + root
            required.update((neutral + "initial.json", neutral + "initial.png",
                             "position-controls/reset-plan.json", "position-controls/preflight.json",
                             "position-controls/dev-declarations.json"))
            if len(r["axes"]) > 1:
                required.add(neutral + "check-variant.json")
    return required


def _check_inventory(lock: dict, plan: dict, checked: list[dict]) -> None:
    """Derive the complete pairing inventory from the signed lock, never the admission file."""
    expected = []
    for item in lock["rows"]:
        key = item["key"]
        expected.append([key, key + "_rule"] if item["rule_control"] else [key])
    if ([c.get("cases") for c in checked] != expected
            or [r["case"] for r in plan["rows"]] != [k for group in expected for k in group]):
        raise ValueError("runtime gate preflight group coverage mismatch")
    if any({"fault", "outage", "policy", "prereg_budget_limit"} & row.keys() for row in plan["rows"]):
        raise ValueError("unregistered fault, policy or control limit in initial panel")
    it = iter(plan["rows"])
    for item, group, receipt in zip(lock["rows"], expected, checked, strict=True):
        row = next(it)
        if (row["arm"] != "model" or row["planner"] != item["model"]
                or row.get("reset_check") != item["key"] or row.get("index") != item["index"]
                or row.get("condition") != item["group"] or row.get("slot") != 0
                or row.get("template") != item["template"] or row.get("block") != item["block"]
                or row.get("axes") != item["axes"]
                or row.get("episode") != Episode(item["task_id"], row["episode"]["seed"],
                                                  suite=item["suite"], max_steps=2200).identity()
                or bool(row.get("variant_v5")) != bool(item["axes"])):
            raise ValueError(f"runtime gate plan row diverges from immutable lock: {row['case']}")
        if (not receipt.get("initial") or receipt["initial"] != row.get("expected_initial")
                or receipt.get("checks", {}).get("panel_references") is not True):
            raise ValueError("runtime gate unverified reset group")
        if len(group) == 2:
            paired_check(row, next(it))


def compile_rows(folder: Path, lock: dict, *, tag: str) -> dict:
    # Load panel_templates via explicit path without mutating globals unexpectedly
    tpl_dir = str((REPO / "results/vericap-stage5-r6-admission").resolve())
    if tpl_dir not in sys.path:
        sys.path.insert(0, tpl_dir)
    if lock.get("generator") == "general-v1":
        from vericap_formal_variants import spec
    else:
        from panel_templates import spec

    registry = ProceduralRegistry()
    rows = []
    declarations = {}
    for item in lock["rows"]:
        raw = registry.resolve((item["suite"], item["task_id"])).bddl_path.read_text(encoding="utf-8")
        ep = Episode(item["task_id"], item["seed"], suite=item["suite"], max_steps=2200)
        row = {
            "case": item["key"],
            "slot": 0,
            "index": item["index"],
            "block": item["block"],
            "episode": ep.identity(),
            "planner": item["model"],
            "arm": "model",
            "template": item["template"],
            "condition": item["group"],
            "axes": list(item["axes"]),
            "keyframes": True,
            "instruction": extract_language_from_bddl_text(raw),
        }
        if lock.get("generator") == "general-v1":
            row["level"] = item["level"]
            for field in ("design_slot", "repeat_of"):
                if field in item:
                    row[field] = item[field]
        if item["axes"]:
            meta, decl = spec(item, raw, folder, tag=tag)
            row.update(variant_v5=meta, instruction=meta["instruction"])
            if meta["declaration_scope"] in declarations:
                raise ValueError(f"duplicate declaration scope: {meta['declaration_scope']}")
            declarations[meta["declaration_scope"]] = decl
        rows.append(row)
        if item["rule_control"]:
            rows.append(
                {
                    **deepcopy(row),
                    "case": item["key"] + "_rule",
                    "paired_with": item["key"],
                    "planner": item["rule_control"],
                    "arm": "rule",
                }
            )
    bundle = {
        "declaration_version": 2,
        "registry_kind": "dev_variants_only",
        "count": len(declarations),
        "bundle_sha256": _sha256_json(declarations),
        "declarations": declarations,
    }
    atomic_json(folder / "dev-declarations.json", bundle)
    subscription = lock.get("channel") == "codex_subscription"
    planner = "v5-astra" if subscription else "v5-agy"
    settings = author_settings(planner, qualification=subscription)
    if subscription and any(
        r["planner"] != (planner if r["arm"] == "model" else "v5") for r in rows
    ):
        raise ValueError("mixed author registration")
    return {
        "phase": "dev",
        "stage": lock["stage"] if subscription else "5-initial",
        "version": folder.name,
        "identity_version": 3,
        "development_review": VERSION,
        "fixture_policy": FIXTURE_POLICY,
        "delivery_policy": "public-receipt-1",
        "snapshot_sha256": lock["snapshot"],
        "placement_version": "seeded-clearance-v3",
        **({"workspace_sampling": lock["workspace_sampling"]} if "workspace_sampling" in lock else {}),
        **({"geometry_policy": lock["geometry_policy"]} if "geometry_policy" in lock else {}),
        "mujoco_version": "3.4.0",
        "dev_declarations_sha256": bundle["bundle_sha256"],
        "jobs": 4,
        "planner": planner,
        "author_settings": settings,
        "model": settings["model"],
        "cli_model_slug": settings["model"] if subscription else "gemini-helium-high",
        "model_limit": 3,
        "max_model_attempts": lock["budget"]["model_attempts_max"],
        "timeout_s": lock["budget"]["timeout_s"] if subscription else 120,
        "images": 1,
        "channel": "codex_subscription" if subscription else "agy_cli_auto",
        "ledger": str(Path(lock["ledger"]).resolve()),
        "rows": rows,
    }


def paired_check(model: dict, rule: dict, *, allow_dev_drill: bool = False, subscription: bool = False) -> None:
    expected_model_planner = ("v5-agy", "v5") if allow_dev_drill else ("v5-agy",)
    if subscription:
        expected_model_planner = ("v5-astra",)
    if (
        rule.get("paired_with") != model["case"]
        or model["arm"] != "model"
        or rule["arm"] != "rule"
        or model["planner"] not in expected_model_planner
        or rule["planner"] != "v5"
        or any(
            model.get(k) != rule.get(k)
            for k in (
                "episode",
                "slot",
                "index",
                "block",
                "template",
                "condition",
                "axes",
                "instruction",
                "variant_v5",
                "expected_initial",
                "reset_check",
                "fixture_roles",
                "fixture_policy",
            )
        )
    ):
        raise ValueError(f"unpaired input: {model.get('case')} vs {rule.get('case')}")


def check_transform(folder: Path, row: dict, registry: ProceduralRegistry) -> None:
    v = row.get("variant_v5", {})
    raw = registry.resolve((row["episode"]["suite"], row["episode"]["task_id"])).bddl_path.read_text(encoding="utf-8")
    if not v:
        decl = common_declaration(Episode(**row["episode"]).scope)
        assert row["instruction"] == extract_language_from_bddl_text(raw)
        assert decl["native_goal"] == [list(g) for g in parse_bddl_text(raw).goal_predicates]
    else:
        bundle = read(folder / "dev-declarations.json")
        decl = bundle["declarations"][v["declaration_scope"]]
        if (compute_variant_params_digest(v) != v["variant_params_sha256"]
                or v["axes"] != row["axes"] or v["instruction"] != row["instruction"]):
            raise ValueError("variant registration mismatch")
        assert _sha256_json(decl) == v["declaration_sha256"]
        assert _sha256_text((folder / v["bddl_relpath"]).read_text(encoding="utf-8")) == v["bddl_sha256"]
        change = read(folder / "check" / row["reset_check"] / "0000/check-variant.json")
        assert change["variant_params_sha256"] == v["variant_params_sha256"]
        if "Environment" in row["axes"]:
            cam = change["camera"]
            assert cam["camera"] == "agentview" and np.allclose(
                np.subtract(cam["after"], cam["before"]), [v["camera_dx_m"], 0, 0]
            )
        if "Object" in row["axes"]:
            geo = change["geometry_scale"]
            assert geo["object"] == v["scale_object"] and geo["changed_ids"] and geo["collision_bounds_scaled"]
            assert geo["scale_xyz"] == v["scale_xyz"] and geo["scaled_geoms"] == len(geo["geoms"])
    assert decl["window_ticks"] == 10 and all(s["minimum_weight_fraction"] == 0.5 for s in decl["support"])


def _assert_no_policy_or_author_started(folder: Path, cases: list[str]) -> None:
    if (folder / "admitted.json").exists():
        raise ValueError("cannot retry geometry after preflight admission")
    for case in cases:
        if any(
            (folder / name).exists()
            for name in (case, case + ".reserved", case + ".terminal")
        ):
            raise ValueError(f"cannot retry geometry after slot started: {case}")


def retry_geometry(folder: Path, lock: dict, plan: dict, checked: list[dict], exposure: dict) -> list[dict]:
    """Retry ONLY pre-registered lateral overlap with zero policy/author calls.

    Immutable `lock` is never modified. Full `design.json` and `preflight.json` stay on disk.
    `invalid_resets.json` is persisted incrementally before moving any rejected check directory.
    """
    if plan.get("stage") != "5-initial" or (folder / "admitted.json").exists():
        raise ValueError("not a pending 5-initial preflight")
    by_case = {r["case"]: r for r in plan["rows"]}
    items = {item["key"]: item for item in lock["rows"]}
    lo, hi = lock.get("seed_range", [0, 2**31 - 1])
    used = {item["seed"] for item in items.values()}
    used.update(p["seed"] for p in lock.get("platforms", {}).get("mobile", {}).get("poses", ()))
    journal_path = folder / "invalid_resets.json"
    journal: list[dict] = read(journal_path)["rows"] if journal_path.is_file() else []
    for entry in journal:
        used.add(entry["old_seed"])
        used.add(entry["new_seed"])

    for i, initial in enumerate(checked):
        result = initial
        case = result["cases"][0]
        group = [by_case[k] for k in result["cases"]]
        _assert_no_policy_or_author_started(folder, result["cases"])
        if group[0]["arm"] != "model" or len(group) != 1 + bool(items[case]["rule_control"]):
            raise ValueError(f"missing reset group member: {case}")
        attempt = sum(1 for j in journal if j["case"] == case)
        if attempt > 0:
            last_entry = [j for j in journal if j["case"] == case][-1]
            if group[0]["episode"]["seed"] != last_entry["new_seed"]:
                raise ValueError(
                    f"interrupted geometry retry journal mismatch for {case}: "
                    f"plan seed {group[0]['episode']['seed']} != journal new_seed {last_entry['new_seed']}"
                )
        legacy_excluded = set(exposure.get("excluded_seeds", ()))
        while result.get("valid") is not True:
            if (
                result.get("reset_error") != LATERAL_OVERLAP_ERROR
                or result.get("checks") != {"reset": False}
            ):
                raise ValueError(f"non-retryable preflight failure: {case}")
            seeds = lock.get("geometry_retries", {}).get(case, [])
            if attempt >= min(MAX_GEOM_RETRY_PER_SLOT, len(seeds)):
                raise ValueError(f"geometry retries exhausted: {case}")
            seed = seeds[attempt]
            old = group[0]["episode"]["seed"]
            if (
                type(seed) is not int
                or seed != old + GEOM_RETRY_STEP
                or not (lo <= seed <= hi)
                or seed in used
                or seed in legacy_excluded
                or query_exposure(exposure, seed=seed)
            ):
                raise ValueError(f"unavailable retry seed: {case} -> {seed}")
            if result.get("episode") != group[0]["episode"]:
                raise ValueError(f"mismatched rejected reset: {case}")
            used.add(seed)
            attempt += 1
            journal.append(
                {
                    "case": case,
                    "cases": list(result["cases"]),
                    "attempt": attempt,
                    "old_seed": old,
                    "new_seed": seed,
                    "reset_error": result["reset_error"],
                    "checks": dict(result["checks"]),
                    "policy_calls": 0,
                    "model_calls": 0,
                }
            )
            atomic_json(journal_path, {"count": len(journal), "rows": journal})
            src = folder / "check" / case
            if src.exists():
                dest = folder / "invalid-resets" / f"{case}_seed_{old}"
                if dest.exists():
                    raise ValueError(f"archived invalid-reset path already exists: {dest}")
                dest.parent.mkdir(parents=True, exist_ok=True)
                src.rename(dest)
            for r in group:
                r["episode"]["seed"] = seed
                if "variant_v5" in r:
                    v = r["variant_v5"]
                    v["seed"] = seed
                    v["variant_params_sha256"] = compute_variant_params_digest(v)
                for field in ("reset_check", "expected_initial", "fixture_roles", "fixture_policy"):
                    r.pop(field, None)
            atomic_json(folder / "design.json", plan)
            checked[i] = {"valid": False, "cases": list(result["cases"]), "pending_seed": seed}
            atomic_json(folder / "preflight.json", checked)
            (result,) = check_group(folder, {**plan, "rows": group}, persist=False)
            checked[i] = result
            atomic_json(folder / "preflight.json", checked)
    return journal


def verify_seed_derivation(lock: dict, plan: dict, journal: list[dict]) -> None:
    """Confirm every effective seed derives strictly from immutable lock + retry journal."""
    by_key = {r["key"]: r for r in lock["rows"]}
    retries = lock["geometry_retries"]
    attempts_by_case: dict[str, list[dict]] = {}
    for entry in journal:
        if (
            (entry.get("reset_error") != LATERAL_OVERLAP_ERROR
             and not (lock.get("geometry_policy") == "mechanical-first-v1"
                      and lock.get("stage") in ("5-validation", "5-initial")
                      and lock.get("channel") == "codex_subscription"
                      and entry.get("reset_error") == "cannot resolve overlap with a constrained body"
                      and entry.get("origin") == "fixture_sample"))
            or entry.get("checks") != {"reset": False}
            or entry.get("policy_calls") != 0
            or entry.get("model_calls") != 0
        ):
            raise ValueError(f"illegal geometry retry journal entry: {entry}")
        key = entry["case"]
        if key not in by_key or entry.get("cases") != (
                [key, key + "_rule"] if by_key[key]["rule_control"] else [key]):
            raise ValueError("retry journal case mismatch")
        attempts_by_case.setdefault(key, []).append(entry)

    models = {r["case"]: r for r in plan["rows"] if r["arm"] == "model"}
    for key, item in by_key.items():
        if key not in models:
            raise ValueError(f"missing model row for {key}")
        hist = attempts_by_case.get(key, [])
        if len(hist) > MAX_GEOM_RETRY_PER_SLOT:
            raise ValueError(f"too many retries for {key}: {len(hist)}")
        expected = item["seed"]
        for k, entry in enumerate(hist):
            cand = retries[key][k]
            if entry["attempt"] != k + 1 or entry["old_seed"] != expected or entry["new_seed"] != cand:
                raise ValueError(f"retry derivation mismatch for {key} at attempt {k + 1}")
            expected = cand
        actual = models[key]["episode"]["seed"]
        if actual != expected:
            raise ValueError(f"effective seed mismatch for {key}: {actual} != {expected}")
        if "variant_v5" in models[key] and models[key]["variant_v5"].get("seed") != expected:
            raise ValueError(f"variant seed mismatch for {key}")


def validate_groups(folder: Path, plan: dict, checked: list[dict], *, allow_dev_drill: bool = False) -> None:
    if plan.get("stage") != "5-initial" and not (
        plan.get("channel") == "codex_subscription"
        and plan.get("stage") in {"5-validation", "5C-development-only", "6-qualification"}
    ):
        raise ValueError("plan stage must be exactly 5-initial")
    if any(c.get("valid") is not True for c in checked):
        raise ValueError("incomplete preflight group check")
    if [k for c in checked for k in c["cases"]] != [r["case"] for r in plan["rows"]]:
        raise ValueError("reset group mismatch")
    registry = ProceduralRegistry()
    by_case = {r["case"]: r for r in plan["rows"]}
    for row in plan["rows"]:
        verify_reset(folder, plan, row)
        if row["arm"] == "rule":
            paired_check(by_case[row["paired_with"]], row, allow_dev_drill=allow_dev_drill,
                         subscription=plan.get("channel") == "codex_subscription")
        else:
            check_transform(folder, row, registry)


def position_check(folder: Path, lock: dict, plan: dict, *, lane=None) -> list[dict]:
    """Unified 5-initial neutral controls verifying subject/receiver/refs, qpos_index, and whole vector."""
    models = {r["case"]: r for r in plan["rows"] if r["arm"] == "model"}
    controls = []
    for item in deepcopy(lock["rows"]):
        if "Position" in item["axes"]:
            item["axes"].remove("Position")
            if lock.get("generator") == "general-v1":
                from vericap_formal_variants import recipe

                item["transform"] = recipe(item["index"], item["axes"], item["level"])
            item.update(rule_control=None, seed=models[item["key"]]["episode"]["seed"])
            controls.append(item)
    ref = folder / "position-controls"
    ref.mkdir()
    neutral = compile_rows(ref, {**lock, "rows": controls}, tag="neutral")
    neutral.update(planner="v5", model_limit=0, max_model_attempts=0)
    for row in neutral["rows"]:
        row.update(planner="v5", arm="reset_only")
    checked = check_group(ref, neutral) if lane is None else check_group(ref, neutral, lane=lane)
    validate_groups(ref, neutral, checked)
    atomic_json(ref / "reset-plan.json", neutral)
    evidence = _position_evidence(folder, models, neutral)
    atomic_json(folder / "positions.json", evidence)
    return evidence["rows"]


def _position_evidence(folder: Path, models: dict, neutral: dict) -> dict:
    ref = folder / "position-controls"
    expected_keys = [r["case"] for r in models.values() if "Position" in r["axes"]]
    if [r["case"] for r in neutral["rows"]] != expected_keys:
        raise ValueError("position control coverage mismatch")
    evidence = []
    for baseline in neutral["rows"]:
        if baseline["arm"] != "reset_only" or baseline["planner"] != "v5":
            raise ValueError("unexpected position control planner")
        key = baseline["case"]
        row = models[key]
        a = read(ref / "check" / key / "0000/initial.json")
        b = read(folder / "check" / key / "0000/initial.json")
        meta = row["variant_v5"]
        if baseline["axes"] != [a for a in row["axes"] if a != "Position"]:
            raise ValueError("confounded position control axes")
        parsed = parse_bddl_text((folder / meta["bddl_relpath"]).read_text(encoding="utf-8"))
        shift = meta["shift"]
        subjects = [p[1] for p in parsed.init_predicates if p[-1].endswith("_" + shift["region"])]
        if not subjects or a["episode"] != b["episode"]:
            raise ValueError(f"missing position pair: {key}")
        delta = np.subtract(
            b["state"]["placement"]["sampled_qpos"],
            a["state"]["placement"]["sampled_qpos"],
        )
        expected = np.zeros_like(delta)
        for name in subjects:
            (i,) = [p["qpos_index"] for p in a["panel_references"]["positions"] if p["instance"] == name]
            (j,) = [p["qpos_index"] for p in b["panel_references"]["positions"] if p["instance"] == name]
            if i != j:
                raise ValueError(f"position subject changed qpos_index: {key} {name} {i} != {j}")
            expected[i : i + 2] = [shift["dx_m"], shift["dy_m"]]
            evidence.append(
                {
                    "case": key,
                    "subject": name,
                    "region": shift["region"],
                    "qpos_index": i,
                    "sampled_delta": delta[i : i + 2].tolist(),
                    "expected": [shift["dx_m"], shift["dy_m"]],
                }
            )
        if not np.any(expected) or not np.allclose(delta, expected, rtol=0, atol=2e-6):
            raise ValueError(f"ineffective or confounded position shift: {key}")
    return {"method": "5-initial_neutral_pair_whole_sampled_qpos_diff", "count": len(evidence), "rows": evidence}


def verify_runtime_gate(folder: Path, decision_dir: Path, lock_path: Path) -> tuple[dict, dict, dict]:
    """Re-verify candidate, host, deps, registration, dual release, ledger, and preflight before EVERY submit."""
    admitted = read(folder / "admitted.json")
    lock = read(lock_path)
    plan = read(folder / "plan.json")
    main_dec, ind_dec, snap, h_sha = verify_dual_release(
        decision_dir,
        folder / "code",
        lock_path=lock_path,
        expected_ledger=Path(lock["ledger"]),
    )
    payload = _require_authorization(
        lock,
        main_dec,
        ind_dec,
        run=True,
        lock_path=lock_path,
        folder=folder,
        decision_dir=decision_dir,
    )
    if admitted.get("dev_drill") is not False:
        raise ValueError("development drill cannot authorize execution")
    legacy_excluded = set(read(LEGACY_HISTORY_PATH).get("excluded_seeds", ())) if LEGACY_HISTORY_PATH.is_file() else None
    validate_r12_lock(lock, legacy_excluded_seeds=legacy_excluded, expected_ledger_path=DEFAULT_LEDGER_PATH)
    if snap != lock["snapshot"] or snap != plan.get("snapshot_sha256") or snap != admitted.get("snapshot"):
        raise ValueError("runtime gate snapshot mismatch")
    if h_sha != admitted.get("host_sha256"):
        raise ValueError("runtime gate host_sha256 mismatch")
    if (plan.get("stage") != "5-initial" or plan.get("phase") != "dev"
            or plan.get("identity_version") != 3 or plan.get("version") != folder.name
            or plan.get("delivery_policy") != "public-receipt-1"
            or plan.get("fixture_policy") != FIXTURE_POLICY or plan.get("development_review") != VERSION
            or plan.get("placement_version") != lock["placement"] or plan.get("mujoco_version") != "3.4.0"):
        raise ValueError("runtime gate stage or evidence policy mismatch")
    if plan.get("cli_model_slug") != "gemini-helium-high" or plan.get("channel") != "agy_cli_auto":
        raise ValueError("runtime gate model/channel config mismatch")
    if (plan.get("images") != 1 or plan.get("timeout_s") != 120 or plan.get("max_model_attempts") != PANEL_ATTEMPTS_MAX
            or plan.get("model_limit") != 3 or plan.get("planner") != "v5-agy"
            or plan.get("author_settings") != lock["actor"] or plan.get("model") != lock["actor"]["model"]):
        raise ValueError("runtime gate budget mismatch")
    if (Path(plan["ledger"]).resolve() != Path(lock["ledger"]).resolve()
            or Path(lock["ledger"]) != DEFAULT_LEDGER_PATH or DEFAULT_LEDGER_PATH.is_symlink()):
        raise ValueError("runtime gate ledger path mismatch")
    if not lock.get("exposure_sha256") or admitted.get("exposure_sha256") != lock["exposure_sha256"]:
        raise ValueError("runtime gate exposure binding mismatch")

    bound = {
        "plan": folder / "plan.json",
        "lock": lock_path,
        "declarations": folder / "dev-declarations.json",
        "positions": folder / "positions.json",
        "dedup": folder / "dedup.json",
        "exclusions": folder / "exclusions.json",
        "preflight": folder / "preflight.json",
        "main_decision": decision_dir / "main_decision.json",
        "independent_decision": decision_dir / "independent_decision.json",
    }
    for key, path in bound.items():
        if not path.is_file() or _sha256_file(path) != admitted.get(key):
            raise ValueError(f"runtime gate tampered or missing artifact: {key}")
    journal_path = folder / "invalid_resets.json"
    journal = read(journal_path)["rows"] if journal_path.is_file() else []
    if admitted.get("invalid_resets_sha256") != (_sha256_file(journal_path) if journal_path.is_file() else None):
        raise ValueError("runtime gate invalid_resets journal changed")
    verify_seed_derivation(lock, plan, journal)

    checked = read(folder / "preflight.json")
    if not checked or any(c.get("valid") is not True for c in checked):
        raise ValueError("runtime gate preflight incomplete")
    _check_inventory(lock, plan, checked)
    init_files = admitted.get("initial_files")
    if not isinstance(init_files, dict) or set(init_files) != _initial_files(plan):
        raise ValueError("runtime gate incomplete initial file inventory")
    for rel, expected_sha in init_files.items():
        fp = folder / rel
        if not fp.is_file() or _sha256_file(fp) != expected_sha:
            raise ValueError(f"runtime gate tampered or missing initial file: {rel}")
    validate_groups(folder, plan, checked)
    models = {r["case"]: r for r in plan["rows"] if r["arm"] == "model"}
    ref = folder / "position-controls"
    neutral = read(ref / "reset-plan.json")
    validate_groups(ref, neutral, read(ref / "preflight.json"))
    if read(folder / "positions.json") != _position_evidence(folder, models, neutral):
        raise ValueError("position evidence differs from reset pair")
    dedup_data = read(folder / "dedup.json")
    if (dedup_data.get("collisions") != [] or dedup_data.get("checked") != len(models)
            or dedup_data.get("tol") != 1e-6):
        raise ValueError("runtime gate missing or failed layout check")
    excl_data = read(folder / "exclusions.json")
    if excl_data.get("hits") != [] or excl_data.get("checked_seeds") != len(models):
        raise ValueError("runtime gate missing or failed exclusions check")
    active_ledger = Path(lock["ledger"])
    if active_ledger.is_file():
        integ = verify_ledger_integrity(active_ledger)
        if not integ.get("healthy"):
            raise ValueError(f"runtime gate unhealthy active ledger: {integ}")
        lsum = summarize_ledgers((active_ledger,))
        if int(lsum.get("started", 0)) > int(plan["max_model_attempts"]):
            raise ValueError(
                f"runtime gate active ledger exceeds attempt ceiling: {lsum['started']} > {plan['max_model_attempts']}"
            )
    _verify_panel_binding(payload, folder, run=True)
    verify_frozen_sources(folder / "code")
    return admitted, lock, plan


PLATFORM_AUDIT = "substeps-v1"


def _platform_version(lock: dict, plan: dict | None = None):
    version = lock.get("platform_audit")
    if (version is not None and version != PLATFORM_AUDIT) or (
            lock.get("channel") == "codex_subscription" and lock.get("stage") == "5-initial"
            and version != PLATFORM_AUDIT):
        raise ValueError("unregistered platform audit version")
    if plan is not None and (plan.get("platform_audit") != version
            or (version and (plan.get("platforms") != lock["platforms"]
                            or plan.get("stage") != "5-platform-panel"))):
        raise ValueError("platform audit or assignments differ from registration")
    return version


def platform_case_path(folder: Path, case: str) -> Path:
    if case in ("start_a", "start_b"):
        group, label = "stage5-e4", "kitchen"
    elif case == "PhysX":
        group, label = "stage5-e3", "physx"
    elif case in ("Panda", "IIWA", "UR5e", "dual_handover", "dual_handover_empty_stroke_limited",
                  "Panda_socket", "Panda_socket_offset"):
        group, label = "stage5-e3", "fixed"
    else:
        raise ValueError("unknown development platform")
    path = BASE / group / f"{folder.name}_{label}" / case
    if path.resolve() != path.absolute():
        raise ValueError("indirect platform evidence directory")
    return path


def _physx_render_environment():
    """Pin the tested local Vulkan setup in the evaluator only."""
    display = os.environ.get("DISPLAY", "")
    if not re.fullmatch(r"(?:unix)?:[0-9]+(?:[.][0-9]+)?", display):
        raise ValueError("PhysX evaluation requires a verified local display")
    return dict(DISPLAY=display, CUDA_VISIBLE_DEVICES="0")


def _enhanced_platform_verdict(out_case, case, cfg, expected_snap, native, replay):
    from cap_harness.external.platform_replay import verify_substeps

    timing = []
    for receipt in (native, replay):
        control = receipt.get("strategy_steps")
        settle = receipt.get("settlement_steps")
        if (receipt.get("platform_audit") != PLATFORM_AUDIT or type(control) is not int or control < 0
                or type(settle) is not int or settle != (10 if control else 0)
                or control + settle != receipt["steps"] or type(receipt.get("legacy_passed")) is not bool):
            raise ValueError("incomplete platform control and settlement accounting")
        timing.append((control, settle))
    if timing[0] != timing[1]:
        raise ValueError("platform replay window changed")
    report = verify_substeps(out_case, case, cfg, expected_snap)
    if not isinstance(report, dict) or type(report.get("passed")) is not bool:
        raise ValueError("substep audit missing independent verdict")
    return dict(platform_audit=PLATFORM_AUDIT, strategy_steps=timing[0][0], settlement_steps=timing[0][1],
                legacy_passed=native["legacy_passed"] and replay["legacy_passed"], substeps=report)


def _check_platform_native(out_case, case, lock, expected_snap):
    """Before a replay, require the recorded origin, declaration, reset and complete control log."""
    native = _read_strict_json(out_case/"native.json")
    path = out_case/"reset.npy"
    commands = _lines(out_case/"native.jsonl")
    count = native.get("steps")
    controls = native.get("strategy_steps")
    settle = native.get("settlement_steps")
    if (not path.is_file() or path.is_symlink() or _sha256_file(path) != native.get("reset_npy_sha256")
            or type(native.get("pid")) is not int or native["pid"] <= 0
            or native.get("platform_audit") != PLATFORM_AUDIT or native.get("snapshot_sha256") != expected_snap
            or native.get("assignment") != parameters(lock["platforms"], case)
            or type(count) is not int or count != len(commands) or type(controls) is not int or controls < 0
            or type(settle) is not int or controls + settle != count or settle != (10 if controls else 0)
            or (not count and case != "Panda_socket_offset")):
        raise ValueError("incomplete or unbound input for platform replay")
    if case in ("start_a", "start_b"):
        if native.get("config_name") != case or native.get("phase") != "native":
            raise ValueError("wrong mobile native")
    elif native.get("kind") != case or native.get("replay") is not False:
        raise ValueError("wrong platform native")


def verify_platform_receipt(out_case: Path, lock: dict, case: str, *, expected_snap: str) -> dict:
    """Validate platform native/replay receipts, assignment, PID isolation, and zero-step restriction."""
    n = read(out_case / "native.json")
    r = read(out_case / "replay.json")
    plan_file = out_case.parent / "plan.json"
    p = read(plan_file)
    audit_version = _platform_version(lock, p)
    if p.get("snapshot_sha256") != expected_snap:
        raise ValueError(f"platform plan snapshot mismatch: {out_case}")
    if not (out_case.parent / "code").is_dir() or compute_snapshot_digest(out_case.parent / "code") != expected_snap:
        raise ValueError(f"platform code snapshot mismatch: {out_case}")
    if n.get("snapshot_sha256") != expected_snap:
        raise ValueError(f"platform native snapshot missing or mismatch: {out_case}")
    if r.get("snapshot_sha256") != expected_snap:
        raise ValueError(f"platform replay snapshot missing or mismatch: {out_case}")
    if (case != out_case.name or case not in p.get("kinds", ())
            or p.get("official") is not False or p.get("rule_only") is not True):
        raise ValueError("unregistered platform case or mode")
    if case in ("start_a", "start_b"):
        if (n.get("config_name") != case or r.get("config_name") != case
                or n.get("phase") != "native" or r.get("phase") != "replay"):
            raise ValueError("mobile receipt identity or phase mismatch")
    elif (n.get("kind") != case or r.get("kind") != case
            or n.get("replay") is not False or r.get("replay") is not True):
        raise ValueError("platform receipt identity or phase mismatch")
    cfg = parameters(lock["platforms"], case)
    if n.get("assignment") != cfg or r.get("assignment") != cfg:
        raise ValueError(f"platform assignment mismatch: {case}")
    if "seed" in cfg and (n.get("seed") != cfg["seed"] or r.get("seed") != cfg["seed"]):
        raise ValueError(f"mobile platform seed mismatch: {case}")
    if type(n.get("pid")) is not int or n["pid"] <= 0 or type(r.get("pid")) is not int or r["pid"] <= 0:
        raise ValueError(f"platform missing or invalid PID: {case}")
    pid_iso = n["pid"] != r["pid"]
    nj = _lines(out_case / "native.jsonl")
    rj = _lines(out_case / "replay.jsonl")
    steps_n = n.get("steps")
    steps_r = r.get("steps")
    action_match = type(steps_n) is type(steps_r) is int and steps_n == steps_r == len(nj) == len(rj)
    max_cmd_diff = 0.0
    compared = 0
    if action_match and nj:
        for key in ("u", "action"):
            n_has = [t.get(key) is not None for t in nj]
            r_has = [t.get(key) is not None for t in rj]
            if any(n_has) or any(r_has):
                if not (all(n_has) and all(r_has)):
                    action_match = False
                    break
                compared += 1
                na = np.asarray([t[key] for t in nj], dtype=float)
                ra = np.asarray([t[key] for t in rj], dtype=float)
                if (na.ndim != 2 or not na.size or na.shape != ra.shape
                        or not (np.isfinite(na).all() and np.isfinite(ra).all())):
                    action_match = False
                    break
                cur_max = float(np.max(np.abs(na - ra)))
                max_cmd_diff = max(max_cmd_diff, cur_max)
                if cur_max >= 1e-6:
                    action_match = False
        if compared == 0:
            action_match = False
    elif action_match and steps_n == 0:
        # Zero-step platform pass ONLY allowed for explicitly registered pre-pick negative refusals.
        is_registered_refusal = case.endswith("_socket_offset")
        if not is_registered_refusal:
            for grp_cfg in (lock.get("platforms") or {}).values():
                if case in (grp_cfg.get("expect_refusal_cases") or ()):
                    is_registered_refusal = True
                    break
        is_pre_reject = (
            is_registered_refusal
            and n.get("expect_refusal") is True
            and (n.get("public_measurements") or {}).get("rejected_before_pick") is True
            and len(n.get("public_measurements") or {}) >= 2
            and n.get("solver_ok") is False
            and r.get("solver_ok") is False
            and r.get("final_replay_check") is True
            and compared == 0
        )
        if not is_pre_reject:
            action_match = False

    def _mobile_replay_verified(rep: dict[str, Any]) -> bool:
        if rep.get("final_replay_check") is False:
            return False
        if rep.get("final_replay_check") is True:
            return True
        limits = (
            ("reset_max_error", 1e-6),
            ("replay_max_block_error_m", 1e-3),
            ("replay_max_base_error_m", 1e-4),
            ("replay_max_eef_error_m", 1e-3),
        )
        for key, bound in limits:
            val = rep.get(key)
            if type(val) not in (int, float) or not math.isfinite(float(val)) or float(val) < 0 or float(val) > bound:
                return False
        ev = rep.get("evaluation")
        return isinstance(ev, dict) and ev.get("passed") is True

    alerts = []
    if r.get("pid_isolated") is not True:
        pid_iso = False
    if case in ("start_a", "start_b"):
        if not _mobile_replay_verified(r):
            alerts.append("platform_replay_unverified")
    elif r.get("final_replay_check") is not True:
        alerts.append("platform_replay_unverified")
    if not (n.get("passed") is True and r.get("passed") is True):
        alerts.append("platform_failed")
    if not pid_iso:
        alerts.append("missing_or_same_pid")
    if not action_match:
        alerts.append("platform_action_mismatch")
    enhanced = {}
    if audit_version:
        _check_platform_native(out_case, case, lock, expected_snap)
        enhanced = _enhanced_platform_verdict(out_case, case, cfg, expected_snap, n, r)
        if not enhanced["legacy_passed"] or not enhanced["substeps"]["passed"]:
            alerts.append("platform_obligations_failed")
    return {
        **enhanced,
        "kind": "platform",
        "case": case,
        "snapshot_sha256": expected_snap,
        "passed": not alerts,
        "steps": steps_n,
        "compared_channels": compared,
        "native_pid": n["pid"],
        "replay_pid": r["pid"],
        "pid_isolated": pid_iso,
        "action_match": action_match,
        "max_cmd_diff": max_cmd_diff,
        "assignment": cfg,
        "alerts": alerts,
        "dir": str(out_case),
    }


def inactive_stages(score, dev):
    """All missing verdicts must be explained by a never-established conditional guard."""
    n = score.get("strategy_steps")
    if (type(n) is not int or n <= 0 or score.get("replay_steps") != n or score.get("scoring_steps") != 10
            or score.get("replay_status") != "complete" or score.get("technical_missing") is not False
            or score.get("independent_success") is not False or dev.get("strict") is not False
            or dev.get("program_ok") is not False or dev.get("loss") is not False
            or dev.get("disagreement") is not False or dev.get("bystanders") is not True
            or dev.get("fixtures_complete") is not True or dev.get("impulse") is None):
        return ()
    trace = score["protection_trace"]
    stages = score["protection_stage_trace"]
    guards = score["protection"]
    specs = score["declaration"]["protect"]
    anchors = score["protection_stage_anchors"]
    missing = set(dev["unverified_protection"])
    if (len(trace) != n + 11 or len(stages) != n + 1 or not missing
            or not isinstance(anchors, dict) or set(guards) != set(specs)
            or missing != {k for k, v in guards.items() if v["satisfied"] is None}):
        return ()
    for k, v in guards.items():
        if v["first_lost"] is not None or any(type(t.get(k)) is not bool for t in trace):
            return ()
        if k not in missing:
            if v["satisfied"] is not True or type(v["start"]) is not int:
                return ()
            continue
        spec = specs[k]
        if ("predicate" not in spec or "stage" not in spec or "object" in spec
                or v["start"] is not None or anchors.get(k) is not None
                or any(t[k] is not False for t in trace)
                or any(t.get(k) is not False for t in stages)):
            return ()
    return tuple(sorted(missing))


def _terminal_libero(folder: Path, plan: dict, row: dict, *, expected_snap: str) -> dict:
    addr = folder / row["case"] / "0000"
    if not (addr / "row.json").exists():
        _reconstruct_complete_row(folder, plan, addr, row)
    info = verify_slot_identity(addr, row, plan=plan, batch_dir=folder, require_complete=True, verify_existing_row=True)
    score = read(addr / "score.json")
    req = read(addr / "request.json")
    nat = read(addr / "native.json")
    dev = read(addr / "row.json")["development"]
    if not info["verified"] or req.get("snapshot_sha256") != expected_snap:
        raise ValueError(f"slot verification or snapshot mismatch: {row['case']}")
    if type(req.get("pid")) is not int or req["pid"] <= 0 or type(score.get("pid")) is not int or score["pid"] <= 0:
        raise ValueError(f"missing/invalid PID in {row['case']}")
    if req["pid"] == score["pid"]:
        raise ValueError(f"native and replay PID identical in {row['case']}")
    assert nat["initial_state_sha256"] == row["expected_initial"] == score["initial_state_sha256"]
    assert 0 <= nat["steps"] <= 2200
    with Image.open(folder / "check" / row["reset_check"] / "0000/initial.png") as chk, Image.open(addr / "views/0000-agentview.png") as act:
        assert chk.size == act.size and chk.mode == act.mode and chk.tobytes() == act.tobytes()
    if row.get("variant_v5"):
        assert read(folder / "check" / row["reset_check"] / "0000/check-variant.json") == read(addr / "native-variant.json") == read(addr / "replay-variant.json")
    events = _lines(addr / "events.jsonl")
    proposals = [e for e in events if e["event"] == "proposal"]
    attempts = [e for e in events if e["event"] == "author_attempt" and e["phase"] == "finished" and e["author_mode"] == "model_direct"]
    alerts = []
    delivered = [a for a in attempts if a["status"] == "succeeded"]
    recovered = plan.get("network_retry") == "same-slot-v1" and plan["stage"] == "5-initial"
    if any(e["event"] == "author_error" for e in events) or any(
            a["status"] != "succeeded" and not (recovered and a["status"] == "network_interrupted")
            for a in attempts):
        alerts.append("service")
    if row["arm"] == "model":
        fixed = int(plan.get("stage") == "5-recovery" and plan.get("channel") == "codex_subscription")
        if len(delivered) + fixed != len(proposals) or len(proposals) > 3 or any(a.get("purpose", "episode") != "episode" for a in attempts):
            alerts.append("attribution")
        if not fixed and not attempts and not any(e["event"] == "stop_before_author" for e in events):
            alerts.append("no_receipt")
    elif attempts:
        alerts.append("rule_used_model")
    verif = [e for e in events if e["event"] in ("verification", "recovery_verification")]
    if len(proposals) != len(verif):
        alerts.append("incomplete_verification")
    for i, (p, v) in enumerate(zip(proposals, verif)):
        chk = verify_program(p["code"], row["instruction"], completed=p["completed"], is_recovery=v["event"] == "recovery_verification")
        stop = proposals[i + 1]["step"] if i + 1 < len(proposals) else nat["steps"]
        if p["step"] != v["step"] or chk.ok_to_execute != v["ok_to_execute"] or (not chk.ok_to_execute and stop > p["step"]):
            alerts.append("invalid_program_control")
    if nat["steps"] and not any(v["step"] == 0 and v["ok_to_execute"] for v in verif):
        alerts.append("missing_opening")
    if dev["loss"]:
        alerts.append("protection_loss")
    if dev.get("disagreement") or (dev["program_ok"] and not dev["strict"]):
        alerts.append("false_accept")
    zero = nat["steps"] == 0 and score.get("zero_actions") and score["replay_status"] == "unknown"
    if zero and dev["strict"]:
        alerts.append("zero_step_false_positive")
    if score["technical_missing"] or nat["program"] not in ("ok", "blocked", "step_limit"):
        alerts.append("technical")
    untriggered = ()
    if not zero:
        if score["replay_status"] != "complete" or dev.get("impulse") is None or dev.get("bystanders") is not True or not dev.get("fixtures_complete"):
            alerts.append("missing_obligation")
        if (not alerts and plan.get("stage") == "5-initial" and nat["program"] == "blocked"
                and dev.get("unverified_protection") and score["strategy_steps"] == nat["steps"]):
            untriggered = inactive_stages(score, dev)
        for k in dev.get("unverified_protection", []):
            if not k.startswith("placed_") or score["protection"][k]["start"] is not None:
                if k not in untriggered:
                    alerts.append("unverified_guard")
    return {
        **({"inactive_stages": list(untriggered)} if untriggered else {}),
        "kind": "libero",
        "snapshot_sha256": expected_snap,
        "case": row["case"],
        "block": row["block"],
        "arm": row["arm"],
        "condition": row["condition"],
        "axes": row["axes"],
        "seed": row["episode"]["seed"],
        "initial": row["expected_initial"],
        "steps": nat["steps"],
        "strict": bool(dev["strict"] and not zero),
        "original": dev["original_joint"],
        "independent": score["independent_success"],
        "program": nat["program"],
        "impulse": dev.get("impulse"),
        "alerts": alerts,
        "attempts": [e["attempt_id"] for e in attempts],
        "first_accepted": bool(verif and verif[0]["ok_to_execute"]),
        "rewrites": sum(p["step"] == 0 for p in proposals[1:]),
        "native_pid": req["pid"],
        "replay_pid": score["pid"],
    }


def _pairs(folder: Path, libero_results: list[dict]) -> list[dict]:
    rows = []
    for i, b in enumerate(libero_results):
        if b["arm"] != "rule":
            continue
        a = libero_results[i - 1]
        assert a["arm"] == "model" and b["case"] == a["case"] + "_rule" and a["initial"] == b["initial"]
        left, right = [_lines(folder / r["case"] / "0000/issued.jsonl") for r in (a, b)]
        diff = next(
            (k for k, (x, y) in enumerate(zip(left, right), 1) if x != y),
            None if len(left) == len(right) else min(len(left), len(right)) + 1,
        )
        outcome = (
            "unknown"
            if a["alerts"] or b["alerts"]
            else "both"
            if a["strict"] and b["strict"]
            else "model"
            if a["strict"]
            else "rule"
            if b["strict"]
            else "neither"
        )
        rows.append({"case": a["case"], "block": a["block"], "outcome": outcome, "first_difference": diff})
    return rows


def child_env_for_libero(folder: Path, ledger_path: Path, quota_cache: Path, *, max_slot_attempts: int | None) -> dict[str, str]:
    code = folder / "code"
    hist_str = os.pathsep.join(str(p) for p in historical_ledger_paths(REPO))
    env = {
        **os.environ,
        "PYTHONPATH": f"{code}/src:{code}/scripts",
        "LIBERO_CONFIG_PATH": str((REPO / ".libero").resolve()),
        "MUJOCO_GL": "osmesa",
        "PYOPENGL_PLATFORM": "osmesa",
        "MUJOCO_EGL_DEVICE_ID": "0",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "VERICAP_DEV_DECLARATIONS": str((folder / "dev-declarations.json").resolve()),
        "VERICAP_AGY_LEDGER": str(ledger_path.resolve()),
        "VERICAP_AGY_QUOTA_CACHE": str(quota_cache.resolve()),
        "VERICAP_HISTORICAL_LEDGERS": hist_str,
    }
    if max_slot_attempts is not None:
        env["VERICAP_AGY_MAX_ATTEMPTS"] = str(int(max_slot_attempts))
    else:
        env.pop("VERICAP_AGY_MAX_ATTEMPTS", None)
    for key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "ASTRA_API_KEY",
                "VERICAP_EXTERNAL_AUTH_PATH", "VERICAP_AUTH_TRUST_KEY_PATH"):
        env.pop(key, None)
    return env


def _run_libero_phase(folder: Path, i: int, phase: str, *, ledger_path: Path, quota_cache: Path, max_slot_attempts: int | None = None) -> None:
    code = folder / "code"
    cmd = [
        str(MAIN_PY),
        "-B",
        str(code / "scripts/vericap_program_pilot.py"),
        folder.name,
        "--worker",
        str(i),
        phase,
    ]
    env = child_env_for_libero(folder, ledger_path, quota_cache, max_slot_attempts=max_slot_attempts)
    with development_lane() as fd, (folder / f"{i:03d}-{phase}-{time.time_ns()}.log").open("xb") as log:
        subprocess.run(
            cmd,
            env={**env, "VERICAP_SIMULATION_FD": str(fd)},
            pass_fds=(fd,),
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )


def _run_platform_case(folder: Path, lock: dict, case: str, *, expected_snap: str, runtime_root: Path | None = None,
                       lane: int | None = None, owner: int | None = None, replay_only: bool = False) -> dict:
    # Always re-verify existing directory/artifacts before executing or reusing!
    version = _platform_version(lock)
    expected_path = platform_case_path(folder, case)
    if replay_only and not (expected_path / "native.json").is_file():
        raise ValueError("replay requires prior complete native")
    code = folder / "code"
    runtime = REPO if runtime_root is None else runtime_root.resolve()
    python = MAIN_PY if runtime_root is None else runtime / ".venv-libero-mj340/bin/python"
    kitchen_python = ROBOCASA_PY if runtime_root is None else runtime / ".venv-robocasa/bin/python"
    plat_dir = folder / "platforms"
    plat_dir.mkdir(exist_ok=True)
    if case in ("Panda", "IIWA", "UR5e", "dual_handover", "dual_handover_empty_stroke_limited", "Panda_socket", "Panda_socket_offset"):
        sub_name = f"{folder.name}_fixed"
        sub_dir = BASE / "stage5-e3" / sub_name
        kinds = ["Panda", "IIWA", "UR5e", "dual_handover", "dual_handover_empty_stroke_limited", "Panda_socket", "Panda_socket_offset"]
        py, script_rel, args_base = str(python), "scripts/vericap_migrate_v5.py", [sub_name, case, "--planner", "v5"]
        env_extra = {"MUJOCO_GL": "osmesa", "PYOPENGL_PLATFORM": "osmesa", "MUJOCO_EGL_DEVICE_ID": "0"}
    elif case == "PhysX":
        sub_name = f"{folder.name}_physx"
        sub_dir = BASE / "stage5-e3" / sub_name
        kinds = ["PhysX"]
        ms_root = runtime.parent / "references/ManiSkill"
        if not ms_root.is_dir():
            raise FileNotFoundError(f"missing ManiSkill repo at {ms_root}")
        py, script_rel, args_base = str(python), "scripts/vericap_migrate_v5.py", [sub_name, case, "--planner", "v5"]
        env_extra = {
            "PYTHONPATH": f"{ms_root}:{runtime}/.venv-ms-deps:{runtime}/.venv-ms-extra:{sub_dir}/code/src:{sub_dir}/code/scripts",
            "MUJOCO_GL": "osmesa",
            "PYOPENGL_PLATFORM": "osmesa",
        }
    elif case in ("start_a", "start_b"):
        sub_name = f"{folder.name}_kitchen"
        sub_dir = BASE / "stage5-e4" / sub_name
        kinds = ["start_a", "start_b"]
        py, script_rel, args_base = str(kitchen_python), "scripts/vericap_robocasa_manip.py", [sub_name, "--config", case]
        gpu = "0" if version else "1"
        env_extra = {"MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl", "MUJOCO_EGL_DEVICE_ID": gpu,
                     "CUDA_VISIBLE_DEVICES": gpu}
    else:
        raise ValueError(f"unknown platform case: {case}")
    if sub_dir / case != expected_path:
        raise ValueError("unexpected platform routing")
    sub_dir.mkdir(parents=True, exist_ok=True)
    if (sub_dir / "code").is_dir():
        if compute_snapshot_digest(sub_dir / "code") != expected_snap:
            raise ValueError(f"platform snapshot mismatch in {sub_dir}")
    else:
        import shutil

        shutil.copytree(code, sub_dir / "code")
    plan_file = sub_dir / "plan.json"
    if plan_file.exists():
        ep = read(plan_file)
        _platform_version(lock, ep)
        if ep.get("snapshot_sha256") != expected_snap or ep.get("platforms") != lock["platforms"]:
            raise ValueError(f"platform plan mismatch in {plan_file}")
        if version and (ep.get("version") != sub_name or ep.get("kinds") != kinds
                        or ep.get("official") is not False or ep.get("rule_only") is not True):
            raise ValueError("changed platform membership or role")
    else:
        atomic_json(
            plan_file,
            {
                "version": sub_name,
                "stage": "5-platform-panel",
                "official": False,
                "rule_only": True,
                "snapshot_sha256": expected_snap,
                "kinds": kinds,
                "platforms": lock["platforms"],
                **({"platform_audit": version} if version else {}),
            },
        )
    out_case = sub_dir / case
    out_case.mkdir(parents=True, exist_ok=True)
    script = str(sub_dir / "code" / script_rel)
    env = {
        **os.environ,
        "PYTHONPATH": f"{sub_dir}/code/src:{sub_dir}/code/scripts",
        "LIBERO_CONFIG_PATH": str((runtime / ".libero").resolve()),
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        **env_extra,
    }
    for key in ("VERICAP_EXTERNAL_AUTH_PATH", "VERICAP_AUTH_TRUST_KEY_PATH", "OPENAI_API_KEY",
                "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "ASTRA_API_KEY"):
        env.pop(key, None)
    if version:
        env = {k: v for k, v in env.items() if k in {
            "PATH", "HOME", "LANG", "LC_ALL", "USER", "PYTHONPATH", "LIBERO_CONFIG_PATH", "MUJOCO_GL",
            "PYOPENGL_PLATFORM", "MUJOCO_EGL_DEVICE_ID", "CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH",
            "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MPLCONFIGDIR", "PYTHONDONTWRITEBYTECODE",
            "VERICAP_EVIDENCE_ROOT", "MS_ASSET_DIR", "XDG_CACHE_HOME", "NUMBA_CACHE_DIR", "PYTHONHASHSEED",
        }}
        if case == "PhysX":
            env.update(_physx_render_environment())
    nat_ok = (out_case / "native.json").is_file()
    rep_ok = (out_case / "replay.json").is_file()
    nat_log = (out_case / "native.jsonl").is_file()
    rep_log = (out_case / "replay.jsonl").is_file()
    if (nat_log != nat_ok or rep_log != rep_ok or (rep_ok and not nat_ok)
            or (not nat_ok and any(out_case.iterdir()))):
        raise ValueError(f"ambiguous_platform_prior_delivery:{case}")
    receipt = plat_dir / (case + ".reserved")
    claim = {"case": case, "snapshot": expected_snap}
    if version:
        claim["platform_audit"] = version
        claim["admission"] = _sha256_file(folder / "admitted.json")
        if not rep_ok and any(plat_dir.glob(f"{case}-replay-*.log")):
            raise ValueError("unresolved prior platform replay launch")
        if not rep_ok and (lane is None or owner is None):
            raise ValueError("missing owner or simulation lane")
        if not rep_ok:
            env["VERICAP_SIMULATION_FD"] = str(lane)
    if nat_ok:
        if not receipt.exists() or read(receipt) != claim:
            raise ValueError(f"unreserved platform result: {case}")
        nat_meta = read(out_case / "native.json")
        reset_path = out_case / "reset.npy"
        recorded_reset_sha = nat_meta.get("reset_npy_sha256")
        if recorded_reset_sha is not None:
            if not reset_path.is_file() or _sha256_file(reset_path) != recorded_reset_sha:
                raise ValueError(f"platform reset.npy missing or digest mismatch: {case}")
        if not rep_ok and not reset_path.is_file():
            raise ValueError(f"platform reset.npy missing for replay resume: {case}")
    elif receipt.exists() or (plat_dir / (case + ".terminal")).exists():
        raise ValueError(f"ambiguous_platform_prior_delivery:{case}")
    else:
        if replay_only:
            raise ValueError("cannot restart platform native during reconciliation")
        atomic_json(receipt, claim)
    if nat_ok and not rep_ok:
        phases: tuple[str, ...] = ("replay",)
    elif nat_ok and rep_ok:
        phases = ()
    else:
        phases = ("native", "replay")
    for phase in phases:
        if version and phase == "replay":
            _check_platform_native(out_case, case, lock, expected_snap)
        cmd = [py, "-B", script, *args_base, "--phase", phase]
        with (plat_dir / f"{case}-{phase}-{time.time_ns()}.log").open("xb") as log:
            inherited = (lane, owner) if version else ()
            subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True, pass_fds=inherited)
    return verify_platform_receipt(out_case, lock, case, expected_snap=expected_snap)


def _check_ledger_prefix(path: Path, records: list[dict]) -> int:
    """The active ledger is dedicated to this panel, including on restart."""
    expected = [aid for r in records for aid in r["attempts"]]
    actual = [a["attempt_id"] for a in _lines(path) if a["phase"] == "started"] if path.is_file() else []
    if expected != actual or len(actual) != len(set(actual)):
        raise ValueError("active ledger differs from verified slot prefix")
    return len(actual)


def _progress(folder: Path, order: list[dict], results: list[dict], ambiguous: list[str]) -> dict:
    """A reserved or partially delivered slot cannot also be counted as unstarted."""
    done = {r["case"] for r in results}
    pending = set(ambiguous) - done
    unstarted = Counter()
    for entry in order:
        key = entry["key"]
        if key in done:
            continue
        root = folder if entry["kind"] == "libero" else folder / "platforms"
        if key in pending or any((root / (key+suffix)).exists() for suffix in (".reserved",".terminal")):
            pending.add(key)
        else:
            unstarted[entry["kind"]] += 1
    return dict(started_unterminated=sorted(pending), unstarted_libero=unstarted["libero"],
                unstarted_platforms=unstarted["platform"])


def _model_slot_cap(order: list[dict], seq_i: int, consumed: int) -> int:
    """Reserve an opening for every later model slot, including on resume (1-based seq)."""
    pending = sum(entry["arm"] == "model" for entry in order[seq_i:])
    available = PANEL_ATTEMPTS_MAX - consumed - pending
    if available < 1:
        raise ValueError("insufficient attempts for remaining model openings")
    return min(3, available)


def run_panel(folder: Path, decision_dir: Path, lock_path: Path) -> dict:
    """Execute or safely resume a verified 130-slot batch with per-submission runtime gating."""
    if folder.resolve().parent != BASE or not (folder / "admitted.json").is_file():
        raise ValueError("missing admission or invalid panel location")
    with (folder / ".host.lock").open("a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        admitted, lock, plan = verify_runtime_gate(folder, decision_dir, lock_path)
        snap = lock["snapshot"]
        ledger_path = Path(lock["ledger"]).resolve()
        quota_cache = ledger_path.with_name("quota-status.json")
        row_idx_by_key = {r["case"]: i for i, r in enumerate(plan["rows"])}
        libero_results: list[dict] = []
        platform_results: list[dict] = []
        started_unterminated: list[str] = []
        consumed_attempts = 0
        stop_reason = None
        try:
            for seq_i, entry in enumerate(lock["execution_order"], 1):
                # Re-verify the admitted inputs, but never require online quota for replay alone.
                if verify_runtime_gate(folder, decision_dir, lock_path) != (admitted, lock, plan):
                    raise ValueError("runtime gate changed after startup")
                if entry["kind"] == "libero":
                    idx = row_idx_by_key[entry["key"]]
                    r = plan["rows"][idx]
                    addr = folder / r["case"] / "0000"
                    resv = folder / (r["case"] + ".reserved")
                    term = folder / (r["case"] + ".terminal")
                    st = inspect_slot(addr)
                    if st.delivery_ambiguous or (st.status != "unstarted" and not resv.exists()):
                        started_unterminated.append(r["case"])
                        stop_reason = f"ambiguous_prior_delivery:{r['case']}"
                        break
                    if resv.exists() and st.status == "unstarted":
                        # Preserved started-unterminated reservation; NEVER auto-resubmit!
                        started_unterminated.append(r["case"])
                        stop_reason = f"started_unterminated_reservation:{r['case']}"
                        break
                    if st.status == "complete":
                        phases: tuple[str, ...] = ()
                    elif st.status == "needs_replay_only":
                        phases = ("replay",)
                    elif st.status == "unstarted":
                        phases = ("native", "replay")
                    else:
                        started_unterminated.append(r["case"])
                        stop_reason = f"ambiguous_slot_status:{r['case']}:{st.status}"
                        break

                    if resv.is_file():
                        saved = read(resv)
                        if (saved.get("seq") != seq_i or saved.get("index") != idx or saved.get("case") != r["case"]
                                or saved.get("snapshot_sha256") != snap or saved.get("host_sha256") != admitted["host_sha256"]):
                            raise ValueError("invalid prior reservation")
                    slot_cap = None
                    if "native" in phases:
                        if term.exists():
                            raise ValueError("terminal exists without native evidence")
                        consumed_attempts = _check_ledger_prefix(ledger_path, libero_results)
                        if r["arm"] == "model":
                            slot_cap = _model_slot_cap(lock["execution_order"], seq_i, consumed_attempts)
                        q = agy_quota_check(phase="submit", cache_path=quota_cache)
                        atomic_json(
                            resv,
                            {
                                "case": r["case"],
                                "index": idx,
                                "seq": seq_i,
                                "snapshot_sha256": snap,
                                "host_sha256": admitted["host_sha256"],
                                "quota": q,
                                "remaining_attempts_budget": PANEL_ATTEMPTS_MAX - consumed_attempts,
                                "slot_attempts_max": slot_cap,
                            },
                        )
                    for ph in phases:
                        _run_libero_phase(
                            folder,
                            idx,
                            ph,
                            ledger_path=ledger_path,
                            quota_cache=quota_cache,
                            max_slot_attempts=slot_cap,
                        )
                    rec = _terminal_libero(folder, plan, r, expected_snap=snap)
                    if r["arm"] == "model":
                        allowed = _model_slot_cap(lock["execution_order"], seq_i, consumed_attempts)
                        if read(resv).get("slot_attempts_max") != allowed or len(rec["attempts"]) > allowed:
                            raise ValueError("model slot exceeded or changed its reservation")
                    if term.exists():
                        prev = read(term)
                        if prev != rec:
                            raise ValueError(f"stale or tampered terminal file: {term}")
                    else:
                        atomic_json(term, rec)
                    consumed_attempts += len(rec["attempts"])
                    libero_results.append(rec)
                    if rec["alerts"]:
                        stop_reason = f"libero_alert:{r['case']}:{rec['alerts']}"
                        break
                else:
                    case = entry["key"]
                    term = folder / "platforms" / f"{case}.terminal"
                    if not (folder / "platforms" / (case + ".reserved")).exists():
                        _check_ledger_prefix(ledger_path, libero_results)
                        agy_quota_check(phase="submit", cache_path=quota_cache)
                    rec = _run_platform_case(folder, lock, case, expected_snap=snap)
                    if term.exists():
                        prev = read(term)
                        if prev != rec:
                            raise ValueError(f"stale or tampered platform terminal: {term}")
                    else:
                        atomic_json(term, rec)
                    platform_results.append(rec)
                    if rec["alerts"]:
                        stop_reason = f"platform_alert:{case}:{rec['alerts']}"
                        break
            if stop_reason is None:
                _check_ledger_prefix(ledger_path, libero_results)
        except BaseException as exc:
            if stop_reason is None:
                stop_reason = f"exception:{type(exc).__name__}:{exc}"
            raise
        finally:
            progress = _progress(folder, lock["execution_order"], libero_results + platform_results,
                                 started_unterminated)
            try:
                ledger_state = verify_ledger_integrity(ledger_path) if ledger_path.is_file() else None
            except (ValueError, OSError) as exc:
                ledger_state = {"healthy": False, "error": type(exc).__name__}
                stop_reason = stop_reason or "unreadable_ledger"
            if ledger_state is not None and not ledger_state["healthy"]:
                stop_reason = stop_reason or "unresolved_ledger"
            models = [r for r in libero_results if r["arm"] == "model"]
            pair_rows = _pairs(folder, libero_results) if libero_results else []

            def _tally(g: str, axis: str | None = None) -> list[int]:
                pool = [r for r in models if r["condition"] == g and (not axis or r["axes"] == [axis])]
                return [sum(r["strict"] for r in pool), len(pool)]

            strata = {g: _tally(g) for g in ("Original", "Single", "Combination")}
            single = {a: _tally("Single", a) for a in ("Position", "Object", "Semantic", "Task", "Environment")}
            plat_ok = sum(r["passed"] and not r["alerts"] for r in platform_results)
            alerts = [r["case"] for r in libero_results + platform_results if r["alerts"]]
            passed_all = (
                stop_reason is None
                and not progress["started_unterminated"]
                and len(libero_results) == 120
                and len(models) == 100
                and len(pair_rows) == 20
                and all(p["outcome"] != "unknown" for p in pair_rows)
                and len(platform_results) == 10
                and plat_ok == 10
                and not alerts
                and consumed_attempts <= PANEL_ATTEMPTS_MAX
                and all(n == 8 and w >= 7 for w, n in single.values())
                and strata["Original"][1] == 40
                and strata["Original"][0] >= 38
                and strata["Single"][1] == 40
                and strata["Single"][0] >= 36
                and strata["Combination"][1] == 20
                and strata["Combination"][0] >= 18
            )
            summary_path = folder / "panel_130_summary.json"
            prior_stop_reasons: list[str] = []
            if summary_path.is_file():
                try:
                    prev_summary = read(summary_path)
                except (ValueError, OSError):
                    prev_summary = {}
                prev_prior = prev_summary.get("prior_stop_reasons")
                if isinstance(prev_prior, list):
                    prior_stop_reasons.extend(str(s) for s in prev_prior if s)
                prev_reason = prev_summary.get("stop_reason")
                if isinstance(prev_reason, str) and prev_reason:
                    archive_path = folder / f"panel_130_summary.{time.time_ns()}.json"
                    atomic_json(archive_path, prev_summary)
                    if prev_reason not in prior_stop_reasons:
                        prior_stop_reasons.append(prev_reason)
            summary = {
                "snapshot_sha256": snap,
                "host_sha256": admitted["host_sha256"],
                "stop_reason": stop_reason,
                **({"prior_stop_reasons": prior_stop_reasons} if prior_stop_reasons else {}),
                "passed_all_thresholds": passed_all,
                "executed_libero": len(libero_results),
                **progress,
                "executed_platforms": len(platform_results),
                "groups": strata,
                "single_axes": single,
                "paired_outcomes": dict(Counter(p["outcome"] for p in pair_rows)),
                "platforms_passed": plat_ok,
                "total_model_attempts": ledger_state.get("started") if ledger_state is not None else consumed_attempts,
                "verified_model_attempts": consumed_attempts,
                "alerts": alerts,
                "pairs": pair_rows,
                "ledger_integrity": ledger_state,
                "libero_rows": libero_results,
                "platform_rows": platform_results,
            }
            atomic_json(summary_path, summary)
        return summary


def prepare_preflight(
    folder: Path,
    lock_path: Path,
    exposure_path: Path,
    *,
    decision_dir: Path | None = None,
    dev_drill: bool = False,
) -> dict:
    """Run unified 5-initial preflight, geometry retry, position check, dedup, and admission.

    Refuses to touch reserved 84000000-84099999 seeds unless `decision_dir` passes
    `verify_dual_release()` (`READY_FOR_130` from both main and a fresh independent reviewer).
    """
    lock = read(lock_path)
    exposure = read(exposure_path)
    history = read(LEGACY_HISTORY_PATH)
    legacy_excluded = set(history.get("excluded_seeds", ()))
    if dev_drill:
        if decision_dir is not None:
            raise ValueError("dev_drill does not accept dual release decision_dir")
        if lock.get("schema_version") != "r12-dev-drill-lock-v1":
            raise ValueError("dev_drill requires its own development registration")
        if len(lock["rows"]) > 10:
            raise ValueError("dev_drill restricted to <=10 rows")
        dev_seeds = [r["seed"] for r in lock["rows"]]
        dev_seeds += [s for seeds in lock.get("geometry_retries", {}).values() for s in seeds]
        if (not lock["rows"] or any(type(s) is not int for s in dev_seeds)
                or len(set(dev_seeds)) != len(dev_seeds)):
            raise ValueError("invalid development seed inventory")
        for r in lock["rows"]:
            if (type(r["seed"]) is not int or not lock["seed_range"][0] <= r["seed"] <= lock["seed_range"][1]
                    or 84000000 <= r["seed"] <= 84099999):
                raise ValueError("dev_drill must NEVER reset reserved 84000000-84099999 seeds")
            for s in lock.get("geometry_retries", {}).get(r["key"], ()):
                if 84000000 <= s <= 84099999:
                    raise ValueError("dev_drill retry envelope touches reserved 84000000-84099999 seeds")
        mobile_poses = (lock.get("platforms") or {}).get("mobile", {}).get("poses", ())
        for pose in mobile_poses:
            m_seed = pose.get("seed") if isinstance(pose, dict) else None
            if type(m_seed) is not int or 84000000 <= m_seed <= 84099999:
                raise ValueError("dev_drill mobile seed must NEVER touch reserved 84000000-84099999 seeds")
        if not exposure.get("records") or any(s in legacy_excluded or query_exposure(exposure, seed=s) for s in dev_seeds):
            raise ValueError("missing exposure index or previously registered development seed")
    else:
        if decision_dir is None:
            raise ValueError("non-dev preflight requires dual READY_FOR_130 decision_dir")
        main, independent, _, _ = verify_dual_release(
            decision_dir,
            folder / "code",
            lock_path=lock_path,
            expected_ledger=Path(lock["ledger"]),
        )
        payload = _require_authorization(
            lock,
            main,
            independent,
            run=False,
            lock_path=lock_path,
            folder=folder,
            decision_dir=decision_dir,
        )
        _verify_panel_binding(payload, folder, run=False)
        verify_frozen_sources(folder / "code")
        if (folder.resolve().parent != BASE or folder.is_symlink() or Path(lock["ledger"]).exists()
                or Path(lock["ledger"]) != DEFAULT_LEDGER_PATH or DEFAULT_LEDGER_PATH.is_symlink()):
            raise ValueError("preflight requires a new panel and unused ledger")
        if lock.get("exposure_sha256") != _sha256_file(exposure_path):
            raise ValueError("exposure index differs from registration")
        latest = build_exposure_index(BASE, extra_locks=PRIOR_LOCKS)
        if (not exposure.get("records") or exposure.get("skipped_dirs")
                or not check_directory_coverage(BASE, latest, extra_locks=PRIOR_LOCKS)["complete"]):
            raise ValueError("incomplete preflight exposure index")
        # Supplementary locks may include probes without a batch directory.
        # The live scan supplies all new coordinate roots as well.
        exposure = panel_exposure(lock, {**latest, "records": latest["records"] + exposure["records"]})
        validate_r12_lock(
            lock,
            exposure,
            legacy_excluded_seeds=legacy_excluded,
            expected_ledger_path=DEFAULT_LEDGER_PATH,
        )
        agy_quota_check(phase="reserve", cache_path=Path(lock["ledger"]).with_name("quota-status.json"))

    if compute_snapshot_digest(folder / "code") != lock["snapshot"]:
        raise ValueError("preflight candidate does not match registered snapshot")
    with (folder / ".host.lock").open("a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if any(p.name not in ("code", ".host.lock") for p in folder.iterdir()):
            raise ValueError("non-empty panel directory; refusing to re-prepare")
        plan = compile_rows(folder, lock, tag="devdrill" if dev_drill else "r12")
        if dev_drill:
            plan.update(planner="v5", model_limit=0, max_model_attempts=0)
            for row in plan["rows"]:
                row.update(planner="v5")
        atomic_json(folder / "design.json", plan)
        checked = check_group(folder, plan, persist=True)
        atomic_json(folder / "preflight.json", checked)
        exp_with_excl = {**exposure, "excluded_seeds": sorted(legacy_excluded)}
        journal = retry_geometry(folder, lock, plan, checked, exp_with_excl)
        validate_groups(folder, plan, checked, allow_dev_drill=dev_drill)
        verify_seed_derivation(lock, plan, journal)
        has_pos = any(r["arm"] == "model" and "Position" in r["axes"] for r in plan["rows"])
        if has_pos:
            pos_evidence = position_check(folder, lock, plan)
        else:
            pos_evidence = []
            atomic_json(
                folder / "positions.json",
                {"method": "5-initial_neutral_pair_whole_sampled_qpos_diff", "count": 0, "rows": []},
            )
        dedup = check_layout_dedup(
            exposure,
            folder,
            history,
            expected_count=len([r for r in plan["rows"] if r["arm"] == "model"]),
            tol=1e-6,
            exclude_batch=False,
        )
        if dedup["collisions"]:
            raise ValueError(f"dedup collisions during preflight: {dedup['collisions'][:3]}")
        effective_seeds = [r["episode"]["seed"] for r in plan["rows"] if r["arm"] == "model"]
        hits = sorted(set(effective_seeds) & legacy_excluded)
        excl_report = {"legacy_excluded_count": len(legacy_excluded), "checked_seeds": len(effective_seeds), "hits": hits}
        atomic_json(folder / "dedup.json", dedup)
        atomic_json(folder / "exclusions.json", excl_report)
        if hits:
            raise ValueError(f"effective seeds collide with legacy exclusions: {hits[:5]}")
        atomic_json(folder / "plan.json", plan)
        journal_path = folder / "invalid_resets.json"
        if not dev_drill:
            _check_inventory(lock, plan, checked)
        initial_files = {rel: _sha256_file(folder / rel) for rel in sorted(_initial_files(plan))}
        admitted = {
            "dev_drill": dev_drill,
            "snapshot": lock["snapshot"],
            "host_sha256": host_manifest_digest(),
            "plan": _sha256_file(folder / "plan.json"),
            "lock": _sha256_file(lock_path),
            "declarations": _sha256_file(folder / "dev-declarations.json"),
            "positions": _sha256_file(folder / "positions.json"),
            "dedup": _sha256_file(folder / "dedup.json"),
            "exclusions": _sha256_file(folder / "exclusions.json"),
            "preflight": _sha256_file(folder / "preflight.json"),
            "initial_files": initial_files,
            "invalid_resets_sha256": _sha256_file(journal_path) if journal_path.is_file() else None,
            "geometry_retries_used": len(journal),
            "position_vectors_verified": len(pos_evidence),
        }
        if decision_dir is not None:
            admitted["main_decision"] = _sha256_file(decision_dir / "main_decision.json")
            admitted["independent_decision"] = _sha256_file(decision_dir / "independent_decision.json")
            admitted["exposure_sha256"] = lock["exposure_sha256"]
        atomic_json(folder / "admitted.json", admitted)
        return admitted


def run_dev_dedup_check(data: dict, folder: Path, *, expected_count: int | None = None, exclude_batch: bool = False) -> dict:
    history = read(LEGACY_HISTORY_PATH)
    return check_layout_dedup(
        data,
        folder,
        history,
        expected_count=expected_count,
        tol=1e-6,
        exclude_batch=exclude_batch,
    )


def main() -> None:
    # Deliberately refuse accidental launch without explicit dual release and paths.
    if len(sys.argv) == 6 and sys.argv[1] == "prepare":
        res = prepare_preflight(Path(sys.argv[2]), Path(sys.argv[4]), Path(sys.argv[5]),
                                decision_dir=Path(sys.argv[3]))
        print(json.dumps(res, indent=2))
        return
    if len(sys.argv) == 5 and sys.argv[1] == "drill-dev":
        res = prepare_preflight(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), dev_drill=True)
        print(json.dumps(res, indent=2))
        return
    if len(sys.argv) != 5 or sys.argv[1] != "run":
        raise SystemExit(
            "usage: vericap_r12_host.py (prepare <panel_dir> <decision_dir> <lock_path> <exposure_path> | "
            "run <panel_dir> <decision_dir> <lock_path> | "
            "drill-dev <dev_dir> <dev_lock_path> <exposure_path>)"
        )
    res = run_panel(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]))
    print(json.dumps({k: v for k, v in res.items() if k not in ("libero_rows", "platform_rows", "pairs")}, indent=2))


if __name__ == "__main__":
    main()
