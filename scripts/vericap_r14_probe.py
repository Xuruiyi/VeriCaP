"""One anonymous development probe. The default preview never resets or sends."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
from vericap_aspire_worker import Episode
from vericap_author_quota import agy_quota_check
from vericap_program_pilot import BASE, CASES, development_lane, read
import vericap_r12_host as host
from vericap_stage5_preflight import reset_check

from cap_harness.artifacts import atomic_json
from cap_harness.vericap.programs.author_backend import (
    AgyCLIBackend,
    canonical_request_bytes,
    frame_png_bytes,
    sha256_bytes,
    validate_public_request_payload,
)
from cap_harness.vericap.programs.author_ledger import (
    STOPPED_R12_PROBE_LEDGER_REL,
    read_ledger_strict,
    validate_agy_receipt,
    verify_historical_immutability,
    verify_ledger_integrity,
)
from cap_harness.vericap.programs.author_settings import author_settings
from cap_harness.vericap.programs.capabilities import resolve_bot_capability
from cap_harness.vericap.programs.recovery_audit import _verify_agy_public_delivery
from cap_harness.vericap.programs.relations import public_request
from cap_harness.vericap.programs.semantics import PROMPT_V5, verify_program

LEDGER = BASE / ".agy-author/attempts-r13-probe.jsonl"
FOLDER = BASE / "r14_channel_probe"
BUDGET = dict(model_attempts_max=1, timeout_s=120, current_image_per_request=1)
ACTOR = author_settings("v5-agy")


def packet(instruction, rgb):
    req = public_request(instruction, SimpleNamespace(limit=2200, steps=0), 0, {}, "", PROMPT_V5,
                         capability=resolve_bot_capability(None))
    png = frame_png_bytes(rgb)
    validate_public_request_payload(req, png)
    return req, dict(request_sha256=sha256_bytes(canonical_request_bytes(req)), view_sha256=sha256_bytes(png))


def execute(lock_path: Path, exposure_path: Path, code: Path) -> dict:
    lock = read(lock_path)
    seed = lock["seed"]
    if (lock.get("stage") != "5-channel-probe" or lock.get("actor") != ACTOR
            or lock["budget"] != BUDGET or lock["ledger"] != str(LEDGER)
            or type(seed) is not int or not 85200000 <= seed <= 85200999
            or lock.get("exposure_sha256") != host._sha256_file(exposure_path)):
        raise ValueError("invalid probe registration")

    def authorize(phase):
        host.verify_external_authorization(
            lock, lock_path=lock_path, folder=FOLDER, run=False, probe=True, attempt_phase=phase
        )
        if LEDGER.exists() or LEDGER.is_symlink():
            raise ValueError("probe ledger already reserved")
        host.verify_frozen_sources(code)
        if host.host_manifest_digest() != lock["host_sha256"] or host.compute_snapshot_digest(code) != lock["snapshot"]:
            raise ValueError("probe version mismatch")
        if not all(v["sha256_ok"] for v in verify_historical_immutability(host.REPO)["ledgers"].values()):
            raise ValueError("sealed ledger mismatch")
        return agy_quota_check(phase=phase, extra_disk_paths=(BASE,))

    authorize("reserve")
    idx = read(exposure_path)
    live = host.build_exposure_index(BASE, extra_locks=host.PRIOR_LOCKS)
    if (not idx.get("records") or idx.get("skipped_dirs") or not host.check_directory_coverage(BASE, live)["complete"]
            or seed in read(host.LEGACY_HISTORY_PATH)["excluded_seeds"]
            or any(host.query_exposure(data, seed=seed) for data in (idx, live))):
        raise ValueError("incomplete exposure evidence or unavailable probe seed")
    FOLDER.mkdir()
    suite, task_id, index = CASES["double"]
    row = dict(case="development", slot=0, index=index, planner="v5-agy",
               episode=Episode(task_id, seed, suite=suite, max_steps=2200).identity())
    plan = dict(stage=lock["stage"], phase="dev", placement_version="seeded-clearance-v3", mujoco_version="3.4.0",
                snapshot_sha256=lock["snapshot"], ledger=str(LEDGER), rows=[row])
    atomic_json(FOLDER / "plan.json", plan)
    with development_lane():
        receipt = reset_check(FOLDER, plan, row)
    if receipt["valid"] is not True or receipt["valid_depth"] <= 0:
        raise ValueError("invalid public probe reset")
    with Image.open(FOLDER / "check/development/0000/initial.png") as image:
        rgb = np.asarray(image.convert("RGB"))
    request, expected = packet(receipt["instruction"], rgb)
    atomic_json(FOLDER / "public_request.json", request)
    (FOLDER / "views").mkdir()
    (FOLDER / "views/0000-agentview.png").write_bytes(frame_png_bytes(rgb))
    events = FOLDER / "events.jsonl"
    with events.open("x", encoding="utf-8") as f:
        f.write(json.dumps(dict(event="public_frame", step=0, camera="agentview", masked=False,
                                depth_pixels=receipt["valid_depth"])) + "\n")

    def record_attempt(record):
        with events.open("a", encoding="utf-8") as f:
            f.write(json.dumps(dict(event="author_attempt", step=0, **record)) + "\n")

    extra_ledgers = tuple(
        dict.fromkeys(
            (
                *host.historical_ledger_paths(),
                (host.REPO / STOPPED_R12_PROBE_LEDGER_REL).resolve(),
            )
        )
    )
    backend = AgyCLIBackend(**ACTOR, attempt_log_path=LEDGER, purpose="channel_probe",
                            attempt_callback=record_attempt,
                            max_attempts=1, timeout_s=120, extra_ledgers=extra_ledgers,
                            before_submission=lambda: authorize("submit"))
    reply = backend.generate(request, rgb)
    rows = read_ledger_strict(LEDGER)
    if [r["phase"] for r in rows] != ["queued", "started", "finished"] or not verify_ledger_integrity(LEDGER)["healthy"]:
        raise ValueError("invalid probe lifecycle")
    last = rows[-1]
    check = validate_agy_receipt(last, expected_attempt_id=reply.metadata["attempt_id"],
                                 expected_model_id=ACTOR["model"], expected_effort=ACTOR["effort"],
                                 expected_request_sha256=expected["request_sha256"],
                                 expected_view_sha256=expected["view_sha256"])
    delivered, meta = reply.as_solver_pair()
    proposal = dict(event="proposal", step=0, **request, code=delivered, author_meta=meta)
    _verify_agy_public_delivery(FOLDER, dict(last, step=0), proposal, LEDGER)
    program = verify_program(delivered, request["instruction"])
    evidence = {k: reply.metadata[k] for k in ("hook_allowed_calls", "hook_denied_calls", "accessed_files",
                                               "reported_model_labels", "reported_effort", "external_access_count")}
    result = dict(**expected, **evidence, attempt_id=last["attempt_id"], usage=last["usage"],
                  status=last["status"], receipt=check, program_accepted=program.ok_to_execute,
                  literal_normalization=meta.get("literal_normalization", False), delivery_verified=True,
                  passed=check["accepted"] and program.ok_to_execute)
    atomic_json(FOLDER / "probe_result.json", result)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--execute", type=Path, nargs=3, metavar=("LOCK", "EXPOSURE", "CODE"))
    args = cli.parse_args()
    if args.execute:
        result = execute(*args.execute)
        print(json.dumps(result, indent=2))
        return 0 if result["passed"] else 1
    req, digests = packet("put both the alphabet soup and the tomato sauce in the basket",
                          np.zeros((16, 16, 3), np.uint8))
    print(json.dumps(dict(mode="synthetic_preview", calls=0, actor=ACTOR, fields=sorted(req), **digests), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
