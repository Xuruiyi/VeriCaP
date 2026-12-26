"""One registered non-evaluation channel drill. No author programs control the robot."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace

import numpy as np
from PIL import Image
from vericap_aspire_worker import Episode, journal_adapter
from vericap_astra_subscription import (
    ACTOR,
    CHANNEL,
    TIMEOUT,
    SubscriptionAuthor,
    check_public_turn,
    ledger_state,
    verify_slot,
)
from vericap_author_quota import subscription_check
from vericap_libero40_trial import log
from vericap_program_pilot import development_lane, read
import vericap_r12_host as host

from cap_harness.contracts import ArmCommand, RobotAction
from cap_harness.libero.seeded_placement import SeededClearanceAdapter
from cap_harness.vericap.programs.author_ledger import verify_historical_immutability
from cap_harness.vericap.programs.relations import public_request
from cap_harness.vericap.programs.semantics import PROMPT_V5, RECOVERY_PROMPT_V5, verify_program

BUDGET = dict(model_attempts_max=3, timeout_s=TIMEOUT, current_image_per_request=1,
              hold_steps=1, online_opportunities=1)
STAGE = "5-channel-probe"
OPPORTUNITY = "development/0000"


def manifest():
    files = host.host_manifest_files() + [
        host.REPO / "scripts" / f"vericap_{name}.py" for name in (
            "astra_subscription", "codex_author", "aspire_author", "aspire_worker", "subscription_probe",
        )
    ]
    return {str(p.relative_to(host.REPO)): host._sha256_file(p) for p in files}


def verify_lock(path, exposure, panel):
    lock = host._read_strict_json(path)
    code = panel / "code"
    if (code != host.REPO or panel.parent != (Path.cwd() / "validation-artifacts/vericap-programs").resolve()
            or not panel.name.startswith("r15_channel_") or not 87150000 <= lock["seed"] < 87151000
            or lock["actor"] != ACTOR or lock["planner"] != "v5-astra" or lock["channel"] != CHANNEL
            or lock["stage"] != STAGE or lock["budget"] != BUDGET or lock["panel_dir"] != str(panel)
            or lock["ledger"] != str(panel / "subscription.jsonl")
            or host._sha256_file(exposure) != lock["exposure_sha256"]
            or host._sha256_json(manifest()) != lock["host_sha256"]
            or host.compute_snapshot_digest(code) != lock["snapshot"]
            or lock["cli_version"] != subprocess.check_output(["codex", "--version"], text=True).strip()):
        raise ValueError("probe registration changed")
    if not all(r["sha256_ok"] for r in verify_historical_immutability(Path.cwd())["ledgers"].values()):
        raise ValueError("sealed history changed")
    host.verify_frozen_sources(code)
    if not (path.is_relative_to(Path.cwd()) and exposure.is_relative_to(Path.cwd())):
        raise ValueError("registration must be in the experiment repository")
    index = read(exposure)
    if (not index.get("coverage", {}).get("complete") or index.get("skipped_dirs")
            or not index["records"] or type(lock["seed"]) is not int
            or any(r.get("seed") == lock["seed"] for r in index["records"])
            or lock["seed"] in read(host.LEGACY_HISTORY_PATH)["excluded_seeds"]):
        raise ValueError("incomplete inventory or previously registered probe")
    return lock


def execute(path, exposure, panel):
    lock = verify_lock(path, exposure, panel)
    reg = host._sha256_file(path)
    if {p.name for p in panel.iterdir()} != {"code"}:
        raise ValueError("existing opportunity, reconcile without dispatch")
    episode = Episode(2, lock["seed"], suite="libero_practice", max_steps=2200)
    row = dict(case="development", slot=0, episode=episode.identity(), planner="v5-astra")
    plan = dict(stage=STAGE, phase="dev", registration_sha256=reg, rows=[row],
                snapshot_sha256=lock["snapshot"], ledger=lock["ledger"], author_settings=ACTOR,
                planner=lock["planner"], channel=CHANNEL, placement_version="seeded-clearance-v3",
                mujoco_version="3.4.0", budget=BUDGET)
    auth = dict(lock=lock, lock_path=path, folder=panel, probe=True, run=False, subscription=True,
                decision_dir=Path.cwd())
    host.verify_external_authorization(**auth, consume_nonce=False)
    capacity = subscription_check(phase="reserve")
    with development_lane(), ExitStack() as stack:
        issuance = host.verify_external_authorization(**auth)
        with (panel / "plan.json").open("x") as stream:
            json.dump(plan, stream, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        folder = panel / OPPORTUNITY
        folder.mkdir(parents=True)
        (folder / "views").mkdir()
        streams = {k: stack.enter_context((folder / f"{k}.jsonl").open("x"))
                   for k in ("events", "issued", "native", "author_attempts")}

        def save(key, event):
            log(streams[key], event)
            os.fsync(streams[key].fileno())

        def authorize(phase):
            if (host.compute_snapshot_digest(panel / "code") != lock["snapshot"]
                    or path.read_bytes() != registration_bytes or host._sha256_file(path) != reg
                    or read(panel / "plan.json") != plan or host._sha256_json(manifest()) != lock["host_sha256"]
                    or host.verify_external_authorization(**auth, consume_nonce=False) != issuance):
                raise ValueError(f"probe binding changed at {phase}")

        registration_bytes = path.read_bytes()
        adapter_type = journal_adapter(SeededClearanceAdapter, episode,
                                       lambda r: save("native", r), lambda r: save("issued", r), None)
        adapter = adapter_type(camera_width=episode.width, camera_height=episode.height,
                               init_mode=episode.init_mode, continue_on_success=True)
        stack.callback(adapter.close)
        obs = adapter.reset((episode.suite, episode.task_id), episode.seed)
        instruction = obs.task_context.language
        backend = SubscriptionAuthor(ledger=lock["ledger"], opportunity=OPPORTUNITY, registration=reg,
                                     max_requests=BUDGET["model_attempts_max"], authorize=authorize)
        identity = dict(ledger=lock["ledger"], registration=reg, opportunity=OPPORTUNITY)
        req = dict(subscription=identity, instruction=instruction, episode=episode.identity(),
                   author_settings=ACTOR, planner="v5-astra", quota=capacity)
        with (folder / "request.json").open("x") as file:
            json.dump(req, file)
        attempts, proposals, accepted = [], [], []

        def attempt(record):
            entry = dict(event="author_attempt", step=adapter.consumed_steps, **record)
            save("events", entry)
            save("author_attempts", entry)
            attempts.append(entry)

        backend.attempt_callback = attempt
        for turn in range(3):
            if turn == 2:
                # Registered hold only. It is not a solution, recovery success or task score.
                q = obs.robot_state.joint_positions["primary"]
                result = adapter.control_step(RobotAction({"primary": ArmCommand("joint_position", q, 1.0, "libero")}))
                if not result.ok or result.terminated or result.truncated or adapter.consumed_steps != 1:
                    raise ValueError("probe hold failed")
            step = adapter.consumed_steps
            camera = adapter.get_observation().cameras["agentview"]
            valid = int(np.count_nonzero(np.isfinite(camera.depth_m) & (camera.depth_m > 0)))
            if not valid:
                raise ValueError("missing current public frame")
            view = folder / f"views/{step:04d}-agentview.png"
            if view.exists():
                with Image.open(view) as image:
                    if not np.array_equal(camera.rgb, np.asarray(image)):
                        raise ValueError("public view changed without control")
            else:
                Image.fromarray(camera.rgb).save(view)
            save("events", dict(event="public_frame", camera="agentview", step=step,
                                depth_pixels=valid, masked=False))
            bot = SimpleNamespace(steps=step, limit=episode.max_steps)
            reason = ("", "Recheck the requested roles and rewrite the program.",
                      "Perception uncertain after a hold. Rescan before continuing.")[turn]
            packet = public_request(instruction, bot, turn, {}, reason,
                                    RECOVERY_PROMPT_V5 if turn == 2 else PROMPT_V5)
            if turn:
                packet.update(failure_category="perception" if turn == 2 else "semantic",
                              alternatives=[], failure_evidence={})
            check_public_turn(packet, instruction=instruction, step=step, limit=bot.limit, expected_turn=turn)
            code, meta = backend(packet, camera.rgb)
            proposal = dict(event="proposal", step=step, **packet, code=code, author_meta=meta)
            proposals.append(proposal)
            save("events", proposal)
            verify_slot(folder, req, plan, attempts, proposals, bot.limit)
            accepted.append(bool(verify_program(code, instruction, is_recovery=turn == 2).ok_to_execute))
            save("events", dict(event="verification", step=step, accepted=accepted[-1]))
        history, pending = ledger_state(backend.ledger)
        if pending or len(history) != 3:
            raise ValueError("incomplete drill")
        report = dict(registered=3, submitted=len(history), program_accepted=accepted, hold_steps=1,
                      requests=[v[-1]["attempt_id"] for v in history.values()],
                      usage=[v[-1]["usage"] for v in history.values()],
                      observed_at=datetime.now(timezone.utc).isoformat(), verified=True)
        with (panel / "probe.json").open("x") as stream:
            json.dump(report, stream, indent=2)
        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("check", "execute"))
    parser.add_argument("lock", type=Path)
    parser.add_argument("exposure", type=Path)
    parser.add_argument("panel", type=Path)
    opts = parser.parse_args()
    args = opts.lock.resolve(), opts.exposure.resolve(), opts.panel.resolve()
    if opts.operation == "check":
        print(verify_lock(*args)["stage"])
    else:
        print(json.dumps(execute(*args)))
