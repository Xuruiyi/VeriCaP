"""Account only for acknowledged controls after an interrupted native trial."""

from __future__ import annotations

import json
import time

import numpy as np
from vericap_aspire_worker import (
    Episode,
    initial_state,
    matching_layout,
    native_environment,
    new_adapter,
    seed_reset,
)
from vericap_libero40_batch import verify
from vericap_libero40_trial import CAMERA_NAMES, lines, read
from vericap_video_audit import count_frames

from cap_harness.artifacts import atomic_json
from cap_harness.validation.common_replay import (
    STATE_TOLERANCE,
    _state_error,
    capture_replay_state,
    common_declaration,
)
from cap_harness.validation.evaluators.common_physics import PhysicsSamples, score_protection


def replay_prefix(root, index, slot):
    start, cpu = time.monotonic(), time.process_time()
    folder = root / f"{index:02d}" / f"{slot:04d}"
    verify(root)
    if not folder.is_dir() or (folder / "native.json").exists() or (folder / "row.json").exists():
        raise ValueError("only an interrupted native log may have a prefix audit")
    report_path = folder / "interruption.json"
    if report_path.exists():
        print(json.dumps(read(report_path)))
        return
    plan = read(root / "plan.json")
    task = next(t for t in plan["tasks"] if t["index"] == index)
    entry = next(s for s in task["slots"] if s["slot"] == slot)
    ep = Episode(**entry["episode"])
    request = read(folder / "request.json")
    if request["episode"] != ep.identity():
        raise ValueError("unregistered interrupted episode")
    native = lines(folder / "native.jsonl")
    issued = lines(folder / "issued.jsonl")
    if not native and not issued:
        result = dict(
            index=index,
            slot=slot,
            seed=ep.seed,
            scope=ep.scope,
            passed=False,
            independent=None,
            status="interrupted",
            program="reset_interrupted",
            steps=0,
            replay_steps=0,
            scoring_steps=0,
            issued=0,
            unacknowledged=0,
            reset_ticks=0,
            prefix_max_error=None,
            videos={},
            lost={},
            native_s=None,
            replay_s=0,
            replay_cpu_s=0,
            error="terminated before a reset receipt; no observed frame or control",
        )
        atomic_json(report_path, result)
        print(json.dumps(result))
        return
    header, *ticks = native
    if not 0 <= len(issued) - len(ticks) <= 1 or len(issued) > ep.max_steps:
        raise ValueError("the interrupted command sequence is not a single prefix")
    for n, (command, tick) in enumerate(zip(issued[: len(ticks)], ticks, strict=True), 1):
        if (
            command["action"] != tick["action"]
            or command["before_timestep"] + 1 != tick["internal_timestep"]
            or tick["internal_timestep"] != n + header["internal_timestep"]
        ):
            raise ValueError(f"missing control evidence at {n}")
    videos = {}
    for name in CAMERA_NAMES:
        file = folder / f"{name}.mp4"
        videos[name] = {"frames": count_frames(file), "bytes": file.stat().st_size, "fps": 20}
    if any(v["frames"] != len(ticks) + 1 for v in videos.values()):
        raise ValueError("missing acknowledged video frames")
    declaration = common_declaration(ep.scope)
    adapter = new_adapter(ep, replaying=True)
    try:
        seed_reset(ep.seed)
        adapter.reset((ep.suite, ep.task_id), ep.seed)
        initial = initial_state(adapter, ep)
        if initial["controller"] != header["controller"] or not matching_layout(
            initial, header, tolerance=0.0
        ):
            raise ValueError("prefix initial layout or controller mismatch")
        physics = PhysicsSamples(native_environment(adapter), declaration)
        trace = [physics.protection()]
        stages = [physics.protection_stages(trace[0])]
        errors = []
        for n, tick in enumerate(ticks, 1):
            adapter.native_env.step(np.asarray(issued[n - 1]["action"], float))
            err = _state_error(
                capture_replay_state(adapter, include_layout=False), tick, f"step {n}"
            )
            if (
                max(err.values()) > STATE_TOLERANCE
                or bool(adapter.check_success()) is not tick["goal"]
            ):
                raise ValueError(f"prefix diverged at {n}")
            errors.append(max(err.values()))
            trace.append(physics.protection())
            stages.append(physics.protection_stages(trace[-1]))
        protection = score_protection(trace, declaration["protect"], len(ticks), stages=stages)
        atomic_json(
            folder / "prefix.json",
            dict(trace=trace, stages=stages, protection=protection, errors=errors),
        )
    finally:
        adapter.close()
    result = dict(
        index=index,
        slot=slot,
        seed=ep.seed,
        scope=ep.scope,
        passed=False,
        independent=None,
        status="interrupted",
        program="interrupted",
        steps=len(ticks),
        replay_steps=len(ticks),
        scoring_steps=0,
        issued=len(issued),
        unacknowledged=len(issued) - len(ticks),
        reset_ticks=ep.reset_ticks * 2,
        prefix_max_error=max(errors, default=0.0),
        videos=videos,
        lost={
            name: v["first_lost"] for name, v in protection.items() if v["first_lost"] is not None
        },
        native_s=(folder / "issued.jsonl").stat().st_mtime - request["started"],
        replay_s=time.monotonic() - start,
        replay_cpu_s=time.process_time() - cpu,
        error="native process terminated before a terminal receipt; unacknowledged suffix not replayed",
    )
    atomic_json(report_path, result)
    print(json.dumps(result))
