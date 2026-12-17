"""Native recorder and independent same-engine physics evaluator.

Each worker runs a single role for its entire lifetime. The child program is
started by exec and receives no adapter, seed, environment state or reward.
"""

from __future__ import annotations

from contextlib import ExitStack
import json
from multiprocessing import Pipe
import os
from pathlib import Path
import subprocess
import sys
import time

import imageio.v2 as imageio
import numpy as np
from PIL import Image
from vericap_aspire_worker import (
    initial_state,
    journal_adapter,
    matching_layout,
    native_environment,
    new_adapter,
    seed_reset,
)
from vericap_libero40_layouts import reserve
from vericap_video_audit import count_frames

from cap_harness.artifacts import atomic_json
from cap_harness.contracts import ArmCommand, RobotAction
from cap_harness.libero.adapter import CAMERA_NAMES, LiberoAdapter
from cap_harness.validation.common_replay import common_declaration, score_native_replay

HERE = Path(__file__).resolve().parent
BASE = Path("validation-artifacts/libero40").resolve()


def read(file):
    return json.loads(file.read_text())


def lines(file):
    with file.open() as stream:
        return [json.loads(line) for line in stream]


def _plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def log(stream, row):
    stream.write(json.dumps(row, default=_plain, allow_nan=False, separators=(",", ":")) + "\n")
    stream.flush()


def public_state(robot):
    return (
        robot.joint_positions["primary"],
        robot.joint_velocities["primary"],
        robot.end_effector_poses["primary"].as_matrix(),
        robot.gripper_positions["primary"],
    )


def _writers(folder, stack):
    writers = {}
    for camera in CAMERA_NAMES:
        path = folder / (camera + ".mp4")
        writer = imageio.get_writer(
            path,
            fps=20,
            codec="libx264",
            macro_block_size=None,
            output_params=["-threads", "2", "-preset", "veryfast"],
        )
        stack.callback(writer.close)
        writers[camera] = writer
    return writers


def _frame(adapter, writers):
    # The adapter's RGB contract is the vertical flip of the two native images.
    # Deferred depth conversion has no effect on the video or policy observations.
    for name, writer in writers.items():
        rgb = adapter._raw_observation[name + "_image"]
        writer.append_data(np.ascontiguousarray(rgb[::-1]))


def _policy(adapter, obs, index, ep, folder, writers, events):
    parent, child = Pipe()
    # No layout keys, filenames, experiment labels or private state on the wire.
    environment = {
        key: os.environ[key]
        for key in (
            "PYTHONPATH",
            "PATH",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OMP_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "PYTHONDONTWRITEBYTECODE",
        )
        if key in os.environ
    }
    proc = subprocess.Popen(
        [
            sys.executable,
            "-u",
            "-B",
            str(HERE / "vericap_libero40_policy.py"),
            str(child.fileno()),
            str(index),
        ],
        pass_fds=(child.fileno(),),
        env=environment,
        stdin=subprocess.DEVNULL,
    )
    child.close()
    observations = set()
    try:
        parent.send(public_state(obs.robot_state))
        while True:
            command, *args = parent.recv()
            step = adapter.consumed_steps
            if command == "step":
                target, grip = args
                if step >= ep.max_steps or grip not in (0.0, 1.0):
                    raise ValueError("invalid control request")
                action = RobotAction(
                    {"primary": ArmCommand("joint_position", target, grip, "libero")}
                )
                result = adapter.control_step(action)
                if not result.ok or result.terminated or result.truncated:
                    raise RuntimeError(f"step interrupted at {step}: {result.error}")
                _frame(adapter, writers)
                parent.send(public_state(result.robot_state))
            elif command == "observe":
                (name,) = args
                if name not in CAMERA_NAMES:
                    raise ValueError("unknown camera")
                camera = adapter.get_observation().cameras[name]
                T = camera.camera_pose.as_matrix()
                if (step, name) not in observations:
                    observations.add((step, name))
                    path = folder / "views"
                    path.mkdir(exist_ok=True)
                    base = path / f"{step:04d}-{name}"
                    Image.fromarray(camera.rgb).save(base.with_suffix(".png"), compress_level=1)
                    np.savez_compressed(
                        base.with_suffix(".npz"), depth=camera.depth_m, K=camera.intrinsics, T=T
                    )
                    log(events, dict(event="observe", step=step, camera=name))
                parent.send((camera.rgb, camera.depth_m, camera.intrinsics, T))
            elif command == "event":
                log(events, args[0])
            elif command == "end":
                status, error = args
                break
            else:
                raise ValueError("unrecognized policy message")
    finally:
        parent.close()
        proc.wait(timeout=30)
    if proc.returncode != 0:
        raise RuntimeError("policy process failed")
    return status, error, len(observations)


def native(folder, index, ep, stage):
    """Execute once. Existing native evidence is immutable, including failures."""
    start, cpu = time.monotonic(), time.process_time()
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    atomic_json(
        folder / "request.json",
        dict(
            index=index,
            episode=ep.identity(),
            stage=stage,
            started=time.time(),
            pid=os.getpid(),
            gpu=os.environ["MUJOCO_EGL_DEVICE_ID"],
        ),
    )
    reference = BASE / "scenes" / f"{index:02d}" / "private.json"
    expected = read(reference) if ep.seed == 20400000 + index * 10000 else None
    with ExitStack() as stack:
        ticks = stack.enter_context((folder / "native.jsonl").open("x"))
        issued = stack.enter_context((folder / "issued.jsonl").open("x"))
        events = stack.enter_context((folder / "events.jsonl").open("x"))
        adapter_type = journal_adapter(
            LiberoAdapter, ep, lambda row: log(ticks, row), lambda row: log(issued, row), expected
        )
        adapter = adapter_type(
            camera_width=ep.width,
            camera_height=ep.height,
            init_mode=ep.init_mode,
            continue_on_success=True,
        )
        stack.callback(adapter.close)
        obs = adapter.reset((ep.suite, ep.task_id), ep.seed)
        header = initial_state(adapter, ep)
        reserve(header, folder, ep, index, stage)
        if (
            header["internal_timestep"] != ep.reset_ticks
            or header["selected_init_state_index"] is not None
        ):
            raise ValueError("unexpected reset mode")
        # Record private bindings only in evaluator artifacts for offline diagnosis.
        host = native_environment(adapter)
        model = host.sim.model
        joints = {str(name): model.get_joint_qpos_addr(name) for name in model.joint_names}
        atomic_json(
            folder / "bindings.json",
            dict(
                joints=json.loads(json.dumps(joints, default=_plain)),
                robot_base=host.sim.data.get_body_xpos("robot0_base").tolist(),
                geoms=list(model.geom_names),
                bodies=list(model.body_names),
            ),
        )
        writers = _writers(folder, stack)
        _frame(adapter, writers)
        reset_s = time.monotonic() - start
        program, error, observed = _policy(adapter, obs, index, ep, folder, writers, events)
        steps = adapter.consumed_steps
    meta = dict(
        program=program,
        error=error,
        steps=steps,
        views=observed,
        reset_s=reset_s,
        wall_s=time.monotonic() - start,
        cpu_s=time.process_time() - cpu,
        finished=time.time(),
    )
    atomic_json(folder / "native.json", meta)
    return meta


def replay(folder, index, ep, stage):
    start, cpu = time.monotonic(), time.process_time()
    folder = Path(folder)
    if (folder / "score.json").exists():
        raise FileExistsError("existing independent verdict")
    request = read(folder / "request.json")
    if (request["episode"], request["index"], request["stage"]) != (ep.identity(), index, stage):
        raise ValueError("request differs from the registered episode")
    meta = read(folder / "native.json")
    header, *ticks = lines(folder / "native.jsonl")
    issued = lines(folder / "issued.jsonl")
    if not (len(ticks) == len(issued) == meta["steps"] <= ep.max_steps):
        raise ValueError("native log count mismatch")
    for step, (command, tick) in enumerate(zip(issued, ticks, strict=True), 1):
        if (
            command["action"] != tick["action"]
            or command["before_timestep"] + 1 != tick["internal_timestep"]
            or tick["internal_timestep"] != header["internal_timestep"] + step
        ):
            raise ValueError(f"native log discontinuity at {step}")
    declaration = common_declaration(ep.scope)
    adapter = new_adapter(ep, replaying=True)
    try:
        seed_reset(ep.seed)
        adapter.reset((ep.suite, ep.task_id), ep.seed)
        independent = initial_state(adapter, ep)
        if header["controller"] != independent["controller"] or not matching_layout(
            header, independent, tolerance=0.0
        ):
            raise ValueError("replay controller or initial state differs")
        first = next((n for n, tick in enumerate([header, *ticks]) if tick["goal"]), None)
        last = ticks[-1] if ticks else header
        score = score_native_replay(
            adapter,
            declaration,
            [command["action"] for command in issued],
            initial_state=header,
            stop_state=last,
            native_at_stop=last["goal"],
            native_first_step=first,
            program_status=meta["program"],
            expected_ticks=ticks,
        )
        score.update(
            reset_steps=independent["reset_ticks"],
            episode=ep.identity(),
            pid=os.getpid(),
            wall_s=time.monotonic() - start,
            cpu_s=time.process_time() - cpu,
        )
        atomic_json(folder / "score.json", score)
    finally:
        adapter.close()
    return summarize(folder)


def summarize(folder):
    folder = Path(folder)
    score, meta = read(folder / "score.json"), read(folder / "native.json")
    if (folder / "videos.json").exists():
        videos = read(folder / "videos.json")
    else:
        videos = {}
        for camera in CAMERA_NAMES:
            file = folder / f"{camera}.mp4"
            count = count_frames(file)
            if count != meta["steps"] + 1:
                raise ValueError(f"incomplete video: {file}")
            videos[camera] = dict(frames=count, bytes=file.stat().st_size, fps=20)
        atomic_json(folder / "videos.json", videos)
    lost = {
        key: entry["first_lost"]
        for key, entry in score.get("protection", {}).items()
        if entry["first_lost"] is not None
    }
    return dict(
        passed=score["independent_success"] is True and meta["program"] == "ok",
        lost=lost,
        independent=score["independent_success"],
        status=score["replay_status"],
        program=meta["program"],
        steps=meta["steps"],
        replay_steps=score["replay_steps"],
        scoring_steps=score["scoring_steps"],
        error=meta["error"] or score.get("issue"),
        wall_s=round(meta["wall_s"] + score["wall_s"], 3),
        video_bytes=sum(item["bytes"] for item in videos.values()),
    )


def interrupted_row(folder, stage):
    raw = read(folder / "interruption.json")
    issued = lines(folder / "issued.jsonl")
    returned = lines(folder / "native.jsonl")[1:]
    if (
        len(issued) != raw["issued"]
        or len(returned) != raw["steps"]
        or raw["steps"] != raw["replay_steps"]
        or raw["passed"] is not False
        or raw["independent"] is not None
        or raw["status"] != "interrupted"
    ):
        raise ValueError("inconsistent interrupted prefix")
    return dict(
        raw,
        stage=stage,
        path=str(folder.relative_to(BASE)),
        video_bytes=sum(v["bytes"] for v in raw["videos"].values()),
        wall_s=(raw["native_s"] or 0.0) + raw["replay_s"],
        cpu_s=raw["replay_cpu_s"],
        finished=(folder / "request.json").stat().st_mtime + (raw["native_s"] or 0.0),
        issue="技术中断，未形成终局",
        loss=" ".join(f"{name}@{tick}" for name, tick in raw["lost"].items()),
    )
