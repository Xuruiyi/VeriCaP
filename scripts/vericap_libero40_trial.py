"""Native recorder and independent same-engine physics evaluator.

Each worker runs a single role for its entire lifetime. The child program is
started by exec and receives no adapter, seed, environment state or reward.
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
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
import vericap_aspire_worker
from vericap_aspire_worker import (
    initial_state,
    journal_adapter,
    matching_layout,
    native_environment,
    new_adapter,
    seed_reset,
)
from vericap_evaluation_plan import SAVED_INDICES
from vericap_libero40_layouts import reserve
from vericap_video_audit import count_frames

from cap_harness.artifacts import atomic_json
from cap_harness.contracts import ArmCommand, RobotAction
from cap_harness.libero.adapter import CAMERA_NAMES, LiberoAdapter
from cap_harness.validation.common_replay import common_declaration, score_native_replay
from cap_harness.vericap.programs.author_settings import author_settings
from cap_harness.vericap.programs.recovery_audit import initial_state_digest

HERE = Path(vericap_aspire_worker.__file__).resolve().parent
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


class _ViewRecorder:
    """Compress at most two copied observations while the simulator advances."""

    def __init__(self):
        self.pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="view")
        self.pending = deque()

    @staticmethod
    def _write(base, rgb, depth, K, T):
        Image.fromarray(rgb).save(base.with_suffix(".png"), compress_level=1)
        np.savez_compressed(base.with_suffix(".npz"), depth=depth, K=K, T=T)

    def record(self, base, camera, T):
        if len(self.pending) == 2:
            self.pending.popleft().result()
        self.pending.append(self.pool.submit(
            self._write, base, camera.rgb.copy(), camera.depth_m.copy(), camera.intrinsics.copy(), T.copy()
        ))

    def check(self, *, flush=False):
        for job in self.pending:
            if flush or job.done():
                job.result()
        if flush:
            self.pending.clear()

    def close(self):
        self.pool.shutdown(wait=True)
        self.check(flush=True)


FAULT_FRAMES = {
    "short": 1, "occluded": 2, "sustained": 4, "release": 2,
    "entrance": 0, "entrance_blocked": 0, "release_missing": None,
    "opening_missing": None, "opening_short": 1, "persistent_depth": None,
    "push_stall_late": 0, "push_non_retreatable_post_contact": 0,
}


def _policy(adapter, obs, index, ep, folder, writers, events, *, planner=None, outage=0,
            author_options=None, control_limit=None, subscription=None):
    # Keep the registered reset horizon identical for paired layouts. Pass
    # the tighter control allowance to the policy AND enforce it on the host.
    limit = ep.max_steps if control_limit is None else control_limit
    if type(limit) is not int or not 0 < limit <= ep.max_steps:
        raise ValueError("invalid strategy control budget")
    fault = outage if isinstance(outage, str) else None
    if fault:
        outage = FAULT_FRAMES[fault]
    if fault in ("push_stall_late", "push_non_retreatable_post_contact") and (ep.init_mode != "seeded" or (planner or "").partition("+")[0] not in ("v5", "v5-agy-recovery")):
        raise ValueError("controlled interruption requires seeded rule development")
    if subscription is not None:
        from vericap_astra_subscription import (
            ACTOR,
            CHANNEL,
            AuthorAttemptError,
            check_public_turn,
            frame_png_bytes,
            sha256_bytes,
        )

        if planner != "v5-astra" or author_options != ACTOR:
            raise ValueError("invalid subscription planner")
        author_options = dict(ACTOR, channel=CHANNEL)
        public_view = None
        next_turn = 0
        awaiting_proposal = None

        def persist(record):
            event = dict(event="author_attempt", step=adapter.consumed_steps, **record)
            log(events, event)
            os.fsync(events.fileno())
            with (folder / "author_attempts.jsonl").open("a", encoding="utf-8") as stream:
                log(stream, event)
                os.fsync(stream.fileno())

        subscription.attempt_callback = persist
    parent, child = Pipe()
    if planner is None:
        entry = [str(HERE / "vericap_libero40_policy.py"), str(child.fileno()), str(index)]
    else:
        # Model settings are public. Do not send the split or the episode key.
        entry = [
            str(HERE / "vericap_program_policy.py"),
            str(child.fileno()),
            planner,
            obs.task_context.language,
            str(limit),
            json.dumps(author_options or {}),
        ]
    # No layout keys, filenames, experiment labels or private state on the wire.
    environment = {
        key: os.environ[key]
        for key in (
            "PYTHONPATH",
            "PATH",
            "HOME",
            "USER",
            "LANG",
            "LC_ALL",
            "HTTP_PROXY",
            "HTTPS_PROXY",
            "http_proxy",
            "https_proxy",
            "ALL_PROXY",
            "all_proxy",
            "NO_PROXY",
            "no_proxy",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OMP_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "PYTHONDONTWRITEBYTECODE",
            "VERICAP_EXCHANGE_DIR",
            "VERICAP_EXCHANGE_TIMEOUT_S",
            "VERICAP_GEMINI_MODEL",
            "VERICAP_AUTO_MODEL_EFFORT",
            "VERICAP_AGY_LEDGER",
            "VERICAP_AGY_QUOTA_CACHE",
            "VERICAP_AGY_MAX_ATTEMPTS",
            "VERICAP_HISTORICAL_LEDGERS",
            "VERICAP_ASTRA_MODEL",
            "VERICAP_ASTRA_BASE_URL",
            "GEMINI_API_KEY",
            "GOOGLE_API_KEY",
            "ASTRA_API_KEY",
            "OPENAI_API_KEY",
        )
        if key in os.environ
    }
    if subscription is not None:
        environment = {k: v for k, v in environment.items() if not k.startswith("VERICAP_")}
    if subscription is not None or (planner or "").partition("+")[0] in {"v5-codex", "v5-codex-recovery", "v5-agy", "v5-agy-recovery"}:
        for key in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "ASTRA_API_KEY", "OPENAI_API_KEY"):
            environment.pop(key, None)
    proc = subprocess.Popen(
        [
            sys.executable,
            "-u",
            "-B",
            *entry,
        ],
        pass_fds=(child.fileno(),),
        env=environment,
        stdin=subprocess.DEVNULL,
    )
    child.close()
    observations = set()
    masked = 0
    placed = released_again = False
    push_segments = None
    stall_at = None
    stalled = False
    robot = obs.robot_state
    recorder = _ViewRecorder()
    try:
        parent.send(public_state(obs.robot_state))
        while True:
            command, *args = parent.recv()
            step = adapter.consumed_steps
            if command == "step":
                recorder.check()
                if subscription is not None and (not next_turn or awaiting_proposal is not None):
                    raise ValueError("control before verified subscription delivery")
                target, grip = args
                if step >= limit or grip not in (0.0, 1.0):
                    raise ValueError("invalid control request")
                if stall_at is not None and step >= stall_at:
                    if not stalled:
                        log(events, dict(event="fault_trigger",kind=fault,step=step,mode="joint_hold"))
                        stalled = True
                    # A registered host interlock holds the public joint position
                    # until this leg ends. Journal the actual issued action.
                    target = robot.joint_positions["primary"]
                action = RobotAction(
                    {"primary": ArmCommand("joint_position", target, grip, "libero")}
                )
                result = adapter.control_step(action)
                if not result.ok or result.terminated or result.truncated:
                    raise RuntimeError(f"step interrupted at {step}: {result.error}")
                _frame(adapter, writers)
                robot = result.robot_state
                parent.send(public_state(robot))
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
                    recorder.record(base, camera, T)
                    log(events, dict(event="observe", step=step, camera=name))
                hidden = bool(
                    (placed or fault in ("opening_missing", "opening_short"))
                    and name == "agentview" and (outage is None or masked < outage)
                    and (fault not in ("release", "release_missing") or released_again)
                )
                if hidden:
                    if not masked and fault:
                        log(events,dict(event="fault_trigger",kind=fault,step=step,camera=name))
                    masked += 1
                    log(events, dict(event="controlled_outage", step=step, frame=masked))
                    public_depth = np.zeros_like(camera.depth_m)
                    if fault in ("occluded","sustained"):
                        public_depth[:3] = camera.depth_m[:3]
                    public_rgb = np.zeros_like(camera.rgb)
                else:
                    public_rgb, public_depth = camera.rgb, camera.depth_m
                if subscription is not None and name == "agentview":
                    public_view = None if hidden or not np.any(public_depth > 0) else (step, public_rgb.copy())
                if subscription is not None or fault or (planner or "").startswith(("v5-codex", "v5-agy")):
                    # An unchanged robot step can include a masked frame and a
                    # later valid reread. Preserve the actual order of delivery.
                    log(events, dict(event="public_frame", step=step, camera=name,
                                     masked=hidden, depth_pixels=int(np.count_nonzero(
                                         np.isfinite(public_depth) & (public_depth > 0)))))
                parent.send((public_rgb, public_depth, camera.intrinsics, T))
            elif command == "subscription" and subscription is not None:
                recorder.check(flush=True)
                request, digest = args
                check_public_turn(request, instruction=obs.task_context.language, step=step,
                                  limit=limit, expected_turn=next_turn,
                                  prefix=lines(folder / "events.jsonl") if not step and next_turn else ())
                if (public_view is None or public_view[0] != step or awaiting_proposal is not None
                        or digest != sha256_bytes(frame_png_bytes(public_view[1]))):
                    raise ValueError("missing current public image")
                try:
                    code, meta = subscription(request, public_view[1])
                except AuthorAttemptError as exc:
                    parent.send((False, {k: exc.attempt_record.get(k) for k in
                                         ("attempt_id", "delivery_uncertain", "timed_out", "submitted")}))
                    continue
                next_turn += 1
                awaiting_proposal = dict(event="proposal", step=step, **request, code=code, author_meta=meta)
                parent.send((True, (code, meta)))
            elif command == "clearance":
                # Independent simulated interlock, not contact ground truth.
                retreat_denied = fault == "push_non_retreatable_post_contact" and stalled
                denied = (placed and (fault == "entrance_blocked" or (fault == "entrance" and not masked))) or retreat_denied
                if denied and (not masked or retreat_denied):
                    masked += 1
                    log(
                        events,
                        dict(
                            event="fault_trigger",
                            kind="push_retreat_interlock" if retreat_denied else fault,
                            step=step,
                        ),
                    )
                log(events, dict(event="entry_interlock", step=step, clear=not denied))
                parent.send(not denied)
            elif command == "event":
                if subscription is not None:
                    if args[0]["event"] in {"author_attempt", "public_frame"}:
                        raise ValueError("policy cannot issue supervisor records")
                    if args[0]["event"] == "proposal":
                        if awaiting_proposal != args[0]:
                            raise ValueError("policy modified delivery")
                        awaiting_proposal = None
                log(events, args[0])
                if fault in ("push_stall_late", "push_non_retreatable_post_contact"):
                    if args[0]["event"] == "plate_corridor" and push_segments is None:
                        push_segments = len(args[0]["way"])
                    elif args[0]["event"] == "move" and push_segments is not None:
                        # One high approach, then all but the final push.
                        push_segments -= 1
                        if push_segments == 0:
                            stall_at = step + 180
                        elif push_segments < 0:
                            stall_at = None
                if placed and args[0]["event"]=="open":
                    released_again=True
                if args[0].get("event") == "author_attempt":
                    with (folder / "author_attempts.jsonl").open("a", encoding="utf-8") as att_stream:
                        log(att_stream, args[0])
                        if args[0].get("delivery_channel") in ("codex_cli", "agy_cli_auto"):
                            os.fsync(att_stream.fileno())
                if args[0]["event"] == "relation":
                    rel_key = str(args[0].get("key", ""))
                    fact = args[0].get("fact")
                    fact_ok = not isinstance(fact, dict) or fact.get("value") is True
                    if fact_ok and (
                        rel_key.startswith("place(")
                        or rel_key.startswith("place:")
                        or rel_key.startswith("turn_on(")
                        or rel_key.startswith("activate(")
                        or rel_key.startswith("open(")
                    ):
                        placed = True
            elif command == "end":
                status, error = args
                break
            else:
                raise ValueError("unrecognized policy message")
    finally:
        try:
            parent.close()
            proc.wait(timeout=30)
        finally:
            recorder.close()
    if proc.returncode != 0:
        raise RuntimeError("policy process failed")
    return status, error, len(observations)


def reserve_reset(header, folder, ep, index, stage, layout_base, saved_index):
    """Saved slots are unique within a task. Development layouts use the original gate."""
    if (type(header["internal_timestep"]) is not int or header["internal_timestep"] != ep.reset_ticks
            or type(header["seed"]) is not int or header["seed"] != ep.seed):
        raise ValueError("unexpected reset timing or seed")
    selected = header["selected_init_state_index"]
    if ep.init_mode == "seeded":
        if selected is not None or saved_index is not None:
            raise ValueError("unexpected saved index in procedural reset")
        reserve(header, folder, ep, index, stage, base=layout_base)
        return
    if (
        ep.init_mode != "saved"
        or type(selected) is not int
        or type(saved_index) is not int
        or saved_index not in SAVED_INDICES
        or selected != saved_index
        or ep.seed != saved_index + 1
    ):
        raise ValueError("saved state does not match the registered index")
    if not ep.suite.isidentifier():
        raise ValueError("invalid suite name")
    # The same indices recur in different suites and tasks by construction.
    directory = layout_base / "saved" / ep.suite / str(ep.task_id)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / f"{saved_index}.json").open("x") as receipt:
        json.dump(
            {
                "episode": ep.identity(),
                "saved_index": selected,
                "folder": str(folder.relative_to(layout_base)),
            },
            receipt,
        )
        receipt.flush()
        os.fsync(receipt.fileno())
    fd = os.open(directory, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def native(
    folder,
    index,
    ep,
    stage,
    *,
    planner=None,
    layout_base=BASE,
    saved_index=None,
    outage=0,
    backend=LiberoAdapter,
    keyframes=False,
    identity_meta=None,
    subscription=None,
):
    """Execute once. Existing native evidence is immutable, including failures."""
    start, cpu = time.monotonic(), time.process_time()
    if keyframes and (ep.init_mode != "seeded" or stage != "dev"):
        raise ValueError("keyframes are development-only")
    folder = Path(folder)
    if ep.init_mode == "saved":
        if planner is None:
            raise ValueError("saved evaluation needs an instruction-driven policy")
        if type(saved_index) is not int or saved_index not in SAVED_INDICES or ep.seed != saved_index + 1:
            raise ValueError("saved state does not match the registered index")
        common_declaration(ep.scope)
    options = author_settings(
        planner or "", qualification=ep.init_mode == "saved" or stage in ("qualification", "evaluation")
    )
    folder.mkdir(parents=True, exist_ok=False)
    req_payload = dict(
        index=index,
        episode=ep.identity(),
        stage=stage,
        started=time.time(),
        pid=os.getpid(),
        gpu=os.environ["MUJOCO_EGL_DEVICE_ID"],
    )
    if planner is not None:
        req_payload["planner"] = planner
    if identity_meta:
        req_payload.update({k: v for k, v in identity_meta.items() if v is not None})
    if ep.init_mode == "saved":
        if (req_payload.get("episode") != ep.identity()
                or req_payload.get("saved_index", saved_index) != saved_index):
            raise ValueError("registered episode or saved index replaced")
        req_payload["saved_index"] = saved_index
    if subscription is not None:
        req_payload["subscription"] = dict(ledger=str(subscription.ledger), registration=subscription.registration,
                                           opportunity=subscription.opportunity)
    if options:
        if req_payload.get("author_settings", options) != options:
            raise ValueError("author settings differ from registration")
        req_payload["author_settings"] = options
    atomic_json(folder / "request.json", req_payload)
    reference = layout_base / "scenes" / f"{index:02d}" / "private.json"
    expected = read(reference) if ep.seed == 20400000 + index * 10000 else None
    with ExitStack() as stack:
        ticks = stack.enter_context((folder / "native.jsonl").open("x"))
        issued = stack.enter_context((folder / "issued.jsonl").open("x"))
        events = stack.enter_context((folder / "events.jsonl").open("x"))
        adapter_type = journal_adapter(
            backend, ep, lambda row: log(ticks, row), lambda row: log(issued, row), expected
        )
        adapter = adapter_type(
            camera_width=ep.width,
            camera_height=ep.height,
            init_mode=ep.init_mode,
            continue_on_success=True,
            defer_images=keyframes,
        )
        stack.callback(adapter.close)
        obs = adapter.reset((ep.suite, ep.task_id), ep.seed)
        header = initial_state(adapter, ep)
        if ep.init_mode == "saved" and (
            not req_payload.get("instruction") or req_payload["instruction"] != obs.task_context.language
        ):
            raise ValueError("saved instruction differs from the registered BDDL")
        if req_payload.get("expected_initial") and initial_state_digest(header) != req_payload["expected_initial"]:
            raise ValueError("initial state differs from independent scene check")
        reserve_reset(header, folder, ep, index, stage, layout_base, saved_index)
        # Record private bindings only in evaluator artifacts for offline diagnosis.
        host = native_environment(adapter)
        model = host.sim.model
        joints = {str(name): model.get_joint_qpos_addr(name) for name in model.joint_names}
        atomic_json(
            folder / "bindings.json",
            dict(
                joints=json.loads(json.dumps(joints, default=_plain)),
                free_objects=[
                    dict(instance=name.removesuffix("_joint0"), qpos_start=int(addr[0]))
                    for name, addr in joints.items()
                    if name and isinstance(addr, tuple) and addr[1] - addr[0] == 7
                ],
                robot_base=host.sim.data.get_body_xpos("robot0_base").tolist(),
                geoms=list(model.geom_names),
                bodies=list(model.body_names),
            ),
        )
        writers = {} if keyframes else _writers(folder, stack)
        _frame(adapter, writers)
        reset_s = time.monotonic() - start
        program, error, observed = _policy(
            adapter, obs, index, ep, folder, writers, events, planner=planner, outage=outage,
            author_options=options, control_limit=req_payload.get("prereg_budget_limit"), subscription=subscription,
        )
        steps = adapter.consumed_steps
    meta = dict(
        program=program,
        initial_state_sha256=initial_state_digest(header),
        error=error,
        steps=steps,
        views=observed,
        keyframes_only=keyframes,
        reset_s=reset_s,
        wall_s=time.monotonic() - start,
        cpu_s=time.process_time() - cpu,
        finished=time.time(),
    )
    if identity_meta and identity_meta.get("identity_version") == 3:
        from cap_harness.vericap.programs.recovery_audit import native_evidence_digest

        meta["evidence_sha256"] = native_evidence_digest(folder)
    atomic_json(folder / "native.json", meta)
    return meta


def replay(folder, index, ep, stage, *, backend=None, declaration_scope=None, identity_meta=None):
    start, cpu = time.monotonic(), time.process_time()
    folder = Path(folder)
    if (folder / "score.json").exists():
        raise FileExistsError("existing independent verdict")
    request = read(folder / "request.json")
    if (request["episode"], request["index"], request["stage"]) != (ep.identity(), index, stage):
        raise ValueError("request differs from the registered episode")
    if identity_meta:
        for k in (
            "batch",
            "case",
            "slot",
            "planner",
            "mujoco_version",
            "placement_version",
            "snapshot_sha256",
            "variant_id",
            "bddl_sha256",
            "declaration_scope",
            "variant_params_sha256",
            "instruction",
        ):
            if k in request and identity_meta.get(k) is not None and request[k] != identity_meta[k]:
                raise ValueError(f"request {k} differs from registered identity")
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
    budget_limit = ep.max_steps if request.get("prereg_budget_limit") is None else request["prereg_budget_limit"]
    if len(issued) > budget_limit:
        raise ValueError("registered control budget exceeded")
    declaration = common_declaration(declaration_scope or ep.scope)
    adapter = (
        new_adapter(ep, replaying=True)
        if backend is None
        else backend(
            camera_width=ep.width,
            camera_height=ep.height,
            horizon=ep.horizon,
            init_mode=ep.init_mode,
            continue_on_success=True,
            defer_images=True,
        )
    )
    try:
        seed_reset(ep.seed)
        adapter.reset((ep.suite, ep.task_id), ep.seed)
        independent = initial_state(adapter, ep)
        if ep.init_mode == "saved" and (
                type(header["selected_init_state_index"]) is not int
                or type(independent["selected_init_state_index"]) is not int
                or independent["selected_init_state_index"] not in SAVED_INDICES
                or independent["selected_init_state_index"] + 1 != ep.seed
                or type(independent["seed"]) is not int or independent["seed"] != ep.seed
                or independent["internal_timestep"] != ep.reset_ticks or independent["reset_ticks"] != ep.reset_ticks):
            raise ValueError("invalid replay saved row or reset timing")
        if header["selected_init_state_index"] != independent["selected_init_state_index"]:
            raise ValueError("replay selected a different saved state")
        if header.get("placement") != independent.get("placement"):
            raise ValueError("replay scene construction differs from native")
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
            support_audit=bool(identity_meta and identity_meta.get("identity_version") == 3),
        )
        score.update(
            initial_state_sha256=initial_state_digest(header),
            reset_steps=independent["reset_ticks"],
            episode=ep.identity(),
            pid=os.getpid(),
            wall_s=time.monotonic() - start,
            cpu_s=time.process_time() - cpu,
        )
        if ep.init_mode == "saved":
            score.update(saved_index=independent["selected_init_state_index"],
                         replay_initial_state_sha256=initial_state_digest(independent))
        if identity_meta:
            for k in (
                "batch",
                "case",
                "slot",
                "planner",
                "mujoco_version",
                "placement_version",
                "snapshot_sha256",
                "variant_id",
                "bddl_sha256",
                "declaration_scope",
                "variant_params_sha256",
            ):
                if identity_meta.get(k) is not None:
                    score[k] = identity_meta[k]
        if identity_meta and identity_meta.get("identity_version") == 3:
            from cap_harness.vericap.programs.recovery_audit import _sha256_json

            score["native_sha256"] = _sha256_json(meta)
            score["receipt_sha256"] = _sha256_json(score)
        atomic_json(folder / "score.json", score)
        if identity_meta and identity_meta.get("identity_version") == 3:
            saved = read(folder / "score.json")
            if saved.pop("receipt_sha256") != _sha256_json(saved):
                raise ValueError("independent score differs after write and readback")
    finally:
        adapter.close()
    return summarize(folder)


def summarize(folder):
    folder = Path(folder)
    score, meta = read(folder / "score.json"), read(folder / "native.json")
    if meta.get("keyframes_only"):
        videos = {}
        views = list((folder / "views").glob("*.npz"))
        if (
            not views
            or len(views) != meta["views"]
            or any(not p.with_suffix(".png").exists() for p in views)
        ):
            raise ValueError("incomplete RGB-D observations")
    elif (folder / "videos.json").exists():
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
    unverified_prot = [
        key
        for key, entry in score.get("protection", {}).items()
        if entry.get("satisfied") is None
    ]
    return dict(
        passed=score["independent_success"] is True and meta["program"] == "ok",
        lost=lost,
        protection_unverified=unverified_prot,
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
