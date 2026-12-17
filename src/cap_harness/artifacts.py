"""Compact artifact recorder for one Code-as-Policy episode."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterator, Mapping
import contextlib
import contextvars
import dataclasses
from datetime import datetime, timezone
from enum import Enum
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import time
from typing import Any

import imageio.v2 as imageio
import numpy as np

from cap_harness.contracts import (
    CameraObservation,
    Observation,
    PointCloud,
    RobotAction,
    Segmentation,
    SegmentationSet,
    StepResult,
)

SCHEMA_VERSION = "1.0"
TERMINATION_REASONS = {
    "program_completed": "The generated Python program returned normally.",
    "task_succeeded": "The environment ended after benchmark success.",
    "environment_terminated": "The environment terminated without benchmark success.",
    "environment_truncated": "The environment reached its horizon.",
    "step_limit": "The configured simulator-step limit was reached.",
    "program_error": "The generated program was rejected or raised an exception.",
    "provider_error": "An unrecoverable provider failure stopped execution.",
    "harness_error": "The adapter or artifact recorder failed.",
    "user_interrupt": "Execution received a user interrupt.",
}
#: zlib effort for recorded PNGs. Every level is lossless -- the level buys
#: file size, not fidelity -- and the default (6) is the wrong trade here: on a
#: measured 800x512 keyframe it costs 136 ms against 33 ms at level 1, to save
#: 57 kB of a 492 kB file. Keyframes are written twice per motion call, so that
#: default was ~16% of a recorded episode's wall clock.
PNG_COMPRESS_LEVEL = 1
_PARENT: contextvars.ContextVar[str | None] = contextvars.ContextVar("trace_parent", default=None)
_SECRET_KEY = re.compile(r"authorization|cookie|credential|password|secret|token", re.IGNORECASE)
_SECRET_TEXT = re.compile(r"(?i)\b(?:bearer\s+\S+|hf_[A-Za-z0-9]{12,})")
TOKEN_USAGE_FIELDS = frozenset({
    "input_tokens", "cached_input_tokens", "cache_write_input_tokens", "output_tokens", "reasoning_tokens",
    "reasoning_output_tokens", "total_tokens", "prompt_tokens", "completion_tokens",
    "cached_tokens",
})


class StepLimitReached(RuntimeError):
    """A run tried to exceed its global simulator-step limit."""


class RunTiming:
    """Disjoint wall-clock attribution for one run, reported in ``outcome.json``.

    Every bucket is a leaf: :meth:`measure` charges a region only the time not
    already charged to something nested inside it, so ``reset`` excludes the
    keyframe it writes and ``record_step`` excludes the video frame it encodes.
    What no bucket claims is the generated program's own Python plus harness
    glue, reported as ``unattributed_s`` rather than silently folded into a
    neighbour.
    """

    def __init__(self) -> None:
        self.buckets: dict[str, float] = {}
        self.counts: dict[str, int] = {}
        self._attributed = 0.0

    def add(self, bucket: str, seconds: float) -> None:
        self.buckets[bucket] = self.buckets.get(bucket, 0.0) + seconds
        self.counts[bucket] = self.counts.get(bucket, 0) + 1
        self._attributed += seconds

    @contextlib.contextmanager
    def measure(self, bucket: str) -> Iterator[None]:
        started, attributed_at_start = time.monotonic(), self._attributed
        try:
            yield
        finally:
            elapsed = time.monotonic() - started
            nested = self._attributed - attributed_at_start
            self.add(bucket, max(elapsed - nested, 0.0))

    def snapshot(self, *, wall_s: float) -> Mapping[str, object]:
        return {
            "wall_s": round(wall_s, 6),
            "attributed_s": round(self._attributed, 6),
            # Program Python and harness glue: no bucket claims it.
            "unattributed_s": round(max(wall_s - self._attributed, 0.0), 6),
            "buckets": {
                name: {"seconds": round(seconds, 6), "calls": self.counts[name]}
                for name, seconds in sorted(self.buckets.items(), key=lambda item: -item[1])
            },
        }


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def slug(value: object) -> str:
    return (re.sub(r"[^a-z0-9]+", "-", str(value).lower()).strip("-") or "unnamed")[:96]


def _component(value: object) -> str:
    return (re.sub(r"[^a-z0-9_.-]+", "-", str(value).lower()).strip("-.") or "unnamed")[:96]


def redact(value: object) -> object:
    if isinstance(value, str):
        return _SECRET_TEXT.sub("[REDACTED]", value)
    if isinstance(value, Mapping):
        return {
            str(key): "[REDACTED]" if _secret_field(key, item) else redact(item)
            for key, item in value.items()
        }
    if isinstance(value, list | tuple):
        return [redact(item) for item in value]
    return value


def _secret_field(key: object, value: object) -> bool:
    name = str(key)
    return bool(_SECRET_KEY.search(name)) and not (
        name in TOKEN_USAGE_FIELDS and type(value) is int and value >= 0
    )


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(redact(value), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _share_image(original: Path, duplicate: Path) -> None:
    """Keep the recorded paths on filesystems that support hard links."""
    link = duplicate.with_name(f".{duplicate.name}.{secrets.token_hex(6)}")
    try:
        os.link(original, link)
    except OSError:
        return
    try:
        original.chmod(original.stat().st_mode & ~0o222)
        link.replace(duplicate)
    except OSError:
        link.unlink(missing_ok=True)


class Serializer:
    """Readable typed JSON with exact NumPy arrays stored beside it."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def dump(self, path: Path, value: object) -> None:
        atomic_json(path, self.encode(value, path.parent / "arrays"))

    def encode(self, value: object, arrays: Path) -> object:
        if value is None or isinstance(value, bool | int | str):
            return redact(value)
        if isinstance(value, float | np.floating):
            number = float(value)
            return number if np.isfinite(number) else {"$float": str(number)}
        if isinstance(value, np.integer):
            return int(value)
        if isinstance(value, PointCloud):
            return {
                "$type": "PointCloud",
                "frame": value.frame,
                "point_count": len(value.points),
                "has_colors": value.colors is not None,
            }
        if isinstance(value, CameraObservation):
            return {
                "$type": "CameraObservation",
                "frame": value.frame,
                "rgb_shape": list(value.rgb.shape),
                "depth_shape": list(value.depth_m.shape),
                "intrinsics": value.intrinsics.tolist(),
                "camera_pose": self.encode(value.camera_pose, arrays),
                "timestamp_s": value.timestamp_s,
            }
        if isinstance(value, Observation):
            return {
                "$type": "Observation",
                "cameras": {
                    name: self.encode(camera, arrays) for name, camera in value.cameras.items()
                },
                "robot_state": self.encode(value.robot_state, arrays),
                "task_context": self.encode(value.task_context, arrays),
                "timestamp_s": value.timestamp_s,
            }
        if isinstance(value, Segmentation):
            return {
                "$type": "Segmentation",
                "label": value.label,
                "score": value.score,
                "camera_name": value.camera_name,
                "frame": value.frame,
                "mask_shape": list(value.mask.shape),
                "box_xyxy": value.box_xyxy.tolist() if value.box_xyxy is not None else None,
            }
        if isinstance(value, SegmentationSet):
            return {
                "$type": "SegmentationSet",
                "ok": value.ok,
                "segmentations": [self.encode(item, arrays) for item in value.segmentations[:5]],
                "error": self.encode(value.error, arrays),
                "diagnostics": self.encode(value.diagnostics, arrays),
            }
        if isinstance(value, np.ndarray):
            array = np.ascontiguousarray(value)
            if array.dtype == np.bool_ and array.ndim == 2:
                return {
                    "$type": "MaskSummary",
                    "shape": list(array.shape),
                    "true_pixels": int(np.count_nonzero(array)),
                }
            if array.size <= 64:
                return {
                    "$array_inline": array.tolist(),
                    "dtype": str(array.dtype),
                    "shape": list(array.shape),
                }
            identity = hashlib.sha256()
            identity.update(array.dtype.str.encode())
            identity.update(str(array.shape).encode())
            identity.update(array.tobytes())
            path = self.root / "payloads" / f"{identity.hexdigest()}.npy"
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                np.save(path, array, allow_pickle=False)
            return {
                "$array": str(path.relative_to(self.root)),
                "dtype": str(value.dtype),
                "shape": list(value.shape),
                "sha256": _sha256(path),
            }
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            return {
                "$type": type(value).__name__,
                **{
                    field.name: self.encode(getattr(value, field.name), arrays)
                    for field in dataclasses.fields(value)
                },
            }
        if isinstance(value, Enum):
            return value.value
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, Mapping):
            return {
                str(key): (
                    "[REDACTED]" if _secret_field(key, item) else self.encode(item, arrays)
                )
                for key, item in value.items()
            }
        if isinstance(value, list | tuple | set | frozenset):
            return [self.encode(item, arrays) for item in value]
        return {"$type": type(value).__name__, "repr": redact(repr(value)[:512])}


class _Span:
    def __init__(
        self,
        path: Path,
        state: dict[str, bool],
        recorder: RunRecorder,
        *,
        capture_segmentation: bool,
    ) -> None:
        self.path, self.state = path, state
        self.recorder = recorder
        self.capture_segmentation = capture_segmentation

    def output(self, value: object, *, ok: bool = True) -> object:
        with self.recorder.timing.measure("trace_write"):
            self.recorder.write_call(self.path, "output", value)
        if self.capture_segmentation and isinstance(value, SegmentationSet):
            self.recorder.segmentation_overlay(value)
        self.state["ok"] = ok
        return value


class RunRecorder:
    """Write one immutable, self-contained run directory."""

    def __init__(
        self,
        *,
        output_root: Path,
        benchmark: str,
        suite: str,
        task_id: int,
        task_name: str,
        seed: int,
        max_steps: int,
        camera_width: int = 128,
        camera_height: int = 128,
        control_frequency_hz: float = 20.0,
        providers: Mapping[str, object] | None = None,
        init_mode: str = "saved",
        flat_layout: bool = False,
        capture_videos: bool = True,
        step_video: bool = True,
        video_frame_stride: int = 1,
        slim_eval: bool = False,
    ) -> None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        self.run_id = f"run-{stamp}-{secrets.token_hex(4)}"
        if flat_layout:
            # Task identity comes from the caller-chosen output_root (e.g. a
            # task-scoped directory); only seed and run id are nested.
            self.root = output_root / f"{seed:04d}" / self.run_id
        else:
            self.root = (
                output_root
                / _component(benchmark)
                / _component(suite)
                / f"{task_id:02d}-{slug(task_name)}"
                / f"{seed:04d}"
                / self.run_id
            )
        self.slim_eval = slim_eval
        self.capture_videos = capture_videos and not slim_eval
        self._diagnostic_frames = deque(maxlen=6)
        self._stage_frames = deque(maxlen=12)
        self._diagnostic_overlay = None
        self._diagnostic_reset = None
        self._last_window_step = 0
        self.deferred_camera_snapshots = 0
        self._frame_candidates = 0
        self._buffer_peak_bytes = 0
        self.retain_diagnostics = False
        self.protocol_expected = False
        self.audit_step = None
        self.audit_gap = None
        self.observation_missing_steps: list[int] = []
        self.settlement_budget = 0
        self.settlement_started: int | None = None
        self.strategy_status: dict[str, object] = {}
        self.native_success = None
        self.native_success_step: int | None = None
        self.native_actions = None
        #: Whether a recorded step contributes a VIDEO FRAME.
        #:
        #: True for embodiments that step at the control rate -- a simulator's
        #: per-step frame is a real video. False where one recorded step is a
        #: whole commanded motion: on the real YAM a 2.8 s descent is a single
        #: ``execute_trajectory``, so per-step frames produced a 10-frame,
        #: half-second "video" of a run lasting minutes. Those embodiments write
        #: media/videos from a sampler running on its own clock, and each step
        #: is captured here as a KEYFRAME instead -- same images, filed as the
        #: stills they always were rather than assembled into a misleading movie.
        self.step_video = bool(step_video)
        # Record every Nth step as a video frame; slow simulators at 30 Hz use 3 (10 fps).
        self.video_frame_stride = max(1, int(video_frame_stride))
        self.root.mkdir(parents=True)
        for name in (
            "source",
            "episode",
            "evaluation",
            "trace/calls",
            "trace/model",
            "media/videos",
            "media/keyframes",
            "logs",
        ):
            (self.root / name).mkdir(parents=True, exist_ok=True)
        (self.root / "trace/model/turns.jsonl").touch()
        self.serializer = Serializer(self.root)
        self.max_steps, self.step_count = max_steps, 0
        self.frequency = float(control_frequency_hz)
        self.cumulative_reward = 0.0
        self.terminated = self.truncated = False
        self.terminal_reason: str | None = None
        self.started_at, self.started = _now(), time.monotonic()
        self.timing = RunTiming()
        #: Set when the adapter is asked to step, cleared when it answers. The
        #: gap is the simulator step plus its observation normalization -- the
        #: one cost the recorder can attribute without reaching into an adapter.
        self._step_entered: float | None = None
        self.events = (self.root / "trace/events.jsonl").open("a", encoding="utf-8")
        self.calls = (
            (self.root / "trace/calls.jsonl").open("x", encoding="utf-8") if slim_eval else None
        )
        self.steps = (self.root / "episode/steps.jsonl").open("a", encoding="utf-8")
        self.writers: dict[str, Any] = {}
        self.video_frames: dict[str, int] = {}
        self.last_observation: Observation | None = None
        self.last_video_step: int | None = None
        self.depth_saved = False
        self.overlay_index = 0
        self.event_index = self.call_index = self.keyframe_index = 0
        self.finalized = False
        self.identity = {
            "schema_version": SCHEMA_VERSION,
            "run_id": self.run_id,
            "status": "in_progress",
            "benchmark": benchmark,
            "suite": suite,
            "task_id": task_id,
            "task_name": task_name,
            "seed": seed,
            "started_at": self.started_at,
            "capture": {
                "profile": "slim_eval" if slim_eval else (
                    "balanced_evidence" if capture_videos else "no_videos"
                ),
                "max_steps": max_steps,
                "camera_width": camera_width,
                "camera_height": camera_height,
                "videos": self.capture_videos,
            },
            "init_mode": init_mode,
            "providers": dict(providers or {}),
            "environment_sha256": os.environ.get("CAP_HARNESS_ENVIRONMENT_SHA256"),
        }
        atomic_json(self.root / "run.json", self.identity)

    def save_program(self, path: Path) -> None:
        raw = path.read_bytes()
        (self.root / "source/program.py").write_bytes(raw)
        dependency_lock = Path(__file__).resolve().parents[2] / "configs/dependency-lock.json"
        lock_raw = dependency_lock.read_bytes() if dependency_lock.is_file() else b""
        if lock_raw:
            (self.root / "source/dependency-lock.json").write_bytes(lock_raw)
        atomic_json(
            self.root / "source/provenance.json",
            {
                "generation_source": "program_file",
                "input_path": str(path.resolve()),
                "sha256": hashlib.sha256(raw).hexdigest(),
                "harness_git": self._git(),
                "dependency_lock_sha256": (
                    hashlib.sha256(lock_raw).hexdigest() if lock_raw else None
                ),
            },
        )

    def import_model_trace(self, path: Path | None) -> None:
        if path is None:
            return
        records = []
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if line.strip():
                try:
                    records.append(redact(json.loads(line)))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"model trace line {number} is invalid JSON") from exc
        target = self.root / "trace/model/turns.jsonl"
        target.write_text("".join(json.dumps(item, sort_keys=True) + "\n" for item in records))
        media = path.parent / "media"
        if media.is_dir():
            shutil.copytree(media, self.root / "trace/model/media", dirs_exist_ok=True)

    def save_protocol_evidence(self, evidence: Mapping[str, object]) -> None:
        """Persist summarized host-only evaluation without exposing native state."""
        atomic_json(self.root / "evaluation/protocol.json", evidence)

    def record_geometry(self, call: Any) -> None:
        self._event("geometry", call=call.index, parent=call.parent_index,
                    step=self.step_count, operator=call.tool, ok=call.ok,
                    inputs=call.inputs_summary, output=call.outputs_summary,
                    error=call.error_message, enclosing_span=_PARENT.get())

    def write_call(self, directory: Path, field: str, value: object) -> None:
        """Persist each payload immediately, including calls that never return."""
        if self.calls is None:
            self.serializer.dump(directory / f"{field}.json", value)
            return
        payload = redact(self.serializer.encode(value, directory / "arrays"))
        row = {"call": directory.name, field: payload}
        self.calls.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
        self.calls.flush()

    @contextlib.contextmanager
    def span(self, name: str, *, category: str, inputs: object) -> Iterator[_Span]:
        self.call_index += 1
        span_id, parent = f"span-{self.call_index:06d}", _PARENT.get()
        directory = self.root / "trace/calls" / f"call-{self.call_index:06d}-{slug(name)}"
        with self.timing.measure("trace_write"):
            self.write_call(directory, "input", inputs)
        self._event("span_start", span_id=span_id, parent_id=parent, name=name, category=category)
        token, state, started = _PARENT.set(span_id), {"ok": True}, time.monotonic()
        try:
            yield _Span(
                directory,
                state,
                self,
                capture_segmentation=category == "provider" and name.startswith("sam3."),
            )
        except BaseException as exc:
            self.write_call(directory, "error", {"type": type(exc).__name__, "message": str(exc)})
            state["ok"] = False
            raise
        finally:
            self._event(
                "span_end",
                span_id=span_id,
                parent_id=parent,
                name=name,
                category=category,
                ok=state["ok"],
                duration_s=time.monotonic() - started,
            )
            _PARENT.reset(token)

    def before_step(self, action: RobotAction) -> None:
        del action
        deadline = self.max_steps if self.settlement_started is None else (
            self.settlement_started + self.settlement_budget
        )
        if self.step_count >= deadline:
            self.terminal_reason = "step_limit"
            raise StepLimitReached(f"run reached max_steps={self.max_steps}")
        self._step_entered = time.monotonic()

    def enable_native_trace(self, check_success) -> None:
        self.native_success = check_success
        self.native_actions = (self.root / "episode/native-actions.jsonl").open("w", encoding="utf-8")

    def native_action(self, phase: str, step: int, action: np.ndarray) -> None:
        if self.native_actions is not None:
            row = {"phase": phase, "step": step, "action": action.tolist()}
            if self.settlement_started is not None:
                row["scoring_only"] = True
            self.native_actions.write(json.dumps(row, allow_nan=False) + "\n")
            self.native_actions.flush()

    def record_native_result(self, result: StepResult, step: int, action: np.ndarray) -> None:
        if self.native_actions is None or not result.ok:
            return
        if result.observation is not None:
            self.native_action("observation_ready", step, action)
        self.record_native_success(step)

    def record_native_success(self, step: int) -> None:
        if (
            self.settlement_started is None and self.native_success is not None
            and self.native_success_step is None and self.native_success()
        ):
            self.native_success_step = step

    def after_step(self, action: RobotAction, result: StepResult) -> None:
        observation = result.observation if result.ok else None
        self._record_step(action, result, observation, observation.robot_state if observation else None)

    def control_frame_due(self) -> bool:
        tick = self.step_count + 1
        video_due = self.capture_videos and self.step_video and tick % self.video_frame_stride == 0
        return not self.slim_eval or video_due or tick - self._last_window_step >= 10

    def after_control_step(self, action, result, observation):
        self._record_step(action, result, observation, result.robot_state)

    def after_observation_failure(
        self, action: RobotAction, result, *, terminated: bool, truncated: bool,
    ) -> None:
        """Record a consumed native period when its expected observation fails."""
        self.terminated, self.truncated = terminated, truncated
        self._record_step(action, result, None, None, advanced=True)

    def _record_step(self, action, result, observation, robot_state, *, advanced=False):
        if self._step_entered is not None:
            self.timing.add("adapter_step", time.monotonic() - self._step_entered)
            self._step_entered = None
        with self.timing.measure("record_step"):
            self._after_step(action, result, observation, robot_state, advanced=advanced)

    def _after_step(self, action, result, observation, robot_state, *, advanced=False) -> None:
        if advanced or result.ok:
            self.step_count += 1
        if advanced:
            self.observation_missing_steps.append(self.step_count)
            if self.audit_gap is not None:
                self.audit_gap(self.step_count)
        if result.ok:
            if self.audit_step is not None:
                self.audit_step(self.step_count)
            self.cumulative_reward += result.reward or 0.0
            self.terminated, self.truncated = result.terminated, result.truncated
            if observation is not None:
                self.last_observation = observation
                if self.slim_eval and self.step_count - self._last_window_step >= 10:
                    self._last_window_step = self.step_count
                    self.keyframe("recent")
                if self.step_video:
                    self._video(observation, self.step_count)
                else:
                    self.keyframe(f"step-{self.step_count:04d}")
        record = {
            "step_index": self.step_count,
            "simulator_time_s": self.step_count / self.frequency,
            "action": self.serializer.encode(action, self.root / "episode/arrays"),
            "robot_state": (
                self.serializer.encode(robot_state, self.root / "episode/arrays")
                if robot_state is not None
                else None
            ),
            "ok": result.ok,
            "native_advanced": advanced or result.ok,
            "observation_missing": advanced,
            "scoring_only": self.settlement_started is not None,
            "terminated": result.terminated,
            "truncated": result.truncated,
        }
        self.steps.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
        self.steps.flush()

    def on_reset(self, observation: Observation, metadata: Mapping[str, object]) -> None:
        self.last_observation = observation
        if self.slim_eval:
            self._diagnostic_reset = (0, "reset", observation)
            self._measure_buffer()
        self.serializer.dump(
            self.root / "episode/reset.json", {"metadata": metadata, "observation": observation}
        )
        if self.step_video:
            self._video(observation, 0)
        else:
            self.keyframe("reset")

    def keyframe(self, label: str) -> None:
        if self.last_observation is None:
            return
        if self.slim_eval:
            self._frame_candidates += 1
            self._diagnostic_frames.append((self.step_count, label, self.last_observation))
            self._measure_buffer()
            return
        with self.timing.measure("keyframe"):
            self._keyframe(label, self.step_count, self.last_observation)

    def stage_frame(self, label: str) -> None:
        if self.slim_eval and self.last_observation is not None:
            self._stage_frames.append((self.step_count, label, self.last_observation))
            self._measure_buffer()

    def _measure_buffer(self) -> None:
        observations = {
            id(item[2]): item[2] for item in (*self._stage_frames, *self._diagnostic_frames)
        }
        if self._diagnostic_reset is not None:
            observations[id(self._diagnostic_reset[2])] = self._diagnostic_reset[2]
        extra = 0
        if self._diagnostic_overlay is not None:
            result, observation = self._diagnostic_overlay
            observations[id(observation)] = observation
            extra = sum(item.mask.nbytes for item in result.segmentations)
        size = sum(
            camera.rgb.nbytes + camera.depth_m.nbytes
            for observation in observations.values()
            for camera in observation.cameras.values()
        )
        self._buffer_peak_bytes = max(self._buffer_peak_bytes, size + extra)

    def _keyframe(self, label: str, step: int, observation: Observation) -> None:
        self.keyframe_index += 1
        directory = self.root / "media/keyframes" / f"{self.keyframe_index:06d}-{slug(label)}"
        directory.mkdir()
        cameras = {}
        for name, camera in observation.cameras.items():
            rgb = directory / f"{_component(name)}.png"
            imageio.imwrite(
                rgb, np.asarray(camera.rgb, dtype=np.uint8), compress_level=PNG_COMPRESS_LEVEL
            )
            record = {"rgb": rgb.name, "frame": camera.frame}
            if not self.depth_saved:
                depth = directory / f"{_component(name)}-depth.npy"
                np.save(depth, camera.depth_m, allow_pickle=False)
                record["depth"] = depth.name
                self.depth_saved = True
            cameras[name] = record
        atomic_json(
            directory / "metadata.json",
            {"label": label, "step_index": step, "cameras": cameras,
             "scoring_only": self.settlement_started is not None and step > self.settlement_started},
        )

    def segmentation_overlay(self, result: SegmentationSet) -> None:
        """Save one annotated image containing every returned SAM candidate.

        One image per provider call keeps large campaigns tractable while still
        showing false positives, score ordering, boxes, and overlapping masks.
        Raw masks remain summarized rather than persisted.
        """
        if not result.ok or not result.segmentations or self.last_observation is None:
            return
        if self.slim_eval:
            self._diagnostic_overlay = (result, self.last_observation)
            self._measure_buffer()
            return
        with self.timing.measure("overlay"):
            self._segmentation_overlay(result)

    def _segmentation_overlay(self, result: SegmentationSet) -> None:
        segmentations = result.segmentations[:5]
        first = segmentations[0]
        camera = next(
            (
                item
                for name, item in self.last_observation.cameras.items()
                if name == first.camera_name or item.frame == first.frame
            ),
            None,
        )
        if camera is None or camera.rgb.shape[:2] != first.mask.shape:
            return
        rgb = np.asarray(camera.rgb)
        if np.issubdtype(rgb.dtype, np.floating):
            rgb = np.rint(rgb * 255.0)
        overlay = np.asarray(rgb, dtype=np.uint8).copy()
        colors = (
            np.array([255, 64, 64]),
            np.array([64, 255, 64]),
            np.array([64, 128, 255]),
            np.array([255, 192, 64]),
            np.array([224, 64, 255]),
        )
        records = []
        boxes = []
        for index, segmentation in enumerate(segmentations):
            mask = segmentation.mask
            if (
                mask.shape != overlay.shape[:2]
                or segmentation.camera_name != first.camera_name
                or segmentation.frame != first.frame
            ):
                continue
            color = colors[index]
            overlay[mask] = np.rint(0.68 * overlay[mask] + 0.32 * color).astype(np.uint8)
            box = None
            if segmentation.box_xyxy is not None:
                height, width = mask.shape
                x1, y1, x2, y2 = np.rint(segmentation.box_xyxy).astype(int)
                x1, x2 = np.clip((x1, x2), 0, width - 1)
                y1, y2 = np.clip((y1, y2), 0, height - 1)
                box = [int(x1), int(y1), int(x2), int(y2)]
                boxes.append((box, tuple(int(value) for value in color), index, segmentation))
            records.append(
                {
                    "index": index,
                    "label": segmentation.label,
                    "score": float(segmentation.score),
                    "box_xyxy": box,
                    "mask_pixels": int(np.count_nonzero(mask)),
                }
            )
        self.overlay_index += 1
        directory = self.root / "media/overlays"
        directory.mkdir(parents=True, exist_ok=True)
        stem = f"sam3-{self.overlay_index:06d}-{_component(first.camera_name)}"
        from PIL import Image, ImageDraw

        image = Image.fromarray(overlay)
        draw = ImageDraw.Draw(image)
        for box, color, index, segmentation in boxes:
            draw.rectangle(box, outline=color, width=3)
            text = f"#{index + 1} {segmentation.label} {segmentation.score:.3f}"
            text_y = max(0, box[1] - 13)
            draw.rectangle(
                (box[0], text_y, min(image.width - 1, box[0] + 8 * len(text)), text_y + 12),
                fill=(0, 0, 0),
            )
            draw.text((box[0] + 2, text_y), text, fill=color)
        if image.width > 960:
            image.thumbnail((960, 960 * image.height // image.width))
        image.save(directory / f"{stem}.png", optimize=True)
        atomic_json(
            directory / f"{stem}.json",
            {
                "camera_name": first.camera_name,
                "camera_frame": first.frame,
                "image_shape": list(first.mask.shape),
                "candidates": records,
            },
        )

    def finalize(
        self,
        *,
        program_ok: bool,
        task_success: bool | None,
        protocol_success: bool | None = None,
        termination_reason: str,
        program_result: object,
        error: object = None,
        cleanup_errors: tuple[str, ...] = (),
        success_observed_step: int | None = None,
    ) -> None:
        if self.finalized:
            return
        finalization_errors = list(cleanup_errors)
        if self.slim_eval:
            retain = (
                self.retain_diagnostics or not program_ok or task_success is not True
                or ((self.protocol_expected or self.audit_step is not None) and protocol_success is not True)
                or bool(self.observation_missing_steps)
            )
            frames = []
            if retain:
                if self._diagnostic_reset is not None:
                    frames.append(self._diagnostic_reset)
                frames.extend(sorted((*self._stage_frames, *self._diagnostic_frames), key=lambda row: row[0]))
                for step, label, observation in frames:
                    with self.timing.measure("keyframe"):
                        self._keyframe(label, step, observation)
                if self._diagnostic_overlay is not None:
                    segmentation, self.last_observation = self._diagnostic_overlay
                    with self.timing.measure("overlay"):
                        self._segmentation_overlay(segmentation)
            atomic_json(self.root / "media/retention.json", {
                "kind": "sparse_boundary_and_recent_window",
                "episode_ticks": self.step_count,
                "retained_frames": [{"step": step, "label": label} for step, label, _ in frames],
                "candidate_frames": self._frame_candidates,
                "unrecorded_ticks": [
                    [start, end - 1] for start, end in zip(
                        (0, *(tick + 1 for tick in sorted({frame[0] for frame in frames}))),
                        (*sorted({frame[0] for frame in frames}), self.step_count + 1),
                        strict=True,
                    ) if start < end
                ],
                "buffer_peak_image_bytes": self._buffer_peak_bytes,
            })
            self._diagnostic_frames.clear()
            self._stage_frames.clear()
            self._diagnostic_reset = self._diagnostic_overlay = None
        with self.timing.measure("finalize"):
            # Closing an x264 writer flushes and muxes the whole file, so it is
            # video cost, not bookkeeping: charge it where a reader would look.
            with self.timing.measure("video_encode"):
                for name, writer in self.writers.items():
                    try:
                        writer.close()
                        (self.root / "media/videos" / f".{_component(name)}.partial.mp4").replace(
                            self.root / "media/videos" / f"{_component(name)}.mp4"
                        )
                    # Record video finalization errors without losing the episode result.
                    except Exception as exc:
                        finalization_errors.append(f"video {name}: {exc}")
            self.events.close()
            if self.calls is not None:
                self.calls.close()
            self.steps.close()
            if self.native_actions is not None:
                self.native_actions.close()
            self.serializer.dump(self.root / "source/program-result.json", program_result)
        wall_duration_s = time.monotonic() - self.started
        strategy_steps = self.step_count if self.settlement_started is None else self.settlement_started
        self.serializer.dump(
            self.root / "outcome.json",
            {
                "schema_version": SCHEMA_VERSION,
                "program_ok": program_ok,
                "task_success": task_success,
                "protocol_success": protocol_success,
                "cumulative_reward": self.cumulative_reward,
                "steps_executed": strategy_steps,
                "strategy_steps_executed": strategy_steps,
                "scoring_steps_executed": self.step_count - strategy_steps,
                "total_simulator_steps": self.step_count,
                "observation_missing_steps": self.observation_missing_steps,
                **self.strategy_status,
                "simulator_duration_s": self.step_count / self.frequency,
                "wall_duration_s": wall_duration_s,
                # Where the wall clock went. Buckets are disjoint; the manifest
                # hash pass runs after this file is written and is not in them.
                "timing": self.timing.snapshot(wall_s=wall_duration_s),
                "deferred_camera_snapshots": self.deferred_camera_snapshots,
                "termination_reason": termination_reason,
                "termination_description": TERMINATION_REASONS[termination_reason],
                # How the episode itself ended, independent of the reason above:
                # a latched success on a task without a success termination reads
                # task_succeeded while the environment never ended. These make the
                # two distinguishable after the fact.
                "environment_terminated": bool(self.terminated),
                "environment_truncated": bool(self.truncated),
                "success_observed_step": self.native_success_step if self.native_success_step is not None else success_observed_step,
                "error": error,
                "finalization_errors": finalization_errors,
            },
        )
        atomic_json(
            self.root / "media/video-index.json",
            {"fps": self.frequency / self.video_frame_stride, "frames": self.video_frames},
        )
        self.identity.update(status="finalized", finished_at=_now())
        atomic_json(self.root / "run.json", self.identity)
        self._manifest()
        self.finalized = True

    def close_incomplete(
        self, error: BaseException, *, cleanup_errors: tuple[str, ...] = ()
    ) -> None:
        try:
            self.finalize(
                program_ok=False,
                task_success=None,
                termination_reason="harness_error",
                program_result=None,
                error={"type": type(error).__name__, "message": str(error)},
                cleanup_errors=cleanup_errors,
            )
        # Persist an incomplete run marker if finalization fails.
        except Exception:
            self.identity.update(status="incomplete", finished_at=_now())
            atomic_json(self.root / "run.json", self.identity)

    def _event(self, event: str, **fields: object) -> None:
        with self.timing.measure("trace_write"):
            self._write_event(event, **fields)

    def _write_event(self, event: str, **fields: object) -> None:
        self.event_index += 1
        record = {
            "event_index": self.event_index,
            "event": event,
            "timestamp": _now(),
            "simulator_time_s": self.step_count / self.frequency,
            **fields,
        }
        self.events.write(json.dumps(redact(record), sort_keys=True, allow_nan=False) + "\n")
        self.events.flush()

    def _video(self, observation: Observation, step: int) -> None:
        if not self.capture_videos or self.last_video_step == step:
            return
        if step % self.video_frame_stride:
            return
        with self.timing.measure("video_encode"):
            self._encode_video_frame(observation, step)

    def _encode_video_frame(self, observation: Observation, step: int) -> None:
        for name, camera in observation.cameras.items():
            if name not in self.writers:
                path = self.root / "media/videos" / f".{_component(name)}.partial.mp4"
                options = {}
                threads = os.environ.get("CAP_HARNESS_ENCODER_THREADS")
                if threads:
                    if not threads.isdecimal() or not 1 <= int(threads) <= 16:
                        raise ValueError("invalid video thread budget")
                    options["output_params"] = ["-threads", threads, "-preset", "veryfast"]
                self.writers[name] = imageio.get_writer(
                    path,
                    fps=self.frequency / self.video_frame_stride,
                    codec="libx264",
                    **options,
                    macro_block_size=None,
                )
                self.video_frames[name] = 0
            self.writers[name].append_data(np.asarray(camera.rgb, dtype=np.uint8))
            self.video_frames[name] += 1
        self.last_video_step = step

    def _manifest(self) -> None:
        files = []
        images: dict[str, Path] = {}
        for path in sorted(self.root.rglob("*")):
            if not path.is_file() or path.name == "manifest.json":
                continue
            relative = path.relative_to(self.root)
            digest = _sha256(path)
            if relative.parts[0] == "media" and path.suffix in {".png", ".npy"}:
                original = images.setdefault(digest, path)
                if original != path:
                    _share_image(original, path)
            files.append({"path": str(relative), "size_bytes": path.stat().st_size, "sha256": digest})
        atomic_json(self.root / "manifest.json", {"schema_version": SCHEMA_VERSION, "files": files})

    @staticmethod
    def _git() -> Mapping[str, object]:
        repository = Path(__file__).resolve().parents[2]
        try:
            commit = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=repository,
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            dirty = bool(
                subprocess.run(
                    ["git", "status", "--porcelain"],
                    cwd=repository,
                    capture_output=True,
                    text=True,
                    check=True,
                ).stdout.strip()
            )
            return {"commit": commit, "dirty": dirty}
        except (OSError, subprocess.CalledProcessError):
            return {"commit": None, "dirty": None}


class TracedProvider:
    """Tiny proxy adding provider child spans."""

    def __init__(self, provider: object, recorder: RunRecorder, name: str) -> None:
        self.provider, self.recorder, self.name = provider, recorder, name

    def __getattr__(self, name: str) -> object:
        attribute = getattr(self.provider, name)
        if not callable(attribute) or name == "health":
            return attribute

        def invoke(*args: object, **kwargs: object) -> object:
            with self.recorder.span(
                f"{self.name}.{name}", category="provider", inputs={"args": args, "kwargs": kwargs}
            ) as span:
                # Time the backend call alone. The span's own input/output
                # serialization is charged to trace_write, so a slow provider
                # and a slow trace never hide inside one another.
                with self.recorder.timing.measure(f"provider.{self.name}"):
                    result = attribute(*args, **kwargs)
                ok = getattr(result, "ok", True)
                return span.output(result, ok=ok if type(ok) is bool else True)

        return invoke


__all__ = [
    "TERMINATION_REASONS",
    "RunRecorder",
    "RunTiming",
    "StepLimitReached",
    "TracedProvider",
    "redact",
    "slug",
]
