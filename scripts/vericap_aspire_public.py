"""Export controlled public source and strategy evidence for paired ASPIRE authors."""

import json
from pathlib import Path
import re
import shutil
import subprocess

from vericap_aspire_author import TEXT_PAGE_LINES, WALL_LIMIT

CAMERA_FIELDS = {
    "rgb": "Read-only (H, W, 3) RGB array, indexed [row, column]. Integer values are 0–255 and floats are 0–1.",
    "depth_m": "Read-only (H, W) optical-axis depth in metres, aligned with rgb. Use positive depths.",
    "intrinsics": "3×3 pinhole matrix K. Use fx=K[0,0], fy=K[1,1], cx=K[0,2], cy=K[1,2].",
    "frame": "Camera optical coordinate frame, with X right, Y down and Z forward.",
    "camera_pose": "Pose of the optical frame in its parent frame. Its matrix transforms optical points to that parent.",
    "timestamp_s": "Observation timestamp in seconds, or None.",
}

PUBLIC_RETURNS = {
    "get_observation": {
        "type": "Observation",
        "fields": {"cameras": "Mapping from declared camera names to CameraObservation", "robot_state": "RobotState",
                   "task_context": "TaskContext or None", "timestamp_s": "float or None"},
    },
    "CameraObservation": {"fields": CAMERA_FIELDS},
}

TOOLS = {
    "get_observation": ("camera_names",),
    "get_robot_state": (),
    "localize_object": ("query", "camera_name", "target_frame"),
    "segment_text": ("camera_name", "text"),
    "mask_to_point_cloud": ("mask", "camera_name", "target_frame"),
    "estimate_geometry": ("point_cloud",),
    "generate_grasps": ("camera_name", "mask", "backend", "max_candidates"),
    "select_grasp": ("grasps", "strategy"),
    "move_to_pose": ("target_pose", "tolerance", "max_steps", "arm"),
    "move_to_joints": ("target", "tolerance", "max_steps", "arm"),
    "solve_ik": ("target_pose", "seed_joints", "arm", "backend"),
    "open_gripper": ("arm",),
    "close_gripper": ("arm",),
    "set_gripper": ("position", "arm"),
}
SKILLS = ("README", "task-exploration", "localize", "grasp", "transport", "manipulation")
PRIVATE_FIELDS = frozenset({
    "qpos", "qvel", "raw_observation", "raw_state", "native_env", "native_actions", "reward", "ground_truth",
    "native_truth", "protocol_success", "task_success", "scoring_only", "object_pose", "privileged", "seed",
    "initial_seed", "absolute_path", "run_dir", "sha256", "layout_key", "layout_id", "real_object_binding",
    "object_bindings", "sim_state", "contact_forces", "joint_force", "audit_points_m", "scoring_steps",
    "independent_success", "physical_failure", "common_score", "layout_seed", "split", "task_ref",
    "init_state_index", "selected_init_state_index", "layout_state",
})
PRIVATE_PATH = re.compile(r"(?<![\w])/(?:home|tmp|var/tmp|root)/[^\s<>\"']+")
CONTRACT = """Return only complete restricted Python. Define and call the entry function at module scope;
assign a short result. Import only math, if needed. Geometry must come from live public tools.
The same program runs unchanged across layouts. Use bounded motions and live observations after
relevant moves. Where the instruction calls for placement, place and
release the item, then retreat safely. A reported motion result does not establish object holding.

Pose(position, quaternion_wxyz, frame) exposes .position, .quaternion_wxyz, .frame and .as_matrix().
get_robot_state() exposes .base_frame, .joint_positions['primary'], .end_effector_poses['primary'],
and .gripper_positions['primary'] (0 closed, 1 open). Robot-base X is forward, Y left, Z up.
get_observation(camera_names=None) gives public camera and robot data.
localize_object(query, camera_name='agentview', target_frame=state.base_frame)
gives .ok, .geometry.pose, .geometry.extents, .point_cloud.points and .segmentation.
segment_text(camera_name, text) gives .ok and .segmentations. mask_to_point_cloud(mask,
camera_name=camera, target_frame=frame) gives .points. estimate_geometry(point_cloud) gives .pose
and .extents. generate_grasps(camera_name, mask, backend='contact-graspnet', max_candidates=5)
gives a GraspSet with .ok and .grasps. Pass the whole GraspSet to select_grasp(grasps, strategy)
using 'top_down' or 'highest_score'. The candidate has .pose and .score. The approach axis is
rotation column 2. solve_ik(target_pose, seed_joints=None, backend='pyroki') gives .ok and
.joint_positions. move_to_pose(target_pose, tolerance=.025, max_steps=150) and move_to_joints(target,
tolerance=.025, max_steps=150) give .ok and .steps_executed. open_gripper(), close_gripper(), and
set_gripper(position) use the same typed motion result. Arm-aware calls accept an arm keyword.
Use the assignment's declared arms and cameras. For a handoff, satisfy the instruction's separate
release and receiving-arm hold obligations.

The stock ASPIRE grasp client sends a base-frame cloud and keeps its returned hand pose. The current
client sends an optical-frame cloud and converts the returned pose to the base-frame grip site,
including a 0.097 m hand-axis adjustment. Both motion clients accept a grip-site pose in robot base.
Archive poses illustrate past scenes. The listed API and services apply to both assignments.

Use public_evidence.list_assets to see the contents. Read the shared library index and the relevant
notes before writing. Use public_evidence.check_python with the source you intend to submit and
correct any reported contract error within this turn. To debug a prior candidate, read its exact policy, public span timeline,
and relevant contiguous tool inputs and outputs. Use pre/post RGB, provider overlays and the
camera replay at the actual failure step to verify a plausible first correction, or preserve
working behavior. This author turn edits no repository and runs no simulation.
"""

V2_CONTRACT = CONTRACT.replace(
    "Return only complete restricted Python.",
    "Submit one complete restricted Python candidate through public_evidence.submit_python.",
).replace(
    "move_to_pose(target_pose, tolerance=.025, max_steps=150) and move_to_joints(target,\n"
    "tolerance=.025, max_steps=150) give .ok and .steps_executed.",
    "move_to_pose and move_to_joints return .ok and .steps_executed. Use the exact argument defaults in "
    "static-contract.json. Include settling time in motion budgets.",
).replace(
    "get_observation(camera_names=None) gives public camera and robot data.",
    """get_observation(camera_names=None) returns .robot_state and .cameras[name]. Each CameraObservation
exposes .rgb [row, col, channel], .depth_m [row, col] in metres, .intrinsics (3x3), .frame,
.camera_pose and .timestamp_s. Use positive depth and the matching RGB pixel. For unprojection,
optical X=(col-cx)*depth_m/fx, Y=(row-cy)*depth_m/fy, Z=depth_m. Apply .camera_pose.as_matrix()
to transform to the parent frame .camera_pose.frame. Read static-contract.json for the field definitions.""",
).replace(
    "notes before writing. Use public_evidence.check_python with the source you intend to submit and\n"
    "correct any reported contract error within this turn.",
    f"""notes before writing. Use read_text with a 1-based start_line. Each page returns at most
{TEXT_PAGE_LINES} lines and gives the next start_line when more text is available. Reserve time to call
submit_python before the {WALL_LIMIT}-second attempt ends. It checks and saves your first accepted submission.
Review any rejection and resubmit within the same attempt. A check_python call only returns a
diagnostic. Once submit_python confirms delivery, end the turn with a brief acknowledgement.""",
)


def read(path):
    return json.loads(path.read_text())


def lines(path):
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def public_data(value):
    if isinstance(value, dict):
        if "$array_inline" in value:
            return value["$array_inline"]
        if "$array" in value:
            return {"recorded_array_shape": value.get("shape"), "dtype": value.get("dtype")}
        return {key: public_data(item) for key, item in value.items() if key not in PRIVATE_FIELDS}
    if isinstance(value, (list, tuple)):
        return [public_data(item) for item in value]
    if isinstance(value, str):
        return PRIVATE_PATH.sub("[private path]", value)
    return value


def save_text(packet, name, content, **descriptor):
    path = packet / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    return {name: {"media_type": "text/plain", "lines": len(content.splitlines()), **descriptor}}


def copy_asset(packet, name, source, **descriptor):
    destination = packet / name
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)
    return {name: {"media_type": "image/png", **descriptor}}


def first_api_error(calls):
    return next((public_data({name: call.get(name) for name in
                ("index", "tool", "failure_code", "error_type", "error_message")})
                 for call in calls if call.get("ok") is False), None)


def strategy_steps(outcome):
    return outcome["strategy_steps_executed"] if "strategy_steps_executed" in outcome else outcome["steps_executed"]


def replay_video(source, destination, frame_count):
    from imageio_ffmpeg import get_ffmpeg_exe

    ffmpeg = get_ffmpeg_exe()
    destination.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([str(ffmpeg), "-nostdin", "-loglevel", "error", "-i", str(source),
                    "-frames:v", str(frame_count), "-an", "-c:v", "libx264", "-threads", "1", str(destination)],
                   check=True, capture_output=True, timeout=60)


def export_trajectory(receipt: Path, packet: Path, prefix="development", *, native_first_step=None):
    """Copy all public strategy spans, robot samples, original keyframes, overlays and replay views."""
    # The stock ASPIRE worker imports this module but does not export trajectories.
    from cap_harness.call_trace import read_calls

    result = read(receipt / "source/program-result.json") or {}
    outcome = read(receipt / "outcome.json")
    stop = strategy_steps(outcome)
    ticks = lines(receipt / "episode/steps.jsonl")
    frequency = next((row["step_index"] / row["simulator_time_s"] for row in ticks
                      if row["step_index"] > 0 and row.get("simulator_time_s", 0) > 0), 20.0)
    video_index = receipt / "media/video-index.json"
    video = read(video_index) if video_index.is_file() else {"frames": {}, "fps": 20}
    assets = save_text(packet, f"{prefix}/policy.py", (receipt / "source/program.py").read_text(), kind="policy")
    calls = result.get("calls", [])
    public_outcome = {"strategy_steps": stop, "strategy_status": "moved" if stop else "zero_action",
                      "native_policy_stop": outcome.get("task_success"),
                      "termination_reason": outcome.get("termination_reason"),
                      "native_first_step": native_first_step if native_first_step is not None and native_first_step <= stop else None,
                      "first_api_error": first_api_error(calls), "public_program_result": result.get("result"),
                      "public_program_error": result.get("error"), "public_program_calls": calls}
    assets.update(save_text(packet, f"{prefix}/strategy-terminal.json", json.dumps(
        public_data(public_outcome), indent=2, ensure_ascii=False), kind="strategy_terminal"))
    events = lines(receipt / "trace/events.jsonl")
    records = {key.split("-", 2)[1]: value for key, value in read_calls(receipt).items()}
    public_spans = set()
    compact = []
    for event in events:
        step = round(event["simulator_time_s"] * frequency)
        if step > stop or event.get("scoring_only", False):
            continue
        span = event.get("span_id")
        if span is None:
            if event.get("event") == "geometry":
                compact.append({**public_data(event), "step": step})
            continue
        number = span.split("-")[-1]
        if event["event"] == "span_start":
            top = event["category"] == "program"
            if not (top or event["parent_id"] in public_spans):
                continue
            public_spans.add(span)
            record = records.get(number, {})
            payload = {"event": public_data(event)}
            for label in ("input", "output", "error"):
                if label in record:
                    payload[label] = public_data(record[label])
            name = f"{prefix}/calls/{number}-{event['category']}.json"
            assets.update(save_text(packet, name, json.dumps(payload, indent=2, ensure_ascii=False),
                                    kind="tool_span", tool=event["name"], step=step, span_id=span))
            compact.append({**public_data(event), "step": step, "asset": name})
        elif span in public_spans:
            compact.append({**public_data(event), "step": step})
    assets.update(save_text(packet, f"{prefix}/timeline.jsonl", "".join(
        json.dumps(row, ensure_ascii=False) + "\n" for row in compact), kind="span_timeline"))
    reset = read(receipt / "episode/reset.json")["observation"]
    public_steps = [{"step_index": 0, "robot_state": public_data(reset["robot_state"])}]
    for row in ticks:
        if row["step_index"] <= stop and not row.get("scoring_only", False):
            public_steps.append({kind: public_data(row[kind]) for kind in ("step_index", "robot_state", "action", "ok")})
    assets.update(save_text(packet, f"{prefix}/robot-ticks.jsonl", "".join(
        json.dumps(row, ensure_ascii=False) + "\n" for row in public_steps), kind="robot_ticks"))
    for frame in sorted((receipt / "media/keyframes").glob("*/metadata.json")):
        info = read(frame)
        step = info["step_index"]
        if step > stop or info.get("scoring_only", False):
            continue
        for camera, description in info["cameras"].items():
            filename = description["rgb"]
            assets.update(copy_asset(packet, f"{prefix}/keyframes/{frame.parent.name}/{filename}",
                                     frame.parent / filename, kind="keyframe", step=step,
                                     camera=camera, label=info["label"]))
    for image in sorted((receipt / "media/overlays").glob("*.png")):
        metadata = image.with_suffix(".json")
        info = read(metadata) if metadata.is_file() else {}
        step = info.get("step_index")
        if (step is not None and step > stop) or info.get("scoring_only", False):
            continue
        assets.update(copy_asset(packet, f"{prefix}/overlays/{image.name}", image, kind="provider_overlay", step=step))
        if info:
            assets.update(save_text(packet, f"{prefix}/overlays/{metadata.name}",
                                    json.dumps(public_data(info), indent=2), kind="provider_overlay_metadata", step=step))
    fps = video["fps"]
    stride = max(1, round(frequency / fps))
    for camera, frame_count in video["frames"].items():
        movie = receipt / "media/videos" / f"{camera}.mp4"
        name = f"{prefix}/video/{camera}.mp4"
        if movie.is_file() and frame_count:
            public_frames = min(frame_count, stop // stride + 1)
            if frame_count > public_frames:
                replay_video(movie, packet / name, public_frames)
            else:
                (packet / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(movie, packet / name)
            assets[name] = {"media_type": "video/mp4", "kind": "replay_video", "camera": camera,
                            "fps": fps, "step_stride": stride, "last_strategy_step": (public_frames - 1) * stride}
    return assets
