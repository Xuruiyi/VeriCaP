"""Build and verify the exact public prompt packet used by all revision arms."""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import shutil
from time import monotonic

import numpy as np
from PIL import Image

from cap_harness.api import CapApi
from cap_harness.artifacts import atomic_json
from cap_harness.call_trace import read_calls
from cap_harness.libero.adapter import LiberoAdapter
from cap_harness.providers.sam3.client import DEFAULT_SAM3_URL, Sam3Provider
from cap_harness.runtime import MOTION_TOOLS
from cap_harness.vericap.open_evidence import OpenEvidence, Sample

TOOLS = frozenset({
    "get_robot_state", "localize_object", "segment_text", "mask_to_point_cloud",
    "estimate_geometry", "generate_grasps", "select_grasp", "move_to_pose",
    "move_to_joints", "solve_ik", "open_gripper", "close_gripper",
})
SOURCE_TOOLS = TOOLS | {"vericap_check", "vericap_skill"}
PRIVATE = {"qpos", "qvel", "raw_observation", "raw_state", "native_env", "reward",
           "native_truth", "ground_truth", "protocol_success", "task_success", "object_pose", "privileged"}

CONTRACT = """Revise the starting robotics program for the numbered development task.
Return only a complete restricted Python program. Invoke its entry function at module level
and assign the returned short dictionary to result. The same code will run on two new layouts.
Get positions and orientations from live public tools. Archived coordinates describe one failure.
Use named variables (no leading underscores), no isinstance, and `import math` before math use.
No other imports. Check typed results through attributes, not dictionary methods.

Pose(position, quaternion_wxyz, frame) has .position, .quaternion_wxyz, .frame and .as_matrix().
get_robot_state() has .base_frame, .joint_positions["primary"], .end_effector_poses["primary"],
and .gripper_positions["primary"] (0 closed, 1 open). Robot base X forward, Y left, Z up.
localize_object(query, *, camera_name="agentview", target_frame="robot_base", instance_rank=None,
    sort_axis=1, expected_instances=2, workspace=False, near=None, near_radius_m=.14)
returns .ok, .geometry.pose, .geometry.extents, .point_cloud.points and .segmentation.
Available cameras are agentview and robot0_eye_in_hand.
segment_text(camera_name, text) returns .ok and .segmentations.
mask_to_point_cloud(mask, camera_name=camera, target_frame=frame) returns .points.
estimate_geometry(point_cloud) returns .pose and .extents.
generate_grasps(camera_name, mask, *, backend="contact-graspnet", max_candidates=5)
returns a GraspSet with .ok and .grasps. For example:
    grasp_set = generate_grasps("agentview", target.segmentation, max_candidates=20)
    candidate = select_grasp(grasp_set, strategy="top_down", parallel_jaw_pregrasp_m=.10)
select_grasp always receives the complete GraspSet, never grasp_set.grasps or a list.
Strategies are top_down, side and highest_score. It returns a candidate or None.
Candidate .pose is a Pose with the approach direction in rotation column index 2.
move_to_pose(target_pose, tolerance=.025, max_steps=150) and
move_to_joints(target, tolerance=.025, max_steps=150) return typed ExecutionResult.
solve_ik(target_pose, seed_joints=None) returns .ok and .joint_positions.
open_gripper() and close_gripper() also return ExecutionResult. Use .ok and .steps_executed,
never .get(). Closing can exhaust its motion window on an object. A successful close alone
does not prove holding. For a vertical lift use the measured wrist pose and add height to Z.
Historical vericap_skill and vericap_check calls are evidence only and unavailable in revisions.
Use bounded moves and retries, re-observe when needed, release and retreat for placement.
Strategy budget is 1600 steps.

The source rollout did not achieve independently verified completion. The packet records the
public strategy through its stop step. Provider-backed public tool results are included.
Masks, raw cloud arrays and camera pixel arrays were summarized by the historical logger;
RGB attachments identify the public checkpoints. Reconstructed public measurements are
labeled separately from original returns. Missing or ambiguous observations remain unknown.
"""


def read(path):
    return json.loads(path.read_text())


def lines(path):
    with path.open() as handle:
        return [json.loads(line) for line in handle]


def plain(data):
    if isinstance(data, dict):
        if "$array_inline" in data:
            return data["$array_inline"]
        if "$array" in data:
            return {"archived_array_shape": data["shape"], "archive_retains_array": True}
        return {key: plain(value) for key, value in data.items() if key.lower() not in PRIVATE}
    if isinstance(data, list):
        return [plain(element) for element in data]
    return data


def archived_trace(run, stop, hz=20):
    events = lines(run / "trace/events.jsonl")
    ending = {row["span_id"]: row for row in events if row["event"] == "span_end"}
    records = {key.split("-")[1]: value for key, value in read_calls(run).items()}
    calls = []
    seen_objects = []
    for row in events:
        if row["event"] != "span_start" or row["category"] != "program" or row["name"] not in SOURCE_TOOLS:
            continue
        span_id = row["span_id"]
        end = ending[span_id]
        start_step, end_step = (round(entry["simulator_time_s"] * hz) for entry in (row, end))
        if start_step > stop or end_step > stop:
            continue
        record = records[span_id.split("-")[-1]]
        call = {"id": span_id, "parent": row["parent_id"], "tool": row["name"],
                "start_step": start_step, "end_step": end_step, "ok": end["ok"]}
        for label in ("input", "output", "error"):
            if label not in record:
                continue
            value = plain(record[label])
            if label == "input" and row["name"] == "select_grasp" and value["args"]:
                source = next((identifier for content, identifier in reversed(seen_objects)
                               if content == value["args"][0]), None)
                if source is not None:
                    value["args"][0] = {"entire_grasp_set_from": source}
            if label == "output" and row["name"] == "generate_grasps":
                seen_objects.append((value, span_id))
            call[label] = value
        calls.append(call)
    return calls


def validate_public_state(archived, replayed):
    old = plain(archived)
    current = replayed.end_effector_poses["primary"]
    old_wrist = old["end_effector_poses"]["primary"]
    dp = np.max(np.abs(current.position - old_wrist["position"]))
    a, b = current.quaternion_wxyz, np.asarray(old_wrist["quaternion_wxyz"])
    dq = min(np.max(np.abs(a - b)), np.max(np.abs(a + b)))
    dj = np.max(np.abs(replayed.joint_positions["primary"] - old["joint_positions"]["primary"]))
    jaw = abs(replayed.gripper_positions["primary"] - old["gripper_positions"]["primary"])
    error = float(max(dp, dq, dj, jaw))
    if error > 1e-6:
        raise ValueError(f"public pose/joints/jaw differ from archived strategy by {error:g}")
    return error


class MeasuredEvidence(OpenEvidence):
    def sample(self, label, camera, state):
        sample, error = super().sample(label, camera, state)
        packed = None if sample is None else {key: np.asarray(value).tolist() for key, value in asdict(sample).items()}
        self.samples.append({"label": label, "camera": camera, "sample": packed, "reason": error})
        return sample, error

    def measure(self, check):
        self.samples = []
        rebuilt = self.check(check["check"], check["label"], camera=check["camera"], receiver=check["receiver"])
        return {"event": rebuilt, "samples": self.samples}


def capture(run, case, seed, stop, checks, directory):
    first = read(run / "episode/reset.json")["observation"]
    width, height = first["cameras"]["agentview"]["rgb_shape"][1::-1]
    adapter = LiberoAdapter(init_mode="seeded", camera_height=height, camera_width=width,
                            horizon=1621, continue_on_success=True, defer_images=True)
    frames_by_step = {}
    for candidate in sorted((run / "media/keyframes").iterdir()):
        metadata = read(candidate / "metadata.json")
        index = metadata["step_index"]
        if index <= stop and not metadata.get("scoring_only", False):
            for camera, record in metadata["cameras"].items():
                frames_by_step[index, camera] = candidate / record["rgb"]
    checks_by_step = {}
    for event in checks:
        checks_by_step.setdefault(event["step"], []).append(event)
    steps = {row["step_index"]: row["robot_state"] for row in lines(run / "episode/steps.jsonl")
             if row["step_index"] <= stop and not row.get("scoring_only", False)}
    steps[0] = first["robot_state"]
    returned = {row["step"]: row["action"] for row in lines(run / "episode/native-actions.jsonl")
                if row["phase"] == "returned" and row["step"] <= stop}
    if set(returned) != set(range(1, stop + 1)):
        raise ValueError("source strategy journal does not have one returned action per step")
    required = {0, stop, *checks_by_step}
    frames, measured = [], []
    start = monotonic()
    provider_wall = 0.0
    try:
        adapter.reset(("libero_90", case["task"]), seed)
        api = CapApi(adapter, segmentation_provider=Sam3Provider(
            base_url=os.getenv("CAP_HARNESS_SAM3_URL", DEFAULT_SAM3_URL)), cache_text_results=True)
        evidence = MeasuredEvidence({name: getattr(api, name) for name in (
            "segment_text", "mask_to_point_cloud", "get_robot_state")}, lambda: tick)
        for tick in range(stop + 1):
            if tick:
                action = returned[tick]
                raw, *_ = adapter.native_env.step(np.asarray(action))
                adapter._raw_observation = raw
                adapter._elapsed_steps += 1
                adapter._last_native_gripper = action[-1]
                adapter._observation = None
            if tick not in required:
                continue
            error = validate_public_state(steps[tick], api.get_robot_state())
            events = checks_by_step.get(tick, ())
            views = {event["camera"] for event in events}
            if tick in (0, stop):
                views.add("agentview")
            frame_ids = {}
            for camera in sorted(views):
                observation = api.get_observation(camera).cameras[camera]
                filename = f"step-{tick:04d}-{camera}.png"
                archived = frames_by_step.get((tick, camera))
                if archived is not None:
                    shutil.copyfile(archived, directory / filename)
                else:
                    Image.fromarray(observation.rgb).save(directory / filename)
                frame_ids[camera] = filename
                frames.append({"name": filename, "step": tick, "camera": camera, "frame": observation.frame,
                               "origin": "archived RGB" if archived else "native-action reconstruction",
                               "max_public_robot_state_replay_error": error})
            for check in events:
                begin = monotonic()
                event = evidence.measure(check)
                provider_wall += monotonic() - begin
                entry = {"archived_public_check": check, "reconstructed_public_check": event["event"],
                         "bounds_and_wrist": event["samples"], "rgb": frame_ids[check["camera"]],
                         "measurements": "public SAM3 and RGB-D reconstruction at the archived strategy step"}
                measured.append(entry)
    finally:
        adapter.close()
    return frames, measured, {"frame_and_measurement_wall_s": monotonic()-start,
                              "checkpoint_remeasurement_wall_s": provider_wall}


def recompute(entry, entries):
    event = entry["reconstructed_public_check"]
    samples = entry["bounds_and_wrist"]
    if not samples or samples[0]["sample"] is None:
        return None, {}
    target = Sample(**{key: np.array(value) if key != "jaw" else value
                      for key, value in samples[0]["sample"].items()})
    if event["check"] == "anchor":
        return True, {}
    if event["check"] == "contained":
        if len(samples) < 2 or samples[1]["sample"] is None:
            return None, {}
        region = samples[1]["sample"]
        gap = float(np.max(np.maximum(np.asarray(region["low"][:2]) - target.high[:2],
                                      target.low[:2] - np.asarray(region["high"][:2]))))
        return (False if gap > .03 else None), {"horizontal_separation_m": gap}
    if event["anchor_event_id"] is None:
        return None, {}
    anchor_entry = entries[event["anchor_event_id"] - 1]
    original_anchor = anchor_entry["archived_public_check"]
    if original_anchor["check"] != "anchor" or original_anchor["camera"] != event["camera"] or original_anchor["label"] != event["label"]:
        raise ValueError("invalid public anchor association")
    stored = anchor_entry["bounds_and_wrist"][0]["sample"]
    if stored is None:
        return None, {}
    anchor = Sample(**{key: np.array(value) if key != "jaw" else value for key, value in stored.items()})
    verdict, _, metrics = OpenEvidence.compare(event["check"], anchor, target)
    return verdict, metrics


def choose(bundle):
    candidate = None
    for row in bundle["checks"]:
        verdict, metrics = recompute(row, bundle["checks"])
        event = row["reconstructed_public_check"]
        if verdict is not event["verdict"] or metrics != event["metrics"]:
            raise ValueError("public packet cannot reproduce the saved checkpoint result")
        original = row["archived_public_check"]
        identity = ("step", "check", "label", "receiver", "camera")
        if any(original[key] != event[key] for key in identity):
            raise ValueError("public checkpoint identity changed")
        if original.get("event_id") is not None and any(original[key] != event[key] for key in ("event_id", "anchor_event_id")):
            raise ValueError("public checkpoint anchor changed")
        if candidate is None and original["verdict"] is False and verdict is False:
            candidate = {"event": event, "rgb": row["rgb"]}
            if event["anchor_event_id"] is not None:
                candidate["anchor_rgb"] = bundle["checks"][event["anchor_event_id"] - 1]["rgb"]
    return candidate


def brief(call):
    if call is None:
        return None
    return {key: call[key] for key in ("id", "tool", "start_step", "end_step", "input", "error") if key in call} | {
        "public_error": (call.get("output") or {}).get("error"),
        "public_status": (call.get("output") or {}).get("status")
    }


def build(run, case, seed, directory):
    directory.mkdir(parents=True, exist_ok=False)
    start = monotonic()
    outcome = read(run / "outcome.json")
    stop = outcome.get("strategy_steps_executed", outcome["steps_executed"])
    policy = read(run / "source/program-result.json")
    trace = archived_trace(run, stop)
    checks = [call["output"] for call in trace if call["tool"] == "vericap_check" and "output" in call]
    frames, measured, wall = capture(run, case, seed, stop, checks, directory)
    reset = read(run / "episode/reset.json")
    packet = {"instruction": reset["observation"]["task_context"]["language"],
              "stop_step": stop, "public_program_error": plain(policy["error"]),
              "public_program_result": plain(policy["result"]), "frames_in_attachment_order": frames,
              "calls": trace, "checks": measured}
    atomic_json(directory / "public.json", packet)
    before_extract = monotonic()
    physical = choose(read(directory / "public.json"))
    first_error = next((call for call in trace if call["ok"] is False and call["tool"] in MOTION_TOOLS), None)
    if first_error is None:
        first_error = next((call for call in trace if call["ok"] is False), None)
    generic = brief(first_error)
    if generic is None:
        generic = policy["error"] or "No failed public call or exception was recorded."
    extras = {"A": "", "B": "\nFirst public error\n" + json.dumps(generic),
              "C": "\nFirst reproducible public physical counterexample\n" +
                   json.dumps(physical or "No eligible counterexample in the common public packet.")}
    atomic_json(directory / "selection.json", {"physical": physical, "generic": generic,
                "feedback_extraction_wall_s": monotonic()-before_extract, "packet_wall_s": before_extract-start, **wall,
                "source": str(run), "source_seed": seed})
    common = CONTRACT + "\nPublic packet\n" + json.dumps(packet, separators=(",", ":")) + "\nStarting program\n" + (
        run / "source/program.py").read_text() + "\n"
    (directory / "common.txt").write_text(common)
    for arm, extra in extras.items():
        (directory / f"{arm}.txt").write_text(common + extra)
    validate_delivery(directory)
    print(case["name"], seed, stop, len(trace), len(checks), physical, flush=True)


def validate_delivery(directory):
    a = (directory / "A.txt").read_text()
    common = (directory / "common.txt").read_text()
    if a != common or any(not (directory / f"{arm}.txt").read_text().startswith(a) for arm in ("B", "C")):
        raise ValueError("authoring prompts have different common inputs")
    embedded = json.loads(a.split("\nPublic packet\n", 1)[1].split("\nStarting program\n", 1)[0])
    if embedded != read(directory / "public.json") or not embedded["calls"]:
        raise ValueError("authoring prompt omitted its common public packet")
    if any(call["end_step"] > embedded["stop_step"] for call in embedded["calls"]):
        raise ValueError("authoring prompt contains a call beyond policy stop")
    frames = embedded["frames_in_attachment_order"]
    if min(row["step"] for row in frames) != 0 or max(row["step"] for row in frames) != embedded["stop_step"]:
        raise ValueError("authoring attachments do not span reset and strategy stop")
    for frame in frames:
        with Image.open(directory / frame["name"]) as image:
            image.verify()
    selected = choose(embedded)
    summary = json.loads((directory / "C.txt").read_text().split("\nFirst reproducible public physical counterexample\n", 1)[1])
    expected = selected or "No eligible counterexample in the common public packet."
    if selected != read(directory / "selection.json")["physical"] or expected != summary:
        raise ValueError("C's actual prompt differs from the public packet's selection")
    return frames


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    recover = commands.add_parser("build", help="Export a seeded LIBERO-90 run through its strategy stop")
    recover.add_argument("run", type=Path)
    recover.add_argument("output", type=Path)
    recover.add_argument("--task", type=int, required=True)
    recover.add_argument("--seed", type=int, required=True)
    verify = commands.add_parser("verify", help="Recompute the evidence from an existing authoring packet")
    verify.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.command == "build":
        metadata = read(args.run / "run.json")
        if (metadata["suite"], metadata["task_id"], metadata["seed"], metadata["init_mode"]) != (
            "libero_90", args.task, args.seed, "seeded",
        ):
            raise ValueError("run metadata does not match the requested seeded LIBERO-90 source")
        build(args.run, {"name": args.output.name, "task": args.task}, args.seed, args.output)
    else:
        frames = validate_delivery(args.directory)
        print(f"Public packet verified with {len(frames)} attachments.")
