"""Compare one archived motion with joint-only and joint/TCP convergence on CPU.

Use the corresponding LIBERO or Robosuite virtual environment with PYTHONPATH=src.
Inputs are a saved run directory and a move-to-pose call directory's name.
The script replays the recorded controls before that call, then runs the saved
trajectory. Selected grasp descents also support an optional close-and-retract
probe. It reads the archive and writes its measurements to stdout.
"""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from cap_harness.api import CapApi
from cap_harness.call_trace import read_calls
from cap_harness.contracts import (
    ArmCommand,
    CameraObservation,
    Observation,
    PlanResult,
    Pose,
    RobotAction,
    RobotState,
    Trajectory,
)
from cap_harness.libero.adapter import LiberoAdapter
from cap_harness.motion import measure_pose
from cap_harness.robosuite.adapter import RobosuiteAdapter
from cap_harness.validation.evaluators.common_physics import _task_objects, physics_env

# Each frozen program closes only after this particular grasp descent succeeds.
GRASP_PROBES = {
    ("run-20261212T004757.208098Z-744c757b", "call-000058-move-to-pose"): (
        "yellow_book_2", "study_table", 120,
    ),
    ("run-20261212T013727.282614Z-85f888ab", "call-000024-move-to-pose"): (
        "cubeA", "table_collision", 125,
    ),
    ("run-20261212T014641.569505Z-110330fb", "call-000026-move-to-pose"): (
        "cubeA", "cubeB", 80,
    ),
}


def read(path):
    return json.loads(path.read_text())


def decode(value, run_dir):
    types = {item.__name__: item for item in (ArmCommand, Pose, RobotAction, RobotState, Trajectory)}
    if isinstance(value, list):
        return [decode(item, run_dir) for item in value]
    if not isinstance(value, dict):
        return value
    if "$array_inline" in value:
        return np.array(value["$array_inline"], dtype=value["dtype"])
    if "$array" in value:
        return np.load(run_dir / value["$array"], allow_pickle=False)
    fields = {key: decode(item, run_dir) for key, item in value.items() if key != "$type"}
    return types[value["$type"]](**fields) if "$type" in value else fields


class NoImages:
    def get_observation(self):
        state = self.get_robot_state()
        placeholder = CameraObservation(
            rgb=np.zeros((1, 1, 3), dtype=np.uint8), depth_m=np.ones((1, 1)),
            intrinsics=np.eye(3), frame="camera/placeholder",
            camera_pose=Pose((0., 0., 0.), (1., 0., 0., 0.), state.base_frame),
        )
        return Observation({"placeholder": placeholder}, state, self.get_task_context(), self.current_time_s)


def no_renderer(factory):
    def create(*args, **kwargs):
        kwargs.update(use_camera_obs=False, has_offscreen_renderer=False)
        return factory(*args, **kwargs)
    return create


class ReplayLibero(NoImages, LiberoAdapter):
    def __init__(self, run):
        from libero.envs.env_wrapper import ControlEnv

        super().__init__(env_factory=no_renderer(ControlEnv), init_mode=run["init_mode"],
                         continue_on_success=True, horizon=run["capture"]["max_steps"])


class ReplayRobosuite(NoImages, RobosuiteAdapter):
    def _make_environment(self, metadata):
        import robosuite

        from cap_harness.robosuite import environments

        with patch.object(robosuite, "make", no_renderer(robosuite.make)), patch.object(
            environments, "CubeRestack", no_renderer(environments.CubeRestack),
        ):
            return super()._make_environment(metadata)


def state_errors(state, archived):
    joints = max(float(np.max(np.abs(state.joint_positions[arm] - expected)))
                 for arm, expected in archived.joint_positions.items())
    tcp = max(float(np.linalg.norm(state.end_effector_poses[arm].position - pose.position))
              for arm, pose in archived.end_effector_poses.items())
    return joints, tcp


def replay(run_dir, run, prefix, trajectory, target, options, *, combined, original_budget=None, probe=None):
    if run["benchmark"] == "libero-pro":
        adapter = ReplayLibero(run)
    elif run["benchmark"] == "robosuite":
        adapter = ReplayRobosuite(horizon=run["capture"]["max_steps"])
    else:
        raise ValueError("run must use LIBERO-Pro or Robosuite")
    try:
        adapter.reset((run["suite"], run["task_id"]), run["seed"])
        errors = state_errors(adapter.get_robot_state(), decode(
            read(run_dir / "episode/reset.json")["observation"]["robot_state"], run_dir,
        ))
        for step in prefix:
            action = decode(step["action"], run_dir)
            result = adapter.step(action)
            if not result.ok or result.terminated or result.truncated:
                raise ValueError(f"replay could not reach saved step {step['step_index']}")
            observed = result.observation.robot_state
            expected = decode(step["robot_state"], run_dir)
            errors = tuple(np.maximum(errors, state_errors(observed, expected)))
        if max(errors) > 1e-7:
            raise ValueError(f"reproduced prefix differs from the archive (rad, m): {errors}")
        sim = adapter.native_env.sim
        initial = np.concatenate((sim.data.qpos, sim.data.qvel))
        start = adapter.consumed_steps
        api = CapApi(adapter)
        if combined:
            api.plan_motion = lambda *_args, **_kwargs: PlanResult(ok=True, trajectory=trajectory)
            result = api.move_to_pose(target, **options)
        else:
            result = adapter.execute_trajectory(trajectory, max_steps=original_budget)
            if result.ok:
                result = api._validate_pose_execution(result, target, options["tolerance"], trajectory.arm)
        state = adapter.get_robot_state()
        pose, _ = measure_pose(state.end_effector_poses[trajectory.arm], target, options["tolerance"])
        ticks = adapter.consumed_steps - start
        if result.steps_executed != ticks:
            raise ValueError("execution result and native control tick count differ")
        measurement = {
            "ok": result.ok,
            "ticks": ticks,
            "status": result.status.value,
            "max_prefix_joint_error_rad": float(errors[0]),
            "max_prefix_tcp_error_m": float(errors[1]),
            "joint_error_rad": float(np.max(np.abs(
                state.joint_positions[trajectory.arm] - trajectory.joint_positions[-1],
            ))),
            **pose,
        }
        if probe is not None:
            if not result.ok:
                raise ValueError("the archived descent did not reach the close-gripper branch")
            measurement["grasp_probe"] = grasp_probe(adapter, api, trajectory, *probe)
        return initial, measurement
    finally:
        adapter.close()


def motion_spans(run_dir, move_call, calls):
    span_id = "span-" + move_call.split("-")[1]
    events = [json.loads(line) for line in (run_dir / "trace/events.jsonl").read_text().splitlines()]
    return {
        event["name"]: calls[f"call-{event['span_id'].split('-')[1]}-{event['name'].replace('_', '-')}"]
        for event in events if event["event"] == "span_start" and event.get("parent_id") == span_id
    }


def saved_trajectory(run_dir, move_call):
    plan = motion_spans(run_dir, move_call, read_calls(run_dir))["plan_motion"]
    return decode(plan["output"]["trajectory"], run_dir)


def grasp_probe(adapter, api, descent, object_role, support, max_steps):
    env = physics_env(adapter)
    objects = _task_objects(env)
    item = objects[object_role]
    arm = descent.arm
    gripper = env.robots[0].gripper
    sim = env.sim
    if support in sim.model.body_names and support not in objects:
        support_body = sim.model.body_name2id(support)
        support_ids = set(np.flatnonzero(sim.model.geom_bodyid == support_body))
    else:
        support_geoms = objects[support].contact_geoms if support in objects else [support]
        support_ids = {sim.model.geom_name2id(geom) for geom in support_geoms}
    item_ids = {sim.model.geom_name2id(geom) for geom in item.contact_geoms}
    body = sim.model.body_name2id(item.root_body)
    start_z = float(sim.data.body_xpos[body, 2])
    current_step = adapter.step
    samples = []

    def sample(phase):
        left = env.check_contact(gripper.important_geoms["left_fingerpad"], item.contact_geoms)
        right = env.check_contact(gripper.important_geoms["right_fingerpad"], item.contact_geoms)
        state = adapter.get_robot_state()
        support_contact = False
        for contact in sim.data.contact[:sim.data.ncon]:
            first, second = contact.geom1, contact.geom2
            if (first in item_ids and second in support_ids) or (second in item_ids and first in support_ids):
                support_contact = True
                break
        row = {
            "phase": phase,
            "tick": adapter.consumed_steps,
            "left_fingerpad_contact": bool(left),
            "right_fingerpad_contact": bool(right),
            "bilateral": bool(left and right),
            "initial_support_contact": support_contact,
            "object_z_m": float(sim.data.body_xpos[body, 2]),
            "rise_m": float(sim.data.body_xpos[body, 2]) - start_z,
            "jaw_opening": state.gripper_positions[arm],
            "tcp_z_m": float(state.end_effector_poses[arm].position[2]),
        }
        samples.append(row)
        return row

    def record(phase):
        def step(action):
            before = adapter.consumed_steps
            result = current_step(action)
            if adapter.consumed_steps > before:
                sample(phase)
            return result
        return step

    before_close = sample("before_close")
    if not before_close["initial_support_contact"]:
        raise ValueError("target was already separated from the declared support before closure")
    with patch.object(adapter, "step", record("close")):
        closed = api.close_gripper(arm=arm)
    after_close = sample("after_close")
    if not closed.ok:
        return {"object": object_role, "initial_support": support, "close_status": closed.status.value,
                "close_ticks": closed.steps_executed, "samples": samples}

    state = adapter.get_robot_state()
    # Retract through the archived approach joint targets while holding the jaws closed.
    waypoints = np.vstack((descent.joint_positions[::-1], descent.expected_start.joint_positions[arm]))
    reverse = replace(
        descent, joint_positions=waypoints, expected_start=state, gripper_positions=np.zeros(len(waypoints)),
    )
    with patch.object(adapter, "step", record("reverse")):
        retracted = api.execute_trajectory(reverse, max_steps=max_steps)
    endpoint = sample("after_reverse")
    off_support = [row for row in samples if row["bilateral"]
                   and not row["initial_support_contact"] and row["rise_m"] >= 0.02]
    return {
        "object": object_role, "initial_support": support,
        "close_status": closed.status.value, "close_ticks": closed.steps_executed,
        "bilateral_after_close": after_close["bilateral"],
        "reverse_status": retracted.status.value, "reverse_ticks": retracted.steps_executed,
        "reverse_budget": max_steps, "diagnostic_rise_threshold_m": 0.02,
        "off_support_while_bilateral_ticks": len({row["tick"] for row in off_support}),
        "off_support_while_bilateral_at_endpoint": endpoint in off_support,
        "object_rise_at_endpoint_m": endpoint["rise_m"],
        "samples": samples,
    }


def compare(run_dir, move_call, *, with_grasp_probe=False):
    os.environ["MUJOCO_GL"] = "disable"
    run = read(run_dir / "run.json")
    calls = read_calls(run_dir)
    archived = calls[move_call]["output"]
    request = calls[move_call]["input"]
    children = motion_spans(run_dir, move_call, calls)
    trajectory = decode(children["plan_motion"]["output"]["trajectory"], run_dir)
    original_budget = children["execute_trajectory"]["input"]["kwargs"].get("max_steps")
    target = decode(request["args"][0], run_dir)
    options = request["kwargs"]
    start = round(trajectory.expected_start.timestamp_s / trajectory.dt_s)
    rows = [json.loads(line) for line in (run_dir / "episode/steps.jsonl").read_text().splitlines()]
    prefix = [row for row in rows if row["ok"] and 0 < row["step_index"] <= start]
    if [row["step_index"] for row in prefix] != list(range(1, start + 1)):
        raise ValueError("archive must contain the complete pre-motion control prefix")
    initial, baseline = replay(
        run_dir, run, prefix, trajectory, target, options, combined=False, original_budget=original_budget,
    )
    recorded_state = decode(archived["final_observation"]["robot_state"], run_dir)
    archived_pose, _ = measure_pose(recorded_state.end_effector_poses[trajectory.arm], target, options["tolerance"])
    if archived["steps_executed"] != baseline["ticks"] or archived["status"] != baseline["status"]:
        raise ValueError("baseline does not reproduce the archived stop")
    if abs(archived_pose["position_error_m"] - baseline["position_error_m"]) > 1e-7:
        raise ValueError("baseline does not reproduce the archived TCP residual")
    probe = GRASP_PROBES[(run["run_id"], move_call)] if with_grasp_probe else None
    revised_initial, revised = replay(run_dir, run, prefix, trajectory, target, options, combined=True, probe=probe)
    np.testing.assert_array_equal(revised_initial, initial)
    if revised["ticks"] > options["max_steps"]:
        raise ValueError("revised trajectory exceeded its control tick budget")
    return {
        "run": run["run_id"], "task": (run["benchmark"], run["suite"], run["task_id"]),
        "move": move_call, "start_tick": start, "waypoints": len(trajectory.joint_positions),
        "tolerance_m": options["tolerance"], "max_steps": options["max_steps"],
        "archived": {"ticks": archived["steps_executed"], **archived_pose},
        "joint_only": baseline, "joint_and_tcp": revised,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("move_call", help="e.g. call-000058-move-to-pose")
    parser.add_argument("--grasp-probe", action="store_true", help="probe closure and support separation at a selected archived grasp descent")
    args = parser.parse_args()
    with redirect_stdout(sys.stderr):
        result = compare(args.run_dir, args.move_call, with_grasp_probe=args.grasp_probe)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
