# CaP API Reference

This document is the inventory of interfaces in the generated-program runtime. It also names the
host-side adapter and provider boundaries so that implementation methods are not mistaken for
policy tools. Benchmark setup and validation remain in the individual benchmark guides.

## Surface boundaries

| Surface | Consumer | Exposure |
| --- | --- | --- |
| Shared tools | Generated `program.py` | Injected as top-level functions for every benchmark. |
| Benchmark extensions | Generated `program.py` | Injected under `libero` or `robosuite`. |
| Contract constructors | Generated `program.py` | Six allowlisted constructors are injected by name. |
| Adapter lifecycle | Harness host | Reset, native conversion, evaluation, and cleanup; never injected. |
| Provider protocols | Harness host | Perception, grasp, IK, and planning backends; never injected. |

Generated programs cannot import modules and do not receive NumPy, filesystem, network, native
simulator, reward, or success-predicate access. Arrays returned by contracts are read-only. Pass
ordinary lists or tuples when constructing array-valued inputs.

## Shared generated-program tools

`shared_atomic` calls expose one primitive capability. `shared_high_level` calls are local
compositions of those primitives. The **Advances** column describes whether a successful call can
advance environment control time.

| Layer | Tool signature | Returns | Advances | Behavior |
| --- | --- | --- | --- | --- |
| `shared_atomic` | `get_task_context()` | `TaskContext` | No | Read the authoritative task identity and language. |
| `shared_atomic` | `get_observation(camera_names=None)` | `Observation` | No | Read calibrated public cameras and robot state, optionally filtered by camera name. |
| `shared_atomic` | `get_robot_state()` | `RobotState` | No | Read joint, gripper, end-effector, frame, and timestamp state. |
| `shared_atomic` | `segment_text(camera_name, text)` | `SegmentationSet` | No | Segment objects in one current camera image using a text prompt. |
| `shared_atomic` | `segment_points(camera_name, points_px)` | `SegmentationSet` | No | Segment from an `N x 2` list of image-space point prompts. |
| `shared_atomic` | `mask_to_point_cloud(mask, camera_name, target_frame="robot_base")` | `PointCloud` | No | Project a public depth mask into a named frame. |
| `shared_atomic` | `crop_point_cloud(point_cloud, lower_xyz, upper_xyz)` | `PointCloud` | No | Keep points inside inclusive framed XYZ bounds, preserving aligned colors. |
| `shared_atomic` | `estimate_geometry(point_cloud)` | `ObjectGeometry` | No | Estimate a framed center, orientation, and extents from a point cloud. |
| `shared_atomic` | `generate_grasps(camera_name, mask, backend="contact-graspnet", max_candidates=5)` | `GraspSet` | No | Generate up to `max_candidates` framed candidates with the selected configured backend. |
| `shared_atomic` | `solve_ik(target_pose, seed_joints=None, *, arm="primary", backend=None)` | `IKResult` | No | Solve one arm pose with the named IK backend; `None` means the benchmark's default (`pyroki`, or `curobo` on `behavior`). |
| `shared_atomic` | `plan_motion(goal, start_joints=None, *, arm="primary", strategy=None)` | `PlanResult` | No | Plan to a pose or joint goal using a `MotionStrategy`. |
| `shared_atomic` | `plan_synchronized_motion(targets, strategy=None)` | `SynchronizedPlanResult` | No | Plan same-tick motion for every arm in the current embodiment. |
| `shared_atomic` | `step(action)` | `StepResult` | One tick | Apply one normalized `RobotAction`; reward and sensitive diagnostics are removed. |
| `shared_atomic` | `execute_trajectory(trajectory, stop_on_termination=True, *, max_steps=None)` | `ExecutionResult` | Many ticks | Execute a fixed-rate single- or multi-arm trajectory. LIBERO and Robosuite apply the explicit tick budget to waypoints and final settling together. |
| `shared_atomic` | `set_gripper(position, *, arm="primary")` | `ExecutionResult` | Many ticks | Drive one normalized gripper target, where `0` is closed and `1` is open. On LIBERO, Robosuite and RoboCasa only `0.0` and `1.0` are accepted -- see below. |
| `shared_atomic` | `set_grippers(positions)` | `ExecutionResult` | One tick | Command every arm's normalized gripper target in the same control tick. |
| `shared_high_level` | `localize_candidates(query, *, camera_name=None, negative_query=None, appearance_anchor=None, anchor_radius_m=0.065, min_margin=0.05, max_candidates=5, workspace=False)` | read-only mapping | No | Compare visible instances in one RGB-D frame. Inspect `selected` and `reason` before acting. |
| `shared_high_level` | `localize_object(query, *, camera_name=None, target_frame=None, instance_rank=None, sort_axis=1, expected_instances=2, workspace=False, near=None, near_radius_m=0.14, height_range_m=None)` | `LocalizationResult` | No | Localize the top-scoring mask by default. A successful return confirms that mask has projectable geometry. The count check runs only when an explicit `instance_rank` is supplied, including rank 0 for a single qualifying instance. `workspace` filters candidates behind or beyond the Panda work area. `near` selects a candidate in a robot-base neighborhood, and `height_range_m` limits robot-base height. `instance_rank` orders distinct, confident candidates by the specified robot-base axis and requires the expected count. |
| `shared_high_level` | `select_grasp(grasps, strategy="top_down", *, parallel_jaw_pregrasp_m=None, arm="primary")` | `GraspCandidate \| None` | No | Pass the complete `GraspSet` returned by `generate_grasps`. Select `top_down`, `side`, or `highest_score`. For a symmetric parallel gripper, an explicit pregrasp distance compares both equivalent rolls by joint travel. |
| `shared_high_level` | `move_to_joints(target, tolerance=0.01, max_steps=120, *, arm="primary", stall_steps=None, track_path=False, descent_limit=None)` | `ExecutionResult` | Many ticks | Servo repeatedly to an absolute joint target until the measured state converges. For LIBERO and Robosuite, optional `descent_limit=(height_m, lead_rad)` bounds the joint reference offset once measured wrist Z reaches or drops below that height. The bound persists until the call ends and must be in (0, 0.05] rad. It does not guarantee Cartesian speed or contact. |
| `shared_high_level` | `move_to_pose(target_pose, tolerance=0.01, max_steps=None, *, arm="primary", strategy=None, track_path=False)` | `ExecutionResult` | Many ticks | Plan, execute, and verify one framed end-effector pose. On LIBERO and Robosuite an omitted budget allows 120 total control ticks. An explicit budget must cover the plan. Both include settling until both the joint error and requested TCP position and orientation tolerances are met. A typical BEHAVIOR-1K cuRobo reach needs a larger waypoint allowance. |
| `shared_high_level` | `move_synchronized(targets, tolerance=0.01, max_steps=120, strategy=None)` | `ExecutionResult` | Many ticks | Plan, execute, and verify synchronized targets for all arms. LIBERO and Robosuite share a single tick budget across arms, including final settling. |
| `shared_high_level` | `open_gripper(*, arm="primary")` | `ExecutionResult` | Many ticks | Set the normalized gripper target to `1`. |
| `shared_high_level` | `close_gripper(*, arm="primary")` | `ExecutionResult` | Many ticks | Close with adapter contact-aware completion when available. |
| `shared_high_level` | `go_home(*, arm="primary")` | `ExecutionResult` | Many ticks | Servo to the arm home captured or configured by the harness. |

### Distinguishing similar objects

Use `localize_candidates` on the VeriCaP host when a similar object could change the action.
The historical common contract retains `localize_object`. For example, a program can use the
two visible labels as competing prompts.

```python
match = localize_candidates("tomato soup can", negative_query="coffee can", workspace=True)
choice = match["selected"]
if choice is None:
    result = match["reason"]
else:
    cloud = choice["localization"].point_cloud
    result = list(choice["center"])
```

The mapping contains `candidates`, `instance_count` before truncation, `selected` (a candidate
or `None`), `reason`, `excluded`, the robot base `frame` and `timestamp_s`. A candidate contains
a `LocalizationResult` under `localization`, the median XYZ `center`, `positive_score`,
`negative_score`, `margin`, `anchor_distance_m` and `sources`. Each source records the camera,
prompt (`query`), role, zero-based score rank and score. Inspect the localization's mask, colored
point cloud and geometry to check visible label and size. Negative-only instances can be listed
but cannot be selected. Unavailable scores and distances are `None`.

The tool projects both prompts against the same camera observation, merges centers closer
than 25 mm and keeps the highest score for each role. The margin subtracts the distractor
score from the target score, counting an unmatched role as zero. Scores are ranking evidence,
not probabilities. A semantic choice needs at least `min_margin`. When several positive
instances survive, a distractor mask must match at least one of them and the leading margin
must exceed the runner-up by at least `min_margin`. A failed distractor service leaves that
choice unresolved. `max_candidates` limits the returned list only after the ambiguity check.

An optional `appearance_anchor` is an independently observed base-frame XYZ point, for example
the center of a distinctive label patch projected from public RGB-D. With an anchor, the tool
orders by distance and accepts only a single instance within `anchor_radius_m` that has a
positive mask. This explicit spatial test takes priority over semantic scores. Reusing a mask's
own center as its appearance anchor would only repeat the original evidence. In an open library,
`vericap_check("anchor", label, near=choice["center"])` can reuse the same frame's masks and
projections for subsequent comparison. The check has its own visibility and ambiguity gates.
A new view or motion requires a fresh match. Candidate ranks do not track identity across views.

### Gripper targets

On LIBERO, Robosuite and RoboCasa the gripper action is a **velocity**, not a position. Robosuite's
`simple_grip` controller assigns `goal_qvel`, so the sign of the command picks a direction and the
magnitude only picks how fast the jaw travels to its stop. The only widths the actuator can hold are
fully closed and fully open.

`set_gripper()` therefore accepts `0.0` and `1.0` on those embodiments and returns `unsupported`
for anything between, rather than spending its step budget waiting for a width that cannot occur.
Measured on `libero_10_swap/task_7`: `set_gripper(0.669)` and `set_gripper(0.933)` each burned
60 ticks and finished *fully open* -- 12% of the episode, spent moving away from the request.

Prefer `open_gripper()` and `close_gripper()`. A jaw cannot be pre-narrowed to reduce swing on
approach; control clearance with approach geometry instead. YAM commands a real position target and
accepts intermediate values normally.

### Homing

`go_home()` re-issues its joint move until the arm arrives, up to `GO_HOME_MAX_ATTEMPTS`. The
underlying `move_to_joints()` caps at `max_steps=120` and the joint servo droops on steps past
roughly 0.24 rad, so one call out of a folded pose does not converge -- measured on RoboCasa
`drawer_utensil_sort:0`, homing from a pulled-open drawer took three consecutive calls. Calls
accumulate, which is why repeating works.

`move_to_joints()` itself does **not** repeat: `max_steps` is a cap, not a guarantee, and a large
step can return `ok=False` having moved most of the way. Check the result and re-issue, or raise
`max_steps`.

### Motion strategies

`MotionStrategy()` defaults to PyRoki IK plus joint interpolation on LIBERO-Pro and Robosuite; on
BEHAVIOR-1K the harness sets the default to cuRobo for IK, trajectories and integrated pose
planning, and `solve_ik(backend=None)` follows that default (PyRoki is not registered there). Set
`trajectory_planner="curobo"` for cuRoboV2 c-space planning, or
`pose_planner="curobo-integrated"` for integrated pose planning. Requested unavailable backends
return typed failures; the harness never falls back implicitly. `move_to_joints()` and `go_home()`
are direct servo operations rather than collision-aware plans. Synchronized pose planning requires
targets for every arm and defaults to cuRobo-integrated.

### Simulated Panda tool calibration

Cartesian goals always describe the public TCP in the robot base. The host defaults to
`legacy`. It can opt into `CAP_HARNESS_TOOL_PROFILE=calibrated` before starting a simulation
worker. Keep that selection fixed for the episode. Historical policies with hand-coded offsets
need separate evaluation before reuse with the calibrated profile.

Both PyRoki and cuRobo solve for `panda_hand`. The legacy client subtracts 100 mm along
local Z, and the Robosuite adapter adds 70 mm for Wipe before that subtraction. In the
calibrated profile each client computes `T_base_hand = T_base_TCP @ inverse(T_hand_TCP)` once,
including the model rotation difference. The pinned solver places its hand 107 mm from link 7.
The simulator mounts the hand at 106.5 mm, with another 97 mm to a parallel-jaw grip site or
15 + 15 mm to the wiping site. The resulting solver-hand-to-TCP distances are 96.5 mm and
29.5 mm. LIBERO reports hand orientation at the grip-site position. Robosuite reports the
site orientation, rotated by −90° about the hand's Z axis. PyRoki receives secondary goals
in the secondary base. Calibrated cuRobo keeps both arms in the primary base and receives
the secondary base transform with the dual model.

Programs should use the observed TCP and unmodified grasp candidates. The 97 mm
Contact-GraspNet conversion describes the simulated hand-to-grip geometry and remains
separate from IK. Calibration leaves joint goals, step limits and pose tolerances unchanged.

### Cartesian pose inputs

`move_to_pose` accepts a Python `Pose` or a mapping with `position` in metres,
`frame`, and exactly one orientation field:

- `quaternion_wxyz`: a unit quaternion `[w, x, y, z]`.
- `rpy_deg`: `[roll, pitch, yaw]` in **degrees**, using fixed-axis XYZ rotations
  in the named pose frame: `R = Rz(yaw) @ Ry(pitch) @ Rx(roll)`.

The MCP `cap_move_to_pose` tool accepts the same mapping as `target_pose`:

```json
{
  "arm": "left",
  "target_pose": {
    "position": [0.5, 0.2, 0.9],
    "rpy_deg": [180, 0, 90],
    "frame": "world"
  },
  "strategy": {"ik_solver": "mink", "trajectory_planner": "curobo"}
}
```

The numbers above illustrate the format; select targets from the observed scene.
MCP pose targets in `cap_move_synchronized` accept either orientation format too.
Both formats describe absolute orientations, not relative rotations. Missing,
ambiguous, malformed, or nonfinite pose inputs are rejected before planning.
RPY is converted to the existing quaternion `Pose` internally. Returned poses
continue to use `quaternion_wxyz`.

## Benchmark extensions and differences

Each run injects only the namespace matching its selected benchmark. Metadata mappings are
read-only and intentionally retain benchmark-specific fields rather than claiming one common
schema.

| Layer | Tool | Current fields |
| --- | --- | --- |
| `extension` | `libero.get_task_metadata()` | `family`, `init_state_count`, `init_state_index`, `language`, `seed`, `suite`, `task_id`, `task_name`, `task_ref` |
| `extension` | `libero.get_controller_metadata()` | Action dimension/bounds, arms, cameras, frequency/period, controller, gripper and joint-command semantics, action modes |
| `extension` | `robosuite.get_task_metadata()` | `arms`, `camera_names`, `environment`, `family`, `language`, `robots`, `suite_name`, task identity |
| `extension` | `robosuite.get_controller_metadata()` | Action dimension/bounds, arms, base frame, cameras, frequency/period, controller, controllable grippers, action modes |
| `extension` | `behavior.get_task_metadata()` | `activity_name`, `arms`, `camera_names`, `family`, `instance_id`, `language`, `scene_model`, `suite_name`, `support_prompt`, `target_prompt`, task identity |
| `extension` | `behavior.get_controller_metadata()` | Action dimension/bounds, arms, base frame `odom`, `base_pose`, cameras, frequency/period, controller, controllable grippers, `torso_positions`, `torso_lower_bounds`, `torso_upper_bounds` |
| `extension` | `behavior.get_base_pose()` | `(x, y, yaw)` of the base footprint in `odom` |
| `extension` | `behavior.navigate_to_pose(x, y, yaw, *, planner="curobo", tolerance_m=0.05, tolerance_rad=0.1, max_steps=1500)` | Drives the holonomic base to an `odom` pose; `planner` is `curobo` (collision-aware plan) or `servo` (direct, for in-place turns and short hops); returns `ExecutionResult` with `moved_x`, `moved_y`, `moved_yaw` diagnostics plus, for `curobo`, `route` (`direct`, `traversability` or `none`), `hops`, `servo_hops` and `direct_status` |
| `extension` | `behavior.move_torso(target, *, tolerance=0.01, max_steps=300)` | Servo the four torso joints to `target` (radians); returns `ExecutionResult` |
| `extension` | `behavior.reset_torso()` | Return the torso to the instance's reset pose; returns `ExecutionResult` |
| `extension` | `behavior.plan_standoff_pose(support_cloud, object_cloud, standoff_m=0.3)` | Pure geometry: `(x, y, yaw)` in `odom` on the support surface's nearest edge, facing the object |
| `extension` | `behavior.plan_approach_pose(object_cloud, distance_m=0.7)` | Pure geometry: `(x, y, yaw)` in `odom` `distance_m` short of a free-standing object along the current line of sight, facing it |
| `extension` | `behavior.base_pose_is_free(x, y)` | Whether the base footprint fits at that `odom` position according to the scene's traversability map (`True` when the scene has no map); `navigate_to_pose` refuses a blocked goal before planning, so test candidate approach poses with this first |

| Benchmark | Arms | Public base frame | Cameras | Control notes |
| --- | --- | --- | --- | --- |
| LIBERO-Pro | `primary` | `robot_base` | `agentview`, `robot0_eye_in_hand` | Seven-joint Panda plus normalized gripper at 20 Hz. |
| Robosuite | `primary`, optionally `secondary` | `robot0_base` | Agent view and one eye-in-hand camera per robot | Single- or bimanual Panda joint control at 20 Hz. |
| BEHAVIOR-1K | `primary` (left), `secondary` (right) | `odom`, fixed where the base stood at instance load | `head`, `left_wrist`, `right_wrist` | R1 Pro seven-joint arms plus normalized grippers at 30 Hz; the holonomic base and the torso move only through the `behavior.*` extensions, and every pose stays valid after the base drives. |

`get_task_context().language` is the authoritative per-episode instruction.

## Injected constructors and returned contracts

Programs may `import math` (the only permitted import, without aliasing); every other name is
injected by the harness.

| Constructor | Signature |
| --- | --- |
| `ArmCommand` | `ArmCommand(mode, target, gripper_position=None)` |
| `MotionStrategy` | `MotionStrategy(ik_solver="pyroki", trajectory_planner="interpolation", pose_planner="composed")` |
| `Pose` | `Pose(position, quaternion_wxyz, frame)`; quaternion order is `wxyz` |
| `RobotAction` | `RobotAction(arms)` |
| `Trajectory` | `Trajectory(joint_positions, dt_s, joint_names, planner, collision_aware, expected_start, arm="primary", gripper_positions=None, embodiment=...)` |
| `SynchronizedTrajectory` | `SynchronizedTrajectory(joint_positions, dt_s, joint_names, planner, collision_aware, expected_start, gripper_positions=None, embodiment=...)` |

`embodiment` defaults to `"robosuite"`, which every other embodiment's adapter rejects at
execution. A hand-built `Trajectory` or `SynchronizedTrajectory` must pass
`embodiment=get_robot_state().embodiment`; prefer `move_to_pose()` / `move_to_joints()`, which
build it for you.

Returned objects expose validated attributes:

| Contract | Important public data |
| --- | --- |
| `TaskContext` | Suite, task id/name, language, family, and public metadata. |
| `Observation` | Camera mapping, `RobotState`, task context, and timestamp. |
| `RobotState` | Per-arm 7-DoF joints, velocities, end-effector poses, grippers, names, and base frame. |
| `SegmentationSet` | `ok`, masks, labels, scores, boxes, diagnostics, and typed error. |
| `PointCloud` / `ObjectGeometry` | Framed points; estimated pose, extents, and point count. |
| `GraspSet` / `GraspCandidate` | Framed candidate poses, scores, widths, diagnostics, and typed error. |
| `IKResult` | `ok`, arm, joint solution, diagnostics, and typed error. |
| `PlanResult` / `SynchronizedPlanResult` | `ok`, trajectory, diagnostics, and typed error. |
| `LocalizationResult` | `ok`, segmentation, point cloud, geometry, diagnostics, and typed error. |
| `StepResult` | Public observation, terminal flags, diagnostics, and typed error; reward is stripped. |
| `ExecutionResult` | `ok`, stable status, executed steps, per-arm final errors, final observation, terminal flags, diagnostics, and typed error. |

## Host-only adapter and provider interfaces

These names describe Python integration boundaries and are not generated-program tools.

- `EnvironmentAdapter` defines embodiment identity, reset, task/observation/state reads, one-tick
  stepping, trajectory execution, single- and same-tick multi-gripper control, and cleanup.
- The simulation runner additionally uses `check_success()` after program execution. Safe
  namespaced extensions use `get_task_metadata()` and `get_controller_metadata()`.
- Feature-detected adapter hooks include `get_planning_context()`, `action_bounds`, `ik_request()`,
  and contact-aware `close_gripper()`.
- `native_env`, `native_step()`, `compute_reward()`, and native timing/evaluation state remain
  validation-only and are never injected into a program.
- Provider protocols cover segmentation, grasp generation, IK, joint-trajectory planning, and
  integrated pose/synchronized planning.

The current source layout is deliberately recorded rather than hidden: LIBERO metadata is defined
in `libero/extensions.py` and forwarded by its adapter; Robosuite metadata lives on
`RobosuiteAdapter`. Concrete adapters remain host-side even
where a package currently re-exports their Python classes.

## Current limitations

- For cross-benchmark projection, pass `target_frame=get_robot_state().base_frame` because
  `mask_to_point_cloud()` currently defaults to LIBERO's `robot_base`.
- `segment_points()` does not expose provider point labels.
- `execute_trajectory(..., stop_on_termination=False)` returns an unsupported failure.
- Public step and execution results remove reward, success, and nested sensitive diagnostics.

## Open VeriCaP programs

The restricted executor runs the module body. Call helpers explicitly from the
top level and assign any output to `result`. The first-compile pilot checks the
same restricted syntax and available globals as the open executor before
freezing a caller. A module that only declares helpers is recorded as
`definition_only`.

`vericap_check(kind, label, *, camera="agentview", receiver=None)` returns a
local RGB-D verdict of `True`, `False`, or `None` for insufficient evidence.
Each call carries an event ID, camera and, where applicable, the ID of the
latest anchor for that label and camera. The public receipt preserves the first
observed counterexample and leaves `terminal` null. Task verdicts come from the
independent evaluation receipt.

LIBERO contact manifests share the `vericap-contact-settle-v1` scoring rule.
An eligible run receives ten extra simulator periods with zero joint delta and
the last applied gripper command. The goal and each required release must hold at
strategy stop and throughout the scoring window. Registered position, tilt and
joint protections apply over their declared intervals. A proved violation yields
false. Missing evidence leaves an otherwise unresolved verdict null.

`task_success` and `success_observed_step` describe the strategy. Scoring has
its own native verdict and first-hit step. The outcome records strategy and
scoring tick counts and budgets, the scoring status and consumed ticks with
missing observations. A policy that issues zero native actions receives zero
scoring ticks. Program return and termination remain distinct from physical
verdicts.

Open contact runs capture a `policy-stop` keyframe before settlement. It is
available when diagnostic frames are retained. Each keyframe's `metadata.json`
marks whether its tick is `scoring_only`. Use the policy-stop frame for the
strategy's endpoint when preparing program revision inputs.

Contact-GraspNet candidates on LIBERO and the Robosuite Panda parallel-jaw
gripper are converted from the provider's hand origin to the public grip site
with the 97 mm local approach offset. The existing inverse-kinematics request
uses the public target pose.

## Real YAM

See [Real YAM](yam-real.md) for station setup, physical motion authorization,
arm aliases, local Mink IK, and recording. The shared API remains the same.

## System 2

The [MCP server](system2.md) exposes selected CAP tools, live observations,
job status, and operator steering.


### Optional simulation progress tracking

The current LIBERO and Robosuite adapters support `track_path=True` on
`move_to_pose` and `move_to_joints`. A common scale limits the largest joint
reference increment to 0.05 rad. Planned motion waits for measured joint
progress at intermediate waypoints. All updates and final settling consume the
same total step cap. This mode can require additional time for large rotations.
It gives no collision or object-retention guarantee. Inspect actual poses,
held-object geometry, remaining time and release conditions. An environment
termination ends strategy control, including on fixed wiping tools. The frozen
Wave 0 API has its own original signatures.
