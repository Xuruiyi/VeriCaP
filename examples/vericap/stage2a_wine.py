"""Side-grasp development policy for GOS wine-bottle tasks."""

import math

context = get_task_context()
wrist = get_robot_state().end_effector_poses["primary"]
down = wrist.quaternion_wxyz
frame = wrist.frame
report = {"attempts": [], "side_grasped_bottle": False, "receiver": None}


def find(labels, cameras=("agentview", "robot0_eye_in_hand")):
    for camera in cameras:
        for label in labels:
            found = localize_object(label, camera_name=camera)
            if found.ok and len(found.point_cloud.points) >= 30:
                return found
    return None


def quantiles(found, fractions):
    points = found.point_cloud.points
    return tuple(
        sorted(float(point[axis]) for point in points)[int((len(points) - 1) * fraction)]
        for axis, fraction in enumerate(fractions)
    )


def multiply(a, b):
    w, x, y, z = a
    u, i, j, k = b
    return (w*u-x*i-y*j-z*k, w*i+x*u+y*k-z*j, w*j-x*k+y*u+z*i, w*k+x*j-y*i+z*u)


def move(position, orientation, label, attempt, tolerance=.025):
    goal = Pose(position, orientation, frame)
    state = get_robot_state()
    current = state.joint_positions["primary"]
    # Keep the closer valid IK branch when the prior wrist pose has a poor seed.
    seeds = (current, wrist_seed) if label.startswith("turn") else (current,)
    candidates = []
    for seed in seeds:
        solved = solve_ik(goal, seed_joints=seed)
        if solved.ok:
            delta = max(abs(q - p) for q, p in zip(solved.joint_positions, current))
            candidates.append((delta, solved.joint_positions))
    entry = {"stage": label, "ik_solutions": len(candidates), "goal": position}
    attempt.append(entry)
    if not candidates:
        entry["error"] = "ik_failed"
        return False
    delta, joints = min(candidates, key=lambda item: item[0])
    entry["max_joint_delta_rad"] = float(delta)
    execution = move_to_joints(joints, tolerance=.015, max_steps=400)
    reached = get_robot_state().end_effector_poses["primary"]
    position_error = math.dist(reached.position, position)
    dot = abs(sum(x*y for x, y in zip(reached.quaternion_wxyz, orientation)))
    angular_error = 2 * math.acos(min(dot, 1.0))
    entry.update(ticks=execution.steps_executed, position_error_m=position_error,
                 angular_error_rad=angular_error, error=execution.error.code.value if execution.error else None)
    if execution.terminated:
        report["native_stop_during"] = label
    return (execution.ok or (execution.error is not None and execution.error.code.value == "timeout")) and (
        position_error <= tolerance and angular_error <= .13
    )


wrist_seed = get_robot_state().joint_positions["primary"]
bottle_queries = ("wine bottle", "dark green wine bottle")
for axis, signed_turn, offset, spin in (
    (1, -1, (-.13, 0), False),
    (0, -1, (0, .13), True),
    (0, 1, (0, -.13), True),
):
    attempt = []
    report["attempts"].append(attempt)
    bottle = find(bottle_queries)
    if bottle is None:
        attempt.append({"stage": "bottle", "error": "no_segmentation"})
        continue
    center = quantiles(bottle, (.5, .5, .5))
    top_z = quantiles(bottle, (.5, .5, .90))[2]
    x, y, z = center[0], center[1], center[2] + .45*(top_z-center[2])
    sx, sy = x + offset[0], y + offset[1]
    above = (min(sx, .52), sy, max(z + .17, .24))
    if not open_gripper().ok or not move(above, down, "above", attempt):
        continue
    rotation = down
    for degrees in (30, 60, 90):
        angle = signed_turn*math.radians(degrees)/2
        vector = [0., 0., 0.]
        vector[axis] = math.sin(angle)
        rotation = multiply((math.cos(angle), *vector), down)
        if spin:
            twist = math.radians(degrees)/2
            rotation = multiply(rotation, (math.cos(twist), 0, 0, math.sin(twist)))
        if not move(above, rotation, "turn_" + str(degrees), attempt):
            break
    else:
        if not move((sx, sy, z), rotation, "side_pregrasp", attempt):
            continue
        report["side_pregrasp_reached"] = True
        if not move((x, y, z), rotation, "side_grasp", attempt, .015):
            continue
        if not close_gripper().ok:
            continue
        if not move((x, y, z + .14), rotation, "lift", attempt):
            continue
        seen = find(bottle_queries)
        if seen is None:
            continue
        lifted = quantiles(seen, (.5, .5, .5))
        if lifted[2] - center[2] < .065:
            continue
        report["side_grasped_bottle"] = True
        report["lifted_axis_samples"] = [
            quantiles(seen, (.5, .5, .12)), lifted, quantiles(seen, (.5, .5, .88)),
        ]
        wrist = get_robot_state().end_effector_poses["primary"]
        report["lift_wrist"] = {"position": tuple(wrist.position), "wxyz": tuple(wrist.quaternion_wxyz)}
        target_queries = ("wooden wine rack", "wine rack") if context.task_id == 9 else (
            "black wooden drawer cabinet", "wooden cabinet with drawers",
        )
        receiver = find(target_queries)
        if receiver is not None:
            target = quantiles(receiver, (.5, .7, .53 if context.task_id == 9 else .96))
            report["receiver"] = target
            bottom = quantiles(seen, (.5, .5, .06))[2]
            offset = tuple(wrist.position[i] - value for i, value in enumerate((*lifted[:2], bottom)))
            position = tuple(target[i] + offset[i] + (.020 if i == 2 else 0) for i in range(3))
            if move((*position[:2], position[2] + .16), rotation, "receiver_above", attempt):
                if move(position, rotation, "lower", attempt):
                    opened = open_gripper()
                    report["released"] = opened.ok or opened.terminated
                    if opened.ok:
                        move((*position[:2], position[2] + .16), rotation, "retreat", attempt)
        break

result = report
