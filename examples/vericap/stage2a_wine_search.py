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



def candidates(position, orientation, seeds):
    goal = Pose(position, orientation, frame)
    return [solved.joint_positions for seed in seeds if (solved := solve_ik(goal, seed_joints=seed)).ok]


def move(position, orientation, label, attempt, tolerance=.025, joints=None):
    state = get_robot_state()
    current = state.joint_positions["primary"]
    if joints is None:
        solutions = candidates(position, orientation, (current, wrist_seed))
        if not solutions:
            attempt.append({"stage": label, "error": "ik_failed"})
            return False
        joints = min(solutions, key=lambda q: max(abs(a-b) for a,b in zip(current,q)))
    execution = move_to_joints(joints, tolerance=.025, max_steps=180)
    reached = get_robot_state().end_effector_poses["primary"]
    position_error = math.dist(reached.position, position)
    dot = abs(sum(x*y for x, y in zip(reached.quaternion_wxyz, orientation)))
    angular_error = 2 * math.acos(min(dot, 1.0))
    attempt.append({"stage": label, "goal": position, "ticks": execution.steps_executed,
                    "position_error_m": position_error, "angular_error_rad": angular_error,
                    "error": execution.error.code.value if execution.error else None})
    return not (execution.terminated or execution.truncated) and position_error <= tolerance and angular_error <= .18


wrist_seed = get_robot_state().joint_positions["primary"]
seeds = [wrist_seed]
for d1, d3, d7 in ((.8,-.8,.85),(-.8,.8,-.85),(1.3,-1.3,1.5),(-1.3,1.3,-1.5)):
    seeds.append([wrist_seed[0]+d1, wrist_seed[1], wrist_seed[2]+d3,
                  wrist_seed[3], wrist_seed[4], wrist_seed[5], wrist_seed[6]+d7])
bottle_queries = ("wine bottle", "dark green wine bottle")
for axis, turn, offset, spin in (
    (0, -70, (0, .085), -1),
    (0, 70, (0, -.085), 1),
    (1, -68, (-.085, 0), 0),
    (0, -55, (0, .080), 1),
    (0, 55, (0, -.080), -1),
):
    attempt = []
    report["attempts"].append(attempt)
    bottle = find(bottle_queries)
    if bottle is None:
        attempt.append({"stage": "bottle", "error": "no_segmentation"})
        continue
    center = quantiles(bottle, (.5,.5,.5))
    x,y,z = center[0],center[1],quantiles(bottle, (.5,.5,.70))[2]
    half = math.radians(turn) / 2
    vector = [0.,0.,0.]
    vector[axis] = math.sin(half)
    rotation = multiply((math.cos(half), *vector), down)
    rotation = multiply(rotation, (math.cos(spin*math.pi/4), 0, 0, math.sin(spin*math.pi/4)))
    grasp_at = (x,y,z)
    start_at = (x+offset[0], y+offset[1], z+.035)
    high_at = (*start_at[:2], z+.19)
    lift_at = (x,y,z+.15)
    high_set = candidates(high_at, rotation, seeds)
    branches = []
    for high_q in high_set:
        for pre_q in candidates(start_at, rotation, (high_q,)):
            for grip_q in candidates(grasp_at, rotation, (pre_q,)):
                for lift_q in candidates(lift_at, rotation, (grip_q,)):
                    chain = (wrist_seed, high_q, pre_q, grip_q, lift_q)
                    distance = sum(max(abs(a-b) for a,b in zip(p,q))
                                   for p,q in zip(chain, chain[1:]))
                    branches.append((float(distance), high_q, pre_q, grip_q, lift_q))
    attempt.append({"stage": "preflight", "turn_deg": turn, "spin": spin, "branches": len(branches)})
    if not branches:
        continue
    distance, high_q, pre_q, grip_q, lift_q = min(branches, key=lambda branch: branch[0])
    attempt[-1]["joint_path_rad"] = distance
    if not open_gripper().ok or not move(high_at, rotation, "above", attempt, joints=high_q):
        continue
    if not move(start_at, rotation, "side_pregrasp", attempt, joints=pre_q):
        continue
    report["side_pregrasp_reached"] = True
    if not move(grasp_at, rotation, "side_grasp", attempt, .019, joints=grip_q):
        continue
    if not close_gripper().ok or not move(lift_at, rotation, "lift", attempt, joints=lift_q):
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
