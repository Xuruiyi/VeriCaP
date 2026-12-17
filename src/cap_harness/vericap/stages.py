"""Shared restricted-Python stages loaded into a fresh tool namespace."""

GRASP = """
def grasp(pre, contact, lift_m):
    if not move_to_pose(pre, tolerance=0.022, max_steps=450).ok:
        return "approach"
    if not move_to_pose(contact, tolerance=0.016, max_steps=350).ok:
        return "descent"
    if not close_gripper().ok:
        return "close"
    for distance in lift_m:
        pose = get_robot_state().end_effector_poses["primary"]
        target = Pose(position=pose.position + (0.0, 0.0, distance),
                      quaternion_wxyz=pose.quaternion_wxyz, frame=pose.frame)
        if not move_to_pose(target, tolerance=0.022, max_steps=350).ok:
            return "lift"
    return None
"""

PLACE = """
def transit(waypoints):
    for target in waypoints:
        if not move_to_pose(target, tolerance=0.022, max_steps=450).ok:
            return False
    return True
"""


def ik_seeds(joints):
    """Alternative Panda configurations for the same public Cartesian goal."""
    import numpy as np

    return [
        joints + np.asarray(delta)
        for delta in (
            (0, 0, 0, 0, 0, 0, 0),
            (.8, 0, -.8, 0, 0, 0, .85),
            (-.8, 0, .8, 0, 0, 0, -.85),
            (1.3, 0, -1.3, 0, 0, 0, 1.5),
            (-1.3, 0, 1.3, 0, 0, 0, -1.5),
        )
    ]


def joint_path(calls, poses, *, start_joints=None):
    """Select a continuous IK branch through the requested waypoints."""
    import numpy as np

    current = calls("get_robot_state").joint_positions["primary"] if start_joints is None else start_joints
    branches = [(0.0, current, ())]

    for index, pose in enumerate(poses):
        next_branches = []
        for cost, start, joints in branches:
            seeds = ik_seeds(start) if index == 0 else (start,)
            for seed in seeds:
                solution = calls("solve_ik", pose, seed_joints=seed)
                if not solution.ok:
                    continue
                end = solution.joint_positions
                if any(np.max(np.abs(end - branch[1])) < .025 for branch in next_branches):
                    continue
                next_branches.append((cost + float(np.max(np.abs(end - start))), end, (*joints, end)))
        if not next_branches:
            return None
        branches = sorted(next_branches, key=lambda branch: branch[0])[:4]
    cost, _, joints = min(branches, key=lambda branch: branch[0])
    return cost, joints


def reached_pose(requested, measured):
    """Cartesian endpoint errors in a common frame."""
    import numpy as np

    if requested.frame != measured.frame:
        return float("inf"), float("inf")
    translation = float(np.linalg.norm(requested.position - measured.position))
    rotation = float(2 * np.arccos(np.clip(abs(requested.quaternion_wxyz @ measured.quaternion_wxyz), 0, 1)))
    return translation, rotation
