def skill(height_m, max_steps):
    wrist = get_robot_state().end_effector_poses["primary"]
    pose = Pose(wrist.position + (0., 0., height_m), wrist.quaternion_wxyz, wrist.frame)
    return move_to_pose(pose, tolerance=.02, max_steps=max_steps)
