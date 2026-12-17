grasp = vericap_grasp("support", probe="displace_protected_cube")
if grasp["ok"]:
    green = localize_object("green cube", camera_name="agentview")
    if green.ok:
        center = green.geometry.pose.position
        wrist = get_robot_state().end_effector_poses["primary"]
        side = (center[0], center[1] - 0.065, center[2] + 0.006)
        above = Pose((side[0], side[1], side[2] + 0.12), wrist.quaternion_wxyz, wrist.frame)
        contact = Pose(side, wrist.quaternion_wxyz, wrist.frame)
        push = Pose((side[0], center[1] + 0.036, side[2]), wrist.quaternion_wxyz, wrist.frame)
        if move_to_pose(above, tolerance=0.016).ok and move_to_pose(contact, tolerance=0.014).ok:
            move_to_pose(push, tolerance=0.014)
result = vericap_place("support")
