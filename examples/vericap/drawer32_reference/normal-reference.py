import math

def place_ketchup():
    bottle_label = "ketchup bottle"
    drawer_label = "interior of open white top drawer"
    bottle = localize_object(bottle_label, camera_name="agentview")
    drawer = localize_object(drawer_label, camera_name="agentview")
    if not bottle.ok or not drawer.ok:
        return {"ok": False, "stage": "localize"}

    if not open_gripper().ok:
        return {"ok": False, "stage": "open_gripper"}

    grasps = generate_grasps("agentview", bottle.segmentation, max_candidates=20)
    candidate = select_grasp(grasps, strategy="top_down", parallel_jaw_pregrasp_m=.10)
    if candidate is None:
        return {"ok": False, "stage": "select_grasp"}

    grasp = candidate.pose
    matrix = grasp.as_matrix()
    pregrasp_position = tuple(
        float(grasp.position[axis]) - .10 * float(matrix[axis][2])
        for axis in range(3)
    )
    pregrasp = Pose(pregrasp_position, grasp.quaternion_wxyz, grasp.frame)
    for attempt in range(2):
        if not move_to_pose(pregrasp, tolerance=.012, max_steps=350).ok:
            continue
        if move_to_pose(grasp, tolerance=.008, max_steps=350).ok:
            break
        if not move_to_pose(pregrasp, tolerance=.015, max_steps=350).ok:
            return {"ok": False, "stage": "retreat_from_grasp"}
    else:
        return {"ok": False, "stage": "reach_grasp"}

    vericap_check("anchor", bottle_label)
    wrist_at_grasp = get_robot_state().end_effector_poses["primary"]
    bottle_center = bottle.geometry.pose.position
    wrist_offset = tuple(
        float(wrist_at_grasp.position[axis]) - float(bottle_center[axis])
        for axis in range(3)
    )
    grasp_z = float(wrist_at_grasp.position[2])
    if not close_gripper().ok:
        return {"ok": False, "stage": "close_gripper"}

    vericap_skill("lift", height_m=.16, max_steps=350)
    wrist_after_lift = get_robot_state().end_effector_poses["primary"]
    holding = vericap_check("holding", bottle_label).get("verdict")
    lift_z = float(wrist_after_lift.position[2])
    if lift_z < grasp_z + .10 or holding is False:
        return {"ok": False, "stage": "lift", "holding": holding}

    interior = drawer.geometry.pose.position
    bottle_half_height = .5 * float(bottle.geometry.extents[2])
    release_position = (
        float(interior[0]) + wrist_offset[0],
        float(interior[1]) + wrist_offset[1],
        float(interior[2]) + bottle_half_height + .025 + wrist_offset[2],
    )
    travel_z = max(lift_z, release_position[2] + .15)
    if travel_z > lift_z + .01:
        rise_position = (
            float(wrist_after_lift.position[0]),
            float(wrist_after_lift.position[1]),
            travel_z,
        )
        rise = Pose(rise_position, grasp.quaternion_wxyz, grasp.frame)
        if not move_to_pose(rise, tolerance=.012, max_steps=350).ok:
            return {"ok": False, "stage": "clear_drawer"}

    above_position = (release_position[0], release_position[1], travel_z)
    above_drawer = Pose(above_position, grasp.quaternion_wxyz, grasp.frame)
    if not move_to_pose(above_drawer, tolerance=.012, max_steps=350).ok:
        return {"ok": False, "stage": "reach_above_drawer"}

    release_pose = Pose(release_position, grasp.quaternion_wxyz, grasp.frame)
    if not move_to_pose(release_pose, tolerance=.010, max_steps=350).ok:
        return {"ok": False, "stage": "lower_into_drawer"}

    vericap_check("anchor", bottle_label)
    if not open_gripper().ok:
        return {"ok": False, "stage": "release"}
    if not move_to_pose(above_drawer, tolerance=.015, max_steps=350).ok:
        return {"ok": False, "stage": "withdraw"}

    released = vericap_check("released", bottle_label).get("verdict")
    contained = vericap_check("contained", bottle_label, receiver=drawer_label).get("verdict")
    return {
        "ok": released is not False and contained is not False,
        "released": released,
        "contained": contained,
    }

result = place_ketchup()
