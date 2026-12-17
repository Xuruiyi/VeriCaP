def skill(label, height_m, tolerance, max_steps, cameras):
    """After closing primary on a rigid item with clear overhead space, lift once. Pass 1-2 distinct camera names. Inspect moved and holding. None requires re-observation, never an automatic release."""
    if not (height_m >= .045 and tolerance > 0 and max_steps > 0):
        raise ValueError("need at least 45 mm of observable travel and a positive motion budget")
    if not 1 <= len(cameras) <= 2 or len(set(cameras)) != len(cameras):
        raise ValueError("select one or two distinct cameras")
    views = []
    for camera in cameras:
        anchor = vericap_check("anchor", label, camera=camera)
        if anchor["verdict"] is True:
            views.append(camera)
    if not views:
        return {"moved": False, "holding": None, "reason": "no_visible_anchor"}
    pose = get_robot_state().end_effector_poses["primary"]
    above = Pose(pose.position + (0., 0., height_m), pose.quaternion_wxyz, pose.frame)
    motion = move_to_pose(above, tolerance=tolerance, max_steps=max_steps)
    if not motion.ok:
        return {"moved": False, "holding": None, "reason": "lift_incomplete"}
    votes = set()
    for camera in views:
        vote = vericap_check("holding", label, camera=camera)["verdict"]
        if vote is not None:
            votes.add(vote)
    held = list(votes)[0] if len(votes) == 1 else None
    return {"moved": True, "holding": held, "reason": "consistent" if held is not None else "reobserve"}
