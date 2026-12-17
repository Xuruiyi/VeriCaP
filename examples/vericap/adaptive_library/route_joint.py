def skill(target, tolerance, nominal, remaining, arm, phase, suffix, reserve):
    """Track a loaded or free joint segment while reserving time for the explicit suffix."""
    if phase not in ("approach", "carry", "entry", "handoff") or not suffix:
        raise ValueError("declare the action and the required suffix")
    if reserve < 0 or min(remaining - reserve, nominal) <= 0:
        return None
    state = get_robot_state()
    excursion = max(abs(float(a) - float(b)) for a, b in zip(state.joint_positions[arm], target))
    ticks = max(nominal, min(385, int(155 * excursion) + 32))
    if phase == "entry":
        ticks = min(ticks, nominal + 45)
    return move_to_joints(
        target,
        arm=arm,
        tolerance=tolerance,
        max_steps=min(ticks, remaining - reserve),
        track_path=phase != "approach",
    )
