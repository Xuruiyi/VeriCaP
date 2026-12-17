def skill(target, tolerance, nominal, remaining, arm, phase, suffix, reserve, *, track_carry, track_entry):
    """Track a loaded segment with explicit suffix reserve. Keep both switches fixed between calls."""
    minimum = {"cabinet_top": 220, "level_landing": 250, "narrow_slot": 320}
    if suffix not in minimum or reserve < minimum[suffix] or phase not in ("carry", "entry"):
        raise ValueError("unsupported phase, suffix or reserve")
    if phase == "entry" and suffix != "narrow_slot":
        raise ValueError("entry requires a narrow slot")
    if min(remaining - reserve, nominal) <= 0:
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
        track_path=track_entry if phase == "entry" else track_carry,
    )
