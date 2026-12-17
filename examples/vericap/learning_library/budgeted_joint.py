def skill(target, tolerance, nominal, remaining, arm, suffix):
    """Allocate travel time while preserving a bounded suffix. Contact keeps its original cap."""
    if nominal < 1 or remaining < 1:
        raise ValueError("positive caller allowances required")
    state = get_robot_state()
    start = state.joint_positions[arm]
    excursion = max(abs(float(a)-float(b)) for a,b in zip(start,target))
    reserves = {"transport": 250, "presentation": 420, "acquire": 580}
    cap = min(nominal, remaining)
    if suffix in reserves and excursion > .6:
        desired = min(360, int(150*excursion)+30)
        cap = max(cap, min(remaining-reserves[suffix], desired))
    return move_to_joints(target, tolerance=tolerance, max_steps=cap, arm=arm)
