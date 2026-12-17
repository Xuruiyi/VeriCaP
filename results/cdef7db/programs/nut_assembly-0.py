import math


def quantile(values, fraction):
    ordered = sorted(values)
    return ordered[int((len(ordered) - 1) * fraction)]


def brown(camera):
    rgb = camera.rgb
    red = rgb[:, :, 0]
    green = rgb[:, :, 1]
    blue = rgb[:, :, 2]
    return (red > 1.19 * green) * (green > 1.25 * blue) * (red > 45)


def project(mask, frame):
    cloud = mask_to_point_cloud(mask, "agentview", target_frame=frame)
    return [(float(p[0]), float(p[1]), float(p[2])) for p in cloud.points]


def bounds(points, angle):
    c = math.cos(angle)
    s = math.sin(angle)
    u = sorted([p[0] * c + p[1] * s for p in points])
    v = sorted([p[1] * c - p[0] * s for p in points])
    trim = int(len(points) * 0.003)
    return (u[trim], u[-1 - trim], v[trim], v[-1 - trim])


def axes(points):
    # Find the minimum-area rectangle, then refine the edge angles.
    center = 0.0
    best = None
    for divisions, radius in [(45, 23), (450, 10)]:
        for k in range(-radius, radius + 1):
            angle = center + k * math.pi / (2 * divisions)
            a, b, d, e = bounds(points, angle)
            area = (b - a) * (e - d)
            if best is None or area < best[0]:
                best = (area, angle)
        center = best[1]
    return center


def fit_nut(points):
    angle = axes(points)
    a, b, d, e = bounds(points, angle)
    if e - d > b - a:
        angle += math.pi / 2
        a, b, d, e = bounds(points, angle)
    # The thinner end projects from the square body.
    c = math.cos(angle)
    s = math.sin(angle)
    middle = (a + b) / 2
    if sum([1 for p in points if p[0] * c + p[1] * s > middle]) > len(points) / 2:
        angle += math.pi
        a, b, d, e = bounds(points, angle)
    side = e - d
    extension = b - a - side
    u = a + side / 2
    v = (d + e) / 2
    c = math.cos(angle)
    s = math.sin(angle)
    return (u * c - v * s, u * s + v * c, angle, side, extension)


def measure(frame):
    camera = get_observation("agentview").cameras["agentview"]
    light = camera.rgb[:, :, 2] > 220
    table_cloud = mask_to_point_cloud(light, "agentview", target_frame=frame)
    table = quantile([float(p[2]) for p in table_cloud.points[::60]], 0.5)
    metal = project(brown(camera), frame)
    if len(metal) < 100:
        return None
    peg_z = quantile([p[2] for p in metal], 0.94)
    # The broad face is a narrow peak even when the nut starts above the table.
    lower = sorted([p[2] for p in metal if table + 0.002 < p[2] < peg_z - 0.003])
    if len(lower) < 50:
        return None
    left = 0
    peak = 0
    nut_z = lower[0]
    for right in range(len(lower)):
        while lower[right] - lower[left] > 0.0006:
            left += 1
        if right - left > peak:
            peak = right - left
            nut_z = lower[(left + right) // 2]
    nut = [p for p in metal if abs(p[2] - nut_z) < 0.0012]
    peg = [p for p in metal if abs(p[2] - peg_z) < 0.0012]
    if len(nut) < 50 or len(peg) < 50:
        return None
    angle = axes(peg)
    a, b, d, e = bounds(peg, angle)
    c = math.cos(angle)
    s = math.sin(angle)
    px = ((a + b) * c - (d + e) * s) / 2
    py = ((a + b) * s + (d + e) * c) / 2
    # The peg walls also intersect the nut plane. Exclude their footprint.
    radius = max(b - a, e - d)
    nut = [p for p in nut if (p[0] - px) ** 2 + (p[1] - py) ** 2 > radius ** 2]
    if len(nut) < 50:
        return None
    return (table, nut_z, fit_nut(nut), (px, py, peg_z, angle))


def downward(x, y, z, yaw, frame):
    return Pose([x, y, z], [0.0, math.cos(yaw / 2), math.sin(yaw / 2), 0.0], frame)


def turn(angle, period):
    return (angle + period * 0.5) % period - period * 0.5


def visit(report, label, goal, steps, tolerance):
    move = move_to_pose(goal, tolerance=tolerance, max_steps=steps, track_path=True)
    actual = get_robot_state().end_effector_poses["primary"]
    error = [float(actual.position[k]) - float(goal.position[k]) for k in range(3)]
    report["moves"].append([label, bool(move.ok), error])
    if move.ok:
        return True
    # Distinguish a small residual at contact from a failed reach.
    dot = sum([float(actual.quaternion_wxyz[k]) * float(goal.quaternion_wxyz[k]) for k in range(4)])
    return abs(dot) > 0.9995 and max(abs(error[0]), abs(error[1])) < 0.003 and abs(error[2]) < 0.006


def assemble():
    state = get_robot_state()
    frame = state.base_frame
    report = {"task": get_task_context().language, "moves": []}
    # Let unsupported objects settle before computing pick height and location.
    if not open_gripper().ok:
        report["stop"] = "opening"
        return report
    scene = measure(frame)
    if scene is None:
        report["stop"] = "insufficient top surfaces"
        return report
    table, nut_z, nut, peg = scene
    nx, ny, angle, width, length = nut
    px, py, peg_z, peg_angle = peg
    report["scene"] = scene
    report["home"] = [float(v) for v in state.end_effector_poses["primary"].quaternion_wxyz]
    if length <= 0 or width <= 0 or not table < nut_z < peg_z:
        report["stop"] = "ambiguous shape"
        return report

    offset = width / 2 + 0.49 * length
    gx = nx + offset * math.cos(angle)
    gy = ny + offset * math.sin(angle)
    q = state.end_effector_poses["primary"].quaternion_wxyz
    home = 2 * math.atan2(float(q[2]), float(q[1]))
    # In the initial view the fingertips are separated across the base Y axis.
    zero = home - turn(home, math.pi / 2)
    yaw = home + turn(angle + zero - home, math.pi)
    grasp_z = table + max(0.013, 0.70 * (nut_z - table))
    cruise = peg_z + 0.056

    # Prefer a short wrist turn with the handle still in reach.
    choice = None
    for k in range(4):
        destination = peg_angle + k * math.pi / 2
        delta = turn(destination - angle, 2 * math.pi)
        tx = px + offset * math.cos(destination)
        ty = py + offset * math.sin(destination)
        tz = downward(tx, ty, cruise, yaw + delta, frame)
        score = abs(delta) + 10 * math.sqrt(tx * tx + ty * ty)
        if choice is None or score < choice[0]:
            low = downward(tx, ty, peg_z - 0.50 * (nut_z - table), yaw + delta, frame)
            if solve_ik(tz).ok and solve_ik(low).ok:
                choice = (score, tx, ty, delta)
    if choice is None:
        report["stop"] = "no reachable insertion approach"
        return report
    score, tx, ty, delta = choice
    report["targets"] = [gx, gy, grasp_z, yaw, tx, ty, delta]
    if not visit(report, "approach", downward(gx, gy, nut_z + 0.092, yaw, frame), 450, 0.008):
        return report
    if not visit(report, "align", downward(gx, gy, nut_z + 0.019, yaw, frame), 205, 0.004):
        return report
    if not visit(report, "grasp", downward(gx, gy, grasp_z, yaw, frame), 115, 0.003):
        return report
    if not close_gripper().ok:
        report["stop"] = "gripper"
        return report
    report["closure"] = float(get_robot_state().gripper_positions["primary"])
    if not visit(report, "lift", downward(gx, gy, cruise, yaw, frame), 315, 0.005):
        return report
    camera = get_observation("agentview").cameras["agentview"]
    elevated = project(brown(camera), frame)
    report["carry_width"] = float(get_robot_state().gripper_positions["primary"])
    report["lift_points"] = sum([1 for p in elevated if p[2] > peg_z + 0.004 and
                                 (p[0] - gx) ** 2 + (p[1] - gy) ** 2 < (length + width) ** 2])
    for k in range(1, 4):
        t = k / 3
        waypoint = downward(gx + t * (tx - gx), gy + t * (ty - gy), cruise, yaw + t * delta, frame)
        if not visit(report, "transfer", waypoint, 270, 0.004):
            return report
    if not visit(report, "center", downward(tx, ty, peg_z + 0.021, yaw + delta, frame), 145, 0.0025):
        return report
    insertion = downward(tx, ty, peg_z - 0.50 * (nut_z - table), yaw + delta, frame)
    report["lowered"] = visit(report, "insert", insertion, 105, 0.003)
    report["release_width"] = float(get_robot_state().gripper_positions["primary"])
    report["opened"] = bool(open_gripper().ok)
    if report["opened"]:
        visit(report, "clear", downward(tx, ty, cruise, yaw + delta, frame), 190, 0.008)
    return report


result = assemble()
