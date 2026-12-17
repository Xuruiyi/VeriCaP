import math


def plane(points):
    bins = {}
    best = 0
    peak = 0
    for p in points:
        i = int((p[2] + 1.0) * 500.0)
        if i not in bins:
            bins[i] = 0
        bins[i] += 1
        if bins[i] > best:
            peak = i
            best = bins[i]
    if best < 15:
        return None
    z0 = (peak + 0.5) / 500.0 - 1.0
    heights = sorted([p[2] for p in points if abs(p[2] - z0) < 0.0021])
    return heights[len(heights) // 2]


def board(points):
    # Fit the rectangular top independently of the drawer extension.
    pts = points[::max(1, len(points) // 2000)]
    k = len(pts) // 500
    area = 10.0
    bounds = None
    for i in range(-36, 37):
        yaw = i * math.pi / 360.0
        c = math.cos(yaw)
        s = math.sin(yaw)
        us = sorted([c*x + s*y for x, y, z in pts])
        vs = sorted([c*y - s*x for x, y, z in pts])
        width = us[-1-k] - us[k]
        depth = vs[-1-k] - vs[k]
        a = width * depth
        if a < area:
            area = a
            bounds = (yaw, (us[k] + us[-1-k]) * 0.5, vs[k], width, depth)
    return bounds


def bar(points, center, span, lower, upper, bottom, top):
    # Measure the outward tangent of the horizontal cylindrical pull.
    band = [(v, z) for u, v, z in points if abs(u-center) < span
            and lower < v < upper and bottom < z < top]
    if len(band) < 5:
        return None
    vs = sorted([p[0] for p in band])
    edge = vs[len(vs) // 40]
    heights = sorted([z for v, z in band if abs(v-edge) < 0.014])
    return (edge, heights[len(heights) // 2])


def drawer(frame):
    cam = get_observation(["agentview"]).cameras["agentview"]
    cloud = mask_to_point_cloud(cam.depth_m > 0.0, "agentview", target_frame=frame)
    pts = []
    for p in cloud.points[::max(1, len(cloud.points) // 130000)]:
        x, y, z = float(p[0]), float(p[1]), float(p[2])
        if 0.08 < x < 0.99 and -0.55 < y < 0.57 and -0.24 < z < 0.49:
            pts.append((x, y, z))
    table = plane(pts)
    if table is None:
        return None
    high = [p for p in pts if p[1] > -0.055 and 0.138 < p[2]-table < 0.35]
    roof = plane(high)
    if roof is None:
        return None
    top = [p for p in high if abs(p[2]-roof) < 0.002]
    yaw, uc, face, width, depth = board(top)
    if not (0.13 < width < 0.48 and 0.10 < depth < 0.42):
        return None
    c, s = math.cos(yaw), math.sin(yaw)
    h = roof - table
    front = []
    for x, y, z in pts:
        u, v = c*x + s*y, c*y - s*x
        if abs(u-uc) < width*0.43 and face-depth*1.35-0.04 < v < face+0.012:
            front.append((u, v, z-table))
    span = min(0.049, width*0.19)
    shut = bar(front, uc, span, face-0.078, face-0.010, 0.70*h, 0.96*h)
    closed_v = face - 0.037
    if shut is not None:
        closed_v = shut[0]
    # The exposed drawer floor sets bounds for the middle handle search.
    inner = [p for p in front if p[1] < face-0.025 and 0.27*h < p[2] < 0.54*h]
    floor = plane(inner)
    floor_v = None
    if floor is not None:
        vs = sorted([v for u, v, z in inner if abs(z-floor) < 0.002])
        if len(vs) > 60 and vs[-1] - vs[0] > 0.022:
            floor_v = vs[len(vs) // 50]
    lower = closed_v - 1.2*depth
    upper = closed_v - 0.006
    if floor_v is not None:
        lower = floor_v - 0.087
        upper = min(upper, floor_v - 0.018)
    pull = bar(front, uc, span, lower, upper, 0.39*h, 0.625*h)
    if pull is not None:
        start_v, middle = pull
    elif floor_v is not None:
        start_v, middle = floor_v - (face-closed_v) - 0.015, h*0.5
    else:
        return None
    if not 0.0 < closed_v - start_v < 0.36:
        return None
    return (yaw, uc, start_v, closed_v, table+middle, roof)


def tool(frame, yaw, u, v, z, tilt, spin):
    c, s = math.cos(yaw), math.sin(yaw)
    a, b = (yaw+spin)*0.5, (yaw-spin)*0.5
    m = (math.pi+tilt)*0.5
    q = [math.cos(m)*math.cos(a), math.sin(m)*math.cos(b),
         math.sin(m)*math.sin(b), math.cos(m)*math.sin(a)]
    return Pose([c*u-s*v, s*u+c*v, z], q, frame)


def run():
    state = get_robot_state()
    frame = state.base_frame
    scene = drawer(frame)
    if scene is None:
        return "unresolved drawer geometry"
    yaw, uc, edge, closed, z, roof = scene
    approach = edge - 0.052
    high = roof + 0.044
    initial = state.joint_positions["primary"]
    # Point the fingers down and into the cabinet so the palm clears the upper pull.
    chosen = None
    cost = 1000.0
    for tilt, offset in [(0.61, 0.0), (0.45, -0.014), (0.78, -0.022)]:
        u = uc + offset
        for spin in [math.pi*0.5, -math.pi*0.5]:
            entry = solve_ik(tool(frame, yaw, u, approach, high, tilt, spin), seed_joints=initial)
            if not entry.ok:
                continue
            low = solve_ik(tool(frame, yaw, u, approach, z, tilt, spin), seed_joints=entry.joint_positions)
            if not low.ok:
                continue
            end = solve_ik(tool(frame, yaw, u, closed, z, tilt, spin), seed_joints=low.joint_positions)
            if not end.ok:
                continue
            score = 0.0
            for i in range(7):
                score += (entry.joint_positions[i]-initial[i])**2
                score += (low.joint_positions[i]-entry.joint_positions[i])**2
                score += (end.joint_positions[i]-low.joint_positions[i])**2
            if score < cost:
                chosen = (u, tilt, spin, entry.joint_positions)
                cost = score
        if chosen is not None:
            break
    if chosen is None:
        return "no reachable push"
    u, tilt, spin, first = chosen
    grip = close_gripper()
    spent = grip.steps_executed
    if grip.terminated or grip.truncated:
        return "stopped at closure"
    waypoints = [(approach, high), (approach, (high+z)*0.5), (approach, z)]
    count = int(math.ceil((closed - 0.010 - approach) / 0.017))
    for i in range(1, count+1):
        waypoints.append((approach + (closed-0.010-approach)*i/count, z))
    waypoints.append((closed+0.002, z))
    waypoints.append((closed-0.060, z))
    for i in range(len(waypoints)):
        v, height = waypoints[i]
        goal = tool(frame, yaw, u, v, height, tilt, spin)
        joints = first
        if i > 0:
            ik = solve_ik(goal, seed_joints=get_robot_state().joint_positions["primary"])
            if not ik.ok:
                return "unreachable waypoint"
            joints = ik.joint_positions
        limit = 360 if i == 0 else (155 if i < 3 else 70)
        if spent >= 2190:
            return "step budget"
        motion = move_to_joints(joints, tolerance=0.008, max_steps=min(limit, 2190-spent), track_path=True)
        spent += motion.steps_executed
        if motion.terminated or motion.truncated:
            return "terminal"
        current = get_robot_state().end_effector_poses["primary"].position
        delta = math.sqrt(sum([(current[j]-goal.position[j])**2 for j in range(3)]))
        if delta > 0.026 and i < len(waypoints)-2:
            return "push path obstructed"
    return "push and withdrawal complete"


result = run()
