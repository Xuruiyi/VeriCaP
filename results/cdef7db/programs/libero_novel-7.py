import math


def d2(p, q):
    return (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2


def quant(values, f):
    return sorted(values)[int(f * (len(values) - 1))]


def close_points(points, center, radius):
    return [p for p in points if d2(p, center) <= radius * radius]


def mean_xy(points):
    return [sum([p[0] for p in points]) / len(points),
            sum([p[1] for p in points]) / len(points)]


def dense_region(points, radius):
    best = []
    for i in range(0, len(points), max(1, len(points) // 45)):
        group = close_points(points, points[i], radius)
        if len(group) > len(best):
            best = group
    if best:
        best = close_points(points, mean_xy(best), radius)
    return best


def read_scene():
    cam = get_observation(["agentview"]).cameras["agentview"]
    rgb = cam.rgb
    depth = cam.depth_m
    k = cam.intrinsics
    height, width = int(rgb.shape[0]), int(rgb.shape[1])
    stride = max(1, width // 380)
    scale = 255.0
    for v in range(0, height, 20):
        if float(rgb[v, width // 2, 0]) > 1.0:
            scale = 1.0
    dx, dy, dz = cam.camera_pose.position
    w, a, b, c = cam.camera_pose.quaternion_wxyz
    xx, xy, xz = 1-2*(b*b+c*c), 2*(a*b-c*w), 2*(a*c+b*w)
    yx, yy, yz = 2*(a*b+c*w), 1-2*(a*a+c*c), 2*(b*c-a*w)
    zx, zy, zz = 2*(a*c-b*w), 2*(b*c+a*w), 1-2*(a*a+b*b)
    points = []
    levels = {}
    for v in range(height // 7, height, stride):
        sy = (v - k[1, 2]) / k[1, 1]
        for u in range(width // 14, 13 * width // 14, stride):
            dep = float(depth[v, u])
            if not 0.05 < dep < 3.0:
                continue
            sx = (u - k[0, 2]) / k[0, 0]
            x = float(dx + dep * (xx * sx + xy * sy + xz))
            y = float(dy + dep * (yx * sx + yy * sy + yz))
            z = float(dz + dep * (zx * sx + zy * sy + zz))
            if x < 0.095 or x > 0.84 or abs(y) > 0.5:
                continue
            key = int(round(500 * z))
            levels[key] = levels.get(key, 0) + 1
            r = scale * float(rgb[v, u, 0])
            g = scale * float(rgb[v, u, 1])
            blue = scale * float(rgb[v, u, 2])
            red = r > 23 and r > 1.72*g and r > 1.52*blue and blue >= 0.78*g - 3
            light = g > 110 and r > 110 and r < 1.36*g and blue > 0.30*r
            points.append([x, y, z, red, light])
    table = 0.0
    count = 0
    for key in levels:
        if levels[key] > count:
            count = levels[key]
            table = key * 0.002
    return points, table


def find_plate(points, table):
    light = [p for p in points if p[4] and table+0.0005 < p[2] < table+0.035]
    plate = dense_region(light, 0.083)
    if len(plate) < 18:
        return None
    center = mean_xy(plate)
    middle = close_points(plate, center, 0.026)
    if not middle:
        middle = plate
    return [center[0], center[1], quant([p[2] for p in middle], 0.5)]


def fit_rim(points):
    x, y = mean_xy(points)
    uu, vv, uv, ur, vr = 0.0, 0.0, 0.0, 0.0, 0.0
    for p in points:
        u, v = p[0] - x, p[1] - y
        uu += u*u
        vv += v*v
        uv += u*v
        ur += u*(u*u+v*v)
        vr += v*(u*u+v*v)
    det = uu*vv - uv*uv
    if det < 0.000000001:
        return None
    cx = x + (ur*vv-vr*uv)/(2*det)
    cy = y + (vr*uu-ur*uv)/(2*det)
    radius = quant([math.sqrt(d2(p, [cx, cy])) for p in points], 0.63)
    return [cx, cy, radius]


def find_cup(points, table):
    colored = [p for p in points if p[3] and table+0.012 < p[2] < table+0.19]
    cup = dense_region(colored, 0.058)
    if len(cup) < 12:
        return None
    approx = mean_xy(cup)
    local = [p for p in close_points(points, approx, 0.074)
             if table+0.045 < p[2] < table+0.19]
    if len(local) < 16:
        return None
    top = quant([p[2] for p in local], 0.993)
    rim = [p for p in local if top-0.004 < p[2] < top+0.003]
    if len(rim) < 7:
        return None
    circle = fit_rim(rim)
    if circle is None:
        return None
    ring = [p for p in rim if abs(math.sqrt(d2(p, circle)) - circle[2]) < 0.004]
    if len(ring) >= 9:
        refined = fit_rim(ring)
        if refined is not None:
            circle = refined
    x, y, radius = circle
    if not 0.021 < radius < 0.063 or top < table+0.073:
        return None
    handle = [p for p in colored if (radius+0.011)**2 < d2(p, circle) < (radius+0.060)**2
              and p[2] < top-0.006]
    hx, hy = 0.0, -1.0
    if len(handle) >= 4:
        ax, ay = mean_xy(handle)
        norm = math.sqrt((ax-x)**2 + (ay-y)**2)
        if norm > 0.022:
            hx, hy = (ax-x)/norm, (ay-y)/norm
    return [x, y, top, radius, hx, hy]


def select_pick(cup, plate, table, points, attempt):
    x, y, top, radius, hx, hy = cup
    obstacles = []
    carry = 0.146
    for p in points:
        if table+0.023 < p[2] < table+0.19 and d2(p, cup) > (radius+0.009)**2:
            if (p[0]-x)*hx + (p[1]-y)*hy > radius and d2(p, cup) < (radius+0.062)**2:
                if abs((p[0]-x)*hy-(p[1]-y)*hx) < 0.018:
                    continue
            obstacles.append(p)
            carry = max(carry, p[2] - table + 0.037)
    options = []
    body = [0.0, 0.0, -hy, hx, 0.024, "body"]
    wall1 = [-hy*(radius-0.003), hx*(radius-0.003), -hy, hx, 0.021, "wall"]
    wall2 = [hy*(radius-0.003), -hx*(radius-0.003), hy, -hx, 0.021, "wall"]
    wall3 = [-hx*(radius-0.003), -hy*(radius-0.003), -hx, -hy, 0.021, "wall"]
    handle = [hx*(radius+0.021), hy*(radius+0.021), -hy, hx, 0.037, "handle"]
    if attempt == 0:
        if radius <= 0.038:
            options.append(body)
        options = options + [wall1, wall2, wall3, handle]
    elif attempt == 1:
        if radius <= 0.038:
            options = [wall1, wall2, wall3, handle]
        elif radius < 0.042:
            options = [body, handle]
        else:
            options = [handle]
    else:
        options = [handle]
    state = get_robot_state()
    current = state.joint_positions["primary"]
    for opt in options:
        ox, oy, ax, ay, dep, mode = opt
        pick = [x+ox, y+oy, top-dep]
        drop = [plate[0]+ox, plate[1]+oy, top-dep+plate[2]-table+0.006]
        clear = True
        for p in obstacles:
            if p[2] < pick[2]-0.023:
                continue
            for ref in [pick, drop]:
                ux, uy = p[0]-ref[0], p[1]-ref[1]
                if abs(ux*ax+uy*ay) < 0.065 and abs(ux*ay-uy*ax) < 0.024:
                    clear = False
        if not clear:
            continue
        best = None
        cost = 10000.0
        for roll in [0.0, math.pi]:
            yaw = math.atan2(ay, ax) + 0.5*math.pi + roll
            q = [0.0, math.cos(yaw/2), math.sin(yaw/2), 0.0]
            seed = current
            distance = 0.0
            reachable = True
            high = pick[2]+carry
            for waypoint in [[pick[0], pick[1], high], pick,
                             [pick[0], pick[1], high], [drop[0], drop[1], high], drop]:
                ik = solve_ik(Pose(waypoint, q, state.base_frame), seed_joints=seed)
                if not ik.ok:
                    reachable = False
                    break
                distance += sum([(float(ik.joint_positions[j])-float(seed[j]))**2 for j in range(7)])
                seed = ik.joint_positions
            if reachable and distance < cost:
                best = [pick, drop, high, q, mode]
                cost = distance
        if best is not None:
            return best
    return None


def account(budget, action):
    budget[0] -= int(action.steps_executed)
    if action.terminated or action.truncated:
        budget[1] = True
    return not budget[1] and budget[0] > 10


def move(budget, xyz, q, fine=False):
    if budget[1] or budget[0] < 15:
        return False
    state = get_robot_state()
    target = Pose(xyz, q, state.base_frame)
    for trial in range(2):
        tol = 0.005 if fine else 0.009
        action = move_to_pose(target, tolerance=tol, max_steps=min(155, budget[0]), track_path=True)
        if not account(budget, action):
            return False
        tcp = get_robot_state().end_effector_poses["primary"]
        delta = [xyz[i]-float(tcp.position[i]) for i in range(3)]
        err = math.sqrt(sum([v*v for v in delta]))
        alignment = abs(sum([float(tcp.quaternion_wxyz[i])*q[i] for i in range(4)]))
        if err < (0.0038 if fine else 0.008) and alignment > 0.999:
            return True
        if err < 0.016:
            target = Pose([xyz[i]+delta[i]*0.8 for i in range(3)], q, state.base_frame)
        elif action.steps_executed == 0:
            return False
    return False


def gripper(budget, opened):
    if budget[1] or budget[0] < 60:
        return False
    if opened:
        action = open_gripper()
    else:
        action = close_gripper()
    return account(budget, action)


def transfer():
    budget = [2195, False]
    points, table = read_scene()
    plate = find_plate(points, table)
    if plate is None:
        return "plate not visible"
    for attempt in range(3):
        if budget[0] < 410 or budget[1]:
            break
        cup = find_cup(points, table)
        if cup is None:
            return "cup not visible"
        plan = select_pick(cup, plate, table, points, attempt)
        if plan is None:
            return "no clear reach"
        pick, drop, high, q, mode = plan
        x, y, z = pick
        if not gripper(budget, True):
            break
        if not move(budget, [x, y, high], q):
            break
        if not move(budget, [x, y, z+0.065], q, True):
            break
        if not move(budget, [x, y, z+0.029], q, True):
            break
        entered = move(budget, pick, q, True)
        retained = False
        if entered:
            if not gripper(budget, False):
                break
            width = float(get_robot_state().gripper_positions["primary"])
            if width > 0.016:
                if not move(budget, [x, y, z+0.035], q):
                    break
                if not move(budget, [x, y, z+0.072], q):
                    break
                after, surface = read_scene()
                red = [p for p in close_points(after, cup, 0.102)
                       if p[3] and table+0.005 < p[2] < table+0.27]
                if len(red) >= 7:
                    base = quant([p[2] for p in red], 0.085)
                    retained = base > table+0.046
                    if retained:
                        drop[2] += min(0.017, max(0.0, table+0.078-base))
                else:
                    retained = float(get_robot_state().gripper_positions["primary"]) > 0.035
        if not retained:
            if not gripper(budget, True):
                break
            if not move(budget, [x, y, high], q):
                break
            if not move(budget, [x-0.075, y, high+0.035], q):
                break
            points, table = read_scene()
            continue
        for zz in [z+0.115, high]:
            if not move(budget, [x, y, zz], q):
                return "lift stopped"
        intervals = max(2, int(math.ceil(math.sqrt(d2(pick, drop))/0.047)))
        for i in range(1, intervals+1):
            t = i/intervals
            if not move(budget, [x+(drop[0]-x)*t, y+(drop[1]-y)*t, high], q):
                return "transfer stopped"
        for h in [0.100, 0.050, 0.020, 0.0]:
            if not move(budget, [drop[0], drop[1], drop[2]+h], q, h == 0.0):
                if h > 0.020 or budget[1]:
                    return "descent stopped"
                break
        if not gripper(budget, True):
            break
        move(budget, [drop[0], drop[1], drop[2]+0.082], q)
        return ["released", mode, 2195-budget[0]]
    return ["stopped", 2195-budget[0]]


result = transfer()
