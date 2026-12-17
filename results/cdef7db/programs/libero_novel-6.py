import math


def plane(points, low, high, stride):
    # Find the most densely sampled horizontal surface in the given interval.
    histogram = {}
    best = 0
    layer = 0
    for p in points[::stride]:
        z = float(p[2])
        if low < z < high and 0.13 < p[0] < 0.96 and abs(p[1]) < 0.55:
            k = int((z + 1.0) * 500)
            for key in [k - 1, k, k + 1]:
                n = histogram.get(key, 0) + 1
                histogram[key] = n
                if n > best:
                    layer = key
                    best = n
    if best < 8:
        return None
    center = (layer + 0.5) / 500 - 1.0
    flat = []
    for p in points[::stride]:
        z = float(p[2])
        if abs(z - center) < 0.0032 and 0.13 < p[0] < 0.96 and abs(p[1]) < 0.55:
            flat.append([float(p[0]), float(p[1]), z])
    if len(flat) < 8:
        return None
    return flat


def median(values):
    return sorted(values)[len(values) // 2]


def center(points):
    return [median([p[i] for p in points]) for i in range(3)]


def project(mask):
    return mask_to_point_cloud(mask, "agentview", target_frame="robot_base").points


def rectangle(points):
    # Estimate the principal edges directly from the footprint of the lid.
    area = 1.0
    cut = len(points) // 200
    answer = None
    for i in range(-22, 23):
        a = i * math.pi / 90.0
        c = math.cos(a)
        s = math.sin(a)
        xs = sorted([c * p[0] + s * p[1] for p in points])
        ys = sorted([c * p[1] - s * p[0] for p in points])
        dx = xs[-1-cut] - xs[cut]
        dy = ys[-1-cut] - ys[cut]
        if dx * dy < area:
            area = dx * dy
            u = 0.5 * (xs[cut] + xs[-1-cut])
            v = 0.5 * (ys[cut] + ys[-1-cut])
            if dy > dx:
                a = a + math.pi * 0.5
            answer = [c * u - s * v, s * u + c * v, a, min(dx, dy), max(dx, dy)]
    return answer


def survey():
    cam = get_observation(["agentview"]).cameras["agentview"]
    rgb = cam.rgb
    scale = 1.0
    if float(rgb[rgb.shape[0] * 3 // 4, rgb.shape[1] // 2, 0]) <= 1.0:
        scale = 255.0
    r = rgb[:, :, 0] * scale
    g = rgb[:, :, 1] * scale
    b = rgb[:, :, 2] * scale
    wood = (r > 155) * (r > g + 5) * (g > b + 4)
    table = plane(project(wood), -0.22, 0.25, 25)
    if table is None:
        return None
    base = median([p[2] for p in table])
    dark_wood = (r > 25) * (r < 105) * (r > g + 2) * (g > b + 2)
    roof = plane(project(dark_wood), base + 0.105, base + 0.36, 2)
    if roof is None:
        return None
    cabinet = center(roof)
    chocolate = (r < 165) * (r > g + 15) * (g > b + 4)
    lid = plane(project(chocolate), base + 0.010, base + 0.065, 1)
    if lid is None:
        return None
    seed = center(lid)
    package = (r < 172) * (r > b - 9) * (g < 160)
    top = []
    for p in project(package):
        if abs(p[2] - seed[2]) < 0.002 and (p[0]-seed[0])**2 + (p[1]-seed[1])**2 < 0.063**2:
            top.append([float(p[0]), float(p[1])])
    if len(top) < 20:
        return None
    box = rectangle(top)
    if box is None or box[3] < 0.015 or box[3] > 0.076 or box[4] > 0.124:
        return None
    return [base, box, seed[2] - base, cabinet]


def hand():
    return get_robot_state().end_effector_poses["primary"].position


def down(x, y, z, yaw):
    return Pose([x, y, z], [0.0, math.cos(0.5*yaw), math.sin(0.5*yaw), 0.0], "robot_base")


def wrist(x, y, z, angle):
    q = get_robot_state().joint_positions["primary"]
    best = None
    cost = 1000
    for a in [angle, angle + math.pi]:
        ik = solve_ik(down(x, y, z, a), seed_joints=q)
        if ik.ok:
            d = sum([(float(q[i])-float(ik.joint_positions[i]))**2 for i in range(7)])
            if d < cost:
                cost = d
                best = a
    return best


def account(state, outcome):
    state[0] -= int(outcome.steps_executed)
    if outcome.terminated or outcome.truncated or state[0] < 2:
        state[1] = True


def move(state, x, y, z, yaw, tight=False):
    target = [x, y, z]
    tol = 0.004 if tight else 0.011
    for i in range(2):
        if state[1]:
            return False
        res = move_to_pose(down(target[0], target[1], target[2], yaw),
                           tolerance=tol, max_steps=min(170, state[0]), track_path=True)
        account(state, res)
        if state[1]:
            return False
        p = hand()
        err = [x - float(p[0]), y - float(p[1]), z - float(p[2])]
        if max([abs(v) for v in err]) < (0.003 if tight else 0.012):
            return True
        if res.steps_executed == 0:
            return False
        if tight and max([abs(v) for v in err]) < 0.011:
            target = [target[j] + 0.7 * err[j] for j in range(3)]
    return max([abs(v) for v in err]) < (0.006 if tight else 0.02)


def grip(state, close):
    if state[1] or state[0] < 60:
        return False
    if close:
        res = close_gripper()
    else:
        res = open_gripper()
    account(state, res)
    return not state[1]


def finger_geometry(yaw):
    # Observe the open tips while the hand is clear of the package.
    p = hand()
    x, y, z = float(p[0]), float(p[1]), float(p[2])
    cam = get_observation(["agentview"]).cameras["agentview"]
    cloud = mask_to_point_cloud(cam.depth_m > 0, "agentview", target_frame="robot_base")
    nearby = crop_point_cloud(cloud, [x-0.07, y-0.07, z-0.023], [x+0.07, y+0.07, z+0.021])
    c, s = math.cos(yaw), math.sin(yaw)
    across = []
    along = []
    for point in nearby.points:
        u = abs(c*(point[0]-x) + s*(point[1]-y))
        v = abs(c*(point[1]-y) - s*(point[0]-x))
        if u < 0.019 and 0.03 < v < 0.064:
            across.append(z - float(point[2]))
        if v < 0.019 and 0.03 < u < 0.064:
            along.append(z - float(point[2]))
    rotate = len(along) > max(25, 3 * len(across))
    tips = along if rotate else across
    depth = 0.009
    if len(tips) > 24:
        depth = max(0.007, min(0.016, sorted(tips)[-1-len(tips)//50]))
    return [depth, rotate]


def destination(cab, yaw, h):
    x, y, top = cab
    radius = math.sqrt(x*x + y*y)
    for inset in [0.021, 0.035, 0.050]:
        a, b = x*(1-inset/radius), y*(1-inset/radius)
        for extra in [0.059, 0.037]:
            ik = solve_ik(down(a, b, top+h+extra, yaw))
            if ik.ok and solve_ik(down(a, b, top+h+0.009, yaw), seed_joints=ik.joint_positions).ok:
                return [a, b, top+h+extra, top+h+0.009]
    return None


def place_pudding():
    state = [2200, False]
    for attempt in range(2):
        scene = survey()
        if scene is None:
            return "no geometry"
        base, box, height, cabinet = scene
        x, y, angle = box[0], box[1], box[2]
        hover = base + max(0.126, height+0.093)
        yaw = wrist(x, y, hover, angle)
        if yaw is None or not grip(state, False):
            return "approach unavailable"
        if not move(state, x, y, hover, yaw):
            return "approach stopped"
        tip, rotate = finger_geometry(yaw)
        if rotate:
            yaw = wrist(x, y, hover, angle+math.pi/2)
            if yaw is None or not move(state, x, y, hover, yaw):
                return "alignment stopped"
        h = max(tip + 0.0026, height*0.55, 0.0118) - 0.002*attempt
        goal = destination(cabinet, yaw, h)
        if goal is None:
            return "top unreachable"
        if not move(state, x, y, base+height+0.034, yaw, True):
            return "pregrasp stopped"
        if not move(state, x, y, base+h, yaw, True):
            return "descent stopped"
        if not grip(state, True):
            return "closure stopped"
        if not move(state, x, y, base+h+0.074, yaw):
            return "lift stopped"
        if float(get_robot_state().gripper_positions["primary"]) < 0.10:
            if not grip(state, False) or not move(state, x, y, hover+0.095, yaw):
                return "empty"
            continue
        a, b, transit, release = goal
        if not move(state, x, y, transit, yaw):
            return "clearance stopped"
        if not move(state, (x+a)/2, (y+b)/2, transit, yaw):
            return "carry stopped"
        if not move(state, a, b, transit, yaw):
            return "above cabinet stopped"
        if not move(state, a, b, release, yaw, True):
            return "lower stopped"
        if grip(state, False):
            move(state, a, b, transit, yaw)
        return "release commanded"
    return "missed"


result = place_pudding()
