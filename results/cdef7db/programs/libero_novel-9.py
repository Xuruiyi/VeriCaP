import math


def quantile(values, fraction):
    a = sorted(values)
    return a[int(fraction * (len(a) - 1))]


def bounds(points, axis, trim):
    a = sorted([p[axis] for p in points])
    i = int(trim * len(a))
    return a[i], a[len(a) - 1 - i]


def middle(points, trim):
    a, b = bounds(points, 0, trim)
    c, d = bounds(points, 1, trim)
    return [(a+b)*0.5, (c+d)*0.5]


def near(p, c, radius):
    return (p[0]-c[0])**2 + (p[1]-c[1])**2 <= radius**2


def groups(points, size):
    bins = {}
    for p in points:
        key = (int(p[0]/size), int((p[1]+1)/size))
        if key not in bins:
            bins[key] = []
        bins[key].append(p)
    used = {}
    out = []
    for key in bins:
        if key not in used:
            used[key] = True
            cells = [key]
            part = []
            for cell in cells:
                for p in bins[cell]:
                    part.append(p)
                for dx in [-1, 0, 1]:
                    for dy in [-1, 0, 1]:
                        k = (cell[0]+dx, cell[1]+dy)
                        if k in bins and k not in used:
                            used[k] = True
                            cells.append(k)
            if len(part) >= 4:
                out.append(part)
    return out


def largest(parts):
    best = []
    for part in parts:
        if len(part) > len(best):
            best = part
    return best


def footprint(points, long_side):
    best = 10.0
    angle = 0.0
    center = middle(points, 0.01)
    sample = points[::max(1, len(points)//800)]
    for k in range(-15, 16):
        a = k * math.pi / 60.0
        u, v = math.cos(a), math.sin(a)
        x = sorted([u*p[0]+v*p[1] for p in sample])
        y = sorted([u*p[1]-v*p[0] for p in sample])
        i = int(0.004*len(x))
        j = len(x)-1-i
        width, depth = x[j]-x[i], y[j]-y[i]
        score = width*depth*(1.0+0.03*abs(a))
        if score < best:
            best = score
            angle = a
            if long_side and depth > width:
                if a > 0:
                    angle = a-math.pi/2
                else:
                    angle = a+math.pi/2
            cx, cy = (x[i]+x[j])/2, (y[i]+y[j])/2
            center = [u*cx-v*cy, u*cy+v*cx]
    return center, angle


def project(mask):
    raw = mask_to_point_cloud(mask, 'agentview', target_frame='robot_base').points
    points = []
    for i in range(0, len(raw), max(1, len(raw)//165000)):
        x, y, z = float(raw[i][0]), float(raw[i][1]), float(raw[i][2])
        if 0.105 < x < 0.81 and abs(y) < 0.425 and -0.32 < z < 0.39:
            points.append((x, y, z))
    return points


def scene():
    cam = get_observation(['agentview']).cameras['agentview']
    points = project(cam.depth_m > 0)
    if len(points) < 100:
        return None
    heights = {}
    peak = 0
    floor = 0.0
    for p in points:
        h = int((p[2]+0.5)*500)
        if h not in heights:
            heights[h] = 0
        heights[h] += 1
        if heights[h] > peak:
            peak = heights[h]
            floor = p[2]
    floor = quantile([p[2] for p in points if abs(p[2]-floor) < 0.003], 0.5)
    rgb = cam.rgb
    scale = 255.0
    if float(rgb[len(rgb)//3, len(rgb[0])//2, 0]) > 1.0:
        scale = 1.0
    r = rgb[:, :, 0] * scale
    g = rgb[:, :, 1] * scale
    b = rgb[:, :, 2] * scale
    red = project((r > 35.0) * (r > 1.55*g) * (b < 0.85*r))
    white = project((b > 67.0) * (b > 0.80*r) * (g > 0.78*r))
    objects = [p for p in points if 0.0035 < p[2]-floor < 0.21]
    upper = largest(groups([p for p in red if 0.059 < p[2]-floor < 0.195], 0.011))
    if len(upper) < 4:
        upper = largest(groups([p for p in objects if 0.095 < p[2]-floor < 0.185], 0.007))
    if len(upper) < 4:
        return None
    m = middle(upper, 0.03)
    carton = [p for p in objects if near(p, m, 0.062) and p[2]-floor > 0.054]
    if len(carton) < 4:
        return None
    top = quantile([p[2] for p in carton], 0.992)
    ridge = [p for p in carton if p[2] > top-0.005]
    milk, ma = footprint(carton, False)
    if len(ridge) >= 4:
        crown = middle(ridge, 0.025)
        milk = [0.85*crown[0]+0.15*milk[0], 0.65*crown[1]+0.35*milk[1]]

    white_parts = groups([p for p in white if 0.001 < p[2]-floor < 0.043 and not near(p, milk, 0.052)], 0.009)
    plate_points = []
    for part in white_parts:
        x0, x1 = bounds(part, 0, 0.01)
        y0, y1 = bounds(part, 1, 0.01)
        if 0.050 < x1-x0 < 0.22 and 0.050 < y1-y0 < 0.22 and len(part) > len(plate_points):
            plate_points = part
    if len(plate_points) < 4:
        return None
    plate = middle(plate_points, 0.01)
    a, b = bounds(plate_points, 0, 0.01)
    c, d = bounds(plate_points, 1, 0.01)
    radius = max(b-a, d-c)/2 + 0.009
    dish = [p[2] for p in plate_points if near(p, plate, 0.028)]
    plate_z = floor+0.006
    if len(dish) > 3:
        plate_z = quantile(dish, 0.5)
    other = [p for p in objects if not near(p, milk, 0.051) and not near(p, plate, radius)]
    rails = [p for p in other if 0.034 < p[2]-floor < 0.104]
    if len(rails) < 8:
        return None
    tray = middle(rails, 0.014)
    sub = [p[2] for p in other if near(p, tray, 0.042) and p[2]-floor < 0.04]
    tray_z = floor+0.014
    if len(sub) > 3:
        tray_z = quantile(sub, 0.5)

    # Find the small flat package, rejecting rails and the tray floor.
    butter = []
    best = 0.0
    for part in groups([p for p in other if p[2]-floor < 0.106], 0.006):
        x0, x1 = bounds(part, 0, 0.01)
        y0, y1 = bounds(part, 1, 0.01)
        w, h = max(x1-x0, y1-y0), min(x1-x0, y1-y0)
        if 0.030 < w < 0.123 and 0.014 < h < 0.090 and not near(middle(part, 0.01), tray, 0.070):
            high = quantile([p[2] for p in part], 0.96) - floor
            if 0.008 < high < 0.052:
                score = len(part)
                center = middle(part, 0.02)
                for p in red:
                    if near(p, center, 0.035):
                        score += 2
                if score > best:
                    butter = part
                    best = score
    if len(butter) < 4:
        bright = largest(groups([p for p in red if 0.007 < p[2]-floor < 0.048 and not near(p, milk, 0.056) and not near(p, plate, radius) and not near(p, tray, 0.074)], 0.009))
        if len(bright) >= 4:
            center = middle(bright, 0.01)
            butter = [p for p in other if near(p, center, 0.048) and p[2]-floor < 0.049]
    if len(butter) < 4:
        return None
    bt = quantile([p[2] for p in butter], 0.94)
    lid = [p for p in butter if p[2] > bt-0.004]
    if len(lid) < 4:
        lid = butter
    pack, ba = footprint(lid, True)
    return [floor, pack, bt, ba, plate, plate_z, milk, top, ma, tray, tray_z]


def tcp():
    return get_robot_state().end_effector_poses['primary']


def record(status, action):
    status[0] -= action.steps_executed
    if action.terminated or action.truncated or status[0] <= 0:
        status[1] = True
    return action.ok


def jaws(status, opened):
    if status[1] or status[0] < 60:
        return False
    if opened:
        record(status, open_gripper())
    else:
        record(status, close_gripper())
    if status[1]:
        return False
    gap = float(get_robot_state().gripper_positions['primary'])
    if opened:
        return gap >= 0.72
    return gap > 0.095


def orient(yaw, lean):
    c, s = math.cos(yaw/2), math.sin(yaw/2)
    a, b = math.cos(lean/2), math.sin(lean/2)
    return [-b*s, a*c, a*s, -b*c]


def reach(status, xy, z, yaw, leans, tolerance):
    if status[1] or status[0] < 5:
        return False
    state = get_robot_state()
    joints = state.joint_positions['primary']
    goal = [xy[0], xy[1], z]
    for lean in leans:
        candidate = None
        best = 100.0
        for turn in [0.0, math.pi]:
            rotation = orient(yaw+turn, lean)
            target = Pose(goal, rotation, state.base_frame)
            ik = solve_ik(target, seed_joints=joints)
            if ik.ok:
                distance = max([abs(float(ik.joint_positions[i])-float(joints[i])) for i in range(7)])
                if distance < best:
                    candidate = ik.joint_positions
                    best = distance
                if distance < 1.35:
                    break
        if candidate is not None:
            for attempt in range(2):
                if status[1] or status[0] < 4:
                    return False
                act = move_to_joints(candidate, tolerance=0.005, max_steps=min(status[0], 105), track_path=True)
                record(status, act)
                if status[1]:
                    return False
                pos = tcp().position
                error = sum([(float(pos[i])-goal[i])**2 for i in range(3)])
                if error < tolerance**2:
                    return True
                if act.steps_executed < 2 or error < 0.00015:
                    break
            return False
    return False


def transfer(status, item, start, top, angle, finish, support, floor, yaw0):
    milk = item == 'milk'
    yaw = yaw0 + angle
    hold = max(0.0135, min(0.024, (top-floor)*0.60))
    if milk:
        hold = max(0.045, top-floor-0.037)
    straight = [0.0, 0.12, -0.12, 0.24, -0.24]
    carry = hold + 0.117
    if not jaws(status, True):
        return False
    if not reach(status, start, floor+carry, yaw, straight, 0.012):
        return False
    held = False
    for trial in range(2):
        if trial > 0:
            if not jaws(status, True):
                return False
            if not reach(status, start, floor+carry, yaw, straight, 0.012):
                return False
            if milk:
                hold -= 0.005
            else:
                fresh = scene()
                if fresh is not None and near(fresh[1], start, 0.08):
                    start = fresh[1]
                    yaw = yaw0 + fresh[3]
                hold = max(0.009, hold-0.0035)
        if not reach(status, start, floor+hold+0.041, yaw, straight, 0.008):
            return False
        if not reach(status, start, floor+hold, yaw, straight, 0.006):
            pos = tcp().position
            if abs(float(pos[2])-floor-hold) > 0.008 or not near(pos, start, 0.005):
                return False
        if jaws(status, False):
            hold = float(tcp().position[2])-floor
            if not reach(status, start, floor+hold+0.041, yaw, straight, 0.009):
                return False
            if float(get_robot_state().gripper_positions['primary']) > 0.11:
                if not reach(status, start, floor+carry, yaw, straight, 0.010):
                    return False
                if float(get_robot_state().gripper_positions['primary']) > 0.11:
                    held = True
                    break
    if not held:
        return False
    above = floor+carry
    place = support+hold+0.013
    if milk:
        place = support+hold+0.005
    oblique = [0.0, 0.14, 0.28, 0.41, -0.14]
    if milk:
        oblique = straight
    midpoint = [(start[0]+finish[0])/2, (start[1]+finish[1])/2]
    if not near(start, finish, 0.19):
        if not reach(status, midpoint, above, yaw, oblique, 0.012):
            return False
    if not reach(status, finish, above, yaw, oblique, 0.012):
        if not reach(status, finish, above-0.034, yaw, oblique, 0.012):
            return False
    if not reach(status, finish, place+0.035, yaw, oblique, 0.009):
        return False
    if not reach(status, finish, place, yaw, oblique, 0.008):
        pos = tcp().position
        if not near(pos, finish, 0.01) or abs(float(pos[2])-place) > 0.013:
            return False
    if not jaws(status, True):
        return False
    return reach(status, finish, above, yaw, oblique, 0.014)


def perform():
    observed = scene()
    if observed is None:
        return 'scene incomplete'
    floor, pack, bt, ba, plate, plate_z, milk, mt, ma, tray, tray_z = observed
    q = tcp().quaternion_wxyz
    # The open fingers at the initial pose span the image horizontally.
    base = math.pi*0.5*round(4*math.atan2(float(q[2]),float(q[1]))/math.pi)
    status = [2200, False]
    if not transfer(status, 'butter', pack, bt, ba, plate, plate_z, floor, base):
        return ['butter', status[0]]
    transfer(status, 'milk', milk, mt, ma, tray, tray_z, floor, base)
    return ['milk', status[0]]


result = perform()
