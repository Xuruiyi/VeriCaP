import math

CAMERA = "agentview"
PITCH = .013


def wrist():
    return get_robot_state().end_effector_poses["primary"]


def projection(view):
    matrix = view.camera_pose.as_matrix()
    k = view.intrinsics
    return matrix, float(k[0, 0]), float(k[1, 1]), float(k[0, 2]), float(k[1, 2])


def point_at(proj, row, col, depth):
    matrix, fx, fy, cx, cy = proj
    x = (col - cx) * depth / fx
    y = (row - cy) * depth / fy
    return tuple(float(matrix[i][0])*x + float(matrix[i][1])*y +
                 float(matrix[i][2])*depth + float(matrix[i][3]) for i in range(3))


def palette(pixel):
    r, g, b = float(pixel[0]), float(pixel[1]), float(pixel[2])
    if max(r, g, b) > 1.0:
        r, g, b = r/255., g/255., b/255.
    if .07 < r < .65 and r > 1.12*g and g > 1.20*b and r-b > .060:
        return 1
    if r > .58 and g > .55 and b > .49 and r-b < .17 and abs(r-g) < .11:
        return 2
    return 0


def scan(frame, plane=None):
    view = get_observation([CAMERA]).cameras[CAMERA]
    if view.camera_pose.frame != frame:
        return None, {}, {}
    proj = projection(view)
    height, width = view.depth_m.shape
    stride = 5
    dark, pale, levels = [], [], {}
    for row in range(0, height, stride):
        for col in range(0, width, stride):
            kind = palette(view.rgb[row, col])
            if kind == 0:
                continue
            depth = float(view.depth_m[row, col])
            if not 0.0 < depth < 3.0:
                continue
            p = point_at(proj, row, col, depth)
            if plane is not None and abs(p[2]-plane) > .012:
                continue
            if kind == 1:
                dark.append(p)
            else:
                pale.append(p)
                if plane is None:
                    band = int(round(p[2]/.006))
                    levels[band] = levels.get(band, 0) + 1
    if plane is None:
        if not levels:
            return None, {}, {}
        band = max(levels, key=lambda key: levels[key])
        table = [p[2] for p in pale if abs(p[2]-.006*band) < .009]
        plane = sorted(table)[len(table)//2]
    stains, clean = {}, {}
    for x, y, z in pale:
        if abs(z-plane) <= .009:
            key = (int(round(x/PITCH)), int(round(y/PITCH)))
            clean[key] = clean.get(key, 0) + 1
    for x, y, z in dark:
        if abs(z-plane) <= .012:
            key = (int(round(x/PITCH)), int(round(y/PITCH)))
            stains[key] = stains.get(key, 0) + 1
    return plane, stains, clean


def update(pending, stains, clean):
    out = {}
    for key in pending:
        if stains.get(key, 0) > 0 or clean.get(key, 0) < 2:
            out[key] = max(pending[key], stains.get(key, 0))
    for key in stains:
        if stains[key] >= 2:
            out[key] = stains[key]
    return out


def xy(key):
    return key[0]*PITCH, key[1]*PITCH


def distance(a, b):
    return math.sqrt((a[0]-b[0])**2 + (a[1]-b[1])**2)


def on_swath(p, a, b, radius):
    vx, vy = b[0]-a[0], b[1]-a[1]
    px, py = p[0]-a[0], p[1]-a[1]
    size = vx*vx + vy*vy
    t = min(1., max(0., (px*vx + py*vy)/size)) if size > .0000001 else 0.
    return (px-t*vx)**2 + (py-t*vy)**2 <= radius*radius


def stroke(points, origin, radius, reach):
    start = min(points, key=lambda key: distance(xy(key), origin))
    a = xy(start)
    nearby = [key for key in points if distance(xy(key), a) <= reach+radius]
    best, covered, gain = a, [], -1.
    for key in nearby:
        b = xy(key)
        length = distance(a, b)
        if length > reach:
            continue
        hit = [target for target in nearby if on_swath(xy(target), a, b, radius)]
        value = len(hit) - 4.*length
        if value > gain:
            best, covered, gain = b, hit, value
    return a, best, covered


def tool_bottom(frame, plane, pose):
    names = [CAMERA, "robot0_eye_in_hand"]
    obs = get_observation(names)
    samples = []
    for name in names:
        view = obs.cameras[name]
        if view.camera_pose.frame != frame:
            continue
        proj = projection(view)
        matrix, fx, fy, cx, cy = proj
        delta = [float(pose.position[i])-float(matrix[i][3]) for i in range(3)]
        optical = [sum(float(matrix[i][j])*delta[i] for i in range(3)) for j in range(3)]
        if optical[2] <= .015:
            continue
        row = int(cy + fy*optical[1]/optical[2])
        col = int(cx + fx*optical[0]/optical[2])
        h, w = view.depth_m.shape
        window = min(205, int(max(fx, fy)*.095/optical[2]))
        for r in range(max(0, row-window), min(h, row+window), 3):
            for c in range(max(0, col-window), min(w, col+window), 3):
                depth = float(view.depth_m[r, c])
                if not max(.001, optical[2]-.14) < depth < optical[2]+.14:
                    continue
                p = point_at(proj, r, c, depth)
                dz = p[2]-float(pose.position[2])
                if p[2] > plane+.032 and -.060 < dz < .052 and distance(p, pose.position) < .053:
                    samples.append(dz)
    if len(samples) < 12:
        return 0.
    low = sorted(samples)[len(samples)//12]
    return min(.038, max(-.054, low))


def command(xy_goal, z, quat, frame, bias, ticks, limit, contact=False):
    budget = min(limit, 1940-ticks[0])
    if budget < 1:
        return False
    desired = (xy_goal[0], xy_goal[1], z)
    target = Pose(tuple(desired[i]-bias[i] for i in range(3)), quat, frame)
    motion = move_to_pose(target, tolerance=.008, max_steps=budget)
    ticks[0] += motion.steps_executed
    actual = wrist()
    close_xy = distance(actual.position, desired) < (.026 if contact else .030)
    close_z = abs(float(actual.position[2])-z) < (.049 if contact else .024)
    aligned = abs(sum(float(actual.quaternion_wxyz[i])*quat[i] for i in range(4))) > .991
    return close_xy and close_z and aligned and (contact or motion.ok or
                                                 abs(float(actual.position[2])-z) < .014)


def traverse(a, b, z, quat, frame, bias, ticks):
    length = distance(a, b)
    if length < .007:
        return True
    pieces = max(1, int(math.ceil(length/.055)))
    for j in range(1, pieces+1):
        f = float(j)/pieces
        p = (a[0]+f*(b[0]-a[0]), a[1]+f*(b[1]-a[1]))
        if not command(p, z, quat, frame, bias, ticks, 36, True):
            return False
    return True


def park_at(park, z, quat, frame, bias, ticks):
    here = wrist().position
    if not command((float(here[0]), float(here[1])), z, quat, frame, bias, ticks, 65):
        return False
    command(park, z, quat, frame, bias, ticks, 82)
    return True


def entry():
    initial = wrist()
    frame = get_robot_state().base_frame
    if initial.frame != frame:
        return "wrist frame unresolved"
    plane, stains, clean = scan(frame)
    if plane is None:
        return "table unseen"
    pending = {key: stains[key] for key in stains if stains[key] >= 2 or
               any((key[0]+dx, key[1]+dy) in stains for dx, dy in
                   ((1, 0), (-1, 0), (0, 1), (0, -1)))}
    if not pending:
        return "no spill detected"
    ticks = [0]
    matrix = initial.as_matrix()
    yaw = math.atan2(float(matrix[1][0]), float(matrix[0][0]))
    quat = (0., math.cos(.5*yaw), math.sin(.5*yaw), 0.)
    bias = (0., 0., 0.)
    nearest = min(pending, key=lambda key: distance(xy(key), initial.position))
    start = xy(nearest)
    high = plane+.146
    approached = command(start, high, quat, frame, bias, ticks, 145)
    elevated = wrist()
    if not approached:
        aligned = abs(sum(float(elevated.quaternion_wxyz[i])*quat[i] for i in range(4))) > .996
        if not aligned or distance(elevated.position, start) > .036 or elevated.position[2] < plane+.095:
            high = plane+.115
            if not command(start, high, quat, frame, bias, ticks, 100):
                return "approach stopped"
            elevated = wrist()
    bias = tuple(max(-.048, min(.048, float(elevated.position[i])-v))
                 for i, v in enumerate((start[0], start[1], high)))
    lowest = tool_bottom(frame, plane, elevated)
    touch = plane-lowest
    parking = (min(key[0] for key in pending)*PITCH-.055, start[1])
    candidates = [key for key in pending if distance(xy(key), start) < .10]
    probe_origin = xy(max(candidates, key=lambda key:
        sum(1 for other in candidates if distance(xy(key), xy(other)) <= .027)
        - 15.*distance(xy(key), start)))
    pressure = (.003, .010, .018, .026)
    chosen = None
    for depth in pressure:
        if ticks[0] > 600 or not pending:
            break
        a, b, hit = stroke(pending, probe_origin, .024, .088)
        z = max(plane-.050, touch-depth)
        if not command(a, high, quat, frame, bias, ticks, 75):
            continue
        if not command(a, z+.035, quat, frame, bias, ticks, 55):
            continue
        if command(a, z, quat, frame, bias, ticks, 52, True):
            traverse(a, b, z, quat, frame, bias, ticks)
        retreated = park_at(parking, high, quat, frame, bias, ticks)
        observed_plane, dark, white = scan(frame, plane)
        after = update(pending, dark, white)
        if not retreated:
            return "spill cleared" if not after else "probe retreat stopped"
        cleared = sum(1 for key in hit if key not in after)
        if cleared >= 2 or len(after) <= .90*len(pending):
            chosen = depth
        pending = after
        if chosen is not None:
            break
        probe_origin = b
    if chosen is None:
        chosen = .023

    for batch in range(11):
        if not pending or ticks[0] > 1740:
            break
        z = max(plane-.050, touch-chosen)
        planned = dict(pending)
        radius = .021 if batch < 4 else .014
        origin = parking
        if batch % 3 == 2:
            origin = xy(max(planned, key=lambda key: distance(xy(key), parking)))
        a, b, hit = stroke(planned, origin, radius, .115)
        if not command(a, high, quat, frame, bias, ticks, 110):
            continue
        if not command(a, z+.032, quat, frame, bias, ticks, 58):
            park_at(parking, high, quat, frame, bias, ticks)
            continue
        progressed = command(a, z, quat, frame, bias, ticks, 52, True)
        for run in range(7):
            if not progressed or ticks[0] > 1740:
                break
            here = wrist().position
            progressed = traverse(here, a, z, quat, frame, bias, ticks)
            if progressed:
                progressed = traverse(a, b, z, quat, frame, bias, ticks)
            covered = set(hit)
            planned = {key: planned[key] for key in planned if key not in covered}
            if not planned:
                break
            a, b, hit = stroke(planned, b, radius, .115)
        retreated = park_at(parking, high, quat, frame, bias, ticks)
        observed_plane, dark, white = scan(frame, plane)
        after = update(pending, dark, white)
        if not retreated:
            return "spill cleared" if not after else "wipe retreat stopped"
        if len(after) >= len(pending) and any(key in dark for key in pending):
            chosen = min(.029, chosen+.004)
        pending = after
    if not pending:
        return "spill cleared"
    return "spill cells remaining: " + str(len(pending))


result = entry()
