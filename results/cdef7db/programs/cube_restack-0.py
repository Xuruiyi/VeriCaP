import math


MAIN = "agentview"
HAND = "robot0_eye_in_hand"
ARM = "primary"


def add(a, b):
    return tuple(float(a[i]) + float(b[i]) for i in range(3))


def subtract(a, b):
    return tuple(float(a[i]) - float(b[i]) for i in range(3))


def xy2(a, b):
    return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2


def quantile(values, fraction):
    ordered = sorted(values)
    return ordered[int(fraction * (len(ordered) - 1))]


def wrist():
    return get_robot_state().end_effector_poses[ARM]


def pixels(camera, frame, focus, radius, table):
    clouds = [[], []]
    plane = []
    if camera.camera_pose.frame != frame:
        return clouds, plane
    m = camera.camera_pose.as_matrix()
    k = camera.intrinsics
    fx, fy = float(k[0][0]), float(k[1][1])
    cx, cy = float(k[0][2]), float(k[1][2])
    depth = camera.depth_m
    rgb = camera.rgb
    rows, cols = len(depth), len(depth[0])
    r0, r1, c0, c1 = 0, rows, 0, cols
    if focus is not None:
        delta = tuple(focus[i] - float(m[i][3]) for i in range(3))
        optical = tuple(sum(float(m[i][j]) * delta[i] for i in range(3))
                        for j in range(3))
        oz = optical[2]
        if oz < -.01:
            return clouds, plane
        if oz > radius + .025:
            u = cx + fx * optical[0] / oz
            v = cy + fy * optical[1] / oz
            extent = max(fx, fy) * radius / (oz - radius)
            r0 = max(0, int(v - extent))
            r1 = min(rows, int(v + extent) + 1)
            c0 = max(0, int(u - extent))
            c1 = min(cols, int(u + extent) + 1)
    stride = 2 if (r1 - r0) * (c1 - c0) < 70000 else 3
    a, b, c, tx = (float(m[0][i]) for i in range(4))
    d, e, f, ty = (float(m[1][i]) for i in range(4))
    g, h, j, tz = (float(m[2][i]) for i in range(4))
    for row in range(r0, r1, stride):
        oy_per_m = (row - cy) / fy
        for col in range(c0, c1, stride):
            color = rgb[row, col]
            red, green, blue = float(color[0]), float(color[1]), float(color[2])
            label = -1
            if red > .03 and red > 1.38 * green and red > 1.23 * blue:
                label = 0
            elif green > .03 and green > 1.21 * red and green > 1.15 * blue:
                label = 1
            if label < 0 and (not table or row % 9 != 0 or col % 9 != 0):
                continue
            z = float(depth[row, col])
            if not .02 < z < 3.0:
                continue
            ox = (col - cx) * z / fx
            oy = oy_per_m * z
            point = (a * ox + b * oy + c * z + tx,
                     d * ox + e * oy + f * z + ty,
                     g * ox + h * oy + j * z + tz)
            if label >= 0:
                clouds[label].append(point)
            else:
                plane.append(point)
    return clouds, plane


def face(points):
    if len(points) < 15:
        return None
    x0 = quantile([p[0] for p in points], .5)
    y0 = quantile([p[1] for p in points], .5)
    points = [p for p in points if xy2(p, (x0, y0)) < .058 ** 2]
    if len(points) < 15:
        return None
    high = quantile([p[2] for p in points], .975)
    cap = [p for p in points if abs(p[2] - high) < .004]
    if len(cap) < 7:
        return None
    top = quantile([p[2] for p in cap], .60)
    best = None
    best_cost = 1.0
    for degrees in range(0, 90, 3):
        angle = degrees * math.pi / 180
        cs, sn = math.cos(angle), math.sin(angle)
        us = [cs * (p[0] - x0) + sn * (p[1] - y0) for p in cap]
        vs = [-sn * (p[0] - x0) + cs * (p[1] - y0) for p in cap]
        lo_u, hi_u = quantile(us, .01), quantile(us, .99)
        lo_v, hi_v = quantile(vs, .01), quantile(vs, .99)
        width, length = hi_u - lo_u, hi_v - lo_v
        cost = width + length + .22 * abs(width - length)
        if cost < best_cost:
            u, v = (lo_u + hi_u) * .5, (lo_v + hi_v) * .5
            best = ((x0 + cs * u - sn * v, y0 + sn * u + cs * v, top),
                    angle, min(width, length), max(width, length))
            best_cost = cost
    return best


def near_face(cloud, expected, radius):
    points = [p for p in cloud if xy2(p, expected) <= radius ** 2
              and expected[2] - .09 < p[2] < expected[2] + .035]
    return face(points)


def observe_faces(frame, focus, radius):
    observation = get_observation(camera_names=[MAIN])
    clouds, plane = pixels(observation.cameras[MAIN], frame, focus, radius, False)
    return clouds


def table_geometry(points, lower):
    nearby = [p[2] for p in points if .048 ** 2 < xy2(p, lower) < .122 ** 2
              and lower[2] - .083 < p[2] < lower[2] - .019]
    if len(nearby) < 15:
        return None
    bins = {}
    for z in nearby:
        key = int(math.floor(z / .005))
        bins[key] = bins.get(key, 0) + 1
    peak = max(bins, key=lambda key: bins[key])
    z = quantile([v for v in nearby if abs(v - (peak + .5) * .005) < .006], .5)
    return z, [p for p in points if abs(p[2] - z) < .007]


def parking_sites(surface, source, table_z):
    candidates = []
    for dx, dy in ((0, .135), (0, -.135), (-.058, .125), (-.058, -.125),
                   (.058, .125), (.058, -.125), (-.125, 0), (.125, 0)):
        x, y = source[0] + dx, source[1] + dy
        supported = True
        for sx, sy in ((0, 0), (-.026, -.026), (-.026, .026), (.026, -.026), (.026, .026)):
            if not any(xy2(p, (x + sx, y + sy)) < .018 ** 2 for p in surface):
                supported = False
        if supported:
            candidates.append((x, y, table_z))
    state = wrist()
    return sorted(candidates, key=lambda p: xy2(p, state.position) + .16 * p[1] ** 2)


def drive(target, tolerance, limit, ticks):
    allowance = min(limit, 1960 - ticks[0])
    if allowance <= 0:
        return False
    motion = move_to_pose(target, tolerance=tolerance, max_steps=allowance)
    ticks[0] += motion.steps_executed
    actual = wrist()
    delta = subtract(actual.position, target.position)
    orient = abs(sum(float(actual.quaternion_wxyz[i]) *
                     float(target.quaternion_wxyz[i]) for i in range(4)))
    error = math.sqrt(sum(v * v for v in delta))
    return orient > .997 and (error <= tolerance or (motion.ok and error <= tolerance + .003))


def grip(opened, ticks):
    motion = open_gripper() if opened else close_gripper()
    ticks[0] += motion.steps_executed
    aperture = float(get_robot_state().gripper_positions[ARM])
    if opened:
        return aperture >= .78
    return motion.ok or aperture < .86


def find_load(frame, label, expected, height, min_z):
    for name in (MAIN, HAND):
        obs = get_observation(camera_names=[name])
        clouds, plane = pixels(obs.cameras[name], frame, expected, .077, False)
        points = [p for p in clouds[label] if xy2(p, expected) < .047 ** 2
                  and max(min_z, expected[2] - height - .012) < p[2] < expected[2] + .016]
        if len(points) >= 10:
            return points
    return None


def grasp_orientation(angle, turns):
    half = (angle + turns * math.pi / 2) * .5
    return (0.0, math.cos(half), math.sin(half), 0.0)


def choose_pick(frame, shape, height, supports, attempt):
    source, angle, narrow, wide = shape
    z = source[2] - min(.021, max(.011, height * .36 + attempt * .004))
    state = get_robot_state()
    current = state.end_effector_poses[ARM]
    options = [grasp_orientation(angle, turn) for turn in range(4)]
    options = sorted(options, key=lambda q: -abs(sum(q[i] * current.quaternion_wxyz[i]
                                                     for i in range(4))))
    if attempt:
        options = [options[2], options[0], options[3], options[1]]
    for q in options:
        down = Pose((source[0], source[1], z), q, frame)
        ik = solve_ik(down, seed_joints=state.joint_positions[ARM], backend="pyroki")
        if not ik.ok:
            continue
        for support in supports:
            target = Pose((support[0], support[1], support[2] + height + z - source[2] + .005),
                          q, frame)
            reach = solve_ik(target, seed_joints=ik.joint_positions, backend="pyroki")
            if reach.ok:
                return down, support
    return None


def transfer(frame, label, shape, source_support, supports, ticks):
    source = shape[0]
    height = source[2] - source_support
    if not .020 < height < .080:
        return None
    for attempt in range(2):
        if ticks[0] > 1350:
            return None
        plan = choose_pick(frame, shape, height, supports, attempt)
        if plan is None:
            continue
        down, support = plan
        q = down.quaternion_wxyz
        clearance = .091
        high = Pose(add(down.position, (0., 0., clearance)), q, frame)
        mid = Pose(add(down.position, (0., 0., .031)), q, frame)
        if not grip(True, ticks):
            return None
        if not drive(high, .013, 150, ticks):
            continue
        clouds = observe_faces(frame, source, .085)
        fresh = near_face(clouds[label], source, .041)
        if fresh is not None and fresh[2] > .020:
            if xy2(fresh[0], source) > .020 ** 2 or abs(fresh[0][2] - source[2]) > .014:
                return None
        if not drive(mid, .009, 88, ticks) or not drive(down, .006, 90, ticks):
            if not drive(high, .013, 100, ticks):
                return None
            continue

        before = wrist()
        if not grip(False, ticks):
            grip(True, ticks)
            drive(high, .013, 100, ticks)
            return None
        lift = Pose(add(before.position, (0., 0., clearance)), q, frame)
        if not drive(lift, .012, 120, ticks):
            return None
        held = wrist()
        shift = subtract(held.position, before.position)
        expected = add(source, shift)
        seen = find_load(frame, label, expected, height, source[2] + .032)
        if seen is None:
            clouds = observe_faces(frame, source, .080)
            still = near_face(clouds[label], source, .035)
            if still is None or abs(still[0][2] - source[2]) > .012:
                return None
            if not grip(True, ticks):
                return None
            shape = still
            source = shape[0]
            height = source[2] - source_support
            continue

        measured = face(seen)
        if (measured is not None and measured[2] > .62 * shape[2]
                and abs(measured[0][2] - expected[2]) < .012
                and xy2(measured[0], expected) < .017 ** 2):
            expected = tuple(.54 * expected[i] + .46 * measured[0][i] for i in range(3))
        offset = subtract(expected, held.position)
        q = held.quaternion_wxyz

        top_at_release = (support[0], support[1], support[2] + height + .005)
        goal = subtract(top_at_release, offset)
        hover_z = max(float(held.position[2]), goal[2] + .075)
        hover = Pose((goal[0], goal[1], hover_z), q, frame)
        if not drive(hover, .011, 150, ticks):
            return None
        above = wrist()
        expected = add(above.position, offset)
        carried = find_load(frame, label, expected, height, support[2] + .029)
        if carried is None:
            return None
        measured = face(carried)
        if (measured is not None and measured[2] > .68 * shape[2]
                and abs(measured[0][2] - expected[2]) < .011
                and xy2(measured[0], expected) < .015 ** 2):
            correction = subtract(measured[0], expected)
            offset = add(offset, (.60 * correction[0], .60 * correction[1],
                                  .45 * correction[2]))
        goal = subtract(top_at_release, offset)
        approach = Pose(add(goal, (0., 0., .029)), q, frame)
        release = Pose(goal, q, frame)
        if not drive(approach, .008, 105, ticks) or not drive(release, .006, 90, ticks):
            drive(hover, .013, 110, ticks)
            return None
        if not grip(True, ticks) and not grip(True, ticks):
            drive(hover, .013, 110, ticks)
            return None

        retreat = Pose((goal[0], goal[1], hover_z), q, frame)
        if not drive(retreat, .014, 115, ticks):
            if wrist().position[2] < goal[2] + .051:
                drive(retreat, .016, 80, ticks)
            if wrist().position[2] < goal[2] + .049:
                return None
        clouds = observe_faces(frame, top_at_release, .090)
        placed = near_face(clouds[label], top_at_release, .037)
        if (placed is not None and xy2(placed[0], support) < .019 ** 2
                and abs(placed[0][2] - (support[2] + height)) < .014):
            return placed
        return None
    return None


def entry():
    initial = get_observation(camera_names=[MAIN])
    frame = initial.robot_state.base_frame
    clouds, points = pixels(initial.cameras[MAIN], frame, None, .0, True)
    red, green = face(clouds[0]), face(clouds[1])
    if red is None or green is None:
        return "cubes unseen"
    upper_label = 0 if red[0][2] > green[0][2] else 1
    lower_label = 1 - upper_label
    shapes = (red, green)
    upper, lower = shapes[upper_label], shapes[lower_label]
    if xy2(upper[0], lower[0]) > .043 ** 2:
        return "stack unresolved"
    support = table_geometry(points, lower[0])
    if support is None:
        return "table unseen"
    table_z, surface = support
    sites = parking_sites(surface, lower[0], table_z)
    if not sites:
        return "parking unavailable"
    ticks = [0]
    parked = transfer(frame, upper_label, upper, lower[0][2], sites, ticks)
    if parked is None:
        return "parking unverified"
    clouds = observe_faces(frame, lower[0], .090)
    uncovered = near_face(clouds[lower_label], lower[0], .050)
    if uncovered is None or uncovered[2] < .022:
        return "lower cube unseen"
    stacked = transfer(frame, lower_label, uncovered, table_z, [parked[0]], ticks)
    if stacked is None:
        return "stack unverified"
    return "cubes reversed"


result = entry()
