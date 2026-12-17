import math


def quantile(values, fraction):
    ordered = sorted(values)
    return ordered[int(fraction * (len(ordered) - 1))]


def middle_xy(points):
    return [quantile([float(p[i]) for p in points], 0.5) for i in range(2)]


def dist2(a, b):
    return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2


def cluster(points, radius):
    if len(points) == 0:
        return []
    best = []
    for p in points[::max(1, len(points) // 45)]:
        near = [v for v in points if dist2(v, p) < radius ** 2]
        if len(near) > len(best):
            best = near
    return best


def cylinder_center(side, lid):
    # Fit the visible cylindrical wall. A median of just this wall would
    # be biased towards the camera by nearly a radius.
    if len(side) < 10:
        return lid
    mx = sum([p[0] for p in side]) / len(side)
    my = sum([p[1] for p in side]) / len(side)
    xx = 0.0
    xy = 0.0
    yy = 0.0
    bx = 0.0
    by = 0.0
    for p in side:
        x = p[0] - mx
        y = p[1] - my
        xx += x * x
        yy += y * y
        xy += x * y
        bx += 0.5 * x * (x*x + y*y)
        by += 0.5 * y * (x*x + y*y)
    det = xx * yy - xy * xy
    if det < 1e-12:
        return lid
    center = [mx + (bx*yy - by*xy)/det, my + (by*xx - bx*xy)/det]
    radii = [math.sqrt(dist2(p, center)) for p in side]
    if 0.021 < quantile(radii, 0.5) < 0.043 and dist2(lid, center) < 0.012 ** 2:
        if quantile(radii, 0.9) - quantile(radii, 0.1) < 0.004:
            return [float(0.85 * center[i] + 0.15 * lid[i]) for i in range(2)]
    return lid


def locate(frame):
    cam = get_observation().cameras["agentview"]
    rgb = cam.rgb
    red = rgb[:, :, 0]
    green = rgb[:, :, 1]
    blue = rgb[:, :, 2]
    scale = 1.0
    for row in rgb[::20]:
        for pixel in row[::20]:
            if float(pixel[0]) > 2:
                scale = 255.0
    scene = mask_to_point_cloud(cam.depth_m > 0, "agentview", target_frame=frame)
    heights = {}
    for p in scene.points[::11]:
        if 0.16 < p[0] < 0.84 and abs(p[1]) < 0.4:
            key = int(round(float(p[2]) * 1000))
            heights[key] = heights.get(key, 0) + 1
    if len(heights) == 0:
        return None
    count = 0
    table = 0.0
    for key in heights:
        if heights[key] > count:
            table = key / 1000.0
            count = heights[key]

    # Use the green wrap on the tomato can, avoiding the blue soup label.
    band = (green > red*1.18) * (green > blue*1.20) * (green > scale*0.04)
    label = mask_to_point_cloud(band, "agentview", target_frame=frame)
    patches = [p for p in label.points if 0.14 < p[0] < 0.83 and abs(p[1]) < 0.41
               and table + 0.012 < p[2] < table + 0.105]
    patch = cluster(patches, 0.052)
    if len(patch) >= 6:
        seed = middle_xy(patch)
    else:
        match = localize_candidates("tomato sauce can", negative_query="alphabet soup can",
                                    camera_name="agentview", workspace=True)
        if match["selected"] is None:
            return None
        seed = match["selected"]["center"]

    nearby = crop_point_cloud(scene, [seed[0]-0.081, seed[1]-0.081, table+0.012],
                              [seed[0]+0.081, seed[1]+0.081, table+0.15])
    can = [p for p in nearby.points if dist2(p, seed) < 0.073**2]
    if len(can) < 24:
        return None
    top = quantile([float(p[2]) for p in can], 0.965)
    if top - table < 0.045 or top - table > 0.145:
        return None
    cap = [p for p in can if top - 0.005 < p[2] < top + 0.004]
    if len(cap) < 5:
        return None
    lid = []
    for i in range(2):
        values = [float(p[i]) for p in cap]
        lid.append((quantile(values, 0.02) + quantile(values, 0.98))*0.5)
    side = [p for p in can if table+0.017 < p[2] < top-0.011 and dist2(p, lid) < 0.043**2]
    center = cylinder_center(side, lid)

    white = (blue > scale*0.47) * (red > scale*0.48) * (green > scale*0.47)
    porcelain = mask_to_point_cloud(white, "agentview", target_frame=frame)
    light = [p for p in porcelain.points if 0.15 < p[0] < 0.84 and abs(p[1]) < 0.41
             and table - 0.003 < p[2] < table + 0.045]
    dish = cluster(light, 0.11)
    if len(dish) < 12:
        plate = localize_object("white plate with red stripes", camera_name="agentview", workspace=True)
        if not plate.ok:
            return None
        dish = [p for p in plate.point_cloud.points if table-0.003 < p[2] < table+0.05]
    if len(dish) < 5:
        return None
    goal = middle_xy(dish)
    floor = [float(p[2]) for p in dish if dist2(p, goal) < 0.029**2]
    if len(floor) < 3:
        return None
    return center, top, table, goal, quantile(floor, 0.5)


def tcp():
    return get_robot_state().end_effector_poses["primary"]


def reach(x, y, z, q, frame, tolerance, steps):
    target = [x, y, z]
    command = [x, y, z]
    for attempt in range(3):
        motion = move_to_pose(Pose(command, q, frame), tolerance=0.005,
                              max_steps=steps, track_path=True)
        if motion.terminated or motion.truncated:
            return False
        here = tcp().position
        delta = [float(target[i] - here[i]) for i in range(3)]
        if math.sqrt(sum([d*d for d in delta])) < tolerance:
            return True
        if motion.steps_executed == 0:
            return False
        if max([abs(d) for d in delta]) < 0.017:
            command = [target[i] + max(-0.006, min(0.006, command[i]-here[i])) for i in range(3)]
    return False


def place():
    frame = get_robot_state().base_frame
    objects = locate(frame)
    if objects is None:
        return "unresolved scene"
    src, top, table, dst, surface = objects
    x, y = src
    a, b = dst
    grasp = top - min(0.029, 0.36 * (top - table))
    carry = grasp + 0.145
    start = tcp().quaternion_wxyz
    angle = 2 * math.atan2(float(start[2]), float(start[1]))
    q = None
    for offset in [0.0, 1.57, -1.57, 3.14]:
        yaw = angle + offset
        candidate = [0.0, math.cos(0.5*yaw), math.sin(0.5*yaw), 0.0]
        valid = True
        joints = get_robot_state().joint_positions["primary"]
        for point in [[x, y, carry], [x, y, grasp], [a, b, carry], [a, b, grasp+surface-table+0.009]]:
            ik = solve_ik(Pose(point, candidate, frame), seed_joints=joints)
            if not ik.ok:
                valid = False
                break
            joints = ik.joint_positions
        if valid:
            q = candidate
            break
    if q is None:
        return "unreachable grasp or placement"
    opened = open_gripper()
    if opened.terminated or opened.truncated:
        return "stopped on opening"
    if not reach(x, y, carry, q, frame, 0.012, 160):
        return "approach"
    if not reach(x, y, top + 0.024, q, frame, 0.005, 75):
        return "alignment"
    if not reach(x, y, grasp, q, frame, 0.004, 65):
        return "descent"
    closed = close_gripper()
    if closed.terminated or closed.truncated:
        return "stopped on grasp"
    if get_robot_state().gripper_positions["primary"] < 0.23:
        return "empty grasp"
    for height in [grasp+0.042, grasp+0.095, carry]:
        if not reach(x, y, height, q, frame, 0.01, 65):
            return "lift"
        if get_robot_state().gripper_positions["primary"] < 0.23:
            return "lost grasp"
    segments = max(1, int(math.ceil(math.sqrt(dist2(dst, src)) / 0.052)))
    for i in range(1, segments+1):
        f = i / segments
        if not reach(x+(a-x)*f, y+(b-y)*f, carry, q, frame, 0.011, 70):
            return "carry"
        if get_robot_state().gripper_positions["primary"] < 0.23:
            return "lost grasp"
    release_z = surface + grasp - table + 0.009
    for z in [release_z+0.076, release_z+0.032, release_z]:
        if not reach(a, b, z, q, frame, 0.006, 65):
            return "placement descent"
    released = open_gripper()
    if released.terminated or released.truncated:
        return "stopped on release"
    if released.ok:
        reach(a, b, release_z+0.106, q, frame, 0.015, 90)
    return "release commanded"


result = place()
