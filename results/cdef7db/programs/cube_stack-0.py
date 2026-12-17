import math


def xyz(values):
    return tuple(float(values[i]) for i in range(3))


def add(a, b):
    return tuple(a[i] + b[i] for i in range(3))


def sub(a, b):
    return tuple(a[i] - b[i] for i in range(3))


def length(a):
    return math.sqrt(sum(v*v for v in a))


def quantile(ordered, fraction):
    return ordered[int(fraction * (len(ordered)-1))]


def clouds(camera, frame, near, stride):
    red, green = [], []
    if camera.camera_pose.frame != frame:
        return red, green
    image = camera.rgb
    depth = camera.depth_m
    matrix = camera.camera_pose.as_matrix()
    intrinsics = camera.intrinsics
    fx, fy = float(intrinsics[0][0]), float(intrinsics[1][1])
    cx, cy = float(intrinsics[0][2]), float(intrinsics[1][2])
    rows, cols = depth.shape
    r0, r1, c0, c1 = 0, rows, 0, cols
    if near is not None:
        delta = sub(near, xyz(camera.camera_pose.position))
        optical = [sum(float(matrix[i][j])*delta[i] for i in range(3)) for j in range(3)]
        if optical[2] <= .02:
            return red, green
        row = int(cy + fy*optical[1]/optical[2])
        col = int(cx + fx*optical[0]/optical[2])
        pad = int(.115*max(fx, fy)/max(.05, optical[2]-.07)) + 4
        r0, r1 = max(0, row-pad), min(rows, row+pad+1)
        c0, c1 = max(0, col-pad), min(cols, col+pad+1)
    for row in range(r0, r1, stride):
        ray_y = (row-cy)/fy
        for col in range(c0, c1, stride):
            pixel = image[row, col]
            r, g, b = float(pixel[0]), float(pixel[1]), float(pixel[2])
            is_red = r > 1.34*g and r > 1.27*b
            is_green = g > 1.20*r and g > 1.21*b
            if not (is_red or is_green):
                continue
            z = float(depth[row, col])
            if not 0 < z < 3:
                continue
            x, y = (col-cx)*z/fx, ray_y*z
            point = tuple(float(matrix[i][0])*x + float(matrix[i][1])*y
                          + float(matrix[i][2])*z + float(matrix[i][3]) for i in range(3))
            if near is not None and length(sub(point, near)) > .091:
                continue
            if is_red:
                red.append(point)
            else:
                green.append(point)
    return red, green


def cube(points):
    if len(points) < 18:
        return None
    levels = sorted(p[2] for p in points)
    top = quantile(levels, .96)
    face = [p for p in points if abs(p[2]-top) < .0027]
    if len(face) < 10:
        return None
    top = quantile(sorted(p[2] for p in face), .60)
    best = None
    for i in range(30):
        angle = i*math.pi/60
        c, s = math.cos(angle), math.sin(angle)
        us = sorted(c*p[0] + s*p[1] for p in face)
        vs = sorted(-s*p[0] + c*p[1] for p in face)
        lo_u, hi_u = quantile(us, .015), quantile(us, .985)
        lo_v, hi_v = quantile(vs, .015), quantile(vs, .985)
        du, dv = hi_u-lo_u, hi_v-lo_v
        score = du*dv + .25*(du-dv)**2
        if best is None or score < best[0]:
            u, v = (lo_u+hi_u)*.5, (lo_v+hi_v)*.5
            best = score, (c*u-s*v, s*u+c*v, top), angle, du, dv
    unused, center, angle, width, depth = best
    if min(width, depth) < .013 or max(width, depth) > .085:
        return None
    thickness = max(width, depth, top-quantile(levels, .035))+.001
    return center, angle, thickness


def find_cubes(obs, frame):
    red, green = clouds(obs.cameras["agentview"], frame, None, 3)
    found = [cube(red), cube(green)]
    for i in range(2):
        if found[i] is None:
            label = ("red cube", "green cube")[i]
            seen = localize_object(label, camera_name="agentview", target_frame=frame)
            if seen.ok:
                found[i] = cube(seen.point_cloud.points)
    return found


def support_at(obs, frame, old):
    unused, green = clouds(obs.cameras["agentview"], frame, old[0], 2)
    seen = cube(green)
    if seen is not None and .80*old[2] < seen[2] < 1.20*old[2]:
        shift = length(sub(seen[0], old[0]))
        if shift < .008:
            center = tuple(.65*old[0][i]+.35*seen[0][i] for i in range(3))
            return center, old[1], old[2]
        if shift < .018:
            return seen
        return None
    if len(green) >= 8:
        heights = sorted(p[2] for p in green)
        if abs(quantile(heights, .80)-old[0][2]) < .012:
            return old
    return None


def held_in_view(obs, frame, expected, original_top):
    for name in ("agentview", "robot0_eye_in_hand"):
        red, unused = clouds(obs.cameras[name], frame, expected, 3)
        close = [p for p in red if abs(p[0]-expected[0]) < .041
                 and abs(p[1]-expected[1]) < .041
                 and max(original_top+.019, expected[2]-.062) < p[2] < expected[2]+.023]
        if len(close) < 8:
            continue
        top = quantile(sorted(p[2] for p in close), .90)
        if abs(top-expected[2]) <= .027:
            return cube(close), True
    return None, False


def drive(point, quat, frame, ticks, cap, tolerance):
    allowance = min(cap, 1740-ticks[0])
    if allowance < 12:
        return False
    motion = move_to_pose(Pose(point, quat, frame), tolerance=tolerance, max_steps=allowance)
    ticks[0] += motion.steps_executed
    actual = get_robot_state().end_effector_poses["primary"]
    error = length(sub(xyz(actual.position), point))
    aligned = abs(sum(float(actual.quaternion_wxyz[i])*quat[i] for i in range(4)))
    return aligned > .995 and error <= tolerance and (motion.ok or error < .75*tolerance)


def grip(opened, ticks):
    motion = open_gripper() if opened else close_gripper()
    ticks[0] += motion.steps_executed
    return float(get_robot_state().gripper_positions["primary"])


def observe():
    return get_observation(["agentview", "robot0_eye_in_hand"])


def above(point, height):
    return point[0], point[1], point[2]+height


def wrist(obs):
    return xyz(obs.robot_state.end_effector_poses["primary"].position)


def entry():
    ticks = [0]
    first = observe()
    frame = first.robot_state.base_frame
    source, target = find_cubes(first, frame)
    if source is None or target is None:
        return "cubes unseen"
    if grip(True, ticks) < .82:
        return "gripper blocked"
    for attempt in range(3):
        if attempt:
            if ticks[0] > 1020:
                break
            source, target = find_cubes(observe(), frame)
            if source is None or target is None:
                return "cubes unseen"
        top, angle, side = source
        dx, dy, unused = sub(target[0], top)
        if abs(math.sin(angle)*dx-math.cos(angle)*dy) > abs(math.cos(angle)*dx+math.sin(angle)*dy):
            angle += math.pi*.5
        if attempt == 1:
            angle += math.pi*.5
        angle = (angle+math.pi*.5) % math.pi-math.pi*.5
        quat = (0.0, math.cos(angle*.5), math.sin(angle*.5), 0.0)
        grasp = above(top, -min(.017, (.29+.06*attempt)*side))
        clear = max(top[2], target[0][2])+.133
        hover = (top[0], top[1], clear)
        near = above(grasp, .041)
        if not drive(hover, quat, frame, ticks, 155, .017):
            continue
        pick_view = observe()
        current_red, unused = clouds(pick_view.cameras["agentview"], frame, top, 2)
        pick = cube(current_red)
        if pick is not None and pick[2] > .73*side:
            delta = sub(pick[0], top)
            if length(delta) > .014:
                continue
            if length(delta) < .006:
                grasp, near, top = add(grasp, delta), add(near, delta), pick[0]
        if not drive(near, quat, frame, ticks, 95, .009):
            drive(hover, quat, frame, ticks, 100, .018)
            continue
        if not drive(grasp, quat, frame, ticks, 85, .006):
            drive(hover, quat, frame, ticks, 105, .016)
            continue
        before = wrist(observe())
        aperture = grip(False, ticks)
        if aperture < .075 or aperture > .89:
            grip(True, ticks)
            if not drive(hover, quat, frame, ticks, 110, .017):
                return "pick retreat stopped"
            continue
        attachment = sub(top, before)
        lift = (before[0], before[1], clear)
        if not drive(lift, quat, frame, ticks, 125, .013):
            return "lift stopped"
        loaded = observe()
        expected = add(wrist(loaded), attachment)
        seen, verified = held_in_view(loaded, frame, expected, top[2])
        if not verified and loaded.robot_state.gripper_positions["primary"] >= .075:
            second_lift = above(wrist(loaded), .035)
            if drive(second_lift, quat, frame, ticks, 90, .013):
                loaded = observe()
                expected = add(wrist(loaded), attachment)
                seen, verified = held_in_view(loaded, frame, expected, top[2])
        actual_aperture = loaded.robot_state.gripper_positions["primary"]
        if actual_aperture < .075:
            grip(True, ticks)
            continue
        if not verified:
            return "hold unverified"
        if seen is not None and .73*side < seen[2] < 1.25*side:
            correction = sub(seen[0], expected)
            if length(correction) < .013:
                attachment = add(attachment, tuple(.65*v for v in correction))
        support = support_at(loaded, frame, target)
        if support is None:
            unused, green = clouds(loaded.cameras["robot0_eye_in_hand"], frame, target[0], 3)
            alternative = cube(green)
            if alternative is not None and length(sub(alternative[0], target[0])) < .018:
                support = alternative
        if support is None:
            return "support occluded"
        return stack(support, side, attachment, quat, frame, ticks, loaded, top[2], actual_aperture)
    return "grasp unavailable"


def stack(support, side, attachment, quat, frame, ticks, loaded, source_z, loaded_aperture):
    support_top = support[0]
    release = sub(above(support_top, side+.006), attachment)
    travel_z = max(wrist(loaded)[2], release[2]+.098)
    hover = release[0], release[1], travel_z
    if not drive(hover, quat, frame, ticks, 155, .012):
        return "transfer stopped"
    view = observe()
    expected = add(wrist(view), attachment)
    unused, retained = held_in_view(view, frame, expected, source_z)
    aperture = view.robot_state.gripper_positions["primary"]
    if aperture < max(.075, .70*loaded_aperture):
        return "hold lost"
    current = support_at(view, frame, support)
    if current is not None:
        support_top = current[0]
        release = sub(above(support_top, side+.006), attachment)
    approach = above(release, .043)
    if not drive(approach, quat, frame, ticks, 100, .009):
        drive(hover, quat, frame, ticks, 95, .016)
        return "descent stopped"
    view = observe()
    if not retained:
        unused, retained = held_in_view(view, frame, add(wrist(view), attachment), source_z)
    if not retained or view.robot_state.gripper_positions["primary"] < max(.075, .70*loaded_aperture):
        drive(hover, quat, frame, ticks, 95, .016)
        return "retention unverified"
    if not drive(release, quat, frame, ticks, 95, .006):
        drive(hover, quat, frame, ticks, 105, .017)
        return "placement stopped"
    placed_view = observe()
    projected_top = add(wrist(placed_view), attachment)
    if abs(projected_top[2]-support_top[2]-side-.006) > .009:
        drive(hover, quat, frame, ticks, 105, .017)
        return "placement height uncertain"
    opened = grip(True, ticks)
    if opened < .82:
        opened = grip(True, ticks)
    retreat = above(wrist(observe()), .098)
    withdrawn = drive(retreat, quat, frame, ticks, 125, .017)
    final = observe()
    if opened < .82:
        return "release unverified"
    if not withdrawn:
        return "retreat incomplete"
    desired = above(support_top, side)
    red, unused = clouds(final.cameras["agentview"], frame, desired, 2)
    resting = cube(red)
    if resting is not None and length(sub(resting[0], desired)) < .020:
        return "stacked"
    return "stack unverified"


result = entry()
