import math


ARM = "primary"
VIEW = "agentview"
HAND = "robot0_eye_in_hand"
LABEL = "wine bottle"


def quantile(values, fraction):
    ordered = sorted(float(value) for value in values)
    return ordered[int((len(ordered) - 1) * fraction)]


def bounds(points, fraction):
    return tuple(quantile((p[i] for p in points), fraction) for i in range(3))


def plus(a, b):
    return tuple(float(a[i]) + float(b[i]) for i in range(3))


def minus(a, b):
    return tuple(float(a[i]) - float(b[i]) for i in range(3))


def norm(a):
    return math.sqrt(sum(float(v) * float(v) for v in a))


def rotation(axis, degrees):
    angle = degrees * math.pi / 360.0
    return (math.cos(angle),) + tuple(math.sin(angle) if i == axis else 0.0 for i in range(3))


def compose(a, b):
    w, x, y, z = a
    s, i, j, k = b
    return (w*s-x*i-y*j-z*k, w*i+x*s+y*k-z*j,
            w*j-x*k+y*s+z*i, w*k+x*j-y*i+z*s)


def turn_offset(offset, yaw):
    angle = yaw * math.pi / 180.0
    x, y, z = offset
    return (x*math.cos(angle)-y*math.sin(angle), x*math.sin(angle)+y*math.cos(angle), z)


def wrist():
    return get_robot_state().end_effector_poses[ARM]


def find_drawer_top(frame):
    for prompt in ("black wooden drawer cabinet", "black chest of drawers",
                   "drawer cabinet", "top surface of the black drawer cabinet"):
        found = localize_object(prompt, camera_name=VIEW, target_frame=frame)
        if not found.ok or len(found.point_cloud.points) < 100:
            continue
        points = found.point_cloud.points
        lo = quantile((p[2] for p in points), .10)
        hi = quantile((p[2] for p in points), .96)
        lo = min(lo, hi-.07)
        histogram = {}
        for p in points:
            z = float(p[2])
            if lo+.46*(hi-lo) <= z <= hi+.012:
                band = int(math.floor(z/.008))
                histogram[band] = histogram.get(band, 0) + 1
        ranked = sorted(histogram, key=lambda band: histogram[band], reverse=True)
        for band in ranked[:5]:
            top = (band+.5)*.008
            plane = [p for p in points if abs(float(p[2])-top) < .009]
            if len(plane) < 45:
                continue
            low = bounds(plane, .06)
            high = bounds(plane, .94)
            if .115 <= high[0]-low[0] <= .52 and .115 <= high[1]-low[1] <= .52:
                return low, high, quantile((p[2] for p in plane), .5)
    return None


def find_bottle(frame):
    for prompt in (LABEL, "green glass wine bottle", "dark green bottle"):
        found = localize_object(prompt, camera_name=VIEW, target_frame=frame)
        if not found.ok or len(found.point_cloud.points) < 40:
            continue
        raw = found.point_cloud.points
        median = bounds(raw, .5)
        widths = [max(.004, quantile((abs(float(p[i])-median[i]) for p in raw), .5))
                  for i in range(3)]
        clean = [p for p in raw if all(abs(float(p[i])-median[i]) <= 4.5*widths[i] for i in range(3))]
        if len(clean) < 40:
            continue
        center = bounds(clean, .5)
        points = [p for p in raw if abs(float(p[0])-center[0]) < .048
                  and abs(float(p[1])-center[1]) < .048]
        if len(points) < 40:
            continue
        bottom = quantile((p[2] for p in points), .045)
        top = quantile((p[2] for p in points), .98)
        if .075 < top-bottom < .29:
            return points, center, bottom, top
    return None


def observe_bottle(frame, expected, cameras, radius, z_low, z_high):
    for camera in cameras:
        observation = localize_object(LABEL, camera_name=camera, target_frame=frame,
                                      near=expected, near_radius_m=.16)
        if not observation.ok:
            continue
        points = [p for p in observation.point_cloud.points
                  if (float(p[0])-expected[0])**2 + (float(p[1])-expected[1])**2 < radius**2
                  and z_low <= float(p[2]) <= z_high]
        if len(points) >= 32:
            lower = bounds(points, .06)
            upper = bounds(points, .94)
            if upper[2]-lower[2] >= .032:
                return bounds(points, .5), lower, upper
    return None


def plan_joints(poses, alternative=False):
    current = get_robot_state().joint_positions[ARM]
    changes = (0.0, .75, -.75) if alternative else (0.0,)
    for change in changes:
        offsets = (change, 0, -change, 0, 0, 0, change)
        seed = tuple(float(current[i])+offsets[i] for i in range(len(current)))
        previous = current
        route = []
        for pose in poses:
            answer = solve_ik(pose, seed_joints=seed, backend="pyroki", arm=ARM)
            if not answer.ok:
                break
            seed = answer.joint_positions
            if max(abs(float(seed[i])-float(previous[i])) for i in range(len(current))) > 2.35:
                break
            route.append(seed)
            previous = seed
        if len(route) == len(poses):
            return route
    return None


def drive(pose, joints, budget, tolerance, cap=175):
    limit = min(cap, 2128-budget[0])
    if limit < 1:
        return False
    motion = move_to_joints(joints, tolerance=.013, max_steps=limit, arm=ARM)
    budget[0] += motion.steps_executed
    measured = wrist()
    alignment = abs(sum(float(measured.quaternion_wxyz[i])*float(pose.quaternion_wxyz[i])
                        for i in range(4)))
    return (measured.frame == pose.frame and norm(minus(measured.position, pose.position)) <= tolerance
            and alignment >= .989)


def gripper(opened, budget):
    motion = open_gripper(arm=ARM) if opened else close_gripper(arm=ARM)
    budget[0] += motion.steps_executed
    return float(get_robot_state().gripper_positions[ARM])


def pick_poses(source, home, mode):
    points, center, bottom, top = source
    orientation = home.quaternion_wxyz
    x, y = center[:2]
    if mode == 2:
        neck = [p for p in points if top-.040 <= float(p[2]) <= top+.008]
        if len(neck) < 14:
            return None
        x, y = bounds(neck, .50)[:2]
        z = top-.025
        positions = ((x, y, z+.15), (x, y, z+.062), (x, y, z), (x, y, z+.15))
    else:
        side = 1 if mode == 0 else -1
        z = quantile((p[2] for p in points), .70)
        orientation = compose(compose(rotation(0, -70*side), orientation), rotation(2, -90*side))
        positions = ((x, y+side*.085, z+.19), (x, y+side*.085, z+.035),
                     (x, y, z), (x, y, z+.15))
    return [Pose(position, orientation, home.frame) for position in positions]


def reset_pick(poses, joints, budget, closed):
    if closed and not drive(poses[2], joints[2], budget, .020):
        return False
    opened = gripper(True, budget) >= .80
    clear = drive(poses[1], joints[1], budget, .030) and drive(poses[0], joints[0], budget, .034)
    return opened and clear


def placement_plan(surface, held, attachment):
    low, high, height = surface
    x, y = ((low[i]+high[i])*.5 for i in range(2))
    dx, dy = high[0]-low[0], high[1]-low[1]
    landings = ((x,y), (x-.18*dx,y), (x-.12*dx,y+.15*dy), (x-.12*dx,y-.15*dy))
    base = plus(held.position, attachment)
    for clearance in (.105, .075):
        for px, py in landings:
            for yaw in (0, 25, -25, 50, -50):
                orientation = compose(rotation(2, yaw), held.quaternion_wxyz)
                offset = turn_offset(attachment, yaw)
                goal = (px, py, height+.009)
                release = minus(goal, offset)
                level = max(base[2]+.044, height+clearance)
                raised = Pose((float(held.position[0]), float(held.position[1]), level-attachment[2]),
                              held.quaternion_wxyz, held.frame)
                turned = Pose(minus((base[0], base[1], level), offset), orientation, held.frame)
                hover = Pose(minus((px, py, level), offset), orientation, held.frame)
                above = Pose(plus(release, (0, 0, .042)), orientation, held.frame)
                place = Pose(release, orientation, held.frame)
                poses = [raised, turned, hover, above, place] if yaw else [raised, hover, above, place]
                joints = plan_joints(poses)
                if joints is not None:
                    return poses, joints, goal, offset
    return None


def settle(budget):
    state = get_robot_state()
    action = RobotAction(arms={ARM: ArmCommand("joint_position", state.joint_positions[ARM],
                                               gripper_position=1.0, embodiment=state.embodiment)})
    for tick in range(min(10, 2150-budget[0])):
        step(action)
        budget[0] += 1


def place_bottle(frame, plan, aperture, height, budget):
    poses, joints, goal, offset = plan
    for index in range(len(poses)-2):
        if not drive(poses[index], joints[index], budget, .028):
            return "transfer stopped"
        if float(get_robot_state().gripper_positions[ARM]) < .060:
            return "hold lost"
    base = plus(wrist().position, offset)
    observed = observe_bottle(frame, plus(base, (0,0,height*.5)), (HAND, VIEW),
                              .071, base[2]-.025, base[2]+height+.035)
    live_aperture = float(get_robot_state().gripper_positions[ARM])
    if observed is None or live_aperture < max(.060, .64*aperture):
        return "hold unconfirmed at drawer"
    if not drive(poses[-2], joints[-2], budget, .020, cap=120):
        drive(poses[-3], joints[-3], budget, .032)
        return "descent stopped"

    # The bottle can meet the top before the nominal wrist endpoint.
    drive(poses[-1], joints[-1], budget, .022, cap=120)
    state = get_robot_state()
    actual = state.end_effector_poses[ARM]
    measured_base = plus(actual.position, offset)
    error = minus(measured_base, goal)
    lateral = norm(error[:2])
    alignment = abs(sum(float(actual.quaternion_wxyz[i])*float(poses[-1].quaternion_wxyz[i])
                        for i in range(4)))
    surface_z = goal[2]-.009
    supported = lateral <= .018 and -.014 <= error[2] <= .022
    if not supported and lateral <= .018 and .022 < error[2] <= .040:
        nearby = observe_bottle(frame, plus(measured_base, (0, 0, height*.5)), (HAND, VIEW),
                                .067, surface_z-.014, measured_base[2]+height+.035)
        supported = (nearby is not None and surface_z-.010 <= nearby[1][2] <= surface_z+.024
                     and norm(minus(nearby[0], goal)[:2]) <= .040)
    if not supported or alignment < .989 or float(state.gripper_positions[ARM]) < .060:
        drive(poses[-3], joints[-3], budget, .032)
        return "support approach unconfirmed"
    opened = gripper(True, budget)
    if opened < .80:
        opened = gripper(True, budget)
    if opened < .80:
        return "release unconfirmed"
    drive(poses[-2], joints[-2], budget, .022)
    if not drive(poses[-3], joints[-3], budget, .032):
        return "retreat incomplete"
    settle(budget)
    placed = observe_bottle(frame, plus(goal, (0,0,height*.5)), (VIEW, HAND),
                            .077, goal[2]-.042, goal[2]+height+.039)
    if placed is not None and goal[2]-.034 <= placed[1][2] <= goal[2]+.030:
        return "bottle placed on drawer"
    return "placement unconfirmed"


def entry():
    budget = [0]
    state = get_robot_state()
    home = state.end_effector_poses[ARM]
    frame = state.base_frame
    surface = find_drawer_top(frame)
    if surface is None:
        return "drawer top unseen"
    for mode in range(3):
        if budget[0] > 1200:
            break
        source = find_bottle(frame)
        if source is None:
            return "bottle unseen"
        poses = pick_poses(source, home, mode)
        if poses is None:
            continue
        joints = plan_joints(poses, alternative=True)
        if joints is None:
            continue
        if gripper(True, budget) < .80:
            return "gripper blocked"
        if not drive(poses[0], joints[0], budget, .030):
            continue
        if not drive(poses[1], joints[1], budget, .024):
            if not drive(poses[0], joints[0], budget, .032):
                return "approach stopped"
            continue
        if not drive(poses[2], joints[2], budget, .017):
            if not reset_pick(poses, joints, budget, False):
                return "grasp approach stopped"
            continue
        before = wrist()
        aperture = gripper(False, budget)
        if aperture < .065 or aperture > .74:
            if not reset_pick(poses, joints, budget, False):
                return "gripper recovery stopped"
            continue
        if not drive(poses[3], joints[3], budget, .023):
            if not reset_pick(poses, joints, budget, True):
                return "lift stopped"
            continue
        held = wrist()
        center, bottom, top = source[1:]
        shift = minus(held.position, before.position)
        expected = plus(center, shift)
        base_height = bottom+shift[2]
        seen = observe_bottle(frame, expected, (VIEW, HAND), .062,
                              max(bottom+.065, base_height-.028), top+shift[2]+.033)
        if seen is None or seen[0][2] < center[2]+.055 or float(get_robot_state().gripper_positions[ARM]) < .060:
            if not reset_pick(poses, joints, budget, True):
                return "lift could not be verified"
            continue
        bottom_center = (.7*expected[0]+.3*seen[0][0], .7*expected[1]+.3*seen[0][1], base_height)
        attachment = minus(bottom_center, held.position)
        plan = placement_plan(surface, held, attachment)
        if plan is not None:
            return place_bottle(frame, plan, aperture, top-bottom, budget)
        if not reset_pick(poses, joints, budget, True):
            return "placement unreachable"
    return "grasp unavailable"


result = entry()
