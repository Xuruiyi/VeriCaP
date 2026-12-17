import math

A = "primary"
B = "secondary"
cam = "agentview"
frame = get_robot_state().base_frame
log = {"task": get_task_context().language, "ticks": 0, "actions": []}


def qt(values, t):
    vals = sorted(values)
    return vals[int((len(vals) - 1) * t)]


def tcp(arm):
    return [float(v) for v in get_robot_state().end_effector_poses[arm].position]


def width(arm):
    return float(get_robot_state().gripper_positions[arm])


def shifted(p, yaw, reach, height):
    return [p[0] + reach * math.cos(yaw), p[1] + reach * math.sin(yaw), p[2] + height]


def yaw_of(p, q):
    return math.atan2(q[1] - p[1], q[0] - p[0])


def dist(p, q):
    return math.sqrt(sum((p[k] - q[k]) ** 2 for k in range(3)))


def axis(points):
    x = sum(p[0] for p in points) / len(points)
    y = sum(p[1] for p in points) / len(points)
    cross = sum((p[0] - x) * (p[1] - y) for p in points)
    diff = sum((p[0] - x) ** 2 - (p[1] - y) ** 2 for p in points)
    return 0.5 * math.atan2(2 * cross, diff)


def proj(p, theta):
    return p[0] * math.cos(theta) + p[1] * math.sin(theta)


def unproj(u, v, z, theta):
    return [u * math.cos(theta) - v * math.sin(theta),
            v * math.cos(theta) + u * math.sin(theta), z]


def project(mask):
    pts = mask_to_point_cloud(mask, cam, target_frame=frame).points
    return [[float(p[0]), float(p[1]), float(p[2])] for p in pts]


def brown(rgb):
    red = rgb[:, :, 0]
    green = rgb[:, :, 1]
    blue = rgb[:, :, 2]
    return project((red > 1.12 * green) * (green > 1.16 * blue) * (red > 40))


def camera_rgb():
    return get_observation(camera_names=[cam]).cameras[cam].rgb


def initial_fit(rgb):
    wood = brown(rgb)
    red = rgb[:, :, 0]
    green = rgb[:, :, 1]
    blue = rgb[:, :, 2]
    steel = project((green > 1.02 * red) * (green >= 0.998 * blue) * (green > 30))
    log["pixels"] = [len(wood), len(steel)]
    if len(wood) < 25 or len(steel) < 10:
        return None
    theta = axis(wood)
    if qt([proj(p, theta) for p in steel], 0.5) > qt([proj(p, theta) for p in wood], 0.5):
        theta += math.pi
    uvz = [[proj(p, theta), proj(p, theta + math.pi / 2), p[2]] for p in wood]
    start = qt([p[0] for p in uvz], 0.012)
    end = qt([p[0] for p in uvz], 0.993)
    low = qt([p[1] for p in uvz], 0.015)
    high = qt([p[1] for p in uvz], 0.985)
    span = end - start
    w = high - low
    if span < 2.7 * w or w < 0.006 or w > 0.072:
        return None
    # Keep the jaw pads clear of the head and leave the long end exposed.
    grip = start + min(span * 0.29, max(span * 0.15, w * 1.17))
    grip = min(grip, start + max(0.019, span - 0.119))
    strip = [p for p in uvz if abs(p[0] - grip) < 0.14 * span]
    if len(strip) < 10:
        return None
    center = 0.5 * (qt([p[1] for p in strip], 0.03) + qt([p[1] for p in strip], 0.97))
    top = qt([p[2] for p in strip], 0.93)
    pick = unproj(grip, center, top - 0.38 * w, theta)
    return [pick, theta, w, span, end - grip]


def jaw_offset(arm, dark, heading):
    pose = get_robot_state().end_effector_poses[arm]
    tip = tcp(arm)
    q = pose.quaternion_wxyz
    tool = 2 * math.atan2(float(q[2]), float(q[1]))
    pads = [p for p in dark if abs(p[2] - tip[2]) < 0.019 and dist(tip, p) < 0.064]
    normal = heading + 0.5 * math.pi
    if len(pads) > 25:
        observed = axis(pads)
        coords = [proj(p, observed) for p in pads]
        if qt(coords, 0.98) - qt(coords, 0.02) > 0.061:
            normal = observed
    log[arm] = [tip, [float(v) for v in q], width(arm), len(pads), normal]
    if abs(math.cos(normal - tool)) > 0.707:
        return math.pi / 2
    return 0.0


def inset(fit):
    return min(max(0.019, 0.76 * fit[2]), max(0.015, fit[4] - 0.099))


def visible_end(tip, expected, fit, lifting=False):
    w = fit[2]
    cloud = brown(camera_rgb())
    around = [p for p in cloud if dist(p, tip) < fit[3] * 1.23]
    if len(around) < 20:
        return None
    if lifting:
        # A raised proximal patch verifies the lift when the palm hides the tip.
        raised = [p for p in around if abs(p[2] - tip[2]) < 1.5 * w]
        far = [p for p in around if proj(p, expected) - proj(tip, expected) > 0.78 * fit[4]]
        if len(far) < 8 and len(raised) >= 20 and width(A) > 0.10:
            log["occluded"] = len(raised)
            return [shifted(tip, expected, fit[4] - inset(fit), 0), expected, fit[4], len(raised)]
    theta = axis(around)
    if math.cos(theta - expected) < 0:
        theta += math.pi
    strip = [[proj(p, theta), proj(p, theta + math.pi / 2), p[2]] for p in around]
    stop = qt([p[0] for p in strip], 0.992)
    reach = stop - proj(tip, theta)
    if reach < fit[4] * 0.60:
        return None
    u = stop - inset(fit)
    section = [p for p in strip if abs(p[0] - u) < 0.72 * w]
    if len(section) < 8:
        return None
    v = 0.5 * (qt([p[1] for p in section], 0.02) + qt([p[1] for p in section], 0.98))
    z = qt([p[2] for p in section], 0.92) - 0.44 * w
    end = unproj(u, v, z, theta)
    return [end, theta, reach, len(around)]


def solve(arm, xyz, yaw, seed, lean_axis=None):
    c, s = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
    q = [0.0, c, s, 0.0]
    if lean_axis is not None:
        # Rotate the receiver around the horizontal normal to the shaft.
        # This places the wrist farther from the giver as the pads descend.
        a, b = math.cos(0.15), math.sin(0.15)
        delta = lean_axis - yaw * 0.5
        q = [b * math.sin(delta), a * c, a * s, -b * math.cos(delta)]
    res = solve_ik(Pose(xyz, q, frame), seed_joints=seed, arm=arm)
    if not res.ok:
        return None
    return [float(v) for v in res.joint_positions]


def joints(arm):
    return [float(v) for v in get_robot_state().joint_positions[arm]]


def cost(a, b):
    return max(abs(a[i] - b[i]) for i in range(len(a)))


def receipt(label, arm, move):
    log["ticks"] += int(move.steps_executed)
    log["actions"].append([label, bool(move.ok), int(move.steps_executed), tcp(arm), width(arm)])


def go(label, arm, target, needed, limit, tol, track):
    log["stage"] = label
    cap = min(limit, 1980 - log["ticks"])
    if cap < 5 or target is None:
        return False
    moved = move_to_joints(target, arm=arm, tolerance=0.006, max_steps=cap, track_path=track)
    receipt(label, arm, moved)
    err = dist(tcp(arm), needed)
    return err < tol and (moved.ok or cost(joints(arm), target) < 0.035)


def plan_pick(fit, offset, h, heading):
    pick, axis0, w, span, reach = fit
    above = shifted(pick, axis0, 0, 0.092)
    up = shifted(pick, axis0, 0, h)
    seed = joints(A)
    best = None
    for rot in [0.0, math.pi]:
        yaw = axis0 + offset + rot
        ja = solve(A, above, yaw, seed)
        if ja is None:
            continue
        jb = solve(A, pick, yaw, ja)
        if jb is None:
            continue
        jc = solve(A, up, yaw, ja)
        if jc is None:
            continue
        c = cost(seed, ja) + cost(ja, jb) + cost(jb, ja) + cost(ja, jc)
        # Reserve enough wrist travel to turn the free end toward the receiver.
        turn = math.atan2(math.sin(axis0 - heading), math.cos(axis0 - heading))
        c += 2 * max(0.0, abs(jc[6] + turn) - 2.55)
        if best is None or c < best[0]:
            best = [c, yaw, above, up, ja, jb, jc]
    return best


def receiver_plan(p, theta, offset):
    above = shifted(p, theta, 0.026, 0.084)
    seed = joints(B)
    best = None
    for rot in [0.0, math.pi]:
        yaw = theta + offset + rot
        ja = solve(B, above, yaw, seed, theta)
        if ja is None:
            continue
        jb = solve(B, p, yaw, ja, theta)
        if jb is None:
            continue
        c = cost(seed, ja) + cost(ja, jb)
        if best is None or c < best[0]:
            best = [c, yaw, above, ja, jb]
    return best


def relay_plan(pivot, heading, a_yaw, b_offset, tail):
    current = tcp(A)
    actual = tail[0]
    length = math.sqrt((actual[0] - current[0]) ** 2 + (actual[1] - current[1]) ** 2)
    if length < 0.069:
        return None
    seed = joints(A)
    best = None
    for angle, shift, drop in [(0.0, 0.0, 0.0), (0.32, 0.0, 0.0), (-0.32, 0.0, 0.0),
                               (0.0, 0.032, -0.04), (0.0, -0.032, -0.04)]:
        direction = heading + angle
        give = shifted(pivot, direction, -0.5 * length + shift, drop)
        recv = shifted(give, direction, length, actual[2] - current[2])
        yaw = a_yaw + direction - tail[1]
        ja = solve(A, give, yaw, seed)
        if ja is None:
            continue
        plan = receiver_plan(recv, direction, b_offset)
        if plan is None:
            continue
        score = cost(seed, ja) + plan[0] + abs(angle) * 0.4
        if best is None or score < best[0]:
            best = [score, give, direction, yaw, ja, recv]
        if best[0] < 2.6:
            break
    return best


def perform():
    if B not in robosuite.get_controller_metadata()["controllable_gripper_arms"]:
        return "secondary gripper unavailable"
    for arm in [A, B]:
        opening = open_gripper(arm=arm)
        receipt("open " + arm, arm, opening)
        if not opening.ok:
            return "opening failed"
    start = tcp(A)
    other = tcp(B)
    heading = yaw_of(start, other)
    rgb = camera_rgb()
    fit = initial_fit(rgb)
    log["fit"] = fit
    if fit is None:
        return "shaft unresolved"
    dark = project((rgb[:, :, 0] < 70) * (rgb[:, :, 1] < 70))
    align_a = jaw_offset(A, dark, heading)
    align_b = jaw_offset(B, dark, heading)
    height = min(0.205, max(0.14, 0.5 * (start[2] + other[2]) - fit[0][2]))
    pivot = [(start[0] + other[0]) / 2, (start[1] + other[1]) / 2, fit[0][2] + height]
    pick = plan_pick(fit, align_a, height, heading)
    log["approach"] = [heading, pivot, align_a, align_b, pick]
    if pick is None:
        return "no pick IK"
    if not go("hover", A, pick[4], pick[2], 430, 0.02, False):
        return "hover error"
    if not go("descend", A, pick[5], fit[0], 210, 0.013, True):
        return "pickup approach error"
    shut = close_gripper(arm=A)
    receipt("close primary", A, shut)
    if not shut.ok:
        return "primary closure error"
    # Retrace the vertical descent before moving away from the support.
    if not go("unseat", A, pick[4], pick[2], 185, 0.018, True):
        return "unseat error"
    if not go("lift", A, pick[6], pick[3], 320, 0.02, True):
        return "lift error"
    raised = visible_end(tcp(A), fit[1], fit, True)
    log["raised"] = raised
    if raised is None or raised[0][2] - fit[0][2] < 0.033:
        return "lift not verified"
    relay = relay_plan(pivot, heading, pick[1], align_b, raised)
    log["relay"] = relay
    if relay is None:
        return "no shared reach"
    if not go("present", A, relay[4], relay[1], min(540, 1400 - log["ticks"]), 0.02, True):
        return "presentation error"
    presented = visible_end(tcp(A), relay[2], fit)
    log["presented"] = presented
    if presented is None or presented[0][2] - fit[0][2] < 0.033:
        return "free end unresolved"
    take = receiver_plan(presented[0], presented[1], align_b)
    log["receive"] = take
    if take is None:
        return "receiver IK failed"
    if not go("receiver hover", B, take[3], take[2], 410, 0.022, False):
        return "receiver hover error"
    fresh = visible_end(tcp(A), presented[1], fit)
    log["at_hover"] = fresh
    target = presented[0]
    solution = take[4]
    if fresh is not None and dist(fresh[0], target) < 0.060:
        adjusted = solve(B, fresh[0], take[1] + fresh[1] - presented[1], joints(B), fresh[1])
        if adjusted is not None:
            target = fresh[0]
            solution = adjusted
    if not go("receive", B, solution, target, 200, 0.013, True):
        return "receive approach error"
    if log["ticks"] > 1900:
        return "insufficient time for release"
    got = close_gripper(arm=B)
    receipt("close secondary", B, got)
    if not got.ok or width(B) < 0.08 * log[B][2]:
        return "receiver contact unresolved"
    released = open_gripper(arm=A)
    receipt("release primary", A, released)
    if not released.ok:
        return "release error"
    away = shifted(tcp(A), heading, -0.046, 0.083)
    retreat = solve(A, away, relay[3], joints(A))
    clear = go("clear", A, retreat, away, 230, 0.025, True)
    log["final_width"] = width(B)
    log["final_wood"] = visible_end(tcp(B), presented[1] + math.pi, fit)
    return "released and withdrew" if clear else "released"


result = {"status": perform(), "trace": log}
