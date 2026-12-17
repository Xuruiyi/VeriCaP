"""Public-observation development baseline for the registered 2A panel."""

import math

context = get_task_context()
state = get_robot_state()
wrist = state.end_effector_poses["primary"]
down = wrist.quaternion_wxyz
frame = wrist.frame
report = {"stages": [], "failure": None}


def fail(category, stage, detail):
    if report["failure"] is None:
        report["failure"] = {"category": category, "stage": stage, "detail": detail}
    return False


def bounds(found, fractions=(0.5, 0.5, 0.5)):
    points = found.point_cloud.points
    return tuple(
        sorted(float(point[axis]) for point in points)[int((len(points) - 1) * fraction)]
        for axis, fraction in enumerate(fractions)
    )


def find(labels, stage, rank=None, required=True):
    for camera in ("agentview", "robot0_eye_in_hand"):
        for label in labels:
            found = localize_object(label, camera_name=camera, instance_rank=rank)
            if found.ok and len(found.point_cloud.points) >= 30:
                report["stages"].append({
                    "stage": stage, "label": label, "camera": camera, "rank": rank,
                    "center_m": bounds(found), "points": len(found.point_cloud.points),
                })
                return found
    if required:
        fail("role_disambiguation" if rank is not None else "perception", stage, labels)
    return None


def move(position, stage, rotation=None, tolerance=.022, category="motion"):
    execution = move_to_pose(Pose(position, rotation or down, frame), tolerance=tolerance, max_steps=300)
    report["stages"].append({
        "stage": stage, "target": position, "ticks": execution.steps_executed,
        "error": execution.error.code.value if execution.error else None,
        "details": dict(execution.error.details) if execution.error else {},
    })
    if execution.terminated:
        report["native_stop_during"] = stage
    elif not execution.ok:
        fail(category, stage, execution.error.code.value if execution.error else "unknown")
    return execution.ok


def grasp(labels, found, kind):
    center = bounds(found)
    top = bounds(found, (.5, .5, .94))[2]
    bottom = bounds(found, (.5, .5, .06))[2]
    x, y, z = center
    if kind == "pan":
        x, y, z = bounds(found, (.15, .5, .65))
        z += .005
    elif kind == "bowl":
        y = bounds(found, (.5, .82, .5))[1]
        z = top - .008
    else:
        z = max(bottom + .012, top - .032)
    if not open_gripper().ok or not move((x, y, z + .15), "approach"):
        return None
    if not move((x, y, z), "grasp_pose", tolerance=.015):
        return None
    if not close_gripper().ok:
        fail("handoff", "close", "gripper failed")
        return None
    if not move((x, y, z + .16), "lift"):
        return None
    seen = find(labels, "lift_verify", required=False)
    if seen is None:
        fail("online_unknown", "lift_verify", "object occluded")
        return None
    held = bounds(seen)
    eef = get_robot_state().end_effector_poses["primary"].position
    if held[2] - center[2] < .045 or math.dist(held, eef) > .18:
        fail("handoff", "lift_verify", {"initial": center, "observed": held, "wrist": tuple(eef)})
        return None
    held_bottom = bounds(seen, (.5, .5, .06))[2]
    return (eef[0] - held[0], eef[1] - held[1], eef[2] - held_bottom)


def place(handoff, goal, *, insertion=None):
    if handoff is None:
        return False
    target = tuple(goal[i] + handoff[i] for i in range(3))
    p = get_robot_state().end_effector_poses["primary"].position
    high = max(p[2], target[2] + .13)
    if insertion is None:
        path = ((target[0], target[1], high), target)
    else:
        dx, dy = insertion
        path = ((target[0] + dx, target[1] + dy, high),
                (target[0] + dx, target[1] + dy, target[2]), target)
    for i, point in enumerate(path):
        if not move(point, "place_" + str(i), tolerance=.015 if i == len(path) - 1 else .022):
            return False
    opened = open_gripper()
    if opened.terminated:
        report["native_stop_during"] = "open"
        return True
    if not opened.ok:
        return fail("handoff", "release", "gripper failed")
    retreat = (target[0], target[1], high) if insertion is None else path[1]
    return move(retreat, "retreat") or report.get("native_stop_during") is not None


def multiply(a, b):
    w, x, y, z = a
    u, i, j, k = b
    return (w*u-x*i-y*j-z*k, w*i+x*u+y*k-z*j, w*j-x*k+y*u+z*i, w*k+x*j-y*i+z*u)


def actuate(labels, direction, travel, door=False):
    start = get_task_context().metadata["episode_steps_used"]
    handle = find(labels, "handle")
    if handle is None:
        return None
    x, y, z = bounds(handle)
    side = multiply((.7071067812, -.7071067812 * direction, 0, 0), down)
    if not open_gripper().ok or not move((x, y + direction*.11, z + .17), "handle_approach"):
        return None
    if not move((x, y + direction*.11, z + .17), "handle_orient", side):
        return None
    if not move((x, y + direction*.08, z + .01), "handle_stage", side):
        return None
    if not move((x, y + direction*.013, z + .01), "handle_contact", side, tolerance=.014):
        return None
    if not close_gripper().ok:
        fail("articulation", "handle_grasp", "gripper failed")
        return None
    for fraction in (.25, .5, .75, 1.0):
        pull_x = x - .10 * fraction * fraction if door else x
        if not move((pull_x, y + direction*(.013 + travel*fraction), z + .01),
                    "handle_travel", side, category="articulation"):
            return None
    released = open_gripper()
    if not released.terminated and released.ok:
        move((x, y + direction*(travel+.08), z + .15), "handle_retreat", side)
    report["articulation_ticks"] = get_task_context().metadata["episode_steps_used"] - start
    return (x, y + direction*travel, z)


def libero_episode(task):
    if task in (28, 35):
        labels = ("top drawer handle", "gray horizontal drawer handle") if task == 28 else (
            "microwave handle", "microwave door handle",
        )
        return actuate(labels, -1 if task == 28 else 1, .16, door=task == 35) is not None
    if task in (60, 63, 64):
        labels = ("black bowl", "black ceramic bowl")
        rank = int(task == 64)
        item = find(labels, "pick_bowl", rank)
        tray = find(("wooden tray", "rectangular wooden tray"), "tray")
        if item is None or tray is None:
            return False
        tx, ty, tz = bounds(tray, (.5, .5, .40))
        if task == 60:
            return place(grasp(labels, item, "bowl"), (tx, ty, tz + .017))
        receiver = find(labels, "support_bowl", 1 - rank)
        if receiver is None:
            return False
        rx, ry, rz = bounds(receiver, (.5, .5, .88))
        if not place(grasp(labels, item, "bowl"), (rx, ry, rz - .018)):
            return False
        stack = find(("stacked black bowls", "bottom black bowl"), "stack_for_transfer")
        if stack is None:
            return False
        report["protection_requested"] = "keep upper bowl nested during transfer"
        return place(grasp(("stacked black bowls", "black bowl"), stack, "bowl"), (tx, ty, tz + .015))

    handle = None
    if task == 8:
        handle = actuate(("top drawer handle", "gray horizontal drawer handle"), 1, .18)
        if handle is None:
            return False
    if task in (8, 29, 32):
        labels = ("red ketchup bottle", "ketchup bottle") if task == 32 else ("black bowl", "black ceramic bowl")
        target = find(("interior of open top drawer", "open top drawer"), "drawer_interior")
        if target is None:
            return False
        tx, ty, tz = bounds(target, (.5, .5, .27))
        report["protection_requested"] = "keep drawer open"
        item = find(labels, "pick")
        return item is not None and place(grasp(labels, item, "upright" if task == 32 else "bowl"),
                                          (tx, ty, tz + .02))
    if task in (40, 41):
        labels = ("frying pan handle", "handle of frying pan", "frying pan")
        cabinet_labels = ("wooden cabinet shelf", "wooden two tier shelf", "wooden cabinet")
        item = find(labels, "frying_pan")
        cabinet = find(cabinet_labels, "cabinet")
        if item is None or cabinet is None:
            return False
        tx, ty, tz = bounds(cabinet, (.5, .5, .96 if task == 41 else .48))
        return place(grasp(("frying pan", "black frying pan"), item, "pan"), (tx, ty, tz + .02),
                     insertion=(0, .20) if task == 40 else None)
    if task == 37:
        labels = ("white bowl", "white ceramic bowl")
        item = find(labels, "white_bowl")
        plate = find(("white plate", "plate"), "plate")
        if item is None or plate is None:
            return False
        tx, ty, tz = bounds(plate, (.5, .5, .12))
        return place(grasp(labels, item, "bowl"), (tx, ty + .10, tz + .012))
    return fail("role_disambiguation", "task", "unknown LIBERO task")


def robosuite_episode(suite):
    if suite == "cube_restack":
        red, green = ("red cube",), ("green cube",)
        top = find(red, "upper_cube")
        bottom = find(green, "lower_cube")
        if top is None or bottom is None:
            return False
        x, y, z = bounds(bottom, (.5, .5, .05))
        support = (x, y + .12, z)
        if not place(grasp(red, top, "upright"), support):
            return False
        bottom = find(green, "restack_cube")
        support_cube = find(red, "restack_support")
        if bottom is None or support_cube is None:
            return False
        target = bounds(support_cube, (.5, .5, .95))
        report["protection_requested"] = "preserve the staged red support"
        return place(grasp(green, bottom, "upright"), tuple(target[i] + (.008 if i == 2 else 0) for i in range(3)))
    metadata = robosuite.get_task_metadata()
    labels = ("milk carton", "milk box") if metadata["object_name"] == "milk" else ("cereal box", "cereal carton")
    item = find(labels, "pick")
    bin_cloud = find(("four compartment bin", "empty sorting bin", "right empty bin"), "receiver_bin")
    if item is None or bin_cloud is None:
        return False
    y_fraction = .27 if metadata["target_bin_id"] == 0 else .73
    target = bounds(bin_cloud, (.27, y_fraction, .20))
    report["target_bin_id"] = metadata["target_bin_id"]
    return place(grasp(labels, item, "upright"), (target[0], target[1], target[2] + .03))


if context.suite == "libero_90":
    report["program_path_completed"] = libero_episode(context.task_id)
else:
    report["program_path_completed"] = robosuite_episode(context.suite)
result = report
