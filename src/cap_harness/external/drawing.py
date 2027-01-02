"""Private CPU drawing evidence. Bind only to a restored scene, never to public observations."""
from unittest.mock import patch

import numpy as np

from .hold import settlement_action
from .judges import ordered_coverage
from .obligations import SETTLE
from .replay import error, read_new, replay

ATOL = 1e-5
PER = 5
MAXIMUM = {"polyline": 490, "triangle": 290}


def vector(v):
    x = np.asarray(v)
    if x.dtype.kind not in "fiu" or x.shape != (3,) or not np.isfinite(x).all():
        raise ValueError("invalid vector")
    return x.astype(float)


def measure(scene, hand, canvas):
    """Bind by object identity. Preserve ordering and signed point data, including zero load."""
    if hand == canvas or hand is None or canvas is None:
        raise ValueError("aliased bodies")
    points = []
    for pair in scene.get_contacts():
        a, b = pair.bodies
        if canvas not in (a, b):
            continue
        for point in pair.points:
            points.append(dict(
                bodies=[("canvas" if body == canvas else "hand" if body == hand else "other")
                        for body in (a, b)],
                position=point.position.tolist(), normal=point.normal.tolist(),
                impulse=point.impulse.tolist(),
            ))
    return dict(hand=hand.entity.pose.to_transformation_matrix().tolist(),
                board=canvas.entity.pose.to_transformation_matrix().tolist(), contacts=points)


def tip_contact(row, target):
    board = transform(row["board"])
    hand = transform(row["hand"])
    tcp = hand[:3, 3] + .15 * hand[:3, 2]
    top = board[:3, 3] + target["half_size"][2] * board[:3, 2]
    normal = board[:3, 2]
    xy = (tcp - top) @ board[:3, :2]
    near = abs((tcp - top) @ normal) <= .005
    if not isinstance(row.get("contacts"), list):
        raise ValueError("missing contacts")
    reason = "board_moved" if error(board, target["board"]) > ATOL else None
    load = 0.
    pair_force = np.zeros(3)
    for contact in row["contacts"]:
        bodies = contact["bodies"]
        if not (len(bodies) == 2 and bodies.count("canvas") == 1 and set(bodies) <= {"hand", "other", "canvas"}):
            raise ValueError("unknown canvas contact")
        sign = 1 if bodies[0] != "canvas" else -1
        n = sign * vector(contact["normal"])
        force = sign * vector(contact["impulse"])
        pt = vector(contact["position"])
        if not np.isclose(np.linalg.norm(n), 1., atol=1e-5, rtol=0):
            raise ValueError("invalid normal")
        if "hand" in bodies:
            pair_force += force
        if not force.any():
            continue
        if "hand" not in bodies:
            reason = reason or "wrong_body"
        elif (not near or abs((pt - top) @ normal) > .005
              or np.linalg.norm((pt - tcp) @ board[:3, :2]) > .009
              or abs((pt - tcp) @ hand[:3, 2]) > .005):
            reason = reason or "not_tip"
        elif n @ normal < .9 or force @ n <= 0 or force @ normal <= 0:
            reason = reason or "bad_load"
        else:
            load += float(force @ normal)
    return (xy if load >= 1e-4 else None, xy if near and pair_force.any() else None, reason)


def assess(target, rows, stop):
    """Require complete coverage at stop; all subsequent touches must extend the same stroke."""
    if type(stop) is not int or not 0 < stop <= MAXIMUM[target["family"]] or len(rows) != stop + SETTLE:
        raise ValueError("incomplete settlement")
    transform(target["board"])
    if np.any(vector(target["half_size"]) <= 0):
        raise ValueError("invalid board")
    trace, endpoints, failures = [], [], {}
    for i, group in enumerate(rows, 1):
        if (type(group["step"]) is not int or group["step"] != i or len(group["samples"]) != PER):
            raise ValueError("incomplete physics group")
        for sample in group["samples"]:
            if type(sample["tick"]) is not int or sample["tick"] != len(trace) + 1:
                raise ValueError("missing tick")
            pt, baseline, fault = tip_contact(sample, target)
            trace.append(pt)
            if fault:
                failures.setdefault(fault, len(trace))
        if i <= stop and baseline is not None:
            endpoints.append(baseline)
    cutoff = stop * PER
    path = target["outline"]
    tolerance = .01
    if target["family"] == "triangle":
        # Vertex neighborhoods must not overlap or reach the opposite edge on small triangles.
        edges = np.diff(path, axis=0)
        altitude = abs(np.linalg.det(edges[:2])) / np.max(np.linalg.norm(edges, axis=1))
        tolerance = min(tolerance, altitude / 4)
    stop_ok = stroke(trace[:cutoff], path, tolerance)
    kept = stroke(trace, path, tolerance)
    # Once the path is complete, a different prefix match must not excuse a later excursion.
    for tick, point in enumerate(trace[cutoff:], cutoff + 1):
        if point is not None and np.linalg.norm(point - path[-1]) > tolerance:
            failures["left_endpoint_during_hold"] = tick
            kept = False
            break
    if not stop_ok:
        failures["incomplete_at_stop"] = cutoff
    if not kept:
        failures["stroke_not_retained"] = len(trace)
    return dict(physical=not failures, failed_at=failures, ticks=len(trace),
                loaded=sum(p is not None for p in trace), at_stop=stop_ok, retained=kept,
                tick_endpoint_baseline=ordered_coverage(endpoints, path), strict_pass=None,
                program=None, public_confirmation=None, calibration="pending")


def check_time(env):
    if (env.control_freq != 20 or env._sim_steps_per_control != PER
            or not np.isclose(env.scene.px.timestep, .01, atol=2e-9, rtol=0)
            or env.num_envs != 1 or env.gpu_sim_enabled):
        raise ValueError("unexpected physics configuration")


def sample_step(env, index, advance, read):
    check_time(env)
    samples = []
    scene_step, callback = env.scene.step, env._after_simulation_step
    count = 0

    def counted(*args, **kwargs):
        nonlocal count
        result = scene_step(*args, **kwargs)
        count += 1
        return result

    def collect(*args, **kwargs):
        result = callback(*args, **kwargs)
        if count != len(samples) + 1:
            raise ValueError("callback mismatch")
        samples.append(dict(read(), tick=(index - 1) * PER + count))
        return result

    if env.elapsed_steps.item() != index - 1:
        raise ValueError("wrong start")
    with patch.object(env.scene, "step", counted), patch.object(env, "_after_simulation_step", collect):
        result = advance()
    check_time(env)
    if count != PER or len(samples) != PER or env.elapsed_steps.item() != index:
        raise ValueError("incomplete callbacks")
    return result, dict(step=index, samples=samples)


def transform(value):
    a = np.asarray(value)
    if (a.dtype.kind not in "iuf" or a.shape != (4, 4) or not np.isfinite(a).all()
            or not np.allclose(a[3], [0, 0, 0, 1], atol=1e-6, rtol=0.)
            or not np.allclose(a[:3, :3].T @ a[:3, :3], np.eye(3), atol=1e-5, rtol=0.)
            or np.linalg.det(a[:3, :3]) < 0.):
        raise ValueError("invalid rigid pose")
    return a.astype(float)


def stroke(contact_samples, outline, tol=.01):
    """Monotone discrete Fréchet check. Each input substep is tip XY on contact, None on known release."""
    reference = np.asarray(outline, dtype=float)
    if (reference.ndim != 2 or reference.shape[1] != 2 or len(reference) < 2
            or not np.isfinite(reference).all() or not np.isfinite(tol) or tol <= 0):
        raise ValueError("missing stroke geometry")
    touched = [i for i, pt in enumerate(contact_samples) if pt is not None]
    if len(touched) < 2 or touched[-1] - touched[0] + 1 != len(touched):
        return False
    points = np.asarray([contact_samples[i] for i in touched], dtype=float)
    if points.shape != (len(touched), 2) or not np.isfinite(points).all():
        raise ValueError("invalid contact measurement")
    if np.max(np.linalg.norm(np.diff(points, axis=0), axis=1)) > 2 * tol:
        return False
    # SVG points are only vertices. Sample each segment at <= 5 mm for a 10 mm brush.
    count = np.ceil(np.linalg.norm(np.diff(reference, axis=0), axis=1) / (.5 * tol)).astype(int)
    if not count.any():
        raise ValueError("degenerate outline")
    grid = np.vstack([*(np.linspace(a, b, n, endpoint=False)
                        for a, b, n in zip(reference[:-1], reference[1:], count, strict=True)), reference[-1]])
    prev = np.zeros(len(grid), dtype=bool)
    prev[0] = True
    for step, sample in enumerate(points):
        near = np.linalg.norm(grid - sample, axis=1) <= tol
        reachable = prev.copy()
        if step:
            reachable[1:] |= prev[:-1]
        reachable &= near
        for i in np.flatnonzero(near):
            if i:
                reachable[i] |= reachable[i-1]
        if not reachable.any():
            return False
        prev = reachable
    return bool(prev[-1])


FAMILIES = {"DrawSVG-v1": ("polyline", "points"), "DrawTriangle-v1": ("triangle", "triangles")}


def bind_target(env, identity):
    """Bind physical identities at the start. Geometry is not part of the public packet."""
    check_time(env)
    family, name = FAMILIES[identity["task"]]
    hand, = env.agent.robot.links_map["panda_hand"]._bodies
    board, = env.canvas._bodies
    shape, = board.get_collision_shapes()
    half = vector(shape.half_size)
    if (board == hand or (half <= 0).any()
            or not np.allclose(transform(shape.local_pose.to_transformation_matrix()), np.eye(4),
                               rtol=0, atol=ATOL)):
        raise ValueError("invalid canvas binding")
    pose = transform(board.entity.pose.to_transformation_matrix())
    if not np.allclose(pose[:3, 2], [0., 0., 1.], rtol=0., atol=ATOL):
        raise ValueError("non-horizontal canvas")
    samples = getattr(env, name)
    if len(samples) != 1:
        raise ValueError("expected one drawing")
    if family == "polyline" and getattr(env, "continuous", True) is not True:
        raise ValueError("multiple strokes require a separate contract")
    points = samples[0].cpu().numpy()
    if points.ndim != 2 or points.shape[1] not in (2, 3) or len(points) < 2 or not np.isfinite(points).all():
        raise ValueError("unknown path layout")
    source = points
    attributes = {}
    if family == "triangle" and (len(points) == 153 or hasattr(env, "vertices")):
        # Public ManiSkill sampling convention: 51 points per edge, excluding its endpoint.
        vertices = getattr(env, "vertices", None)
        if vertices is None or tuple(vertices.shape) != (1, 3, 3) or points.shape != (153, 2):
            raise ValueError("missing sampled triangle geometry")
        source = vertices[0].cpu().numpy()
        if not np.isfinite(source).all():
            raise ValueError("invalid triangle vertices")
        xy = source[:, :2]
        t = np.arange(51, dtype=float)[None, :, None] / 51
        expected = (1 - t) * xy[:, None] + t * np.roll(xy, -1, axis=0)[:, None]
        if not np.allclose(points, expected.reshape(153, 2), atol=1e-6, rtol=0):
            raise ValueError("sampled edges disagree with vertices")
        attributes["vertices"] = source.tolist()
    local = (source[:, :2] - pose[:2, 3]) @ pose[:2, :2]
    if not (np.abs(local) <= half[:2]).all() or np.linalg.norm(np.diff(local, axis=0)) == 0:
        raise ValueError("unusable outline")

    if family == "triangle":
        # Accept exactly A,B,C or A,B,C,A. A generic point cloud cannot certify three edges.
        if len(local) == 4 and not np.array_equal(local[0], local[-1]):
            raise ValueError("open four-point triangle")
        if len(local) not in (3, 4) or np.linalg.matrix_rank(local[1:3] - local[0], tol=ATOL) != 2:
            raise ValueError("unknown or degenerate triangle")
        local = local[[0, 1, 2, 0]]

    def read():
        raw = measure(env.scene, hand, board)
        frame = transform(raw["hand"])
        tcp = vector(env.agent.tcp.pose.p[0].cpu().numpy())
        if not np.allclose(tcp, frame[:3, 3] + .15 * frame[:3, 2], atol=ATOL, rtol=0.):
            raise ValueError("TCP does not match brush")
        return raw

    return dict(identity=identity, family=family, board=pose.tolist(),
                half_size=half.tolist(), points=points.tolist(), outline=local.tolist(), **attributes), read


def native_hit(result):
    value = result[-1].get("success")
    if value is None:
        return None
    if hasattr(value, "item"):
        value = value.item()
    if type(value) is not bool:
        raise ValueError("invalid native success")
    return value


def enabled(slot):
    return slot.engine == "maniskill3" and slot.task in FAMILIES


def verify_target(sim, saved):
    expected = read_new(saved / "initial.json").get("private_target")
    if not isinstance(expected, dict) or not {"points", "half_size"} <= expected.keys():
        raise ValueError("unverified drawing geometry")
    actual, read = bind_target(sim.env, sim.configuration)
    if actual != expected:
        raise ValueError("restored drawing target changed")
    return actual, read


def first_hit(flags):
    """An earlier missing observation prevents dating a later success as the first."""
    for index, flag in enumerate(flags, 1):
        if flag is None:
            return None
        if flag:
            return index
    return None


def replay_stroke(sim, saved, native, output, *, stop, actions, returned, tolerance):
    """Use native and replay flags only for diagnostics. Score from replayed contacts."""
    native_flags = [row.get("native_success") for row in returned]
    if any(flag is not None and type(flag) is not bool for flag in native_flags):
        raise ValueError("invalid recorded native success")
    target = read = None
    groups, replay_flags = [], []
    original = sim.step

    def observe(restored, result):
        nonlocal target, read
        if restored.steps == 0:
            # reset_from may replace bodies, canvas geometry or the target path.
            target, read = verify_target(restored, saved)
        else:
            replay_flags.append(native_hit(result))

    def step(action):
        index = len(groups) + 1
        if read is None or error(action, actions[index - 1]) != 0.:
            raise ValueError("unbound drawing or changed control")
        result, group = sample_step(sim.env, index, lambda: original(action), read)
        groups.append(group)
        if index == stop:
            expected = settlement_action(sim, action)
            if any(error(expected, u) > tolerance for u in actions[stop:]):
                raise ValueError("settlement drift")
        return result

    with patch.object(sim, "step", step):
        proof = replay(native, sim, initial_folder=saved, output=output, observe=observe,
                       tolerance=tolerance, expected_steps=stop + SETTLE)
    result = assess(target, groups, stop)
    result.update(native=native_flags, native_first_hit=first_hit(native_flags),
                  replay_native=replay_flags, replay_native_first_hit=first_hit(replay_flags))
    return proof, groups, result
