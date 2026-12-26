"""Substep contact measurements for development calibration and independent replay."""

from __future__ import annotations

import numpy as np

from .contacts import mujoco_loads


def opposing_fingers(contacts, *, fingers, palm, min_impulse=1e-4):
    """Classify a bilateral pinch, retaining even zero-impulse third-party contacts."""
    vectors = {finger: np.zeros(3) for finger in fingers}
    if len(vectors) != 2 or palm in vectors or not contacts:
        return False
    for contact in contacts:
        impulse = np.asarray(contact["impulse"], dtype=float)
        if impulse.shape != (3,) or not np.isfinite(impulse).all():
            return False
        name = contact["name"]
        if name in vectors:
            vectors[name] += impulse * contact["direction"]
        elif name != palm or np.any(impulse):
            return False
    left, right = vectors.values()
    a, b = np.linalg.norm(left), np.linalg.norm(right)
    return bool(min(a, b) >= min_impulse and left @ right <= -.95 * a * b)


def supported_pinch(row, expected, *, elevation, fingers, palm):
    if expected <= 0 or len(row["substeps"]) != expected or row["grasp"] is not True:
        return False
    load = row["dynamic_load"]
    return bool(np.isfinite(load) and load >= .5 and all(
        np.isfinite(s["z"]) and s["z"] >= elevation
        and opposing_fingers(s["contacts"], fingers=fingers, palm=palm)
        for s in row["substeps"]
    ))


def physx_contacts(env, item):
    """Read CPU PhysX contacts on the item with signed orientation, including zero impulses."""
    if env.gpu_sim_enabled or env.num_envs != 1 or len(item._bodies) != 1:
        raise ValueError("single CPU scene required")
    body = item._bodies[0]
    contacts = []
    for contact in env.scene.get_contacts():
        entities = [b.entity for b in contact.bodies]
        if body.entity not in entities:
            continue
        i = entities.index(body.entity)
        for point in contact.points:
            normal = np.asarray(point.normal)
            impulse = np.asarray(point.impulse)
            contacts.append(dict(name=entities[1 - i].name, direction=1 - 2 * i,
                                 normal=normal.tolist(), impulse=impulse.tolist(),
                                 tangent=float(np.linalg.norm(impulse - (impulse @ normal) * normal))))
    return dict(z=float(item.pose.p[0, 2]), velocity=item.linear_velocity[0].tolist(), contacts=contacts)


def dynamic_load(before, substeps, *, dt, gravity):
    """Vertical force over weight for a free body with only gravity and measured contacts."""
    if (not substeps or not np.isfinite([dt, gravity, before]).all()
            or dt <= 0 or gravity <= 0):
        raise ValueError("missing or invalid substep dynamics")
    end = substeps[-1]["velocity"][2]
    if not np.isfinite(end):
        raise ValueError("invalid endpoint velocity")
    return 1. + (end - before) / (len(substeps) * dt * gravity)


def measured_socket(env, item, gripper, *, walls, table):
    """Measure the transformed stock footprint against the inner wall faces at one physics step."""
    model, data = env.sim.model, env.sim.data
    wall_ids = set()
    groups = [[], []]
    tops = []
    for name in walls:
        gid = model.geom_name2id(name)
        wall_ids.add(gid)
        if not np.allclose(np.abs(data.geom_xmat[gid].reshape(3, 3)), np.eye(3), atol=1e-9):
            raise ValueError("expected axis-aligned slot walls")
        axis = int(np.argmin(model.geom_size[gid, :2]))
        groups[axis].append((data.geom_xpos[gid, axis], model.geom_size[gid, axis]))
        tops.append(data.geom_xpos[gid, 2] + model.geom_size[gid, 2])
    if len(wall_ids) != 4 or max(tops) - min(tops) > 1e-8:
        raise ValueError("invalid socket geometry")
    inner = []
    for group in groups:
        (a, left), (b, right) = sorted(group)
        if a + left >= b - right:
            raise ValueError("no inner clearance")
        inner.append((a + left, b - right))
    if len(item.contact_geoms) != 1:
        raise ValueError("single stock box required")
    stock = model.geom_name2id(item.contact_geoms[0])
    radii = np.abs(data.geom_xmat[stock].reshape(3, 3)) @ model.geom_size[stock]
    xyz = data.geom_xpos[stock]
    gap = min(min(xyz[i] - lo, hi - xyz[i]) - radii[i] for i, (lo, hi) in enumerate(inner))
    hits = []
    for i in range(data.ncon):
        c = data.contact[i]
        if c.geom1 in wall_ids or c.geom2 in wall_ids:
            hits.append([int(c.geom1), int(c.geom2)])
    loads, touched = mujoco_loads(env, item, dict(giver=gripper.contact_geoms, surface=[table]))
    return dict(t=float(data.time), gap=float(gap), above=float(xyz[2] - radii[2] - min(tops)), hits=hits,
                pinch=bool(env._check_grasp(gripper, item)), load=loads["giver"], surface=loads["surface"],
                released="giver" not in touched, off_table="surface" not in touched)


def socket_score(samples, *, steps, per_step):
    if (len(samples) != steps * per_step or steps < 10 or per_step < 1
            or any(not np.isfinite([s["t"], s["gap"], s["above"], s["load"], s["surface"]]).all()
                   for s in samples)):
        raise ValueError("incomplete socket samples")
    for sample in samples:
        if (not isinstance(sample.get("hits"), list)
                or any(type(sample.get(k)) is not bool for k in ("pinch", "released", "off_table"))
                or (sample["released"] and (sample["pinch"] or sample["load"] != 0.))
                or (sample["off_table"] and sample["surface"] != 0.)):
            raise ValueError("missing or contradictory socket contact evidence")
    # Locate the first crossing independently of evidence for a valid grasp.
    if any(b["t"] <= a["t"] for a, b in zip(samples, samples[1:])):
        raise ValueError("non-increasing socket sample time")
    entry = next((i for i in range(1, len(samples))
                  if samples[i - 1]["above"] > 0 >= samples[i]["above"]), None)
    settled = samples[-10 * per_step:]
    contact = next((i for i, s in enumerate(samples) if s["hits"]), None)
    return dict(entry_substep=entry, first_wall_substep=contact,
                loaded_entry=entry is not None and all(
                    s["pinch"] and s["load"] >= .5 and s["off_table"] and s["gap"] > 0.
                    for s in samples[entry - 1:entry + 1]),
                clear=contact is None,
                settled=all(s["released"] and s["surface"] >= .5 and s["gap"] > 0. and s["above"] < 0.
                            for s in settled))


def handover_score(samples, *, steps, per_step, retained=False, minimum_height=.14):
    """Judge uninterrupted custody from the first lift through the full settling window."""
    if steps <= 10 or per_step < 1 or len(samples) != steps * per_step:
        raise ValueError("missing handover samples")
    # Legacy control-rate traces have no timestamps. Substeps always do.
    if per_step > 1 or any("t" in sample for sample in samples):
        times = [s.get("t") for s in samples]
        if (any(type(t) not in (float, int) or not np.isfinite(t) for t in times)
                or any(b <= a for a, b in zip(times, times[1:]))):
            raise ValueError("missing or non-increasing handover sample time")
    lifted = overlap = release = isolated = None
    loads = []

    def fail(i, reason):
        return dict(passed=False, first_bad=i + 1, reason=reason, lifted=lifted, overlap=overlap,
                    release=release, isolated=isolated)

    for i, row in enumerate(samples):
        giver, receiver = row["grasp"], row["receiver"]
        contact = set(row["touched"])
        a, b = row["loads"]["giver"], row["loads"]["receiver"]
        height = row["cube"][2]
        if (type(giver) is not bool or type(receiver) is not bool
                or not np.isfinite([height, a, b, row["loads"]["surface"]]).all()):
            return fail(i, "missing_contact_evidence")
        if lifted is None:
            if height < minimum_height:
                continue
            if not giver or receiver or "receiver" in contact:
                return fail(i, "missing_initial_single_holder")
            lifted = i + 1
        if (height < minimum_height or "surface" in contact or row["loads"]["surface"] != 0.
                or not (giver or receiver) or (giver and "giver" not in contact)
                or (receiver and "receiver" not in contact)):
            return fail(i, "loss_of_custody")
        if ("giver" not in contact and a != 0.) or ("receiver" not in contact and b != 0.):
            return fail(i, "force_without_contact")
        if release is None and not receiver:
            # A fresh receiver grasp requires new simultaneous load evidence.
            overlap = None
        if overlap is None and giver and receiver and min(a, b) > 0.:
            overlap = i + 1
        if not giver and release is None:
            if retained or not overlap or not receiver:
                return fail(i, "release_without_overlap")
            release = i + 1
        if release is not None and (giver or not receiver):
            return fail(i, "receiver_lost_after_transfer")
        if release is not None and "giver" not in contact and isolated is None:
            isolated = i + 1
        if isolated is not None and "giver" in contact:
            return fail(i, "donor_recontact")
        if i >= len(samples) - 10 * per_step:
            if retained and (not giver or "receiver" in contact):
                return fail(i, "giver_not_isolated")
            if not retained and isolated is None:
                return fail(i, "receiver_not_isolated")
        loads.append(a + b)
        if (i + 1) % per_step == 0:
            if np.mean(loads) < .5:
                return fail(i, "inadequate_window_load")
            loads.clear()
    if lifted is None or lifted > (steps - 10) * per_step:
        return fail(steps * per_step - 1, "unverified_lift")
    return dict(passed=True, lifted=lifted, overlap=overlap, release=release, isolated=isolated)
