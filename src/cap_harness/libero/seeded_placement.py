"""Resolve existing vertical overlaps in opt-in procedural development scenes.

The scene generator runs once before the normal reset controls. It does not
inspect a task, its score, or the robot policy. Saved initial states do not
use this generator.
"""

from __future__ import annotations

from unittest.mock import patch

import numpy as np

from .adapter import LiberoAdapter

VERSION = "seeded-clearance-v3"
ENGINE = "3.4.0"
MAX_LIFT_M = 0.05
MAX_DESCENT_M = 0.2
EPS_M = 1e-7


class PlacementConflict(ValueError):
    """Keep evaluator evidence out of the exception text and policy inputs."""

    def __init__(self, message, *, evidence=None):
        super().__init__(message)
        self.evidence = evidence


LATERAL = "lateral overlap needs a different scene"


def _conflict(model, data, scratch, contact, changes, *, reason="constrained"):
    """Identify the rejecting contact in the scratch state, before any edits commit."""
    import mujoco as mj

    distance, first, second, normal_z, g1, g2 = contact

    def member(body, geom):
        start = int(model.body_jntadr[body])
        joints = range(start, start + int(model.body_jntnum[body]))
        return dict(welded_body=int(body), body_name=model.body(body).name,
                    geometry=int(geom), geometry_name=model.geom(geom).name,
                    geometry_body=int(model.geom_bodyid[geom]),
                    position=scratch.geom_xpos[geom].tolist(), free_address=_free_address(model, body),
                    joint_types=[mj.mjtJoint(int(model.jnt_type[j])).name for j in joints])

    return PlacementConflict(
        LATERAL if reason == "lateral" else "cannot resolve overlap with a constrained body",
        evidence=dict(version=VERSION, engine=ENGINE, distance_m=distance, normal_z=normal_z,
                      members=[member(first, g1), member(second, g2)],
                      sampled_qpos=data.qpos.tolist(), rejected_qpos=scratch.qpos.tolist(),
                      reason=reason, changes=changes, uncommitted_changes=len(changes)),
    )


def _free_address(model, body):
    import mujoco as mj

    if model.body_jntnum[body] != 1:
        return None
    joint = model.body_jntadr[body]
    if model.jnt_type[joint] != mj.mjtJoint.mjJNT_FREE:
        return None
    return int(model.jnt_qposadr[joint])


def placement_state(model, data):
    """Capture contacts on a scratch copy. Never advance a reset to diagnose rejection."""
    import mujoco as mj

    scratch = mj.MjData(model)
    scratch.qpos[:] = data.qpos
    scratch.qvel[:] = data.qvel
    mj.mj_fwdPosition(model, scratch)
    return dict(qpos=scratch.qpos.tolist(), contacts=_contacts(model, scratch))


def _contacts(model, scratch):
    """Record the ordered contact frame, including the identity of any fixed support."""
    contacts = []
    for c in scratch.contact:
        a, b = (int(model.body_weldid[model.geom_bodyid[g]]) for g in c.geom)
        free = [_free_address(model, i) for i in (a, b)]
        if c.dist < -EPS_M and a != b and free != [None, None]:
            contacts.append(dict(geoms=list(map(int, c.geom)), bodies=[a, b],
                                 distance_m=float(c.dist), normal_z=float(c.frame[2]),
                                 free=free, workspace_base=[bool(horizontal_base(model, g)) for g in c.geom]))
    return contacts


def _overlaps(model, scratch):
    import mujoco as mj

    mj.mj_fwdPosition(model, scratch)
    pairs = {}
    for contact in scratch.contact:
        if contact.dist >= -EPS_M:
            continue
        first, second = (int(model.body_weldid[model.geom_bodyid[g]]) for g in contact.geom)
        if first == second:
            continue
        a = _free_address(model, first)
        b = _free_address(model, second)
        if a is None and b is None:
            continue
        key = tuple(sorted((first, second)))
        if key not in pairs or pairs[key][0] > contact.dist:
            pairs[key] = (
                float(contact.dist),
                first,
                second,
                float(contact.frame[2]),
                *(int(i) for i in contact.geom),
            )
    return pairs


def horizontal_base(model, geom):
    """Identify the fixed workspace surface, excluding walls and robot links."""
    body = model.geom_bodyid[geom]
    name = model.body(body).name
    return model.body_weldid[body] == 0 and (
        name in {"floor", "table", "living_room_table_col"}
        or model.geom(geom).name in {"floor", "table_collision"}
    )


def _lower_stack_member(model, scratch, lower, upper):
    """Find the first actual supporting geometry, without taking a physics step."""
    pair = tuple(sorted((lower, upper)))
    z = _free_address(model, upper) + 2
    before = float(scratch.qpos[z])
    # Scan downward in 1 mm increments to avoid skipping thin shell geometry.
    for step in range(1, round(MAX_DESCENT_M / 0.001) + 1):
        hi = step * 0.001
        scratch.qpos[z] = before - hi
        hits = _overlaps(model, scratch)
        if pair in hits:
            break
        if any(upper in key for key in hits):
            raise ValueError("obstacle below the sampled stack")
    else:
        raise ValueError("declared stack has no supporting contact")
    lo = hi - 0.001
    while hi - lo > EPS_M:
        mid = (hi + lo) / 2
        scratch.qpos[z] = before - mid
        if pair in _overlaps(model, scratch):
            hi = mid
        else:
            lo = mid
    scratch.qpos[z] = before - hi
    _, first, _, nz, g1, g2 = _overlaps(model, scratch)[pair]
    if first == upper:
        g1, g2, nz = g2, g1, -nz
    if nz <= 0 or (not lower and (nz < 1 - 1e-6 or not horizontal_base(model, g1))):
        raise ValueError("initial stack touches the wrong support")
    scratch.qpos[z] = before - lo
    return dict(
        kind="declared_stack",
        lower=model.body(model.geom_bodyid[g1]).name,
        upper=model.body(upper).name,
        lower_fixed=lower == 0,
        geom_pair=[g1, g2],
        z_address=z,
        normal_z=nz,
        before_m=before,
        after_m=float(scratch.qpos[z]),
    )


def _support_patch(model, scratch, lower, upper, on_surface):
    """Require a vertical patch and an opposing patch on the same pair of shells."""
    if not {lower, upper}.issubset(on_surface):
        return None
    candidates = []
    for c in scratch.contact:
        if c.dist >= -EPS_M:
            continue
        a, b = (int(model.body_weldid[model.geom_bodyid[g]]) for g in c.geom)
        if (a, b) == (lower, upper):
            candidates.append((float(c.frame[2]), int(c.geom1), int(c.geom2)))
        elif (a, b) == (upper, lower):
            candidates.append((-float(c.frame[2]), int(c.geom2), int(c.geom1)))
    if not candidates or min(candidates)[0] >= 0 or max(candidates)[0] < 0.7:
        return None
    nz, g1, g2 = max(candidates)
    return dict(normal_z=nz, geom_pair=[g1, g2], contacts=len(candidates))


def clear_seeded_overlaps(model, data, *, stacks=(), on_surface=()):
    """Plan corrections on a scratch state and commit only after all pairs clear.

    Each pair fixes the lower body and raises the free upper body. A fixed
    horizontal support and an oblique contact between two loose objects can
    be resolved this way. Lateral, robot, and articulated contacts are rejected.
    """
    import mujoco as mj

    if mj.mj_versionString() != ENGINE or mj.__version__ != ENGINE:
        raise ValueError("unregistered scene generator engine")
    scratch = mj.MjData(model)
    scratch.qpos[:] = data.qpos
    scratch.qvel[:] = data.qvel
    if not np.isfinite(scratch.qpos).all() or not np.isfinite(scratch.qvel).all():
        raise ValueError("nonfinite procedural placement")
    changes = []
    for lower, upper in stacks:
        if _free_address(model, lower) is None or _free_address(model, upper) is None:
            raise ValueError("expected two free stack members")
        for base, body in ((0, lower), (lower, upper)):
            if tuple(sorted((base, body))) not in _overlaps(model, scratch):
                changes.append(_lower_stack_member(model, scratch, base, body))
    for _ in range(2 * model.njnt + 1):
        pairs = _overlaps(model, scratch)
        if not pairs:
            for edit in changes:
                address = edit["z_address"]
                data.qpos[address] = scratch.qpos[address]
            return dict(version=VERSION, changes=changes)
        pair = min(pairs, key=lambda key: pairs[key][0])
        dist, lower, upper, nz, low_geom, high_geom = pairs[pair]
        if nz < 0:
            lower, upper = upper, lower
            low_geom, high_geom = high_geom, low_geom
        addr = _free_address(model, upper)
        if addr is None or (lower and _free_address(model, lower) is None):
            error = _conflict(model, data, scratch, pairs[pair], changes)
            error.evidence["rejected_contacts"] = _contacts(model, scratch)
            raise error
        patch_evidence = None
        if lower and 0 < abs(nz) < 0.7:
            patch_evidence = _support_patch(model, scratch, lower, upper, on_surface)
        if abs(nz) < (0.7 if lower else 1.0 - 1e-6) and patch_evidence is None:
            error = _conflict(model, data, scratch, pairs[pair], changes, reason="lateral")
            error.evidence["rejected_contacts"] = _contacts(model, scratch)
            raise error
        support = model.body(model.geom_bodyid[low_geom]).name
        if not lower and not horizontal_base(model, low_geom):
            raise ValueError("unregistered static support")
        z = addr + 2
        before = float(scratch.qpos[z])
        lo, hi = 0.0, -dist / abs(nz) + EPS_M
        room = MAX_LIFT_M - max(0.0, before - data.qpos[z])
        # Bracket separation geometrically. Never simulate a trial or pick
        # a position based on how it settles.
        while True:
            hi = min(hi, room)
            scratch.qpos[z] = before + hi
            if pair not in _overlaps(model, scratch):
                break
            if hi >= room:
                raise ValueError("vertical clearance exceeds the registered range")
            lo, hi = hi, hi * 2
        while hi - lo > EPS_M:
            mid = (hi + lo) / 2
            scratch.qpos[z] = before + mid
            if pair in _overlaps(model, scratch):
                lo = mid
            else:
                hi = mid
        scratch.qpos[z] = before + hi
        changes.append(
            dict(
                kind="clear_overlap",
                lower=support,
                upper=model.body(upper).name,
                lower_fixed=lower == 0,
                geom_pair=[low_geom, high_geom],
                z_address=z,
                initial_gap_m=dist,
                normal_z=abs(nz),
                before_m=before,
                after_m=float(scratch.qpos[z]),
                **({"support_patch": patch_evidence} if patch_evidence else {}),
            )
        )
    raise ValueError("unresolved interpenetration in procedural placement")


class SeededClearanceAdapter(LiberoAdapter):
    """Explicit development adapter. Use after asset interventions and before reset ticks."""

    def __init__(self, **kwargs):
        if kwargs.get("init_mode") != "seeded":
            raise ValueError("clearance projection is limited to seeded development")
        super().__init__(**kwargs)

    def _settle(self, env):
        host = env.env
        sim = host.sim
        on = {
            fact[1]: fact[2]
            for fact in host.parsed_problem["initial_state"]
            if len(fact) == 3 and fact[0] == "on"
        }
        stacks = [
            (host.obj_body_id[base], host.obj_body_id[item])
            for item, base in on.items()
            if item in host.objects_dict
            and base in host.objects_dict
            and ("table_" in on.get(base, "") or on.get(base, "").startswith("floor_"))
        ]
        model, data = sim.model._model, sim.data._data
        before = data.qpos.tolist()
        on_surface = {
            host.obj_body_id[item] for item, base in on.items()
            if item in host.objects_dict and ("table_" in base or base.startswith("floor_"))
        }
        try:
            self.placement_evidence = clear_seeded_overlaps(
                model, data, stacks=stacks, on_surface=on_surface
            )
        except PlacementConflict as exc:
            if getattr(self, "trace_development_geometry", False) and exc.evidence:
                # clear_seeded_overlaps writes only on success, so the live state
                # still describes the instant just before clearance.
                prior = placement_state(model, data)
                exc.evidence.update(before_clearance=prior,
                                    raw_sample=getattr(self, "_original_placement", prior),
                                    committed=False, settle_ticks=0)
            raise
        poses = []
        self.placement_evidence.update(
            sampled_qpos=before,
            constructed_qpos=data.qpos.tolist(),
            reset_qpos=poses,
        )
        step = env.step

        def capture(action):
            result = step(action)
            poses.append(data.qpos.tolist())
            return result

        with patch.object(env, "step", capture):
            super()._settle(env)
        if len(poses) != self.post_settle_steps:
            raise ValueError("incomplete reset evidence")
