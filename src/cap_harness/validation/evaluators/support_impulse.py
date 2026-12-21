"""Evaluator-only quasi-static support audit. Does not modify common-ten endpoints."""

from contextlib import contextmanager
from unittest.mock import patch

import numpy as np

VERSION = "support-impulse-1"


def assess(trace, minimum):
    unknown = dict(version=VERSION, supported=None)
    if type(minimum) not in (float, int) or not np.isfinite(float(minimum)) or minimum < 0:
        return unknown
    if not isinstance(trace, (list, tuple)) or len(trace) != 11 or any(
        not isinstance(period, (list, tuple)) or len(period) != 25 for period in trace
    ):
        return unknown
    samples = [s for period in trace for s in period]
    if any(not isinstance(s, dict) or type(s.get("trapped")) is not bool for s in samples):
        return unknown
    try:
        a = np.asarray(
            [[s[k] for k in ("load", "other", "total", "dv", "speed", "z")] for s in samples],
            dtype=float,
        )
        axes = np.asarray([s["axis"] for s in samples], dtype=float)
    except (KeyError, TypeError, ValueError):
        return unknown
    if (
        a.shape != (275, 6) or axes.shape != (275, 3)
        or not np.isfinite(a).all() or not np.isfinite(axes).all()
        or not np.allclose(np.linalg.norm(axes, axis=1), 1.0, atol=1e-6)
        or np.any(a[:, (1, 4)] < 0)
    ):
        return unknown
    loads, other, total, dv = a[:, :4].reshape(11, 25, 4).mean(axis=1).T
    residual = abs(total - 1 - dv)
    gap = longest = 0
    for load in a[:, 0]:
        gap = gap + 1 if load <= 0 else 0
        longest = max(gap, longest)
    angle = np.arccos(np.clip(axes @ axes[0], -1, 1)).max()
    reasons = {
        "underloaded": loads.min() < max(0.8, minimum),
        "overloaded": loads.max() > 1.2,
        "compression": other.max() > 0.2,
        "trapped": any(s["trapped"] for s in samples),
        "momentum": residual.max() > 0.1,
        "flight": longest > 5,
        "speed": a[:, 4].max() > 0.05,
        "height": np.ptp(a[:, 5]) > 0.002,
        "rotation": angle > 0.05,
    }
    failed = [k for k, v in reasons.items() if v]
    return dict(
        version=VERSION,
        supported=not failed,
        failed=failed,
        mean_load=loads.tolist(),
        other_normal=other.tolist(),
        residual=residual.tolist(),
        max_gap_ms=2 * longest,
        speed=float(a[:, 4].max()),
        dz=float(np.ptp(a[:, 5])),
        angle=float(angle),
    )


def review_support(receipt):
    """Recompute the development veto for every declared item, never promote a failure."""
    if receipt.get("replay_status") != "complete":
        return None
    required = (receipt.get("declaration") or {}).get("support")
    audits = receipt.get("support_audit")
    if not required or not isinstance(audits, dict) or len(audits) != len(required):
        return None
    if set(audits) != {spec["item"] for spec in required}:
        return None
    values = []
    for spec in required:
        saved = audits[spec["item"]]
        if not isinstance(saved, dict):
            return None
        result = assess(saved.get("trace"), spec.get("minimum_weight_fraction"))
        if result["supported"] is None:
            values.append(None)
            continue
        if any(saved.get(k) != v for k, v in result.items()):
            raise ValueError(f"support audit conflicts with trace for {spec['item']}")
        values.append(result["supported"])
    if False in values:
        return False
    return None if None in values else True


def velocity(model, data, body):
    return data.qvel[model.jnt_dofadr[model.body_jntadr[body]] :][:3].copy()


def measure(model, data, body, items, surfaces, before):
    import mujoco

    g = np.linalg.norm(model.opt.gravity)
    weight = g * model.body_subtreemass[body]
    if not items or not surfaces or weight <= 0 or model.opt.timestep != 0.002:
        return None
    total = load = other = 0.0
    trapped = False
    contacts = []
    for i, c in enumerate(data.contact):
        if (c.geom1 in items) == (c.geom2 in items):
            continue
        direction, geom = (-1, c.geom2) if c.geom1 in items else (1, c.geom1)
        wrench = np.zeros(6)
        mujoco.mj_contactForce(model, data, i, wrench)
        axes = c.frame.reshape(3, 3)
        nz = float(direction * axes[0, 2])
        z = float(direction * (axes.T @ wrench[:3])[2] / weight)
        total += z
        normal = float(wrench[0] / weight)
        name = model.body(model.geom_bodyid[geom]).name + "/" + model.geom(geom).name
        if geom in surfaces and nz >= 0.7:
            load += z
        else:
            other += normal
        if normal > 0 and any(s in name.lower() for s in ("finger", "gripper", "door")):
            trapped = True
        contacts.append([int(geom), name, normal, nz, z])
    v = velocity(model, data, body)
    return dict(
        load=load,
        other=other,
        trapped=trapped,
        total=total,
        dv=float((v[2] - before[2]) / (g * 0.002)),
        speed=float(np.linalg.norm(v)),
        z=float(data.xpos[body, 2]),
        axis=data.xmat[body].reshape(3, 3)[:, 2].tolist(),
        contacts=contacts,
    )


@contextmanager
def capture(physics):
    from .contact_path import sample

    sim = physics.env.sim
    model, data = physics.model._model, physics.data._data
    step = sim.step
    specs = {}
    for spec in physics.supports:
        role = spec["item"]
        item = physics._object(role)
        if item is not None:
            body = model.body(item.root_body).id
            if model.body_jntnum[body] == 1 and model.jnt_type[model.body_jntadr[body]] == 0:
                specs[role] = body, physics._body_geoms(role), physics.support_surfaces[role]
    samples = {spec["item"]: [] for spec in physics.supports}

    def instrumented():
        before = {r: velocity(model, data, b) for r, (b, _, _) in specs.items()}
        step()
        for role, args in specs.items():
            samples[role].append(sample(model, data, *args, before[role]))

    with patch.object(sim, "step", instrumented):
        yield samples
