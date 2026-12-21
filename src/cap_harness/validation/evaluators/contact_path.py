"""Evaluator-only contact paths for settled free bodies. Forces are in body weights."""

import numpy as np

from .support_impulse import assess, measure, velocity

VERSION = "contact-path-1"


def sample(model, data, body, items, surfaces, before, *, shared=(), active=()):
    """Sample immediately after mj_step. Keep the original impulse fields intact."""
    import mujoco as mj

    row = measure(model, data, body, items, surfaces, before)
    if row is None:
        return None
    weight = model.body_subtreemass[body] * np.linalg.norm(model.opt.gravity)
    dof = model.jnt_dofadr[model.body_jntadr[body]]
    pairs = []
    net = np.zeros(3)
    for i, c in enumerate(data.contact):
        if (c.geom1 in items) == (c.geom2 in items):
            continue
        a, b, sign = (c.geom1, c.geom2, -1) if c.geom1 in items else (c.geom2, c.geom1, 1)
        wrench = np.zeros(6)
        mj.mj_contactForce(model, data, i, wrench)
        axes = sign * c.frame.reshape(3, 3)
        fn = axes[0] * wrench[0] / weight
        ft = axes[1:].T @ wrench[1:3] / weight
        net += fn + ft
        jac = np.zeros((3, model.nv))
        relative = np.zeros(3)
        for geom, direction in ((a, 1), (b, -1)):
            mj.mj_jac(model, data, jac, None, c.pos, model.geom_bodyid[geom])
            relative += direction * (jac @ data.qvel)
        role = "other"
        if b in surfaces:
            role = "base"
        if b in shared:
            role = "shared"
        if b in active:
            role = "active"
        pairs.append(
            dict(
                item=int(a),
                other=int(b),
                role=role,
                normal=fn.tolist(),
                friction=ft.tolist(),
                relative_m_s=relative.tolist(),
                point_m=c.pos.tolist(),
            )
        )
    constraint = data.qfrc_constraint[dof : dof + 3] / weight - net
    external = (data.qfrc_applied[dof : dof + 3] + data.xfrc_applied[body, :3]) / weight
    v = velocity(model, data, body)
    row.update(
        pairs=pairs,
        constraint=constraint.tolist(),
        applied=external.tolist(),
        time_s=float(data.time),
        delta_kinetic_j=float(0.5 * model.body_mass[body] * (v @ v - before @ before)),
    )
    return row


def diagnose(trace, *, allow_shared=False):
    """Reconstruct permitted vertical support independently of single-normal filtering."""
    unknown = dict(version=VERSION, supported=None, released=None, kind="unknown")
    if assess(trace, 0.5)["supported"] is None:
        return unknown
    adjusted, times, energy = [], [], []
    paths = set()
    reasons = set()
    try:
        for period in trace:
            window = []
            for row in period:
                times.append(row["time_s"])
                energy.append(row["delta_kinetic_j"])
                load = other = 0.0
                trapped = row["trapped"]
                if not isinstance(row["pairs"], list) or len(row["pairs"]) != len(row["contacts"]):
                    return unknown
                forces = np.asarray([row["constraint"], row["applied"]], dtype=float)
                if forces.shape != (2, 3) or not np.isfinite(forces).all():
                    return unknown
                if np.linalg.norm(forces) > 0.1:
                    reasons.add("external")
                for pair, contact in zip(row["pairs"], row["contacts"], strict=True):
                    vectors = np.asarray(
                        [pair[k] for k in ("normal", "friction", "relative_m_s", "point_m")]
                    )
                    if vectors.shape != (4, 3) or not np.isfinite(vectors).all():
                        return unknown
                    fn, ft, rel, _ = vectors
                    n = np.linalg.norm(fn)
                    z = fn[2] + ft[2]
                    if (
                        pair["other"] != contact[0]
                        or abs(n - contact[2]) > 1e-6
                        or abs(z - contact[4]) > 1e-6
                    ):
                        return unknown
                    if n <= 1e-7:
                        continue
                    role = pair["role"]
                    if role == "active" or trapped:
                        trapped = True
                        reasons.add("active")
                    if role == "other" or (role == "shared" and not allow_shared):
                        other += n
                        if n > 0.2:
                            reasons.add("wrong")
                    elif fn[2] < 0.25 * n or n > 3:
                        other += n
                        reasons.add("wedged")
                    else:
                        if np.linalg.norm(rel) > 0.05:
                            reasons.add("sliding")
                        paths.add(
                            "shared"
                            if role == "shared"
                            else "curved"
                            if fn[2] < 0.94 * n
                            else "floor"
                        )
                        load += z
                window.append(dict(row, load=load, other=other, trapped=trapped))
            adjusted.append(window)
        if (
            not np.isfinite(energy).all()
            or not np.isfinite(times).all()
            or not np.allclose(np.diff(times), 0.002, atol=1e-9)
        ):
            return unknown
    except (KeyError, TypeError, ValueError, IndexError):
        return unknown
    result = assess(adjusted, 0.5)
    if result["supported"] is None:
        return unknown
    ordered = ["active", "external", "wedged", "wrong", "sliding", "shared", "curved", "floor"]
    kind = next((k for k in ordered if k in reasons or k in paths), "flight")
    return dict(
        version=VERSION,
        supported=result["supported"] and not reasons,
        kind=kind,
        released="active" not in reasons,
        paths=sorted(paths),
        delta_kinetic_j=sum(energy),
        failed=sorted(reasons.union(result["failed"])),
    )
