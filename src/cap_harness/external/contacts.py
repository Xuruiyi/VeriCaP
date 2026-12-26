"""Measured contact forces. Keep evaluator geometry outside policy observations."""

from __future__ import annotations

import numpy as np


def mujoco_loads(env, item, supporters):
    """Signed force on the item along -gravity in units of item weight."""
    import mujoco

    model, data = env.sim.model, env.sim.data
    gravity = np.asarray(model.opt.gravity)
    mass = float(model.body_subtreemass[model.body_name2id(item.root_body)])
    if mass <= 0 or not np.linalg.norm(gravity) or not item.contact_geoms:
        raise ValueError("missing mass, gravity or item geometry")
    objects = {model.geom_name2id(n) for n in item.contact_geoms}
    groups = {k: {model.geom_name2id(n) for n in names} for k, names in supporters.items()}
    if not all(groups.values()) or any(group & objects for group in groups.values()):
        raise ValueError("empty or self-supporting contact group")
    loads = dict.fromkeys(groups, 0.0)
    touched = set()
    for i in range(data.ncon):
        c = data.contact[i]
        a, b = int(c.geom1), int(c.geom2)
        if (a in objects) == (b in objects):
            continue
        other = b if a in objects else a
        wrench = np.zeros(6)
        mujoco.mj_contactForce(model._model, data._data, i, wrench)
        force = c.frame.reshape(3, 3).T @ wrench[:3]
        fraction = float(force @ gravity / (mass * (gravity @ gravity)))
        for name, geoms in groups.items():
            if other in geoms:
                touched.add(name)
                loads[name] += fraction if a in objects else -fraction
    return loads, touched


def physx_loads(env, item, supporters):
    g = np.asarray(env.sim_config.scene_config.gravity, dtype=float)
    weight = float(item.mass.item()) * (g @ g)
    if not np.isfinite(weight) or weight <= 0 or not all(supporters.values()):
        raise ValueError("invalid weight or empty contact group")
    loads, touched = {}, set()
    for name, links in supporters.items():
        forces = np.array([env.scene.get_pairwise_contact_forces(item, link)[0].cpu().numpy()
                           for link in links])
        if not np.isfinite(forces).all():
            raise ValueError("invalid contact measurement")
        if np.any(forces):
            touched.add(name)
        loads[name] = -float(forces.sum(axis=0) @ g) / weight
    return loads, touched
