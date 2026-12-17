"""Passive cup on an enclosed shelf. No policy, controls, or task reset."""

import csv
from functools import lru_cache
from multiprocessing import get_context
import time

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from vericap_libero40_seating import OUT, model

from cap_harness.artifacts import atomic_json


@lru_cache(None)
def chamber():
    m, corners = model()
    spec = mujoco.MjSpec.from_string((OUT / "component.xml").read_text())
    return spec.compile(), corners


def one(case):
    pitch, roll, height, v = case
    t = time.process_time()
    m, corners = chamber()
    R = Rotation.from_euler("y", pitch, degrees=True) * Rotation.from_euler("z", roll, degrees=True)
    h = R.apply(corners)[:, 2]
    if np.ptp(h) + height >= 0.144:
        return None
    d = mujoco.MjData(m)
    d.qpos[:3] = [0, 0, height - h.min()]
    d.qpos[3:] = R.as_quat()[[3, 0, 1, 2]]
    d.qvel[2] = -v
    mujoco.mj_step(m, d, nstep=5500)
    force = np.empty(6)
    loads = np.zeros(2500)
    roof = 0
    for i in range(len(loads)):
        mujoco.mj_step(m, d)
        for k in range(d.ncon):
            x = d.contact[k]
            if x.geom1 == 1 or x.geom2 == 1:
                roof += 1
                continue
            mujoco.mj_contactForce(m, d, k, force)
            loads[i] += (
                (1 if x.geom1 == 0 else -1)
                * (x.frame.reshape(3, 3)[:, 2] @ force[:3])
                / (m.body_mass[1] * 9.81)
            )
    M = Rotation.from_quat(d.qpos[[4, 5, 6, 3]]).as_matrix()
    st = np.lib.stride_tricks.sliding_window_view((loads >= 0.5).reshape(-1, 25), 11, axis=0)
    return dict(
        pitch=pitch,
        roll=roll,
        height=height,
        v=v,
        load=loads.mean(),
        low=loads.min(),
        sustained=st.all(axis=-1).mean(),
        ceiling=roof,
        z=d.qpos[2],
        up=M[2, 2],
        handle=M[2, 0],
        cpu_s=time.process_time() - t,
        substeps=8000,
    )


if __name__ == "__main__":
    import copy
    import xml.etree.ElementTree as ET

    start = time.monotonic()
    doc = OUT / "floor.xml"
    if not doc.exists():
        mujoco.mj_saveLastXML(str(doc), model()[0])
    tree = ET.parse(doc)
    body = tree.find(".//worldbody")
    ceiling = copy.deepcopy(body.find("geom"))
    ceiling.set("name", "ceiling")
    ceiling.set("pos", "0 0 .156")
    body.insert(1, ceiling)
    tree.write(OUT / "component.xml")
    grid = [
        (pitch, roll, h, v)
        for pitch in np.arange(73.0, 105.1, 1.0)
        for roll in (0.0, 5.0, 15.0, 25.0, 35.0, 45.0, 60.0, 90.0, 120.0, 150.0, 180.0)
        for h, v in ((0.0012, 0.0), (0.003, 0.05))
    ]
    dest = OUT / "ceiling.csv"
    rows = list(csv.DictReader(dest.open())) if dest.exists() else []
    done = {tuple(float(r[k]) for k in ("pitch", "roll", "height", "v")) for r in rows}
    with dest.open("a") as f, get_context("spawn").Pool(7) as pool:
        writer = None
        for row in pool.imap(one, [x for x in grid if x not in done], chunksize=4):
            if row is None:
                continue
            if writer is None:
                writer = csv.DictWriter(f, list(row))
                if not rows:
                    writer.writeheader()
            writer.writerow(row)
            f.flush()
    rows = list(csv.DictReader(dest.open()))
    atomic_json(
        OUT / "ceiling-account.json",
        dict(
            cases=len(rows),
            cpu_s=sum(float(r["cpu_s"]) for r in rows),
            substeps=len(rows) * 8000,
            wall_s=time.monotonic() - start,
        ),
    )
    print("accepted", len(rows), "best", max(float(r["sustained"]) for r in rows))
