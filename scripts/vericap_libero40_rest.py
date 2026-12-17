"""Diagnostic only: a short gentle turning load followed by free settling."""

import csv
from functools import lru_cache
from itertools import product
from multiprocessing import get_context
import time

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from vericap_libero40_seating import OUT, model

from cap_harness.artifacts import atomic_json


@lru_cache(None)
def rig():
    return mujoco.MjModel.from_xml_path(str(OUT / "component.xml")), model()[1]


def bench(case):
    start = time.process_time()
    pitch, roll, axis, torque, press = case
    m, corners = rig()
    R = Rotation.from_euler("y", pitch, degrees=True) * Rotation.from_euler("z", roll, degrees=True)
    h = R.apply(corners)[:, 2]
    if np.ptp(h) >= 0.142:
        return None
    d = mujoco.MjData(m)
    d.qpos[2] = 0.0011 - h.min()
    d.qpos[3:] = R.as_quat()[[3, 0, 1, 2]]
    d.xfrc_applied[1, axis] = torque
    d.xfrc_applied[1, 2] = -press
    mujoco.mj_step(m, d, nstep=100)
    d.xfrc_applied[1] = 0
    mujoco.mj_step(m, d, nstep=4900)
    force = np.zeros(6)
    floor = np.zeros(2000)
    top = np.zeros(2000)
    z = d.qpos[2]
    for n in range(2000):
        mujoco.mj_step(m, d)
        for k in range(d.ncon):
            c = d.contact[k]
            mujoco.mj_contactForce(m, d, k, force)
            f = (c.frame.reshape(3, 3)[:, 2] @ force[:3]) / (m.body_mass[1] * 9.81)
            if c.geom1 == 0 or c.geom2 == 0:
                floor[n] += f if c.geom1 == 0 else -f
            else:
                top[n] += f if c.geom1 == 1 else -f
    mat = Rotation.from_quat(d.qpos[[4, 5, 6, 3]]).as_matrix()
    blocks = np.lib.stride_tricks.sliding_window_view((floor >= 0.5).reshape(-1, 25), 11, axis=0)
    return dict(
        pitch=pitch,
        roll=roll,
        axis=axis,
        torque=torque,
        press=press,
        sustained=blocks.all(axis=-1).mean(),
        min=floor.min(),
        mean=floor.mean(),
        ceiling=top.mean(),
        z=d.qpos[2],
        dz=d.qpos[2] - z,
        up=mat[2, 2],
        handle=mat[2, 0],
        cpu_s=time.process_time() - start,
        substeps=7000,
    )


if __name__ == "__main__":
    start = time.monotonic()
    dest = OUT / "rest.csv"
    rows = list(csv.DictReader(dest.open())) if dest.exists() else []
    seen = {
        tuple(float(row[k]) for k in ("pitch", "roll", "axis", "torque", "press")) for row in rows
    }
    cases = product(
        [5, 15, 45, 65, 80, 89, 90, 95, 110, 130, 150, 170],
        range(0, 360, 20),
        [3, 4],
        [-0.04, -0.012, 0.012, 0.04],
        [0.0, 0.7],
    )
    with dest.open("a") as file, get_context("spawn").Pool(10) as pool:
        writer = None
        for record in pool.imap(bench, [c for c in cases if c not in seen], chunksize=5):
            if not record:
                continue
            if writer is None:
                writer = csv.DictWriter(file, record.keys())
                if not rows:
                    writer.writeheader()
            writer.writerow(record)
            file.flush()
    rows = list(csv.DictReader(dest.open()))
    atomic_json(
        OUT / "rest-account.json",
        dict(
            cases=len(rows),
            substeps=len(rows) * 7000,
            cpu_s=sum(float(row["cpu_s"]) for row in rows),
            wall_s=time.monotonic() - start,
        ),
    )
    print(len(rows), max(float(r["sustained"]) for r in rows))
