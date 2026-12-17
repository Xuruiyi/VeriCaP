"""Diagnostic contact experiment on isolated components, without a robot or task.

Apply a brief lateral settling force, remove it, and measure sustained load
across every sampling phase. No episode files or task controls are used.
"""

from __future__ import annotations

import argparse
import csv
from itertools import product
from multiprocessing import get_context
import time

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from vericap_libero40_seating import OUT, model

from cap_harness.artifacts import atomic_json


def bench(case):
    shape, pitch, roll, yaw, force_n = case
    start = time.process_time()
    m, corners = model(shape)
    d = mujoco.MjData(m)
    rot = (
        Rotation.from_euler("z", yaw, degrees=True)
        * Rotation.from_euler("y", pitch, degrees=True)
        * Rotation.from_euler("z", roll, degrees=True)
    )
    xyz = rot.apply(corners)
    d.qpos[0] = -xyz[:, 0].max() - 0.0012
    if shape == "corner":
        d.qpos[1] = -xyz[:, 1].max() - 0.0012
    d.qpos[2] = -xyz[:, 2].min() + 0.0014
    d.qpos[3:] = rot.as_quat()[[3, 0, 1, 2]]
    load = m.body_mass[1] * 9.81
    d.xfrc_applied[1, :3] = [force_n, force_n if shape == "corner" else 0.0, -force_n * 0.5]
    mujoco.mj_step(m, d, nstep=100)
    d.xfrc_applied[1] = 0.0
    mujoco.mj_step(m, d, nstep=4900)
    z0 = float(d.qpos[2])
    data = np.zeros(2000)
    wrench = np.empty(6)
    for k in range(len(data)):
        mujoco.mj_step(m, d)
        for j in range(d.ncon):
            contact = d.contact[j]
            if contact.geom1 != 0 and contact.geom2 != 0:
                continue
            mujoco.mj_contactForce(m, d, j, wrench)
            data[k] += (
                (1 if contact.geom1 == 0 else -1)
                * (contact.frame.reshape(3, 3)[:, 2] @ wrench[:3])
                / load
            )
    R = Rotation.from_quat(d.qpos[[4, 5, 6, 3]]).as_matrix()
    blocks = np.lib.stride_tricks.sliding_window_view((data >= 0.5).reshape(-1, 25), 11, axis=0)
    return dict(
        shape=shape,
        pitch=pitch,
        roll=roll,
        yaw=yaw,
        force_n=force_n,
        up=R[2, 2],
        handle=R[2, 0],
        mean=data.mean(),
        low=data.min(),
        sustained=blocks.all(axis=-1).mean(),
        z=d.qpos[2],
        dz=d.qpos[2] - z0,
        substeps=7000,
        cpu_s=time.process_time() - start,
    )


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("geometry", choices=("wall", "corner"))
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    shape = args.geometry
    angles = [0] if shape == "wall" else [0, 45, 90, 135]
    cases = list(product([shape], range(15, 180, 15), range(0, 360, 15), angles, [0.4, 2.0]))
    file = OUT / f"braced-{shape}.csv"
    rows = list(csv.DictReader(file.open())) if file.is_file() else []
    for i, row in enumerate(rows):
        assert [float(row[k]) for k in ("pitch", "roll", "yaw", "force_n")] == list(cases[i][1:])
    if len(rows) == len(cases):
        return
    with file.open("a") as stream, get_context("spawn").Pool(args.jobs) as pool:
        writer = None
        for row in pool.imap(bench, cases[len(rows) :], chunksize=2):
            if writer is None:
                writer = csv.DictWriter(stream, list(row))
                if not rows:
                    writer.writeheader()
            writer.writerow(row)
            stream.flush()
    rows = list(csv.DictReader(file.open()))
    atomic_json(
        OUT / f"braced-{shape}-account.json",
        dict(
            cases=len(rows),
            cpu_s=sum(float(r["cpu_s"]) for r in rows),
            substeps=sum(int(r["substeps"]) for r in rows),
        ),
    )
    print(shape, len(rows), max(float(r["sustained"]) for r in rows))


if __name__ == "__main__":
    run()
