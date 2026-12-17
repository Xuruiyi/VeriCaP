"""Offline bench for passive contact chatter of a dry cup on a flat tray.

Only two component assets are present. No robot, task scene, rollouts, goal,
reward or layout key. The probe never supplies state to a policy.
"""

from __future__ import annotations

import argparse
import csv
from functools import lru_cache
import itertools
from multiprocessing import get_context
from pathlib import Path
import time
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from cap_harness.artifacts import atomic_json

OUT = Path("validation-artifacts/libero40/diagnostics/bench")
ASSETS = Path("third_party/LIBERO-PRO/libero/libero/assets")


@lru_cache
def model(test="flat"):
    cup = ET.parse(ASSETS / "turbosquid_objects/white_yellow_mug/white_yellow_mug.xml")
    tray = ET.parse(ASSETS / "articulated_objects/microwave.xml")
    root = ET.Element("mujoco")
    ET.SubElement(root, "compiler", angle="radian", inertiagrouprange="0 0")
    ET.SubElement(
        root, "option", impratio="20", cone="elliptic", density="1.2", viscosity="0.00002"
    )
    world = ET.SubElement(root, "worldbody")
    surface = tray.find(".//default[@class='micro_collision']/geom").attrib.copy()
    surface.pop("material")
    ET.SubElement(
        world, "geom", name="floor", type="box", pos="0 0 -.012", size=".4 .4 .012", **surface
    )
    if test in ("wall", "corner"):
        ET.SubElement(
            world, "geom", name="wall", type="box", pos=".01 0 .10", size=".01 .4 .10", **surface
        )
    if test == "corner":
        ET.SubElement(
            world, "geom", name="end", type="box", pos="0 .01 .10", size=".4 .01 .10", **surface
        )
    body = ET.SubElement(world, "body", name="load", pos="0 0 .2")
    ET.SubElement(body, "joint", type="free", damping=".0005")
    boxes = []
    for geom in cup.findall(".//worldbody//geom"):
        if geom.attrib.get("group") != "0":
            continue
        body.append(geom)
        p, r, scale = [np.fromstring(geom.attrib[k], sep=" ") for k in ("pos", "quat", "size")]
        rot = Rotation.from_quat(r[[1, 2, 3, 0]])
        boxes.extend(p + rot.apply(np.array(list(itertools.product([-1, 1], repeat=3))) * scale))
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode")), np.array(boxes)


def drop(case):
    t0 = time.process_time()
    test, pitch, roll, height, yaw = case
    m, corners = model(test)
    d = mujoco.MjData(m)
    rot = Rotation.from_euler("y", pitch, degrees=True) * Rotation.from_euler(
        "z", roll, degrees=True
    )
    rot = Rotation.from_euler("z", yaw, degrees=True) * rot
    bounds = rot.apply(corners)
    d.qpos[:3] = (0.0, 0.0, height - bounds[:, 2].min())
    if test in ("wall", "corner"):
        d.qpos[0] = -bounds[:, 0].max() - 0.0011
    if test == "corner":
        d.qpos[1] = -bounds[:, 1].max() - 0.0011
    d.qpos[3:] = rot.as_quat()[[3, 0, 1, 2]]
    weight = m.body_mass[1] * 9.81
    settle, window = (2000, 3000) if test == "flat" else (6500, 2500)
    mujoco.mj_step(m, d, nstep=settle)
    values = np.zeros(window)
    force = np.empty(6)
    for i in range(window):
        mujoco.mj_step(m, d)
        for k in range(d.ncon):
            c = d.contact[k]
            if c.geom1 != 0 and c.geom2 != 0:
                continue
            mujoco.mj_contactForce(m, d, k, force)
            values[i] += (
                (1 if c.geom1 == 0 else -1) * (c.frame.reshape(3, 3)[:, 2] @ force[:3]) / weight
            )
    passed = values >= 0.5
    # Across all sampling phases, not a favourable stop instant.
    samples = passed.reshape(-1, 25)
    blocks = np.lib.stride_tricks.sliding_window_view(samples, 11, axis=0)
    R = Rotation.from_quat(d.qpos[[4, 5, 6, 3]]).as_matrix()
    return dict(
        pitch=pitch,
        roll=roll,
        height=height,
        yaw=yaw,
        mass=m.body_mass[1],
        z=d.qpos[2],
        up=R[2, 2],
        handle=R[2, 0],
        contact=passed.mean(),
        load=values.mean(),
        lowest=values.min(),
        sustained=blocks.all(axis=-1).mean(),
        cpu_s=time.process_time() - t0,
        substeps=settle + window,
    )


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test", choices=["flat", "wall", "corner"], default="flat", nargs="?")
    test = parser.parse_args().test
    start = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    cases = list(itertools.product((0, 180), (0,), (0.003, 0.008))) + list(
        itertools.product((80, 90, 100), range(0, 360, 5), (0.003, 0.008))
    )
    if test == "flat":
        cases = [(test, *p, 0.0) for p in cases]
    else:
        cases = list(
            itertools.product(
                [test],
                range(10, 180, 10),
                range(0, 360, 15),
                [0.0015, 0.005],
                [0, 45, 90] if test == "corner" else [0],
            )
        )
    dest = OUT / (test + ".csv")
    previous = list(csv.DictReader(dest.open())) if dest.exists() else []
    for n, row in enumerate(previous):
        if (
            tuple(float(row.get(k, 0.0)) for k in ("pitch", "roll", "height", "yaw"))
            != cases[n][1:]
        ):
            raise ValueError("incomplete or mismatched bench records")
    if len(previous) == len(cases):
        print("Already recorded", len(previous))
        return
    with dest.open("a" if previous else "x") as stream, get_context("spawn").Pool(8) as processes:
        writer = None
        for n, record in enumerate(processes.imap(drop, cases[len(previous) :], chunksize=2)):
            if n == 0:
                writer = csv.DictWriter(stream, list(record))
                if not previous:
                    writer.writeheader()
            writer.writerow(record)
            stream.flush()
    rows = list(csv.DictReader(dest.open()))
    atomic_json(
        OUT / ("account.json" if test == "flat" else test + "-account.json"),
        dict(
            cases=len(rows),
            prior_accepted=len(previous),
            substeps=sum(int(r["substeps"]) for r in rows),
            cpu_s=sum(float(r["cpu_s"]) for r in rows),
            wall_s=time.monotonic() - start,
        ),
    )
    print(len(rows), max(float(r["sustained"]) for r in rows))


if __name__ == "__main__":
    run()
