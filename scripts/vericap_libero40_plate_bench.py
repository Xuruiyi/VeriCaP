"""Isolated support and perception diagnostic. No robot, task, seed, reward or actions.

A free bowl settles onto a plate on a blank table. The detector sees only
the pre-drop image with a public camera calibration. Record every case.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
import time
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from cap_harness.artifacts import atomic_json
from cap_harness.vericap.libero40.bowls_reacquire import plate_surface
from cap_harness.vericap.libero40.vision import Frame

BASE = Path("validation-artifacts/libero40")
OUT = BASE / "diagnostics/plate"
ASSET = Path("third_party/LIBERO-PRO/libero/libero/assets/stable_scanned_objects")
N_SETTLE, N_DROP = 400, 750


def build():
    with np.load(BASE / "dev/bowls01/34/0000/views/0000-agentview.npz") as cal:
        k, t = cal["K"], cal["T"]

    def spec(x):
        return " ".join(map(str, x))

    model = ET.Element("mujoco")
    ET.SubElement(model, "compiler", inertiagrouprange="0 0")
    ET.SubElement(
        model, "option", impratio="20", cone="elliptic", density="1.2", viscosity="0.00002"
    )
    vis = ET.SubElement(model, "visual")
    ET.SubElement(vis, "global", offwidth="800", offheight="512")
    asset = ET.SubElement(model, "asset")
    world = ET.SubElement(model, "worldbody")
    ET.SubElement(
        world,
        "geom",
        type="box",
        pos=".57 0 -.052",
        size=".44 .61 .04",
        rgba=".72 .57 .42 1",
        group="1",
        name="table",
    )
    ET.SubElement(world, "light", pos=".65 .2 1.2", dir="0 0 -1", diffuse=".4 .4 .4")
    fovy = np.degrees(2 * np.arctan(k[1, 2] / k[1, 1]))
    ET.SubElement(
        world,
        "camera",
        name="view",
        pos=spec(t[:3, 3]),
        xyaxes=spec(np.r_[t[:3, 0], -t[:3, 1]]),
        fovy=str(fovy),
    )
    for name in ["plate", "akita_black_bowl"]:
        path = ASSET / name / (name + ".xml")
        part = ET.parse(path)
        if name == "plate":
            for item in part.find("asset"):
                if item.get("file"):
                    item.set("file", str((path.parent / item.get("file")).resolve()))
                asset.append(item)
        body = ET.SubElement(world, "body", name=name, pos="0 0 0.8")
        ET.SubElement(body, "joint", type="free", damping=".0005")
        for geom in part.findall(".//worldbody//geom"):
            if name == "plate" or geom.get("group") == "0":
                body.append(geom)
    return mj.MjModel.from_xml_string(ET.tostring(model, encoding="unicode")), k, t


def observe(root):
    with np.load(root / "camera.npz") as source:
        f = Frame.project(
            SimpleNamespace(
                rgb=np.asarray(Image.open(root / "view.png")),
                depth_m=source["depth"],
                intrinsics=source["K"],
                camera_pose=SimpleNamespace(as_matrix=lambda: source["T"]),
            )
        )
    center = plate_surface(f)
    measured = json.loads((root / "pose.json").read_text())
    if center is None:
        return None
    return dict(
        error_xy_mm=round(float(np.linalg.norm(center[:2] - np.asarray(measured)[:2])) * 1000, 3),
        height_mm=round(float(center[2]) * 1000, 3),
    )


def reaction(m, d):
    total = 0.0
    wrench = np.empty(6)
    for i, c in enumerate(d.contact):
        a, b = m.geom_bodyid[c.geom]
        if {a, b} != {1, 2}:
            continue
        mj.mj_contactForce(m, d, i, wrench)
        total += (1 if b == 2 else -1) * wrench[0] * c.frame[2]
    return total / (9.81 * m.body_mass[2])


def record():
    m, k, t = build()
    opt = mj.MjvOption()
    opt.geomgroup[0] = 0
    OUT.mkdir(parents=True, exist_ok=False)
    rows = []
    start = time.process_time()
    with mj.Renderer(m, height=512, width=800) as renderer:
        for upright, x, y in itertools.product([True, False], [0.64, 0.74, 0.82], [-0.14, 0.19]):
            key = f"{'face' if upright else 'back'}-{int(100 * x)}-{int(100 * y)}"
            root = OUT / key
            root.mkdir()
            d = mj.MjData(m)
            d.qpos[:3] = [x, y, 0.02]
            d.qpos[3:7] = Rotation.from_euler("x", 0 if upright else np.pi).as_quat()[[3, 0, 1, 2]]
            d.qpos[7:10] = [0.0, 0.0, 0.5]
            mj.mj_step(m, d, nstep=N_SETTLE)
            renderer.update_scene(d, camera="view", scene_option=opt)
            Image.fromarray(renderer.render()).save(root / "view.png")
            renderer.enable_depth_rendering()
            np.savez_compressed(root / "camera.npz", K=k, T=t, depth=renderer.render())
            renderer.disable_depth_rendering()
            atomic_json(root / "pose.json", d.qpos[:7].tolist())
            result = observe(root)
            init = d.qpos[:7].copy(), d.qvel[:6].copy()
            for delta in (0, 0.009, 0.018, 0.024):
                sample = mj.MjData(m)
                sample.qpos[:7], sample.qvel[:6] = init
                sample.qpos[7:10] = [x + delta, y, 0.032]
                fraction = []
                for _ in range(N_DROP):
                    mj.mj_step(m, sample)
                    fraction.append(reaction(m, sample))
                row = dict(
                    case=key,
                    offset_mm=delta * 1000,
                    detector=result,
                    last_250_min=float(min(fraction[-250:])),
                    xy_mm=float(np.linalg.norm(sample.qpos[:2] - sample.qpos[7:9]) * 1000),
                )
                atomic_json(root / f"drop-{round(1000 * delta)}.json", dict(**row, weight=fraction))
                rows.append(row)
    account = dict(
        cases=len(rows),
        substeps=len(rows) * N_DROP + len(rows) // 4 * N_SETTLE,
        cpu_s=time.process_time() - start,
    )
    atomic_json(OUT / "summary.json", rows)
    atomic_json(BASE / "diagnostics/bench/plate-account.json", account)
    print(account)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    if parser.parse_args().record:
        record()
    groups = sorted(OUT.glob("*/pose.json"))
    if len(groups) != 12:
        raise ValueError("incomplete passive observations")
    for group in groups:
        print(group.parent.name, observe(group.parent))
