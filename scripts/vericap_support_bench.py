"""Synthetic contact controls for the development-only impulse audit."""

import json
from pathlib import Path
import sys

import mujoco as mj

from cap_harness.validation.evaluators.support_impulse import assess, measure, velocity


def run(kind, held_out):
    floor = "other" if kind == "wrong" else "support"
    surface = f'<geom name="{floor}" type="plane" size="1 1 .1"/>'
    size, shape, mass = (
        (".03 .025", "cylinder", 0.18) if held_out else (".025 .025 .025", "box", 0.1)
    )
    z = 0.025
    if kind == "floating":
        z = 2.0
    if kind == "bounce":
        z = 0.033
    if kind in ("door", "pinch", "gripper"):
        surface += f'<geom name="{kind}" type="box" size=".1 .1 .01" pos="0 0 .059"/>'
    xml = f"""<mujoco><option timestep=".002"/><worldbody>{surface}
      <body name="payload" pos="0 0 {z}"><freejoint/>
      <geom type="{shape}" name="load" mass="{mass}" size="{size}"/></body>
      </worldbody></mujoco>"""
    m = mj.MjModel.from_xml_string(xml)
    d = mj.MjData(m)
    if kind not in ("floating", "bounce"):
        mj.mj_step(m, d, nstep=400)
    trace = []
    for _ in range(11):
        window = []
        for _ in range(25):
            v = velocity(m, d, 1)
            mj.mj_step(m, d)
            window.append(
                measure(m, d, 1, {m.geom("load").id}, {0} if kind != "wrong" else {-1}, v)
            )
        trace.append(window)
    if kind == "missing":
        trace[-1].pop()
    return dict(xml=xml, trace=trace, **assess(trace, 0.5))


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    plan = json.loads((folder / "calibration-plan.json").read_text())
    for held in (False, True):
        data = {k: run(k, held) for k in plan["labels"]}
        with (folder / ("holdout.json" if held else "bench.json")).open("x") as f:
            json.dump(data, f)
        print({k: (r["supported"], r.get("failed")) for k, r in data.items()})
        assert {k: r["supported"] for k, r in data.items()} == plan["labels"]
