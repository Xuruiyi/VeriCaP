"""Non-evaluation engineering diagnostic. Captive square peg and four physical socket walls."""

import json
from pathlib import Path
import subprocess
import sys
import time

import mujoco as mj
import numpy as np

from cap_harness.vericap.programs.insertion import axial_insertion


def save(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)


def socket(x):
    walls = []
    for i in (-1, 1):
        walls.append(f'<geom type="box" size=".004 .020 .018" pos="{i * 0.016} 0 .022"/>')
        walls.append(f'<geom type="box" size=".012 .004 .018" pos="0 {i * 0.016} .022"/>')
    return f"""<mujoco><option timestep=".002" gravity="0 0 0"/><worldbody>
    <geom name="seat" type="box" pos="0 0 .002" size=".020 .020 .002"/>
    <site name="socket" pos="0 0 .040"/>{"".join(walls)}
    <body name="tool" pos="{x} 0 .080"><joint name="stroke" type="slide" axis="0 0 -1" damping="9"/>
    <geom name="peg" type="box" size=".010 .010 .022" mass=".09"/>
    <site name="tip" pos="0 0 -.022"/></body></worldbody>
    <actuator><position name="servo" joint="stroke" kp="600"/></actuator>
    <sensor><framepos objtype="site" objname="socket"/><framepos objtype="site" objname="tip"/></sensor>
    </mujoco>"""


def trial(folder, stage):
    design = json.loads((folder / "design.json").read_text())
    m = mj.MjModel.from_xml_string(design["xml"])
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    start = time.monotonic()
    reset = [*d.qpos, *d.qvel, *d.sensordata]
    if stage == "native":
        entry, tip = d.sensordata.reshape(2, 3)
        plan = axial_insertion(
            tip[:2] - entry[:2],
            0.010,
            0.012,
            tip[2] - entry[2] + 0.037,
            error_m=0.0005,
            step_m=0.001,
        )
        commands = plan["commands"]
        if commands:
            commands.extend([commands[-1]] * 10)
    else:
        native = json.loads((folder / "native.json").read_text())
        assert reset == native["reset"]
        commands = native["commands"]
    samples = []
    for command in commands:
        d.ctrl[0] = command
        forces = []
        for _ in range(25):
            mj.mj_step(m, d)
            loads = []
            for i, c in enumerate(d.contact):
                force = np.zeros(6)
                mj.mj_contactForce(m, d, i, force)
                loads.append([int(c.geom1), int(c.geom2), float(force[0])])
            forces.append(loads)
        samples.append(dict(q=float(d.qpos[0]), velocity=float(d.qvel[0]), loads=forces))
    meta = dict(reset=reset, commands=commands, samples=samples, wall_s=time.monotonic() - start)
    if stage == "native":
        meta.update(decision=plan["status"], margin=plan["margin"])
    else:
        assert samples == native["samples"]
        seat = m.geom("seat").id
        end = samples[-10:]
        seated = len(end) == 10 and all(
            abs(r["q"] - 0.054) < 0.0005
            and abs(r["velocity"]) < 0.002
            and all(sum(f for a, b, f in step if seat in (a, b)) > 0.1 for step in r["loads"])
            for r in end
        )
        rejected = not commands and native["decision"] == "misaligned" and bool(reset[0] == 0)
        meta.update(
            seated=seated,
            rejected=rejected,
            match=seated if design["expect"] == "seated" else rejected,
        )
    save(folder / (stage + ".json"), meta)


if __name__ == "__main__":
    if len(sys.argv) == 3:
        trial(Path(sys.argv[1]), sys.argv[2])
    else:
        import os

        from vericap_program_pilot import BASE, snapshot

        root = BASE / "r6_axial"
        root.mkdir()
        snapshot(root)
        code = root / "code"
        designs = {
            "aligned": dict(expect="seated", xml=socket(0.0008)),
            "offset": dict(expect="reject", xml=socket(0.004)),
        }
        save(
            root / "plan.json",
            dict(
                designs=designs,
                rate_hz=20,
                settle=10,
                depth_m=0.036,
                error_m=0.0005,
                seat_force_n=0.1,
                velocity_m_s=0.002,
                checks="exact state, commands and contact forces",
            ),
        )
        for name, design in designs.items():
            folder = root / name
            folder.mkdir()
            save(folder / "design.json", design)
            for stage in ("native", "replay"):
                subprocess.run(
                    [
                        sys.executable,
                        str(code / "scripts" / Path(__file__).name),
                        str(folder),
                        stage,
                    ],
                    env=dict(os.environ, PYTHONPATH=f"{code}/src:{code}/scripts"),
                    check=True,
                )
            result = json.loads((folder / "replay.json").read_text())
            print(name, len(result["commands"]), result["match"])
