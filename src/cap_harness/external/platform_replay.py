"""Additional physical measurements in the single registered 5-initial replay."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
from itertools import groupby
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np

from .contacts import mujoco_loads, physx_loads
from .hold import settlement_action
from .replay import ExternalSim, _append, error, read_new, write_new
from .substeps import (
    dynamic_load,
    handover_score,
    measured_socket,
    physx_contacts,
    socket_score,
    supported_pinch,
)

VERSION = "substeps-v1"
SETTLE = 10
MOBILE = ("start_a", "start_b")
DUAL = ("dual_handover", "dual_handover_empty_stroke_limited")
SOCKET = ("Panda_socket", "Panda_socket_offset")
CASES = ("Panda", "IIWA", "UR5e", "PhysX", *DUAL, *SOCKET, *MOBILE)
WALLS = tuple(f"socket_wall_{i}" for i in range(4))


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


@contextmanager
def audit_lane(folder):
    """Reuse the host's open lane descriptor even when artifacts live on a different disk."""
    plan_file = folder.parent / "plan.json"
    plan = read_new(plan_file) if plan_file.is_file() else {}
    if "platform_audit" not in plan:
        yield False
        return
    from vericap_program_pilot import BASE, development_lane

    expected_root = BASE / ("stage5-e4" if folder.name in MOBILE else "stage5-e3")
    if (
        plan["platform_audit"] != VERSION
        or folder.name not in CASES
        or folder.name not in plan["kinds"]
        or plan["stage"] != "5-platform-panel"
        or plan["official"] is not False
        or plan["rule_only"] is not True
        or plan["version"] != folder.parent.name
        or folder.resolve().parent.parent != expected_root
    ):
        raise ValueError("invalid enhanced platform plan or evidence root")
    inherited = os.environ.get("VERICAP_SIMULATION_FD")
    if inherited is None:
        raise ValueError("missing inherited platform lane")
    with development_lane(inherited=inherited):
        yield True


def _timebase(env, physx):
    dt = float(env.scene.px.timestep if physx else env.sim.model.opt.timestep)
    count = int(round(1 / (20 * dt)))
    if (
        env.control_freq != 20
        or count != (5 if physx else 25)
        or (physx and env._sim_steps_per_control != count)
        or not np.isclose(dt * count, 0.05, rtol=0, atol=1e-8)
    ):
        raise ValueError("unregistered physics timebase")
    return dt, count


def _probe_socket(bench):
    model, data = bench.env.sim.model, bench.env.sim.data
    faces = [[], []]
    for name in WALLS:
        gid = model.geom_name2id(name)
        if not np.allclose(abs(data.geom_xmat[gid].reshape(3, 3)), np.eye(3), atol=1e-9):
            raise ValueError("rotated guide")
        axis = int(np.argmin(model.geom_size[gid, :2]))
        faces[axis].append((float(data.geom_xpos[gid, axis]), float(model.geom_size[gid, axis])))
    gid = model.geom_name2id(bench.env.block.contact_geoms[0])
    return dict(faces=faces, half_size=model.geom_size[gid, :2].tolist())


def _refusal(probe, cfg, view):
    if np.shape(probe["faces"]) != (2, 2, 2) or not np.isfinite(probe["faces"]).all():
        raise ValueError("missing inner wall measurements")
    half = np.array(probe["half_size"])
    lower, upper = [], []
    for pair in probe["faces"]:
        (a, ra), (b, rb) = sorted(pair)
        if min(ra, rb) <= 0 or b - rb <= a + ra:
            raise ValueError("invalid socket faces")
        lower.append(a + ra)
        upper.append(b - rb)
    center = (np.asarray(lower) + upper) / 2
    nominal = np.array(cfg["target"][:2])
    if (
        half.shape != (2,)
        or not np.isfinite(half).all()
        or not (half > 0).all()
        or center.shape != (2,)
        or error(center, nominal + cfg["offset"]) > 1e-6
    ):
        raise ValueError("guide is inconsistent with assignment")
    margin = np.minimum(nominal - lower, upper - nominal) - half
    with np.load(view, allow_pickle=False) as image:
        rgb, depth, k, transform = (image[key] for key in ("rgb", "depth", "K", "T"))
        if (
            rgb.shape != (320, 320, 3)
            or depth.shape != rgb.shape[:2]
            or k.shape != (3, 3)
            or transform.shape != (4, 4)
            or not all(np.isfinite(a).all() for a in (rgb, depth, k, transform))
            or min(k[0, 0], k[1, 1]) <= 0
            or not np.allclose(transform[3], [0, 0, 0, 1])
        ):
            raise ValueError("invalid replay refusal view")
        # The public view must still contain the registered guide. The clearance
        # decision itself uses all four measured inner faces, independently of RGB.
        red, green, blue = rgb.astype(float).transpose(2, 0, 1)
        v, u = np.where((blue > 1.6 * red) & (blue > 1.6 * green) & (blue > 50) & (depth > 0))
        rays = np.stack((u + 0.5, v + 0.5, np.ones(len(u))), axis=1) @ np.linalg.inv(k).T
        xyz = (rays * depth[v, u, None]) @ transform[:3, :3].T + transform[:3, 3]
        visible = int(
            np.count_nonzero(
                (np.linalg.norm(xyz[:, :2] - nominal, axis=1) < 0.09)
                & (xyz[:, 2] > 0.004)
                & (xyz[:, 2] < 0.05)
            )
        )
    return dict(
        physical=bool(margin.min() < 0 and visible >= 80),
        signed_margin_m=margin.tolist(),
        guide_pixels=visible,
        view_sha256=_digest(view),
    )


def _fixed_sample(env, bench, case):
    item = env.block
    hand = env.robots[0].gripper
    if case in SOCKET:
        return dict(
            measured_socket(env, item, hand, walls=WALLS, table="table_collision"),
            cube=bench.block().tolist(),
            tcp=bench.tcp().tolist(),
            opening=float(bench.aperture()),
        )
    groups = dict(surface=["table_collision"], giver=hand.contact_geoms)
    if case in DUAL:
        groups["receiver"] = env.robots[1].gripper.contact_geoms
    loads, touched = mujoco_loads(env, item, groups)
    return dict(
        t=float(env.sim.data.time),
        cube=bench.block().tolist(),
        tcp=bench.tcp().tolist(),
        grasp=bool(bench.grasp(0)),
        receiver=bool(bench.grasp(1)) if case in DUAL else False,
        loads=loads,
        touched=sorted(touched),
    )


def _kitchen_sample(env):
    data = env.sim.data
    robot = env.robots[0]
    grip = robot.gripper["right"]
    item = env.dev_block
    loads, touched = mujoco_loads(
        env, item, dict(surface=env.dev_pad.contact_geoms, giver=grip.contact_geoms)
    )
    pads = [
        bool(env.check_contact(grip.important_geoms[side], item.contact_geoms))
        for side in ("left_fingerpad", "right_fingerpad")
    ]
    return dict(
        t=float(data.time),
        cube=data.get_joint_qpos(item.joints[0])[:3].tolist(),
        tcp=data.site_xpos[robot.eef_site_id["right"]].tolist(),
        pad=data.get_joint_qpos(env.dev_pad.joints[0])[:3].tolist(),
        speed=float(np.linalg.norm(data.get_joint_qvel(item.joints[0])[:3])),
        base=data.get_body_xpos("mobilebase0_base").tolist(),
        fingerpads=pads,
        grasp=all(pads),
        loads=loads,
        touched=sorted(touched),
    )


def _physx_sample(env, bench, time):
    agent, item = env.agent, env.probe
    loads, touched = physx_loads(
        env,
        item,
        dict(
            surface=[env.ground],
            giver=[agent.finger1_link, agent.finger2_link, agent.robot.links_map["panda_hand"]],
        ),
    )
    return dict(
        physx_contacts(env, item),
        t=time,
        loads=loads,
        touched=sorted(touched),
        cube=bench.block().tolist(),
        tcp=bench.tcp().tolist(),
        grasp=bool(bench.grasp()),
    )


def _identity(case, cfg, snapshot):
    return dict(platform_audit=VERSION, case=case, assignment=cfg, snapshot_sha256=snapshot)


def _hold(case, last, stop_q):
    """Independent encoding for the registered hold, including both Panda grippers."""
    action = np.zeros_like(last, dtype=float)
    if case == "PhysX":
        action[:7] = stop_q
    if case in MOBILE:
        if len(action) != 12:
            raise ValueError("unexpected mobile channels")
        action[6] = last[6]
        action[-1] = -1.0
    else:
        action[-1] = last[-1]
        if case in DUAL:
            action[7] = last[7]
    return action


class PlatformReplayAudit:
    """Capture issued and returned controls, or observe the already-running replay."""

    def __init__(self, folder, case, cfg, snapshot, env, *, bench=None, replay=False):
        self.folder, self.case, self.cfg = folder, case, cfg
        self.identity = _identity(case, cfg, snapshot)
        self.env, self.bench = env, bench
        engine = (
            "robocasa365" if case in MOBILE else ("maniskill3" if case == "PhysX" else "robosuite")
        )
        self.sim = ExternalSim(env, engine=engine, configuration=self.identity)
        self.dt, self.per = _timebase(env, self.sim.physx)
        self.replaying = replay
        self.count = 0
        self.last = None
        self.hold = None
        self.stop = None
        self.open_files = []
        if replay:
            self.native = read_new(folder / "native.json")
            self.stop = _check_counts(self.native, case)
            self.issued = _native_actions(folder, case, self.native)
            if self.native["pid"] == os.getpid() or self.native["reset_npy_sha256"] != _digest(
                folder / "reset.npy"
            ):
                raise ValueError("replay PID or reset mismatch")
        else:
            self.sent = self._open("issued.jsonl")
            self.acks = self._open("returned.jsonl")

    def _open(self, name):
        handle = (self.folder / name).open("x")
        self.open_files.append(handle)
        return handle

    def close(self):
        for stream in self.open_files:
            stream.close()

    def initialize(self, initial):
        """Call after the authoritative native reset, before the first strategy or replay control."""
        if not self.replaying:
            self.sim.capture(self.folder)
            if error(initial, self.sim.state()) != 0.0:
                raise ValueError("initial state changed before control")
            return
        if self.native["origin_sha256"] != _origin(self.folder, self.case):
            raise ValueError("changed native reset or controller")
        if error(initial, np.load(self.folder / "initial.npy", allow_pickle=False)) != 0.0:
            raise ValueError("saved initial does not match the replay reset")
        self.reset_errors = self.sim.reset_from(self.folder, 1e-6)
        self.stream = self._open("substeps.jsonl")
        if self.sim.physx:
            body = self.env.probe._bodies[0]
            if (
                body.disable_gravity
                or body.kinematic
                or body.linear_damping != 0
                or not body.mass > 0.0
                or not np.isclose(-self.env.sim_config.scene_config.gravity[2], 9.81)
            ):
                raise ValueError("unsupported PhysX external force model")
            self.t0 = float(self.env.elapsed_steps.item()) * 0.05
            if self.t0 != 0.0:
                raise ValueError("PhysX must start before the first action")
        else:
            self.t0 = float(self.env.sim.data.time)
        probe = _probe_socket(self.bench) if self.case == SOCKET[1] else None
        self.header = dict(
            self.identity,
            t0=self.t0,
            dt=self.dt,
            per_step=self.per,
            probe=probe,
            pid=os.getpid(),
            clock="derived_from_physics_callbacks" if self.sim.physx else "mujoco_data_time",
            reset_errors=self.reset_errors,
            native_pid=self.native["pid"],
        )
        if self.case in MOBILE:
            self.header["counter_top"] = float(self.env.counter_top_z)
            self.header["initial"] = _kitchen_sample(self.env)
        if self.sim.physx:
            self.header["mass"] = float(body.mass)
            self.header["gravity"] = -float(self.env.sim_config.scene_config.gravity[2])
            self.header["initial_vz"] = float(self.env.probe.linear_velocity[0, 2])
        write_new(self.folder / "substeps.json", self.header)

    def _observe_step(self, native_step, action):
        if self.count >= len(self.issued) or error(action, self.issued[self.count]) != 0:
            raise ValueError("unrecorded or changed replay control")
        env = self.env
        if self.sim.physx:
            owner, method = env, "_after_simulation_step"
            previous = int(env.elapsed_steps.item())
            scene_step = env.scene.step
            advances = 0

            def advance(*args, **kwargs):
                nonlocal advances
                result = scene_step(*args, **kwargs)
                advances += 1
                return result
        else:
            owner, method = env.sim, "step2" if getattr(env, "lite_physics", False) else "step"
        original = getattr(owner, method)
        samples = []

        def observe(*args, **kwargs):
            returned = original(*args, **kwargs)
            if self.sim.physx:
                if advances != len(samples) + 1:
                    raise ValueError("PhysX scene step and callback disagree")
                timestamp = self.t0 + (self.count * self.per + len(samples) + 1) * self.dt
                sample = _physx_sample(env, self.bench, timestamp)
            elif self.case in MOBILE:
                sample = _kitchen_sample(env)
            else:
                sample = _fixed_sample(env, self.bench, self.case)
            samples.append(sample)
            return returned

        with patch.object(owner, method, observe):
            if self.sim.physx:
                with patch.object(env.scene, "step", advance):
                    result = native_step(action)
            else:
                result = native_step(action)
        counters = dict(callbacks=len(samples))
        if self.sim.physx:
            current = int(env.elapsed_steps.item())
            counters.update(
                before=previous,
                after=current,
                dt=float(env.scene.px.timestep),
                engine_steps=advances,
            )
            if (
                previous != self.count
                or current != previous + 1
                or advances != self.per
                or _timebase(env, True) != (self.dt, self.per)
            ):
                raise ValueError("incorrect PhysX control or physics clock")
        if len(samples) != self.per:
            raise ValueError("incorrect number of actual physics steps")
        if self.count + 1 == self.stop:
            self.hold = settlement_action(self.sim, action)
            if any(error(self.hold, u) > 1e-5 for u in self.issued[self.stop :]):
                raise ValueError("replay stop does not reproduce registered hold")
        _append(
            self.stream,
            dict(step=self.count + 1, action=action, counters=counters, samples=samples),
        )
        return result

    def step(self, native_step, action):
        command = self.sim.action(action).copy()
        if self.replaying:
            result = self._observe_step(native_step, command)
        else:
            if self.stop is None and self.count >= (1200 if self.case in MOBILE else 2200):
                raise ValueError("strategy step budget exceeded")
            row = dict(step=self.count + 1, action=command.copy())
            _append(self.sent, row)
            result = native_step(command)
            _append(self.acks, dict(**row, state=self.sim.state()))
        self.count += 1
        self.last = command
        return result

    def settle(self, tick):
        if self.stop is not None:
            raise ValueError("settlement already started")
        self.stop = self.count
        self.hold = settlement_action(self.sim, self.last) if self.count else None
        write_new(
            self.folder / "control_stop.json",
            dict(self.identity, strategy_steps=self.stop, hold=self.hold),
        )
        if self.hold is not None:
            for _ in range(SETTLE):
                tick(self.hold.copy())

    def finish(self, meta):
        if self.stop is None or self.count != self.stop + (SETTLE if self.stop else 0):
            raise ValueError("unsettled native or replay trace")
        meta.update(
            platform_audit=VERSION,
            strategy_steps=self.stop,
            settlement_steps=self.count - self.stop,
            steps=self.count,
            legacy_passed=meta["passed"],
            origin_sha256=_origin(self.folder, self.case),
            reset_npy_sha256=_digest(self.folder / "reset.npy"),
        )
        if self.replaying:
            result = _reduce(self.folder, self.case, self.cfg, self.header, self.issued, self.stop)
            meta["substep_result"] = result
            meta["passed"] = bool(meta["legacy_passed"] and result["passed"])
        else:
            meta["receipt_sha256"] = _receipt(self.folder)


def _origin(folder, case):
    names = ["initial.npy", "configuration.json"]
    if case != "PhysX":
        names.append("model.xml")
    return {k: _digest(folder / k) for k in names}


def _receipt(folder):
    return {k: _digest(folder / k) for k in ("issued.jsonl", "returned.jsonl", "control_stop.json")}


def _check_counts(meta, case):
    fields = (meta["strategy_steps"], meta["settlement_steps"], meta["steps"])
    if (
        meta["platform_audit"] != VERSION
        or not all(type(n) is int and n >= 0 for n in fields)
        or fields[0] > (1200 if case in MOBILE else 2200)
        or sum(fields[:2]) != fields[2]
        or fields[1] != (SETTLE if fields[0] else 0)
        or type(meta["legacy_passed"]) is not bool
        or type(meta["passed"]) is not bool
        or type(meta["pid"]) is not int
        or meta["pid"] <= 0
    ):
        raise ValueError("invalid platform strategy or settlement accounting")
    return fields[0]


def _native_actions(folder, case, native):
    if native["receipt_sha256"] != _receipt(folder):
        raise ValueError("changed native control receipts")
    rows = _rows(folder / "native.jsonl")
    issued, returned = _rows(folder / "issued.jsonl"), _rows(folder / "returned.jsonl")
    if not (len(issued) == len(returned) == len(rows) == native["steps"]):
        raise ValueError("incomplete control receipts")
    key = "action" if case in MOBILE else "u"
    width = 12 if case in MOBILE else 16 if case in DUAL else 7 if case == "UR5e" else 8
    initial = np.load(folder / "initial.npy", allow_pickle=False)
    reset = np.load(folder / "reset.npy", allow_pickle=False)
    if error(initial, reset) != 0.0:
        raise ValueError("inconsistent reset")
    commands = []
    for i, (sent, ack, recorded) in enumerate(zip(issued, returned, rows, strict=True), 1):
        control = sent["action"]
        if (
            type(sent["step"]) is not int
            or type(ack["step"]) is not int
            or sent["step"] != i
            or ack["step"] != i
            or np.shape(control) != (width,)
            or error(control, ack["action"])
            or error(control, recorded[key])
            or np.shape(ack["state"]) != initial.shape
            or not np.isfinite(ack["state"]).all()
        ):
            raise ValueError(f"invalid platform receipt at step {i}")
        commands.append(control)
    endpoint = read_new(folder / "control_stop.json")
    identity = _identity(case, native["assignment"], native["snapshot_sha256"])
    if any(endpoint.get(k) != v for k, v in identity.items()):
        raise ValueError("stop identity mismatch")
    stop = _check_counts(native, case)
    if type(endpoint["strategy_steps"]) is not int or endpoint["strategy_steps"] != stop:
        raise ValueError("wrong control stop")
    if stop:
        hold = _hold(case, commands[stop - 1], rows[stop - 1].get("q"))
        if error(endpoint["hold"], hold) or any(error(c, hold) for c in commands[stop:]):
            raise ValueError("changed settlement command")
    elif endpoint["hold"] is not None:
        raise ValueError("hold supplied without a strategy control")
    return commands


def _transfer(sample, case, cfg, surface_z):
    pos, tcp = np.asarray(sample["cube"]), np.asarray(sample["tcp"])
    load, touching = sample["loads"], sample["touched"]
    if (
        type(sample["grasp"]) is not bool
        or not isinstance(touching, list)
        or not np.isfinite([load["surface"], load["giver"]]).all()
        or ("giver" not in touching and (sample["grasp"] or load["giver"] != 0.0))
        or ("surface" not in touching and load["surface"] != 0.0)
    ):
        raise ValueError("missing or contradictory support")
    clear = "giver" not in touching and "surface" in touching and load["surface"] >= 0.5
    if case in MOBILE:
        pad = np.array(sample["pad"])
        pads = sample["fingerpads"]
        if (
            len(pads) != 2
            or any(type(p) is not bool for p in pads)
            or all(pads) != sample["grasp"]
            or (any(pads) and "giver" not in touching)
            or np.shape(pad) != (3,)
            or np.shape(sample["base"]) != (3,)
            or not np.isfinite([pad, sample["base"]]).all()
            or not np.isfinite(sample["speed"])
        ):
            raise ValueError("invalid mobile support or pose")
        done = bool(
            clear
            and np.linalg.norm(pos[:2] - pad[:2]) <= 0.058
            and abs(pos[2] - pad[2] - 0.029) <= 0.015
            and tcp[2] - pos[2] >= 0.095
            and 0 <= sample["speed"] <= 0.025
        )
        elevation = surface_z + 0.075
    else:
        done = bool(
            clear
            and np.linalg.norm(pos[:2] - cfg["target"][:2]) < 0.035
            and tcp[2] - pos[2] >= 0.08
            and pos[2] < cfg["start"][2] + 0.020
        )
        elevation = cfg["start"][2] + 0.055
    held = (
        sample["grasp"]
        and pos[2] >= elevation
        and load["giver"] >= 0.5
        and "surface" not in touching
    )
    return done, bool(held)


def _score(samples, case, cfg, header, stop):
    per = header["per_step"]
    count = stop + SETTLE
    if case in SOCKET:
        if case == SOCKET[1]:
            return dict(physical=False, reason="negative issued an action")
        verdict = socket_score(samples, steps=count, per_step=per)
        endpoint = samples[stop * per - 1]
        seated = (
            endpoint["released"]
            and endpoint["surface"] >= 0.5
            and endpoint["gap"] > 0.0
            and endpoint["above"] < 0.0
            and all(
                r["opening"] > 0.7 and r["tcp"][2] - r["cube"][2] >= 0.08
                for r in samples[stop * per - 1 :]
            )
        )
        entry = verdict["entry_substep"]
        passed = bool(
            entry is not None
            and entry < stop * per
            and verdict["loaded_entry"]
            and verdict["clear"]
            and verdict["settled"]
            and seated
        )
        return dict(physical=passed, stop_seated=seated, **verdict)
    if case in DUAL:
        retained = case == DUAL[1]
        result = handover_score(samples, steps=count, per_step=per, retained=retained)
        at_stop = samples[stop * per - 1]
        sole = "giver" if retained else "receiver"
        alone = bool(
            at_stop["grasp" if retained else "receiver"]
            and set(at_stop["touched"]) == {sole}
            and at_stop["loads"][sole] >= 0.5
            and at_stop["cube"][2] >= 0.14
        )
        return dict(
            physical=bool(result["passed"] and alone), stop_isolated=alone, continuity=result
        )
    terminal = []
    held = []
    initial = header.get("initial", {})
    previous = header.get("initial_vz")
    for begin in range(0, len(samples), per):
        group = samples[begin : begin + per]
        status = [_transfer(s, case, cfg, header.get("counter_top")) for s in group]
        if case == "PhysX":
            if (
                not np.isfinite(header["mass"])
                or header["mass"] <= 0
                or not np.isclose(header["gravity"], 9.81)
            ):
                raise ValueError("invalid PhysX mass or gravity")
            for sample in group:
                if (
                    sample["z"] != sample["cube"][2]
                    or np.shape(sample["velocity"]) != (3,)
                    or not np.isfinite(sample["velocity"]).all()
                    or any(
                        type(c["direction"]) is not int
                        or c["direction"] not in (-1, 1)
                        or np.shape(c["impulse"]) != (3,)
                        or not np.isfinite(c["impulse"]).all()
                        for c in sample["contacts"]
                    )
                ):
                    raise ValueError("invalid PhysX contact direction, velocity or position")
            force = dynamic_load(previous, group, dt=header["dt"], gravity=header["gravity"])
            check = supported_pinch(
                dict(grasp=group[-1]["grasp"], dynamic_load=force, substeps=group),
                per,
                elevation=cfg["start"][2] + 0.055,
                fingers=("panda_leftfinger", "panda_rightfinger"),
                palm="panda_hand",
            )
            previous = group[-1]["velocity"][2]
        else:
            check = all(grasp for _, grasp in status)
        if begin < stop * per:
            held.append(check)
            if begin == (stop - 1) * per:
                terminal.append(status[-1][0])
        else:
            terminal.extend(done for done, _ in status)
    run = max((len(list(chunk)) for ok, chunk in groupby(held) if ok), default=0)
    moved = True
    if case in MOBILE:
        moved = bool(
            np.linalg.norm(np.subtract(initial["cube"][:2], initial["pad"][:2])) >= 0.12
            and max(
                np.linalg.norm(np.subtract(r["base"][:2], initial["base"][:2]))
                for r in samples[: stop * per]
            )
            >= 0.08
        )
    return dict(
        physical=bool(moved and all(terminal) and run >= 5),
        longest=run,
        mobile_motion=moved if case in MOBILE else None,
        settled=all(terminal),
    )


def _reduce(folder, case, cfg, header, actions, stop):
    dt, per, t0 = header["dt"], header["per_step"], header["t0"]
    expected = (
        0.0 if case == "PhysX" else float(np.load(folder / "initial.npy", allow_pickle=False)[0])
    )
    if (
        type(per) is not int
        or per != (5 if case == "PhysX" else 25)
        or t0 != expected
        or header["clock"]
        != ("derived_from_physics_callbacks" if case == "PhysX" else "mujoco_data_time")
        or not np.isfinite([dt, t0]).all()
        or not np.isclose(dt * per, 0.05, atol=1e-8, rtol=0)
        or np.shape(header["reset_errors"]) != (2,)
        or not np.isfinite(header["reset_errors"]).all()
        or not all(0 <= value <= 1e-6 for value in header["reset_errors"])
    ):
        raise ValueError("invalid substep timebase or reset")
    timeline = _rows(folder / "substeps.jsonl")
    if len(timeline) != len(actions) or len(actions) != stop + (SETTLE if stop else 0):
        raise ValueError("incomplete substep trace")
    samples = []
    for i, (row, u) in enumerate(zip(timeline, actions, strict=True), 1):
        if (
            type(row["step"]) is not int
            or row["step"] != i
            or error(row["action"], u)
            or len(row["samples"]) != per
        ):
            raise ValueError("substep action or count mismatch")
        counters = dict(callbacks=per)
        if case == "PhysX":
            counters.update(before=i - 1, after=i, dt=dt, engine_steps=per)
        if row["counters"] != counters or any(
            type(row["counters"][key]) is not type(value) for key, value in counters.items()
        ):
            raise ValueError("invalid substep counters")
        for sample in row["samples"]:
            if (
                not np.isclose(sample["t"], t0 + (len(samples) + 1) * dt, atol=1e-8, rtol=0)
                or np.shape(sample["cube"]) != (3,)
                or np.shape(sample["tcp"]) != (3,)
                or not np.isfinite([sample["cube"], sample["tcp"]]).all()
            ):
                raise ValueError("invalid physics time or pose")
            samples.append(sample)
    if not stop:
        if case == SOCKET[1]:
            result = _refusal(header["probe"], cfg, folder / "refusal_view.npz")
        else:
            result = dict(physical=False, reason="unexpected zero control")
    else:
        result = _score(samples, case, cfg, header, stop)
    return dict(
        passed=result["physical"],
        measurements=result,
        samples=len(samples),
        trace_sha256=_digest(folder / "substeps.jsonl"),
        header_sha256=_digest(folder / "substeps.json"),
    )


def verify_substeps(out_case, case, cfg, expected_snap):
    """Recompute the additional predicate in the host. This never constructs an engine."""
    folder = Path(out_case)
    if (
        folder.name != case
        or case not in CASES
        or read_new(folder.parent / "plan.json").get("platform_audit") != VERSION
    ):
        raise ValueError("unregistered substep verification")
    native, replay = (read_new(folder / (name + ".json")) for name in ("native", "replay"))
    header = read_new(folder / "substeps.json")
    stop = _check_counts(native, case)
    if (
        _check_counts(replay, case) != stop
        or native["pid"] == replay["pid"]
        or header["pid"] != replay["pid"]
        or header["native_pid"] != native["pid"]
    ):
        raise ValueError("wrong phase identity or stop")
    identity = _identity(case, cfg, expected_snap)
    if any(header.get(k) != value for k, value in identity.items()):
        raise ValueError("changed replay identity")
    saved = _digest(folder / "reset.npy")
    origin = _origin(folder, case)
    if any(
        meta["reset_npy_sha256"] != saved
        or meta["snapshot_sha256"] != expected_snap
        or meta["assignment"] != cfg
        or meta["origin_sha256"] != origin
        for meta in (native, replay)
    ):
        raise ValueError("changed reset, snapshot or registration")
    commands = _native_actions(folder, case, native)
    played = _rows(folder / "replay.jsonl")
    key = "action" if case in MOBILE else "u"
    if len(played) != len(commands) or any(
        error(r[key], u) for r, u in zip(played, commands, strict=True)
    ):
        raise ValueError("changed replay controls")
    result = _reduce(folder, case, cfg, header, commands, stop)
    if result != replay["substep_result"]:
        raise ValueError("changed substep evidence or decision")
    if case == SOCKET[1]:
        program = (
            stop == 0
            and not commands
            and all(
                meta.get("expect_refusal") is True
                and meta.get("solver_ok") is False
                and meta["settlement_steps"] == meta["steps"] == 0
                for meta in (native, replay)
            )
            and native["public_measurements"].get("rejected_before_pick") is True
            and replay.get("replayed_refusal_geometry_ok") is True
            and replay.get("final_replay_check") is True
        )
    elif case == DUAL[1]:
        program = (
            stop > 0
            and native["solver_ok"] is False
            and native["public_measurements"].get("giver_release_refused") is True
            and all(m.get("expect_refusal") is True for m in (native, replay))
            and replay.get("primary_retained_replayed") is True
            and replay.get("receiver_rejected_replayed") is True
        )
    else:
        program = (
            stop > 0 and native["policy_reported_ok" if case in MOBILE else "solver_ok"] is True
        )
    passed = (
        program
        and native["passed"]
        and native["legacy_passed"]
        and replay["passed"]
        and replay["legacy_passed"]
        and result["passed"]
    )
    extra = {}
    if case in ("Panda", "IIWA", "UR5e", "PhysX"):
        from .public_transfer import verify_transfer

        transfer = verify_transfer(folder, case, cfg, native, replay, stop)
        passed = passed and transfer["passed"]
        extra["public_transfer"] = transfer
    return dict(
        platform_audit=VERSION,
        strategy_steps=stop,
        settlement_steps=len(commands) - stop,
        steps=len(commands),
        passed=passed,
        program_matched=program,
        independent=result,
        **extra,
    )
