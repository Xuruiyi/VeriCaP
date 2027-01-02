"""Evaluator-only saved-state operations. Independent replay has no author or policy dependency."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np

from . import drawing
from .judges import IndependentJudge
from .obligations import SETTLE
from .replay import Journal, checked_actions, read_new, replay, write_new
from .runtime import (
    ExternalSlot,
    external_layout,
    matching_external_layout,
    open_slot,
    public_frames,
)

CONFIG = Path(__file__).resolve().parents[3] / "configs/vericap/program-evaluation.json"
TOLERANCES = {"robosuite": 1e-8, "robocasa365": 1e-8, "maniskill3": 1e-5}


def _layout(sim, slot):
    if slot.engine == "robosuite":
        return external_layout(sim.env)
    return None


def capture_initial(slot, output, *, panda_reference=None):
    """Independent evaluator reset only. The signed host owns index and seed selection."""
    with open_slot(slot, read_new(CONFIG)) as (sim, cameras, raw):
        output.mkdir()
        sim.capture(output)
        layout = _layout(sim, slot)
        if layout is not None:
            write_new(output / "external_layout.json", layout)
        if slot.panel == "cross_embodiment":
            if panda_reference is None:
                raise ValueError("missing paired Panda reference")
            panda = read_new(panda_reference / "configuration.json")["configuration"]
            if (panda["source"], panda["task"], panda["saved_index"]) != (
                    "robosuite", slot.task, slot.saved_index):
                raise ValueError("unpaired reference")
            if not matching_external_layout(read_new(panda_reference / "external_layout.json"), layout):
                raise ValueError("paired external layout mismatch")
        views = public_frames(sim, cameras, raw)
        if any(frame["rgb"].shape[:2] != (slot.height, slot.width) for frame in views.values()):
            raise ValueError("wrong camera dimensions")
        spec = IndependentJudge(sim, slot.task).spec
        initial = dict(slot=slot, cameras=cameras, obligations=spec)
        if drawing.enabled(slot):
            initial["private_target"], _ = drawing.bind_target(sim.env, asdict(slot))
        write_new(output / "initial.json", initial)


def verify_initial(slot, source):
    """Check the saved state in a new reset without any policy controls."""
    if read_new(source / "initial.json")["slot"] != asdict(slot):
        raise ValueError("saved index or identity mismatch")
    with open_slot(slot, read_new(CONFIG)) as (sim, _, _):
        errors = sim.reset_from(source, TOLERANCES[slot.engine])
        if drawing.enabled(slot):
            drawing.verify_target(sim, source)
        return errors


def _proprioception(sim):
    if sim.physx:
        agents = getattr(sim.env.agent, "agents", (sim.env.agent,))
        return [dict(joints=a.robot.get_qpos()[0].cpu().numpy().copy(),
                     velocities=a.robot.get_qvel()[0].cpu().numpy().copy(),
                     tcp=a.tcp.pose.to_transformation_matrix()[0].cpu().numpy().copy()) for a in agents]
    result = []
    data = sim.env.sim.data
    for robot in sim.env.robots:
        gripper = robot.gripper
        fingers = robot._ref_gripper_joint_pos_indexes
        if isinstance(gripper, dict):
            gripper, fingers = gripper["right"], fingers["right"]
        site = gripper.important_sites["grip_site"]
        pose = np.eye(4)
        pose[:3, 3] = data.get_site_xpos(site)
        pose[:3, :3] = data.get_site_xmat(site).reshape(3, 3)
        result.append(dict(joints=data.qpos[robot._ref_joint_pos_indexes].copy(),
                           velocities=data.qvel[robot._ref_joint_vel_indexes].copy(),
                           fingers=data.qpos[fingers].copy(), tcp=pose))
    return result


def run_controls(slot, saved, output, public_exchange, hold):
    """Host calls after authorization. Exchange is a public-only IPC endpoint, never a model client.

    The host sends each bounded control separately. None marks the strategy stop.
    The host's controller-specific hold encodes a stationary target for the settlement window.
    """
    if read_new(saved / "initial.json")["slot"] != asdict(slot):
        raise ValueError("saved index or identity mismatch")
    output.mkdir()
    with open_slot(slot, read_new(CONFIG)) as (sim, cameras, _):
        reset_error = sim.reset_from(saved, TOLERANCES[slot.engine])
        if drawing.enabled(slot):
            drawing.verify_target(sim, saved)
        if sim.physx:
            raw = sim.env.get_obs()
        else:
            raw = sim.env._get_observations(force_update=True)
        success = drawing.native_hit if drawing.enabled(slot) else None
        with Journal(output, sim, success=success) as journal:
            while sim.steps < slot.max_steps:
                packet = dict(cameras=public_frames(sim, cameras, raw), robot=_proprioception(sim))
                action = public_exchange(packet)
                if action is None:
                    break
                raw = journal.step(action)[0]
            stop = sim.steps
            if stop:
                for _ in range(SETTLE):
                    journal.step(hold(_proprioception(sim)))
    write_new(output / "delivery.json", dict(slot=slot, stop=stop, reset_error=reset_error))


def replay_registered(slot, saved, native, output):
    """Refuse incomplete evidence before instantiating any engine. No score on missing evidence."""
    import json

    config = read_new(CONFIG)
    slot.validate(config)
    receipt = read_new(native / "delivery.json")
    expected = asdict(slot)
    if (receipt["slot"] != expected or read_new(saved / "initial.json")["slot"] != expected
            or read_new(saved / "configuration.json")["configuration"] != expected):
        raise ValueError("replay slot or saved index mismatch")
    stop = receipt["stop"]
    if type(stop) is not int or not 0 < stop <= slot.max_steps:
        raise ValueError("missing or invalid stop point")
    count = stop + SETTLE
    meta = read_new(native / "native.json")
    if meta["seed"] != slot.seed or meta["steps"] != count:
        raise ValueError("incomplete native evidence")
    issued, returned = ([json.loads(line) for line in (native / key).read_text().splitlines()]
                        for key in ("issued.jsonl", "returned.jsonl"))
    actions = checked_actions(issued, returned, count)
    output.mkdir()
    with open_slot(slot, config) as (sim, _, _):
        tolerance = TOLERANCES[slot.engine]
        if drawing.enabled(slot):
            proof, frames, result = drawing.replay_stroke(
                sim, saved, native, output, stop=stop, actions=actions, returned=returned, tolerance=tolerance
            )
        else:
            judge = IndependentJudge(sim, slot.task)
            proof = replay(native, sim, tolerance=tolerance, expected_steps=count,
                           observe=judge.observe, output=output, initial_folder=saved)
            result = judge.finish(stop)
            frames = judge.frames
        write_new(output / "measurements.json", frames)
        write_new(output / "physical.json", dict(slot=slot, replay=proof, **result))
        return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("slot", type=Path)
    parser.add_argument("saved", type=Path)
    parser.add_argument("native", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    replay_registered(ExternalSlot(**read_new(args.slot)), args.saved, args.native, args.output)
    return 0


def verify_five(slots, folders, *, config=None):
    """Audit the complete saved group offline, using physics evidence rather than seed uniqueness."""
    if len(slots) != 5 or len(folders) != 5:
        raise ValueError("five saved states required")
    config = config if config is not None else read_new(CONFIG)
    states = []
    identity = None
    for index, (slot, folder) in enumerate(zip(slots, folders, strict=True)):
        slot.validate(config)
        record = asdict(slot)
        group = {k: v for k, v in record.items() if k not in ("seed", "saved_index")}
        if identity is not None and group != identity:
            raise ValueError("mixed task or controller registration")
        identity = group
        meta = read_new(folder / "configuration.json")
        if (index != slot.saved_index or meta["configuration"] != record
                or read_new(folder / "initial.json")["slot"] != record):
            raise ValueError("mismatched saved index")
        state = np.load(folder / "initial.npy", allow_pickle=False)
        if not state.size or not np.isfinite(state).all():
            raise ValueError("invalid saved state")
        geometry = meta.get("layout")
        if slot.engine == "robosuite":
            geometry = read_new(folder / "external_layout.json")
            if not geometry:
                raise ValueError("missing external body placement")
        for prior, other in states:
            if slot.engine == "robosuite":
                duplicate = matching_external_layout(geometry, other)
            else:
                duplicate = (geometry == other and state.shape == prior.shape and np.array_equal(state, prior))
            if duplicate:
                raise ValueError("repeated physical layout")
        states.append((state, geometry))
    return identity
