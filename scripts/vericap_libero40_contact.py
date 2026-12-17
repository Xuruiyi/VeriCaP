"""Replay already-scored development controls with substep contact diagnostics.

This offline instrument has no authoring or policy entry point. It must
reproduce the original endpoints and protection trace; it cannot rescore the
recorded trials. Its denser samples are diagnostic only.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import time

import numpy as np
from vericap_aspire_worker import (
    Episode,
    initial_state,
    matching_layout,
    native_environment,
    new_adapter,
    seed_reset,
)
from vericap_libero40_batch import batch_path
from vericap_libero40_trial import BASE, lines, read

from cap_harness.artifacts import atomic_json
from cap_harness.validation.common_replay import score_native_replay
from cap_harness.validation.evaluators.common_physics import PhysicsSamples


def replay_contact(folder):
    import mujoco

    start, cpu = time.monotonic(), time.process_time()
    request = read(folder / "request.json")
    score = read(folder / "score.json")
    if (
        request["index"] != 2
        or request["stage"] != "dev"
        or score["replay_status"] != "complete"
        or not (folder / "row.json").exists()
        or request["episode"] != score["episode"]
    ):
        raise ValueError("requires a complete development cup episode")
    out = BASE / "diagnostics" / "oven" / folder.parent.parent.name / folder.name
    if (out / "summary.json").exists():
        return read(out / "summary.json")
    ep = Episode(**request["episode"])
    header, *ticks = lines(folder / "native.jsonl")
    actions = [e["action"] for e in lines(folder / "issued.jsonl")]
    if len(ticks) != len(actions) or len(ticks) != score["strategy_steps"]:
        raise ValueError("incomplete source")
    adapter = new_adapter(ep, replaying=True)
    try:
        seed_reset(ep.seed)
        adapter.reset((ep.suite, ep.task_id), ep.seed)
        if not matching_layout(initial_state(adapter, ep), header, tolerance=0.0):
            raise ValueError("wrong starting state")
        env = native_environment(adapter)
        sample = PhysicsSamples(env, score["declaration"])
        sim = env.sim
        model, data = sim.model, sim.data
        role = "white_yellow_mug_1"
        obj = sample.objects[role]
        body = model.body_name2id(obj.root_body)
        mass = model.body_subtreemass[body]
        weight = mass * np.linalg.norm(model.opt.gravity)
        geoms = {model.geom_name2id(g): i for i, g in enumerate(obj.contact_geoms)}
        floor = sample.support_surfaces[role]
        addr = model.get_joint_qpos_addr(role + "_joint0")[0]
        every = round(env.control_timestep / env.model_timestep)
        step = sim.step
        samples = []
        wrench = np.empty(6)
        encounters = {}
        names = {i: (model.geom_id2name(i) or model.body_id2name(model.geom_bodyid[i]))
                 for i in range(model.ngeom)}
        robot = {i for i, name in names.items() if name and name.startswith(("gripper", "robot"))}

        def record(*args, **kwargs):
            result = step(*args, **kwargs)
            support = other = 0.0
            contacts = count = 0
            for k in range(data.ncon):
                contact = data.contact[k]
                i, j = int(contact.geom1), int(contact.geom2)
                if ((i in robot or i in geoms) != (j in robot or j in geoms)):
                    stamp = len(samples) // every + 1
                    mujoco.mj_contactForce(model._model, data._data, k, wrench)
                    key = f"{names[i]} / {names[j]}"
                    e = encounters.setdefault(key, dict(first=stamp, last=stamp, max_n=0., max_tick=stamp))
                    e["last"] = stamp
                    if wrench[0] > e["max_n"]:
                        e.update(max_tick=stamp, max_n=float(wrench[0]))
                if i in geoms:
                    item, surface, sign = i, j, -1.0
                elif j in geoms:
                    item, surface, sign = j, i, 1.0
                else:
                    continue
                mujoco.mj_contactForce(model._model, data._data, k, wrench)
                fraction = sign * np.dot(contact.frame.reshape(3, 3)[:, 2], wrench[:3]) / weight
                if surface in floor:
                    count += 1
                    support += fraction
                    if fraction > 1e-7:
                        contacts |= 1 << geoms[item]
                else:
                    other += fraction
            samples.append((data.qpos[addr + 2], support, other, count, contacts))
            return result

        sim.step = record
        check = score_native_replay(
            adapter,
            score["declaration"],
            actions,
            initial_state=header,
            stop_state=ticks[-1],
            native_at_stop=ticks[-1]["goal"],
            native_first_step=score["strategy_native_first_success_step"],
            expected_ticks=ticks,
        )
        if (
            len(samples) != every * (len(ticks) + 10)
            or check.get("endpoints") != score["endpoints"]
            or check.get("protection_trace") != score["protection_trace"]
            or check.get("independent_success") is not score["independent_success"]
        ):
            raise ValueError("instrumentation changed the replay")
        raw = np.array(samples)
        z, load, other, count, mask = raw.T
        tick_load = load[every - 1 :: every]
        reference = np.array([e["support"][role]["weight_fraction"] for e in score["endpoints"]])
        np.testing.assert_allclose(tick_load[-11:], reference, atol=1e-8, rtol=1e-8)
        tail = min(300, len(ticks))
        periods = load.reshape(-1, every)[-tail:]
        sustained = np.convolve((tick_load[-tail:] >= 0.5).astype(int), np.ones(11), "valid") == 11
        summary = dict(
            source=str(folder.relative_to(BASE)),
            source_passed=score["independent_success"],
            strategy_steps=len(ticks),
            replay_steps=check["replay_steps"],
            scoring_steps=10,
            reset_ticks=ep.reset_ticks,
            substeps_per_tick=every,
            sample_ticks=tail,
            min_original=float(reference.min()),
            mass_kg=float(mass),
            min_z_mm=float(1000 * z[-tail * every :].min()),
            z_peak_to_peak_um=float(1e6 * np.ptp(z[-tail * every :])),
            mean_force=float(periods.mean()),
            minimum_tick_mean=float(periods.mean(axis=1).min()),
            other_force_max=float(np.max(np.abs(other[-tail * every :]))),
            no_contact_fraction=float(np.mean(count[-tail * every :] == 0)),
            low_force_fraction=float(np.mean(periods < 0.5)),
            compliant_windows=int(sustained.sum()),
            available_windows=int(len(sustained)),
            load_geoms=[
                name
                for name, code in zip(obj.contact_geoms, range(len(obj.contact_geoms)), strict=True)
                if np.any(mask[-tail * every :].astype(np.uint64) & (1 << code))
            ],
            verified_endpoints=True,
            wall_s=time.monotonic() - start,
            cpu_s=time.process_time() - cpu,
        )
        out.mkdir(parents=True, exist_ok=True)
        atomic_json(out / "encounters.json", encounters)
        np.savez_compressed(
            out / "contacts.npz",
            z=z,
            load=load,
            other=other,
            count=count.astype(int),
            mask=mask.astype(np.uint64),
            geoms=np.array(obj.contact_geoms),
        )
        atomic_json(out / "summary.json", summary)
        return summary
    finally:
        adapter.close()


def diagnose(label, slots, jobs):
    folders = [batch_path("dev", label) / "02" / f"{slot:04d}" for slot in slots]
    with ProcessPoolExecutor(max_workers=jobs, mp_context=get_context("spawn")) as pool:
        for row in pool.map(replay_contact, folders):
            print(row)
