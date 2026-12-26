"""Synthetic negative controls for formal external evidence. No benchmark reset."""

from copy import deepcopy
from dataclasses import asdict, replace
from types import SimpleNamespace

import numpy as np
import pytest
from vericap_aspire_worker import main
from vericap_robocasa_probe import OFFICIAL_ROBOCASA_TASKS, validate_non_official_dev_task

from cap_harness.external import worker
from cap_harness.external.judges import ordered_coverage
from cap_harness.external.obligations import (
    KITCHEN,
    MANISKILL,
    ROBOSUITE,
    SETTLE,
    obligations,
    score,
)
from cap_harness.external.registration import external_rows
from cap_harness.external.replay import ExternalSim, Journal, read_new, replay, write_new
from cap_harness.external.runtime import ExternalSlot, matching_external_layout, public_frames

CONFIG = read_new(worker.CONFIG)


def _frames(spec, stop=5):
    frames = []
    for step in range(stop + SETTLE + 1):
        facts = dict.fromkeys(spec.protect, True)
        facts.update({"native": step >= stop})
        facts.update(dict.fromkeys(spec.endpoint, step >= stop))
        facts.update({"released/" + name: step >= stop for name in spec.release})
        facts.update({f"supported/{name}/{base}": step >= stop for name, base in spec.supports})
        for i, key in enumerate(spec.ordered):
            facts[key] = step >= i + 1
        frames.append(dict(step=step, facts=facts))
    return frames


def test_all_scopes_have_independent_obligations_and_sandbox_remains_closed():
    cases = external_rows(CONFIG)
    assert set(KITCHEN) == set(OFFICIAL_ROBOCASA_TASKS)
    assert len(ROBOSUITE) == 8 and len(MANISKILL) == 20
    for panel, source, name in cases:
        budget = {"DrawTriangle-v1": 290, "DrawSVG-v1": 490}.get(name, 2000)
        slot = ExternalSlot(panel, source, name, 0, 1, 256, 256, 20, budget).validate(CONFIG)
        spec = obligations(slot.engine, name, count=3)
        frames = _frames(spec)
        result = score(spec, frames, stop=5)
        assert result["physical"] and result["strict_pass"] is None
        for row in frames:
            row["facts"] = dict(native=True)
        assert score(spec, frames, stop=5)["physical"] is not True
        if source == "robocasa365":
            with pytest.raises(ValueError, match="Refusing"):
                validate_non_official_dev_task(name)


def test_action_families_check_object_count_release_load_protection_and_order():
    with pytest.raises(ValueError):
        obligations("robocasa365", "WashFruitColander")
    spec = obligations("robocasa365", "WashFruitColander", count=3)
    frames = _frames(spec)
    omitted = deepcopy(frames)
    del omitted[5]["facts"]["supported/fruit2/colander"]
    assert score(spec, omitted, stop=5)["physical"] is None
    premature = deepcopy(frames)
    premature[1]["facts"]["under_water"] = True
    assert "premature/under_water" in score(spec, premature, stop=5)["failed"]
    breach = deepcopy(frames)
    breach[4]["facts"]["fruit_retained"] = False
    assert score(spec, breach, stop=5)["first_breach"]["step"] == 4
    bad = deepcopy(frames)
    bad[-1]["facts"]["released/fruit1"] = False
    assert score(spec, bad, stop=5)["physical"] is False
    with pytest.raises(ValueError):
        score(spec, [], stop=0)
    with pytest.raises(ValueError):
        score(spec, frames[:-1], stop=5)
    frames[3]["step"] = 2
    with pytest.raises(ValueError):
        score(spec, frames, stop=5)


def test_wrong_item_fake_grasp_and_hover():
    for task, key in (("PickPlaceMilk", "milk_in_bin_0"), ("Stack", "supported/cubeA/cubeB"),
                      ("Lift", "true_hold"), ("Door", "released/door")):
        spec = obligations("robosuite", task)
        frames = _frames(spec)
        frames[12]["facts"][key] = False
        assert score(spec, frames, stop=5)["physical"] is False


def test_public_frames_omit_state_and_private_sensor_channels():
    cam = "camera"
    obs = {"sensor_data": {cam: {"rgb": np.zeros((1, 2, 3, 3)), "depth": np.full((1, 2, 3, 1), 1200.),
                                 "segmentation": "privileged"}},
           "sensor_param": {cam: {"intrinsic_cv": np.eye(3)[None], "extrinsic_cv": np.eye(4)[None]}},
           "extra": {"goal_pos": [0., 0., 1.]}}
    for group in ("sensor_data", "sensor_param"):
        for name, raw in obs[group][cam].items():
            if isinstance(raw, np.ndarray):
                class Tensor(np.ndarray):
                    def detach(self):
                        return self

                    def cpu(self):
                        return self

                    def numpy(self):
                        return np.asarray(self)
                obs[group][cam][name] = raw.view(Tensor)
    sim = SimpleNamespace(physx=True, steps=2, env=SimpleNamespace(control_freq=20))
    frames = public_frames(sim, [cam], obs)
    assert set(frames[cam]) == {"rgb", "depth_m", "intrinsics", "world_from_camera", "timestamp_s"}
    np.testing.assert_allclose(frames[cam]["depth_m"], 1.2)
    assert frames[cam]["timestamp_s"] == .1
    obs["sensor_data"][cam]["depth"][:] = 0
    with pytest.raises(ValueError):
        public_frames(sim, [cam], obs)


def test_paired_layout_requires_all_external_joints():
    a = dict(door=dict(pos=[0., 1., 2.], quat=[1., 0., 0., 0.], joints=dict(hinge=0.)))
    assert matching_external_layout(a, a)
    b = deepcopy(a)
    b["door"]["joints"]["hinge"] = .01
    assert not matching_external_layout(a, b)
    assert not matching_external_layout(a, {})


def test_ordered_strokes():
    path = [[0., 0.], [.02, .01], [.04, .02]]
    assert ordered_coverage(path, path)
    assert not ordered_coverage(path[::-1], path)
    assert not ordered_coverage([], path)
    assert not ordered_coverage([*path, [1., 1.]], path)


def test_wrong_slot_refused_before_engine_construction(monkeypatch, tmp_path):
    slot = ExternalSlot("cross_benchmark", "robosuite", "Stack", 0, 1, 256, 256, 20, 2000)
    for broken in (dict(source="robosuite/UR5e"), dict(saved_index=True), dict(task="cube_restack"),
                   dict(seed=-1), dict(max_steps=2001), dict(panel="cross_engine")):
        with pytest.raises(ValueError):
            replace(slot, **broken).validate(CONFIG)
    write_new(tmp_path / "slot.json", slot)
    write_new(tmp_path / "delivery.json", dict(slot=replace(slot, saved_index=1), stop=1))
    monkeypatch.setattr(worker, "open_slot", lambda *_: pytest.fail("unexpected environment creation"))
    with pytest.raises(ValueError, match="slot"):
        main(["external-replay", str(tmp_path / "slot.json"), str(tmp_path), str(tmp_path), str(tmp_path / "out")])


def test_replay_ignores_online_claims_and_rejects_tampering(tmp_path, monkeypatch):
    class Fake:
        action_spec = np.array([-1.]), np.array([1.])

        def __init__(self):
            self.x = 0.

        def step(self, control):
            self.x += control[0]

    def simulator():
        env = Fake()
        sim = ExternalSim(env, engine="robosuite", configuration=dict(seed=57))
        sim.state = lambda: np.array([env.x])
        sim.reset_from = lambda path, tol: (0., 0.)
        return sim

    with Journal(tmp_path, simulator()) as journal:
        for u in (.2, -.4):
            journal.step([u])
    with pytest.raises(ValueError, match="independent"):
        replay(tmp_path, simulator(), tolerance=.001, expected_steps=2)
    monkeypatch.setattr("cap_harness.external.replay.os.getpid", lambda: 9999999)
    proof = replay(tmp_path, simulator(), tolerance=.001, expected_steps=2)
    assert proof["max_error"] == 0.
    corrupted = tmp_path / "issued.jsonl"
    corrupted.write_text(corrupted.read_text().replace("0.2", "0.3"))
    with pytest.raises(ValueError, match="action receipt"):
        replay(tmp_path, simulator(), tolerance=.001, expected_steps=2)


def test_zero_control_retains_evidence_but_does_not_get_a_win(tmp_path):
    slot = ExternalSlot("cross_benchmark", "robosuite", "Stack", 0, 1, 256, 256, 20, 2000)
    write_new(tmp_path / "delivery.json", dict(slot=slot, stop=0))
    write_new(tmp_path / "configuration.json", dict(configuration=asdict(slot)))
    write_new(tmp_path / "initial.json", dict(slot=slot))
    with pytest.raises(ValueError, match="stop"):
        worker.replay_registered(slot, tmp_path, tmp_path, tmp_path / "out")


def test_saved_group_rejects_duplicate_external_layout_even_if_arm_pose_differs(tmp_path):
    slot = ExternalSlot("cross_benchmark", "robosuite", "Door", 0, 1, 256, 256, 20, 2000)
    slots, folders = [], []
    for i in range(5):
        entry = replace(slot, seed=i + 1, saved_index=i)
        folder = tmp_path / str(i)
        folder.mkdir()
        write_new(folder / "initial.json", dict(slot=entry))
        write_new(folder / "configuration.json", dict(configuration=entry))
        write_new(folder / "external_layout.json", dict(door=dict(pos=[i / 10, 0., 1.],
                  quat=[1., 0., 0., 0.], joints=dict(hinge=0.))))
        np.save(folder / "initial.npy", np.array([float(i)]))
        slots.append(entry)
        folders.append(folder)
    assert worker.verify_five(slots, folders)["task"] == "Door"
    with pytest.raises(ValueError, match="index"):
        worker.verify_five(slots, folders[::-1])
    (folders[4] / "external_layout.json").write_text((folders[0] / "external_layout.json").read_text())
    with pytest.raises(ValueError, match="repeated"):
        worker.verify_five(slots, folders)
