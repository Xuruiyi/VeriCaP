"""5-initial synthetic receipts only. No author, simulator, asset or real lane access."""

from copy import deepcopy
import json
from types import SimpleNamespace as NS

import numpy as np
import pytest

from cap_harness.external import platform_replay as audit

CFG = dict(start=[0.0, -0.1, 0.025], target=[0.0, 0.0, 0.025])
SNAP = "f" * 64


def _replace(path, data):
    path.write_text(json.dumps(data) + "\n")


def _replace_lines(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_inherited_lane_and_worker_router(tmp_path, monkeypatch):
    import vericap_migrate_v5 as fixed
    import vericap_program_pilot as pilot
    import vericap_robocasa_manip as mobile

    monkeypatch.setenv("VERICAP_EVIDENCE_ROOT", str(tmp_path))
    monkeypatch.setattr(pilot, "BASE", tmp_path)
    monkeypatch.setattr(pilot, "DEFAULT_BASE", tmp_path / "work")
    monkeypatch.delenv("VERICAP_SIMULATION_FD", raising=False)
    monkeypatch.setattr(fixed, "_run_trial", lambda *args: calls.append(args[-1]))
    monkeypatch.setattr(
        mobile, "_run_manip_phase", lambda *args, **kw: calls.append(kw["enhanced"])
    )
    calls = []
    for label, case in (("stage5-e3", "Panda"), ("stage5-e4", "start_b")):
        path = tmp_path / label / "demo" / case
        path.mkdir(parents=True)
        plan = dict(
            platform_audit=audit.VERSION,
            stage="5-platform-panel",
            version="demo",
            kinds=[case],
            official=False,
            rule_only=True,
        )
        with audit.audit_lane(path) as enhanced:
            assert not enhanced
        target = path.parent / "plan.json"
        audit.write_new(target, plan)
        with pytest.raises(ValueError, match="missing inherited"), audit.audit_lane(path):
            pass
        with pilot.development_lane() as fd:
            monkeypatch.setenv("VERICAP_SIMULATION_FD", str(fd))
            if case == "Panda":
                fixed.run_trial(path, case, False)
                with pytest.raises(ValueError, match="rule only"):
                    fixed.run_trial(path, case, False, "other")
            else:
                mobile.run_manip_phase(path, config_name=case, phase="native")
            assert (tmp_path / "work" / ".r6-simulation-lanes").is_dir()
            assert not (tmp_path / ".r6-simulation-lanes").exists()
            with target.open() as unrelated:
                monkeypatch.setenv("VERICAP_SIMULATION_FD", str(unrelated.fileno()))
                with pytest.raises(ValueError, match="descriptor"), audit.audit_lane(path):
                    pass
            monkeypatch.delenv("VERICAP_SIMULATION_FD")
        _replace(target, dict(plan, platform_audit="unknown"))
        with pytest.raises(ValueError, match="plan"), audit.audit_lane(path):
            pass
    assert calls == [True, True]


def _sample(t, *, held):
    return dict(
        t=t,
        cube=[0.0, 0.0, 0.15 if held else 0.025],
        tcp=[0.0, 0.0, 0.18],
        touched=["giver" if held else "surface"],
        grasp=held,
        loads=dict(giver=float(held), surface=float(not held)),
    )


def _view(folder, *, depth=1.0):
    rgb = np.zeros((320, 320, 3), np.uint8)
    rgb[158:170, 168:180, 2] = 255
    k = np.array([[400.0, 0, 160], [0, 400.0, 160], [0, 0, 1.0]])
    t = np.diag([1.0, -1.0, -1.0, 1.0])
    t[2, 3] = 1.014
    np.savez(folder / "refusal_view.npz", rgb=rgb, depth=np.full((320, 320), depth), K=k, T=t)


def _probe(offset=0.014, wide=False):
    half = 0.033 if not wide else 0.044
    return dict(
        half_size=[0.025, 0.025],
        faces=[
            [[axis + half + 0.003, 0.003], [axis - half - 0.003, 0.003]] for axis in (offset, 0.0)
        ],
    )


def _stub_mujoco(width):
    robot = NS(
        controller_config=dict(type="JOINT_POSITION"), action_dim=8, _ref_joint_pos_indexes=range(7)
    )
    data = NS(time=0.0)
    sim = NS(model=NS(opt=NS(timestep=0.002)), data=data)

    def step():
        data.time += 0.002

    sim.step = step
    return NS(
        sim=sim,
        robots=[robot] * (width // 8),
        action_spec=(-np.ones(width), np.ones(width)),
        control_freq=20,
    )


def _run(folder, monkeypatch, *, fail_at=None):
    # Isolate the C14 timing/physics fixture. C17 checks the public IPC separately.
    from cap_harness.external import public_transfer

    monkeypatch.setattr(public_transfer, "verify_transfer", lambda *args: dict(passed=True))
    case = folder.name
    refusal, dual = case == audit.SOCKET[1], case == audit.DUAL[1]
    cfg = dict(CFG, offset=[0.014, 0.0]) if refusal else CFG
    folder.mkdir()
    audit.write_new(folder.parent / "plan.json", dict(platform_audit=audit.VERSION))
    pid = [73802]
    monkeypatch.setattr(audit.os, "getpid", lambda: pid[0])
    monkeypatch.setattr(audit.ExternalSim, "state", lambda self: np.array([self.env.sim.data.time]))
    monkeypatch.setattr(audit.ExternalSim, "metadata", lambda self: self.configuration)
    monkeypatch.setattr(audit.ExternalSim, "restore", lambda self, initial: 0.0)
    monkeypatch.setattr(audit, "_probe_socket", lambda _: _probe())

    def sample(env, bench, name):
        t = env.sim.data.time
        s = _sample(t, held=dual or t <= 0.26)
        if dual:
            s.update(receiver=False)
            s["loads"]["receiver"] = 0.0
        if fail_at == round(t / 0.002):
            s.update(touched=[], grasp=False)
            s["loads"].update(giver=0.0, surface=0.0)
        return s

    monkeypatch.setattr(audit, "_fixed_sample", sample)
    initial = np.array([0.0])
    np.save(folder / "reset.npy", initial)
    width = 16 if dual else 8
    for replay in (False, True):
        name = "replay" if replay else "native"
        pid[0] += 1
        env = _stub_mujoco(width)
        env.model = NS(get_xml=lambda: "<test/>")
        worker = audit.PlatformReplayAudit(folder, case, cfg, SNAP, env, replay=replay)
        meta = dict(
            assignment=cfg,
            snapshot_sha256=SNAP,
            pid=pid[0],
            passed=True,
            solver_ok=not (dual or refusal),
            expect_refusal=refusal or dual,
            final_replay_check=True,
            public_measurements=dict(rejected_before_pick=refusal, giver_release_refused=dual),
            replayed_refusal_geometry_ok=refusal,
            primary_retained_replayed=dual,
            receiver_rejected_replayed=dual,
        )
        worker.initialize(initial)
        with (folder / (name + ".jsonl")).open("x") as log:

            def tick(u):
                worker.step(lambda a: [env.sim.step() for _ in range(25)], u)
                audit._append(log, dict(u=u))

            if replay:
                if refusal:
                    _view(folder)
                for action in worker.issued:
                    tick(np.array(action))
            else:
                for _ in range(0 if refusal else 6):
                    tick(np.linspace(-0.5, 0.5, width))
                worker.settle(tick)
        worker.finish(meta)
        worker.close()
        audit.write_new(folder / (name + ".json"), meta)
    return lambda: audit.verify_substeps(folder, case, cfg, SNAP)


def test_full_trace_and_unique_stop(tmp_path, monkeypatch):
    folder = tmp_path / "Panda"
    verify = _run(folder, monkeypatch)
    result = verify()
    assert result["passed"] and result["strategy_steps"] == 6 and result["steps"] == 16
    assert result["independent"]["samples"] == 400
    commands = audit._rows(folder / "issued.jsonl")
    assert all(r["action"] == [0.0] * 7 + [0.5] for r in commands[6:])
    with pytest.raises(ValueError, match="identity"):
        audit.verify_substeps(folder, "Panda", CFG, "other")
    timeline = folder / "substeps.jsonl"
    rows = audit._rows(timeline)
    for broken in ("step", "time", "count", "callbacks", "command", "stop"):
        bad = deepcopy(rows)
        if broken == "step":
            bad[3]["step"] = 3
        if broken == "time":
            bad[3]["samples"][4]["t"] -= 0.002
        if broken == "count":
            bad[3]["samples"].pop()
        if broken == "callbacks":
            bad[3]["counters"]["callbacks"] -= 1
        if broken == "command":
            bad[-1]["action"][0] = 0.1
        if broken == "stop":
            bad[5]["samples"][-1]["cube"][0] = 0.1
        _replace_lines(timeline, bad)
        with pytest.raises(ValueError):
            verify()
    _replace_lines(timeline, rows)
    assert verify()["passed"]
    path = folder / "returned.jsonl"
    acks = audit._rows(path)
    _replace_lines(path, acks[:-1])
    with pytest.raises(ValueError, match="receipts"):
        verify()


@pytest.mark.parametrize("case", ["Panda", audit.DUAL[1]])
@pytest.mark.parametrize("fail_at", [None, 150, 180, 400])
def test_stop_plus_ten_complete_windows(tmp_path, monkeypatch, case, fail_at):
    folder = tmp_path / case
    result = _run(folder, monkeypatch, fail_at=fail_at)()
    assert result["passed"] is (fail_at is None)
    assert result["program_matched"] and result["settlement_steps"] == 10
    replay = audit.read_new(folder / "replay.json")
    assert replay["legacy_passed"]


def test_asymmetric_refusal_forbidden_and_clearance_measured(tmp_path, monkeypatch):
    folder = tmp_path / audit.SOCKET[1]
    verify = _run(folder, monkeypatch)
    result = verify()
    assert result["passed"] and result["steps"] == result["settlement_steps"] == 0
    assert result["independent"]["measurements"]["signed_margin_m"][0] == pytest.approx(-0.006)
    for phase in ("native", "replay"):
        path = folder / (phase + ".json")
        m = audit.read_new(path)
        for key in ("solver_ok", "expect_refusal"):
            _replace(path, dict(m, **{key: not m[key]}))
            assert not verify()["passed"]
        if phase == "native":
            _replace(path, dict(m, public_measurements=dict(rejected_before_pick=False)))
            assert not verify()["passed"]
        else:
            for key in ("final_replay_check", "replayed_refusal_geometry_ok"):
                _replace(path, dict(m, **{key: False}))
                assert not verify()["passed"]
        _replace(path, dict(m, settlement_steps=10, steps=10))
        with pytest.raises(ValueError):
            verify()
        _replace(path, m)
    assert verify()["passed"]
    view = folder / "refusal_view.npz"
    cfg = dict(CFG, offset=[0.014, 0.0])
    assert not audit._refusal(_probe(wide=True), cfg, view)["physical"]
    with pytest.raises(ValueError):
        audit._refusal(_probe(offset=0.0), cfg, view)
    _view(folder, depth=0.0)
    assert not audit._refusal(_probe(), cfg, view)["physical"]
    with pytest.raises(ValueError, match="changed substep evidence"):
        verify()


def test_issued_action_survives_exception(tmp_path, monkeypatch):
    env = _stub_mujoco(8)
    worker = audit.PlatformReplayAudit(tmp_path, "Panda", CFG, SNAP, env)
    with pytest.raises(RuntimeError, match="interrupted"):
        worker.step(lambda u: (_ for _ in ()).throw(RuntimeError("interrupted")), np.zeros(8))
    worker.close()
    assert len(audit._rows(tmp_path / "issued.jsonl")) == 1
    assert not audit._rows(tmp_path / "returned.jsonl")
    assert not (tmp_path / "control_stop.json").exists()


def test_missing_wall_and_unrelated_depth_cannot_prove_refusal(tmp_path):
    _view(tmp_path)
    view = tmp_path / "refusal_view.npz"
    cfg = dict(CFG, offset=[0.014, 0.0])
    probe = _probe()
    probe["faces"][0].pop()
    with pytest.raises(ValueError):
        audit._refusal(probe, cfg, view)
    with np.load(view, allow_pickle=False) as original:
        arrays = {key: original[key] for key in original}
    arrays["depth"][:] = 0.
    arrays["depth"][10, 10] = 1.
    np.savez(view, **arrays)
    assert not audit._refusal(_probe(), cfg, view)["physical"]
    arrays["depth"][158, 168] = 1.
    np.savez(view, **arrays)
    sample = audit._refusal(_probe(), cfg, view)
    assert sample["guide_pixels"] == 1 and not sample["physical"]


def test_replay_isolation_and_origin_cannot_be_substituted(tmp_path, monkeypatch):
    folder = tmp_path / "Panda"
    verify = _run(folder, monkeypatch)
    original = audit.read_new(folder / "replay.json")
    pid = audit.read_new(folder / "native.json")["pid"]
    _replace(folder / "replay.json", dict(original, pid=pid))
    with pytest.raises(ValueError, match="identity"):
        verify()
    _replace(folder / "replay.json", original)
    (folder / "model.xml").write_text("<replacement/>")
    with pytest.raises(ValueError, match="reset"):
        verify()


@pytest.mark.parametrize(
    "fault", ["ok", "extra_engine_step", "missed_control", "bad_dt", "missing_callback"]
)
def test_physx_step_and_clock_accounting(tmp_path, monkeypatch, fault):
    scene = NS(px=NS(timestep=0.01), step=lambda: None)
    env = NS(
        scene=scene,
        control_freq=20,
        _sim_steps_per_control=5,
        elapsed_steps=np.asarray(0),
        _after_simulation_step=lambda: None,
    )
    assert audit._timebase(env, True) == (0.01, 5)
    monkeypatch.setattr(audit, "_physx_sample", lambda e, b, t: _sample(t, held=True))
    worker = audit.PlatformReplayAudit.__new__(audit.PlatformReplayAudit)
    action = np.zeros(8)

    def run(u):
        for i in range(5):
            scene.step()
            if not i and fault == "extra_engine_step":
                scene.step()
            if i != 4 or fault != "missing_callback":
                env._after_simulation_step()
        if fault != "missed_control":
            env.elapsed_steps += 1
        if fault == "bad_dt":
            scene.px.timestep = 0.009

    with (tmp_path / "timeline").open("x") as stream:
        worker.__dict__.update(
            env=env,
            sim=NS(physx=True),
            issued=[action],
            count=0,
            stop=2,
            bench=None,
            stream=stream,
            t0=0.0,
            dt=0.01,
            per=5,
        )
        if fault == "ok":
            worker._observe_step(run, action)
            (row,) = audit._rows(tmp_path / "timeline")
            assert row["counters"] == dict(before=0, after=1, callbacks=5, dt=0.01, engine_steps=5)
            assert row["samples"][-1]["t"] == 0.05
        else:
            with pytest.raises(ValueError):
                worker._observe_step(run, action)


def test_physx_pinch_requires_correct_contact_and_dynamics():
    data = []
    for i in range(16 * 5):
        held = i < 25
        row = _sample(0.01 * (i + 1), held=held)
        row["loads"]["giver"] = 0.0
        row.update(
            z=row["cube"][2],
            velocity=[0.0, 0.0, 0.0],
            contacts=[
                dict(direction=1, name="panda_leftfinger", impulse=[0.01, 0, 0]),
                dict(direction=-1, name="panda_rightfinger", impulse=[0.01, 0, 0]),
            ]
            if held
            else [],
        )
        data.append(row)

    def score():
        header = dict(dt=0.01, per_step=5, mass=0.1, gravity=9.81, initial_vz=0.0)
        return audit._score(data, "PhysX", CFG, header, 6)["physical"]

    assert score()
    data[4]["velocity"][2] = -0.4905
    assert not score()
    data[4]["velocity"][2] = 0.0
    data[0]["contacts"][0]["direction"] = 0
    with pytest.raises(ValueError):
        score()


def test_mobile_lite_physics_and_support(tmp_path, monkeypatch):
    env = _stub_mujoco(12)
    env.lite_physics = True
    env.sim.step2 = env.sim.step
    robot = env.robots[0]
    robot.part_controller_config = dict(right=dict(type="OSC_POSE"))
    layout = dict(right=[0, 6], right_gripper=[6, 7], base=[7, 10], torso=[10, 11])
    robot.composite_controller = NS(_action_split_indexes=layout)
    worker = audit.PlatformReplayAudit(tmp_path, "start_a", {}, SNAP, env)
    action = np.linspace(0.0, 0.5, 12)
    hold = audit.settlement_action(worker.sim, action)
    assert np.array_equal(hold, audit._hold("start_a", action, None))
    assert hold[6] == action[6] and hold[-1] == -1.0

    def sample(env):
        return _sample(env.sim.data.time, held=True)

    monkeypatch.setattr(audit, "_kitchen_sample", sample)
    worker.stream = worker._open("timeline")
    worker.issued = [action]
    worker._observe_step(lambda a: [env.sim.step2() for _ in range(25)], action)
    worker.close()
    assert len(audit._rows(tmp_path / "timeline")[0]["samples"]) == 25
    data = []
    for i in range(400):
        held = i < 125
        s = _sample(0.002 * (i + 1), held=held)
        s.update(fingerpads=[held, held], pad=[0.0, 0.0, 0.004], base=[0.15, 0.0, 0.0], speed=0.0)
        data.append(s)
    header = dict(
        per_step=25,
        counter_top=0.0,
        initial=dict(cube=[0.25, 0.0, 0.025], pad=[0.0, 0.0, 0.004], base=[0.0] * 3),
    )

    def score():
        return audit._score(data, "start_a", {}, header, 6)["physical"]

    assert score()
    data[177]["speed"] = 0.026
    assert not score()
    data[177]["speed"] = 0.0
    data[0]["fingerpads"][0] = False
    with pytest.raises(ValueError):
        score()


def test_socket_requires_seated_stop_and_every_hold():
    def row(i):
        held = i < 20
        return dict(
            t=0.002 * (i + 1),
            gap=0.004,
            above=0.002 if i < 10 else -0.01,
            hits=[],
            pinch=held,
            load=float(held),
            surface=float(not held),
            released=not held,
            off_table=held,
            tcp=[0.0, 0.0, 0.14],
            cube=[0.0, 0.0, 0.025],
            opening=0.9,
        )

    data = [row(i) for i in range(275)]

    def score():
        return audit._score(data, "Panda_socket", CFG, dict(per_step=25), 1)["physical"]

    assert score()
    for index in (24, 25, 224, 274):
        data[index]["opening"] = 0.5
        assert not score()
        data[index]["opening"] = 0.9
    data[1]["hits"] = [[1, 2]]
    assert not score()
