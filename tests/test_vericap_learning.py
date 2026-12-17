import json
from pathlib import Path

import pytest

from cap_harness.vericap.learning import (
    Proposal,
    Repair,
    backward_tasks,
    compare_pool,
    evolve,
    first_change,
    paired_evidence,
    promotion,
    require_partitions,
    retrieve,
)
from cap_harness.vericap.open_evidence import public_symptoms


def row(seed=1, success=True, **other):
    r = dict(
        status="complete",
        task="example",
        seed=seed,
        steps=2,
        registered_reset_matches=True,
        native_stop=success,
        native_first_step=1 if success else None,
        common=dict(independent_success=success, protection={}),
    )
    return r | other


def test_learning_partitions_disallow_tuple_overlap():
    require_partitions(1, [2, 3], [4], [5, 6])
    for dev in ([], [1], [2, 2], [4], [5], [False]):
        with pytest.raises(ValueError):
            require_partitions(1, dev, [4], [5, 6])


def test_gate_requires_paired_coverage_and_preservation():
    parent = [row(), row(2, False)]
    drop = [row(success=False), row(2)]
    harm = [
        row(),
        row(2, common=dict(independent_success=True, protection={"p": {"satisfied": False}})),
    ]
    keep = [row(), row(2)]
    result = compare_pool(dict(base=parent, loss=drop, harm=harm, new=keep), "base", [1, 2])
    assert result["eligible"] == ["new", "base"]
    assert compare_pool({"base": parent, "clone": parent}, "base", [1, 2])["selected"] == "base"
    with pytest.raises(ValueError):
        compare_pool({"base": parent, "new": keep[::-1]}, "base", [1, 2])


def test_two_generations_retain_parent_on_validation_regression():
    parent = Proposal("p", "keep", "p", "unchanged")
    attempts = []

    def propose(p, hints, gen):
        assert hints == ["public"]
        yield Proposal("copy", "clone", p.code, "same", p.name)
        yield Proposal("v" + str(gen), "new", "new" + str(gen), "change approach", p.name)

    def simulate(p, split, seeds):
        attempts.append((p.name, split))
        return [row(k, p.name == "v1" if split == "development" else p.name == "p") for k in seeds]

    winner, rounds, check = evolve(
        parent,
        simulate,
        propose,
        [1],
        [2],
        observe=lambda r: "public",
        difference=lambda a, b: dict(kind="issued", tick=1),
    )
    assert rounds[1]["parent"] == "v1" and len(rounds[0]["children"]) == 1
    assert len(attempts) == 5 and winner.name == "p" and check["scores"]["p"][0] == 1


@pytest.mark.parametrize(
    "kind", ["issued", "ended", "identical", "prior_state_diverged", "unmatched"]
)
def test_actual_prefix_and_unobserved_branches(tmp_path, kind):
    rows = []
    for i in range(2):
        folder = tmp_path / str(i)
        folder.mkdir()
        n = 1 if i and kind == "ended" else 2
        h = dict(
            internal_timestep=10,
            internal_horizon=110,
            controller="joint",
            layout_state={},
            qpos=[0],
            qvel=[0],
            goal=False,
        )
        states = [h] + [
            dict(qpos=[1], qvel=[int(i and k == 0 and kind == "prior_state_diverged")], goal=False)
            for k in range(n)
        ]
        actions = [
            dict(before_timestep=10 + k, action=[int(i and k == 1 and kind == "issued")])
            for k in range(n)
        ]
        for name, seq in (("native", states), ("issued-native-actions", actions)):
            (folder / (name + ".jsonl")).write_text("".join(json.dumps(obj) + "\n" for obj in seq))
        rows.append(
            row(
                success=bool(i),
                steps=n,
                native_journal=str(folder / "native.jsonl"),
                registered_reset_matches=not (i and kind == "unmatched"),
            )
        )
    assert first_change(*rows)["kind"] == kind
    pair = paired_evidence([rows[0]], [rows[1]])
    assert bool(pair["counts"].get("issued_rescue")) == (kind == "issued")


def test_promotion_and_disjoint_suffix_decisions():
    card = Repair("skill", "v2", "source", "parallel", "tracking", "transfer", 200)
    for suffix, remain, expected in (
        ("transfer", 201, True),
        ("contact", 201, False),
        ("transfer", 199, False),
    ):
        assert (
            bool(
                retrieve(
                    [card], tool="parallel", symptom="tracking", suffix=suffix, remaining=remain
                )
            )
            == expected
        )
    ev = {"counts": {"issued_rescue": 1}}
    assert promotion(ev, False, []) == "proposal"
    assert promotion(ev, True, ["A", "A"]) == "source_reproduced"
    assert promotion(ev, True, ["A", "B"]) == "transfer_candidate"
    ev["counts"]["loss"] = 1
    assert promotion(ev, True, ["A", "B"]) == "blocked"
    hist = {
        "a": dict(library="v1", development_rate=0.4),
        "b": dict(library="v1", development_rate=0.95),
        "c": dict(library="v2", development_rate=0),
        "d": dict(library="v1", development_rate=0.3, rerun=True),
    }
    assert backward_tasks(hist, "v2") == ["a"]


def test_public_feedback_never_deduces_terminal_from_first_error():
    hint = public_symptoms(
        {"calls": [dict(tool="move_to_pose", failure_code="timeout", qpos=[4])]},
        [dict(check="anchor", verdict=None, step=5, reason="ambiguous_instance", truth="bad")],
        10,
        True,
    )
    assert hint["kind"] == "native_stop" and hint["anchor_count"] == 1 and "truth" not in str(hint)
    assert "qpos" not in str(hint)


def test_skill_lends_only_for_long_non_contact_transit():
    from types import SimpleNamespace

    captured = []
    env = dict(
        get_robot_state=lambda: SimpleNamespace(joint_positions={"primary": [0.0] * 7}),
        move_to_joints=lambda *a, **kw: captured.append(kw["max_steps"]),
    )
    source = Path(__file__).parents[1] / "examples/vericap/learning_library/budgeted_joint.py"
    exec(source.read_text(), env)
    for mode, remaining in (
        ("contact", 900),
        ("transport", 900),
        ("presentation", 530),
        ("acquire", 55),
    ):
        env["skill"]([1.5] * 7, 0.01, 120, remaining, "primary", mode)
    assert captured == [120, 255, 120, 55]


def test_public_actor_uses_first_frame_and_rejects_wrong_split(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    from vericap_aspire_author import AUTHOR_PROTOCOL_V2
    import vericap_learning_actor as actors

    source = tmp_path / "source"
    source.mkdir()
    (source / "assets.json").write_text("{}")
    frame = tmp_path / "frame"
    frame.mkdir()
    (frame / "public.json").write_text(json.dumps({"instruction": "put on table"}))
    (frame / "agentview.png").write_bytes(b"image")
    parent = tmp_path / "parent"
    (parent / "validation").mkdir(parents=True)
    raw = parent / "policy.py"
    raw.write_text("result = 1")
    record = parent / "validation" / "row.json"
    record.write_text(json.dumps(row(arm="vericap", policy=str(raw))))
    monkeypatch.setattr(
        actors,
        "describe_static_contract",
        lambda *args, **kw: dict(author_protocol=AUTHOR_PROTOCOL_V2),
    )
    jobs = []

    def submit(job):
        jobs.append(job)
        return raw.read_text()

    actor = actors.PublicActor(
        destination=tmp_path / "jobs",
        source=source,
        frame=frame,
        hosts={},
        settings={"author_protocol": AUTHOR_PROTOCOL_V2},
        max_steps=50,
        dev_seeds=[1],
        task="example",
        trials=lambda _: (parent, [record]),
        submit=submit,
    )
    program = actor.initial()
    assert program.code == "result = 1"
    assert (jobs[0].packet / "target-start.png").read_bytes() == b"image"
    with pytest.raises(ValueError, match="assigned parent"):
        list(actor(program, [], 1))
    assert len(jobs) == 1


def test_package_and_frozen_winner_identity(tmp_path, monkeypatch):
    root = Path(__file__).parents[1]
    monkeypatch.syspath_prepend(str(root / ".claude/skills/evosearch/scripts"))
    from freeze_best import freeze_best, sha256_file

    run = tmp_path / "run"
    caller = run / "robosuite/cube_stack/task_0"
    caller.mkdir(parents=True)
    (caller / "fix_code.py").write_text("base")
    (run / "campaign.json").write_text(json.dumps({"dev_seeds": [101]}))
    search = tmp_path / "search"
    it = search / "iter_00"
    items = []
    for name, code in (("candidate_A", "base"), ("candidate_B", "fix")):
        path = it / name / "code.py"
        path.parent.mkdir(parents=True)
        path.write_text(code)
        identity = dict(
            init_mode="saved",
            code_sha256=sha256_file(path),
            campaign=str(run.resolve()),
            benchmark="robosuite",
            suite="cube_stack",
            task_id=0,
            seeds=[101],
            camera_height=512,
            camera_width=800,
            max_steps=1000,
        )
        (path.parent / "trial-identity.json").write_text(json.dumps(identity))
        record = path.parent / "eval/robosuite/cube_stack/00-task/0101/run"
        (record / "source").mkdir(parents=True)
        (record / "source/program.py").write_text(code)
        (record / "run.json").write_text(
            json.dumps(
                dict(
                    benchmark="robosuite",
                    suite="cube_stack",
                    task_id=0,
                    seed=101,
                    init_mode="saved",
                    capture=dict(max_steps=1000, camera_width=800, camera_height=512),
                )
            )
        )
        (record / "outcome.json").write_text(
            json.dumps(dict(task_success=code == "fix", program_ok=True))
        )
        items.append(
            dict(
                candidate=name,
                code_path=str(path),
                identity=identity,
                trial_results=[
                    dict(
                        seed=101,
                        termination_reason="ok",
                        task_success=code == "fix",
                        error=False,
                        run_dir=str(record),
                    )
                ],
            )
        )
    (it / "iter_summary.json").write_text(
        json.dumps(
            dict(
                benchmark="robosuite",
                suite="cube_stack",
                task_id=0,
                trial_seeds=[101],
                init_mode="saved",
                candidates=items,
            )
        )
    )
    winner = freeze_best(run, search, "robosuite", "cube_stack", 0)
    assert (
        not winner["parent_retained"] and (search / "evosearch_best_code.py").read_text() == "fix"
    )
    (it / "candidate_B/code.py").write_text("not the winner")
    with pytest.raises(ValueError, match="differs"):
        freeze_best(run, search, "robosuite", "cube_stack", 0)


def test_confirmation_capture_preserves_development_and_legacy_arguments(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    from vericap_next import Panel

    panel = Panel.__new__(Panel)
    panel.plan = {"runtime": {}}
    args = ("--episode", tmp_path / "confirm/key-1/vericap/episode.json")
    legacy = [*args, "--host", "vericap", "--contract", "host"]
    assert panel.native_arguments("vericap", args) == legacy
    panel.plan["runtime"]["confirmation_capture"] = "slim_eval"
    assert panel.native_arguments("vericap", args) == [*legacy, "--capture-profile", "slim_eval"]
    study = ("--episode", tmp_path / "study/x/development/1/episode.json")
    assert "--capture-profile" not in panel.native_arguments("vericap", study)


def test_new_snapshot_fails_if_either_learning_pipeline_is_missing(monkeypatch):
    root = Path(__file__).parents[1]
    monkeypatch.syspath_prepend(str(root / "scripts"))
    from vericap_snapshot import validate_package

    paths = {
        str(p.relative_to(root)) for name in (".codex", ".claude") for p in (root / name).rglob("*")
    }
    validate_package(root, paths)
    with pytest.raises(ValueError, match="incomplete learning"):
        validate_package(root, paths - {".claude/skills/evosearch/scripts/evosearch_eval.py"})


def test_authorized_recovery_cannot_replace_a_valid_result(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1]/"scripts"))
    from vericap_panel import effective_receipt
    folder=tmp_path/"slot"
    score=folder/"review-recovery/common-score.json"
    score.parent.mkdir(parents=True)
    score.write_text(json.dumps(dict(native_run="native-1",episode={"seed":1},replay_status="complete")))
    original=dict(status="technical_missing",native_run="native-1",steps=2,seed=1,
                  recovered_independent_receipt=str(score))
    grants=tmp_path/"recovery-grants.json"
    grants.write_text("{}")
    with pytest.raises(ValueError,match="unregistered"):
        effective_receipt(tmp_path,folder,original)
    grants.write_text(json.dumps({"slot/review":"confirmed process failure"}))
    assert effective_receipt(tmp_path,folder,original)["status"]=="complete"
    assert original["status"]=="technical_missing"
    (folder/"review").mkdir()
    (folder/"review/common-score.json").write_text(json.dumps({"replay_status":"complete"}))
    with pytest.raises(ValueError,match="cannot replace"):
        effective_receipt(tmp_path,folder,original)


def test_noncontiguous_seed_list_is_consumable(monkeypatch):
    root=Path(__file__).parents[1]
    monkeypatch.syspath_prepend(str(root/".claude/skills/iterative-debugging/scripts"))
    from campaign import format_seed_range

    from cap_harness.batch import parse_seed_arguments
    assert parse_seed_arguments(format_seed_range([3,7,9]).split())==[3,7,9]
