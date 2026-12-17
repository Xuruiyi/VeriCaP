"""Regression cases for integrated course search and the registered release decision."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from cap_harness.vericap.course import ballots
from cap_harness.vericap.evolution import archives, public_branch, search
from cap_harness.vericap.learning import (
    Proposal,
    compare_pool,
    evolve,
    feedback,
    paired_evidence,
    promotion,
    valid_successor,
)


def row(seed=1, ok=False, **kwargs):
    return (
        dict(
            task="scene",
            seed=seed,
            steps=1,
            status="complete",
            registered_reset_matches=True,
            native_stop=ok,
            native_first_step=1 if ok else None,
            common={"independent_success": ok, "protection": {}},
        )
        | kwargs
    )


def inert(seed=1):
    return row(seed, steps=0, status="zero_actions", common=None)


def measured(folder, action, *, seed=1, result="stop", calls=None, checks=()):
    run = folder / str(seed)
    (run / "source").mkdir(parents=True)
    if calls is None:
        calls = [{"tool": "move_to_pose"}, {"tool": "close_gripper"}, {"tool": "open_gripper"}]
    (run / "source/program-result.json").write_text(json.dumps(dict(calls=calls, result=result)))
    (run / "source/vericap.json").write_text(json.dumps(dict(checks=checks)))
    reset = dict(
        controller={},
        layout_state={},
        internal_horizon=1000,
        internal_timestep=0,
        qpos=[0],
        qvel=[0],
        goal=False,
    )
    issued = dict(before_timestep=0, action=[action])
    journal = run / "native.jsonl"
    journal.write_text(json.dumps(reset) + "\n" + json.dumps(reset) + "\n")
    (run / "issued-native-actions.jsonl").write_text(json.dumps(issued) + "\n")
    return row(seed, native_run=str(run), native_journal=str(journal))


@pytest.mark.parametrize("pool", [{}, {"p": []}, {"p": [inert()]}])
def test_no_executable_draft_never_returns_a_winner(pool):
    votes = ballots(pool, "p", [1])
    assert votes["status"] == "no_policy" and votes["abstain"] and not votes["retain"]
    assert votes["winner"] is votes["native"] is votes["guarded"] is votes["physical"] is None
    assert compare_pool(pool, "p", [1])["selected"] is None


@pytest.mark.parametrize(
    "bad",
    [
        row(status="technical_missing"),
        row(registered_reset_matches=False),
        row(shared_provider_fault=True),
        row(common=dict(independent_success=None, protection={})),
        row(
            common=dict(independent_success=False, protection={}, replay_status="technical_missing")
        ),
        row(common=dict(independent_success=False, protection={"item": {"satisfied": None}})),
    ],
)
def test_technical_unknown_cannot_certify_a_gain_or_a_repair(bad):
    good = row(ok=True)
    decision = ballots({"p": [bad], "new": [good]}, "p", [1])
    assert decision["status"] == "abstain" and decision["winner"] is None
    assert not valid_successor(bad, good)
    evidence = paired_evidence([bad], [good], difference=lambda *_: {"kind": "issued"})
    assert not evidence["counts"].get("issued_rescue")
    assert promotion(evidence, True, ["one", "two"]) == "blocked"


def test_native_ballot_is_unfiltered_and_full_task_success_is_required():
    parent = row()
    unknown = row(ok=True, common=dict(independent_success=None, protection={}))
    harm = row(
        ok=True, common=dict(independent_success=True, protection={"a": {"satisfied": False}})
    )
    fake = row(native_stop=True, native_first_step=1)
    pool = dict(p=[parent], missing=[unknown], unsafe=[harm], fake=[fake])
    d = ballots(pool, "p", [1])
    assert d["coverage"] == {"native": 4, "physical": 3, "guarded": 2}
    assert d["native"] == "missing" and d["physical"] == "unsafe" and d["guarded"] == "fake"
    assert d["winner"] == "p" and d["status"] == "retained"
    assert d["supply"]["best_single"] == 1 and d["supply"]["selection_gap"] == 1
    assert compare_pool(pool, "p", [1])["selected"] == d["winner"]
    assert ballots(dict(p=[inert()], repair=[row(ok=True)]), "p", [1])["winner"] == "repair"
    assert ballots({"p": [parent]}, "p", [1], allow_retain=False)["winner"] is None


def test_fixed_trajectory_ignores_return_text_noise_and_unwitnessed_jaw_commands(tmp_path):
    old = measured(tmp_path / "parent", 0.5)
    text = measured(
        tmp_path / "text", 0.5, result="I am holding an object", calls=[{"tool": "move_to_pose"}]
    )
    noise = measured(tmp_path / "noise", 0.500001)
    side = measured(tmp_path / "side", -0.9)
    pool = {"p": [old], "text": [text], "noise": [noise], "side": [side]}
    others, branches = archives(pool, "p", horizon=1000)
    assert others == ["side"]
    assert all(b["stage"] == 1 for b in branches)
    assert [b["duplicate_of"] for b in branches] == [None, "p", "p", None]
    assert not archives(pool, "p", horizon=100)[0]
    assert not any(b["rewind"] for b in archives(pool, "p", horizon=100)[1])
    jaw = measured(tmp_path / "jaw", 0.4, calls=[{"tool": "close_gripper"}])
    assert public_branch(jaw, horizon=1000, suffix_reserve=50)["stage"] == 0


def test_anchored_hold_and_release_are_specific_to_identity_and_reset(tmp_path):
    base = dict(verdict=True, label="cup", camera="front", step=0)
    anchor = dict(base, check="anchor", event_id=1)
    hold = dict(base, check="holding", step=1, anchor_event_id=1)
    released = dict(hold, check="released")
    first = measured(tmp_path / "a", 0.1, checks=[anchor, hold, released])
    second = measured(
        tmp_path / "a", 0.2, seed=2, checks=[anchor, dict(hold, label="cup2"), released]
    )
    _, [branch] = archives({"a": [first, second]}, "p", horizon=800)
    assert branch["stages"] == [4, 1] and branch["stage"] == 1
    assert branch["steps"] == 2
    assert not archives({"a": [first, second | {"shared_provider_fault": True}]}, "p", horizon=800)[
        0
    ]


@pytest.mark.parametrize("runner", [search, evolve])
def test_empty_delivery_has_no_validation_or_binding(runner):
    parent = Proposal("p", "initial", "pass", "first")
    calls = []

    def evaluate(p, split, keys):
        calls.append(split)
        return [inert(keys[0])]

    kw = {"horizon": 1000} if runner is search else {}
    selected, _, decision = runner(
        parent, evaluate, lambda *_: [], [1], [2], observe=lambda _: {}, **kw
    )
    assert selected is None and decision["status"] == "no_policy"
    assert calls == ["development"]


def test_actor_preserves_two_lanes_across_two_parents_and_charges_rejections(tmp_path):
    class Actor:
        lanes = ("local", "alternative")

        def propose_lane(self, owner, hints, generation, lane):
            assert "qpos" not in str(hints) and "independent_success" not in str(hints)
            if generation == 2 and lane == "local":
                return None
            name = f"{generation}-{lane}"
            return Proposal(name, lane, name, "test", owner.name)

    def evaluate(p, split, keys):
        return [
            measured(
                tmp_path / split / p.name,
                {"base": 0.1, "local": 0.3, "alternative": 0.7}[p.family],
                seed=keys[0],
            )
        ]

    parent = Proposal("p", "base", "start", "first")
    winner, rounds, _ = search(parent, evaluate, Actor(), [1], [2], horizon=1000)
    assert winner == parent
    assert rounds[1]["parents"] == ["p", "1-local"]
    assert [a["family"] for a in rounds[1]["attempts"]] == ["local", "alternative"]
    assert rounds[1]["attempts"][0]["status"] == "no_submission"
    assert rounds[1]["duplicate_behaviors"] == {"2-alternative": "1-alternative"}


def test_feedback_keeps_only_uncleared_public_relation(tmp_path):
    a = dict(check="holding", label="cup", camera="wrist", verdict=False, step=1, reason="lost")
    item = measured(tmp_path, 0.2, checks=[a, dict(a, label="bowl"), dict(a, verdict=True)])
    assert feedback(item)["unresolved_relation"]["label"] == "bowl"


def test_panel_abstention_and_paired_validation(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import vericap_release_panel as panel

    task = dict(panel="familiar", development=[1], validation=[2], episode={"max_steps": 1000})
    fake = SimpleNamespace(
        root=tmp_path,
        dev=tmp_path / "study",
        tasks={"x": task, "y": task},
        plan={"integrated": True},
    )

    def read_pool(_, name, versions, split):
        if name == "x":
            return {"parent": [inert()]}, [1]
        if split == "development":
            return {"parent": [row()], "new": [row(ok=True)]}, [1]
        return {"parent": [row(2, True)], "new": [row(2)]}, [2]

    monkeypatch.setattr(panel, "pool", read_pool)
    assert panel.shortlist(fake, "x", ["parent"]) == []
    assert panel.select(fake, "x")[0] is None
    assert panel.shortlist(fake, "y", ["parent", "new"]) == ["parent", "new"]
    selected, reason = panel.select(fake, "y")
    assert selected == "parent" and reason["validation"]["status"] == "retained"
    (fake.dev / "y/finalists.json").write_text('["parent"]')
    with pytest.raises(ValueError, match="shortlist changed"):
        panel.select(fake, "y")


def test_adaptive_course_seals_before_validation_and_reuses_the_same_decision(
    monkeypatch, tmp_path
):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    from vericap_learning_actor import learn_on_panel
    import vericap_release_panel as panel

    task = dict(
        panel="familiar", development=[1, 2, 3], validation=[4], episode={"max_steps": 1000}
    )
    actor = SimpleNamespace(
        task="scene",
        dev=[1, 2],
        max_steps=1000,
        lanes=("local", "alternative"),
        propose_lane=lambda owner, _h, _g, lane: Proposal(lane, lane, lane, "strategy", owner.name),
    )
    rows = {}

    def develop(name, version, split, keys):
        if split == "validation":
            frozen = json.loads((tmp_path / "study/scene/finalists.json").read_text())
            assert frozen == ["parent", "alternative"]
            assert version in frozen
        action = {"parent": 0.1, "local": 0.2, "alternative": 0.3}[version]
        batch = [
            measured(tmp_path / "study" / name / version / split, action, seed=k)
            | row(k, version == "alternative")
            for k in keys
        ]
        rows[version, split] = batch
        return batch

    def read_pool(_panel, _name, versions, split):
        return {v: rows[v, split] for v in versions}, task[split][:2]

    monkeypatch.setattr(panel, "pool", read_pool)
    fake = SimpleNamespace(
        root=tmp_path,
        inputs=tmp_path / "inputs",
        dev=tmp_path / "study",
        tasks={"scene": task},
        plan={"integrated": True},
        develop=develop,
    )
    (fake.inputs / "scene").mkdir(parents=True)
    (fake.inputs / "scene/parent.py").write_text("parent")
    chosen, _, vote = learn_on_panel(fake, actor, generations=1)
    assert chosen.name == vote["winner"] == "alternative"
    assert ("local", "validation") not in rows
    task["panel"] = "unfamiliar"
    with pytest.raises(ValueError, match="outside registered"):
        learn_on_panel(fake, actor)


def test_unsubmitted_initial_draft_and_duplicate_holdouts_never_launch(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    from vericap_learning_actor import learn_from_frame

    attempts = []
    actor = SimpleNamespace(dev=[1], initial=lambda: attempts.append("initial"))
    with pytest.raises(ValueError, match="independent validation"):
        learn_from_frame(actor, None, [2, 2])
    assert not attempts
    winner, rounds, decision = learn_from_frame(actor, None, [2])
    assert winner is None and not rounds and decision["status"] == "no_policy"
    assert attempts == ["initial"]


def test_new_anchor_cannot_clear_previous_objects_failure(tmp_path):
    e = dict(
        check="holding",
        label="cup",
        camera="wrist",
        anchor_event_id=1,
        verdict=False,
        step=5,
        reason="slipped",
    )
    row = measured(tmp_path, 0.2, checks=[e, dict(e, step=10, anchor_event_id=7, verdict=True)])
    assert feedback(row)["unresolved_relation"]["step"] == 5
