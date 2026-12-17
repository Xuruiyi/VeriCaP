import json
from types import SimpleNamespace

import numpy as np
import pytest

from cap_harness.vericap.continuation import closure_decision, track_segment
from cap_harness.vericap.contract_session import ContractSession
from cap_harness.vericap.mechanisms import difficulty, split_layouts, withdrawal
from cap_harness.vericap.release import Manifest


def test_named_geometry_does_not_use_plate():
    def body(role, x):
        return dict(root_body=role + "_main", xyz=[x, 0, 0])

    g = {
        k: body(k, x)
        for k, x in zip(
            ("akita_black_bowl_1", "plate_1", "wooden_cabinet_1"), (0.02, 0.5, 0.01), strict=True
        )
    }
    assert difficulty("libero_90-8", g) == pytest.approx(0.01)
    g["wooden_cabinet_1"] = g["plate_1"]
    with pytest.raises(ValueError):
        difficulty("libero_90-8", g)


def test_screen_is_private_and_bounded():
    d = dict(ordinary=1, stress=1, development=[1, 2, 3], validation=[4], public_seed=5)
    entries = [
        dict(
            seed=i,
            goal=False,
            duplicate_of_seed=None,
            private_geometry={"white_cabinet_1": dict(joint="white_cabinet_1_top_level", open_m=g)},
        )
        for i, g in enumerate((0.17, 0.15, 0.16, 0.19), 1)
    ]
    assert split_layouts("libero_90-28", d, entries) == dict(ordinary=[1], stress=[3])
    entries[2]["duplicate_of_seed"] = 2
    with pytest.raises(ValueError):
        split_layouts("libero_90-28", d, entries)


@pytest.mark.parametrize(
    "gap,decision",
    [
        (None, "unknown"),
        (float("nan"), "unknown"),
        (0.0005, "closed"),
        (0.001, "unresolved"),
        (-0.004, "unresolved"),
        (0.002, "recontact"),
        (0.012, "unresolved"),
    ],
)
def test_only_visible_positive_residual_can_trigger(gap, decision):
    assert closure_decision(gap, 0.152, 0.125, 0.0008, remaining=1200) == decision
    assert closure_decision(gap, 0.152, 0.125, 0.0008, remaining=1200, retried=True) != "recontact"
    assert closure_decision(gap, 0.152, 0.125, 0.0008, remaining=250) != "recontact"


def test_unknown_handle_withdraws_before_deciding():
    calls = []

    def move(poses, **kwargs):
        calls.append(poses[0])
        return True

    ctx = SimpleNamespace(
        grip=lambda x: True,
        poses=lambda p, q: p,
        execute=move,
        event=lambda *a, **k: None,
        locate=lambda *a, **k: None,
        settle=lambda: True,
        fail=lambda *a: False,
    )
    stage = dict(role="handle", front_tolerance_m=0.0008, minimum_displacement_m=0.125)
    assert not ContractSession._withdraw_and_check(
        ctx, stage, np.zeros(3), np.zeros(3), np.array([0, 0.175, 0]), None
    )
    np.testing.assert_allclose(calls, [[0, 0.095, 0], [0, 0.095, 0.15]])


def test_profiles_do_not_leak_between_stages():
    for profile, segment in (
        ("pan_grip", "pan_grip"),
        ("entry_track", "pan_entry"),
        ("nested_grip", "nested_grip"),
        ("nested_lift", "nested_lift"),
        ("nested_lower", "nested_lower"),
    ):
        assert track_segment(profile, segment)
        assert not track_segment(profile, "retreat")
        assert not track_segment(profile, None)
        with pytest.raises(ValueError):
            Manifest("v", "libero-pro:libero_90:8", strategy="reference", execution_profile=profile)
    assert track_segment("pan_both", "pan_entry") and track_segment("pan_both", "pan_grip")
    assert not track_segment("entry_track", "pan_grip")


def test_withdrawal_requires_clear_gripper(tmp_path):
    (tmp_path / "source").mkdir()
    motions = [
        dict(
            event="motion",
            step=i + 1,
            start_step=i,
            completion="controller",
            position_error_m=0,
            angular_error_rad=0,
            target_m=xyz,
        )
        for i, xyz in enumerate(([0, 0.175, 0], [0, 0.095, 0], [0, 0.095, 0.15]))
    ]
    (tmp_path / "source/vericap.json").write_text(json.dumps(dict(stages=motions)))
    row = dict(
        native_run=str(tmp_path),
        steps=3,
        common=dict(
            contact_samples=[dict(hand_drawer=False) for _ in range(14)],
            strategy_native_trace=[False, True, True, True],
            independent_success=True,
        ),
    )
    assert withdrawal(row)["closed_and_clear"]
    row["common"]["contact_samples"][-1]["hand_drawer"] = True
    assert not withdrawal(row)["closed_and_clear"]


def test_replay_contact_sampler_keeps_named_roles():
    from cap_harness.validation.evaluators.common_physics import PhysicsSamples

    model = SimpleNamespace(get_joint_qpos_addr={"white_cabinet_1_top_level": 0}.__getitem__)
    data = SimpleNamespace(qpos=[-0.002])
    fixture = SimpleNamespace(name="white_cabinet_1")
    env = SimpleNamespace(
        sim=SimpleNamespace(model=model, data=data),
        objects=[fixture],
        robots=[SimpleNamespace(gripper=object())],
        check_contact=lambda a, b: False,
    )
    samples = PhysicsSamples(
        env, dict(roles={"drawer": fixture.name}, released=[], support=[], protect={})
    )
    assert samples.contact_sample() == {"drawer_m": -0.002, "hand_drawer": False}
    data.qpos[0] = 0.001
    assert samples.contact_sample()["drawer_m"] == 0.001


def test_cross_caller_uses_source_only(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import vericap_mechanism_review as review

    def trial(k, success):
        return dict(
            task="libero_90-74",
            seed=k,
            steps=17,
            status="complete",
            common={"independent_success": success},
        )

    monkeypatch.setattr(review, "entry_effect", lambda a, b: True)
    name = "libero_90-74"
    matrix = {name: {"book_on": [trial(3, True)], "book_off": [trial(3, False)]}}
    plan = {
        name: dict(
            versions=["book_off", "book_on"],
            transfer=dict(source="libero_90-40", choice="book_off"),
        )
    }
    selection = dict(selection={name: dict(finalist=None)})
    result = review.evaluate(selection, matrix, plan)[name]["transfer"]
    assert result["vs_on"]["10"] == 1
    assert result["vs_off"]["00"] == 1
    assert result["positions"][0]["source_updated"] is False
    plan[name]["transfer"]["source"] = name
    with pytest.raises(ValueError):
        review.evaluate(selection, matrix, plan)


def test_stage_transfer_needs_preservation_and_attributed_gain(monkeypatch):
    from cap_harness.vericap import mechanisms

    def trial(k, success):
        return dict(
            task="libero_90-40",
            seed=k,
            steps=23,
            status="complete",
            registered_reset_matches=True,
            native_stop=success,
            native_first_step=20 if success else None,
            common=dict(independent_success=success, protection={}),
        )

    before = [trial(3, False), trial(4, True)]
    after = [trial(3, True), trial(4, True)]
    monkeypatch.setattr(mechanisms, "entry_effect", lambda x, y: False)
    assert not mechanisms.learn_entry(before, after)["enabled"]
    monkeypatch.setattr(mechanisms, "entry_effect", lambda x, y: True)
    assert mechanisms.learn_entry(before, after)["enabled"]
    after[1] = trial(4, False)
    assert not mechanisms.learn_entry(before, after)["enabled"]


def test_same_checkout_review_does_not_allow_unlocked_recovery(monkeypatch, tmp_path):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import vericap_mechanism_review as review

    monkeypatch.setattr(
        review, "git", lambda path, command, *args: "v2" if command == "rev-parse" else ""
    )
    (tmp_path / "development-lock.json").write_text('{"host":"v2"}')
    (tmp_path / "development-holds.json").write_text("{}")
    info = review.evaluator_check(tmp_path)
    assert info["strategy"] == info["replay"] == "v2"
    (tmp_path / "recovery-grants.json").write_text("{}")
    with pytest.raises(ValueError, match="missing replay"):
        review.evaluator_check(tmp_path)
