from copy import deepcopy
from pathlib import Path

import pytest

from cap_harness.vericap.familiar import ARMS, partition, screen_pool
from cap_harness.vericap.learning import screening_keys
from cap_harness.vericap.release import Manifest


def task():
    return dict(
        public_seed=100,
        development=list(range(1, 37)),
        validation=[37, 38],
        candidates=[39],
        screen={"ordinary": [1, 2, 3, 4], "stress": [36, 35, 34, 33]},
    )


def test_screen_keeps_legacy_and_accounts_for_all_strata():
    spec = task()
    layouts = {k: dict(goal=False, qpos=[-k / 1000, 0, 0]) for k in spec["development"]}
    assert partition("libero_90-28", spec, layouts) == spec["screen"]
    assert screening_keys(spec) == [1, 2, 3, 4, 36, 35, 34, 33]
    spec.pop("screen")
    assert screening_keys(spec) == [1, 2]


@pytest.mark.parametrize("key", [1, 37, 39, 0, True, 1.5])
def test_screen_rejects_invalid_or_repeated_keys(key):
    spec = task()
    spec["screen"]["stress"][0] = key
    with pytest.raises(ValueError):
        screening_keys(spec)


def opportunity(k, success):
    return dict(
        task="libero_90-40",
        seed=k,
        status="complete",
        steps=40,
        native_stop=success,
        native_first_step=40 if success else None,
        registered_reset_matches=True,
        common=dict(independent_success=success, protection={}),
    )


def test_candidate_must_preserve_wins_and_change_real_outcomes():
    spec = task()
    parent = [opportunity(k, k in (1, 2, 3)) for k in screening_keys(spec)]
    data = {v: deepcopy(parent) for v in ARMS}
    assert screen_pool(spec, data)["status"] == "retained"
    for i in range(4, 8):
        data[ARMS[1]][i] = opportunity(parent[i]["seed"], True)
    data[ARMS[2]][3] = opportunity(4, True)
    assert screen_pool(spec, data)["finalist"] == ARMS[2]
    data[ARMS[2]][0] = opportunity(1, False)
    assert screen_pool(spec, data)["finalist"] == ARMS[1]
    data[ARMS[1]][4]["common"]["protection"] = {"drawer": {"satisfied": False}}
    assert screen_pool(spec, data)["finalist"] is None
    data[ARMS[3]][3] = opportunity(4, True)
    data[ARMS[3]][0]["status"] = "technical_missing"
    assert screen_pool(spec, data)["finalist"] is None
    with pytest.raises(ValueError):
        screen_pool(spec, dict(data, landing=parent))
    data[ARMS[0]].reverse()
    with pytest.raises(ValueError):
        screen_pool(spec, data)


@pytest.mark.parametrize("arm", ARMS)
def test_paired_scope(arm):
    with pytest.raises(ValueError):
        Manifest(
            "trial",
            "libero-pro:libero_90:28",
            strategy="reference",
            execution_profile=arm,
            permission="default",
        )
    with pytest.raises(ValueError):
        Manifest(
            "trial", "libero-pro:libero_90:28", strategy="reference", execution_profile="landing"
        )
    m = Manifest("trial", "libero-pro:libero_90:63", strategy="reference", execution_profile=arm)
    assert m.execution_profile == arm


def test_recovered_provider_keeps_original_and_uses_replacement_status(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    from vericap_panel import effective_receipt

    (tmp_path / "recovery-grants.json").write_text('{"slot/native":"verified shared outage"}')
    folder = tmp_path / "slot"
    replacement = opportunity(1, False) | {"native": str(folder / "native-recovery")}
    original = dict(status="technical_missing", shared_provider_fault=True, recovered=replacement)
    assert effective_receipt(tmp_path, folder, original)["shared_provider_fault"] is False
    assert original["shared_provider_fault"] is True
    replacement["shared_provider_fault"] = True
    assert effective_receipt(tmp_path, folder, original)["shared_provider_fault"] is True


@pytest.mark.parametrize("field,bad", [("native_first_step", None), ("native_stop", False)])
def test_single_native_loss_and_fixed_tie_order(field, bad):
    spec = task()
    keys = screening_keys(spec)
    matrix = {arm: [opportunity(k, k == 1 or arm != ARMS[0]) for k in keys] for arm in ARMS}
    assert screen_pool(spec, matrix)["finalist"] == ARMS[1]
    for i in range(1, 4):
        matrix[ARMS[i]][0][field] = bad
        assert screen_pool(spec, matrix)["finalist"] == (ARMS[i + 1] if i < 3 else None)


def test_locked_screen_in_fresh_reader(tmp_path, monkeypatch):
    import json

    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    from vericap_adaptive import Adaptive
    from vericap_confirm import digest
    from vericap_release_panel import shortlist

    from cap_harness.vericap.familiar import DIAGNOSTICS, TASKS, partition

    spec = task()
    spec.pop("screen")
    spec["validation"] = list(range(51, 57))
    reg = tmp_path / "registration.json"
    reg.write_text(
        json.dumps(
            dict(
                installation=str(tmp_path),
                historical=str(tmp_path),
                previous=str(tmp_path),
                schema="adaptive-1",
                protocol="familiar-factorial-v1",
                tasks=dict.fromkeys(TASKS, spec),
            )
        )
    )
    (tmp_path / "locks").mkdir()
    for name in TASKS:
        layouts = {k: dict(goal=False, qpos=[k / 1000.0] * 44, seed=k) for k in spec["development"]}
        path = tmp_path / "campaign" / name / "frame" / "layouts.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(dict(entries=list(layouts.values()))))
        bindings = ["parent", *ARMS]
        if name == "libero_90-63":
            bindings.extend(DIAGNOSTICS)
        package = dict(
            registration=digest(reg),
            layouts=digest(path),
            bindings=dict.fromkeys(bindings),
            screen=partition(name, spec, layouts),
            validation=spec["validation"],
        )
        (tmp_path / "locks" / (name + ".json")).write_text(json.dumps(package))
    p = Adaptive(tmp_path)
    for name in TASKS:
        assert len(screening_keys(p.tasks[name])) == 8
        with pytest.raises(ValueError, match="paired pilot"):
            shortlist(p, name, ["parent", "paired_10"])
    file = tmp_path / "locks" / "libero_90-28.json"
    sealed = json.loads(file.read_text())
    for case in ["order", "missing", "wrong_arm"]:
        altered = deepcopy(sealed)
        if case == "order":
            altered["screen"]["stress"].reverse()
        if case == "missing":
            altered["screen"]["ordinary"].pop()
        if case == "wrong_arm":
            altered["bindings"].pop("paired_10")
        file.write_text(json.dumps(altered))
        with pytest.raises(ValueError):
            Adaptive(tmp_path)
    file.rename(tmp_path / "parked.json")
    with pytest.raises(ValueError):
        screening_keys(Adaptive(tmp_path).tasks["libero_90-28"])


def test_validation_locks_unique_winner_and_disjoint_keys(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    from vericap_familiar_validation import validation_plan

    package = {"validation": [21, 22, 23, 24, 25, 26], "confirmation": [41, 42]}
    screen = dict(
        keys=[1, 2, 3, 4, 11, 12, 13, 14],
        status="advance",
        finalist="paired_10",
        eligible=["paired_10", "paired_11"],
    )
    assert validation_plan(package, screen, "paired_10") == dict(
        versions=["parent", "paired_10"], keys=package["validation"]
    )
    for bad in ("paired_11", "landing", None):
        with pytest.raises(ValueError):
            validation_plan(package, screen, bad)
    for bad in (1, 11, 21, 42):
        with pytest.raises(ValueError):
            validation_plan(
                package | {"validation": [21, 22, 23, 24, 25, bad]}, screen, "paired_10"
            )
    with pytest.raises(ValueError):
        validation_plan(package, screen | {"status": "blocked"}, "paired_10")
