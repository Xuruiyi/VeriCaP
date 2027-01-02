"""Receipt projection only. No formal scene, account, signature or simulator."""

from copy import deepcopy
import json

import pytest
from vericap_aspire_worker import Episode
import vericap_formal_libero as reader


def example():
    ep = Episode(3, 2, suite="standin", init_mode="saved", max_steps=2200)
    position = dict(panel="reliability", task=ep.scope, saved_index=1,
                    seed=2, binding="registered", slot=f"reliability/{ep.scope}/1")
    item = dict(slot=position["slot"], saved_index=1, index=7, episode=ep.identity(),
                language="Hold a test block.", expected_initial="measured", state_id="row",
                bddl_id="local-test", declaration_id="test-declaration")
    return position, item


def test_saved_admission_has_no_implicit_development_or_unknown_row():
    position, item = example()
    bound = reader.bind_saved(position, item)
    assert bound["slot"] == 1 and bound["instruction"] == item["language"]
    assert bound["case"] == "eval_0007" and bound["planner"] == "v5-astra"
    for change in (dict(saved_index=True), dict(saved_index=3), dict(seed=False),
                   dict(panel="cross_task"), dict(task="other"), dict(binding="official_pair_pending")):
        with pytest.raises(ValueError):
            reader.bind_saved(dict(position, **change), item)
    for change in (dict(language=" "), dict(index=True), dict(saved_index=True), dict(declaration_id="")):
        with pytest.raises(ValueError):
            reader.bind_saved(position, dict(item, **change))
    for change in (dict(width=64), dict(height=48), dict(camera="other"), dict(seed=4),
                   dict(init_mode="seeded"), dict(max_steps=10)):
        with pytest.raises(ValueError):
            reader.bind_saved(position, dict(item, episode=dict(item["episode"], **change)))


def test_environment_requires_the_same_official_language_scope_and_ids():
    position, item = example()
    task = "Environment/libero_object/3"
    slot = f"reliability/{task}/1"
    item.update(task=task, scope=position["task"], pair_id="pair", slot=slot)
    position.update(task=task, slot=slot, binding="verified_official_pair", pair_id="pair",
                    bddl_id=item["bddl_id"], declaration_id=item["declaration_id"],
                    scope=item["scope"], state_id=item["state_id"], language_id=reader.content_id(item["language"]))
    assert reader.bind_saved(position, item)["slot"] == 1
    for key in ("scope", "pair_id", "language", "state_id", "bddl_id", "declaration_id"):
        with pytest.raises(ValueError):
            reader.bind_saved(position, dict(item, **{key:"replaced"}))


def test_only_settled_turns_in_order_from_the_same_registration(tmp_path):
    path = tmp_path/"subscription.jsonl"

    def write(n, *, last_pending=False):
        with path.open("w") as f:
            for turn in range(n):
                base = dict(registration="fixture", opportunity="item", turn=turn, attempt_id=f"test-{turn}",
                            request_sha256=f"{turn+10:064x}", view_sha256=f"{turn+20:064x}")
                for state in ("queued", "started", "finished"):
                    if state == "finished":
                        if last_pending and turn == n-1:
                            break
                        base.update(isolation_violation=False, delivery_uncertain=False, thread_id=str(turn),
                                    response_id=str(turn), turn_id=str(turn))
                    print(json.dumps(dict(base, phase=state,
                                          status="succeeded" if state=="finished" else state)), file=f)
    write(3)
    assert reader._settled_requests(path,"item","fixture") == ("test-0","test-1","test-2")
    with pytest.raises(ValueError):
        reader._settled_requests(path,"item","other")
    write(4)
    with pytest.raises(ValueError):
        reader._settled_requests(path,"item","fixture")
    write(2, last_pending=True)
    with pytest.raises(ValueError, match="unsettled"):
        reader._settled_requests(path,"item","fixture")


def test_projection_keeps_physical_unreported_support_and_loss_separate(monkeypatch):
    result = dict(protection={"fixture":{"satisfied":True}}, independent_success=True,
                  strategy_native_at_stop=True, released={"arm":True}, allowed_support={"cup":True},
                  physical_obligations={}, native_stable_at_stop_and_ten_ticks=True)
    meta = dict(program="blocked", steps=5, error=None)
    base = dict(scoring_protocol=reader.PROTOCOL, program_status="blocked", strategy_steps=5,
                replay_steps=5, scoring_steps=10, replay_status="complete", technical_missing=False)
    monkeypatch.setattr(reader, "score_common_receipt", lambda _: deepcopy(result))
    monkeypatch.setattr(reader, "review_support", lambda _:False)
    fields = reader.physical_fields(meta, dict(base, **result))
    assert fields["independent"] and not fields["program"] and not fields["support_diagnostic"]
    with pytest.raises(ValueError, match="cached"):
        reader.physical_fields(meta, dict(base, **dict(result, independent_success=False)))
    result.update(independent_success=False, allowed_support={"cup":False})
    meta["program"] = base["program_status"] = "ok"
    fields = reader.physical_fields(meta, dict(base, **result))
    assert fields["program"] and fields["reason"] == "support"
    for label, code in ((False,"protection_lost"), (None,"protection_unknown")):
        result["protection"]["fixture"]["satisfied"] = label
        assert reader.physical_fields(meta, dict(base, **result))["reason"] == code
    for changes in (dict(scoring_steps=9), dict(technical_missing=True), dict(replay_steps=4),
                    dict(replay_status="unknown"), dict(scoring_protocol="legacy")):
        with pytest.raises(ValueError):
            reader.physical_fields(meta, dict(base, **result, **changes))


def test_zero_control_is_a_recorded_nonwin_with_no_physical_credit():
    meta = dict(program="blocked", steps=0, error=None)
    score = dict(scoring_protocol=reader.PROTOCOL, program_status="blocked", strategy_steps=0,
                 replay_steps=0, scoring_steps=0, replay_status="unknown", technical_missing=False,
                 independent_success=None, score_status="unknown", zero_actions=True)
    fields = reader.physical_fields(meta, score)
    assert fields["reason"] == "zero_actions" and fields["independent"] is fields["protection"] is None
    with pytest.raises(ValueError):
        reader.physical_fields(meta, dict(score, zero_actions=False))


def test_rebuild_links_one_frozen_position_to_a_rechecked_terminal(tmp_path, monkeypatch):
    """Substitute trust checks explicitly. No records outside the pytest temp directory."""
    position, item = example()
    declaration = {"scope":position["task"]}
    item.update(version="fixture-version", registration="fictional", declaration_id=reader.content_id(declaration))
    row = reader.bind_saved(position, item)
    subdir = tmp_path / row["case"] / "0001"
    subdir.mkdir(parents=True)
    ledger = tmp_path/"subscription.jsonl"
    ledger.touch()
    plan = dict(stage="7-formal", planner="v5-astra", author_settings=reader.ACTOR,
                identity_version=3, channel=reader.CHANNEL, cli_version="fixture", rows=[row],
                ledger=str(ledger), snapshot_sha256=item["version"], registration_sha256=item["registration"])
    (tmp_path/"plan.json").write_text(json.dumps(plan))
    (subdir/"request.json").write_text(json.dumps({"author_settings":reader.ACTOR}))
    native = dict(program="blocked", steps=0, error=None, keyframes_only=False, evidence_sha256="sample")
    score = dict(scoring_protocol=reader.PROTOCOL, program_status="blocked", strategy_steps=0,
                 replay_steps=0, scoring_steps=0, replay_status="unknown", technical_missing=False,
                 independent_success=None, score_status="unknown", zero_actions=True,
                 declaration=declaration, receipt_sha256="no-real-receipt")
    (subdir/"native.json").write_text(json.dumps(native))
    (subdir/"score.json").write_text(json.dumps(score))

    def verify(folder, bound, **kwargs):
        assert folder == subdir and bound == row
        assert kwargs == dict(plan=plan, batch_dir=tmp_path, require_complete=True, verify_existing_row=True)
        return dict(verified=True, scope=position["task"], planner="v5-astra")

    def turn(path, key, registration):
        assert path == ledger and key == "eval_0007/0001" and registration == "fictional"
        return ("synthetic-turn",)

    monkeypatch.setattr(reader, "verify_slot_identity", verify)
    monkeypatch.setattr(reader, "_settled_requests", turn)
    monkeypatch.setattr(reader, "common_declaration", lambda _:declaration)
    result, proof, admission = reader.rebuild_libero(tmp_path, plan, position, item)
    assert result.slot == position["slot"] and result.requests == ("synthetic-turn",)
    assert result.reason == "zero_actions" and not result.passed
    assert admission == reader.content_id(item) and proof != admission
    for changes in (dict(stage="5-initial"), dict(rows=[row,row]), dict(channel="other"),
                    dict(snapshot_sha256="changed"), dict(planner="v5"), dict(ledger="other")):
        with pytest.raises(ValueError):
            reader.rebuild_libero(tmp_path, dict(plan,**changes), position, item)
    (subdir/"score.json").write_text(json.dumps(dict(score, declaration={"scope":"changed"})))
    with pytest.raises(ValueError, match="unbound"):
        reader.rebuild_libero(tmp_path, plan, position, item)
