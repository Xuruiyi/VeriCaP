"""Offline recovery comparison tests using a fresh isolated ledger for each test."""
import json
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
from test_formal_subscription import fake_launch
import vericap_astra_subscription as sub
from vericap_program_pilot import CASES
from vericap_subscription_panel import RECOVERY, recovery_rows, validate_design

from cap_harness.vericap.programs.relations import public_request
from cap_harness.vericap.programs.semantics import PROMPT_V5, RECOVERY_PROMPT_V5


def test_strict_recovery_assignment():
    items = []
    for i, (fault, name) in enumerate(RECOVERY):
        suite, task_id, index = CASES[name]
        items.append(dict(template=name, key=f"Group{i}", fault=fault, seed=i+1, model="v5-astra",
                          rule_control=None, group="Original", axes=[], suite=suite, task_id=task_id,
                          index=index))
    lock = dict(stage="5-recovery", rows=items, actor=sub.ACTOR, planner="v5-astra", channel=sub.CHANNEL,
                budget=dict(model_attempts_max=8, model_slots=4, rule_slots=8, current_image_per_request=1,
                            timeout_s=180, max_steps=2200), render="egl")
    validate_design(lock)
    out = recovery_rows([dict(case=r["key"]) for r in items], items)
    assert len(out) == 12
    for i in range(4):
        triplet = out[i::4]
        assert [r["d_arm"] for r in triplet] == ["local","det","model"]
        assert [r["planner"] for r in triplet] == ["v5+local-only", "v5+no-recovery", "v5-astra"]
        assert len({r["fault"] for r in triplet}) == 1
    with pytest.raises(ValueError, match="budget"):
        validate_design(dict(lock, budget=dict(lock["budget"], model_attempts_max=12)))
    lock["rows"][1]["fault"] = "short"
    with pytest.raises(ValueError, match="comparison"):
        validate_design(lock)


def test_rule_opening_is_not_model_usage_and_cannot_be_changed(tmp_path, monkeypatch):
    monkeypatch.setattr(sub, "_launch", fake_launch)
    monkeypatch.setattr(sub, "subscription_check", lambda **kw: kw)
    request = public_request("put the bowl on the plate", SimpleNamespace(limit=2200, steps=0), 0, {}, "", PROMPT_V5)
    view = np.zeros((32, 32, 3), np.uint8)
    ledger = tmp_path / "subscription.jsonl"
    author = sub.SubscriptionAuthor(ledger=ledger, opportunity="s", registration="r", max_requests=8,
                                    authorize=lambda _: None, recovery_only=True)
    folder = tmp_path / "s"
    (folder / "views").mkdir(parents=True)
    attempts = []
    events = []
    proposals = []
    plan = dict(ledger=str(ledger), stage="5-recovery", registration_sha256="r", author_settings=sub.ACTOR)
    req = dict(instruction=request["instruction"], subscription=dict(ledger=str(ledger),
               opportunity="s", registration="r"))

    def capture(item):
        event = dict(event="author_attempt", step=5, **item)
        events.append(event)
        attempts.append(event)

    def audit():
        (folder / "events.jsonl").write_text("".join(json.dumps(e)+"\n" for e in events))
        if attempts:
            (folder / "author_attempts.jsonl").write_text("".join(json.dumps(e)+"\n" for e in attempts))
        sub.verify_slot(folder, req, plan, attempts, proposals, 2200)

    author.attempt_callback = capture
    for turn, step in enumerate((0, 5)):
        Image.fromarray(view).save(folder / "views" / f"{step:04d}-agentview.png")
        events.append(dict(event="public_frame", step=step, masked=False, depth_pixels=100, camera="agentview"))
        if turn:
            request.update(turn=1, remaining=2195, time_s=.25, prompt=RECOVERY_PROMPT_V5, reason="obstruction")
        code, meta = author(request, view)
        proposal = dict(event="proposal", step=step, **request, code=code, author_meta=meta)
        proposals.append(proposal)
        events.append(proposal)
        audit()
        if turn == 0:
            assert not ledger.exists() and meta["author_mode"] == "rule"
    assert len(attempts) == 3 and {r["turn"] for r in attempts} == {1}
    plan["stage"] = "5-validation"
    with pytest.raises(ValueError):
        audit()
    plan["stage"] = "5-recovery"
    proposals[0]["code"] = "unsupported()"
    with pytest.raises(ValueError, match="opening"):
        audit()
