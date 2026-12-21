from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np
import pytest
from vericap_author_quota import check_window
from vericap_codex_author import CodexAuthor
import vericap_stage5_preflight as pre

from cap_harness.vericap.libero40.vision import Frame
from cap_harness.vericap.programs.author_backend import AuthorAttemptError
from cap_harness.vericap.programs.semantics import rule_baseline_v5, verify_program
from cap_harness.vericap.programs.solver_v5 import solve_v5


@pytest.mark.parametrize(
    ("text", "program"),
    [
        ("put the bowl on plate #2", 'place("bowl","plate")'),
        ("put the bowl on plate number two", 'place("bowl","plate")'),
        ("put the bowl on plate 2", 'place("bowl","plate")'),
        ("put the bowl on the first plate", 'place("bowl","plate")'),
        ("put two bowls next to the plate on the stove", 'place("bowl@next_to(plate)","stove")'),
        (
            "pick up both bowls next to the plate and place them on the stove",
            'place("bowl@next_to(plate)","stove")',
        ),
        (
            "put the milk in the basket without moving the bowl next to the plate",
            'place("milk","basket")',
        ),
        *[
            ("put the bowl on the plate", f'protect("{role}")\nplace("bowl","plate")')
            for role in ("bowl#1", "bowl#2", "bowl@next_to(plate)", "bowl[leftmost]")
        ],
    ],
)
def test_no_implicit_selector_before_control(text, program):
    def reject(*a, **k):
        pytest.fail("control attempted")

    frame = Frame(np.zeros((10, 10, 3), np.uint8), np.ones((10, 10, 3)), np.ones((10, 10)))
    bot = SimpleNamespace(
        steps=0,
        limit=2200,
        observe=lambda *_: frame,
        p=np.zeros(3),
        R=np.eye(3),
        event=lambda *_a, **_k: None,
        open=reject,
        step=reject,
        hold=reject,
        move=reject,
        close=reject,
    )
    assert not solve_v5(bot, text, lambda *_: program)
    assert not verify_program(program, text, is_recovery=True).ok_to_execute


def test_spatial_plural_preserved_but_requires_distinct_binding():
    text = "put two bowls next to the plate on the stove"
    verified = verify_program(rule_baseline_v5(text), text)
    assert [g.subject.instance_slot for g in verified.obligation.goals] == [1, 2]
    assert all(g.subject.spatial_ref.spec == "next_to(plate)" for g in verified.obligation.goals)
    assert verified.coverage_ok and not verified.ok_to_execute
    valid = "put both moka pots on the stove"
    assert verify_program(rule_baseline_v5(valid), valid).ok_to_execute


@pytest.mark.parametrize(
    ("text", "missing", "receiver"),
    [
        ("put the wine bottle on the rack", "wine_rack_1", "wine_rack_1"),
        ("put the bowl on the stove", "flat_stove_1", "flat_stove_1"),
        ("push the plate in front of the stove", "flat_stove_1", "table"),
        ("put the bowl on the ramekin on the plate", "glazed_rim_porcelain_ramekin_1", "plate_1"),
        ("put the book in the caddy", "desk_caddy_1", "desk_caddy_1"),
        ("put the bowl on the cabinet", "wooden_cabinet_1", "wooden_cabinet_1"),
    ],
)
def test_reference_disappearance(monkeypatch, text, missing, receiver):
    names = [s + "_main" for s in (missing, "plate_1", "wine_bottle_1", "object_1")]
    env = SimpleNamespace(sim=SimpleNamespace(model=SimpleNamespace(body_names=names)))
    decl = dict(
        roles=dict(receiver=receiver),
        support=[dict(item="object_1", body=receiver)],
        released=["object_1"],
    )

    def visibility(env, ep, declaration, camera):
        return [dict(instance=n, pixels=0 if n == missing else 10) for n in declaration["released"]]

    monkeypatch.setattr(pre, "initial_visibility", visibility)
    rec = pre.panel_references(env, {"object_1": [0, 0, 0]}, text, decl, [], None, None)
    assert missing in rec["required"] and "table" not in rec["required"]
    assert not rec["valid"]


def test_quota_rechecked_on_revision_before_booking(monkeypatch, tmp_path):
    import vericap_codex_author as author

    now = datetime.now(timezone.utc)

    def check():
        return check_window(
            dict(
                rate_limits={"x": dict(window_minutes=10080, remaining_percent=1)},
                event_timestamp=now.isoformat(),
            ),
            now,
        )

    monkeypatch.setattr(author, "JOURNAL", tmp_path)
    monkeypatch.setattr(author, "sandbox", lambda *_: ([], None))
    monkeypatch.setattr(author, "check_login", lambda *_: None)
    monkeypatch.setattr(author, "_submit", lambda *_: pytest.fail("unexpected online transport"))
    client = CodexAuthor(before_submission=check)
    client.sent = 1
    with pytest.raises(AuthorAttemptError, match="paused"):
        client.generate({"turn": 1}, np.zeros((5, 5, 3), np.uint8))
    assert client.sent == 1 and not client.ledger.exists()
