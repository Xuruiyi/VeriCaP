"""Window and subscription bindings with local fixtures only."""

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from vericap_expansion import run_window
from vericap_expansion_drill import Substitute, synthetic_plan, synthetic_receipt
import vericap_subscription_expansion as live


def records(rows):
    ledger = {}
    for row in rows:
        receipt = synthetic_receipt(row)
        for n, aid in enumerate(receipt.request_ids):
            owner = row["slot"] + "/0000"
            ledger[owner, n] = [dict(phase=p, attempt_id=aid, opportunity=owner, turn=n, registration="source")
                                for p in ("queued", "started", "finished")]
    return ledger


@pytest.fixture
def charges():
    order = synthetic_plan()
    rows = order["rows"][:2]
    return order, [synthetic_receipt(row) for row in rows], records(rows)


def test_ledger_requires_exact_slots_turns_and_pending_owner(charges):
    order, history, ledger = charges
    live.verify_charges(order, history, None, ledger, "source")
    live.verify_charges(order, history[:1], "1", ledger, "source")
    with pytest.raises(ValueError):
        live.verify_charges(order, history[:1], None, ledger, "source")
    with pytest.raises(ValueError):
        live.verify_charges(order, history[:1], "2", ledger, "source")
    with pytest.raises(ValueError):
        live.verify_charges(order, history, None, ledger, "other")
    ledger["1/0000", 2].pop()
    live.verify_charges(order, history[:1], "1", ledger, "source")
    with pytest.raises(ValueError):
        live.verify_charges(order, history, None, ledger, "source")


@pytest.mark.parametrize("change", ["slot", "turn", "bool", "receipt", "arm", "suffix"])
def test_same_ids_cannot_hide_other_slot(charges, change):
    order, history, ledger = charges
    seq = ledger["0/0000", 0]
    if change == "slot":
        for item in seq:
            item["opportunity"] = "1/0000"
    elif change == "turn":
        seq[2]["turn"] = 1
    elif change == "bool":
        seq[0]["turn"] = False
    elif change == "receipt":
        seq[-1]["attempt_id"] = ledger["1/0000", 0][-1]["attempt_id"]
    elif change == "arm":
        history[0] = replace(history[0], arm="rule")
    else:
        ledger["1/0000", 3] = seq
    with pytest.raises(ValueError):
        live.verify_charges(order, history, None, ledger, "source")


def test_signed_prefix_binds_ledger_previous_releases_and_pending_reasons(charges):
    _, _, ledger = charges
    releases = [("previous", "resources")]
    binding = live.resume_binding("actual", 2, ledger, releases)
    prior = dict(prefix="previous", reason="resources")
    new = dict(prefix="actual", reason="systematic/same")
    grant = dict(reviewed_prefix=binding, clearances=[prior, new])
    pending = ["systematic/same"]
    assert live.verify_clearances(grant, binding, releases, pending) == {("actual", pending[0])}
    for items in ([prior], [new], [], [prior, new, new], [prior, dict(new, prefix="other")]):
        with pytest.raises(ValueError, match="clearance"):
            live.verify_clearances(dict(grant, clearances=items), binding, releases, pending)
    ledger["0/0000", 0][-1]["changed"] = True
    for wrong in (live.resume_binding("actual", 2, ledger, releases),
                  dict(binding, prefix="other"), dict(binding, completed=2.0), dict(binding, in_flight="1")):
        with pytest.raises(ValueError, match="prefix"):
            live.verify_clearances(grant, wrong, releases, pending)


def test_window_consumption_happens_after_full_read_and_before_new_slot(tmp_path):
    host = Substitute()
    plan, journal = synthetic_plan(), tmp_path / "5c.jsonl"
    calls = []

    def begin(history, prefix, releases, pause):
        calls.append((len(history), prefix, releases, pause))
        return set()

    host.begin_window = begin
    result = run_window(plan, journal, host=host)
    assert result["completed"] == 20 and len(calls) == 1
    assert run_window(plan, journal, host=host, replay_only=True) == result
    assert len(calls) == 1
    host.receipts["0"] = replace(host.receipts["0"], passed=False)
    with pytest.raises(ValueError):
        run_window(plan, journal, host=host)
    assert len(calls) == 1


def test_new_nonce_never_consumed_when_prefix_changed_or_inspecting(monkeypatch):
    order, issued = synthetic_plan(), []
    binding = live.resume_binding("current", 0, {}, [])
    grant = {"reviewed_prefix": deepcopy(binding)}
    host = object.__new__(live.ExpansionHost)
    host.panel = SimpleNamespace(grant=None, auth={})
    host.charges, host.lane, host.order = {}, 1, order

    def approve(*, run):
        issued.append(run)
        host.panel.grant = grant

    host.panel.authorize = approve
    monkeypatch.setattr(live.legacy, "verify_external_authorization", lambda **kwargs: grant)
    with pytest.raises(ValueError):
        host.begin_window((), "stale", (), ())
    assert not issued
    host.begin_window((), "current", (), ())
    assert issued == [True]
    host.checkpoint = binding
    host.begin_window((), "current", (), ())
    with pytest.raises(ValueError):
        host.begin_window((), "another", (), ())
    assert issued == [True]


def test_historical_clearance_reconstructed_from_journal(tmp_path):
    journal = Path(tmp_path) / "5c.jsonl"
    host, plan = Substitute(), synthetic_plan()
    host.service_ready = lambda: False
    stopped = run_window(plan, journal, host=host)
    host.approved = {(stopped["prefix"], "resources")}
    host.service_ready = lambda: True
    run_window(plan, journal, host=host)
    captured = []

    def begin(history, prefix, releases, pause):
        captured.extend(releases)
        return set()

    host.begin_window = begin
    run_window(plan, journal, host=host)
    assert captured == [(stopped["prefix"], "resources")]


def test_actual_window_adapter_on_typed_files_and_separate_ledger(tmp_path, monkeypatch):
    """Use real journalling and ledger recovery, stub only the physical and issuing authorities."""
    plan = synthetic_plan()
    native = [dict(case=r["slot"], expected_initial=r["layout"]) for r in plan["rows"]]
    panels = dict(stage=live.STAGE, rows=native)
    expected, deliveries, grants = {}, [], []
    panel = SimpleNamespace(panel=tmp_path, ledger=tmp_path / "subscription.jsonl", auth={},
                            registration="test-only", grant=None, lock={})
    monkeypatch.setattr(live, "schedule", lambda *_: plan)
    monkeypatch.setattr(live.legacy, "_terminal_libero",
                        lambda root, plan, row, expected_snap: expected[row["case"]])
    admissions = []
    panel.before_request = admissions.append
    panel.route = lambda *_: "read_only"

    def execute(plan_file, i, row, done, *, lane, offline):
        assert lane == 41 and not offline and i == len(deliveries)
        key = row["case"]
        deliveries.append(key)
        slot = tmp_path / key / "0000"
        slot.mkdir(parents=True)
        (slot / "row.json").write_text("{}")
        (slot / "events.jsonl").write_text("")
        reserve = dict(case=key, registration="test-only", ordinal=i, initial=row["expected_initial"])
        (tmp_path / f"{key}.reserved").write_text(json.dumps(reserve))
        attempt = f"test-{key}"
        with panel.ledger.open("a") as file:
            event = dict(opportunity=key + "/0000", registration="test-only", turn=0, attempt_id=attempt,
                         request_sha256=f"request-{key}", view_sha256=f"view-{key}")
            for phase in ("queued", "started", "finished"):
                event.update(phase=phase, status=phase)
                if phase == "finished":
                    event.update(status="succeeded", delivery_uncertain=False, isolation_violation=False,
                                 response_id=attempt, thread_id=attempt, turn_id=attempt,
                                 usage=dict(input_tokens=4, output_tokens=3), queue_s=1., latency_s=2.)
                file.write(json.dumps(event) + "\n")
        result = dict(case=key, initial=row["expected_initial"], arm="model", snapshot_sha256="drill-only",
                      strict=True, attempts=[attempt], alerts=[])
        expected[key] = result
        (tmp_path / f"{key}.terminal").write_text(json.dumps(result))

    panel.run_one = execute
    check = live.inspect_for_issuance(panel, panels)
    assert list(tmp_path.iterdir()) == []
    grant = {"reviewed_prefix": check["reviewed_prefix"]}
    monkeypatch.setattr(live.legacy, "verify_external_authorization", lambda **kw: grant)

    def consume(*, run):
        grants.append(run)
        panel.grant = grant

    panel.authorize = consume
    host = live.ExpansionHost(panel, panels, lane=41)
    report = run_window(plan, host.journal, host=host)
    assert grants == [True] and report["requests"] == 20 and report["known_tokens"] == 140
    panel.grant = None
    check = live.inspect_for_issuance(panel, panels)
    assert check["reviewed_prefix"]["prefix"] == report["prefix"]
    with pytest.raises(ValueError, match="different 5C prefix"):
        run_window(plan, host.journal, host=live.ExpansionHost(panel, panels, lane=41))
    assert grants == [True] and len(deliveries) == 20
    grant = {"reviewed_prefix": check["reviewed_prefix"]}
    second = run_window(plan, host.journal, host=live.ExpansionHost(panel, panels, lane=41))
    assert second["completed"] == 40 and grants == [True, True]
    assert admissions == ["new_slot"] * 40
    (tmp_path/"admitted.json").write_text("{}")
    report = live.windows(panel, panels, offline=True)
    assert report["registration_sha256"]=="test-only" and report["source_dir"]==str(tmp_path)
    assert report["admission_sha256"]==live.legacy._sha256_file(tmp_path/"admitted.json")
    assert all(report[k]==value for k,value in second.items())
    marker = tmp_path / "17.terminal"
    marker.write_text(json.dumps(dict(expected["17"], strict=1)))
    with pytest.raises(ValueError, match="divergent"):
        live.inspect_for_issuance(panel, panels)
    assert len(deliveries) == 40 and grants == [True, True]
