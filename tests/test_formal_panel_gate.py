"""Counting and identity tests; no executable plans or preflight inputs are allocated."""
from collections import Counter
from copy import deepcopy

import pytest
from vericap_panel_gate import AXES, decide, initial_stop, validate_allocation
from vericap_r12_design import PLATFORM_BLOCKS, interleave_blocks, prospective_r12, r12_bench


def fixture():
    rows, _ = prospective_r12()
    order = interleave_blocks(rows, PLATFORM_BLOCKS)
    config = r12_bench()
    validate_allocation(rows, config, order)
    lock = dict(rows=rows, execution_order=order, platforms=config, snapshot="test")
    items = {r["key"]: r for r in rows}
    results, pairs = [], []
    for i, entry in enumerate(order):
        case = entry["key"]
        record = dict(kind=entry["kind"], case=case, snapshot_sha256="test", alerts=[])
        if entry["kind"] == "platform":
            results.append(dict(record, passed=True))
            continue
        key = entry.get("paired_with", case)
        item = items[key]
        model = entry["arm"] == "model"
        if not model:
            pairs.append(dict(case=key, outcome="both"))
        results.append(dict(record, strict=True, initial=key, condition=item["group"], axes=item["axes"],
                            attempts=[f"req{i}_{j}" for j in range(3)] if model else [], arm=entry["arm"]))
    return lock, results, pairs


def diagnostic_fixture():
    from itertools import combinations

    groups = [("Original", [])]*20 + [("Single", [axis]) for axis in AXES for _ in range(4)]
    groups += [("Combination", list(pair)) for pair in combinations(AXES, 2)]
    rows, records, pairs = [], [], []
    for i, (group, axes) in enumerate(groups):
        key = f"sample_{i}"
        entry = dict(case=key, arm="model", condition=group, axes=axes)
        rows.append(dict(entry, template=f"template_{i}", expected_initial=key))
        records.append(dict(entry, initial=key, strict=True, program="ok", kind="libero",
                            snapshot_sha256="test", attempts=[f"req{i}"], alerts=[]))
        if axes in (["Semantic"], ["Task"]) or i in (40, 41):
            rule = dict(case=key+"_rule", arm="rule")
            rows.append(dict(rows[-1], paired_with=key, **rule))
            records.append(dict(records[-1], attempts=[], **rule))
            pairs.append(dict(case=key, outcome="both", first_difference=None))
    return dict(rows=rows, stage="5-validation", snapshot_sha256="test"), records, pairs


def test_fifty_plus_ten_is_reviewed_separately():
    from vericap_panel_gate import diagnostic_decision

    plan, records, pairs = diagnostic_fixture()
    assert len(pairs) == 10
    report = diagnostic_decision(plan, records[:-1], pairs)
    assert report["remaining"] == 1 and report["diagnostic_lines_met"] is None
    for item in records:
        if item["case"] in {"sample_0", "sample_20", "sample_21", "sample_40"}:
            item.update(strict=False, program="blocked")
    for pair in pairs:
        if pair["case"] == "sample_40":
            pair.update(outcome="rule", first_difference=6)
    report = diagnostic_decision(plan, records, pairs)
    assert report["diagnostic_lines_met"] and report["requires_independent_review"]
    assert report["net_model_gain"] == -.1 and report["attempts"] == 50
    assert len(report["model_misses"]) == 4
    records[1].update(strict=False, program="blocked")
    assert not diagnostic_decision(plan, records, pairs)["diagnostic_lines_met"]
    records[1]["alerts"] = ["service"]
    assert not diagnostic_decision(plan, records, pairs)["evidence_complete"]
    with pytest.raises(ValueError):
        diagnostic_decision(plan, records, pairs[:-1])
    records[1]["attempts"] = records[0]["attempts"]
    with pytest.raises(ValueError):
        diagnostic_decision(plan, records, pairs)


def test_complete_synthetic_membership_and_hard_limits():
    lock, results, pairs = fixture()
    whole = decide(lock, results, pairs)
    assert whole["passed"] and whole["requests"] == 300
    assert Counter(r["block"] for r in lock["execution_order"]) == {0:33,1:32,2:33,3:32}
    for group, allowed in (("Original", 2), ("Single", 4), ("Combination", 2)):
        test = deepcopy(results)
        selected = [r for r in test if r.get("condition") == group and r.get("arm") == "model"]
        if group == "Single":
            selected = [next(r for r in selected if r["axes"] == [axis]) for axis in AXES]
        for row in selected[:allowed]:
            row["strict"] = False
        assert decide(lock, test, pairs)["passed"]
        selected[allowed]["strict"] = False
        assert not decide(lock, test, pairs)["passed"]
    for row in [r for r in results if r.get("axes") == ["Object"]][:2]:
        row["strict"] = False
    assert not decide(lock, results, pairs)["passed"]


def test_stopped_prefix_retains_unstarted_and_pending():
    lock, results, pairs = fixture()
    report = decide(lock, results[:45], pairs[:5], in_flight=results[45]["case"])
    assert not report["passed"] and report["unstarted"] == 84 and report["completed"] == 45
    with pytest.raises(ValueError, match="in-flight"):
        decide(lock, results[:45], pairs[:5], in_flight=results[46]["case"])
    with pytest.raises(ValueError, match="order"):
        decide(lock, results[1:], pairs)
    assert not decide(lock, results, pairs, unresolved=("identity",))["passed"]


def test_initial_stop_uses_only_irrecoverable_valid_losses():
    _, records, _ = fixture()
    for r in records:
        if r.get("arm") == "rule":
            r["strict"] = False
    assert initial_stop(records) is None
    for group, limit in (("Original", 5), ("Combination", 3), ("Single", 5), ("Object", 2)):
        batch = deepcopy(records)
        eligible = [r for r in batch if r.get("arm") == "model" and
                    (r["condition"] == group or r["axes"] == [group])]
        if group == "Single":
            eligible = [next(r for r in eligible if r["axes"] == [a]) for a in AXES]
        for r in eligible[:limit]:
            assert initial_stop(batch) is None
            r["strict"] = False
        reason = initial_stop(batch)
        assert (reason["group"], reason["misses"]) == (group, limit)
        assert reason["ceiling"] == reason["minimum"] - 1
        eligible[limit - 1]["alerts"] = ["service"]
        assert initial_stop(batch) is None
    next(r for r in records if r["kind"] == "platform")["passed"] = False
    assert initial_stop(records)["group"] == "Platform"


@pytest.mark.parametrize("complete", [False, True])
def test_initial_supervisor_obeys_registered_stop_policy(monkeypatch, complete):
    from vericap_subscription_panel import Panel, legacy

    lock, records, pairs = fixture()
    if complete:
        lock["complete_registered"] = 130
    panel = object.__new__(Panel)
    panel.lock, panel.registration, panel.panel = lock, "registered", None
    lookup = {r["case"]: r for r in records}
    end = 0
    for r in records:
        if r.get("arm") == "model" and r["condition"] == "Original":
            r["strict"] = False
            end += 1
            if end == 5:
                break
    prefix = records[:records.index(r) + 1]
    calls = []

    def execute(key):
        calls.append(key)
        return lookup[key]

    panel.run_one = lambda plan, i, row, *a, **kw: execute(row["case"])
    panel.platform_case = lambda case, *a, **kw: execute(case)
    panel.reconcile = lambda done: {}
    monkeypatch.setattr(legacy, "_pairs", lambda folder, done: pairs[:sum(x["arm"] == "rule" for x in done)])
    report = panel._run(dict(stage="5-initial", rows=records), lane=None, offline=False)
    if complete:
        assert calls == [r["case"] for r in records]
        assert report["completed"] == 130 and not report["unstarted"]
        assert report["early_stop"] is None and report["gate_status"] == "REJECT"
        return
    assert report["early_stop"]["ceiling"] == 35 and report["gate_status"] == "INCOMPLETE"
    assert calls == [r["case"] for r in prefix] and report["unstarted"] == 130 - len(prefix)


@pytest.mark.parametrize("defect", ["unknown_pair", "failed_platform", "alert", "duplicate_attempt", "new_arm"])
def test_fail_closed_receipts(defect):
    lock, results, pairs = fixture()
    if defect == "duplicate_attempt":
        results[1]["attempts"] = results[0]["attempts"]
        with pytest.raises(ValueError, match="duplicate"):
            decide(lock, results, pairs)
        return
    if defect == "new_arm":
        results[1]["arm"] = "rule"
        with pytest.raises(ValueError, match="arm"):
            decide(lock, results, pairs)
        return
    if defect == "unknown_pair":
        pairs[0]["outcome"] = "unknown"
    if defect == "failed_platform":
        results[-1]["passed"] = False
    if defect == "alert":
        results[17]["alerts"].append("protection_loss")
    assert not decide(lock, results, pairs)["passed"]


def test_same_candidate_three_opinions_required():
    import uuid

    from vericap_panel_gate import check_reviews

    common = dict(stage="5-initial", snapshot="version", host_sha256="host", actor="actor",
                  channel="codex_subscription", exposure_sha256="exposure", budget={}, ledger="ledger",
                  panel_dir="panel", operator_key_sha256="key", evidence_sha256="receipts")
    lock = dict(common, excluded_review_sessions=[])
    opinions = {role: dict(common, role=role, session=str(uuid.uuid4()), decision="READY",
                           blocking_issues=[], registration_sha256="registered", reviewer_model="gpt-6.3-astra",
                           reviewer_effort="xhigh" if role == "main" else "high")
                for role in ("main", "independent", "audit")}
    assert len(check_reviews(lock, "registered", opinions)) == 3
    for role, effort in [("main", "persistent"), ("main", "high"), ("audit", "xhigh")]:
        changed = deepcopy(opinions)
        changed[role]["reviewer_effort"] = effort
        with pytest.raises(ValueError, match="review identity"):
            check_reviews(lock, "registered", changed)
    for field, value in (("actor","other"), ("stage","5C-development-only"), ("reviewer_effort","xhigh"),
                         ("decision","HOLD"), ("session",opinions["main"]["session"]),
                         ("blocking_issues",["incomplete"])):
        changed = deepcopy(opinions)
        changed["independent"][field] = value
        with pytest.raises(ValueError):
            check_reviews(lock, "registered", changed)
    with pytest.raises(ValueError):
        check_reviews(lock, "registered", dict(main=opinions["main"]))
    with pytest.raises(ValueError):
        check_reviews(dict(lock, excluded_review_sessions=[opinions["audit"]["session"]]), "registered", opinions)


def test_live_expansion_binding_has_no_rule_or_seed_substitution():
    from vericap_expansion_drill import synthetic_plan
    from vericap_subscription_expansion import schedule

    rows = synthetic_plan()["rows"]
    master = []
    native = []
    counter = 0
    for r in rows:
        if r["arm"] == "model":
            counter += 1
            key = f"m_{counter}"
            group = r["group"] if r["group"] in ("Original", "Combination") else "Single"
            master.append(dict(key=key, seed=counter, group=group, axes=r["axes"], template=r["task"],
                               block=r["batch"] - 1, rule_control="v5" if group == "Combination" else None))
        else:
            key = key + "_rule"
        native.append(dict(case=key, episode=dict(seed=counter), expected_initial=f"initial_{counter}",
                           condition=group, axes=r["axes"], template=r["task"], arm=r["arm"],
                           block=r["batch"]-1))
    accepted = dict(passed=True, completed=130, snapshot="synthetic", receipt_sha256="test")
    lock = dict(stage="5C-development-only", accepted_initial=accepted, snapshot="synthetic", rows=master)
    actual = schedule(lock, dict(rows=native))
    assert len(actual["rows"]) == 240 and len(master) == 220
    with pytest.raises(ValueError, match="admission"):
        schedule(dict(lock, accepted_initial=dict(accepted, completed=129)))
    with pytest.raises(ValueError, match="admission"):
        schedule(dict(lock, snapshot="different"))
    native[-1]["episode"]["seed"] += 1
    with pytest.raises(ValueError, match="admission"):
        schedule(lock, dict(rows=native))


def test_live_expansion_counted_requests_and_unknown_separation():
    from vericap_subscription_expansion import completion

    row = dict(slot="r1", task="t", group="Original", layout="x", arm="model")
    terminal = dict(case="r1", initial="x", snapshot_sha256="v", attempts=["a"], strict=False,
                    program="blocked", alerts=[], arm="model")
    attempts = [dict(attempt_id="a", usage=dict(input_tokens=15, output_tokens=3),
                     queue_s=1., latency_s=3.)]
    events = [dict(event="blocked", category="insufficient_evidence")]
    failure = completion(row, terminal, "v", attempts, events)
    assert failure.verified and failure.passed is False and failure.failure == "insufficient_evidence"
    assert failure.tokens == 18 and failure.request_ids == ("a",)
    missing = completion(row, dict(terminal, alerts=["technical"]), "v", attempts, events)
    assert not missing.verified and missing.passed is None
    with pytest.raises(ValueError, match="attribution"):
        completion(row, terminal, "v", [], events)


@pytest.mark.parametrize("wins,status", [(35, "REJECT"), (36, "REVIEW_REQUIRED"),
                                          (37, "REVIEW_REQUIRED"), (38, "PASS")])
def test_initial_review_never_overrides_evidence_or_other_strata(wins, status):
    lock, results, pairs = fixture()
    originals = [r for r in results if r.get("condition") == "Original"]
    for r in originals[:40-wins]:
        r["strict"] = False
    receipt = decide(lock, results, pairs)
    assert receipt["gate_status"] == status and receipt["passed"] == (status == "PASS")
    assert decide(lock, results[:-1], pairs)["gate_status"] == "INCOMPLETE"
    assert decide(lock, results, pairs, unresolved=["identity"])["gate_status"] == "BLOCKED"
    for alert in ("protection_loss", "false_accept"):
        originals[0]["alerts"] = [alert]
        assert decide(lock, results, pairs)["gate_status"] == "BLOCKED"
    originals[0]["alerts"] = []
    for row in [r for r in results if r.get("arm") == "model" and r["axes"] == ["Object"]][:2]:
        row["strict"] = False
    assert decide(lock, results, pairs)["gate_status"] == "REJECT"


def test_gray_admission_requires_three_explicit_receipt_bound_opinions():
    import uuid

    from vericap_panel_gate import check_reviews

    initial, results, pairs = fixture()
    for r in [r for r in results if r.get("condition") == "Original"][:3]:
        r["strict"] = False
    receipt = decide(initial, results, pairs)
    common = dict(stage="5C-development-only", snapshot="test", host_sha256="host", actor="actor",
                  channel="codex_subscription", exposure_sha256="exposure", budget={}, ledger="ledger",
                  panel_dir="panel", operator_key_sha256="key", evidence_sha256="receipts")
    lock = dict(common, excluded_review_sessions=[], accepted_initial=dict(receipt_sha256="initial"))
    opinions = {role: dict(common, role=role, session=str(uuid.uuid4()), decision="READY",
                           blocking_issues=[], registration_sha256="registered", reviewer_model="gpt-6.3-astra",
                           reviewer_effort="xhigh" if role == "main" else "high")
                for role in ("main", "independent", "audit")}

    def check(data):
        return check_reviews(lock, "registered", opinions, receipt=data, receipt_sha256="initial")

    with pytest.raises(ValueError, match="confirmation"):
        check(receipt)
    for d in opinions.values():
        d["development_confirmation"] = dict(decision="CONFIRM", receipt_sha256="initial",
                                            rationale="independently reviewed misses")
    assert len(check(receipt)) == 3
    assert not receipt["passed"] and receipt["strata"]["Original"]["strict"] == 37
    with pytest.raises(ValueError):
        check(dict(receipt, alerts=["protection_loss"]))
    with pytest.raises(ValueError):
        check(dict(receipt, passed=True, gate_status="PASS"))
    opinions["independent"]["development_confirmation"]["receipt_sha256"] = "other"
    with pytest.raises(ValueError):
        check(receipt)


def test_formal_route_accepts_only_complete_bound_initial():
    from vericap_panel_gate import confirm_development_gate

    initial, results, pairs = fixture()
    receipt = decide(initial, results, pairs)
    lock = dict(stage="7-formal", development_route="initial-130-v1", snapshot="test",
                accepted_initial=dict(receipt_sha256="initial"))
    confirm_development_gate(lock, {}, receipt, "initial")
    for defect in (dict(completed=129), dict(verified_pairs=19), dict(platform_passed=9),
                   dict(alerts=["protection_loss"])):
        with pytest.raises(ValueError):
            confirm_development_gate(lock, {}, dict(receipt, **defect), "initial")
    with pytest.raises(ValueError):
        confirm_development_gate(lock, {}, receipt, "other")
