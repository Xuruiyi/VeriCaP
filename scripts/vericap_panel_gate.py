"""Static allocation and terminal decisions for the post-R14 initial panel."""
from __future__ import annotations

from collections import Counter
from itertools import combinations

from vericap_platform_design import parameters
from vericap_program_pilot import ORIGINAL_40_CASES
from vericap_r12_design import (
    PLATFORM_BLOCKS,
    SINGLES,
    _validate_platform_coords,
    interleave_blocks,
)

from cap_harness.vericap.programs.expansion import (
    MODEL_SLOTS,
    ORIGINAL_LAYOUTS,
    QUALIFICATION,
    QUALIFICATION_TOTAL,
    REPEATS,
    TOTAL,
)

AXES = tuple(SINGLES)
LIMITS = {"Original": (38, 40), "Single": (36, 40), "Combination": (18, 20)}


def validate_allocation(items, platforms, planned_order):
    if len(items) != 100 or len({r["key"] for r in items}) != 100:
        raise ValueError("initial model denominator")
    original, single, combo = ([r for r in items if r["group"] == s] for s in LIMITS)
    expected = Counter(ORIGINAL_40_CASES)
    if (Counter(r["template"] for r in original) != expected
            or Counter(r["template"] for r in single) != expected):
        raise ValueError("template coverage")
    if (any(r["axes"] or r["rule_control"] for r in original)
            or Counter(tuple(r["axes"]) for r in single) != Counter({(a,): 8 for a in AXES})
            or any(bool(r["rule_control"]) != (r["axes"][0] in {"Semantic", "Task"}) for r in single)):
        raise ValueError("incorrect single axis assignment")
    if (Counter(frozenset(r["axes"]) for r in combo) != Counter({frozenset(c): 2 for c in combinations(AXES, 2)})
            or len({(frozenset(r["axes"]), r["template"]) for r in combo}) != 20
            or sum(bool(r["rule_control"]) for r in combo) != 4):
        raise ValueError("combination assignment or pairing")
    if any(type(r["block"]) is not int or not 0 <= r["block"] < 4 for r in items):
        raise ValueError("wrong block")
    for block in range(4):
        rows = [r for r in items if r["block"] == block]
        if (Counter(r["group"] for r in rows) != {"Original": 10, "Single": 10, "Combination": 5}
                or sum(bool(r["rule_control"]) for r in rows) != 5
                or Counter(r["axes"][0] for r in rows if r["group"] == "Single") != dict.fromkeys(AXES, 2)):
            raise ValueError("unbalanced block")
    _validate_platform_coords(platforms)
    names = [name for block in PLATFORM_BLOCKS for name in block]
    if Counter(name for cfg in platforms.values() for name in cfg["cases"]) != Counter(names):
        raise ValueError("platform membership")
    for name in names:
        parameters(platforms, name)
    if len({*[r["seed"] for r in items], *[p["seed"] for p in platforms["mobile"]["poses"]]}) != 102:
        raise ValueError("repeated development input")
    order = interleave_blocks(items, PLATFORM_BLOCKS)
    if order != planned_order or len({s["key"] for s in order}) != 130:
        raise ValueError("changed or ambiguous order")


def diagnostic_decision(plan, records, pairs):
    """Report the separate 50+10 validation, without authorizing a later stage."""
    if (plan["stage"] != "5-validation" or len(plan["rows"]) != 60 or len(records) > 60
            or len({row["case"] for row in plan["rows"]}) != 60):
        raise ValueError("wrong diagnostic denominator")
    lines = dict(Original=(19, 20), Single=(18, 20), Combination=(9, 10))
    tallies = {key: dict(minimum=line, registered=size, wins=0, completed=0)
               for key, (line, size) in lines.items()}
    rows = plan["rows"]
    models = [row for row in rows if row["arm"] == "model"]
    if Counter(r["condition"] for r in models) != {k: count for k, (_, count) in lines.items()}:
        raise ValueError("wrong diagnostic proportions")
    expected = []
    alerts, seen, misses = [], set(), []
    for i, (row, record) in enumerate(zip(rows, records)):
        if (record["kind"] != "libero" or record["snapshot_sha256"] != plan["snapshot_sha256"]
                or type(record["strict"]) is not bool or record["initial"] != row["expected_initial"]
                or any(row[key] != record[key] for key in ("case", "arm", "axes", "condition"))):
            raise ValueError("diagnostic registration mismatch")
        attempts = record["attempts"]
        if row["arm"] == "model":
            group = tallies[row["condition"]]
            group["completed"] += 1
            group["wins"] += int(record["strict"])
            if not record["strict"]:
                misses.append(dict(case=row["case"], group=row["condition"], template=row["template"],
                                   axes=row["axes"], program=record["program"]))
            if not 1 <= len(attempts) <= 3:
                alerts.append(row["case"])
        elif (row["arm"] != "rule" or not i or rows[i-1]["arm"] != "model"
              or row["paired_with"] != rows[i-1]["case"] or attempts
              or record["initial"] != records[i-1]["initial"]):
            raise ValueError("unmatched diagnostic comparison")
        else:
            left, right = records[i-1], record
            result = ("unknown" if left["alerts"] or right["alerts"] else
                      ("both" if right["strict"] else "model") if left["strict"] else
                      "rule" if right["strict"] else "neither")
            expected.append((row["paired_with"], result))
        if record["alerts"]:
            alerts.append(row["case"])
        if len(set(attempts)) != len(attempts) or seen.intersection(attempts):
            raise ValueError("duplicate diagnostic request")
        seen.update(attempts)
    if expected != [(pair["case"], pair["outcome"]) for pair in pairs]:
        raise ValueError("diagnostic comparison receipt mismatch")
    for group in tallies.values():
        group["line_met"] = group["wins"] >= group["minimum"] if group["completed"] == group["registered"] else None
    outcomes = Counter(outcome for _, outcome in expected)
    complete = len(records) == 60
    return dict(registered=60, completed=len(records), remaining=60-len(records), groups=tallies,
                attempts=len(seen), model_misses=misses, alerts=sorted(set(alerts)), pairs=pairs,
                diagnostic_lines_met=all(group["line_met"] for group in tallies.values()) if complete else None,
                net_model_gain=(outcomes["model"]-outcomes["rule"])/10 if len(expected) == 10 else None,
                evidence_complete=complete and not alerts and not outcomes["unknown"] and len(expected) == 10,
                requires_independent_review=True)


def development_gate(report, *, qualification):
    """Recompute the original-task band only after all non-waivable checks."""
    total = QUALIFICATION_TOTAL if qualification else 130
    if report["registered"] != total or report["completed"] != total:
        return "INCOMPLETE"
    if report["alerts"]:
        return "BLOCKED"
    if qualification:
        if report["outstanding"]:
            return "INCOMPLETE"
        groups, field, targets = report["groups"], "wins", QUALIFICATION
    else:
        if (report["in_flight"] is not None or report["unstarted"] or report["unresolved"]
                or report["verified_pairs"] != 20 or report["platform_passed"] != 10):
            return "BLOCKED"
        groups, field = report["strata"], "strict"
        targets = {name: (n, line) for name, (line, n) in LIMITS.items()}
        singles = report["single_axes"]
        if set(singles) != set(AXES) or any(
            s["completed"] != 8 or s["registered"] != 8 or s["strict"] not in (7, 8)
            for s in singles.values()
        ) or sum(s["strict"] for s in singles.values()) != groups["Single"]["strict"]:
            return "REJECT"
    if set(groups) != set(targets):
        return "BLOCKED"
    for name, (size, minimum) in targets.items():
        stats = groups[name]
        wins = stats.get(field, 0)
        if (stats["registered"] != size or stats.get("completed", 0) != size
                or type(wins) is not int or not 0 <= wins <= size):
            return "BLOCKED"
        if name != "Original" and wins < minimum:
            return "REJECT"
    wins = groups["Original"].get(field, 0)
    size, direct = targets["Original"]
    if 10 * wins < 9 * size:
        return "REJECT"
    return "PASS" if wins >= direct else "REVIEW_REQUIRED"


def initial_stop(records):
    """Return a proof of impossibility from settled initial slots only."""
    misses = Counter()
    for r in records:
        if r["alerts"]:
            return None  # Hard alerts require separate attribution.
        if r["kind"] == "platform":
            misses["Platform"] += r["passed"] is False
        elif r["arm"] == "model" and r["strict"] is False:
            misses[r["condition"]] += 1
            if r["condition"] == "Single":
                misses[r["axes"][0]] += 1
    # Original 36–37 is still reviewable.
    bounds = {"Original": (36, 40), "Single": LIMITS["Single"], "Combination": LIMITS["Combination"],
              **dict.fromkeys(AXES, (7, 8)), "Platform": (10, 10)}
    for group, (minimum, size) in bounds.items():
        ceiling = size - misses[group]
        if ceiling < minimum:
            return dict(group=group, misses=misses[group], ceiling=ceiling, minimum=minimum)
    return None


def decide(lock, records, pairs, *, in_flight=None, unresolved=()):
    """Only a complete ordered panel can pass, including when stopped early."""
    order = lock["execution_order"]
    if len(order) != 130 or len(records) > len(order):
        raise ValueError("wrong denominator")
    if in_flight is not None and (len(records) == len(order) or order[len(records)]["key"] != in_flight):
        raise ValueError("unregistered in-flight opportunity")
    alerts = []
    models, platforms, expected_pairs, requests = [], [], [], []
    origin = {r["key"]: r for r in lock["rows"]}
    seen = {}
    for entry, record in zip(order, records):
        key = entry["key"]
        if (record["case"] != key or key in seen or record["snapshot_sha256"] != lock["snapshot"]
                or record["kind"] != entry["kind"]):
            raise ValueError("wrong receipt order, version or kind")
        seen[key] = record
        if record["alerts"]:
            alerts.append(key)
        if record["kind"] == "platform":
            platforms.append(record)
            if record["passed"] is not True:
                alerts.append(key)
            continue
        if record["arm"] != entry["arm"] or type(record["strict"]) is not bool:
            raise ValueError("arm or strict result mismatch")
        if record["arm"] == "model":
            item = origin[key]
            if item["group"] != record["condition"] or item["axes"] != record["axes"]:
                raise ValueError("changed stratum")
            if not 1 <= len(record["attempts"]) <= 3:
                alerts.append(key)
            models.append(record)
        else:
            parent = entry["paired_with"]
            if record["attempts"] or seen[parent]["initial"] != record["initial"]:
                raise ValueError("unpaired rule result")
            expected_pairs.append(parent)
        requests.extend(record["attempts"])
    if len(set(requests)) != len(requests) or len(requests) > 300:
        raise ValueError("duplicate requests or budget exceeded")
    if [p["case"] for p in pairs] != expected_pairs:
        raise ValueError("missing pair comparison")
    complete_pairs = sum(p["outcome"] in {"both", "neither", "model", "rule"} for p in pairs)

    def tally(records, line, size):
        wins = sum(r["strict"] for r in records)
        return dict(completed=len(records), strict=wins, registered=size,
                    passes=len(records) == size and wins >= line)

    strata = {k: tally([r for r in models if r["condition"] == k], *v) for k, v in LIMITS.items()}
    axes = {a: tally([r for r in models if r["axes"] == [a]], 7, 8) for a in AXES}
    completed = len(records)
    report = dict(registered=130, completed=completed, in_flight=in_flight,
                unstarted=130-completed-int(in_flight is not None), strata=strata, single_axes=axes,
                verified_pairs=complete_pairs, platform_passed=sum(p["passed"] is True for p in platforms),
                requests=len(requests), alerts=sorted(set(alerts)), unresolved=list(unresolved),
                snapshot=lock["snapshot"])
    status = development_gate(report, qualification=False)
    return dict(report, gate_status=status, passed=status == "PASS")


def confirm_development_gate(lock, decisions, receipt, receipt_sha256):
    """A signed successor review may confirm a gray band, never override another failure."""
    if lock.get("development_route") == "operator-iteration-v1":
        sizes = (1550, 1750)
        if lock.get("schedule"):
            from vericap_formal_roster import MIXED_COMPLETE, MIXED_FIRST, SCHEDULE
            sizes = sum(MIXED_FIRST.values()), sum(MIXED_COMPLETE.values())
            if (lock["schedule"] != SCHEDULE or receipt.get("schedule") != SCHEDULE
                    or (lock["budget"]["model_slots"], lock["budget"]["complete_slots"]) != sizes
                    or any(d.get("schedule") != SCHEDULE or d.get("roster_sha256") != lock["roster_sha256"]
                           for d in decisions.values())):
                raise ValueError("different mixed initial-state schedule")
        fields = ("development_route", "stage", "candidate", "snapshot", "first_order", "iteration_sha256")
        if (lock["stage"] != "7-formal" or not receipt_sha256
                or receipt_sha256 != lock.get("operator_instruction_sha256")
                or any(not lock.get(k) or lock[k] != receipt.get(k) for k in fields)
                or (receipt.get("first"), receipt.get("complete")) != sizes
                or not receipt.get("operator_instruction") or not receipt.get("prior_terminal_sha256")
                or receipt.get("skip_success") is not True or receipt.get("per_execution_limit") != 3
                or {"accepted_initial", "accepted_qualification_sha256"} & lock.keys()
                or set(decisions) != {"main", "independent", "audit"}
                or any(d.get("operator_instruction_sha256") != receipt_sha256
                       or d.get("iteration_sha256") != lock["iteration_sha256"]
                       or d.get("development_route") != lock["development_route"] for d in decisions.values())):
            raise ValueError("unconfirmed versioned formal instruction")
        return
    if lock.get("development_route") == "operator-direct-v1":
        # A separately reviewed instruction cancels this candidate's initial
        # run. It cannot serve as a passing initial or qualification receipt.
        if (lock["stage"] != "7-formal" or {"accepted_initial", "accepted_qualification_sha256"} & lock.keys()
                or not receipt_sha256 or receipt_sha256 != lock.get("operator_instruction_sha256")
                or receipt.get("development_route") != "operator-direct-v1"
                or receipt.get("stage") != lock["stage"] or receipt.get("snapshot") != lock["snapshot"]
                or receipt.get("candidate") != lock.get("candidate") or not receipt.get("operator_instruction")
                or receipt.get("initial_status") != "CANCELLED_BY_OPERATOR" or receipt.get("initial_terminal") != 0
                or receipt.get("first_order") != lock["first_order"]
                or (receipt.get("first"), receipt.get("complete")) != (1550, 1750)
                or set(decisions) != {"main", "independent", "audit"}
                or any(d.get("operator_instruction_sha256") != receipt_sha256
                       or d.get("development_route") != "operator-direct-v1" for d in decisions.values())):
            raise ValueError("unconfirmed direct formal instruction")
        return
    direct_initial = lock["stage"] == "7-formal" and lock.get("development_route") == "initial-130-v1"
    qualification = lock["stage"] == "7-formal" and not direct_initial
    if not (qualification or direct_initial) and lock["stage"] != "5C-development-only":
        raise ValueError("wrong successor stage")
    if direct_initial and ("accepted_qualification_sha256" in lock or not lock.get("accepted_initial")):
        raise ValueError("ambiguous or missing initial evidence")
    expected = (lock["accepted_qualification_sha256"] if qualification
                else lock["accepted_initial"]["receipt_sha256"])
    if not expected or expected != receipt_sha256 or receipt["snapshot"] != lock["snapshot"]:
        raise ValueError("different development receipt or candidate")
    status = development_gate(receipt, qualification=qualification)
    direct = receipt["numeric_and_integrity_passed" if qualification else "passed"]
    if (status not in ("PASS", "REVIEW_REQUIRED") or receipt["gate_status"] != status
            or direct is not (status == "PASS")):
        raise ValueError("development gate not satisfied")
    if status == "REVIEW_REQUIRED" or (qualification and (
            receipt["mandatory_review"] or receipt["repeated_single_failures"])):
        for decision in decisions.values():
            review = decision.get("development_confirmation", {})
            if (review.get("receipt_sha256") != expected or review.get("decision") != "CONFIRM"
                    or not isinstance(review.get("rationale"), str) or not review["rationale"].strip()):
                raise ValueError("missing explicit confirmation of reviewed evidence")


def check_reviews(lock, registration, decisions, *, receipt=None, receipt_sha256=None):
    """Verify three separate recorded opinions against one application, before consuming it."""
    import uuid

    if lock["stage"] not in {"5-initial", "5C-development-only", "6-qualification", "7-formal"}:
        raise ValueError("unknown release scope")
    required = {"main", "independent", "audit"}
    if set(decisions) != required:
        raise ValueError("incomplete review panel")
    sessions = set()
    for role, decision in decisions.items():
        session = decision["session"]
        if (str(uuid.UUID(session)) != session or session in sessions or decision["role"] != role
                or decision["decision"] != "READY" or decision["blocking_issues"] != []
                or decision["stage"] != lock["stage"] or decision["registration_sha256"] != registration
                or decision["reviewer_model"] != "gpt-6.3-astra"
                or decision["reviewer_effort"] != ("xhigh" if role == "main" else "high")
                or any(decision[k] != lock[k] for k in (
                    "snapshot", "host_sha256", "actor", "channel", "exposure_sha256", "budget",
                    "ledger", "panel_dir", "operator_key_sha256", "evidence_sha256"
                ))):
            raise ValueError("review identity, evidence or scope mismatch")
        sessions.add(session)
    if sessions.intersection(lock["excluded_review_sessions"]):
        raise ValueError("conflicting review and implementation roles")
    if lock["stage"] in ("5C-development-only", "7-formal"):
        if receipt is None:
            raise ValueError("missing prior development receipt")
        confirm_development_gate(lock, decisions, receipt, receipt_sha256)
    return sessions


def bind_development_schedule(planned, allocations, stage):
    """Join sealed IDs to an unseeded public design in its preregistered order."""
    if stage not in ("5C-development-only", "6-qualification"):
        raise ValueError("unsupported development allocation stage")
    expansion = stage == "5C-development-only"
    count = MODEL_SLOTS if expansion else QUALIFICATION_TOTAL
    if len(planned) != (TOTAL if expansion else QUALIFICATION_TOTAL) or len(allocations) != count:
        raise ValueError("unexpected allocation denominator")
    allocated = []
    keys = set()
    seeds = set()
    paired = False
    previous = None
    for row in planned:
        if row["arm"] == "rule":
            if (not paired or previous is None or row["slot"] != previous["slot"] + "_rule"
                    or dict(row, slot=previous["slot"], arm="model") != previous):
                raise ValueError("unbound expansion pair")
            paired = False
            continue
        if paired or len(allocated) >= count or row["arm"] != "model" or row["allocation"] != "pending" or "seed" in row:
            raise ValueError("invalid unseeded design")
        assignment = allocations[len(allocated)]
        key, seed = assignment["key"], assignment["seed"]
        if (key in keys or type(seed) is not int or not 0 < seed < 2**32 or seed in seeds
                or assignment["design_slot"] != row["slot"]):
            raise ValueError("duplicate or changed allocation")
        keys.add(key)
        seeds.add(seed)
        axes = row["axes"]
        group = ("Original", "Single", "Combination")[len(axes)]
        if (row["group"] != (axes[0] if len(axes) == 1 else group)
                or (len(axes) == 2 and stage != "5C-development-only")):
            raise ValueError("wrong intervention or stage")
        paired = len(axes) == 2
        previous = row
        allocated.append(dict(
            **{k: row[k] for k in ("index", "template", "suite", "task_id", "axes", "level", "transform")},
            **({"repeat_of":row["repeat_of"]} if "repeat_of" in row else {}),
            design_slot=row["slot"], key=key, seed=seed, group=group, block=row["batch"]-1,
            model="v5-astra", rule_control="v5" if paired else None,
        ))
    if paired or len(allocated) != count:
        raise ValueError("missing model or comparison")
    return allocated


def validate_qualification(items):
    if len(items) != QUALIFICATION_TOTAL:
        raise ValueError("incorrect qualification denominator")
    expected = {(): ORIGINAL_LAYOUTS, **{(axis,): REPEATS for axis in AXES}}
    sources = set()
    for i, template in enumerate(ORIGINAL_40_CASES):
        selected = [r for r in items if r["template"] == template]
        if (any(r.get("rule_control") is not None or r.get("arm", "model") != "model"
                or type(r["level"]) is not int or r["level"] not in (1, 2)
                or (not r["axes"] and "repeat_of" in r) for r in selected)
                or Counter(tuple(r["axes"]) for r in selected) != expected
                or Counter(r["level"] for r in selected if not r["axes"])
                != Counter(1 + (i + wave) % 2 for wave in range(ORIGINAL_LAYOUTS))):
            raise ValueError("incomplete or unbalanced qualification design")
        for axis in AXES:
            doses = {(r["level"], r.get("repeat_of")) for r in selected if r["axes"] == [axis]}
            if len(doses) != 1:
                raise ValueError("qualification requires one bound 5C dose per template and axis")
            _, ref = doses.pop()
            if not isinstance(ref, str) or not ref or ref in sources:
                raise ValueError("missing or shared 5C treatment source")
            sources.add(ref)


def qualification_decision(records, plan, *, failed_sources=()):
    """Keep the predeclared qualification denominator even on an interrupted candidate."""
    validate_qualification(plan["rows"])
    if len(records) > QUALIFICATION_TOTAL:
        raise ValueError("too many receipts")
    groups = {name: Counter() for name in ("Original", *AXES)}
    templates = {name: Counter() for name in ORIGINAL_40_CASES}
    alerts = []
    repeated = []
    seen = set()
    for receipt, row in zip(records, plan["rows"]):
        if (receipt["case"] != row["case"] or receipt["case"] in seen or receipt["arm"] != "model"
                or receipt["axes"] != row["axes"] or type(receipt["strict"]) is not bool
                or receipt["snapshot_sha256"] != plan["snapshot_sha256"]):
            raise ValueError("unmatched qualification result")
        seen.add(receipt["case"])
        name = row["axes"][0] if row["axes"] else "Original"
        groups[name]["completed"] += 1
        groups[name]["wins"] += int(receipt["strict"])
        if name == "Original":
            templates[row["template"]]["completed"] += 1
            templates[row["template"]]["wins"] += int(receipt["strict"])
        elif not receipt["strict"] and row["repeat_of"] in failed_sources:
            repeated.append(row["repeat_of"])
        if receipt["alerts"]:
            alerts.append(receipt["case"])
    review = [t for t, s in templates.items() if s["completed"] == ORIGINAL_LAYOUTS
              and 10 * s["wins"] < 9 * ORIGINAL_LAYOUTS]
    for name, counts in groups.items():
        counts["registered"], counts["minimum"] = QUALIFICATION[name]
    report = dict(registered=QUALIFICATION_TOTAL, completed=len(records), outstanding=QUALIFICATION_TOTAL-len(records),
                  groups=groups, original_by_template=templates, mandatory_review=review,
                  repeated_single_failures=repeated, alerts=alerts, snapshot=plan["snapshot_sha256"])
    status = development_gate(report, qualification=True)
    return dict(report, gate_status=status, numeric_and_integrity_passed=status == "PASS")
