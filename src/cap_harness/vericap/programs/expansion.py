"""Registration and serial checkpoints for development 5C only."""

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import hashlib
from itertools import combinations
import json
import math

from .author_settings import author_settings

AXES = ("Position", "Object", "Semantic", "Task", "Environment")
# (registered model slots, minimum wins). A mathematical stop counts only
# verified losses. Historical integer-quota R6 fixtures retain the old design.
TARGETS = {**dict.fromkeys(AXES, (40, 36)), "Combination": (20, 18)}
LIMITS = {k: size - minimum + 1 for k, (size, minimum) in TARGETS.items()}
LEGACY_TARGETS = {"Original": (80, 76), **dict.fromkeys(AXES, (80, 72)), "Combination": (40, 36)}
LEGACY_LIMITS = {k: size - minimum + 1 for k, (size, minimum) in LEGACY_TARGETS.items()}
MODEL_SLOTS = sum(n for n, _ in TARGETS.values())
RULE_SLOTS = TARGETS["Combination"][0]
TOTAL = MODEL_SLOTS + RULE_SLOTS
BATCH_SIZE = TOTAL // 4
QUALIFICATION = {"Original": (200, 190), **dict.fromkeys(AXES, (40, 36))}
ORIGINAL_LAYOUTS = 5
QUALIFICATION_TOTAL = sum(n for n, _ in QUALIFICATION.values())
TREATMENTS = MODEL_SLOTS - RULE_SLOTS
REPEATS = 1
ANOMALIES = {
    "protection_loss",
    "false_accept",
    "identity_mismatch",
    "scoring_anomaly",
    "model_service",
    "delivery_unknown",
    "isolation",
    "unauthorized",
}
PER_SLOT = 3
MAX_ATTEMPTS = MODEL_SLOTS * PER_SLOT


@dataclass(frozen=True)
class Completion:
    """Host-verified outcome, including all attempts charged to this slot."""

    slot: str
    version: str
    group: str
    task: str
    layout: str
    arm: str
    verified: bool
    passed: bool | None
    failure: str = ""
    alerts: tuple[str, ...] = ()
    requests: int = 0
    tokens: int | None = 0
    queue_s: float = 0.0
    request_s: float = 0.0
    request_ids: tuple[str, ...] = ()


def content_id(value):
    """Bind a journal or a review to exact JSON contents, including row order."""
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def extend_prefix(prefix, record):
    """Include the checked terminal evidence in the reviewed prefix."""
    return content_id([prefix, asdict(record)])


def _check_assignments(rows, previous_tasks):
    by_task = defaultdict(list)
    for row in rows:
        if {"planner", "channel", "author_settings", "max_attempts", "budget"}.intersection(row):
            raise ValueError("row overrides registered stage settings")
        by_task[row["task"]].append(row)
    if len(by_task) != 10 or previous_tasks.intersection(by_task):
        raise ValueError("requires ten disjoint templates per batch")
    previous_tasks.update(by_task)
    pairs = []
    for task_rows in by_task.values():
        expected = Counter({("model", k): 1 for k in AXES})
        if len(task_rows) == 7:
            expected["model", "Combination"] = expected["rule", "Combination"] = 1
        if Counter((r["arm"], r["group"]) for r in task_rows) != expected:
            raise ValueError("changed template assignment")
        combo = {}
        layouts = set()
        for row in task_rows:
            group, axes = row["group"], row.get("axes")
            if row["arm"] == "model":
                if row["layout"] in layouts:
                    raise ValueError("reused layout within template")
                layouts.add(row["layout"])
            if group == "Combination":
                if not isinstance(axes, list) or len(axes) != 2:
                    raise ValueError("missing combination axes")
                if row["arm"] == "model":
                    pairs.append(frozenset(axes))
                combo[row["arm"]] = {k: v for k, v in row.items() if k not in {"slot", "arm"}}
            elif axes != [group]:
                raise ValueError("changed single axis")
        if combo and combo["model"] != combo["rule"]:
            raise ValueError("unpaired combination conditions")
    if len(pairs) != 5 or len(set(pairs)) != 5:
        raise ValueError("requires five different axis pairs per batch")
    return pairs


def validate_plan(plan, *, legacy=False):
    """Check the complete schedule before any opportunity is consumed."""
    if (
        plan.get("stage") != "5C-development-only"
        or not plan.get("version")
        or plan.get("accepted_version") != plan["version"]
        or not plan.get("candidate")
        or plan.get("candidate") != plan.get("accepted_candidate")
        or plan.get("in_flight")
    ):
        raise ValueError("unverified development candidate or in-flight delivery")
    if legacy:
        if (
            plan.get("channel") != "codex_cli"
            or "planner" in plan
            or plan.get("author_settings") != author_settings("v5-codex")
        ):
            raise ValueError("invalid legacy author")
    else:
        if (
            plan.get("planner") != "v5-astra"
            or plan.get("channel") != "codex_subscription"
            or plan.get("author_settings") != author_settings("v5-astra", qualification=True)
        ):
            raise ValueError("unqualified expansion author")
        cap = plan.get("budget", {}).get("model_attempts_max")
        if any(
            type(n) is not int or n != MAX_ATTEMPTS for n in (cap, plan.get("max_attempts", cap))
        ):
            raise ValueError("invalid expansion budget")
    slots = plan["rows"]
    batch_size = 140 if legacy else BATCH_SIZE
    if len(slots) != 4 * batch_size or any(
        type(s["batch"]) is not int or s["batch"] != i // batch_size + 1 for i, s in enumerate(slots)
    ):
        raise ValueError(f"requires four registered batches of {batch_size}")
    if len({s["slot"] for s in slots}) != len(slots) or any(
        not isinstance(s.get(k), str) or not s[k].strip()
        for s in slots
        for k in ("slot", "task", "layout")
    ):
        raise ValueError("duplicate or incomplete slot identity")
    tasks = set()
    pair_counts = Counter()
    for offset in range(0, len(slots), batch_size):
        rows = slots[offset : offset + batch_size]
        if not legacy:
            pair_counts.update(_check_assignments(rows, tasks))
            continue
        # Archived R6 fixtures lack per-template axes and reuse template identifiers.
        expected = Counter({("model", k): 10 if k == "Combination" else 20 for k in LEGACY_LIMITS})
        expected["rule", "Combination"] = 10
        if Counter((s["arm"], s["group"]) for s in rows) != expected:
            raise ValueError("changed group sizes")
        pairs = Counter(
            (s["task"], s["layout"])
            for s in rows
            if s["arm"] == "model" and s["group"] == "Combination"
        )
        if pairs != Counter((s["task"], s["layout"]) for s in rows if s["arm"] == "rule"):
            raise ValueError("unpaired combinations")
    if not legacy and pair_counts != {frozenset(pair): 2 for pair in combinations(AXES, 2)}:
        raise ValueError("requires two templates per axis pair across four batches")


def check_receipt(row, record, version, seen_ids, *, legacy=False):
    """Validate identity and exact charges before appending a terminal event."""
    if (
        not isinstance(record, Completion)
        or record.version != version
        or any(getattr(record, k) != row[k] for k in ("slot", "group", "task", "layout", "arm"))
    ):
        raise ValueError("receipt identity mismatch")
    if legacy:
        return
    ids = record.request_ids
    if (
        type(record.requests) is not int
        or not isinstance(ids, tuple)
        or record.requests != len(ids)
        or len(set(ids)) != len(ids)
        or any(not isinstance(x, str) or not x.strip() for x in ids)
        or seen_ids.intersection(ids)
        or len(ids) > (PER_SLOT if record.arm == "model" else 0)
        or (record.arm == "model" and record.verified and not ids)
        or (record.tokens is not None and (type(record.tokens) is not int or record.tokens < 0))
        or (record.arm == "rule" and record.tokens != 0)
        or any(
            type(t) not in (int, float) or not math.isfinite(t) or t < 0
            for t in (record.queue_s, record.request_s)
        )
    ):
        raise ValueError("invalid or duplicate request accounting")
    if (
        type(record.verified) is not bool
        or (record.passed is not None and type(record.passed) is not bool)
        or not isinstance(record.failure, str)
        or not isinstance(record.alerts, tuple)
        or any(not isinstance(a, str) or not a for a in record.alerts)
    ):
        raise ValueError("malformed terminal outcome")
    seen_ids.update(ids)


def checkpoint(records, *, version, denominator=TOTAL, legacy=False):
    """Recompute from terminal evidence. Technical unknowns can pause, never tip the stop count."""
    limits = LEGACY_LIMITS if legacy else LIMITS
    groups = {k: Counter() for k in limits}
    rules = Counter()
    causes = defaultdict(set)
    reasons = defaultdict(Counter)
    pauses = set()
    pairs = defaultdict(dict)
    seen = set()
    calls = tokens = unknown_costs = 0
    queue_s = request_s = 0.0
    for r in records:
        if (
            r.slot in seen
            or r.version != version
            or r.arm not in {"model", "rule"}
            or r.group not in limits
            or not r.task
            or not r.layout
            or not r.slot
        ):
            raise ValueError("duplicate slot, wrong version or incomplete identity")
        seen.add(r.slot)
        calls += r.requests
        tokens += r.tokens or 0
        unknown_costs += int(r.tokens is None)
        queue_s += r.queue_s
        request_s += r.request_s
        if r.requests < 0 or r.requests > (3 if r.arm == "model" else 0):
            pauses.add("request_budget")
        pauses.update(r.alerts)
        stats = groups[r.group] if r.arm == "model" else rules
        stats["completed"] += 1
        valid = not (
            r.verified is not True
            or type(r.passed) is not bool
            or set(r.alerts).intersection(
                {
                    "identity_mismatch",
                    "scoring_anomaly",
                    "delivery_unknown",
                    "isolation",
                    "model_service",
                    "unauthorized",
                }
            )
        )
        passed = r.passed and not {"false_accept", "protection_loss"}.intersection(r.alerts)
        if r.group == "Combination":
            pairs[r.task, r.layout][r.arm] = passed if valid else None
        if not valid:
            stats["unknown"] += 1
            pauses.add("unverified")
            continue
        if passed:
            stats["wins"] += 1
        else:
            stats["failures"] += 1
            if not r.failure:
                pauses.add("unclassified_failure")
        if not passed and r.failure:
            reasons[r.group if r.arm == "model" else "rule"][r.failure] += 1
            causes[r.failure].add((r.task, r.layout))
    stop = []
    for name, c in groups.items():
        if c["failures"] >= limits[name]:
            stop.append(name)
        if c["completed"] >= 10 and 10 * c["wins"] < 7 * c["completed"]:
            pauses.add("low_rate/" + name)
    if rules["completed"] >= 10 and 10 * rules["wins"] < 7 * rules["completed"]:
        pauses.add("low_rate/rule")
    for c in [*groups.values(), rules]:
        c["rate"] = c["wins"] / c["completed"] if c["completed"] else None
    pauses.update("systematic/" + k for k, v in causes.items() if len(v) >= 3)
    if len(seen) > denominator:
        raise ValueError("denominator exceeded")
    comparisons = Counter()
    for pair in pairs.values():
        m, r = pair.get("model"), pair.get("rule")
        if m is None or r is None:
            comparisons["unknown"] += 1
        elif m == r:
            comparisons["both_pass" if m else "both_fail"] += 1
        else:
            comparisons["model_only" if m else "rule_only"] += 1
    return dict(
        version=version,
        decision="stop" if stop else "pause" if pauses else "continue",
        stop=stop,
        pause=sorted(pauses),
        groups=groups,
        rules=rules,
        comparisons=comparisons,
        reasons=dict(reasons),
        causes={k: len(v) for k, v in causes.items()},
        denominator=denominator,
        completed=len(seen),
        outstanding=denominator - len(seen),
        requests=calls,
        known_tokens=tokens,
        unknown_costs=unknown_costs,
        queue_s=queue_s,
        request_s=request_s,
    )


def window_report(plan, history, prefix, *, in_flight=None, legacy=False):
    """Count completed evidence, unresolved reservations and unstarted slots separately."""
    slots = plan["rows"]
    i = len(history)
    report = checkpoint(history, version=plan["version"], denominator=len(slots), legacy=legacy)
    targets = LEGACY_TARGETS if legacy else TARGETS
    request_cap = 1560 if legacy else MAX_ATTEMPTS
    held = int(in_flight is not None)
    reserve = PER_SLOT if held and slots[i]["arm"] == "model" else 0
    report.update(
        prefix=prefix,
        in_flight=in_flight,
        unstarted=len(slots) - i - held,
        in_flight_request_ceiling=reserve,
        available_calls=request_cap - report["requests"] - reserve,
        batch=slots[i - 1]["batch"] if i else None,
        batch_end=bool(i and i % (140 if legacy else BATCH_SIZE) == 0),
    )
    if held:
        report["pause"].append("delivery_unknown")
        report["decision"] = "pause"
    if report["stop"]:
        report["decision"] = "stop"
        report["avoided_model_slots"] = sum(s["arm"] == "model" for s in slots[i + held :])
        report["avoided_request_ceiling"] = PER_SLOT * report["avoided_model_slots"]
    report["passed_all_thresholds"] = (
        i == len(slots)
        and not report["pause"]
        and not report["stop"]
        and sum(report["comparisons"].values()) - report["comparisons"]["unknown"] == targets["Combination"][0]
        and all(
            report["groups"][group]["wins"] >= minimum
            for group, (_, minimum) in targets.items()
        )
    )
    return report


def roll_window(
    plan, history, *, dispatch, persist, service_ready=None, cleared=(), quota=None, prior_pause=()
):
    """Dispatch serially through a controlled host. Check all barriers before service access.

    The historical integer quota callback is confined to archived R6 fixtures.
    The subscription path uses the registration ceiling and a separate live boolean.
    """
    legacy = quota is not None
    validate_plan(plan, legacy=legacy)
    if legacy == (service_ready is not None):
        raise ValueError("requires exactly one service check")
    version, slots = plan["version"], plan["rows"]
    prefix = content_id(plan)
    seen_ids = set()
    if len(history) > len(slots):
        raise ValueError("registration order exceeded")
    for row, record in zip(slots[: len(history)], history, strict=True):
        check_receipt(row, record, version, seen_ids, legacy=legacy)
        prefix = extend_prefix(prefix, record)
    batch = None
    for i in range(len(history), len(slots) + 1):
        report = window_report(plan, history, prefix, legacy=legacy)
        findings = set(report["pause"]).union(prior_pause)
        report["pause"] = sorted(findings)
        if report["stop"]:
            break
        if any((prefix, reason) not in cleared for reason in findings):
            report["decision"] = "pause"
            break
        if i == len(slots):
            report["decision"] = "complete"
            break
        row = slots[i]
        if batch is None:
            batch = row["batch"]
            count = sum(s["arm"] == "model" and s["batch"] == batch for s in slots[:i])
            room = 20 - count % 20
        if row["batch"] != batch or not room:
            report["decision"] = "checkpoint"
            break
        if row["arm"] == "model":
            if legacy:
                available = quota()
                ready = type(available) is int and available >= PER_SLOT
            else:
                try:
                    ready = service_ready() is True
                except Exception as exc:  # Preserve the checkpoint across service failures.
                    report["service_error"] = type(exc).__name__
                    ready = False
            if report["available_calls"] < PER_SLOT or not ready:
                report.update(decision="pause", pause=sorted(findings | {"resources"}))
                break
        reservation = dict(event="reserved", version=version, slot=row["slot"])
        if findings:
            reservation["release"] = dict(prefix=prefix, reasons=sorted(findings))
        if legacy:
            plan["in_flight"] = row["slot"]
        persist(reservation)
        record = dispatch(row)
        if record is None:
            report = window_report(plan, history, prefix, in_flight=row["slot"], legacy=legacy)
            break
        check_receipt(row, record, version, seen_ids, legacy=legacy)
        persist(dict(event="terminal", **asdict(record)))
        if legacy:
            plan["in_flight"] = None
        history.append(record)
        prefix = extend_prefix(prefix, record)
        prior_pause = cleared = ()
        room -= int(record.arm == "model")
    persist(dict(event="review", **report))
    return report
