"""Admission for one rolling *development* 5C window, across all four batches."""

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass

from .author_settings import author_settings

LIMITS = {
    "Original": 5,
    "Position": 9,
    "Object": 9,
    "Semantic": 9,
    "Task": 9,
    "Environment": 9,
    "Combination": 5,
}
ANOMALIES = {
    "protection_loss",
    "false_accept",
    "identity_mismatch",
    "scoring_anomaly",
    "model_service",
    "delivery_unknown",
    "isolation",
}


@dataclass(frozen=True)
class Completion:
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


def checkpoint(records, *, version, denominator=560):
    """Recompute from terminal evidence. Technical unknowns can pause, never tip the stop count."""
    groups = {k: Counter() for k in LIMITS}
    rules = Counter()
    causes = defaultdict(set)
    reasons = defaultdict(Counter)
    pauses = set()
    seen = set()
    calls = tokens = unknown_costs = 0
    queue_s = request_s = 0.0
    for r in records:
        if (
            r.slot in seen
            or r.version != version
            or r.arm not in {"model", "rule"}
            or r.group not in LIMITS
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
        if (
            r.verified is not True
            or type(r.passed) is not bool
            or set(r.alerts).intersection(
                {
                    "identity_mismatch",
                    "scoring_anomaly",
                    "delivery_unknown",
                    "isolation",
                    "model_service",
                }
            )
        ):
            stats["unknown"] += 1
            pauses.add("unverified")
            continue
        if r.passed:
            stats["wins"] += 1
        else:
            stats["failures"] += 1
            if not r.failure:
                pauses.add("unclassified_failure")
        if r.failure:
            reasons[r.group if r.arm == "model" else "rule"][r.failure] += 1
            causes[r.failure].add((r.task, r.layout))
    stop = []
    for name, c in groups.items():
        if c["failures"] >= LIMITS[name]:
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
    return dict(
        version=version,
        decision="stop" if stop else "pause" if pauses else "continue",
        stop=stop,
        pause=sorted(pauses),
        groups=groups,
        rules=rules,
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


def roll_window(plan, history, *, dispatch, persist, quota, cleared=()):
    """Serial dispatch. Persist a reservation before issuing. Never resume an ambiguous slot.

    dispatch returns an independently checked terminal Completion. persist is the
    append-only campaign journal. quota returns available *calls*, net of reserves.
    """
    if plan["stage"] != "5C-development-only" or plan.get("accepted_version") != plan["version"]:
        raise ValueError("requires accepted development candidate")
    version = plan["version"]
    if (
        plan.get("author_settings") != author_settings("v5-codex")
        or plan.get("channel") != "codex_cli"
        or plan.get("candidate") != plan.get("accepted_candidate")
        or not plan.get("candidate")
        or plan.get("in_flight")
    ):
        raise ValueError("unverified candidate, author or in-flight delivery")
    slots = plan["rows"]
    if len(slots) != 560 or any(s["batch"] != i // 140 + 1 for i, s in enumerate(slots)):
        raise ValueError("requires four registered batches of 140")
    for offset in range(0, len(slots), 140):
        rows = slots[offset : offset + 140]
        expected = Counter({("model", k): 10 if k == "Combination" else 20 for k in LIMITS})
        expected["rule", "Combination"] = 10
        if Counter((s["arm"], s["group"]) for s in rows) != expected:
            raise ValueError("changed group sizes")
        for arm in ("model", "rule"):
            pairs = Counter(
                (s["task"], s["layout"])
                for s in rows
                if s["arm"] == arm and s["group"] == "Combination"
            )
            if arm == "model":
                controls = pairs
            elif pairs != controls:
                raise ValueError("unpaired combinations")
    keys = [r["slot"] for r in slots]
    if len(set(keys)) != len(keys) or [r.slot for r in history] != keys[: len(history)]:
        raise ValueError("registration order changed or incomplete delivery")
    if [(r.group, r.task, r.layout, r.arm) for r in history] != [
        (s["group"], s["task"], s["layout"], s["arm"]) for s in slots[: len(history)]
    ]:
        raise ValueError("changed assignment")
    batch = None
    for i in range(len(history), len(slots) + 1):
        report = checkpoint(history, version=version, denominator=len(slots))
        available = quota()
        report["available_calls"] = available
        # A pause clearance names the exact finding and reviewed prefix.
        pending = [p for p in report["pause"] if (i, p) not in cleared]
        if report["stop"] or pending or i == len(slots):
            break
        row = slots[i]
        if batch is None:
            batch = row["batch"]
            room = 20 - sum(s["arm"] == "model" and s["batch"] == batch for s in slots[:i]) % 20
        if row["batch"] != batch or not room:
            report["decision"] = "checkpoint"
            break
        if row["arm"] == "model" and (
            type(available) is not int or available < 3 or report["requests"] + 3 > 1560
        ):
            report.update(decision="pause", pause=["resources"])
            break
        if row["arm"] not in ("rule", "model") or row["group"] not in LIMITS:
            raise ValueError("invalid slot arm or group")
        plan["in_flight"] = row["slot"]
        persist(dict(event="reserved", version=version, slot=row["slot"]))
        record = dispatch(row)
        persist(dict(event="terminal", **asdict(record)))
        if (record.slot, record.version, record.group, record.task, record.layout, record.arm) != (
            row["slot"],
            version,
            row["group"],
            row["task"],
            row["layout"],
            row["arm"],
        ):
            report.update(decision="pause", pause=["identity_mismatch"])
            break
        plan["in_flight"] = None
        history.append(record)
        room -= int(record.arm == "model")
    pending_slots = slots[len(history) :]
    report["unstarted"] = len(pending_slots) - int(bool(plan.get("in_flight")))
    report["in_flight"] = plan.get("in_flight")
    if report["decision"] == "stop":
        report["avoided_model_slots"] = sum(s["arm"] == "model" for s in pending_slots)
        report["avoided_request_ceiling"] = 3 * report["avoided_model_slots"]
    persist(dict(event="review", **report))
    return report
