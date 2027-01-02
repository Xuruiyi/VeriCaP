"""Aggregate per-episode evidence after independent verification. No author or simulation."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Literal

import numpy as np
from vericap_formal_roster import (
    COMPLETE,
    FIRST,
    MIXED_COMPLETE,
    MIXED_FIRST,
    SCHEDULE,
    state_count,
)

MINIMUM = dict(reliability=760, cross_task=405, cross_benchmark=126, cross_engine=90, cross_embodiment=54)


@dataclass(frozen=True)
class Outcome:
    slot: str
    version: str
    status: Literal["terminal", "interrupted", "technical_missing", "unstarted"]
    identity: bool | None = None
    evidence: bool | None = None
    independent: bool | None = None
    protection: bool | None = None
    program: bool | None = None
    native: bool | None = None
    support_diagnostic: bool | None = None
    reason: str = ""
    steps: int = 0
    requests: tuple[str, ...] = ()

    def __post_init__(self):
        if (self.status not in {"terminal", "interrupted", "technical_missing", "unstarted"}
                or type(self.slot) is not str or not self.slot or type(self.version) is not str or not self.version
                or type(self.reason) is not str or type(self.steps) is not int or self.steps < 0
                or type(self.requests) is not tuple or len(self.requests) > 3
                or any(type(x) is not str or not x.strip() for x in self.requests)):
            raise ValueError("invalid outcome identity or resource accounting")
        fields = (self.identity, self.evidence, self.independent, self.protection, self.program,
                  self.native, self.support_diagnostic)
        if any(x is not None and type(x) is not bool for x in fields):
            raise ValueError("invalid diagnostic flag")
        if self.status == "unstarted" and (self.steps or self.requests or any(x is not None for x in fields)):
            raise ValueError("unstarted opportunity cannot have results")
        if self.status != "unstarted" and not self.passed and not self.reason:
            raise ValueError("missing cause for a non-win")

    @property
    def passed(self):
        return (self.status == "terminal" and self.steps > 0 and bool(self.requests)
                and self.identity is True and self.evidence is True and self.independent is True
                and self.protection is True)


def interval(values, *, seed, draws):
    """Percentile bootstrap, resampling whole tasks and all their paired observations."""
    values = np.asarray(values, dtype=float)
    if not len(values) or not np.isfinite(values).all() or draws <= 0:
        raise ValueError("empty or nonfinite task sample")
    indices = np.random.default_rng(seed).integers(0, len(values), size=(draws, len(values)))
    return np.quantile(values[indices].mean(axis=1), [.025, .975]).tolist()


def task_interval(table, *, seed, draws):
    """Resample whole tasks, preserving the outcome numerator and slot denominator."""
    sizes = np.array([t["count"] for t in table])
    wins = np.array([t["wins"] for t in table])
    if np.all(sizes == sizes[0]):
        return interval(wins/sizes, seed=seed, draws=draws)
    idx = np.random.default_rng(seed).integers(0, len(table), size=(draws, len(table)))
    return np.quantile(wins[idx].sum(axis=1)/sizes[idx].sum(axis=1), [.025, .975]).tolist()


def summarize(roster, outcomes, *, version, extended, seed=20261226, draws=10000, exposure=None):
    mixed = roster.get("schedule") == SCHEDULE
    width = 3 if mixed else 5
    denominator = COMPLETE if extended else FIRST
    minimum = dict(MINIMUM, reliability=950 if extended else 760)
    if mixed:
        denominator = MIXED_COMPLETE if extended else MIXED_FIRST
        minimum = {k: (v * (95 if k == "reliability" else 90) + 99) // 100 for k, v in denominator.items()}
    rows = roster["rows"][:sum(denominator.values())]
    ids = [r["slot"] for r in rows]
    if (Counter(r["panel"] for r in rows) != denominator or len(set(ids)) != len(ids)
            or [r.slot for r in outcomes] != ids or any(r.version != version for r in outcomes)):
        raise ValueError("incomplete, mixed-version, duplicated or reordered roster")
    attempts = [request for result in outcomes for request in result.requests]
    if len(set(attempts)) != len(attempts):
        raise ValueError("request assigned to multiple turns or slots")
    by_id = dict(zip(ids, outcomes, strict=True))
    panels = {p: defaultdict(dict) for p in denominator}
    comparisons = defaultdict(list)
    for row, outcome in zip(rows, outcomes, strict=True):
        task = panels[row["panel"]][row["task"]]
        i = row["saved_index"]
        if (type(i) is not int or i not in range(5) or i in task
                or row["slot"] != f"{row['panel']}/{row['task']}/{i}"):
            raise ValueError("wrong intra-task index")
        limit = 2000 if row["task"].startswith("robosuite") else 2200
        if row["panel"] == "cross_engine":
            limit = {"DrawTriangle-v1": 290, "DrawSVG-v1": 490}.get(row["task"].split(":")[-1], limit)
        if outcome.steps > limit:
            raise ValueError("formal control budget exceeded")
        task[i] = outcome
        if row["panel"] == "cross_embodiment":
            arm, name = row["task"].split(":", 1)
            ref = f"cross_benchmark/robosuite:{name}/{i}"
            if row.get("panda_reference") != ref or ref not in by_id:
                raise ValueError("unpaired Panda reference")
            comparisons[arm, name].append((outcome, by_id[ref]))
    result = {}
    task_tables = {}
    incomplete = {"interrupted","unstarted"}
    for panel_no, (panel, groups) in enumerate(panels.items()):
        table = []
        slots = []
        for task, indexed in groups.items():
            group_size = state_count(task) if mixed else 5
            if set(indexed) != set(range(group_size)):
                raise ValueError("incomplete registered task")
            cases = [indexed[i] for i in range(group_size)]
            slots.extend(cases)
            wins = sum(s.passed for s in cases)
            ready = all(s.status not in incomplete for s in cases)
            table.append(dict(task=task, count=group_size, wins=wins if ready else None, known_wins=wins,
                              final=ready, states=[s.status for s in cases],
                              nonwins=[dict(index=i, reason=s.reason or s.status)
                                       for i,s in enumerate(cases) if not s.passed]))
        task_tables[panel] = table
        counts = Counter(s.status for s in slots)
        n = denominator[panel]
        wins = sum(s.passed for s in slots)
        finished = not any(counts[k] for k in incomplete)
        lost = [s.slot for s in slots if s.protection is False]
        unknown = [s.slot for s in slots if s.status != "unstarted" and s.protection is None]
        false_claims = [s.slot for s in slots if s.program is True and s.independent is False]
        uncertain_claims = [s.slot for s in slots if s.program is True and s.independent is None]
        physical_only = [s.slot for s in slots if s.passed and s.program is False]
        diagnostics = {name: {tag: sum(getattr(s, name) is value for s in slots if s.status != "unstarted")
                               for tag, value in (("true", True), ("false", False), ("unknown", None))}
                       for name in ("identity", "evidence", "program", "native", "independent",
                                    "support_diagnostic", "protection")}
        missing = sum(s.status != "terminal" or s.identity is not True or s.evidence is not True
                      or s.independent is None or s.protection is None or not s.requests for s in slots)
        result[panel] = dict(registered=n, status=dict(counts), verified_wins=wins, minimum=minimum[panel],
                             rate=wins/n if finished else None,
                             target_met=wins>=minimum[panel] if finished else None,
                             task_mean=float(np.mean([t["wins"]/t["count"] for t in table])) if finished else None,
                             interval=task_interval(table, seed=seed+panel_no, draws=draws)
                             if finished and panel != "cross_embodiment" else None,
                             below_three=[t["task"] for t in table if t["final"] and t["wins"] * 5 < 3 * t["count"]],
                             protection_loss=lost, protection_unknown=unknown, missing=missing,
                             false_claims=false_claims, unverified_claims=uncertain_claims,
                             physical_only=physical_only, diagnostics=diagnostics,
                             reasons=dict(Counter(s.reason for s in slots if s.status != "unstarted" and not s.passed)),
                             protection_intact=not lost and not unknown if finished else None,
                             evidence_complete=not missing)
    paired = {}
    for arm in ("robosuite/IIWA","robosuite/UR5e"):
        sample = {t: xs for (source,t),xs in comparisons.items() if source == arm}
        if len(sample) != 6 or any(len(v) != width for v in sample.values()):
            raise ValueError("incomplete matched arms")
        rows_for_arm = [pair for values in sample.values() for pair in values]
        finished = all(s.status not in incomplete for a,b in rows_for_arm for s in (a,b))
        values = [sum(a.passed-b.passed for a,b in v)/width for v in sample.values()]
        measured = all(a.status not in incomplete for a,b in rows_for_arm)
        arm_rates = [sum(a.passed for a,b in v)/width for v in sample.values()]
        paired[arm] = dict(registered=6*width, wins=sum(a.passed for a,b in rows_for_arm) if measured else None,
                           rate=sum(arm_rates)/len(arm_rates) if measured else None,
                           rate_interval=interval(arm_rates, seed=seed+5,draws=draws) if measured else None,
                           panda_wins=sum(b.passed for a,b in rows_for_arm) if finished else None,
                           matched=[dict(arm=a.slot, panda=b.slot,
                                         result=("pending" if a.status in incomplete or b.status in incomplete
                                                 else "unknown" if a.independent is None or b.independent is None
                                                 else ("both" if b.passed else "arm") if a.passed
                                                 else "panda" if b.passed else "neither"))
                                    for a,b in rows_for_arm],
                           difference=sum(values)/len(values) if finished else None,
                           interval=interval(values, seed=seed+5,draws=draws) if finished else None)
    # The two arms are paired within each of six tasks, never twelve independent tasks.
    if result["cross_embodiment"]["rate"] is not None:
        names = sorted({name for _, name in comparisons})
        if len(names) != 6:
            raise ValueError("unmatched embodiment tasks")
        values = [sum(a.passed for arm in paired for a, _ in comparisons[arm,t])/(2*width) for t in names]
        result["cross_embodiment"]["interval"] = interval(values, seed=seed+5, draws=draws)
    strata = {}
    if exposure is not None:
        partitions = {"previously_used", "no_trial_found", "insufficient_history"}
        classes = {r["task_id"]: r["class_label"] for r in exposure["tasks"]}
        if (len(exposure["tasks"]) != 90 or set(classes) != set(range(90))
                or any(type(k) is not int for k in classes) or not set(classes.values()) <= partitions
                or any(r["slots"] != width for r in exposure["tasks"])):
            raise ValueError("unmatched cross-task exposure")
        for row in task_tables["cross_task"]:
            task_id = int(row["task"].rsplit(":", 1)[1])
            row["exposure"] = classes[task_id]
        for k, key in enumerate(sorted(partitions)):
            members = [t for t in task_tables["cross_task"] if t["exposure"] == key]
            ready = bool(members) and all(t["final"] for t in members)
            strata[key] = dict(tasks=len(members), registered=len(members)*width,
                               known_wins=sum(t["known_wins"] for t in members),
                               rate=sum(t["wins"] for t in members)/(width*len(members)) if ready else None,
                               interval=interval([t["wins"]/t["count"] for t in members], seed=seed+6+k, draws=draws)
                               if ready else None)
    return dict(version=version, registered=len(ids), request_count=len(attempts), panels=result, exposure=strata,
                task_tables=task_tables, paired=paired, bootstrap=dict(seed=seed, draws=draws, unit="task"))
