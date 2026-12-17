"""Curriculum decisions on measured candidate pools, without exposing test results."""

from __future__ import annotations

from collections import Counter

from .learning import Repair, backward_tasks, decide_pool, retrieve


def ballots(pool, incumbent, keys, *, allow_retain=True):
    return decide_pool(pool, incumbent, keys, allow_retain=allow_retain)


def frontier(branches, champion, width=2):
    """Keep distinct, reachable public failure states as parents, not deployment winners."""
    if width < 1:
        raise ValueError("width must be positive")
    ordered = sorted(
        branches, key=lambda b: (b["stage"], b["margin"] >= 0, b["margin"]), reverse=True
    )
    accepted = []
    seen = {b["behavior"] for b in branches if b["name"] == champion}
    for b in ordered:
        if not b["reached"] or b["behavior"] in seen or not b["next_action"]:
            continue
        if b["margin"] < 0 and not b.get("rewind"):
            continue
        seen.add(b["behavior"])
        accepted.append(b["name"])
        if len(accepted) >= width:
            break
    return accepted


def recommendations(entries, *, tool, symptom, suffix, remaining):
    """An exact-match public query. A versioned library never grants automatic activation."""
    return retrieve(
        [Repair(**item) for item in entries],
        tool=tool,
        symptom=symptom,
        suffix=suffix,
        remaining=remaining,
    )


def affected_queue(history, version, changes):
    """Compare whole snapshots, not commit IDs against individual function names."""
    changed = set(changes)
    matched = {task: row for task, row in history.items() if changed.intersection(row["requires"])}
    retry = backward_tasks(matched, version)
    positive = [
        k for k, r in matched.items() if r["library"] != version and r["development_rate"] > 0
    ]
    return dict(
        retry=sorted(retry),
        protect=sorted(positive),
        unaffected=sorted(set(history) - set(matched)),
    )


def transfer_gate(records, *, verified):
    """Aggregate by caller lineage, not by number of invocations."""
    c = Counter()
    callers = set()
    suffixes = set()
    for r in records:
        if type(r["before"]) is not bool or type(r["after"]) is not bool:
            c["unknown"] += 1
        elif r["before"] and not r["after"]:
            c["loss"] += 1
        elif (
            not r["before"] and r["after"] and r["triggered"] is True and r["attributable"] is True
        ):
            callers.add(r["lineage"])
            suffixes.add(r["suffix"])
            c["rescue"] += 1
        if r["protected"] is not True:
            c["lost_protection"] += 1
    status = "proposal"
    if c["unknown"] or c["loss"] or c["lost_protection"]:
        status = "blocked"
    elif verified and len(callers) >= 2 and len(suffixes) >= 2:
        status = "transfer_candidate"
    return dict(status=status, counts=dict(c), callers=sorted(callers), suffixes=sorted(suffixes))
