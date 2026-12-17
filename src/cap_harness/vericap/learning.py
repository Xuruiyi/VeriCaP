"""Bounded program search and evidence-backed reuse. No simulator or actor dependencies."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import zip_longest
import json
from pathlib import Path


@dataclass(frozen=True)
class Proposal:
    name: str
    family: str
    code: str
    hypothesis: str
    parent: str | None = None


def screening_keys(task):
    """Resolve the registered screen without changing legacy two-key campaigns."""
    development = task["development"]
    if "screen" not in task:
        return development[:2]
    screen = task["screen"]
    if not isinstance(screen, dict) or set(screen) != {"ordinary", "stress"}:
        raise ValueError("expected ordinary and stress development partitions")
    ordinary, stress = screen["ordinary"], screen["stress"]
    ordinary_only = task.get("panel") == "source" and task.get("stress") == 0
    if (not isinstance(ordinary, list) or not ordinary or not isinstance(stress, list)
            or (not stress and not ordinary_only)):
        raise ValueError("empty development partition")
    keys = ordinary + stress
    excluded = {task.get("public_seed"), *task.get("validation", []), *task.get("candidates", [])}
    if (any(type(k) is not int or k <= 0 or k not in development for k in keys)
            or len(set(keys)) != len(keys) or excluded.intersection(keys)):
        raise ValueError("invalid, repeated or leaked screening key")
    return keys


def require_partitions(
    public: int, dev: Sequence[int], validation: Sequence[int], test: Sequence[int]
):
    seeds = [public, *dev, *validation, *test]
    if (
        not dev
        or not validation
        or not test
        or any(type(k) is not int or k < 1 for k in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("positive, disjoint, nonempty partitions required")


def _json(path):
    return json.loads(Path(path).read_text())


def _lines(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream]


def read_control(row):
    """Normalize issued controls, never infer them from planned positions."""
    journal = Path(row["native_journal"])
    states = _lines(journal)
    n = row["steps"]
    issued_path = row.get("issued_journal") or journal.with_name("issued-native-actions.jsonl")
    issued = _lines(issued_path) if n else []
    if len(issued) != n or len(states) != n + 1:
        raise ValueError("missing issued or returned control")
    for i, action in enumerate(issued):
        if action["before_timestep"] != states[0]["internal_timestep"] + i:
            raise ValueError("non-contiguous issued controls")
    return [a["action"] for a in issued], states


def first_change(left, right):
    if (left["task"], left["seed"]) != (right["task"], right["seed"]):
        raise ValueError("different decisions")
    if not left.get("registered_reset_matches") or not right.get("registered_reset_matches"):
        return {"kind": "unmatched"}
    a, x = read_control(left)
    b, y = read_control(right)
    for field in ("controller", "internal_horizon", "layout_state", "internal_timestep"):
        if x[0][field] != y[0][field]:
            return {"kind": "unmatched"}
    for tick, (u, v) in enumerate(zip_longest(a, b), 1):
        if any(x[tick - 1][k] != y[tick - 1][k] for k in ("qpos", "qvel", "goal")):
            return {"kind": "prior_state_diverged", "tick": tick}
        if u != v:
            return {"kind": "ended" if None in (u, v) else "issued", "tick": tick}
    if any(x[-1][k] != y[-1][k] for k in ("qpos", "qvel", "goal")):
        return {"kind": "state_diverged"}
    return {"kind": "identical" if a else "zero_actions"}


def feedback(row):
    """An allowlist of public observations. No private score or label-derived frame selection."""
    from cap_harness.vericap.open_evidence import public_symptoms

    if not row.get("native_run") and row.get("steps") == 0:
        return public_symptoms({}, [], 0, row.get("native_stop"))
    run = Path(row["native_run"])
    result = _json(run / "source/program-result.json")
    local = run / "source/vericap.json"
    checks = _json(local).get("checks", []) if local.exists() else []
    symptoms = public_symptoms(result, checks, row["steps"], row["native_stop"])
    unresolved = {}
    for event in checks:
        # Only a later observation of the same public relation can clear this failure.
        anchor = (
            event.get("event_id")
            if event.get("check") == "anchor"
            else event.get("anchor_event_id")
        )
        key = (*tuple(event.get(k) for k in ("check", "label", "camera", "receiver")), anchor)
        if event.get("verdict") is True:
            unresolved.pop(key, None)
        else:
            unresolved.setdefault(key, event)
    first = next(iter(unresolved.values()), None)
    symptoms["unresolved_relation"] = (
        {k: first.get(k) for k in ("step", "check", "label", "camera", "receiver", "reason")}
        if first
        else None
    )
    # Keep adjacent public execution outcomes, including counterexamples to a proposed repair.
    calls = result.get("calls", [])
    symptoms["motion_tail"] = [
        dict(
            tool=call.get("tool"),
            index=call.get("index"),
            failure=call.get("failure_code"),
            **{k: output[k] for k in ("steps_executed", "final_errors", "ok") if k in output},
        )
        for call in calls
        if (output := call.get("outputs_summary") or {}).get("steps_executed")
    ][-3:]
    return symptoms


def native_complete(row):
    """Native eligibility is independent of any replay label or protection."""
    return (
        row.get("status") == "complete"
        and row.get("registered_reset_matches") is True
        and row.get("started", True) is True
        and not row.get("shared_provider_fault")
        and not row.get("technical_missing")
        and type(row.get("steps")) is int
        and row["steps"] > 0
        and type(row.get("native_stop")) is bool
    )


def verdict(row):
    common = row.get("common") or {}
    label = common.get("independent_success")
    if (
        type(label) is bool
        and type(row.get("steps")) is int
        and row["steps"] > 0
        and row.get("registered_reset_matches", True) is True
        and row.get("started", True) is True
        and row.get("status", "complete") == "complete"
        and not row.get("technical_missing")
        and not row.get("shared_provider_fault")
        and not common.get("technical_missing")
        and common.get("replay_status", "complete") == "complete"
        and common.get("initial_layout_matches", True) is True
        and common.get("score_status", str(label).lower()) == str(label).lower()
    ):
        return label
    return None


def _protection(row):
    common = row.get("common") or {}
    checks = common.get("protection")
    if not isinstance(checks, dict):
        return None
    required = common.get("declaration", {}).get("protect", {})
    if not set(required).issubset(checks):
        return None
    if any(type(item.get("satisfied")) is not bool for item in checks.values()):
        return None
    return {name: item["satisfied"] for name, item in checks.items()}


def viable(row):
    checks = _protection(row)
    return (
        native_complete(row)
        and verdict(row) is not None
        and checks is not None
        and all(checks.values())
    )


def valid_successor(old, new):
    """Require measured preservation on every comparable reset."""
    before = _protection(old)
    return (
        (old["task"], old["seed"]) == (new["task"], new["seed"])
        and native_complete(old)
        and verdict(old) is not None
        and before is not None
        and viable(new)
        and before.keys() <= _protection(new).keys()
        and (verdict(old) is not True or verdict(new) is True)
        and (old["native_stop"] is not True or new["native_stop"] is True)
        and (old.get("native_first_step") is None or new.get("native_first_step") is not None)
    )


def decide_pool(pool, incumbent, keys, *, allow_retain=True):
    """Score a sealed matrix. Only a strict paired gain can replace the incumbent."""
    if not keys or len(set(keys)) != len(keys) or (pool and incumbent not in pool):
        raise ValueError("missing parent or repeated layout")
    reference = pool.get(incumbent, [])
    if any(pool.values()):
        if not reference:
            raise ValueError("misaligned candidate pool")
        expected = [(reference[0]["task"], k) for k in keys]
        if any([(r["task"], r["seed"]) for r in batch] != expected for batch in pool.values()):
            raise ValueError("misaligned candidate pool")

    scores = {
        n: (
            sum(verdict(r) is True for r in batch),
            sum(r.get("native_stop") is True for r in batch),
        )
        for n, batch in pool.items()
    }
    complete = [n for n, batch in pool.items() if batch and all(map(native_complete, batch))]
    judged = [n for n in complete if all(verdict(r) is not None for r in pool[n])]

    def native(n):
        return scores[n][1], n == incumbent

    def physical(n):
        return scores[n][0], *native(n)

    # A verified zero-action draft can be repaired, but is never a certified fallback.
    # A failed or inconclusive replay, in contrast, leaves preservation undecidable.
    inert = bool(reference) and all(
        row.get("status") == "zero_actions"
        and row.get("steps") == 0
        and row.get("registered_reset_matches") is True
        and not row.get("shared_provider_fault")
        and not row.get("technical_missing")
        and not (row.get("common") or {}).get("technical_missing")
        and (row.get("common") or {}).get("replay_status") != "technical_missing"
        and not row.get("native_stop")
        and row.get("native_first_step") is None
        for row in reference
    )
    guarded = [
        n
        for n in judged
        if (
            all(map(viable, pool[n]))
            if inert
            else all(valid_successor(a, b) for a, b in zip(reference, pool[n], strict=True))
        )
    ]
    covered = {"native": complete, "physical": judged, "guarded": guarded}
    votes = {
        title: max(names, key=native if title == "native" else physical, default=None)
        for title, names in covered.items()
    }
    best = votes["guarded"]
    gain = best is not None and scores[best][0] > scores[incumbent][0]
    winner = best if gain else incumbent if allow_retain and incumbent in guarded else None
    empty = all(
        r.get("steps") == 0 and r.get("status") in ("zero_actions", "complete")
        for batch in pool.values()
        for r in batch
    )
    status = "winner" if gain else "retained" if winner else "no_policy" if empty else "abstain"
    ceiling = max((scores[n][0] for n in judged), default=None)
    return dict(
        **votes,
        status=status,
        eligible=guarded,
        winner=winner,
        retain=status == "retained",
        abstain=winner is None,
        scores=scores,
        coverage={k: len(v) for k, v in covered.items()},
        vote_abstentions={k: v is None for k, v in votes.items()},
        comparable=judged,
        native_on_comparable=max(judged, key=native, default=None),
        unknown=[n for n in pool if n not in judged],
        supply=dict(
            candidates=len(pool),
            successful=sum(scores[n][0] > 0 for n in judged),
            best_single=ceiling,
            selection_gap=ceiling - scores[winner][0] if winner else None,
            per_key_upper_bound=sum(
                any(verdict(pool[n][i]) is True for n in judged) for i in range(len(keys))
            )
            if judged
            else None,
        ),
    )


def compare_pool(pool, parent, seeds, *, allow_retain=True):
    """Preserve the older score shape and names while sharing the deployment decision."""
    vote = decide_pool(pool, parent, seeds, allow_retain=allow_retain)
    scores = {
        n: (*score, sum(r.get("native_first_step") is not None for r in pool[n]))
        for n, score in vote["scores"].items()
    }
    ordered = sorted(
        vote["eligible"], key=lambda n: (*vote["scores"][n], n == parent), reverse=True
    )
    return vote | dict(
        eligible=ordered, selected=vote["winner"], fallback=vote["abstain"], scores=scores
    )


def finalists(vote, parent):
    """Seal all qualifying full-task gains, in proposal order, alongside their reference."""
    if vote["abstain"]:
        return []
    scores = vote["scores"]
    return [parent] + [n for n in vote["eligible"] if scores[n][0] > scores[parent][0]]


def _change(a, b, difference):
    if (
        not native_complete(a)
        or not native_complete(b)
        or (
            difference is first_change and not (a.get("native_journal") and b.get("native_journal"))
        )
    ):
        return {"kind": "unobserved"}
    return difference(a, b)


def evolve(
    parent: Proposal,
    develop: Callable,
    propose: Callable,
    dev,
    validation,
    *,
    generations=2,
    width=2,
    observe=feedback,
    difference=first_change,
    record=lambda *_: None,
):
    """The actor only sees its own public traces. Development and validation never share keys."""
    if generations < 1 or width < 1:
        raise ValueError("positive search budget required")
    if (
        set(dev) & set(validation)
        or not dev
        or not validation
        or len(set(dev)) != len(dev)
        or len(set(validation)) != len(validation)
    ):
        raise ValueError("development and validation must be disjoint")
    programs = {parent.name: parent}
    pool = {parent.name: develop(parent, "development", dev)}
    rounds = []
    current = parent
    ranked = compare_pool(pool, parent.name, dev)
    signatures = {parent.code}
    for generation in range(1, generations + 1):
        source = pool[current.name]
        if not source or any(
            not native_complete(r) and r.get("status") != "zero_actions" for r in source
        ):
            break
        hints = [observe(row) for row in source]
        children = []
        families = set()
        for child in propose(current, hints, generation):
            if child.parent != current.name:
                raise ValueError("stale proposal parent")
            if child.code in signatures or child.family in families:
                continue
            if child.name in programs or not child.hypothesis.strip():
                raise ValueError("proposal needs a unique name and hypothesis")
            signatures.add(child.code)
            families.add(child.family)
            programs[child.name] = child
            results = develop(child, "development", dev)
            pool[child.name] = results
            changes = [_change(a, b, difference) for a, b in zip(source, results, strict=True)]
            children.append(
                dict(
                    name=child.name,
                    family=child.family,
                    changes=changes,
                    hypothesis=child.hypothesis,
                )
            )
            if len(children) == width:
                break
        ranked = compare_pool(pool, parent.name, dev)
        summary = dict(
            generation=generation, parent=current.name, symptoms=hints, children=children, **ranked
        )
        rounds.append(summary)
        record("generation", summary)
        if ranked["selected"] is not None:
            current = programs[ranked["selected"]]
        if not children:
            break
    if ranked["abstain"]:
        record("finalists", [])
        return None, rounds, ranked
    finalists = [parent.name]
    if current.name != parent.name:
        finalists.append(current.name)
    record("finalists", finalists)
    checks = {name: develop(programs[name], "validation", validation) for name in finalists}
    decision = compare_pool(
        checks, parent.name, validation, allow_retain=parent.name in ranked["eligible"]
    )
    record("validation", decision)
    return programs.get(decision["selected"]), rounds, decision


def paired_evidence(old, new, *, difference=first_change):
    if not old or len({(r["task"], r["seed"]) for r in old}) != len(old):
        raise ValueError("empty or repeated repair opportunities")
    counts = Counter()
    pairs = []
    for a, b in zip(old, new, strict=True):
        if (a["task"], a["seed"]) != (b["task"], b["seed"]):
            raise ValueError("different decisions")
        diff = _change(a, b, difference)
        before, after = verdict(a), verdict(b)
        event = (
            "unknown"
            if None in (before, after)
            else "loss"
            if before and not after
            else "rescue"
            if after and not before
            else "retained"
            if before
            else "unresolved_failure"
        )
        counts[event] += 1
        if diff["kind"] == "issued" and event == "rescue" and valid_successor(a, b):
            counts["issued_rescue"] += 1
        if not valid_successor(a, b):
            counts["inadmissible"] += 1
        pairs.append(dict(task=a["task"], seed=a["seed"], event=event, **diff))
    return {"counts": dict(counts), "pairs": pairs}


@dataclass(frozen=True)
class Repair:
    skill: str
    version: str
    source_task: str
    tool: str
    symptom: str
    suffix: str
    reserve: int


def retrieve(records, *, tool, symptom, suffix, remaining):
    """Match a public precondition, never a hidden contact or the outcome of this execution."""
    return [
        r
        for r in records
        if (r.tool, r.symptom, r.suffix) == (tool, symptom, suffix) and remaining >= r.reserve > 0
    ]


def promotion(evidence, verified_actions, callers):
    counts = evidence["counts"]
    if counts.get("loss") or counts.get("inadmissible") or counts.get("unknown"):
        return "blocked"
    if not counts.get("issued_rescue"):
        return "diagnostic"
    if not verified_actions:
        return "proposal"
    if len(set(callers)) < 2:
        return "source_reproduced"
    return "transfer_candidate"


def backward_tasks(history, final_version, threshold=0.9):
    return [
        name
        for name, item in history.items()
        if item["library"] != final_version
        and item["development_rate"] < threshold
        and not item.get("rerun")
    ]
