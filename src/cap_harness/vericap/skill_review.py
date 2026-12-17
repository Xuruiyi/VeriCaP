"""Replay independent skill checks and gate scoped shadow studies. Never activate a skill."""

from __future__ import annotations

import ast
from collections import Counter
from pathlib import Path

from .skill_evidence import (
    VERSIONS,
    _json,
    _require,
    compare_intervention,
    execution_scope,
    verify_action,
)

IDENTITY = ("skill", "version", "phase", "tool")
ENVIRONMENT = ("host", "perception", "controller", "scorer", "tcp")


def _edge(event):
    return tuple(event[k] for k in (*IDENTITY, "task", "lineage", "suffix"))


def _identity(scope):
    return tuple(scope[k] for k in IDENTITY)


def _program(pair):
    """Ignore whitespace and comments when checking a claimed independent implementation."""
    return ast.dump(ast.parse(Path(_json(pair["new"])["policy"]).read_text()))


def _pair(edge, pair, key, environment, sources):
    old, new = (_json(pair[k]) for k in ("old", "new"))
    _require(
        old["seed"] == new["seed"] == key and old["task"] == new["task"] == edge["task"],
        "wrong_registered_pair",
    )
    _require(execution_scope(old) == execution_scope(new) == environment, "unmatched_runtime")
    skill = edge["skill"]
    bound = (Path(new["native_run"]) / "source/open-skills" / f"{skill}.py").read_text()
    sources.add(bound)
    _require(len(sources) == 1, "version_reused_for_different_sources")
    result = compare_intervention(
        old,
        new,
        skill=edge["skill"],
        phase=edge["phase"],
        lineage=edge["lineage"],
        tool=edge["tool"],
    )
    _require(
        result.get("host") == environment["host"]
        and result.get("isolated")
        and result.get("fork", {}).get("kind") in {"issued", "identical", "ended"},
        "unmatched_intervention",
    )
    _require(not result["exercised"] or result["suffix"] == edge["suffix"], "wrong_suffix")
    return result


def _certificate(scope, verifier, environment, sources, bindings):
    """Recompute up to two preregistered, five-key independent drafts from native receipts."""
    _require(
        isinstance(verifier, dict)
        and _identity(verifier) == _identity(scope)
        and verifier["environment"] == environment,
        "wrong_certificate_scope",
    )
    _require(
        verifier["lineage"] and verifier["lineage"] not in {e["lineage"] for e in scope["edges"]},
        "verifier_reuses_caller",
    )
    packet = _json(verifier["packet"])
    _require(
        packet["author"] == verifier["author"]
        and packet["author"] != scope["author"]
        and packet["materials"]
        and set(packet["materials"])
        <= {"public_api", "skill_card", "public_library", "public_observation", "own_feedback"}
        and "skill_card" in packet["materials"]
        and _edge(packet) == _edge(verifier),
        "missing_blind_packet",
    )
    keys = verifier["keys"]
    _require(
        len(keys) == len(set(keys)) == 5 and 1 <= len(verifier["drafts"]) <= 2,
        "wrong_verifier_denominator",
    )
    trials = []
    attempts = set(sources)
    for draft in verifier["drafts"]:
        _require(not trials or trials[-1]["verified_count"] < 4, "repeated_successful_draft")
        rows = []
        for pair, key in zip(draft, keys, strict=True):
            if "old" in pair:
                rows.append(_pair(verifier, pair, key, environment, bindings))
                continue
            _require(scope["skill"] == "route_joint", "scoring_requires_control")
            row = _json(pair["new"])
            _require((row["task"], row["seed"]) == (verifier["task"], key), "wrong_verifier_key")
            if row["status"] == "technical_missing":
                rows.append(
                    dict(
                        key=key,
                        after=None,
                        verified=False,
                        protected=False,
                        triggered=False,
                        reason="technical_missing",
                    )
                )
                continue
            bindings.add(
                (Path(row["native_run"]) / "source/open-skills/route_joint.py").read_text()
            )
            _require(execution_scope(row) == environment, "verifier_runtime_mismatch")
            if row["status"] == "zero_actions" and row["steps"] == 0:
                witness = dict(
                    host=environment["host"],
                    key=key,
                    after=None,
                    verified=False,
                    protected=False,
                    triggered=False,
                    reason="zero_actions",
                )
            else:
                witness = verify_action(row, phase=scope["phase"], suffix=verifier["suffix"])
            _require(
                len(bindings) == 1
                and row["task"] == verifier["task"]
                and row["seed"] == key
                and witness.get("host") == environment["host"],
                "wrong_verifier_action",
            )
            rows.append(witness)
        programs = {_program(pair) for pair in draft}
        _require(programs.isdisjoint(attempts), "copied_verifier")
        attempts.update(programs)
        _require(len(programs) == 1, "mixed_verifier_programs")
        safe = all(r["protected"] and r["after"] is not None for r in rows)
        trials.append(
            dict(
                pairs=rows,
                safe=safe,
                task_count=sum(r["after"] is True for r in rows),
                unknown_count=sum(r["after"] is None for r in rows),
                verified_count=sum(
                    r["verified"]
                    if "verified" in r
                    else r["after"]
                    and r["attributable"]
                    and r["triggered"]
                    and all(req["ok"] for req in r["requests"][1:])
                    for r in rows
                ),
            )
        )
    return dict(
        identity={k: scope[k] for k in IDENTITY},
        environment=environment,
        task=verifier["task"],
        suffix=verifier["suffix"],
        author=packet["author"],
        trials=trials,
        status="reproduced"
        if trials[-1]["verified_count"] >= 4 and all(x["safe"] for x in trials)
        else "unverified",
    )


def review_scope(plan, current_environment):
    """Read exact registered call edges and raw pairs. Ignore unrelated skills sharing a caller."""
    scope = plan["scope"]
    environment = plan["environment"]
    result = dict(
        scope=scope,
        environment=environment,
        status="proposal",
        production=False,
        reasons=[],
        pairs=[],
        certificate=None,
    )
    if (
        environment != current_environment
        or not all(environment.get(k) for k in ENVIRONMENT)
        or environment["scorer"] != "vericap-common-ten-v2"
    ):
        result.update(status="revalidation_required", reasons=["environment_changed"])
        return result
    try:
        _require(scope["version"] == VERSIONS[scope["skill"]], "unrecognized_version")
        allowed = {_edge(edge) for edge in scope["edges"]}
        _require(
            len(allowed) == len(scope["edges"])
            and all(edge[:4] == _identity(scope) for edge in allowed),
            "inconsistent_edge_scope",
        )
        matched = set()
        rescues = set()
        kept = set()
        counts = Counter()
        sources = set()
        bindings = set()
        callers = {}
        for edge in plan["studies"]:
            if _edge(edge) not in allowed:
                continue
            _require(
                _edge(edge) not in matched
                and edge["keys"]
                and len(set(edge["keys"])) == len(edge["keys"]),
                "duplicate_edge_or_key",
            )
            matched.add(_edge(edge))
            for key, pair in zip(edge["keys"], edge["pairs"], strict=True):
                row = _pair(edge, pair, key, environment, bindings)
                result["pairs"].append(row)
                program = _program(pair)
                _require(
                    callers.setdefault(program, row["lineage"]) == row["lineage"], "cloned_lineage"
                )
                sources.add(program)
                if row["before"] and not row["after"]:
                    counts["loss"] += 1
                if not row["protected"]:
                    counts["lost_protection"] += 1
                if row["triggered"] and row["attributable"]:
                    counts["issued_change"] += 1
                    if row["after"] and not row["before"]:
                        counts["rescue"] += 1
                        rescues.add((row["lineage"], row["suffix"], row["task"]))
                    if row["before"] and row["after"]:
                        kept.add((row["task"], key))
        _require(matched == allowed, "missing_registered_edge")
        result["counts"] = dict(counts)
        if counts["loss"] or counts["lost_protection"]:
            result.update(status="blocked", reasons=["regression"])
            return result
        if not kept:
            result["reasons"].append("no_old_win_control")
        if not all(len({r[i] for r in rescues}) >= 2 for i in range(3)):
            result["reasons"].append("insufficient_cross_caller_rescues")
        verifier = plan.get("verifier")
        if verifier is None:
            result["reasons"].append("no_independent_verifier")
        else:
            _require(
                any(e[-3] == verifier["task"] and e[-1] == verifier["suffix"] for e in allowed),
                "unregistered_verifier_edge",
            )
            cert = _certificate(scope, verifier, environment, sources, bindings)
            result["certificate"] = cert
            if cert["status"] != "reproduced":
                result["reasons"].append("independent_reproduction_failed")
        if not result["reasons"]:
            result["status"] = "shadow_candidate"
    except (ValueError, TypeError, OSError, KeyError, IndexError) as exc:
        result.update(status="blocked", reasons=[str(exc)])
    return result
