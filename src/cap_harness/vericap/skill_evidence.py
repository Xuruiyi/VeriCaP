"""Reconstruct versioned skill decisions from the recorded program, requests and issued controls."""

from __future__ import annotations

import ast
import json
from pathlib import Path

from cap_harness.call_trace import read_calls

from .learning import first_change, native_complete, read_control, valid_successor, verdict, viable
from .open_skills import ranking

SWITCHES = {
    ("palm_clearance", "approach"): "apply_score",
    ("route_joint", "carry"): "track_carry",
    ("route_joint", "entry"): "track_entry",
}
VERSIONS = {"palm_clearance": "geometry-v2", "route_joint": "suffix-v3"}


def _json(path):
    return json.loads(Path(path).read_text())


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _program(source, skill, switch, enabled):
    """Normalize just one registered intervention in a skill call."""
    tree = ast.parse(source)
    toggles = []
    for call in ast.walk(tree):
        if (
            isinstance(call, ast.Call)
            and getattr(call.func, "id", None) == "vericap_skill"
            and call.args
            and getattr(call.args[0], "value", None) == skill
        ):
            toggles.extend(k for k in call.keywords if k.arg == switch)
    _require(
        len(toggles) == 1 and getattr(toggles[0].value, "value", None) is enabled,
        "unregistered_switch",
    )
    toggles[0].value = ast.Constant(False)
    return ast.dump(tree)


def _trace(run):
    """Join trace events by span, retaining nested public calls and their parents."""
    records = read_calls(run)
    starts = {}
    out = []
    with (run / "trace/events.jsonl").open() as stream:
        for line in stream:
            e = json.loads(line)
            name = e["name"]
            if e["category"] != "program" or name not in {
                "move_to_joints",
                "move_to_pose",
                "vericap_skill",
                "solve_ik",
            }:
                continue
            idx = e["span_id"]
            tick = round(e["simulator_time_s"] * 20)
            if e["event"] == "span_start":
                starts[idx] = tick
                continue
            key = "call-" + idx.split("-")[-1] + "-" + name.replace("_", "-")
            record = records[key]
            out.append(
                dict(
                    name=name,
                    span=idx,
                    parent=e["parent_id"],
                    start=starts.pop(idx),
                    end=tick,
                    request_id=key,
                    ok=e["ok"],
                    args=record["input"]["args"],
                    kwargs=record["input"]["kwargs"],
                    output=record.get("output"),
                )
            )
    _require(not starts, "incomplete_spans")
    return out


def execution_scope(row):
    run = Path(row["native_run"])
    native = Path(row["native_journal"]).parent
    receipt = _json(native / "receipt.json")
    _require(
        receipt["run"] == str(run) and receipt["episode"]["seed"] == row["seed"],
        "wrong_runtime_receipt",
    )
    with Path(row["native_journal"]).open() as f:
        controller = json.loads(f.readline())["controller"]
    git = _json(run / "source/provenance.json")["harness_git"]
    _require(git["commit"] and git["dirty"] is False, "unfrozen_host")
    return dict(
        host=git["commit"],
        tcp=receipt["tool_profile"],
        perception=_json(run / "source/dependency-lock.json")["dependencies"]["sam3"]["commit"],
        controller=controller["controller"],
        scorer=row["common"]["scoring_protocol"],
    )


def _source(row):
    run = Path(row["native_run"])
    source = run / "source"
    score = _json(row["independent_receipt"])
    ep = score["episode"]
    _require(
        score == row["common"]
        and score["native_run"] == str(run)
        and score["replay_status"] == "complete"
        and score["initial_layout_matches"] is True
        and score["strategy_steps"] == row["steps"]
        and type(verdict(row)) is bool
        and ep["seed"] == row["seed"]
        and f"{ep['suite']}-{ep['task_id']}" == row["task"]
        and score["scoring_protocol"] == "vericap-common-ten-v2"
        and run.is_relative_to(Path(row["native_journal"]).parent / "runs"),
        "receipt_mismatch",
    )
    public = _json(source / "vericap.json")
    versions = _json(source / "open-skills/versions.json")
    _require(
        row["library"]["calls"] == public["skill_calls"]
        and row["library"]["versions"] == versions == public["skill_versions"],
        "skill_log_mismatch",
    )
    program = (source / "program.py").read_text()
    _require(Path(row["policy"]).read_text() == program, "policy_mismatch")
    git = _json(source / "provenance.json")["harness_git"]
    _require(git["commit"] and git["dirty"] is False, "unfrozen_host")
    return (
        git["commit"],
        program,
        {
            name: (version, (source / "open-skills" / f"{name}.py").read_text())
            for name, version in versions.items()
        },
    )


def _palm(row, trace, tick, enabled):
    choices = [
        e
        for e in row["library"]["calls"]
        if e["name"] == "palm_clearance"
        and "decision" in e
        and e["decision"].get("request_step", tick) < tick
    ]
    _require(choices, "no_consumed_choice")
    event = choices[-1]
    d = event["decision"]
    ident, selected = d["choice_id"], d["selected"]
    starts = [e for e in trace if e["name"] == "vericap_skill" and e["args"][0] == "palm_clearance"]
    batches = [
        e for e in starts if isinstance(e["output"], dict) and e["output"].get("choice_id") == ident
    ]
    taken = [e for e in starts if e["kwargs"].get("consume") == ident]
    _require(len(batches) == len(taken) == 1, "choice_not_unique")
    batch, use = batches[0], taken[0]
    scores = [s for s in row["library"]["calls"] if s.get("choice_id") == ident]
    values = [s["score"] for s in scores]
    ids = [s["output_id"] for s in scores]
    result = batch["output"]
    _require(
        all(
            s["returned"]
            and s["start_step"] == s["end_step"] == batch["start"]
            and s["version"] == VERSIONS["palm_clearance"]
            and s["phase"] == "approach"
            and s["suffix"] == event["suffix"]
            and s["name"] == "palm_clearance"
            for s in scores
        )
        and batch["args"][3:] == ["approach", event["suffix"]]
        and len(batch["args"][1]) == len(scores) == len(set(ids))
        and values == result["scores"]
        and ids == result["outputs"] == d["outputs"]
        and ids[selected] == d["selected_output"]
        and d["applied"] is enabled
        and batch["kwargs"]["apply_score"] is enabled
        and batch["kwargs"].get("retry", 0) == d["retry"]
        and d["before"] == ranking(values, False, d["retry"])
        and result["order"] == d["order"] == ranking(values, enabled, d["retry"]),
        "ranking_receipt_mismatch",
    )
    start = d["request_step"]
    motions = [
        m
        for m in trace
        if m["name"] in ("move_to_pose", "move_to_joints")
        and m["start"] == start
        and m["start"] < tick <= m["end"]
    ]
    _require(len(motions) == 1, "fork_outside_consuming_request")
    motion = motions[0]
    pose = batch["args"][1][selected][0]
    target = motion["args"][0]
    _require(
        use["kwargs"]["selected"] == selected
        and use["start"] == use["end"] == start
        and use["kwargs"]["target"] == use["output"] == target
        and batch["span"] < use["span"] < motion["span"],
        "unlinked_consumer",
    )
    if motion["name"] == "move_to_pose":
        _require(pose == target, "wrong_pose")
    else:
        _require(
            any(
                k["name"] == "solve_ik"
                and batch["span"] < k["span"] < use["span"]
                and k["args"][0] == pose
                and k["ok"]
                and k["output"]["joint_positions"] == target
                for k in trace
            ),
            "unlinked_ik",
        )
    evidence = dict(
        output_id=ids[selected],
        choice_id=ident,
        selected=selected,
        before=d["before"],
        order=d["order"],
        scores=values,
        pose=pose,
        batch_id=batch["request_id"],
        consumer_id=use["request_id"],
    )
    return event["suffix"], motion, (ident, batch["args"], values, d["retry"]), evidence


def _route(row, trace, tick, phase, enabled):
    edges = [
        e
        for e in row["library"]["calls"]
        if e["name"] == "route_joint"
        and e["phase"] == phase
        and e["returned"]
        and e["start_step"] < tick <= e["end_step"]
    ]
    _require(len(edges) == 1, "fork_outside_phase")
    edge = edges[0]
    moves = [m for m in trace if m["name"] == "move_to_joints" and m["start"] < tick <= m["end"]]
    _require(len(moves) == 1, "ambiguous_joint_motion")
    motion = moves[0]
    parents = [e for e in trace if e["name"] == "vericap_skill" and e["span"] == motion["parent"]]
    _require(len(parents) == 1, "missing_parent_span")
    call = parents[0]
    switch = SWITCHES["route_joint", phase]
    kw = motion["kwargs"]
    fields = (
        "name",
        "target",
        "tolerance",
        "nominal",
        "remaining",
        "arm",
        "phase",
        "suffix",
        "reserve",
    )
    args = dict(zip(fields, call["args"])) | call["kwargs"]
    normalized = [args[f] for f in fields]
    _require(
        normalized
        == [
            "route_joint",
            motion["args"][0],
            kw["tolerance"],
            edge["nominal"],
            edge["remaining"],
            kw["arm"],
            phase,
            edge["suffix"],
            edge["reserve"],
        ]
        and call["kwargs"][switch] is edge[switch] is kw["track_path"] is enabled
        and edge["version"] == VERSIONS["route_joint"]
        and call["start"] == edge["start_step"] == motion["start"]
        and call["end"] == edge["end_step"] == motion["end"]
        and call["end"] - call["start"] == motion["output"]["steps_executed"]
        and 0 < kw["max_steps"] <= edge["remaining"] - edge["reserve"]
        and edge["remaining"] <= row["common"]["episode"]["max_steps"] - edge["start_step"],
        "unlinked_tracking",
    )
    return (
        edge["suffix"],
        motion,
        normalized,
        dict(parent_id=call["request_id"], tracking=enabled),
    )


def compare_intervention(old, new, *, skill, phase, lineage, tool="parallel_jaw"):
    """Report an isolated issued fork only if the decision and request agree on both arms."""
    switch = SWITCHES[skill, phase]
    events = [
        e
        for e in (new.get("library") or {}).get("calls", [])
        if e["name"] == skill and e.get("phase") == phase and e.get("returned")
    ]
    suffixes = {e["suffix"] for e in events}
    result = dict(
        task=new["task"],
        key=new["seed"],
        skill=skill,
        version=VERSIONS[skill],
        phase=phase,
        tool=tool,
        lineage=lineage,
        before=verdict(old),
        after=verdict(new),
        exercised=len(events),
        consumed=sum("selected" in e.get("decision", {}) for e in events),
        triggered=False,
        attributable=False,
        protected=False,
        suffix=next(iter(suffixes)) if len(suffixes) == 1 else None,
    )
    try:
        _require(tool == "parallel_jaw" and lineage, "unsupported_scope")
        _require(all(native_complete(r) for r in (old, new)), "incomplete_pair")
        _require(execution_scope(old) == execution_scope(new), "different_runtime")
        h0, p0, s0 = _source(old)
        h1, p1, s1 = _source(new)
        _require(
            h0 == h1
            and s0 == s1
            and s0[skill][0] == VERSIONS[skill]
            and old["common"]["episode"] == new["common"]["episode"]
            and old["common"]["declaration"] == new["common"]["declaration"],
            "scope_mismatch",
        )
        result["host"] = h0
        result["protected"] = valid_successor(old, new)
        fork = result["fork"] = first_change(old, new)
        _require(
            _program(p0, skill, switch, False) == _program(p1, skill, switch, True),
            "multiple_program_changes",
        )
        result["isolated"] = True
        _require(fork["kind"] == "issued", fork["kind"])
        tick = fork["tick"]
        pair = []
        for enabled, row in enumerate((old, new)):
            trace = _trace(Path(row["native_run"]))
            if skill == "palm_clearance":
                pair.append(_palm(row, trace, tick, bool(enabled)))
            else:
                pair.append(_route(row, trace, tick, phase, bool(enabled)))
        (left, a, inputs, x), (right, b, other, y) = pair
        _require(left == right == result["suffix"] and inputs == other, "different_inputs")
        _require(
            a["name"] == b["name"]
            and a["start"] == b["start"]
            and {k: v for k, v in a["kwargs"].items() if k != "track_path"}
            == {k: v for k, v in b["kwargs"].items() if k != "track_path"},
            "different_budget_or_tool",
        )
        result["requests"] = [
            link
            | dict(
                request_id=req["request_id"],
                issued_range=[req["start"] + 1, req["end"]],
                cap=req["kwargs"]["max_steps"],
                ok=req["ok"],
                target=req["args"][0],
            )
            for req, link in ((a, x), (b, y))
        ]
        if skill == "palm_clearance":
            _require(a["kwargs"] == b["kwargs"], "different_motion_switch")
            _require(
                x["order"] != y["order"]
                and x["selected"] != y["selected"]
                and a["args"] != b["args"],
                "no_decision_effect",
            )
        result.update(triggered=True, attributable=True, reason="isolated_issued_change")
    except (KeyError, ValueError, OSError, IndexError, TypeError, SyntaxError) as exc:
        result["reason"] = str(exc)
    return result


def verify_action(row, *, phase, suffix="narrow_slot"):
    """Witness an independently rewritten tracking caller, without inferring a treatment effect."""
    result = dict(
        skill="route_joint",
        version=VERSIONS["route_joint"],
        task=row["task"],
        key=row["seed"],
        phase=phase,
        suffix=suffix,
        after=verdict(row),
        triggered=False,
        verified=False,
        attributable=False,
        protected=False,
        requests=[],
    )
    try:
        host, _, library = _source(row)
        result.update(host=host, protected=viable(row))
        _require(library["route_joint"][0] == VERSIONS["route_joint"], "wrong_action_version")
        actions, _ = read_control(row)
        trace = _trace(Path(row["native_run"]))
        for call in row["library"]["calls"]:
            if (
                call["name"] != "route_joint"
                or call["phase"] != phase
                or call["suffix"] != suffix
                or not call["returned"]
                or call["start_step"] == call["end_step"]
            ):
                continue
            _, motion, _, link = _route(row, trace, call["start_step"] + 1, phase, True)
            start, end = motion["start"], motion["end"]
            _require(0 <= start < end <= len(actions), "invalid_issued_range")
            result["requests"].append(
                link
                | dict(
                    request_id=motion["request_id"],
                    issued_range=[start + 1, end],
                    cap=motion["kwargs"]["max_steps"],
                    ok=motion["ok"],
                )
            )
        result["triggered"] = bool(result["requests"])
        result["verified"] = bool(
            result["triggered"]
            and result["protected"]
            and result["after"]
            and all(r["ok"] for r in result["requests"])
        )
    except (ValueError, OSError, KeyError, TypeError, IndexError) as exc:
        result["reason"] = str(exc)
    return result
