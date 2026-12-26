import importlib
import io
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic

import pytest

ROOT = Path(__file__).resolve().parents[1]
INSTALL = Path(os.environ.get("CAP_HARNESS_INSTALL_ROOT", ROOT)).resolve()
ARCHIVE = INSTALL / "validation-artifacts/vericap-framework-aspire-20261211/aspire"
PAIRED_ARCHIVE = INSTALL / "validation-artifacts/vericap-vs-aspire-300-20261212"


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    return tuple(importlib.import_module(f"vericap_aspire_{part}") for part in ("author", "compare", "public"))


def packet_inputs(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "approved.md").write_text("approved reusable skill\n")
    (source / "private-result.json").write_text('{"independent_success": true}')
    (source / "assets.json").write_text(json.dumps({
        "approved.md": {"media_type": "text/plain", "kind": "shared_skill", "version": "source-v1"},
    }))
    frame = tmp_path / "frame"
    frame.mkdir()
    (frame / "public.json").write_text(json.dumps({
        "instruction": "Hand over the hammer.", "arms": ["primary", "secondary"],
        "camera": "agentview", "camera_names": ["agentview", "robot1_eye_in_hand"],
    }))
    (frame / "agentview.png").write_bytes(b"common public image")
    (frame / "layout.json").write_text('{"seed": 444, "qpos": [9]}')
    return source, frame


def test_frozen_archived_compilation_and_public_rejection(modules, tmp_path, monkeypatch):
    _, compare, _ = modules
    history = sorted((ARCHIVE / "campaign").glob("*/*/*/draft-*/author/raw.py"))
    if not history:
        pytest.skip("historical author raw responses are unavailable")
    registration = compare.read(ARCHIVE / "registration.json")
    aspire = Path(registration["frozen_host_sources"]["aspire"])
    if not (aspire / "cap_harness/runtime.py").is_file():
        aspire = INSTALL.parent / "references/ASPIRE/src"
    if not (aspire / "cap_harness/runtime.py").is_file():
        pytest.skip("locked fa00f0e compiler checkout is unavailable")
    assert compare.git(aspire.parent, "rev-parse", "HEAD") == compare.NATIVE_COMMIT
    hosts = {"aspire": aspire, "vericap": ROOT / "src"}
    python = compare.PYTHON if compare.PYTHON.is_file() else Path(sys.executable)
    outcomes = []
    source, frame = packet_inputs(tmp_path)
    for index, raw in enumerate(history):
        apparent_draft = raw.parent.parent
        arm = apparent_draft.parent.name
        draft = tmp_path / f"draft-{index}"
        verdict = compare.compile_policy(hosts, arm, raw, draft, python=python)
        outcomes.append(verdict["status"])
        assert (draft / "policy.py").is_file() == (apparent_draft / "policy.py").is_file()
        if verdict["status"] == "accepted":
            assert {check["host"] for check in verdict["diagnostics"]} == {"aspire", "vericap"}
            continue
        assert verdict["status"] == "static_rejected"
        rule = verdict["diagnostics"][-1]
        assert rule["line"] > 0 and rule["column"] > 0
        assert rule["rule"] in {"restricted_python", "tool_option"}
        assert "select_grasp" in rule["allowed_signatures"]
        own_author = draft / "author"
        own_author.mkdir()
        (own_author / "raw.py").write_text(raw.read_text())
        campaign = compare.Campaign(tmp_path, {"layouts": {}, "frozen_host_sources": hosts}, None)
        monkeypatch.setattr(campaign, "draft", lambda task, tier, host, number: draft if number == 1 else draft / "second")
        monkeypatch.setattr(campaign, "frame", lambda task: frame)
        monkeypatch.setattr(compare, "describe_static_contract", lambda *_args, **_kwargs: {"allowed_signatures": rule["allowed_signatures"]})
        validation = draft / "validation"
        validation.mkdir()
        compare.save(validation / "row.json", {"arm": arm, "status": "static_rejected"})
        packet = campaign.packet(32, "debug", arm, 2)
        provided = compare.read(packet / "assets.json")
        assert provided["development/static-diagnostic.json"]["kind"] == "static_diagnostic"
        assert compare.read(packet / "development/static-diagnostic.json") == verdict
        assert not any("timeline" in name for name in provided)
        assert "No strategy ran." in (packet / "prompt.txt").read_text()
    assert outcomes.count("accepted") == outcomes.count("static_rejected") == 6


def test_indexed_sources_and_own_trajectory_only(modules, tmp_path):
    _, compare, public = modules
    source, frame = packet_inputs(tmp_path)
    overlay = tmp_path / "overlay"
    overlay.mkdir()
    (overlay / "historical.py").write_text("result = 'authorized prior implementation'\n")
    compare.save(overlay / "assets.json", {"historical.py": {"kind": "shared_source_code", "media_type": "text/plain"}})
    for arm in ("aspire", "vericap"):
        destination = tmp_path / arm / "first" / "public"
        packet = compare.build_author_packet(source, destination, frame, arm, shared_overlay=overlay)
        assert set(compare.read(packet / "assets.json")) == {"approved.md", "historical.py", "target-start.png"}
        assert not (packet / "private-result.json").exists()
        assert not (packet / "layout.json").exists()
        assert "primary, secondary" in (packet / "prompt.txt").read_text()
    previous = tmp_path / "vericap" / "first"
    rows = []
    for number, steps in enumerate((0, 3)):
        native = previous / f"development/key-{number}/native"
        run = native / "runs" / "test"
        calls = run / "trace/calls/call-000001-move-to-pose"
        calls.mkdir(parents=True)
        (run / "source").mkdir()
        (run / "episode").mkdir()
        (run / "source/program.py").write_text("result = 1\n")
        compare.save(run / "source/program-result.json", {
            "error": None, "result": True, "calls": [{"index": 1, "tool": "move_to_pose", "ok": False}],
        })
        compare.save(run / "outcome.json", {"steps_executed": steps + 10, "strategy_steps_executed": steps,
                                           "task_success": False, "termination_reason": "program_completed"})
        compare.save(run / "episode/reset.json", {"observation": {"robot_state": {"qpos": [9], "example": 4}}})
        (run / "episode/steps.jsonl").write_text(json.dumps({
            "step_index": steps + 1, "scoring_only": True, "action": "hidden", "robot_state": {}, "ok": True,
        }) + "\n")
        (run / "trace/events.jsonl").write_text("".join(json.dumps(row) + "\n" for row in (
            {"span_id": "span-000001", "category": "program", "parent_id": None, "name": "move_to_pose",
             "event": "span_start", "simulator_time_s": 0.0},
            {"span_id": "span-000002", "category": "provider", "parent_id": "span-000001", "name": "provider.test",
             "event": "span_start", "simulator_time_s": 0.0},
        )))
        compare.save(calls / "input.json", {"kwargs": {"arm": "primary"}, "init_state_index": 9})
        path = native.parent / "row.json"
        compare.save(path, {"arm": "vericap", "native_run": str(run), "status": "complete",
                            "seed": 630 + number, "common": {"independent_success": True}})
        rows.append(path)
    destination = tmp_path / "vericap" / "second" / "public"
    packet = compare.build_author_packet(source, destination, frame, "vericap",
                                         previous_draft=previous, development_row=rows)
    for number, steps in enumerate((0, 3), 1):
        rollout = packet / f"development/rollout-{number}"
        terminal = compare.read(rollout / "strategy-terminal.json")
        assert terminal["strategy_steps"] == steps
        assert terminal["strategy_status"] == ("moved" if steps else "zero_action")
        assert terminal["first_api_error"]["tool"] == "move_to_pose"
        assert compare.read(rollout / "calls/000001-program.json")["input"] == {"kwargs": {"arm": "primary"}}
        assert compare.read(rollout / "calls/000002-provider.json")["event"]["category"] == "provider"
        assert public.lines(rollout / "robot-ticks.jsonl") == [{"step_index": 0, "robot_state": {"example": 4}}]
        assert "independent_success" not in (rollout / "strategy-terminal.json").read_text()
    with pytest.raises(ValueError, match="another host"):
        compare.build_author_packet(source, tmp_path / "aspire" / "second" / "public", frame, "aspire",
                                    previous_draft=previous, development_row=rows)


def test_host_api_freezes_only_against_its_actual_runtime(modules, tmp_path):
    _, compare, _ = modules
    hosts = {"aspire": tmp_path / "unused-upstream", "vericap": ROOT / "src"}
    raw = tmp_path / "raw.py"
    raw.write_text("result = move_synchronized(targets={})\n")
    options = {"python": compare.PYTHON if compare.PYTHON.is_file() else Path(sys.executable),
               "benchmark": "robosuite", "suite": "two_arm_handover", "task": 0}
    role = compare.describe_static_contract(hosts, "vericap", scope="host", **options)
    assert "move_synchronized" in role["allowed_signatures"]
    checked = compare.make_static_checker(hosts, "vericap", scope="host", **options)(raw.read_text())
    frozen = compare.compile_policy(hosts, "vericap", raw, tmp_path / "frozen", scope="host", **options)
    assert checked == frozen and frozen["status"] == "accepted"
    assert [check["host"] for check in frozen["diagnostics"]] == ["vericap"]
    assert (tmp_path / "frozen/policy.py").read_text() == raw.read_text()
    common = compare.compile_policy(hosts, "vericap", raw, tmp_path / "common", **options)
    assert common["status"] == "static_rejected"
    assert common["diagnostics"][0]["line"] == 1


def test_mcp_public_reads_and_static_preflight_audited(modules, tmp_path, monkeypatch):
    author, _, _ = modules
    source, _ = packet_inputs(tmp_path)
    audit = tmp_path / "tool-calls.jsonl"
    requests = [
        {"id": 1, "method": "tools/call", "params": {"name": "read_text", "arguments": {
            "name": "approved.md", "start_line": 1, "limit": 3,
        }}},
        {"id": 2, "method": "tools/call", "params": {"name": "read_text", "arguments": {
            "name": "private-result.json", "start_line": 1, "limit": 3,
        }}},
        {"id": 3, "method": "tools/call", "params": {"name": "check_python", "arguments": {
            "code": "result = open_gripper()", "host": "untrusted",
        }}},
    ]
    responses = io.StringIO()
    monkeypatch.setattr(sys, "stdin", io.StringIO("\n".join(map(json.dumps, requests))))
    monkeypatch.setattr(sys, "stdout", responses)
    checked = []

    def checker(code):
        checked.append(code)
        return {"status": "accepted", "diagnostics": [{"host": "aspire"}]}

    with TemporaryDirectory(prefix="vericap-author-test-") as directory:
        address = Path(directory) / "compile.sock"
        with author.StaticCheckServer(address, checker) as server:
            thread = Thread(target=server.serve_forever)
            thread.start()
            try:
                author.serve(source, audit, address)
            finally:
                server.shutdown()
                thread.join()
    first, denied, static = map(json.loads, responses.getvalue().splitlines())
    assert first["result"]["content"][0]["text"] == "approved reusable skill"
    assert denied["result"]["isError"]
    assert json.loads(static["result"]["content"][0]["text"])["status"] == "accepted"
    assert checked == ["result = open_gripper()"]
    reads = [json.loads(line) for line in audit.read_text().splitlines()]
    assert [entry["ok"] for entry in reads] == [True, False, True]
    assert reads[0]["returned_lines"] == 1 and reads[0]["version"] == "source-v1"
    assert reads[2]["arguments"] == {}


def test_author_first_launch_failure_and_resume_counted_once(modules, tmp_path, monkeypatch):
    author, compare, _ = modules
    packet, _ = packet_inputs(tmp_path)
    output = tmp_path / "campaign/author"
    attempted = []

    def fail_launch(*args):
        attempted.append(args)
        raise FileNotFoundError("test launch error")

    monkeypatch.setattr(author, "run_author", fail_launch)
    first = author.author(packet, output, None)
    assert (first["model"], first["effort"]) == ("gpt-6.3-astra", "high")
    assert first["status"] == "technical_missing" and first["reason"] == "author_launch_error"
    assert first["process_started"] is False and first["usage"] is None
    assert (output / "started.json").is_file()
    assert first == author.author(packet, output, None)
    assert len(attempted) == 1
    interrupted = tmp_path / "campaign/second/author"
    interrupted.mkdir(parents=True)
    compare.save(interrupted / "started.json", {"model": author.MODEL, "started_utc": compare.now()})
    resumed = author.author(packet, interrupted, None)
    assert resumed["reason"] == "author_interrupted" and resumed["effort"] is None
    assert len(attempted) == 1
    cost = compare.TimeLedger(tmp_path).cost()
    assert cost["counts"]["author"] == 2
    assert cost["counts"]["author_turn"] == 0
    assert cost["author_usage_missing_count"] == 2


def test_v2_camera_contract_rejects_frozen_wipe_and_accepts_corrected_fields(modules, tmp_path):
    author, compare, public = modules
    aspire = INSTALL.parent / "references" / "ASPIRE" / "src"
    hosts = {"aspire": aspire, "vericap": ROOT / "src"}
    options = {"scope": "host", "python": compare.PYTHON if compare.PYTHON.is_file() else Path(sys.executable),
               "benchmark": "robosuite", "suite": "spill_wipe", "task": 0,
               "author_protocol": author.AUTHOR_PROTOCOL_V2}
    source, frame = packet_inputs(tmp_path)
    archive = PAIRED_ARCHIVE / "campaign/spill_wipe-0"
    if not (archive / "vericap/draft-1/author/raw.py").is_file() or not (aspire / "cap_harness/runtime.py").is_file():
        pytest.skip("paired Wipe policy or frozen ASPIRE host unavailable")
    assert compare.git(aspire.parent, "rev-parse", "HEAD") == compare.NATIVE_COMMIT
    for arm, expected_line in {"aspire": 17, "vericap": 6}.items():
        static = compare.describe_static_contract(hosts, arm, **options)
        assert static["public_returns"]["CameraObservation"]["fields"] == public.CAMERA_FIELDS
        packet = compare.build_author_packet(source, tmp_path / arm / "public", frame, arm, scope="host",
                                             static_contract=static, author_protocol=author.AUTHOR_PROTOCOL_V2)
        prompt = (packet / "prompt.txt").read_text()
        assert ".depth_m" in prompt and "submit_python" in prompt and "100 lines" in prompt
        with pytest.raises(ValueError, match="different protocol"):
            compare.build_author_packet(source, packet, frame, arm, scope="host")
        raw = archive / f"{arm}/draft-1/author/raw.py"
        check = compare.make_static_checker(hosts, arm, **options)
        rejected = check(raw.read_text())
        assert rejected["status"] == "static_rejected"
        diagnostic, = rejected["diagnostics"]
        assert (diagnostic["rule"], diagnostic["line"]) == ("public_return_field", expected_line)
        assert ".depth_m" in diagnostic["message"]
        result = compare.compile_policy(hosts, arm, raw, tmp_path / arm / "bad", **options)
        assert result == rejected and not (tmp_path / arm / "bad/policy.py").exists()
        corrected = tmp_path / arm / "corrected.py"
        corrected.write_text(raw.read_text().replace(".depth", ".depth_m"))
        result = compare.compile_policy(hosts, arm, corrected, tmp_path / arm / "good", **options)
        assert result["status"] == "accepted"


def test_v2_public_read_pages_and_explicit_submit(modules, tmp_path, monkeypatch):
    author, _, _ = modules
    source, _ = packet_inputs(tmp_path)
    (source / "approved.md").write_text("".join(f"line {number}\n" for number in range(1, 202)))
    audit = tmp_path / "tool-calls.jsonl"
    accepted = "result = get_robot_state()\n"
    calls = [
        ("read_text", {"name": "approved.md", "limit": 450}),
        ("read_text", {"name": "approved.md", "start_line": 101}),
        ("read_text", {"name": "approved.md", "start_line": 201}),
        ("read_text", {"name": "private-result.json"}),
        ("check_python", {"code": accepted}),
        ("submit_python", {"code": "bad"}),
        ("submit_python", {"code": accepted}),
        ("submit_python", {"code": accepted}),
        ("submit_python", {"code": "result = True"}),
    ]
    requests = [{"id": index, "method": "tools/call", "params": {"name": tool, "arguments": args}}
                for index, (tool, args) in enumerate(calls)]
    responses = io.StringIO()
    monkeypatch.setattr(sys, "stdin", io.StringIO("\n".join(map(json.dumps, requests))))
    monkeypatch.setattr(sys, "stdout", responses)
    seen = []

    def checker(code):
        assert not (tmp_path / "submission.json").exists()
        seen.append(code)
        return {"status": "static_rejected" if code == "bad" else "accepted", "diagnostics": []}

    with TemporaryDirectory(prefix="vericap-author-v2-test-") as directory:
        submission = author.CandidateSubmission(tmp_path, "same-attempt", monotonic() + 5)
        with author.static_broker(Path(directory), checker, submission) as address:
            author.serve(source, audit, address, author.AUTHOR_PROTOCOL_V2)
    results = [json.loads(line)["result"] for line in responses.getvalue().splitlines()]
    assert [result["structuredContent"] for result in results[:3]] == [
        {"start_line": 1, "returned_lines": 100, "next_start_line": 101},
        {"start_line": 101, "returned_lines": 100, "next_start_line": 201},
        {"start_line": 201, "returned_lines": 1, "next_start_line": None},
    ]
    assert results[0]["content"][0]["text"].splitlines()[-1] == "line 100"
    assert results[3]["isError"]
    checked, rejected, submitted, repeated, replaced = [json.loads(result["content"][0]["text"]) for result in results[4:]]
    assert [read["status"] for read in (checked, rejected, submitted, repeated, replaced)] == [
        "accepted", "static_rejected", "submitted", "submitted", "already_submitted",
    ]
    assert submitted == repeated
    assert seen == [accepted, "bad", accepted]
    assert "code" not in submitted["receipt"] and author.read(tmp_path / "submission.json")["code"] == accepted
    records = [json.loads(line) for line in audit.read_text().splitlines()]
    assert records[0]["next_start_line"] == 101
    assert records[6]["arguments"] == {} and records[6]["receipt"] == submitted["receipt"]


def test_v2_compiler_finishing_after_deadline_cannot_submit(modules, tmp_path, monkeypatch):
    author, _, _ = modules
    clock = iter((9, 11))
    monkeypatch.setattr(author, "monotonic", lambda: next(clock))
    submitted = author.CandidateSubmission(tmp_path, "same-attempt", 10)
    assert submitted.submit("result = 1\n", lambda _: {"status": "accepted"})["status"] == "submission_deadline"
    assert not (tmp_path / "submission.json").exists()


@pytest.mark.parametrize("submitted", [False, True])
def test_v2_timeout_keeps_only_in_time_explicit_submission(modules, tmp_path, monkeypatch, submitted):
    author, compare, _ = modules
    source, _ = packet_inputs(tmp_path)
    index = author.read(source / "assets.json")
    index["static-contract.json"] = {"media_type": "text/plain", "author_protocol": author.AUTHOR_PROTOCOL_V2}
    compare.save(source / "assets.json", index)
    compare.save(source / "static-contract.json", {"author_protocol": author.AUTHOR_PROTOCOL_V2})
    output = tmp_path / "attempt"
    code = "result = get_robot_state()\n"

    def timed_out(packet, output, auth, entries, checker, state, marker, deadline):
        assert checker(code)["status"] == "accepted"
        (output / "reply").mkdir()
        (output / "reply/final-message.txt").write_text("result = 'last model message'\n")
        (output / "events.jsonl").write_text('{"type":"turn.started"}\n')
        if submitted:
            submission = author.CandidateSubmission(output, state["started_utc"], deadline)
            assert submission.submit(code, checker)["status"] == "submitted"
        state.update(pid=123, returncode=-9, reason="author_wall_limit")

    monkeypatch.setattr(author, "run_author", timed_out)
    options = {"static_check": lambda _: {"status": "accepted"}, "author_protocol": author.AUTHOR_PROTOCOL_V2}
    attempt = author.author(source, output, None, **options)
    assert attempt["accepted_response"] is submitted
    assert attempt["status"] == ("candidate_submitted" if submitted else "technical_missing")
    assert attempt["reason"] == "author_wall_limit" and attempt["ended_turns"] == 0
    assert (output / "raw.py").is_file() is submitted
    if submitted:
        assert (output / "raw.py").read_text() == code and attempt["submission"]["seconds_remaining"] > 0
    assert author.author(source, output, None, **options) == attempt
