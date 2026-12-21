"""Admission and evidence checks for a new, separately registered engine."""

from contextlib import ExitStack
import json
import os
import subprocess
import sys

import numpy as np
import pytest
import vericap_codex_author as author
import vericap_program_pilot as pilot

from cap_harness.vericap.programs.author_backend import AuthorAttemptError


@pytest.mark.parametrize("recovery", (False, True))
@pytest.mark.parametrize("retired", list(author.RETIRED_INPUTS.items()))
@pytest.mark.parametrize("which", (0, 1))
def test_both_retired_deliveries_are_blocked_before_login(
    tmp_path, monkeypatch, recovery, retired, which
):
    monkeypatch.setattr(author, "JOURNAL", tmp_path)
    monkeypatch.setattr(author, "sandbox", lambda *_a: pytest.fail("private login accessed"))
    digests = ["other-request", "other-view"]
    digests[which] = retired[which]
    monkeypatch.setattr(author, "sha256_bytes", lambda _: digests.pop(0))
    client = author.CodexAuthor(recovery_only=recovery)
    with pytest.raises(AuthorAttemptError, match="retired"):
        client.generate({"turn": int(recovery)}, np.zeros((3, 3, 3)))
    assert client.sent == 0 and not list(tmp_path.iterdir())


def _start(i, purpose="recovery"):
    return dict(
        phase="started",
        status="started",
        purpose=purpose,
        attempt_id=str(i),
        request_sha256=f"r{i}",
        view_sha256=f"v{i}",
        turn=1,
        attempt_number=1,
    )


def _previous_ledger(tmp_path):
    if author.PREVIOUS.is_file():
        return author.PREVIOUS
    path = tmp_path / "previous-attempts.jsonl"
    retired = list(author.RETIRED_INPUTS.items())
    rows = []
    entries = [
        ("2b096ac75c5243e8b46d9999c376c3c4", retired[0][0], retired[0][1], "failed", True),
        ("prior-1", retired[1][0], retired[1][1], "interrupted", True),
        ("prior-2", "req-2", "view-2", "failed", False),
        ("prior-3", "req-3", "view-3", "succeeded", False),
        ("prior-4", "req-4", "view-4", "succeeded", False),
        ("prior-5", "req-5", "view-5", "succeeded", False),
    ]
    for aid, req, view, status, uncertain in entries:
        base = dict(attempt_id=aid, request_sha256=req, view_sha256=view, turn=1, attempt_number=1)
        rows.append(dict(base, phase="started", status="started"))
        rows.append(dict(base, phase="finished", status=status, delivery_uncertain=uncertain))
    path.write_text("\n".join(map(json.dumps, rows)) + "\n", encoding="utf-8")
    return path


def test_new_ledger_retains_history_and_charges_only_recovery(tmp_path):
    closed = tmp_path / "old"
    current = tmp_path / "new"
    history = _previous_ledger(tmp_path).read_bytes()
    closed.write_bytes(history)
    for i, purpose in enumerate(("episode", "recovery", "episode", "recovery")):
        start = _start(i, purpose)
        author.book(current, start, previous=closed)
        with pytest.raises(AuthorAttemptError, match="incomplete"):
            author.book(current, _start(i + 1), previous=closed)
        with pytest.raises(AuthorAttemptError, match="mismatch"):
            author.book(
                current, dict(start, phase="finished", view_sha256="changed"), previous=closed
            )
        author.book(current, dict(start, phase="finished", status="succeeded"), previous=closed)
    with pytest.raises(AuthorAttemptError, match="stopped"):
        author.book(current, _start(4), previous=closed)
    assert len(current.read_text().splitlines()) == 8
    assert closed.read_bytes() == history
    with pytest.raises(AuthorAttemptError, match="read-only"):
        author.book(closed, _start(4), previous=closed)


def test_delivery_unknown_blocks_other_batches_and_arms(tmp_path):
    previous = _previous_ledger(tmp_path)
    current = tmp_path / "active"
    a = _start(0, "episode")
    author.book(current, a, previous=previous)
    author.book(
        current,
        dict(a, phase="finished", status="failed", delivery_uncertain=True),
        previous=previous,
    )
    for purpose in ("episode", "recovery"):
        with pytest.raises(AuthorAttemptError, match="stopped"):
            author.book(current, _start(1, purpose), previous=previous)


@pytest.mark.parametrize("returncode", (0, 17))
def test_receive_service_receipt_before_process_exit(tmp_path, returncode):
    journal = tmp_path / "stream.jsonl"
    thread = "c63c81c1-9b01-41cf-8cef-31271982d701"
    events = [
        dict(type="thread.started", thread_id=thread),
        dict(type="turn.started"),
        dict(type="item.completed", item=dict(type="agent_message", id="1", text="private")),
        dict(type="turn.completed", usage={"input_tokens": 14, "output_tokens": 7}),
    ]
    code = (
        "import pathlib,sys,time\n"
        "print(sys.stdin.read(),end='',flush=True)\n"
        "p=pathlib.Path(sys.argv[1])\n"
        "end=time.monotonic()+3\n"
        "while 'turn.completed' not in p.read_text():\n"
        "    if time.monotonic()>end: sys.exit(99)\n"
        f"sys.exit({returncode})\n"
    )
    payload = ("\n".join(map(json.dumps, events)) + "\n").encode()
    args = [sys.executable, "-B", "-c", code, str(journal)]
    if returncode:
        with pytest.raises(subprocess.CalledProcessError) as exc:
            author._submit(args, payload, journal)
        assert exc.value.returncode == returncode
        assert exc.value.stdout == payload
    else:
        assert author._submit(args, payload, journal).stdout == payload
    actual = list(map(json.loads, journal.read_text().splitlines()))
    assert actual == [events[0], events[1], events[3]]
    assert "private" not in journal.read_text()


def test_lane_survives_launcher_exit_without_admitting_fourth(tmp_path, monkeypatch):
    monkeypatch.setattr(pilot, "BASE", tmp_path)
    code = """import sys
from pathlib import Path
import vericap_program_pilot as p
p.BASE=Path(sys.argv[1])
with p.development_lane(inherited=sys.argv[2]):
    print('acquired',flush=True)
    sys.stdin.readline()
"""
    with ExitStack() as stack:
        for _ in range(2):
            stack.enter_context(pilot.development_lane())
        with pilot.development_lane() as lane:
            proc = subprocess.Popen(
                [sys.executable, "-B", "-c", code, str(tmp_path), str(lane)],
                pass_fds=(lane,),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
                env=dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path)),
            )
        try:
            assert proc.stdout.readline().strip() == "acquired"
            with pytest.raises(RuntimeError, match="no free development lane"):
                pilot.run(tmp_path / "blocked", dict(rows=[]), 1)
            assert not (tmp_path / "blocked").exists()
        finally:
            proc.communicate(input="done\n", timeout=10)
        assert proc.returncode == 0
        with pilot.development_lane() as lane:
            assert os.fstat(lane)


@pytest.mark.parametrize("jobs", (True, 0, 9))
def test_no_dispatch_on_oversized_or_invalid_lane(tmp_path, jobs):
    with pytest.raises(ValueError, match="1 to 8"):
        pilot.run(tmp_path, dict(rows=[]), jobs)


def test_engine_change_requires_new_registration(tmp_path):
    import mujoco

    row = dict(case="a", slot=0)
    plan = dict(mujoco_version=mujoco.mj_versionString())
    meta = pilot._slot_identity_meta(tmp_path, plan, row, "v5")
    assert meta["mujoco_version"] == mujoco.__version__
    with pytest.raises(ValueError, match="runtime"):
        pilot._slot_identity_meta(tmp_path, dict(mujoco_version="other"), row, "v5")
