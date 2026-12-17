"""Exercise the comparison worker without a simulator or provider."""

from dataclasses import dataclass
import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def worker(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("vericap_aspire_worker")


def test_freeze_reports_runtime_restriction_on_original_response_line(worker, tmp_path):
    raw, program, diagnostic = (tmp_path / name for name in ("raw.py", "policy.py", "diagnostic.json"))
    raw.write_text("\n```python\nimport os\nresult = True\n```\n", encoding="utf-8")

    assert worker.main(["freeze", str(raw), str(program), "--diagnostic", str(diagnostic)]) == 2

    rejection = json.loads(diagnostic.read_text(encoding="utf-8"))
    assert rejection["kind"] == "static_rejected"
    assert rejection["rule"] == "restricted_python"
    assert (rejection["line"], rejection["column"]) == (3, 1)
    assert rejection["allowed_signatures"]["open_gripper"] == "open_gripper(*, arm='primary')"
    assert not program.exists()


@pytest.mark.parametrize(("contract", "accepted"), [("common", False), ("host", True)])
def test_freeze_uses_actual_host_signature(worker, tmp_path, contract, accepted):
    raw, program, diagnostic = (tmp_path / name for name in ("raw.py", "policy.py", "diagnostic.json"))
    source = "result = localize_object('milk', instance_rank=0)\n"
    raw.write_text(source, encoding="utf-8")

    result = worker.freeze(raw, program, host="vericap", contract=contract,
                           benchmark="robosuite", diagnostic=diagnostic)

    assert result["accepted"] is accepted
    if accepted:
        assert program.read_text(encoding="utf-8") == source
        assert "robosuite.get_controller_metadata" in result["allowed_signatures"]
    else:
        assert result["rule"] == "tool_signature"
        assert result["line"] == 1
        assert "instance_rank" not in result["allowed_signatures"]["localize_object"]


def test_worker_compares_static_layout_in_addition_to_qpos(worker):
    def header(marker):
        return {"qpos": [1], "qvel": [0], "layout_state": {"body_pos": [[marker, 0, 0]]}}

    assert worker.matching_layout(header(1), header(1), tolerance=0)
    assert not worker.matching_layout(header(1), header(2), tolerance=1e-6)


def test_layout_batch_exports_public_and_distinct_private_states(worker, monkeypatch, tmp_path):
    request = tmp_path / "request.json"
    request.write_text(json.dumps({
        "episode": {"benchmark": "robosuite", "suite": "spill_wipe", "task_id": 0},
        "public_seed": 7, "seeds": [8, 9, 10, 11],
    }), encoding="utf-8")
    calls = []

    def reset(directory, episode, *, public):
        assert directory == tmp_path
        assert episode.max_steps == 2000
        assert episode.horizon == 2011
        calls.append((episode.seed, public))
        return {"seed": episode.seed, "qpos": [0], "qvel": [0],
                "layout_state": {"body_pos": [episode.seed // 2]}, "reset_ticks": 0}

    monkeypatch.setattr(worker, "reset_layout", reset)
    worker.layouts(tmp_path, request)

    batch = json.loads((tmp_path / "layouts.json").read_text(encoding="utf-8"))
    assert calls == [(7, True), (8, False), (9, False), (10, False), (11, False)]
    assert batch["reset_count"] == 5
    assert [row["duplicate_of_seed"] for row in batch["entries"]] == [None, 8, None, 10]


def test_journal_records_true_goal_before_continuing_libero_suffix(worker, monkeypatch):
    @dataclass(frozen=True)
    class Context:
        metadata: dict

    class Native:
        timestep = 10
        done = False

        def step(self, action):
            self.timestep += 1
            return "observation", 1, True, {}

    class Adapter:
        def __init__(self, **arguments):
            self.options = arguments
            self.native_env = Native()

        def get_task_context(self):
            return Context({"init_state_index": 12, "init_state_count": 20})

        def get_task_metadata(self):
            return {"seed": 2, "init_state_index": 12, "episode_steps_remaining": 100}

        def reset(self, task, seed):
            return "first-observation"

    episode = worker.Episode(2, 12)
    ticks, issued = [], []
    monkeypatch.setattr(worker, "seed_reset", lambda _: None)
    monkeypatch.setattr(worker, "initial_state", lambda *_: {"goal": False})
    monkeypatch.setattr(worker, "state", lambda _: {"goal": True})
    wrapped = worker.journal_adapter(Adapter, episode, ticks.append, issued.append, None)

    adapter = wrapped(horizon=20)
    assert adapter.options == {"horizon": 1521}
    assert adapter.get_task_context().metadata == {"init_state_count": 20}
    assert adapter.get_task_metadata() == {"episode_steps_remaining": 100}
    assert adapter.reset(("libero_90", 2), 12) == "first-observation"
    assert adapter.native_env.step(np.array([0.5]))[2] is False
    assert issued == [{"action": [0.5], "before_timestep": 10}]
    assert ticks == [{"goal": False}, {"goal": True, "action": [0.5], "internal_timestep": 11, "host_done": True}]


def test_run_episode_dispatches_robosuite_to_its_native_runner(worker, monkeypatch, tmp_path):
    from cap_harness import run

    seen = {}
    episode = worker.Episode(0, 14, benchmark="robosuite", suite="cube_restack", init_mode="saved", max_steps=2000)
    module, name = worker.adapter_type("robosuite")
    base = getattr(module, name)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "outcome.json").write_text('{"steps_executed":0}', encoding="utf-8")

    def invoke(*, vericap_manifest=None, **options):
        seen.update(options)
        assert issubclass(getattr(module, name), base)
        assert getattr(module, name) is not base
        return SimpleNamespace(run_dir=run_dir)

    monkeypatch.setattr(run, "run_program", invoke)
    worker.run_episode(tmp_path, episode, tmp_path / "program.py", False, host="vericap", contract="host")

    assert getattr(module, name) is base
    assert seen["benchmark"] == "robosuite"
    assert seen["suite"] == "cube_restack"
    assert seen["seed"] == 14
    assert seen["max_steps"] == 2000
    assert json.loads((tmp_path / "receipt.json").read_text(encoding="utf-8"))["host"] == "vericap"
