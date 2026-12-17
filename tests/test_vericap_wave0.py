from dataclasses import replace
import io
import json
from pathlib import Path
import subprocess
import tarfile
from types import SimpleNamespace

import numpy as np
import pytest

from cap_harness.cli import main
from cap_harness.contracts import (
    ArmCommand,
    CameraObservation,
    Observation,
    Pose,
    RobotAction,
    RobotState,
    StepResult,
)
from cap_harness.robosuite import adapter as robosuite_adapter
from cap_harness.robosuite import registry as robosuite_registry
import cap_harness.run as run_module
from cap_harness.vericap import wave0


@pytest.fixture(scope="module")
def frozen(tmp_path_factory):
    checkout = tmp_path_factory.mktemp("wave0-source")
    root = Path(__file__).resolve().parents[1]
    archive = subprocess.run(
        ["git", "archive", wave0.WAVE0_COMMIT, "src/cap_harness", "configs/vericap", str(wave0.WAVE0_PROGRAM)],
        cwd=root, capture_output=True,
    )
    if archive.returncode:
        pytest.skip("frozen Wave 0 commit is unavailable in this checkout")
    with tarfile.open(fileobj=io.BytesIO(archive.stdout)) as snapshot:
        for member in snapshot.getmembers():
            if member.isfile():
                target = checkout / member.name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(snapshot.extractfile(member).read())
    return checkout


@pytest.mark.parametrize(
    ("benchmark", "suite", "task", "role", "first_stage"),
    (("libero-pro", "libero_goal", 2, "bottle", "lift_bottle"),
     ("robosuite", "pick_place_single", 0, "carton", "lift_carton")),
)
def test_wave0_cli_uses_frozen_caller_and_records_native_step(
    frozen, tmp_path, monkeypatch, benchmark, suite, task, role, first_stage,
):
    monkeypatch.setattr(wave0, "wave0_checkout", lambda path: path)
    program = frozen / wave0.WAVE0_PROGRAM
    scope = f"{benchmark}:{suite}:{task}"
    binding = wave0.bind_wave0(frozen, scope, program)
    assert binding.api is not run_module.CapApi
    assert binding.contract_session.__module__.startswith("cap_harness._wave0_policy_")

    class Audit:
        def __init__(self, adapter, declaration):
            assert declaration is binding.audit_declaration
            assert declaration["audit"]["bodies"][role]

        def after_step(self, step):
            assert step == 1

        def mark(self, boundary, step):
            pass

        def report(self):
            return {"protocol_success": False}

    monkeypatch.setattr(wave0, "bind_wave0", lambda *args: replace(binding, contract_audit=Audit))

    def first_stage_motion(session, stage):
        assert stage["name"] == first_stage and stage["role"] == role
        action = RobotAction({"primary": ArmCommand("joint_position", np.ones(7), 1.0)})
        assert session.call("step", action).ok
        return session.fail("test", "stop_after_one_step")

    monkeypatch.setattr(binding.contract_session, "pick", first_stage_motion)

    class Adapter:
        def __init__(self, *, run_observer, **kwargs):
            self.recorder = run_observer
            self.data = SimpleNamespace(qpos=np.zeros(7), qvel=np.zeros(7))
            host = SimpleNamespace(robots=(), sim=SimpleNamespace(data=self.data))
            self.native_env = SimpleNamespace(env=host) if benchmark == "libero-pro" else host

        def get_robot_state(self):
            pose = Pose(np.zeros(3), (1., 0., 0., 0.), "robot_base")
            return RobotState(self.data.qpos, self.data.qvel, pose, 1.0, "robot_base")

        def observation(self):
            camera = CameraObservation(
                np.zeros((2, 2, 3), dtype=np.uint8), np.ones((2, 2)), np.eye(3),
                "agentview", Pose(np.zeros(3), (1., 0., 0., 0.), "robot_base"),
            )
            return Observation({"agentview": camera}, self.get_robot_state())

        def reset(self, metadata, seed):
            self.recorder.on_reset(self.observation(), {"suite": metadata.suite_name, "seed": seed})

        def check_success(self):
            return False

        def close(self):
            pass

        def step(self, action):
            self.recorder.before_step(action)
            native = np.ones(8)
            self.recorder.native_action("issued", 1, native)
            self.data.qpos[:] = action.arms["primary"].target
            self.recorder.native_action("returned", 1, native)
            result = StepResult(ok=True, observation=self.observation())
            self.recorder.record_native_result(result, 1, native)
            self.recorder.after_step(action, result)
            return result

    metadata = SimpleNamespace(suite_name=suite, task_id=task, task_name="test")
    registry = lambda: SimpleNamespace(resolve=lambda *_: metadata)
    monkeypatch.setattr(run_module, "LiberoSuiteRegistry", registry)
    monkeypatch.setattr(run_module, "LiberoAdapter", Adapter)
    monkeypatch.setattr(robosuite_registry, "RobosuiteTaskRegistry", registry)
    monkeypatch.setattr(robosuite_adapter, "RobosuiteAdapter", Adapter)
    output = tmp_path / "runs"
    assert main([
        "run", "--benchmark", benchmark, "--suite", suite, "--task-id", str(task), "--seed", "1",
        "--program", str(program), "--output-root", str(output), "--no-videos", "--capture-profile", "slim_eval",
        "--vericap-wave0-checkout", str(frozen),
    ]) == 0
    run_dir = next(output.rglob("outcome.json")).parent
    receipt = json.loads((run_dir / "source/vericap.json").read_text())
    assert receipt["protocol"] == "stage-dag-v1"
    assert receipt["manifest"]["scope"] == scope
    assert receipt["stages"][0] == {"event": "stage_started", "stage": first_stage, "step": 0}
    assert json.loads((run_dir / "source/wave0-binding.json").read_text())["action_commit"] == wave0.WAVE0_COMMIT
    state = json.loads((run_dir / "evaluation/replay-state.json").read_text())
    assert state["initial"]["qpos"] == [0.] * 7
    assert state["stop"]["qpos"] == [1.] * 7
    events = (run_dir / "episode/native-actions.jsonl").read_text().splitlines()
    assert [json.loads(event)["phase"] for event in events] == ["issued", "returned", "observation_ready"]


def test_wave0_binding_rejects_changed_caller(frozen, tmp_path, monkeypatch):
    monkeypatch.setattr(wave0, "wave0_checkout", lambda path: path)
    altered = tmp_path / "program.py"
    altered.write_text('result = vericap_run("bounded")\n')
    with pytest.raises(ValueError, match=r"requires the frozen stage2a_contract\.py caller"):
        wave0.bind_wave0(frozen, "libero-pro:libero_90:8", altered)
