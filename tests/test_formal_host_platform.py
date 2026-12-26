"""Exercise the signed development routing layer with a two-process substitute."""
import json
import sys
from types import SimpleNamespace

import pytest
from vericap_platform_design import parameters
from vericap_r12_design import r12_bench
import vericap_r12_host as host
import vericap_subscription_panel as subscription


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    base = tmp_path / "panels"
    panel = base / "r15_synthetic"
    code = panel / "code"
    code.mkdir(parents=True)
    (code / "stub.py").write_text("# not a runnable worker")
    (panel / "admitted.json").write_text("{}")
    snap = host.compute_snapshot_digest(code)
    lock = dict(stage="5-initial", channel="codex_subscription", platform_audit="substeps-v1",
                platforms=r12_bench(), snapshot=snap)
    monkeypatch.setattr(host, "BASE", base)
    monkeypatch.setenv("OPENAI_API_KEY", "fake-must-not-be-forwarded")
    monkeypatch.setenv("VERICAP_AUTH_TRUST_KEY_PATH", "not-a-credential")
    called = []
    config = dict(passed=True, unavailable=False, phase_fail="")

    def check(path, case, cfg, expected):
        assert path == host.platform_case_path(panel, case)
        assert expected == snap and cfg == parameters(lock["platforms"], case)
        return {} if config["unavailable"] else {"passed": config["passed"]}

    monkeypatch.setitem(sys.modules, "cap_harness.external.platform_replay", SimpleNamespace(verify_substeps=check))

    def substitute(cmd, *, env, pass_fds, **kwargs):
        phase = cmd[-1]
        called.append(phase)
        assert all(k not in env for k in ("VERICAP_AUTH_TRUST_KEY_PATH", "OPENAI_API_KEY"))
        assert pass_fds == (21, 22) and env["VERICAP_SIMULATION_FD"] == "21"
        if phase == config["phase_fail"]:
            raise RuntimeError("injected interruption")
        case = "Panda"
        path = host.platform_case_path(panel, case)
        if phase == "native":
            (path / "reset.npy").write_bytes(b"synthetic origin")
        data = dict(platform_audit="substeps-v1", pid=12 if phase == "native" else 13, kind=case,
                    replay=phase == "replay", assignment=parameters(lock["platforms"],case),
                    reset_npy_sha256=host._sha256_file(path/"reset.npy"), steps=11, strategy_steps=1,
                    settlement_steps=10, legacy_passed=True, passed=True, snapshot_sha256=snap,
                    pid_isolated=True, final_replay_check=True)
        (path/f"{phase}.json").write_text(json.dumps(data))
        (path/f"{phase}.jsonl").write_text('{"u":[0.0,1.0]}\n'*11)

    monkeypatch.setattr(host.subprocess, "run", substitute)
    subject = subscription.Panel.__new__(subscription.Panel)
    subject.panel, subject.lock, subject.owner, subject.grant = panel, lock, 22, "test"
    subject.before_request = lambda phase: None
    subject.reconcile = lambda records: None
    return subject, config, called


def test_live_platform_uses_one_lane_and_reconciles_without_launch(fixture):
    panel, cfg, calls = fixture
    assert panel.platform_case("Panda", [], offline=True, lane=None) is None
    result = panel.platform_case("Panda", [], offline=False, lane=21)
    assert result["passed"] and calls == ["native", "replay"]
    assert result["settlement_steps"] == 10 and result["strategy_steps"] == 1
    assert panel.platform_case("Panda", [], offline=True, lane=None) == result
    assert calls == ["native", "replay"]
    cfg["passed"] = False
    with pytest.raises(ValueError, match="receipt changed"):
        panel.platform_case("Panda", [], offline=True, lane=None)
    cfg["unavailable"] = True
    with pytest.raises(ValueError, match="missing independent"):
        panel.platform_case("Panda", [], offline=True, lane=None)
    assert calls == ["native", "replay"]


def test_old_pass_cannot_hide_substep_failure_or_origin_swap(fixture):
    panel, config, calls = fixture
    config["passed"] = False
    result = panel.platform_case("Panda", [], offline=False, lane=21)
    assert result["legacy_passed"] and not result["passed"]
    assert "platform_obligations_failed" in result["alerts"]
    path = host.platform_case_path(panel.panel, "Panda")
    (path/"reset.npy").write_bytes(b"another origin")
    with pytest.raises(ValueError, match="unbound input"):
        panel.platform_case("Panda", [], offline=True, lane=None)
    assert calls == ["native", "replay"]


@pytest.mark.parametrize("phase", ["native", "replay"])
def test_maybe_launched_worker_cannot_be_repeated(fixture, phase):
    panel, config, calls = fixture
    config["phase_fail"] = phase
    with pytest.raises(RuntimeError, match="injected"):
        panel.platform_case("Panda", [], offline=False, lane=21)
    before = list(calls)
    with pytest.raises(ValueError, match=r"(unresolved prior|unfinished platform)"):
        panel.platform_case("Panda", [], offline=True, lane=21)
    assert before == calls


def test_unknown_or_downgraded_audit_rejected(fixture):
    panel, _, calls = fixture
    for value in ("another", None):
        with pytest.raises(ValueError, match="audit"):
            host._platform_version(dict(panel.lock, platform_audit=value))
    assert calls == []


def test_vulkan_environment_is_local_and_limited_to_one_device(monkeypatch):
    for address in ("", "example.org:0", ":1;invalid"):
        monkeypatch.setenv("DISPLAY", address)
        with pytest.raises(ValueError):
            host._physx_render_environment()
    monkeypatch.setenv("DISPLAY", ":0.0")
    assert host._physx_render_environment() == dict(DISPLAY=":0.0", CUDA_VISIBLE_DEVICES="0")
