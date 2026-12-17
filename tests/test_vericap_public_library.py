"""Exercise the shared library through the author and program boundaries."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from cap_harness.contracts import Pose
from cap_harness.registry import SHARED_PUBLIC_TOOL_NAMES, ToolRegistry
from cap_harness.runtime import ProgramExecutor
from cap_harness.vericap.open_evidence import OpenEvidence
from cap_harness.vericap.open_skills import bind_open_skills

ROOT = Path(__file__).resolve().parents[1]
LIBRARY = ROOT / 'examples/vericap/public_library/skills.json'
CALL = 'result = vericap_skill("lift_and_check", "item", .1, .006, 80, ["front", "wrist"])'


@pytest.mark.parametrize('benchmark', ['libero-pro', 'robosuite'])
def test_skill_can_be_discovered_compiled_and_isolated(tmp_path, monkeypatch, benchmark, capsys):
    monkeypatch.syspath_prepend(str(ROOT / 'scripts'))
    import vericap_aspire_worker as worker

    binding = worker.Binding(open_library=LIBRARY)
    assert binding.runner_arguments() == {'vericap_open_library': LIBRARY}
    args = ['--host', 'vericap', '--contract', 'host', '--benchmark', benchmark,
            '--author-protocol', 'public-evidence-v2', '--vericap-open-library', str(LIBRARY)]
    assert worker.main(['static-contract', *args]) == 0
    contract = json.loads(capsys.readouterr().out)
    assert contract['open_library']['skills']['lift_and_check']['version'] == 'candidate-1'
    assert 'vericap_check' in contract['allowed_signatures']
    assert str(LIBRARY.parent) not in str(contract)
    code = tmp_path / 'caller.py'
    code.write_text(CALL)
    assert worker.main(['freeze', str(code), str(tmp_path / 'valid.py'), *args]) == 0
    with pytest.raises(worker.StaticRejection, match='vericap_skill'):
        worker.freeze(code, tmp_path / 'invalid.py', benchmark=benchmark, contract='host')
    with pytest.raises(ValueError, match='host contract'):
        worker.signatures(benchmark, 'host', binding, host='aspire')
    with pytest.raises(ValueError, match='host contract'):
        worker.signatures(benchmark, 'common', binding, host='vericap')


@pytest.mark.parametrize('front,wrist,jaw,expected', [
    ('follows', 'follows', .37, True),
    ('far', 'follows', .37, True),
    ('far', 'occluded', .37, None),
    ('stationary', 'occluded', .37, None),
    ('stationary', 'stationary', .0, False),
    ('follows', 'follows', .0, None),
])
def test_lift_uses_only_public_evidence_and_never_drops(tmp_path, front, wrist, jaw, expected):
    state = SimpleNamespace(base_frame='base', gripper_positions={'primary': jaw},
                            end_effector_poses={'primary': Pose([0, 0, .1], [1, 0, 0, 0], 'base')})
    moves = []
    cameras = {'front': front, 'wrist': wrist}

    def move(target, tolerance, max_steps):
        moves.append((target, tolerance, max_steps))
        state.end_effector_poses['primary'] = target
        return SimpleNamespace(ok=True)

    def segment(camera, label):
        assert label == 'item'
        valid = not moves or cameras[camera] != 'occluded'
        return SimpleNamespace(ok=valid, segmentations=[SimpleNamespace(score=.9)] if valid else [])

    def points(mask, *, camera_name, target_frame):
        assert target_frame == 'base'
        x, z = 0., .08
        if moves and cameras[camera_name] == 'follows':
            z += .1
        if moves and cameras[camera_name] == 'far':
            x = 1.
        return SimpleNamespace(points=np.tile([x, 0., z], (45, 1)))

    tools = ToolRegistry(shared_public_names=SHARED_PUBLIC_TOOL_NAMES | {'vericap_skill', 'vericap_check'})
    for name, fn in [('get_robot_state', lambda: state), ('move_to_pose', move), ('segment_text', segment),
                     ('mask_to_point_cloud', points)]:
        tools.add(name, fn, layer='shared_atomic', capability='state', public=True)
    runner = ProgramExecutor(tools, check_public_names=True)
    evidence = OpenEvidence(runner.public_namespace(), lambda: len(moves), track_holding=True)
    tools.add('vericap_check', evidence.check, layer='vericap_stage', capability='vericap', public=True)
    usage = []
    versions = bind_open_skills(LIBRARY, runner, tools, tmp_path, usage=usage, step=lambda: len(moves))
    result = runner.execute_program(CALL)
    assert result.ok, result.error
    assert versions == {'lift_and_check': 'candidate-1'}
    assert usage == [dict(name='lift_and_check', version='candidate-1', start_step=0, end_step=1, returned=True)]
    assert result.result['holding'] is expected
    assert len(moves) == 1 and moves[0][1:] == (.006, 80)
    assert moves[0][0].position[2] == pytest.approx(.2)
    assert [c.tool for c in result.calls if c.parent_index is None] == ['vericap_skill']
    assert [c.tool for c in result.calls if c.parent_index == 0].count('vericap_check') == 4
    assert evidence.report()['terminal'] is None
    assert [e['anchor_event_id'] for e in evidence.events[2:]] == [1, 2]


def test_bound_and_executed_skills_have_separate_denominators(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / 'scripts'))
    from vericap_aspire_batch_report import count_arm

    call = dict(name='lift', start_step=0, end_step=2)
    rows = [dict(status='complete', library=dict(calls=calls, checks={'None': 1}))
            for calls in ([], [call], [dict(call, end_step=0)])]
    result = count_arm([*rows, {'status': 'technical_missing'}])
    assert result['slots'] == 4
    assert result['public_library'] == dict(bound_slots=3, invoked_slots=2, motion_slots=1, calls={'lift': 2},
                                            local_checks={'None': 3})
    assert result['common_independent_success'] == 0


def test_source_score_rejects_target_or_wrong_layout(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / 'scripts'))
    from vericap_source_library import development_score

    folder = tmp_path / 'development/key-0'
    row = {'arm': 'vericap', 'seed': 7, 'status': 'complete',
           'independent_receipt': str(tmp_path / 'confirm/key-7/vericap/review/common-score.json')}
    with pytest.raises(ValueError, match='outside'):
        development_score(folder, row, {}, 7)
    with pytest.raises(ValueError, match='assignment'):
        development_score(folder, row, {}, 8)


def test_native_open_library_saves_local_report_without_task_success(tmp_path, monkeypatch):
    from cap_harness import run
    from cap_harness.contracts import RobotState

    class Scene:
        def __init__(self, **kwargs):
            self.control_frequency = 20

        def reset(self, task, seed):
            pass

        def check_success(self):
            return False

        def close(self):
            pass

        def get_robot_state(self):
            return RobotState(np.zeros(7), np.zeros(7), Pose([0, 0, .1], [1, 0, 0, 0], 'base'), .36, 'base')

    metadata = SimpleNamespace(suite_name='libero_90', task_id=5, task_name='source')
    monkeypatch.setattr(run, 'LiberoSuiteRegistry', lambda: SimpleNamespace(resolve=lambda *args: metadata))
    monkeypatch.setattr(run, 'LiberoAdapter', Scene)
    lib = tmp_path / 'index.json'
    lib.write_text(json.dumps({'width': {'version': 'test-1', 'source': 'width.py'}}))
    (tmp_path / 'width.py').write_text('def skill():\n    return get_robot_state().gripper_positions["primary"]\n')
    policy = tmp_path / 'program.py'
    policy.write_text('result = vericap_skill("width")')
    outcome = run.run_program(benchmark='libero-pro', suite='libero_90', task_id=5, seed=1, program_path=policy,
                              output_root=tmp_path / 'out', capture_videos=False, vericap_open_library=lib)
    assert outcome.program_ok and not outcome.task_success
    record = json.loads((outcome.run_dir / 'source/vericap.json').read_text())
    assert record['terminal'] is None and record['skill_calls'][0]['end_step'] == 0
    assert record['skill_versions'] == {'width': 'test-1'}
    assert json.loads((outcome.run_dir / 'source/program-result.json').read_text())['result'] == .36
