from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest

from cap_harness.artifacts import atomic_json
from cap_harness.registry import ToolRegistry
from cap_harness.runtime import ProgramExecutor, compile_program, definition_only
from cap_harness.validation.evaluators.vericap_contact import ContactAudit
from cap_harness.vericap.open_evidence import OpenEvidence, Sample, match_open_checkpoints
from cap_harness.vericap.open_skills import bind_open_skills


def test_public_holding_separates_visible_failure_from_unknown(monkeypatch):
    step = 0
    evidence = OpenEvidence({'get_robot_state': lambda: None}, lambda: step)

    def scan(*args):
        if step == 3:
            return None, 'label_unavailable'
        wrist = np.eye(4)
        wrist[2, 3] = .14 if step else .06
        center = np.array((0., 0., .02 if step != 1 else .10))
        return Sample(center - .01, center, center + .01, wrist, .3), None

    monkeypatch.setattr(evidence, 'sample', scan)
    evidence.check('anchor', 'can')
    for step, expected in ((1, True), (2, False), (3, None)):
        assert evidence.check('holding', 'can')['verdict'] is expected
    report = evidence.report()
    assert report['terminal'] is None
    assert report['first_counterexample']['step'] == 2


def test_frozen_caller_uses_manifest_skill_and_records_nested_calls(tmp_path):
    caller = 'result = vericap_skill("read_width", 1)'
    for version, extra in (('v1', 1), ('v2', 2)):
        tools = ToolRegistry(shared_public_names={'get_robot_state', 'vericap_skill'})
        tools.add('get_robot_state', lambda: 10, layer='shared_atomic', capability='state', public=True)
        runner = ProgramExecutor(tools)
        root = tmp_path / version
        root.mkdir()
        source = f'def skill(amount):\n    return get_robot_state() + amount + {extra}\n'
        (root / 'skill.py').write_text(source)
        manifest = root / 'skillset.json'
        atomic_json(manifest, {'read_width': {'version': version, 'source': 'skill.py'}})
        assert bind_open_skills(manifest, runner, tools, root) == {'read_width': version}
        result = runner.execute_program(caller)
        assert result.result == 11 + extra
        assert result.calls[1].parent_index == result.calls[0].index
        assert (root / 'open-skills/read_width.py').read_text() == source


def test_tilt_and_mechanism_violations_remain_after_recovery(monkeypatch):
    pose = np.eye(4)
    drawer = .15
    sim = SimpleNamespace(data=SimpleNamespace(qpos=np.zeros(2), get_joint_qpos=lambda name: drawer),
                          model=SimpleNamespace(joint_names=['slide']))
    adapter = SimpleNamespace(native_env=SimpleNamespace(env=SimpleNamespace(sim=sim)),
                              _base_from_world=lambda: np.eye(4), check_success=lambda: True)
    monkeypatch.setattr(ContactAudit, 'pose', lambda self, label: pose.copy())
    audit = ContactAudit(adapter, {'bindings': {'bottle': 'bottle', 'drawer': 'joint:slide'},
                         'required': {'released': [], 'preserve_position': [],
                                      'preserve_tilt_rad': {'bottle': .3},
                                      'preserve_joint_range': {'drawer': (.1, .2)}}})
    for tick in range(1, 4):
        audit.after_step(tick)
    initial = audit.report()
    assert initial['protocol_success'] is True
    pose[1:3, 1:3] = [[0., 1.], [-1., 0.]]
    drawer = .02
    audit.after_step(4)
    pose[:] = np.eye(4)
    drawer = .15
    audit.after_step(5)
    report = audit.report()
    assert initial['protected_tilt'] == {'bottle': True}
    assert initial['protected_joints'] == {'drawer': True}
    assert report['protected_tilt'] == {'bottle': False}
    assert report['protected_joints'] == {'drawer': False}
    assert report['protection_required'] is True
    assert report['episode_protected'] is False
    assert report['protocol_success'] is False


def test_open_checkpoint_pairing_requires_event_camera_and_anchor_identity():
    anchor = dict(step=0, check='anchor', label='can', camera='left', receiver=None,
                  event_id=1, anchor_event_id=None)
    event = dict(anchor, step=3, check='holding', event_id=2, anchor_event_id=1)
    truth = dict(event, truth=True)
    assert list(match_open_checkpoints([anchor, event], [anchor, truth]))[-1] == (event, truth)
    for witnesses in ([anchor, truth, truth], [truth], [anchor, dict(truth, camera='right')]):
        assert list(match_open_checkpoints([anchor, event], witnesses))[-1][1] is None
    legacy = {key: value for key, value in event.items() if key not in ('event_id', 'anchor_event_id')}
    historic = {key: value for key, value in legacy.items() if key != 'camera'}
    assert list(match_open_checkpoints([legacy], [historic]))[0][1] == historic
    assert all(row is None for _, row in match_open_checkpoints([legacy, dict(legacy, camera='right')], [historic]))


def test_open_compile_resolves_globals_without_calling_helpers():
    source = 'def policy():\n    return observe()\n'
    compile_program(source, public_names=frozenset({'observe'}))
    assert definition_only(source)
    assert not definition_only(source + 'result = policy()\n')
    with pytest.raises(ValueError, match='unavailable global names: observe'):
        compile_program(source, public_names=frozenset())
    with pytest.raises(ValueError, match='private and dunder'):
        compile_program('for _ in range(2): pass')


def test_audit_keeps_protection_gaps_and_scoring_only_first_hit(monkeypatch):
    goal = False
    start = np.eye(4)
    sim = SimpleNamespace(data=SimpleNamespace(qpos=np.zeros(2)))
    adapter = SimpleNamespace(native_env=SimpleNamespace(env=SimpleNamespace(sim=sim)),
                              _base_from_world=lambda: np.eye(4), check_success=lambda: goal)
    monkeypatch.setattr(ContactAudit, 'pose', lambda self, label: start.copy())
    audit = ContactAudit(adapter, {'bindings': {'can': 'can'},
                        'required': {'preserve_position': ['can']}},
                        open_program=True, settlement_ticks=2)
    audit.observation_gap(1)
    audit.after_step(2)
    audit.begin_settlement()
    goal = True
    audit.after_step(3)
    audit.after_step(4)
    audit.finish_settlement('complete')
    report = audit.report()
    assert report['episode_protected'] is None
    assert report['native_first'] is None
    assert report['settlement']['first_success_step'] == 3
    assert report['protocol_success'] is False


def test_independent_holding_requires_bilateral_lift_and_comovement():
    bilateral = False
    gripper = object()
    audit = ContactAudit.__new__(ContactAudit)
    audit.bindings = {'load': 'item'}
    audit.env = SimpleNamespace(
        objects_dict={'item': object()}, robots=[SimpleNamespace(gripper=gripper)],
        _check_grasp=lambda tool, item: bilateral,
    )
    anchor = np.eye(4)
    moved = np.eye(4)
    moved[0, 3] = .05
    assert audit._holding('load', anchor, moved, anchor, moved, False)[0] is None
    assert audit._holding('load', anchor, moved, anchor, moved, True)[0] is False
    moved[2, 3] = .05
    assert audit._holding('load', anchor, moved, anchor, moved, False)[0] is None
    bilateral = True
    assert audit._holding('load', anchor, moved, anchor, moved, False)[0] is True


def test_open_pilot_refuses_partial_replay_or_summary_across_scoring_versions(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    from vericap_open_pilot import checked_scoring_protocol

    from cap_harness.vericap.release import CONTACT_SCORING_PROTOCOL

    old = tmp_path / 'old'
    new = tmp_path / 'new'
    run = old / 'frozen-run'
    atomic_json(old / 'registration.json', {'replay_seeds': [1, 2]})
    atomic_json(old / 'replays.json', [{'seed': 1, 'path': str(run)}])
    atomic_json(run / 'source/vericap.json', {'protocol': 'vericap-open-v2'})
    atomic_json(new / 'registration.json', {'scoring_protocol': CONTACT_SCORING_PROTOCOL})
    assert checked_scoring_protocol([old]) == 'vericap-open-v2'
    assert checked_scoring_protocol([new], for_replay=True) == CONTACT_SCORING_PROTOCOL
    with pytest.raises(ValueError, match='register a new panel version'):
        checked_scoring_protocol([old], for_replay=True)
    with pytest.raises(ValueError, match='mixed'):
        checked_scoring_protocol([old, new])
