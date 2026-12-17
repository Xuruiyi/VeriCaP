"""Regression tests for the paired opportunity ledger."""

from copy import deepcopy
import json
from pathlib import Path
import shutil
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import vericap_aspire_compare as compare
from vericap_aspire_author import AUTHOR_PROTOCOL_V1, AUTHOR_PROTOCOL_V2, read, save
from vericap_aspire_batch import Campaign, library_flags, recovery_receipt, unrecovered_provider, validate_plan
from vericap_aspire_batch_report import summarize


def test_registration_excludes_development_overlap():
    tasks = {}
    for index, panel in enumerate(('familiar', 'unfamiliar', 'cross')):
        tasks[panel] = {'panel': panel, 'episode': {'benchmark': 'robosuite' if panel == 'cross' else 'libero-pro',
                                                   'suite': 'example', 'task_id': index, 'max_steps': 2000},
                        'quota': 50, 'public_seed': 0, 'candidates': list(range(10, 60)),
                        'development': [1, 2] if panel == 'familiar' else [], 'template': str(index), 'exposure': panel}
    registration = {'tasks': tasks, 'limits': {'workers': 2, 'preparation_and_recovery_control_reserve': 400_000}}
    assert validate_plan(registration) < 2_100_000
    tasks['familiar']['open_library'] = 'skills.json'
    with pytest.raises(ValueError, match='protocol v2'):
        validate_plan(registration)
    registration['author_protocol'] = AUTHOR_PROTOCOL_V2
    assert validate_plan(registration) < 2_100_000
    tasks['familiar']['parents'] = {'vericap': {'flags': ['--vericap-open-lib=skills.json']}}
    with pytest.raises(ValueError, match='historical parent'):
        validate_plan(registration)
    del tasks['familiar']['parents']
    tasks['familiar']['candidates'][0] = 1
    with pytest.raises(ValueError, match='repeated seed'):
        validate_plan(registration)


def test_technical_miss_is_not_a_joint_physical_failure():
    tasks = {'demo': {'template': 'drawer', 'exposure': 'familiar'}}
    rows = [{'arm': 'vericap', 'status': 'zero_actions', 'pair_id': 'pair', 'started': True},
            {'arm': 'aspire', 'status': 'technical_missing', 'pair_id': 'pair'}]
    pair = {'pair_id': 'pair', 'panel': 'familiar', 'task': 'demo', 'outcome': 'unknown',
            'labels': {'aspire': None, 'vericap': None}}
    summary = summarize(rows, [pair], tasks)['panel']['familiar']
    assert summary['paired_outcomes'] == {'00': 0, '10': 0, '01': 0, '11': 0, 'unknown': 1}
    assert summary['arms']['vericap']['started'] == 1
    assert summary['arms']['aspire']['slots'] == 1


def test_recover_orphan_keeps_first_receipt(tmp_path, monkeypatch):
    campaign = Campaign.__new__(Campaign)
    campaign.root = tmp_path
    first = tmp_path / 'campaign/example/confirm/key-1/aspire/native'
    first.mkdir(parents=True)
    (first / 'process-start.json').write_text(json.dumps({'pid': 123, 'argv': ['python', 'worker', 'native']}))
    (tmp_path / 'recovery-grants.json').write_text(json.dumps({str(first.relative_to(tmp_path)): 'diagnosed worker exit'}))
    started = []

    def launch(name, phase, folder, *args, host):
        if folder == first:
            path = first / 'process.json'
            if not path.is_file():
                raise RuntimeError('unresolved first attempt')
            return json.loads(path.read_text())
        folder.mkdir(exist_ok=True)
        if not (folder / 'receipt.json').is_file():
            started.append(folder)
            (folder / 'receipt.json').write_text('{}')
        return {'returncode': 0}

    def ended(pid, signal):
        raise ProcessLookupError(pid)

    monkeypatch.setattr(campaign, 'worker', launch)
    monkeypatch.setattr('vericap_aspire_batch.os.kill', ended)
    recovery = campaign.stage('example', 'native', first)
    assert campaign.stage('example', 'native', first) == recovery
    assert started == [recovery]
    assert json.loads((first / 'process.json').read_text())['reason'] == 'orphaned_process'


def test_successful_nested_replay_resolves_provider_pause(tmp_path):
    terminal = tmp_path / 'scored.json'
    terminal.write_text('{"replay_status":"complete", "independent_success":true}')
    row = {'status': 'technical_missing', 'shared_provider_fault': True, 'recovered': {
        'status': 'technical_missing', 'independent_receipt': 'first-review',
        'recovered_independent_receipt': str(terminal),
    }}
    assert recovery_receipt(row) == str(terminal)
    assert unrecovered_provider(row) is False
    assert row['status'] == 'technical_missing'


def test_recovered_native_terminal_clears_shared_fault_despite_local_replay_miss():
    row = {'status': 'technical_missing', 'shared_provider_fault': True, 'recovered': {
        'status': 'technical_missing', 'registered_reset_matches': True, 'native_stop': False,
    }}
    assert unrecovered_provider(row) is False
    row['recovered']['shared_provider_fault'] = True
    assert unrecovered_provider(row) is True


def test_run_rejects_changed_episode_on_resume(tmp_path):
    campaign = Campaign.__new__(Campaign)
    campaign.run_root = tmp_path
    campaign.tasks = {'example': {'episode': {'declaration_version': 2}}}
    (tmp_path / 'example').mkdir()
    (tmp_path / 'example/keys.json').write_text(json.dumps({'frame': str(tmp_path / 'frame')}))
    slot = tmp_path / 'slot'
    slot.mkdir()
    saved = {'declaration_version': 1, 'seed': 1, 'expected_layout': str(tmp_path / 'frame/layouts.json')}
    (slot / 'episode.json').write_text(json.dumps(saved))
    with pytest.raises(ValueError, match='differs from the frozen parameters'):
        campaign.episode('example', 'aspire', 1, slot)


@pytest.mark.parametrize(('protocol', 'parent_wins'), [
    (AUTHOR_PROTOCOL_V1, False), (AUTHOR_PROTOCOL_V2, False), (AUTHOR_PROTOCOL_V2, True),
])
def test_public_library_binding_through_author_develop_lock_and_confirm(tmp_path, monkeypatch, protocol, parent_wins):
    campaign = Campaign.__new__(Campaign)
    campaign.root, campaign.run_root = tmp_path, tmp_path / 'campaign'
    campaign.auth = None
    campaign.hosts = {arm: tmp_path / arm / 'src' for arm in ('vericap', 'aspire')}
    campaign.plan = {'candidate_commit': 'candidate', 'limits': {'workers': 1}}
    task = {'panel': 'familiar', 'episode': {'benchmark': 'libero-pro', 'suite': 'libero_90', 'task_id': 8,
                                          'max_steps': 40}, 'development': [10, 11], 'candidates': [12], 'quota': 1}
    parent = tmp_path / 'historic.py'
    parent.write_text('result = "historic"\n')
    historic_flags = ['--wave0-checkout', str(tmp_path / 'historic-checkout')]
    task['parents'] = {'vericap': {'policy': str(parent), 'flags': historic_flags}}
    campaign.tasks = {'example': task}
    source = tmp_path / 'frozen-source'
    shutil.copytree(ROOT / 'examples/vericap/public_library', source)
    expected_flags = []
    if protocol == AUTHOR_PROTOCOL_V2:
        campaign.plan['author_protocol'] = protocol
        task['open_library'] = 'skills.json'
        expected_flags = ['--vericap-open-library', str(source / 'skills.json')]
    folder = campaign.run_root / 'example'
    frame = folder / 'frame'
    frame.mkdir(parents=True)
    save(folder / 'keys.json', {'keys': [12], 'frame': str(frame)})
    save(frame / 'layouts.json', {'entries': [{'seed': 12}]})
    save(frame / 'public.json', {'instruction': 'Lift the visible object.'})
    (frame / 'agentview.png').write_bytes(b'fixture')

    def compiler_settings(arm, settings):
        assert settings['author_protocol'] == protocol
        assert settings['freeze_args'] == (expected_flags if arm == 'vericap' else [])

    def describe(hosts, arm, **settings):
        compiler_settings(arm, settings)
        return {'allowed_signatures': {}, 'author_protocol': protocol}

    def checker(hosts, arm, **settings):
        compiler_settings(arm, settings)
        return lambda code: {'status': 'accepted'}

    def author(packet, output, auth, *, static_check, author_protocol):
        assert author_protocol == protocol
        assert read(packet / 'assets.json')['skills.json']['media_type'] == 'text/plain'
        if (packet / 'development/static-diagnostic.json').is_file():
            assert 'freeze_args' not in read(packet / 'development/static-diagnostic.json')
        output.mkdir()
        (output / 'raw.py').write_text('result = True\n')
        return {'accepted_response': True}

    def compile_policy(hosts, arm, raw, directory, **settings):
        compiler_settings(arm, settings)
        shutil.copyfile(raw, directory / 'policy.py')
        result = {'status': 'accepted', 'host': arm, 'freeze_args': settings['freeze_args']}
        save(directory / 'compile.json', result)
        return result

    launches = []

    def stage(name, phase, directory, *args, host, retry_technical):
        assert phase == 'native'
        launches.append((directory, host, list(args)))
        directory.mkdir()
        argv = ['python', 'worker', 'native', str(directory), *map(str, campaign.native_arguments(host, args))]
        save(directory / 'process-start.json', {'argv': argv, 'pid': 1})
        return directory

    def evaluate(name, seed, directory, native):
        succeeded = parent_wins or 'draft-0' not in directory.parts
        return {'status': 'complete', 'registered_reset_matches': True, 'steps': 1,
                'native_stop': succeeded, 'native_first_step': 1 if succeeded else None,
                'common': {'independent_success': succeeded}}

    monkeypatch.setattr(campaign, 'python', lambda name: Path(sys.executable))
    monkeypatch.setattr(campaign, 'stage', stage)
    monkeypatch.setattr(campaign, 'evaluate', evaluate)
    monkeypatch.setattr(compare, 'describe_static_contract', describe)
    monkeypatch.setattr(compare, 'make_static_checker', checker)
    monkeypatch.setattr(compare, 'compile_policy', compile_policy)
    monkeypatch.setattr('vericap_aspire_batch.author', author)

    campaign.author_phase(['familiar'])
    campaign.author_phase(['familiar'])
    assert len(launches) == 10
    for directory, arm, args in launches:
        flags = [option for option in args[4:] if option != '--video']
        assert flags == (historic_flags if 'draft-0' in directory.parts else expected_flags if arm == 'vericap' else [])

    campaign.freeze_keys(['familiar'])
    lock_path = tmp_path / 'confirmation-familiar.json'
    lock = read(lock_path)
    assert lock.get('author_protocol', AUTHOR_PROTOCOL_V1) == protocol
    selections = lock['tasks']['example']['selections']
    assert selections['aspire']['selected'] == 1
    assert selections['vericap']['selected'] == (0 if parent_wins else 1)
    assert selections['vericap']['candidates'][0]['flags'] == historic_flags
    mismatches = [('vericap', 1, 'policy', selections['aspire']['candidates'][0]['policy'], 'owning draft')]
    if protocol == AUTHOR_PROTOCOL_V2:
        mismatches.extend((
            ('vericap', 0, 'flags', expected_flags, 'parent binding'),
            ('aspire', 1, 'flags', expected_flags, 'public library binding'),
            ('aspire', 1, 'author_protocol', AUTHOR_PROTOCOL_V1, 'different author protocol'),
        ))
    for arm, number, key, value, error in mismatches:
        changed = deepcopy(lock)
        drafts = changed['tasks']['example']['selections'][arm]['candidates']
        next(row for row in drafts if row['number'] == number)[key] = value
        save(lock_path, changed)
        with pytest.raises(ValueError, match=error):
            campaign.confirm(['familiar'])
        assert len(launches) == 10
    save(lock_path, lock)
    campaign.confirm(['familiar'])
    campaign.confirm(['familiar'])
    assert len(launches) == 12
    for _, arm, args in launches[-2:]:
        assert args[4:] == ((historic_flags if parent_wins else expected_flags) if arm == 'vericap' else [])
    if protocol == AUTHOR_PROTOCOL_V2:
        slot = folder / 'confirm/key-12/vericap'
        selected_policy = parent if parent_wins else folder / 'vericap/draft-1/policy.py'
        with pytest.raises(ValueError, match='saved episode binding'):
            campaign.episode('example', 'vericap', 12, slot, str(selected_policy))
        (slot / 'row.json').unlink()
        marker = slot / 'native/process-start.json'
        first = read(marker)
        first['argv'][first['argv'].index('--host') + 1] = 'aspire'
        save(marker, first)
        with pytest.raises(ValueError, match='saved native launch'):
            flags = historic_flags if parent_wins else expected_flags
            campaign.episode('example', 'vericap', 12, slot, str(selected_policy), flags=flags)


def test_compiler_binding_receipt_reuse_and_public_output(tmp_path):
    source = ROOT / 'examples/vericap/public_library'
    flags = library_flags(source, {'open_library': 'skills.json'}, 'vericap')
    hosts = {'vericap': ROOT / 'src'}
    directory = tmp_path / 'compiled'
    raw = tmp_path / 'raw.py'
    raw.write_text('result = vericap_skill("lift_and_check", "cup", 0.05, 0.01, 20, ["agentview"])\n')
    options = {'scope': 'host', 'benchmark': 'robosuite', 'suite': 'cube_stack', 'task': 0,
               'python': Path(sys.executable), 'author_protocol': AUTHOR_PROTOCOL_V2}
    checked = compare.make_static_checker(hosts, 'vericap', freeze_args=flags, **options)(raw.read_text())
    assert checked['status'] == 'accepted' and 'freeze_args' not in checked
    compiled = compare.compile_policy(hosts, 'vericap', raw, directory, freeze_args=flags, **options)
    assert compiled == checked | {'freeze_args': flags}
    with pytest.raises(ValueError, match='different static binding'):
        compare.compile_policy(hosts, 'vericap', raw, directory, **options)
    with pytest.raises(ValueError, match='different host contract'):
        compare.compile_policy(hosts, 'aspire', raw, directory, **options)
    with pytest.raises(ValueError, match='VeriCaP host contract'):
        compare.compile_policy(hosts, 'aspire', raw, tmp_path / 'other-arm', freeze_args=flags, **options)
