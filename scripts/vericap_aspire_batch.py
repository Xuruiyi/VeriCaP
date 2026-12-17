"""Run the registered three-panel comparison through both native program runners."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import csv
import fcntl
from itertools import islice
import json
import os
from pathlib import Path
import shutil

from vericap_aspire_author import (
    AUTHOR_PROTOCOL_V1,
    AUTHOR_PROTOCOL_V2,
    AUTHOR_PROTOCOLS,
    asset_index,
    author,
    save,
)
from vericap_aspire_compare import ARMS, NATIVE_COMMIT, git, now, process
from vericap_aspire_public import first_api_error, read

PANELS = ('familiar', 'unfamiliar', 'cross')
TASK_LIMIT = {'libero-pro': 2200, 'robosuite': 2000}
REPO = Path(__file__).resolve().parents[1]
TERMINALS = {'native': 'receipt.json', 'replay': 'common-score.json', 'layouts': 'layouts.json'}
PHYSICAL_CAP = 2_100_000


def library_flags(source, task, arm):
    """Only the VeriCaP open caller can link code from the public source index."""
    if arm != 'vericap' or 'open_library' not in task:
        return []
    from cap_harness.vericap.open_skills import skill_sources

    assets = asset_index(source)
    name = task['open_library']
    if name not in assets:
        raise ValueError('open library is outside the public source index')
    path = (source / name).resolve()
    readable = {(source / key).resolve() for key, descriptor in assets.items()
                if descriptor.get('media_type') == 'text/plain'}
    if path not in readable:
        raise ValueError('open library must be readable through public read_text')
    list(skill_sources(path, indexed=readable))
    return ['--vericap-open-library', str(path)]


def validate_plan(plan):
    """Validate paired quotas, seed pools, and worst-case control cycles."""
    if plan.get('author_protocol', AUTHOR_PROTOCOL_V1) not in AUTHOR_PROTOCOLS:
        raise ValueError('unknown author protocol')
    tasks = plan['tasks']
    slots = Counter()
    scopes = set()
    familiar_tasks = 0
    worst_ticks = 0
    for name, task in tasks.items():
        if 'open_library' in task and plan.get('author_protocol') != AUTHOR_PROTOCOL_V2:
            raise ValueError('register the public library under author protocol v2')
        if not name or any(char not in 'abcdefghijklmnopqrstuvwxyz0123456789_-' for char in name):
            raise ValueError(f'invalid task identifier: {name!r}')
        episode = task['episode']
        panel = task['panel']
        benchmark, suite, task_id = (episode[key] for key in ('benchmark', 'suite', 'task_id'))
        scope = (benchmark, suite, task_id)
        if scope in scopes:
            raise ValueError(f'repeated task scope: {scope}')
        scopes.add(scope)
        if benchmark != ('robosuite' if panel == 'cross' else 'libero-pro'):
            raise ValueError(f'benchmark does not match panel: {name}')
        limit, quota = episode['max_steps'], task['quota']
        if not 0 < limit <= TASK_LIMIT[benchmark] or not 0 < quota <= 50:
            raise ValueError(f'invalid quota or strategy limit: {name}')
        development = task.get('development', [])
        candidates = task['candidates']
        seeds = [task['public_seed'], *development, *candidates]
        if len(candidates) < quota or len(set(seeds)) != len(seeds):
            raise ValueError(f'repeated seed or insufficient reserve in {name}')
        if panel == 'familiar':
            familiar_tasks += 1
            if len(development) != 2:
                raise ValueError(f'expected two shared development keys: {name}')
        elif development or task.get('parents') or task.get('source_overlay'):
            raise ValueError(f'target material outside the familiar panel: {name}')
        if not task.get('exposure') or not task.get('template'):
            raise ValueError(f'missing exposure and template provenance: {name}')
        parents = task.get('parents', {})
        if set(parents) - set(ARMS):
            raise ValueError(f'invalid parent arm: {name}')
        if any(flag.startswith('--') and '--vericap-open-library'.startswith(flag.split('=', 1)[0])
               for parent in parents.values() for flag in parent.get('flags', ())):
            raise ValueError(f'a historical parent cannot acquire a public library binding: {name}')
        # One strategy and replay per episode. Both reset and the replay adds ten scoring ticks.
        worst_ticks += len(seeds) * 10 + (quota * 2 + len(development) * (4 + len(parents))) * (2 * limit + 30)
        slots[panel] += quota
    if slots != dict.fromkeys(PANELS, 50) or familiar_tasks > 5 or len(tasks) - familiar_tasks > 10:
        raise ValueError('expected 50 keys per panel and author ceilings of 20 + 20')
    if not 1 <= plan['limits']['workers'] <= 2:
        raise ValueError('this entry admits up to two concurrent workers')
    reserve = plan['limits']['preparation_and_recovery_control_reserve']
    if reserve < 0 or worst_ticks + reserve > PHYSICAL_CAP:
        raise ValueError(f'physical cycle budget exceeded: {worst_ticks} + {reserve}')
    return worst_ticks


def compare_state(left, right):
    fields = ('qpos', 'qvel', 'goal', 'layout_state', 'controller', 'internal_timestep', 'internal_horizon')
    return left is not None and right is not None and all(left[key] == right[key] for key in fields)


def pool_selection(candidates, arm):
    """Apply N and Q to one pool and enforce the separate protection gate."""
    pool = [row for row in candidates if all(
        result.get('registered_reset_matches') is True and result.get('steps', 0) > 0
        and type(result.get('native_stop')) is bool and not result.get('shared_provider_fault')
        for result in row['development']
    )]

    def rank(row, physical):
        attempts = row['development']
        native = (sum(run['native_stop'] is True for run in attempts),
                  sum(run['native_first_step'] is not None for run in attempts), -row['number'])
        if physical:
            return sum(run['common'].get('independent_success') is True for run in attempts), *native
        return native

    eligible = []
    for row in pool:
        if arm == 'aspire' or all(
            run['status'] == 'complete' and all(value['satisfied'] is True for value in run['common'].get('protection', {}).values())
            for run in row['development']
        ):
            eligible.append(row)
    parent = next((row for row in candidates if row['number'] == 0), None)
    if arm == 'vericap' and parent is not None:
        def keeps_parent(row):
            return all(
                (old['native_stop'] is not True or new['native_stop'] is True)
                and (old['native_first_step'] is None or new['native_first_step'] is not None)
                and (old['common'].get('independent_success') is not True
                     or new['common'].get('independent_success') is True)
                for old, new in zip(parent['development'], row['development'], strict=True)
            )
        eligible = [row for row in eligible if row is parent or (
            parent in pool and all(old['status'] == 'complete' for old in parent['development']) and keeps_parent(row)
        )]

    def winner(rows, physical):
        return max(rows, key=lambda row: rank(row, physical))['number'] if rows else None

    selected = winner(eligible, arm == 'vericap')
    if selected is None and arm == 'vericap' and parent is not None and parent.get('verified_fallback'):
        selected = 0
    return {'native': winner(pool, False), 'physical': winner(pool, True),
            'eligible': [row['number'] for row in eligible], 'selected': selected}


def read_optional(path, default=None):
    return read(path) if path.is_file() else default


class Campaign:
    def __init__(self, root, auth):
        self.root = root
        self.plan = read(root / 'registration.json')
        self.auth = auth
        self.tasks = self.plan['tasks']
        self.hosts = {name: Path(value) for name, value in self.plan['frozen_host_sources'].items()}
        self.checkout = self.hosts['vericap'].parent
        self.worker_script = self.checkout / 'scripts/vericap_aspire_worker.py'
        self.install = Path(self.plan['installation'])
        self.run_root = root / 'campaign'
        validate_plan(self.plan)

    def verify_admission(self):
        if (self.plan['status'] != 'authorized' or not self.plan['authorized_utc']
                or read(self.root / 'frozen-registration.json') != self.plan):
            raise ValueError('registration awaits the review and smoke-test decision')
        for host, revision in (('vericap', self.plan['candidate_commit']), ('aspire', NATIVE_COMMIT)):
            checkout = self.hosts[host].parent
            if git(checkout, 'rev-parse', 'HEAD') != revision or git(checkout, 'status', '--porcelain'):
                raise ValueError(f'{host} checkout differs from the authorized revision')
        if self.checkout != REPO:
            raise ValueError('invoke the batch entry point from the frozen candidate checkout')
        source = self.root / 'frozen-source'
        asset_index(source)
        if (read(source / 'assets.json') != self.plan['source_index']
                or git(source, 'rev-parse', 'HEAD') != self.plan['source_commit']
                or git(source, 'status', '--porcelain')):
            raise ValueError('the frozen source library changed')
        for task in self.tasks.values():
            library_flags(source, task, 'vericap')
            if 'source_overlay' in task:
                overlay = Path(task['source_overlay']).resolve()
                if not overlay.is_relative_to(source):
                    raise ValueError('the familiar overlay is outside the frozen source library')
                asset_index(overlay)
        for vendor, revision in self.plan['vendors'].items():
            checkout = self.install / 'third_party' / vendor
            if git(checkout, 'rev-parse', 'HEAD') != revision or git(checkout, 'status', '--porcelain'):
                raise ValueError(f'vendor changed: {vendor}')

    @contextmanager
    def lock(self):
        self.run_root.mkdir(exist_ok=True)
        with (self.run_root / 'dispatch.lock').open('a') as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            yield

    def python(self, name):
        benchmark = self.tasks[name]['episode']['benchmark']
        venv = 'libero' if benchmark == 'libero-pro' else 'robosuite'
        return self.install / f'.venv-{venv}' / 'bin/python'

    def native_arguments(self, host, arguments):
        return [*arguments, '--host', host, '--aspire-root', self.hosts['aspire'].parent, '--contract', 'host']

    def worker(self, name, stage, directory, *arguments, host='vericap'):
        receipt = directory / TERMINALS[stage]
        if receipt.is_file():
            return {'returncode': 0}
        if shutil.disk_usage(self.root).free < self.plan["limits"].get("free_gib", 30) * 2**30 or (
            sum(path.stat().st_size for path in self.root.rglob('*') if path.is_file()) >= self.plan["limits"].get("stored_gib", 58) * 2**30
        ):
            raise RuntimeError('storage waterline reached; dispatch paused')
        renderer = self.plan['runtime']['renderer']
        selected_host = host if stage == 'native' else 'vericap'
        env = {**os.environ, 'PYTHONPATH': str(self.hosts[selected_host]), 'PYTHONDONTWRITEBYTECODE': '1',
               'LIBERO_CONFIG_PATH': str(self.root), 'MUJOCO_GL': renderer, 'PYOPENGL_PLATFORM': renderer,
               'EGL_PLATFORM': 'device', 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1',
               'HF_HUB_OFFLINE': '1', 'TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD': '1',
               'CAP_HARNESS_VENDOR_ROOT': str(self.install / 'third_party'), **self.plan['runtime']['environment']}
        if stage == 'native':
            arguments = self.native_arguments(host, arguments)
        argv = [self.python(name), self.worker_script, stage, directory, *arguments]
        return process(directory, list(map(str, argv)), env, self.plan['limits']['sim_process_seconds'])

    def frames(self, panels):
        for name, task in self.tasks.items():
            if task['panel'] not in panels:
                continue
            folder = self.run_root / name
            folder.mkdir(exist_ok=True)
            if (folder / 'keys.json').is_file():
                continue
            request = folder / 'frame-request.json'
            save(request, {'episode': task['episode'], 'public_seed': task['public_seed'],
                           'seeds': [*task.get('development', []), *task['candidates']]})
            frame = self.stage(name, 'layouts', folder / 'frame', request)
            if not (frame / 'layouts.json').is_file():
                raise RuntimeError(f'first-frame process failed for {name}')
            states = {row['seed']: row for row in read(frame / 'layouts.json')['entries']}
            distinct = [seed for seed in task['candidates'] if states[seed].get('duplicate_of_seed') is None]
            if len(distinct) < task['quota'] or any(states[seed].get('duplicate_of_seed') is not None
                                                    for seed in task.get('development', [])):
                raise ValueError(f'insufficient distinct first controllable states: {name}')
            save(folder / 'keys.json', {'keys': distinct[:task['quota']], 'frame': str(frame), 'registered_utc': now()})

    def paths(self, name, arm, number):
        return self.run_root / name / arm / f'draft-{number}'

    def state(self, name, seed):
        frame = Path(read(self.run_root / name / 'keys.json')['frame'])
        return next(row for row in read(frame / 'layouts.json')['entries'] if row['seed'] == seed)

    def stage(self, name, stage, directory, *args, host='vericap', retry_technical=False):
        if (directory / TERMINALS[stage]).is_file() and not retry_technical:
            return directory
        grants = read_optional(self.root / 'recovery-grants.json', {})
        if len(grants) > 24 or sum('/confirm/' not in key for key in grants) > 8:
            raise ValueError('recovery grants exceed the registered ceilings')
        key = str(directory.relative_to(self.root))
        try:
            first = self.worker(name, stage, directory, *args, host=host)
        except RuntimeError as error:
            marker, terminal = directory / 'process-start.json', directory / 'process.json'
            if not grants.get(key) or not marker.is_file() or terminal.is_file():
                raise
            first = read(marker)
            if 'pid' not in first:
                raise RuntimeError(f'launch marker has no recorded PID. Reconcile the orphan first: {directory}') from error
            try:
                os.kill(first['pid'], 0)
            except ProcessLookupError:
                first.update(reason='orphaned_process', reconciled_utc=now(), wall_s=None, returncode=None)
                save(terminal, first)
            else:
                raise RuntimeError(f'first worker PID still exists: {first["pid"]}')
        if (((directory / TERMINALS[stage]).is_file() and not retry_technical)
                or first.get('reason') == 'deterministic_invalid_input'):
            return directory
        if not grants.get(key):
            return directory
        recovered = directory.with_name(f'{directory.name}-recovery')
        self.worker(name, stage, recovered, *args, host=host)
        return recovered

    def episode(self, name, arm, seed, directory, policy=None, disposition='no_frozen_policy', *, video=False, flags=()):
        directory.mkdir(parents=True, exist_ok=True)
        request = directory / 'episode.json'
        frame = Path(read(self.run_root / name / 'keys.json')['frame'])
        expected = self.tasks[name]['episode'] | {'seed': seed, 'expected_layout': str(frame / 'layouts.json')}
        if request.is_file():
            if read(request) != expected:
                raise ValueError(f'saved episode request differs from the frozen parameters: {directory}')
        else:
            save(request, expected)
        previous = read_optional(directory / 'row.json')
        native = directory / 'native'
        native_args = ('--episode', request, '--program', policy, *(('--video',) if video else ()), *flags)
        binding = None
        if self.plan.get('author_protocol', AUTHOR_PROTOCOL_V1) == AUTHOR_PROTOCOL_V2:
            binding = {'policy': None if policy is None else str(policy), 'flags': list(map(str, flags))}
            if previous is not None and previous.get('registered_program') != binding:
                raise ValueError(f'saved episode binding differs from the frozen candidate: {directory}')
            if policy is not None:
                arguments = list(map(str, self.native_arguments(arm, native_args)))
                for location in (native, native.with_name('native-recovery')):
                    launched = read_optional(location / 'process-start.json')
                    if launched is not None and launched['argv'][4:] != arguments:
                        raise ValueError(f'saved native launch differs from the frozen candidate: {location}')
        if previous and previous['status'] != 'technical_missing':
            return previous
        row = {'task': name, 'arm': arm, 'seed': seed, 'status': disposition, 'started': False,
               'steps': 0, 'native_first_step': None, 'native_stop': None, 'common': {}}
        if binding is not None:
            row['registered_program'] = binding
        if policy is not None:
            retry_native = previous and previous.get('shared_provider_fault', False)
            used = self.stage(name, 'native', native, *native_args, host=arm, retry_technical=retry_native)
            start = read_optional(native / 'process-start.json', {})
            row.update(status='technical_missing', started='pid' in start, started_utc=start.get('started_utc'),
                       policy=str(policy), first_native=str(native))
            observed = self.evaluate(name, seed, directory, used)
            if used == native:
                row.update(observed)
            else:
                row['recovered'] = observed | {'native': str(used)}
        if previous is not None:
            updates = {key: value for key, value in row.items() if key.startswith('recovered')}
            if row['status'] in ('complete', 'zero_actions'):
                save(directory / 'first-incomplete-row.json', previous)
            else:
                row = previous | updates
        save(directory / 'row.json', row)
        return row

    def evaluate(self, name, seed, directory, native):
        receipt = read_optional(native / 'receipt.json')
        if receipt is None:
            return {'status': 'technical_missing'}
        run = Path(receipt['run'])
        outcome = read(run / 'outcome.json')
        steps = receipt['strategy_steps']
        with (native / 'native.jsonl').open() as handle:
            line = handle.readline()
            if not line:
                return {'status': 'technical_missing', 'native_run': str(run), 'original_protocol': outcome}
            header = json.loads(line)
            ticks = (json.loads(line) for line in islice(handle, steps))
            first = 0 if header['goal'] else next((i for i, tick in enumerate(ticks, 1) if tick['goal']), None)
        matches = compare_state(header, self.state(name, seed))
        row = {'native_run': str(run), 'native_journal': str(native / 'native.jsonl'), 'registered_reset_matches': matches,
               'native_stop': outcome['task_success'], 'native_first_step': first, 'steps': steps,
               'termination': outcome['termination_reason'], 'original_protocol': outcome,
               'status': 'technical_missing', 'common': {}}
        result = read_optional(run / 'source/program-result.json', {})
        row['program_report'] = result.get('result')
        if 'vericap_open_library' in receipt.get('bindings', {}):
            public = read(run / 'source/vericap.json')
            row['library'] = {
                'versions': public['skill_versions'], 'calls': public['skill_calls'],
                'anchors': dict(Counter(str(event['verdict']) for event in public['checks']
                                        if event['check'] == 'anchor')),
                'checks': dict(Counter(str(event['verdict']) for event in public['checks']
                                       if event['check'] != 'anchor')),
            }
        row['first_api_error'] = first_api_error(result.get('calls', []))
        if any(call.get('failure_code') == 'provider_unavailable' for call in result.get('calls', [])):
            row['shared_provider_fault'] = True
            return row
        if not matches:
            return row
        replay = directory / ('review' if native.name == 'native' else 'review-of-recovery')
        evidence = read_optional(replay / 'common-score.json')
        retry = bool(evidence and evidence['replay_status'] == 'technical_missing')
        used = self.stage(name, 'replay', replay, '--episode', directory / 'episode.json', '--native-directory', native,
                          retry_technical=retry)
        if used != replay and (used / 'common-score.json').is_file():
            row['recovered_independent_receipt'] = str(used / 'common-score.json')
        evidence = read_optional(replay / 'common-score.json')
        if evidence is not None:
            row['independent_receipt'] = str(replay / 'common-score.json')
            row['common'] = evidence
            if evidence['replay_status'] == 'complete':
                row['status'] = 'complete' if row['steps'] else 'zero_actions'
                row['physical_failure'] = row['steps'] > 0 and evidence.get('independent_success') is False
            elif row['steps'] == 0 and evidence.get('zero_actions') is True:
                row['status'] = 'zero_actions'
        return row

    def develop(self, name, arm, record):
        draft = self.paths(name, arm, record['number'])
        results = [self.episode(name, arm, seed, draft / 'development' / f'key-{index}', record['policy'],
                                record['disposition'], video=record['number'] == 1, flags=record.get('flags', ()))
                   for index, seed in enumerate(self.tasks[name]['development'])]
        if any(unrecovered_provider(row) for row in results):
            raise RuntimeError('shared provider failed during development')
        return results

    def validate_selection_bindings(self, name, arm, selection):
        task = self.tasks[name]
        parent = task.get('parents', {}).get(arm)
        flags = library_flags(self.root / 'frozen-source', task, arm)
        protocol = self.plan.get('author_protocol', AUTHOR_PROTOCOL_V1)
        for draft in selection['candidates']:
            number, policy = draft['number'], draft['policy']
            if number == 0:
                if (parent is None or policy != parent.get('policy')
                        or draft.get('flags', []) != parent.get('flags', [])):
                    raise ValueError(f'parent binding differs from registration: {name}/{arm}')
                continue
            if draft.get('flags', []) != flags:
                raise ValueError(f'public library binding differs from registration: {name}/{arm}')
            if draft.get('author_protocol', AUTHOR_PROTOCOL_V1) != protocol:
                raise ValueError(f'candidate belongs to a different author protocol: {name}/{arm}')
            if policy is not None:
                directory = self.paths(name, arm, number)
                source = Path(policy).resolve()
                if not source.is_relative_to(directory):
                    raise ValueError(f'candidate policy is outside its owning draft: {name}/{arm}')
                # Historical delivery recovery stored policies inside a nested draft directory.
                if protocol == AUTHOR_PROTOCOL_V2 and (Path(policy) != source or source != directory / 'policy.py'):
                    raise ValueError(f'candidate policy is outside its owning draft: {name}/{arm}')

    def author_phase(self, panels):
        from vericap_aspire_compare import (
            build_author_packet,
            compile_policy,
            describe_static_contract,
            make_static_checker,
        )

        author_protocol = self.plan.get('author_protocol', AUTHOR_PROTOCOL_V1)
        for index, (name, task) in enumerate(self.tasks.items()):
            if task['panel'] not in panels:
                continue
            folder = self.run_root / name
            frame = Path(read(folder / 'keys.json')['frame'])
            selections = {arm: read_optional(folder / arm / 'selection.json') for arm in ARMS}
            for arm, selection in selections.items():
                if selection is not None:
                    self.validate_selection_bindings(name, arm, selection)
            if all(selection is not None for selection in selections.values()):
                continue
            familiar = task['panel'] == 'familiar'
            candidates = {arm: [] for arm in ARMS}
            for arm, parent in task.get('parents', {}).items():
                record = parent | {'number': 0, 'disposition': 'no_frozen_policy'}
                record['development'] = self.develop(name, arm, record)
                candidates[arm].append(record)
            episode = task['episode']
            settings = {'scope': 'host', 'python': self.python(name), 'benchmark': episode['benchmark'],
                        'suite': episode['suite'], 'task': episode['task_id'], 'author_protocol': author_protocol}
            for number in range(1, 3 if familiar else 2):
                order = ARMS if (index + number) % 2 else ARMS[::-1]
                block = folder / f'author-block-{number}.json'
                if not block.is_file():
                    save(block, {'started_utc': now(), 'order': order})
                drafts = {}
                for arm in order:
                    flags = library_flags(self.root / 'frozen-source', task, arm)
                    settings['freeze_args'] = flags
                    draft = self.paths(name, arm, number)
                    previous = self.paths(name, arm, 1) if number == 2 else None
                    rows = sorted((previous / 'development').glob('*/row.json')) if previous is not None else None
                    contract = describe_static_contract(self.hosts, arm, **settings)
                    overlay = task.get('source_overlay')
                    packet = build_author_packet(self.root / 'frozen-source', draft / 'public', frame, arm,
                                                 previous_draft=previous, development_row=rows, scope='host',
                                                 max_steps=episode['max_steps'], static_contract=contract,
                                                 shared_overlay=Path(overlay) if overlay else None,
                                                 author_protocol=author_protocol)
                    checker = make_static_checker(self.hosts, arm, **settings)
                    attempt = author(packet, draft / 'author', self.auth, static_check=checker,
                                     author_protocol=author_protocol)
                    disposition, policy = attempt.get('status', 'not_generated'), None
                    if attempt['accepted_response']:
                        verdict = compile_policy(self.hosts, arm, draft / 'author/raw.py', draft, **settings)
                        disposition = verdict['status']
                        if disposition == 'accepted':
                            policy = str(draft / 'policy.py')
                    record = {'number': number, 'policy': policy, 'disposition': disposition, 'development': []}
                    if flags:
                        record['flags'] = flags
                    if author_protocol != AUTHOR_PROTOCOL_V1:
                        record['author_protocol'] = author_protocol
                    drafts[arm] = record
                    candidates[arm].append(record)
                block_record = read(block)
                if 'finished_utc' not in block_record:
                    save(block, block_record | {'finished_utc': now()})
                if familiar:
                    for arm, record in drafts.items():
                        record['development'] = self.develop(name, arm, record)
            for arm, pool in candidates.items():
                decision = pool_selection(pool, arm) if familiar else {'selected': 1 if pool[0]['policy'] else None}
                location = folder / arm / 'selection.json'
                if not location.is_file():
                    save(location, decision | {'candidates': pool, 'frozen_utc': now()})

    def freeze_keys(self, panels):
        for panel in panels:
            output = self.root / f'confirmation-{panel}.json'
            if output.is_file():
                list(self.confirmed_tasks((panel,)))
                continue
            all_keys = {}
            for name, task in self.tasks.items():
                if panel != task['panel']:
                    continue
                folder = self.run_root / name
                keys = read(folder / 'keys.json')['keys']
                if len(set(keys)) != task['quota'] or any(seed not in task['candidates'] for seed in keys):
                    raise ValueError(f'invalid confirmation keys: {name}')
                selections = {arm: read(folder / arm / 'selection.json') for arm in ARMS}
                for arm, selected in selections.items():
                    self.validate_selection_bindings(name, arm, selected)
                    for row in selected['candidates']:
                        if row['policy'] is not None:
                            row['frozen_policy_source'] = Path(row['policy']).read_text()
                all_keys[name] = {'keys': keys, 'selections': selections, 'episodes': task['episode'],
                                  'initial_states': [self.state(name, seed) for seed in keys]}
            record = {'frozen_utc': now(), 'candidate_commit': self.plan['candidate_commit'], 'tasks': all_keys}
            if 'author_protocol' in self.plan:
                record['author_protocol'] = self.plan['author_protocol']
            save(output, record)

    def confirmed_tasks(self, panels):
        for panel in panels:
            path = self.root / f'confirmation-{panel}.json'
            if not path.is_file():
                continue
            checked = read(path)
            if checked['candidate_commit'] != self.plan['candidate_commit']:
                raise ValueError('confirmation lock belongs to another candidate')
            if checked.get('author_protocol', AUTHOR_PROTOCOL_V1) != self.plan.get('author_protocol', AUTHOR_PROTOCOL_V1):
                raise ValueError('confirmation lock belongs to a different author protocol')
            expected = {name for name, task in self.tasks.items() if task['panel'] == panel}
            if set(checked['tasks']) != expected:
                raise ValueError('confirmation task set differs from the frozen registration')
            for name, entry in checked['tasks'].items():
                task = self.tasks[name]
                if (len(entry['keys']) != task['quota'] or len(set(entry['keys'])) != task['quota']
                        or not set(entry['keys']) <= set(task['candidates']) or set(entry['selections']) != set(ARMS)
                        or entry['episodes'] != task['episode']
                        or entry['initial_states'] != [self.state(name, seed) for seed in entry['keys']]):
                    raise ValueError(f'invalid confirmation identity: {name}')
                for arm, selection in entry['selections'].items():
                    self.validate_selection_bindings(name, arm, selection)
            yield from checked['tasks'].items()

    def confirm(self, panels):
        if any(not (self.root / f'confirmation-{panel}.json').is_file() for panel in panels):
            raise ValueError('freeze the selected panels before dispatch')
        with ThreadPoolExecutor(max_workers=self.plan['limits']['workers']) as pool:
            for name, task in self.confirmed_tasks(panels):
                for seed in task['keys']:
                    launches = []
                    for arm, choice in task['selections'].items():
                        selected = next((row for row in choice['candidates'] if row['number'] == choice['selected']), {})
                        policy = selected.get('policy')
                        if policy and Path(policy).read_text() != selected['frozen_policy_source']:
                            raise ValueError(f'frozen policy changed: {name}/{arm}')
                        statuses = {row.get('disposition') for row in choice['candidates']}
                        disposition = next((status for status in ('technical_missing', 'static_rejected', 'not_generated')
                                            if status in statuses), 'no_frozen_policy')
                        directory = self.run_root / name / 'confirm' / f'key-{seed}' / arm
                        args = (name, arm, seed, directory, policy, disposition)
                        launches.append((args, selected.get('flags', ())))
                    work = [pool.submit(self.episode, *args, flags=flags) for args, flags in launches]
                    results = [item.result() for item in work]
                    if any(unrecovered_provider(row) for row in results):
                        raise RuntimeError('shared provider unavailable; reconcile the two first receipts')

    def report(self):
        from cap_harness.validation.common_replay import score_common_receipt
        checked = dict(self.confirmed_tasks(PANELS))
        rows = []
        pairs = []
        for name, task in self.tasks.items():
            seeds = checked.get(name, {}).get('keys', [None] * task['quota'])
            for index, seed in enumerate(seeds, 1):
                pair_id = f'{name}:{index:02}'
                labels = {}
                for arm in ARMS:
                    path = self.run_root / name / 'confirm' / f'key-{seed}' / arm / 'row.json'
                    row = read_optional(path, {}) if seed is not None else {}
                    if row.get('independent_receipt'):
                        evidence = read(Path(row['independent_receipt']))
                        if evidence['replay_status'] == 'complete':
                            evidence.update(score_common_receipt(evidence))
                        row['common'] = evidence
                    recovery = recovery_receipt(row)
                    if recovery:
                        row['recovered_score'] = score_common_receipt(read(Path(recovery)))
                    score = row.get('common', {}).get('independent_success')
                    labels[arm] = score if row.get('status') in {'complete', 'zero_actions'} else None
                    rows.append({'status': 'not_started', **row, 'pair_id': pair_id, 'task': name,
                                 'panel': task['panel'], 'exposure': task['exposure'], 'arm': arm, 'seed': seed})
                valid = all(type(value) is bool for value in labels.values())
                outcome = f"{int(labels['vericap'])}{int(labels['aspire'])}" if valid else 'unknown'
                pairs.append({'pair_id': pair_id, 'panel': task['panel'], 'task': name, 'seed': seed,
                              'labels': labels, 'outcome': outcome})
        from vericap_aspire_batch_report import summarize

        save(self.root / 'results.json', {'summary': summarize(rows, pairs, self.tasks), 'rows': rows, 'pairs': pairs,
                                          'cost': run_cost(self.run_root)})
        fields = ['pair_id', 'panel', 'task', 'exposure', 'arm', 'seed', 'status', 'started', 'steps', 'native_stop',
                  'native_first_step', 'independent_success', 'native_run', 'independent_receipt']
        with (self.root / 'per-slot.csv').open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fields, extrasaction='ignore')
            writer.writeheader()
            writer.writerows({**row, 'independent_success': row.get('common', {}).get('independent_success')}
                             for row in rows)


def unrecovered_provider(row):
    recovery = recovery_receipt(row)
    if recovery is not None and read(Path(recovery))['replay_status'] == 'complete':
        return False
    recovered = row.get('recovered', {})
    if recovered.get('shared_provider_fault'):
        return True
    if (recovered.get('status') in ('complete', 'zero_actions')
            or (recovered.get('registered_reset_matches') is True and type(recovered.get('native_stop')) is bool)):
        return False
    return row.get('shared_provider_fault', False)


def recovery_receipt(row):
    recovered = row.get('recovered', {})
    return (row.get('recovered_independent_receipt') or recovered.get('recovered_independent_receipt')
            or recovered.get('independent_receipt'))


def run_cost(root, *, subdirectory=None):
    from vericap_aspire_compare import TimeLedger

    groups = {}
    for group in root.iterdir():
        folder = group / subdirectory if subdirectory else group
        if not folder.is_dir():
            continue
        ledger = TimeLedger(root)
        cost = ledger.cost(folder)
        ticks = cost['native_ticks']
        ticks.pop('public_reset', None)
        for path in folder.rglob('layout-resets.jsonl'):
            attempts = {}
            for line in path.read_text().splitlines():
                row = json.loads(line)
                attempts[row['seed']] = row
            ticks['layout_reset_observed'] = ticks.get('layout_reset_observed', 0) + sum(
                row.get('reset_ticks', 0) for row in attempts.values())
            ticks['layout_reset_unresolved_upper'] = ticks.get('layout_reset_unresolved_upper', 0) + sum(
                row.get('registered_reset_ticks', 0) for row in attempts.values() if row['phase'] == 'started')
        issued = 0
        for path in folder.rglob('issued-native-actions.jsonl'):
            with path.open() as handle:
                issued += sum(1 for _ in handle)
        ticks['issued_native_total'] = issued
        cost['worker_unsettled'] = [str(path) for path in folder.rglob('process-start.json')
                                    if not path.with_name('process.json').is_file()]
        groups[group.name] = cost
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('validate', 'frames', 'author', 'lock', 'confirm', 'report'))
    parser.add_argument('root', type=Path)
    parser.add_argument('--auth', type=Path, default=Path.home() / '.codex/auth.json')
    parser.add_argument('--panel', action='append', choices=PANELS)
    args = parser.parse_args()
    campaign = Campaign(args.root.resolve(), args.auth)
    if args.command == 'validate':
        return
    with campaign.lock():
        if args.command == 'report':
            campaign.report()
            return
        campaign.verify_admission()
        panels = args.panel or PANELS
        dispatch = {'frames': campaign.frames, 'author': campaign.author_phase, 'lock': campaign.freeze_keys,
                    'confirm': campaign.confirm}
        try:
            dispatch[args.command](panels)
        finally:
            campaign.report()


if __name__ == '__main__':
    main()
