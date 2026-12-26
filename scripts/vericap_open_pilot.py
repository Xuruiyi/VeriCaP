"""Register and execute a six-task open VeriCaP development pilot."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
import json
from multiprocessing import get_context
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from PIL import Image
from vericap_stage3_panel import PANEL, family_inputs

from cap_harness.artifacts import TOKEN_USAGE_FIELDS, atomic_json, redact
from cap_harness.libero.adapter import LiberoAdapter
from cap_harness.libero.registry import LiberoSuiteRegistry
from cap_harness.registry import LIBERO_PUBLIC_TOOL_NAMES, SHARED_PUBLIC_TOOL_NAMES
from cap_harness.run import run_program
from cap_harness.runtime import compile_program, definition_only, runtime_names
from cap_harness.vericap.development_host import freeze_development_host
from cap_harness.vericap.open_evidence import match_open_checkpoints
from cap_harness.vericap.programs.author_settings import ASTRA_MODEL, DEVELOPMENT_EFFORT
from cap_harness.vericap.release import (
    CONTACT_SCORING_PROTOCOL,
    INDEPENDENT_PROTOCOLS,
    load_receipt,
    read_json,
)

FAMILIES = tuple(PANEL[index] for index in (2, 3, 5, 6, 7, 8))
AUTHOR_SEED = 471
PLAY_SEEDS = (472, 473)
MODEL = ASTRA_MODEL
OPEN_TOOL_NAMES = SHARED_PUBLIC_TOOL_NAMES | LIBERO_PUBLIC_TOOL_NAMES | {'vericap_check', 'vericap_skill'}
OPEN_GLOBALS = frozenset(name.partition('.')[0] for name in OPEN_TOOL_NAMES)

LIFT = '''def skill(height_m, max_steps):
    wrist = get_robot_state().end_effector_poses["primary"]
    pose = Pose(wrist.position + (0., 0., height_m), wrist.quaternion_wxyz, wrist.frame)
    return move_to_pose(pose, tolerance=.02, max_steps=max_steps)
'''

PROMPT = '''Write one plain restricted Python policy for the supplied LIBERO Panda task. The attached public
agentview image is the authoring reset. Use landmark and object descriptions, not coordinates copied
from the image. Return only Python source. Do not call authoring tools or open any files.

The sandbox provides Python control flow and the functions below. Use `import math` before
accessing math; it is the only allowed import.
Execution starts at module top level. Define helpers as needed and call them explicitly from
top level. A function named policy or main has no special behavior. Assign output to result.
Use public names for variables and attributes, including a named loop index instead of `_`.
Read result dictionaries with .get and use only the listed interfaces and Python constructs.
localize_object(label, camera_name="agentview", instance_rank=None, sort_axis=1, expected_instances=2,
                workspace=False, near=None, near_radius_m=.14) returns .ok, .geometry.pose.position,
                .geometry.extents, .segmentation and .point_cloud. Rank is zero-based in increasing
                base coordinates. Without a rank or spatial filters, .ok means the highest-scoring
                mask has projectable geometry. expected_instances is checked only with an explicit
                rank, including rank 0 for one distinct qualifying instance. Position axes are
                forward X, left Y and upward Z.
generate_grasps("agentview", target.segmentation, max_candidates=20) returns a GraspSet.
Pass that complete return value as grasp_set to select_grasp.
select_grasp(grasp_set, strategy="top_down", parallel_jaw_pregrasp_m=.10) returns a candidate or None.
Use scalar indices or scalar pose components to compare candidates containing arrays.
Strategies are top_down, side and highest_score. Candidate .pose is a Pose with .position,
.quaternion_wxyz, .frame and .as_matrix() whose third column is the approach direction. Use the
same pose orientation for pregrasp and grasp, and subtract the approach from the grasp position.
Pose(position, quaternion_wxyz, frame). move_to_pose(pose, tolerance=.02, max_steps=350)
returns .ok. open_gripper() and close_gripper() return .ok. get_robot_state().end_effector_poses["primary"]
returns the measured wrist pose. Use tuple arithmetic via array slices or explicit indexed floats.
vericap_skill("lift", height_m, max_steps) executes a vertical wrist move after grasp closure.
Read .ok on its ExecutionResult. Call this shared skill to lift and compose the rest of the task.
vericap_check(kind, label, receiver=None) records a public diagnostic. Kinds: anchor (use after reaching
the grasp, before closing), holding (after initial lift), released (anchor after release and settling,
then retreat and check), preserved (compare with an earlier anchor), contained (specify receiver).
This check only describes the requested relation at the given checkpoint.
The key verdict can be True, False or None. A None result means insufficient evidence. Use calls
to record evidence and do not abort just because verdict is None. Return a short dict as result.
Keep the script concise. Use bounded retries and check failed motions before dependent moves.
'''


def register(root):
    root.mkdir(parents=True, exist_ok=False)
    (root / 'lift.py').write_text(LIFT, encoding='utf-8')
    atomic_json(root / 'skillset.json', {'lift': {'version': 'lift-v1', 'source': 'lift.py'}})
    registry = LiberoSuiteRegistry()
    for family in FAMILIES:
        case = family.case
        task = registry.resolve(family.suite, family.task)
        path = root / family.lineage
        path.mkdir()
        adapter = LiberoAdapter(registry=registry, camera_height=512, camera_width=800, init_mode='seeded')
        try:
            observation = adapter.reset(task, AUTHOR_SEED)
            Image.fromarray(observation.cameras['agentview'].rgb).save(path / 'first.png')
        finally:
            adapter.close()
        _, audit = family_inputs(family, None)
        audit['open_check_targets'] = {family.target[0]: family.target[0], family.receiver[0]: family.receiver[0]}
        if family.receiver[1] == 'wooden_tray_1':
            audit['bindings']['tray interior'] = 'site:wooden_tray_1_contain_region'
            audit['open_check_targets'][family.receiver[0]] = 'tray interior'
        if family.protected:
            audit['open_check_targets'][family.protected[0]] = family.protected[0]
        atomic_json(path / 'audit.json', audit)
        atomic_json(path / 'manifest.json', {'version': 'open-pilot-v1', 'scope': case.scope,
                    'execution_profile': 'stage4', 'contact_arm': 'open', 'contact_audit_file': 'audit.json',
                    'defer_images': True, 'open_evidence': True, 'open_skillset': '../skillset.json'})
        atomic_json(path / 'registration.json', {'scope': case.scope, 'authoring_seed': AUTHOR_SEED,
                    'replay_seeds': PLAY_SEEDS, 'budget': case.max_steps, 'model': MODEL, 'reasoning': DEVELOPMENT_EFFORT,
                    'scoring_protocol': CONTACT_SCORING_PROTOCOL,
                    'generation_event': family.lineage,
                    'authoring_inputs': ['first.png', 'prompt.txt'], 'public_runtime_names': sorted(OPEN_TOOL_NAMES)})
        nouns = [family.target[0], family.receiver[0]]
        if family.protected:
            nouns.append(family.protected[0])
        (path / 'prompt.txt').write_text(
            PROMPT + '\nAvailable Python names\n' + ', '.join(runtime_names()) +
            '\nPublic tool names\n' + ', '.join(sorted(OPEN_TOOL_NAMES)) +
            f'\nTask instruction\n{task.language}\nUse these exact visual labels in vericap_check calls: '
            + ', '.join(nouns) + '\n', encoding='utf-8',
        )


def author(path):
    registration = read_json(path / 'registration.json')
    if registration['model'] != MODEL or registration['reasoning'] != DEVELOPMENT_EFFORT:
        raise ValueError('author settings differ from development registration')
    raw = path / 'raw.py'
    frozen = path / 'frozen.py'
    if (path / 'generation.jsonl').exists():
        raise ValueError(f'first compile already attempted for {path.name}')
    with TemporaryDirectory(prefix='vericap-open-authoring-') as isolated:
        command = ['codex', 'exec', '--ephemeral', '--skip-git-repo-check', '--sandbox', 'read-only',
                   '-C', isolated, '--model', MODEL, '-c', f'model_reasoning_effort="{DEVELOPMENT_EFFORT}"', '--json',
                   '--output-last-message', str(raw), '-i', str(path / 'first.png'), '-']
        with (path / 'prompt.txt').open('rb') as prompt, (path / 'generation.jsonl').open('wb') as events, (path / 'generation.stderr').open('wb') as errors:
            process = subprocess.run(command, stdin=prompt, stdout=events, stderr=errors, check=False)
    status = {'exit_code': process.returncode, 'frozen': False}
    if process.returncode == 0 and raw.is_file():
        source = raw.read_text(encoding='utf-8').strip()
        lines = source.splitlines()
        if len(lines) >= 2 and lines[0].startswith('```') and lines[-1] == '```':
            source = '\n'.join(lines[1:-1])
        try:
            compile_program(source, public_names=OPEN_GLOBALS)
        except (SyntaxError, ValueError) as exc:
            status.update(classification='compile_rejected', compile_error=str(exc))
        else:
            if definition_only(source):
                status['classification'] = 'definition_only'
            else:
                frozen.write_text(source + '\n', encoding='utf-8')
                status.update(frozen=True, classification='frozen')
    else:
        status['classification'] = 'generation_failed'
    atomic_json(path / 'generation-status.json', status)
    print(path.name, status, flush=True)


def run(path, *, host=None):
    spec = read_json(path / 'registration.json')
    _, suite, key = spec['scope'].split(':')
    progress = path / 'replays.json'
    rows = read_json(progress) if progress.is_file() else []
    if not (path / 'frozen.py').is_file():
        status = read_json(path / 'generation-status.json')
        atomic_json(progress, [
            {'seed': seed, 'error': status.get('classification', 'generation_failed'),
             'generation_event': spec.get('generation_event', path.name)} for seed in spec['replay_seeds']
        ])
        return
    for seed in spec['replay_seeds']:
        if any(row['seed'] == seed for row in rows):
            continue
        try:
            outcome = run_program(benchmark='libero-pro', suite=suite, task_id=int(key), seed=seed, init_mode='seeded',
                                  program_path=path / 'frozen.py', output_root=path / 'runs', max_steps=spec['budget'],
                                  vericap_manifest=path / 'manifest.json', capture_videos=False, capture_profile='slim_eval',
                                  model_trace=path / 'generation.jsonl')
            receipt = load_receipt(outcome.run_dir)
            trace = read_json(outcome.run_dir / 'source/program-result.json')
            skill_calls = sum(call['tool'] == 'vericap_skill' for call in trace['calls'])
            rows.append({'seed': seed, 'path': str(outcome.run_dir), 'program_ok': outcome.program_ok,
                         'protocol': receipt['evaluation_terminal'], 'termination': outcome.termination_reason,
                         'skill_calls': skill_calls, 'online': receipt['terminal'], 'checks': len(receipt['checks']),
                         'generation_event': spec.get('generation_event', path.name),
                         'development_host': str(host) if host is not None else None})
        except (OSError, ValueError, KeyError) as exc:
            rows.append({'seed': seed, 'error': str(exc)})
        atomic_json(progress, rows)
    print(path.name, rows, flush=True)


def checked_scoring_protocol(paths, *, for_replay=False):
    """Require one effective scoring version across the registered panel."""
    versions = set()
    for path in paths:
        spec = read_json(path / 'registration.json')
        declared = spec.get('scoring_protocol')
        if for_replay and declared != CONTACT_SCORING_PROTOCOL:
            raise ValueError("register a new panel version before replaying under the current scoring protocol")
        if declared is not None:
            versions.add(declared)
        replays = path / 'replays.json'
        if not replays.is_file():
            continue
        for row in read_json(replays):
            if 'path' in row:
                source = read_json(Path(row['path']) / 'source/vericap.json')
                versions.add(source.get('scoring_protocol', source.get('protocol')))
    if len(versions) > 1 or versions - INDEPENDENT_PROTOCOLS:
        raise ValueError("the panel contains mixed or unidentified scoring protocols")
    protocol = next(iter(versions), None)
    if for_replay and protocol != CONTACT_SCORING_PROTOCOL:
        raise ValueError("register a new panel version before replaying under the current scoring protocol")
    return protocol


def summarize(root):
    rows, generation = [], {}
    cells = defaultdict(Counter)
    reached = set()
    protocol = checked_scoring_protocol(root / family.lineage for family in FAMILIES)
    for family in FAMILIES:
        path = root / family.lineage
        generation[family.lineage] = read_json(path / 'generation-status.json')
        usage = Counter()
        trace = path / 'generation.jsonl'
        if trace.is_file():
            for line in trace.read_text().splitlines():
                item = redact(json.loads(line))
                if item.get('type') == 'turn.completed':
                    usage.update({
                        key: value for key, value in item.get('usage', {}).items()
                        if key in TOKEN_USAGE_FIELDS and type(value) is int
                    })
        generation[family.lineage]['usage'] = dict(usage)
        for row in read_json(path / 'replays.json'):
            if 'path' not in row:
                rows.append({'task': family.lineage, **row})
                continue
            if row['skill_calls'] > 0:
                reached.add(family.lineage)
            run_dir = Path(row['path'])
            source = load_receipt(run_dir)
            audit = source.get('audit', {})
            rows.append({'task': family.lineage, **row, 'protocol': source['evaluation_terminal']})
            for check, witness in match_open_checkpoints(source['checks'], audit.get('open_checkpoints', ())):
                if check['check'] == 'anchor':
                    continue
                truth = witness.get('truth') if witness is not None else None
                cells[check['check']][f'truth={truth},public={check["verdict"]}'] += 1
    atomic_json(root / 'summary.json', {
        'registered': len(FAMILIES) * len(PLAY_SEEDS), 'recorded': len(rows),
        'independent_passes': sum(row.get('protocol') is True for row in rows),
        'generation': generation, 'shared_skill_reached': sorted(reached),
        'scoring_protocol': protocol,
        'public_vs_independent': cells, 'rows': rows,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('operation', choices=('register', 'author', 'run', 'summarize'))
    args = parser.parse_args()
    root = args.root.resolve()
    if args.operation == 'register':
        register(root)
    elif args.operation == 'author':
        with ThreadPoolExecutor(max_workers=2) as workers:
            list(workers.map(author, (root / family.lineage for family in FAMILIES)))
    elif args.operation == 'run':
        checked_scoring_protocol((root / family.lineage for family in FAMILIES), for_replay=True)
        host = freeze_development_host(root, Path(__file__))
        with ProcessPoolExecutor(max_workers=2, mp_context=get_context('spawn')) as workers:
            list(workers.map(partial(run, host=host), (root / family.lineage for family in FAMILIES)))
    else:
        summarize(root)


if __name__ == '__main__':
    main()
