"""Assemble an offline candidate library from registered familiar development evidence."""

import argparse
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from vericap_aspire_author import asset_index, save
from vericap_aspire_batch import library_flags
from vericap_aspire_compare import copy_public_source
from vericap_aspire_public import public_data, read, save_text

from cap_harness.validation.common_replay import score_common_receipt

EXAMPLE = Path(__file__).resolve().parents[1] / 'examples/vericap/public_library'


def development_score(folder, row, episode, seed):
    """Resolve only the selected development receipt in its original task and draft."""
    if row['seed'] != seed or row['arm'] != 'vericap':
        raise ValueError('wrong source development assignment')
    if row['status'] != 'complete':
        return None
    receipt = Path(row['independent_receipt']).resolve()
    if not receipt.is_relative_to(folder.resolve()):
        raise ValueError('evidence outside the registered development key')
    data = read(receipt)
    if (data['episode'] != {**episode, 'seed': seed}
            or not Path(data['native_run']).resolve().is_relative_to(folder.resolve())
            or row['native_run'] != data['native_run']):
        raise ValueError('wrong source episode')
    result = score_common_receipt(data)
    if result['independent_success'] != data['independent_success']:
        raise ValueError('inconsistent source verdict')
    return result


def experience(batch, plan):
    notes = ['# Familiar development evidence', '',
             'Each row describes a single source program on its development layouts. '
             'Repeated drafts share layouts. Use the descriptions to locate applicable examples. '
             'Re-estimate geometry from live public observations.', '']
    examples = {}
    for name, task in plan['tasks'].items():
        if task['panel'] != 'familiar':
            continue
        base = batch / 'campaign' / name
        selection = read(base / 'vericap/selection.json')
        notes.extend(['## ' + public_data(read(base / 'frame/public.json')['instruction']), ''])
        for draft in selection['candidates']:
            number = draft['number']
            path = base / 'vericap' / f'draft-{number}'
            if (path / 'model-output-recovery').is_dir() and draft.get('policy'):
                if Path(draft['policy']).parent == path / 'model-output-recovery':
                    path = path / 'model-output-recovery'
            results = []
            for i, (seed, row) in enumerate(zip(task['development'], draft['development'], strict=True)):
                result = development_score(path / 'development' / f'key-{i}', row, task['episode'], seed)
                if result is not None and result['independent_success'] is not None:
                    results.append(result)
            failures = Counter()
            for result in results:
                if not result['native_stable_at_stop_and_ten_ticks']:
                    failures['goal lost or absent'] += 1
                if False in result['allowed_support'].values():
                    failures['missing support'] += 1
                if False in result['released'].values():
                    failures['incomplete release'] += 1
                if any(p['satisfied'] is False for p in result['protection'].values()):
                    failures['lost prior relation'] += 1
            count = sum(result['independent_success'] for result in results)
            label = 'Inherited program' if not number else f'Author draft {number}'
            if not results:
                notes.append(f'- {label} has no scored development evidence.')
                continue
            details = ', '.join(f'{k} on {v}' for k, v in failures.items())
            notes.append(f'- {label} completed {count}/{len(results)} layouts.' +
                         (f' Observed {details}.' if details else ''))
            # Only authored source with complete development evidence is eligible for illustration.
            # A successful demonstration does not activate a skill or carry any target data.
            if (number and number == selection['selected'] and count == len(task['development'])
                    and Path(draft['policy']).resolve() == (path / 'policy.py').resolve()):
                source = (path / 'policy.py').read_text()
                for row in draft['development']:
                    if (Path(row['native_run']) / 'source/program.py').read_text() != source:
                        raise ValueError('selected example differs from executed source')
                example = f'experience/{name}-draft-{number}.py'
                examples[example] = public_data(source)
                notes.append(f'  See `{example}` for the public source procedure.')
        notes.append('')
    return '\n'.join(notes), examples


def build(batch, destination, *, include_candidate=False):
    plan = read(batch / 'frozen-registration.json')
    original = batch / 'frozen-source'
    if asset_index(original) != plan['source_index']:
        raise ValueError('source library differs from registration')
    notes, examples = experience(batch.resolve(), plan)
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temporary:
        candidate = Path(temporary) / 'source'
        candidate.mkdir()
        assets = {}
        copy_public_source(original, candidate, assets)
        for name, text in {'experience/development.md': notes, **examples}.items():
            if name in assets:
                raise ValueError(f'refusing to replace source material {name}')
            assets.update(save_text(candidate, name, text, kind='source_development'))
        if include_candidate:
            copy_public_source(EXAMPLE, candidate, assets)
        save(candidate / 'assets.json', assets)
        asset_index(candidate)
        if include_candidate:
            library_flags(candidate, {'open_library': 'skills.json'}, 'vericap')
        candidate.rename(destination)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batch', type=Path)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--include-candidate', action='store_true',
                        help='Also stage the diagnostic lift skill. This variant is for development.')
    args = parser.parse_args()
    build(args.batch, args.destination, include_candidate=args.include_candidate)
