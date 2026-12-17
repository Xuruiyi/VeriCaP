"""Summarize registered opportunity denominators and paired endpoints."""

from collections import Counter, defaultdict
from random import Random
from statistics import mean

ARMS = ('vericap', 'aspire')


def count_arm(rows):
    def proven(row):
        return row['status'] in ('complete', 'zero_actions')

    def count_common(field):
        return sum(proven(row) and row.get('common', {}).get(field) is True for row in rows)

    def requirements(field):
        counts = Counter()
        for row in rows:
            for label in row.get('common', {}).get(field, {}).values():
                counts[str(label.get('satisfied') if isinstance(label, dict) else label)] += 1
        return dict(counts)

    library = [row['library'] for row in rows if 'library' in row]
    calls = [call for item in library for call in item['calls']]
    usage = {}
    if library:
        usage['public_library'] = {
            'bound_slots': len(library), 'invoked_slots': sum(bool(item['calls']) for item in library),
            'motion_slots': sum(any(call['end_step'] > call['start_step'] for call in item['calls'])
                                for item in library),
            'calls': dict(Counter(call['name'] for call in calls)),
            'local_checks': dict(sum((Counter(item['checks']) for item in library), Counter())),
        }
    return {**usage, 'slots': len(rows), 'status': dict(Counter(row['status'] for row in rows)),
            'started': sum(bool(row.get('started')) for row in rows),
            'acted': sum(row.get('steps', 0) > 0 for row in rows),
            'independently_judged': sum(proven(row) and type(row.get('common', {}).get('independent_success')) is bool
                                        for row in rows),
            'native_first_hit': sum(row.get('native_first_step') is not None for row in rows),
            'native_stop': sum(row.get('native_stop') is True for row in rows),
            'native_stop_and_ten_ticks': count_common('native_stable_at_stop_and_ten_ticks'),
            'common_independent_success': sum(row['status'] == 'complete'
                                              and row.get('common', {}).get('independent_success') is True for row in rows),
            'program_reports_present': sum(row.get('program_report') is not None for row in rows),
            'release_obligations': requirements('released'), 'support_obligations': requirements('allowed_support'),
            'protection_obligations': requirements('protection'),
            'recovered': sum(bool(row.get('recovered') or row.get('recovered_independent_receipt')) for row in rows),
            'recovered_judged': sum(type(row.get('recovered_score', {}).get('independent_success')) is bool for row in rows),
            'recovered_success': sum(row.get('recovered_score', {}).get('independent_success') is True for row in rows)}


def difference_interval(pairs, tasks):
    """Resample template clusters and paired layouts inside those clusters."""
    clusters = defaultdict(list)
    for pair in pairs:
        labels = pair['labels']
        diff = int(labels['vericap'] is True) - int(labels['aspire'] is True)
        clusters[tasks[pair['task']]['template']].append(diff)
    if len(clusters) < 2 or not any(any(type(label) is bool for label in pair['labels'].values()) for pair in pairs):
        return None
    rng = Random(20261212)
    data = list(clusters.values())
    draws = []
    for _ in range(2000):
        sample = rng.choices(data, weights=[len(cluster) for cluster in data], k=len(data))
        draws.append(mean(mean(rng.choices(cluster, k=len(cluster))) for cluster in sample))
    draws.sort()
    return [draws[50], draws[1949]]


def summarize(rows, pairs, tasks):
    groups = {'panel': defaultdict(list), 'task': defaultdict(list), 'exposure': defaultdict(list)}
    for pair in pairs:
        groups['panel'][pair['panel']].append(pair)
        groups['task'][pair['task']].append(pair)
        groups['exposure'][tasks[pair['task']]['exposure']].append(pair)
    result = {}
    for level, members in groups.items():
        result[level] = {}
        for group, keys in members.items():
            identifiers = {pair['pair_id'] for pair in keys}
            arms = {arm: count_arm([row for row in rows if row['arm'] == arm and row['pair_id'] in identifiers])
                    for arm in ARMS}
            va, aa = (arms[arm] for arm in ARMS)
            slots = len(keys)
            difference = va['common_independent_success'] - aa['common_independent_success']
            unknown = {arm: sum(pair['labels'][arm] is None for pair in keys) for arm in ARMS}
            paired = Counter(pair['outcome'] for pair in keys)
            result[level][group] = {'arms': arms, 'paired_outcomes': {key: paired[key]
                                                                    for key in ('00', '10', '01', '11', 'unknown')},
                                    'jointly_judged': slots - paired['unknown'], 'difference': difference / slots,
                                    'unknown_bounds': [(difference - unknown['aspire']) / slots,
                                                       (difference + unknown['vericap']) / slots],
                                    'template_layout_bootstrap_95': difference_interval(keys, tasks)}
    return result
