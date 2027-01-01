#!/usr/bin/env python3
"""Regenerate a paired report from immutable attempt records."""
import argparse
from collections import Counter
import csv
import json
import math
import random
import statistics
from pathlib import Path


def load_records(path):
    rows = [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]
    indexed = {}
    for row in rows:
        key = row['task_id'], row['arm']
        if not isinstance(key[0], str) or not key[0] or key[1] not in ('A', 'B') or key in indexed:
            raise ValueError(f'invalid or duplicate attempt {key}')
        if type(row['passed']) is not bool:
            raise ValueError(f'invalid pass result for {key}')
        if row.get('status') != ('pass' if row['passed'] else 'fail'):
            raise ValueError(f'inconsistent status for {key}')
        for field in ('startup_seconds', 'agent_seconds', 'verification_seconds', 'actual_seconds', 'charged_seconds'):
            value = row[field]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f'invalid {field} for {key}')
        expected = row['actual_seconds'] if row['passed'] else 900
        if not math.isclose(row['charged_seconds'], expected, abs_tol=1e-6):
            raise ValueError(f'wrong charge for {key}')
        if row['passed'] and row['actual_seconds'] > 900:
            raise ValueError(f'late pass {key}')
        indexed[key] = row
    ids = sorted({k[0] for k in indexed})
    if len(ids) != 20 or len(indexed) != 40 or any((i, arm) not in indexed for i in ids for arm in ('A', 'B')):
        raise ValueError('expected exactly 20 complete paired tasks')
    for task in ids:
        a, b = indexed[task, 'A'], indexed[task, 'B']
        if a['seed'] != b['seed'] or a['order'] != b['order']:
            raise ValueError(f'pair seed or order differs for {task}')
    return ids, indexed


def interval(values, measure, rng, samples=10000):
    if not values:
        return None
    trials = sorted(measure([rng.choice(values) for _ in values]) for _ in range(samples))
    return trials[int(.025 * (samples - 1))], trials[int(.975 * (samples - 1))]


def metric(value, fmt='.2f'):
    return format(value, fmt) if value is not None else 'unavailable'


def percent(value):
    return f'{value:.2f}%' if value is not None else 'unavailable'


def diff(a, b):
    return b - a if a is not None and b is not None else None


def saving(a, b):
    return 100 * (1 - b / a) if a is not None and b is not None and a != 0 else None


def report(manifest, records, output, seed):
    ids, r = load_records(records)
    frozen = json.loads(Path(manifest).read_text())
    if set(ids) != {t['id'] for t in frozen['tasks']} or len(frozen['tasks']) != 20:
        raise ValueError('records differ from frozen tasks')
    attempts = frozen['attempts']
    expected = [(a['task_id'], a['arm'], a['order'], a['seed']) for a in attempts]
    if len(expected) != 40 or len(set((t, a) for t, a, _, _ in expected)) != 40:
        raise ValueError('invalid frozen attempts')
    for i in range(0, 40, 2):
        first, second = expected[i:i + 2]
        if first[0] != second[0] or first[2:] != second[2:] or {first[1], second[1]} != {'A', 'B'}:
            raise ValueError('invalid frozen pair')
    orders = [expected[i][2] for i in range(0, 40, 2)]
    if orders != list(range(1, 21)):
        raise ValueError('invalid frozen pair order')
    raw = [json.loads(s) for s in Path(records).read_text().splitlines() if s.strip()]
    if [(x['task_id'], x['arm'], x['order'], x['seed']) for x in raw] != expected:
        raise ValueError('records differ from frozen attempt sequence')
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    pairs = [(r[attempts[i]['task_id'], 'A'], r[attempts[i]['task_id'], 'B']) for i in range(0, 40, 2)]
    common = [(a, b) for a, b in pairs if a['passed'] and b['passed']]
    solved = {arm: sum(r[i, arm]['passed'] for i in ids) for arm in ('A', 'B')}
    gains = [a['task_id'] for a, b in pairs if not a['passed'] and b['passed']]
    losses = [a['task_id'] for a, b in pairs if a['passed'] and not b['passed']]
    both_fail = sum(not a['passed'] and not b['passed'] for a, b in pairs)
    charged = {arm: sum(r[i, arm]['charged_seconds'] for i in ids) for arm in ('A', 'B')}
    actual = {arm: sum(r[i, arm]['actual_seconds'] for i in ids) for arm in ('A', 'B')}
    startup = {arm: sum(r[i, arm]['startup_seconds'] for i in ids) for arm in ('A', 'B')}
    med = {arm: statistics.median(r[a['task_id'], arm]['actual_seconds'] for a, _ in common) if common else None for arm in ('A', 'B')}
    per_fix = {arm: actual[arm] / solved[arm] if solved[arm] else None for arm in ('A', 'B')}
    per_hour = {arm: solved[arm] * 3600 / actual[arm] if actual[arm] else None for arm in ('A', 'B')}
    paired_delta = [a['actual_seconds'] - b['actual_seconds'] for a, b in common]
    ratios = [a['actual_seconds'] / b['actual_seconds'] for a, b in common if b['actual_seconds'] > 0]
    rng = random.Random(seed)
    ci_charged = interval([a['charged_seconds'] - b['charged_seconds'] for a, b in pairs], statistics.mean, rng)
    ci_common = interval(paired_delta, statistics.median, rng)
    def fmt_ci(v):
        return f'[{v[0]:.2f}, {v[1]:.2f}]' if v else 'unavailable'
    fields = ['task_id', 'order', 'first_arm', 'seed']
    detail = ['status', 'reason', 'passed', 'startup_seconds', 'agent_seconds', 'verification_seconds', 'actual_seconds', 'charged_seconds', 'diagnostics']
    fields += [f'{arm}_{name}' for arm in ('A', 'B') for name in detail]
    with (out / 'paired.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for i, (a, b) in enumerate(pairs):
            row = {'task_id': a['task_id'], 'order': a['order'], 'first_arm': attempts[2*i]['arm'], 'seed': a['seed']}
            for arm, record in (('A', a), ('B', b)):
                for name in detail:
                    value = record.get(name, {})
                    row[f'{arm}_{name}'] = json.dumps(value, sort_keys=True) if name == 'diagnostics' else value
            w.writerow(row)
    if solved['B'] < solved['A']:
        lead = f"LessThink solved fewer tasks, {solved['B']} versus {solved['A']}."
    elif solved['B'] > solved['A']:
        lead = f"LessThink solved more tasks, {solved['B']} versus {solved['A']}."
    elif losses:
        lead = f"Both solved {solved['A']} tasks, with {len(losses)} stock successes lost and {len(gains)} gained."
    else:
        lead = f"Both solved {solved['A']} tasks, with no lost stock successes."
    lines = [
        '# Paired LessThink results', '', lead,
        f"Verified solves are stock {solved['A']}/20, LessThink {solved['B']}/20, difference {(solved['B']-solved['A'])*5:+d} percentage points.",
        f"Both passed {len(common)}, stock only {len(losses)}, LessThink only {len(gains)}, both failed {both_fail}.",
        f"Lost tasks are {', '.join(losses) or 'none'}. Gained tasks are {', '.join(gains) or 'none'}.", '',
        '| Measure | Stock | LessThink | Difference (LessThink − stock) |', '| --- | ---: | ---: | ---: |',
        f"| Verified solves out of 20 | {solved['A']} | {solved['B']} | {solved['B']-solved['A']:+d} |",
        f"| Median seconds on common solves (n={len(common)}) | {metric(med['A'])} | {metric(med['B'])} | {metric(diff(med['A'], med['B']))} |",
        f"| Mean charged seconds per task | {charged['A']/20:.2f} | {charged['B']/20:.2f} | {(charged['B']-charged['A'])/20:.2f} |",
        f"| Total charged seconds | {charged['A']:.2f} | {charged['B']:.2f} | {charged['B']-charged['A']:.2f} |",
        f"| Actual seconds per verified fix | {metric(per_fix['A'])} | {metric(per_fix['B'])} | {metric(diff(per_fix['A'], per_fix['B']))} |",
        f"| Verified fixes per scored hour | {metric(per_hour['A'])} | {metric(per_hour['B'])} | {metric(diff(per_hour['A'], per_hour['B']))} |",
        f"| Total startup seconds, excluded from scored time | {startup['A']:.2f} | {startup['B']:.2f} | {startup['B']-startup['A']:.2f} |", '',
        f"Median paired seconds saved, stock minus LessThink, is {metric(statistics.median(paired_delta) if paired_delta else None)}. The 95% paired bootstrap interval is {fmt_ci(ci_common)}.",
        f"Median paired speedup, stock divided by LessThink, is {metric(statistics.median(ratios) if len(ratios)==len(common) and ratios else None)}.",
        f"Mean charged seconds saved per task is {(charged['A']-charged['B'])/20:.2f}. The 95% paired bootstrap interval is {fmt_ci(ci_charged)}.",
        f"Common-solve median time saving is {percent(saving(med['A'], med['B']))}.",
        f"Charged time saving is {percent(saving(charged['A'], charged['B']))}.",
        f"Actual time per fix saving is {percent(saving(per_fix['A'], per_fix['B']))}.",
        f"Actual seconds across all attempts, including failures, are stock {actual['A']:.2f}, LessThink {actual['B']:.2f}. Verified solves are {solved['A']} and {solved['B']}, respectively.",
        f"Bootstrap resamples task IDs 10,000 times with seed {seed}. Each failed task is charged 900 seconds, a penalty score. One run per arm cannot measure repeat-run variability.",
        'Percent time savings use 100 × (1 − LessThink / stock). Speedup is a ratio.', ''
    ]
    for arm in ('A', 'B'):
        reasons = Counter(str(r[i, arm].get('reason', 'unknown')) for i in ids if not r[i, arm]['passed'])
        lines.append(f"{'Stock' if arm == 'A' else 'LessThink'} failure categories are " + (', '.join(f'{k}={v}' for k,v in sorted(reasons.items())) or 'none') + '.')
    lines += ['', 'The paired CSV contains the available per-attempt diagnostics. An absent counter is unavailable.', '']
    (out / 'report.md').write_text('\n'.join(lines))
    return out / 'report.md'


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--manifest', required=True)
    p.add_argument('--records', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--bootstrap-seed', type=int, required=True)
    args = p.parse_args()
    print(report(args.manifest, args.records, args.output, args.bootstrap_seed))
