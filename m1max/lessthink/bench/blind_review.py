#!/usr/bin/env python3
"""Export shuffled patches for blind review and apply documented rejections.

Keep the mapping private from reviewers. The review file contains only review
IDs, task IDs and diffs. Decisions cannot turn an automated failure into a pass.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random
import re

import report


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_new(path, data):
    with Path(path).open('x') as f:
        f.write(data)


def export_reviews(records, state, review_file, private_map, seed):
    _, indexed = report.load_records(records)
    if Path(review_file).resolve() == Path(private_map).resolve():
        raise ValueError('review and mapping outputs must be separate')
    attempts = Path(state).resolve(strict=True) / 'attempts'
    source_rows = [json.loads(s) for s in Path(records).read_text().splitlines() if s.strip()]
    entries = []
    for row in source_rows:
        task, arm, order = row['task_id'], row['arm'], row['order']
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', task) or type(order) is not int or order < 0:
            raise ValueError('unsafe attempt identifier')
        path = attempts / f'{order:02}-{task}-{arm}' / 'diff.json'
        if not path.is_file():
            if row['passed']:
                raise ValueError(f'passing attempt has no diff: {task} {arm}')
            continue
        diff = json.loads(path.read_text())
        if not isinstance(diff, list):
            raise ValueError('invalid diff format')
        entries.append((task, arm, digest(path), diff))
    random.Random(seed).shuffle(entries)
    public = []
    mapping = []
    for i, (task, arm, sha, changes) in enumerate(entries, 1):
        review_id = f'R{i:03}'
        public.append({'review_id': review_id, 'task_id': task, 'changes': changes})
        mapping.append({'review_id': review_id, 'task_id': task, 'arm': arm, 'diff_sha256': sha})
    write_new(review_file, json.dumps({'version': 1, 'patches': public}, indent=2, ensure_ascii=True) + '\n')
    write_new(private_map, json.dumps({'version': 1, 'records_sha256': digest(records),
                                        'review_sha256': digest(review_file), 'seed': seed,
                                        'patches': mapping}, indent=2) + '\n')
    return len(public)


def apply_reviews(records, review_file, private_map, decisions, adjusted):
    source = Path(records)
    if source.resolve() == Path(adjusted).resolve():
        raise ValueError('adjusted records must be separate from raw records')
    report.load_records(source)
    mapping = json.loads(Path(private_map).read_text())
    if mapping.get('version') != 1 or mapping['records_sha256'] != digest(records) or mapping['review_sha256'] != digest(review_file):
        raise ValueError('records or review export changed after export')
    patches = mapping['patches']
    ids = [x['review_id'] for x in patches]
    if len(set(ids)) != len(ids):
        raise ValueError('duplicate review IDs in mapping')
    values = json.loads(Path(decisions).read_text())
    if not isinstance(values, list) or any(not isinstance(x, dict) for x in values):
        raise ValueError('decisions must be a list')
    by_id = {x.get('review_id'): x for x in values}
    if len(by_id) != len(values) or set(by_id) != set(ids):
        raise ValueError('each exported patch requires exactly one decision')
    rejections = {}
    for entry in patches:
        decision = by_id[entry['review_id']]
        if decision.get('decision') not in ('accept', 'reject'):
            raise ValueError('decision must be accept or reject')
        if decision['decision'] == 'reject':
            note = decision.get('reason')
            if not isinstance(note, str) or not note.strip():
                raise ValueError('a rejected patch requires a reason')
            rejections[entry['task_id'], entry['arm']] = (entry['review_id'], note.strip())
    rows = [json.loads(s) for s in source.read_text().splitlines() if s.strip()]
    for row in rows:
        key = row['task_id'], row['arm']
        if row['passed'] and key in rejections:
            review_id, reason = rejections[key]
            row.update(passed=False, status='fail', reason='blind_review', charged_seconds=900.0)
            row['review'] = {'review_id': review_id, 'reason': reason}
    write_new(adjusted, ''.join(json.dumps(row, sort_keys=True) + '\n' for row in rows))
    report.load_records(adjusted)
    return len(rejections)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    e = sub.add_parser('export')
    for flag in ('records', 'state', 'review-file', 'private-map'):
        e.add_argument('--' + flag, required=True)
    e.add_argument('--seed', type=int, required=True)
    a = sub.add_parser('apply')
    for flag in ('records', 'review-file', 'private-map', 'decisions', 'adjusted'):
        a.add_argument('--' + flag, required=True)
    args = p.parse_args()
    if args.command == 'export':
        print(f'Exported {export_reviews(args.records, args.state, args.review_file, args.private_map, args.seed)} patches')
    else:
        print(f'Recorded {apply_reviews(args.records, args.review_file, args.private_map, args.decisions, args.adjusted)} rejections')


if __name__ == '__main__':
    main()
