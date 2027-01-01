"""Audit the recorded comparison without model access or a network connection."""
import csv
import hashlib
import json
import math
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from bench import report


HERE = Path(__file__).resolve().parent
BENCH = HERE / 'bench'
RESULTS = HERE / 'results'
MANIFEST = BENCH / 'comparison.json'
RECORDS = RESULTS / 'attempts.jsonl'


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class RecordedComparison(unittest.TestCase):
    def test_frozen_inputs(self):
        manifest = json.loads(MANIFEST.read_text())
        # The current runner also handles v2 and v3. The inputs used to reconstruct,
        # grade and report the historical results have not changed.
        for script in ('grader.py', 'blind_review.py', 'report.py'):
            self.assertEqual(sha256(BENCH / script), manifest['scripts'][script], script)
        for case in manifest['tasks']:
            root = BENCH / 'cases' / case['id']
            self.assertEqual(sha256(root / 'case.json'), case['recipe'], case['id'])
            for name, digest in case['input_sha256'].items():
                self.assertEqual(sha256(root / name), digest, str(root / name))

    def test_recorded_harness(self):
        revision = 'c71afd8514df8348958b36f20fba07cc221c85c3'
        try:
            subprocess.run(['git', 'cat-file', '-e', revision], cwd=HERE,
                           stderr=subprocess.DEVNULL, check=True)
        except (FileNotFoundError, subprocess.CalledProcessError):
            self.skipTest('recorded harness commit unavailable in this source snapshot')
        for script, digest in json.loads(MANIFEST.read_text())['scripts'].items():
            original = subprocess.check_output(
                ['git', 'show', f'{revision}:m1max/lessthink/bench/{script}'], cwd=HERE)
            self.assertEqual(hashlib.sha256(original).hexdigest(), digest, script)

    def test_evidence(self):
        manifest = json.loads(MANIFEST.read_text())
        _, records = report.load_records(RECORDS)
        review = json.loads((RESULTS / 'review-decisions.json').read_text())
        self.assertEqual(sha256(RECORDS), review['records_sha256'])
        with (RESULTS / 'conditions.csv').open(newline='') as f:
            conditions = list(csv.DictReader(f))
        def by_attempt(collection):
            self.assertEqual(len(collection), len(records))
            by_key = {(v['task_id'], v['arm']): v for v in collection}
            self.assertEqual(set(by_key), set(records))
            return by_key

        machines = by_attempt(conditions)
        decisions = by_attempt(review['patches'])
        self.assertEqual(len({p['review_id'] for p in review['patches']}), 40)
        identity = {'sha256': manifest['direction_sha256'], 'version': 1, 'strength': '1'}
        for key, row in records.items():
            with self.subTest(attempt=key):
                machine, decision = machines[key], decisions[key]
                self.assertEqual(machine['diff_sha256'], decision['diff_sha256'])
                self.assertEqual(int(machine['order']), row['order'])
                self.assertEqual(machine['pack_open'], 'True')
                self.assertEqual(decision['decision'], 'accept' if row['passed'] else 'reject')
                self.assertEqual(row['diagnostics']['exit_code'], 0)
                self.assertEqual(row['diagnostics']['lessthink_identities'],
                                 [identity] if row['arm'] == 'B' else [])
                self.assertTrue(math.isclose(row['agent_seconds'] + row['verification_seconds'],
                                             row['actual_seconds'], abs_tol=1e-6))

    def test_regenerate(self):
        with TemporaryDirectory() as tmp:
            report.report(MANIFEST, RECORDS, tmp, 1214)
            for name in ('report.md', 'paired.csv'):
                self.assertEqual((Path(tmp) / name).read_bytes(), (RESULTS / name).read_bytes())


if __name__ == '__main__':
    unittest.main()
