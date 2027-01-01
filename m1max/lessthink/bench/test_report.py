import json
from pathlib import Path
import tempfile
import unittest

import report


class ReportTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.p = Path(self.tmp.name)
        self.rows = []
        for i in range(20):
            for arm in ('A', 'B'):
                passed = not (i == 0 and arm == 'B')
                self.rows.append(dict(task_id=str(i), arm=arm, order=i+1, seed=i+1214,
                    status='pass' if passed else 'fail', reason='', passed=passed,
                    startup_seconds=3, agent_seconds=9, verification_seconds=1,
                    actual_seconds=10, charged_seconds=10 if passed else 900))
        self.manifest = {'tasks': [{'id': str(i)} for i in range(20)],
                         'attempts': [{k: r[k] for k in ('task_id','arm','order','seed')} for r in self.rows]}

    def tearDown(self):
        self.tmp.cleanup()

    def run_report(self):
        (self.p/'manifest.json').write_text(json.dumps(self.manifest))
        (self.p/'records.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in self.rows))
        return report.report(self.p/'manifest.json', self.p/'records.jsonl', self.p/'out', 42).read_text()

    def test_pair_statistics_and_determinism(self):
        result = self.run_report()
        self.assertIn('stock 20/20, LessThink 19/20', result)
        self.assertIn('Lost tasks are 0.', result)
        self.assertIn('Median paired seconds saved, stock minus LessThink, is 0.00', result)
        self.assertEqual(result, self.run_report())

    def test_missing_duplicate_extra(self):
        self.rows.pop()
        with self.assertRaises(ValueError): self.run_report()
        self.rows.append(self.rows[0])
        with self.assertRaises(ValueError): self.run_report()

    def test_manifest_and_penalty_mismatch(self):
        self.rows[0]['charged_seconds'] = 900
        with self.assertRaises(ValueError): self.run_report()
        self.rows[0]['charged_seconds'] = 10
        self.rows[0]['seed'] += 1
        with self.assertRaises(ValueError): self.run_report()

    def test_order_and_differences(self):
        self.rows[0], self.rows[1] = self.rows[1], self.rows[0]
        with self.assertRaises(ValueError): self.run_report()
        self.rows[0], self.rows[1] = self.rows[1], self.rows[0]
        result = self.run_report()
        self.assertIn('Difference (LessThink − stock)', result)
        import csv
        with (self.p/'out'/'paired.csv').open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([r['task_id'] for r in rows], [str(i) for i in range(20)])
        self.assertEqual(rows[0]['first_arm'], 'A')

    def test_empty_common_solves(self):
        for r in self.rows:
            r['passed'] = False
            r['status'] = 'fail'
            r['charged_seconds'] = 900
        result = self.run_report()
        self.assertIn('unavailable', result)
        self.assertIn('both failed 20', result)


if __name__ == '__main__':
    unittest.main()
