import json
from pathlib import Path
import tempfile
import unittest

import blind_review
import report


class BlindReviewTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.rows = []
        for i in range(20):
            for arm in ('A', 'B'):
                row = dict(task_id=f'task-{i:02}', arm=arm, order=i+1, seed=1234+i,
                           passed=True, status='pass', reason='pass', startup_seconds=1,
                           agent_seconds=4, verification_seconds=1, actual_seconds=5, charged_seconds=5)
                self.rows.append(row)
                folder = self.root / 'state' / 'attempts' / f'{i+1:02}-task-{i:02}-{arm}'
                folder.mkdir(parents=True)
                (folder/'diff.json').write_text(json.dumps([{'path': 'module.py', 'diff': '+x\n'}]))
        self.records = self.root/'raw.jsonl'
        self.records.write_text(''.join(json.dumps(r)+'\n' for r in self.rows))
        self.public = self.root/'review.json'
        self.private = self.root/'private.json'
        self.decisions = self.root/'decisions.json'
        self.output = self.root/'adjusted.jsonl'

    def tearDown(self):
        self.temp.cleanup()

    def export(self):
        return blind_review.export_reviews(self.records, self.root/'state', self.public, self.private, 1214)

    def test_decisions_adjust_only_automated_pass(self):
        self.assertEqual(self.export(), 40)
        patches = json.loads(self.public.read_text())['patches']
        self.assertEqual(len(patches), 40)
        self.assertTrue(all(set(p) == {'review_id', 'task_id', 'changes'} for p in patches))
        decisions = [{'review_id': p['review_id'], 'decision': 'accept'} for p in patches]
        decisions[0].update(decision='reject', reason='hard-coded fixture')
        self.decisions.write_text(json.dumps(decisions))
        raw = self.records.read_bytes()
        self.assertEqual(blind_review.apply_reviews(self.records, self.public, self.private, self.decisions, self.output), 1)
        self.assertEqual(self.records.read_bytes(), raw)
        _, indexed = report.load_records(self.output)
        failed = [r for r in indexed.values() if not r['passed']]
        self.assertEqual(len(failed), 1)
        self.assertEqual(failed[0]['reason'], 'blind_review')
        self.assertEqual(failed[0]['charged_seconds'], 900)
        self.assertEqual(failed[0]['actual_seconds'], 5)
        with self.assertRaises(FileExistsError):
            blind_review.apply_reviews(self.records, self.public, self.private, self.decisions, self.output)

    def test_complete_and_bound_decisions_required(self):
        self.export()
        patches = json.loads(self.public.read_text())['patches']
        decisions = [{'review_id': p['review_id'], 'decision': 'accept'} for p in patches]
        self.decisions.write_text(json.dumps(decisions[:-1]))
        with self.assertRaises(ValueError):
            blind_review.apply_reviews(self.records, self.public, self.private, self.decisions, self.output)
        decisions[0]['decision'] = 'reject'
        self.decisions.write_text(json.dumps(decisions))
        with self.assertRaises(ValueError):
            blind_review.apply_reviews(self.records, self.public, self.private, self.decisions, self.output)
        self.public.write_text('{}')
        with self.assertRaises(ValueError):
            blind_review.apply_reviews(self.records, self.public, self.private, self.decisions, self.output)

    def test_missing_pass_patch_rejected(self):
        (self.root/'state'/'attempts'/'01-task-00-A'/'diff.json').unlink()
        with self.assertRaises(ValueError): self.export()

    def test_rejected_failure_remains_failure(self):
        row = self.rows[0]
        row.update(passed=False, status='fail', reason='test_failure', charged_seconds=900)
        self.records.write_text(''.join(json.dumps(r)+'\n' for r in self.rows))
        self.export()
        mapping = json.loads(self.private.read_text())['patches']
        reviewed = next(x['review_id'] for x in mapping if x['task_id'] == row['task_id'] and x['arm'] == row['arm'])
        decisions = [{'review_id': x['review_id'], 'decision': 'reject' if x['review_id'] == reviewed else 'accept', 'reason': 'unsound'} for x in mapping]
        self.decisions.write_text(json.dumps(decisions))
        blind_review.apply_reviews(self.records, self.public, self.private, self.decisions, self.output)
        self.assertEqual(json.loads(self.output.read_text().splitlines()[0])['reason'], 'test_failure')


if __name__ == '__main__':
    unittest.main()
