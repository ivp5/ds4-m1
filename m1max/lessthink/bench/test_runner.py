"""Unscored runner fixtures. No model, network or platform sandbox is used."""
from contextlib import contextmanager
import io
from itertools import product
import json
from pathlib import Path
import tarfile
import tempfile
import sys
import unittest
from unittest.mock import patch

import runner


class Clock:
    def __init__(self):
        self.now = 100.0

    def monotonic(self):
        return self.now


class AttemptTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.root = self.base / 'frozen'
        self.state = self.base / 'state'
        (self.root / 'tasks' / 'case').mkdir(parents=True)
        self.state.mkdir()
        (self.root / 'tasks' / 'case' / 'prompt.txt').write_bytes(b'fix the bug\n')
        with tarfile.open(self.root / 'source.tar', 'w') as archive:
            for name, data in (('code.py', b'broken\n'), ('locked.py', b'untouched\n')):
                info = tarfile.TarInfo(name)
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))
        self.data = {'python': {'path': '/usr/bin/python3'}}
        self.task = {'id': 'case', 'archive': 'source.tar', 'prompt': 'prompt.txt',
                     'allowed_files': ['code.py'], 'visible_tests': [['python', 'visible.py']],
                     'hidden_tests': ['hidden.py']}
        self.attempt = {'task_id': 'case', 'arm': 'A', 'order': 1, 'seed': 1214}
        self.clock = Clock()

    def run_case(self, *, status='exited', exit_code=0, patch_text='fixed\n',
                 checks=('passed', 'passed'), agent_time=12, grade_time=5):
        submitted = self.clock.now

        def agent(data, task, attempt, tree, scratch, prompt):
            self.assertEqual(prompt, b'fix the bug\n')
            if patch_text is not None:
                (tree / 'code.py').write_text(patch_text)
            self.clock.now += agent_time
            return {'status': status, 'startup_seconds': 3.0, 'agent_seconds': agent_time,
                    'submitted_monotonic': submitted, 'exit_code': exit_code}

        def grade(root, task, tree, scratch, data, deadline):
            self.assertEqual(deadline, submitted + 900)
            self.assertEqual((tree / 'code.py').read_text(), patch_text)
            self.clock.now += grade_time
            return list(checks)

        with patch.object(runner, 'initialise_git'), patch.object(runner, 'execute_agent', side_effect=agent), \
             patch.object(runner, 'test_tree', side_effect=grade), patch.object(runner.time, 'monotonic', self.clock.monotonic):
            return runner.attempt_one(self.root, self.state, self.data, self.task, self.attempt)

    def test_correct_patch_includes_grading_in_elapsed_time(self):
        row = self.run_case()
        self.assertTrue(row['passed'])
        self.assertEqual(row['reason'], 'pass')
        self.assertEqual(row['startup_seconds'], 3.0)
        self.assertEqual(row['agent_seconds'], 12)
        self.assertEqual(row['verification_seconds'], 5)
        self.assertEqual(row['actual_seconds'], 17)
        self.assertEqual(row['charged_seconds'], 17)
        self.assertEqual(row['changed_files'], ['code.py'])
        saved = json.loads((self.state / 'attempts/01-case-A/result.json').read_text())
        self.assertEqual(saved, row)

    def test_wrong_patch_gets_full_penalty(self):
        row = self.run_case(patch_text='wrong\n', checks=('passed', 'failed'))
        self.assertFalse(row['passed'])
        self.assertEqual(row['reason'], 'test_failure')
        self.assertEqual(row['actual_seconds'], 17)
        self.assertEqual(row['charged_seconds'], 900)

    def test_crash_gets_full_penalty_without_grading(self):
        row = self.run_case(exit_code=7)
        self.assertFalse(row['passed'])
        self.assertEqual(row['reason'], 'agent_exit')
        self.assertEqual(row['actual_seconds'], 12)
        self.assertEqual(row['verification_seconds'], 0)
        self.assertEqual(row['charged_seconds'], 900)

    def test_agent_timeout_gets_full_penalty(self):
        row = self.run_case(status='timeout', agent_time=900)
        self.assertEqual(row['reason'], 'timeout')
        self.assertFalse(row['passed'])
        self.assertEqual(row['actual_seconds'], 900)
        self.assertEqual(row['charged_seconds'], 900)

    def test_grading_cannot_overrun_deadline(self):
        row = self.run_case(agent_time=899, grade_time=2)
        self.assertEqual(row['reason'], 'timeout')
        self.assertFalse(row['passed'])
        self.assertEqual(row['actual_seconds'], 900)
        self.assertEqual(row['diagnostics']['post_deadline_seconds'], 1)
        self.assertEqual(row['verification_seconds'], 1)
        self.assertEqual(row['charged_seconds'], 900)

    def test_scope_violation_cannot_pass(self):
        def agent(data, task, attempt, tree, scratch, prompt):
            (tree / 'locked.py').write_text('tampered\n')
            self.clock.now += 2
            return {'status': 'exited', 'exit_code': 0, 'startup_seconds': 1,
                    'agent_seconds': 2, 'submitted_monotonic': 100.0}
        with patch.object(runner, 'initialise_git'), patch.object(runner, 'execute_agent', side_effect=agent), \
             patch.object(runner.time, 'monotonic', self.clock.monotonic):
            row = runner.attempt_one(self.root, self.state, self.data, self.task, self.attempt)
        self.assertFalse(row['passed'])
        self.assertEqual(row['reason'], 'invalid_patch')
        self.assertEqual(row['charged_seconds'], 900)

    def test_identity_mismatch_is_saved_and_stops_scoring(self):
        result = {'status': 'identity_failure', 'startup_seconds': 4.0,
                  'lessthink_identities': [{'strength': '1', 'sha256': '0' * 64, 'version': 1}]}
        self.attempt['arm'] = 'B'
        with patch.object(runner, 'initialise_git'), patch.object(runner, 'execute_agent', return_value=result), \
             patch.object(runner.time, 'monotonic', self.clock.monotonic):
            with self.assertRaisesRegex(RuntimeError, 'identity_failure'):
                runner.attempt_one(self.root, self.state, self.data, self.task, self.attempt)
        saved = json.loads((self.state / 'attempts/01-case-B/result.json').read_text())
        self.assertFalse(saved['passed'])
        self.assertEqual(saved['reason'], 'identity_failure')
        self.assertEqual(saved['startup_seconds'], 4)
        self.assertEqual(saved['actual_seconds'], 0)
        self.assertEqual(saved['charged_seconds'], 900)
        self.assertTrue((self.state / 'blocked.json').exists())

    @contextmanager
    def startup_pair(self, state, arms, status, failed_arm):
        manifest = self.root / 'manifest.json'
        manifest.write_text('{}')
        for phase in ('preflight', 'warmup'):
            runner.atomic_json(state / (phase + '.json'),
                               {'manifest_sha256': runner.integrity.digest(manifest)})
        attempts = [dict(self.attempt, arm=arm) for arm in arms]
        self.data.update(tasks=[self.task], attempts=attempts, python_environment={},
                         pack_verification={'pack': 'model'})
        calls = []

        def agent(data, task, attempt, tree, scratch, prompt):
            calls.append(attempt['arm'])
            if attempt['arm'] == failed_arm:
                return {'status': status, 'startup_seconds': 7.0}
            (tree / 'code.py').write_text('fixed\n')
            return {'status': 'exited', 'startup_seconds': 2.0, 'exit_code': 0,
                    'submitted_monotonic': self.clock.now - 12, 'agent_seconds': 12}

        with patch.object(runner.integrity, 'load_frozen', return_value=self.data), \
             patch.object(runner.dependency_integrity, 'verify'), \
             patch.object(runner.machine, 'require_benchmark_hardware'), \
             patch.object(runner, 'initialise_git'), patch.object(runner, 'execute_agent', side_effect=agent), \
             patch.object(runner, 'test_tree', return_value=['passed', 'passed']) as grade, \
             patch.object(runner.time, 'monotonic', self.clock.monotonic):
            yield calls, grade

    def check_startup_pair(self, arms, status, failed_arm='A'):
        with self.startup_pair(self.state, arms, status, failed_arm) as (calls, grade):
            if failed_arm == 'B':
                with self.assertRaisesRegex(RuntimeError, status):
                    runner.run_pairs(self.root, self.state)
                with self.assertRaisesRegex(RuntimeError, 'blocks this comparison'):
                    runner.run_pairs(self.root, self.state, recover='cannot clear a blocked freeze')
                self.assertEqual(calls, ['B'])
                self.assertFalse((self.state / 'attempts.jsonl').exists())
                grade.assert_not_called()
                return
            runner.run_pairs(self.root, self.state)
            runner.run_pairs(self.root, self.state)  # A normal resume cannot replay the failure.
            self.assertEqual(calls, list(arms))
            grade.assert_called_once()

        rows = runner.read_rows(self.state / 'attempts.jsonl')
        self.assertEqual([r['arm'] for r in rows], list(arms))
        stock, edited = sorted(rows, key=lambda row: row['arm'])
        self.assertEqual(stock, json.loads((self.state / 'attempts/01-case-A/result.json').read_text()))
        self.assertFalse(stock['passed'])
        self.assertEqual(stock['reason'], status)
        self.assertEqual(stock['startup_seconds'], 7.0)
        self.assertEqual(stock['charged_seconds'], 900)
        for field in ('agent_seconds', 'verification_seconds', 'actual_seconds'):
            self.assertEqual(stock[field], 0)
        self.assertTrue(edited['passed'])
        self.assertEqual(edited['charged_seconds'], 12)
        for name in ('blocked.json', 'running.json', 'interruptions'):
            self.assertFalse((self.state / name).exists())

    def test_stock_startup_failure_first_counts_once(self):
        self.check_startup_pair('AB', 'startup_failure')

    def test_stock_startup_timeout_second_keeps_edited_result(self):
        self.check_startup_pair('BA', 'startup_timeout')

    def test_edited_startup_failure_blocks_recovery(self):
        self.check_startup_pair('BA', 'startup_failure', failed_arm='B')

    def test_saved_edited_startup_failure_survives_interruption(self):
        atomic_json = runner.atomic_json

        def interrupt_after_receipt(path, value):
            atomic_json(path, value)
            if path.name == 'result.json' and value.get('arm') == 'B':
                raise InterruptedError('injected interruption')

        failures = ('startup_failure', 'startup_timeout', 'identity_failure')
        for arms, status, recovery in product(('AB', 'BA'), failures, (None, 'external interruption')):
            with self.subTest(arms=arms, status=status, recovery=recovery):
                state = self.base / f'{arms}-{status}-{bool(recovery)}'
                state.mkdir()
                with self.startup_pair(state, arms, status, 'B') as (calls, _):
                    with patch.object(runner, 'atomic_json', side_effect=interrupt_after_receipt):
                        with self.assertRaisesRegex(InterruptedError, 'injected interruption'):
                            runner.run_pairs(self.root, state)
                    block = state / 'blocked.json'
                    receipt = state / 'attempts/01-case-B/result.json'
                    before = receipt.read_bytes()
                    self.assertEqual(json.loads(before)['reason'], status)
                    self.assertFalse(block.exists())
                    with self.assertRaisesRegex(RuntimeError, 'blocks this comparison'):
                        runner.run_pairs(self.root, state, recover=recovery)
                    self.assertEqual(calls, ['A', 'B'] if arms == 'AB' else ['B'])
                    self.assertEqual(json.loads(block.read_text())['attempt'], '01-case-B')
                    self.assertEqual(receipt.read_bytes(), before)
                    self.assertTrue((state / 'running.json').is_file())
                    self.assertFalse((state / 'attempts.jsonl').exists())
                    self.assertFalse((state / 'interruptions').exists())


class IdentityProtocolTests(unittest.TestCase):
    def test_known_stock_revisions_select_expected_projection_version(self):
        self.assertEqual(runner.prepare.PROJECTION_VERSIONS, {
            'f15e04dd6b9b0847fc329bbe9a204186867b2a3a': 1,
            'd7242879a81f0947ab35b7275ddf2179dc1ddf7f': 2,
            '385d65d8fb727555f5eed0dea88f6eca150f43e0': 3,
        })

    def test_wrong_identity_fails_before_prompt_is_sent(self):
        expected = {'strength': '1', 'sha256': 'a' * 64, 'version': 1}
        code = ("import sys; "
                "print('ds4: lessthink strength=1 sha256='+'b'*64+' version=1', file=sys.stderr, flush=True); "
                "print('+DWARFSTAR_WAITING', file=sys.stderr, flush=True); "
                "data=sys.stdin.buffer.read(); open('submitted','wb').write(data)")
        with tempfile.TemporaryDirectory() as td:
            out = runner.process.run_agent([sys.executable, '-c', code], b'prompt', cwd=td,
                                           env={}, startup_timeout=3, deadline=3,
                                           expected_identity=expected)
            self.assertEqual(out['status'], 'identity_failure')
            self.assertFalse((Path(td) / 'submitted').exists())
            self.assertNotIn('submitted_monotonic', out)
            self.assertNotIn('agent_seconds', out)

    def test_v2_rejects_v1_before_submission(self):
        expected = {'strength': '1', 'sha256': 'a' * 64, 'version': 2}
        code = ("import sys; "
                "print('ds4: lessthink strength=1 sha256='+'a'*64+' version=1', file=sys.stderr, flush=True); "
                "print('+DWARFSTAR_WAITING', file=sys.stderr, flush=True); "
                "sys.stdin.buffer.read()")
        with tempfile.TemporaryDirectory() as td:
            result = runner.process.run_agent([sys.executable, '-c', code], b'prompt', cwd=td,
                                              env={}, startup_timeout=3, deadline=3,
                                              expected_identity=expected)
            self.assertEqual(result['status'], 'identity_failure')
            self.assertNotIn('submitted_monotonic', result)

    def test_v3_rejects_v2_before_submission(self):
        expected = {'strength': '1', 'sha256': 'a' * 64, 'version': 3}
        code = ("import sys; "
                "print('ds4: lessthink strength=1 sha256='+'a'*64+' version=2', file=sys.stderr, flush=True); "
                "print('+DWARFSTAR_WAITING', file=sys.stderr, flush=True); "
                "sys.stdin.buffer.read()")
        with tempfile.TemporaryDirectory() as td:
            result = runner.process.run_agent([sys.executable, '-c', code], b'prompt', cwd=td,
                                              env={}, startup_timeout=3, deadline=3,
                                              expected_identity=expected)
            self.assertEqual(result['status'], 'identity_failure')
            self.assertNotIn('submitted_monotonic', result)

    def test_correct_identity_submits_prompt(self):
        for version in (1, 2, 3):
            with self.subTest(version=version):
                self.check_identity(version)

    def check_identity(self, version):
        expected = {'strength': '1', 'sha256': 'a' * 64, 'version': version}
        code = ("import sys; "
                f"print('ds4: lessthink strength=1 sha256='+'a'*64+' version={version}', file=sys.stderr, flush=True); "
                "print('+DWARFSTAR_WAITING', file=sys.stderr, flush=True); "
                "assert sys.stdin.buffer.read() == b'prompt'")
        with tempfile.TemporaryDirectory() as td:
            out = runner.process.run_agent([sys.executable, '-c', code], b'prompt', cwd=td,
                                           env={}, startup_timeout=3, deadline=3,
                                           expected_identity=expected)
            self.assertEqual(out['status'], 'exited')
            self.assertEqual(out['exit_code'], 0)
            self.assertEqual(out['lessthink_identities'], [expected])


class PairTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.root = self.base / 'frozen'
        self.state = self.base / 'state'
        self.root.mkdir()
        self.state.mkdir()
        (self.root / 'manifest.json').write_text('{}\n')
        sha = runner.integrity.digest(self.root / 'manifest.json')
        for name in ('preflight', 'warmup'):
            (self.state / (name + '.json')).write_text(json.dumps({'manifest_sha256': sha}))
        self.attempts = [{'task_id': 'case', 'arm': arm, 'order': 1, 'seed': 1214}
                         for arm in ('A', 'B')]
        self.data = {'attempts': self.attempts, 'tasks': [{'id': 'case'}], 'pack_verification': {'pack': 'model'},
                     'python_environment': {}}

    def test_hardware_failure_precedes_fixtures_warmup_and_scoring(self):
        fresh = self.base / 'new-state'
        with patch.object(runner.integrity, 'load_frozen', return_value=self.data), \
             patch.object(runner.machine, 'require_benchmark_hardware',
                          side_effect=RuntimeError('bad hardware')) as gate, \
             patch.object(runner, 'execute_agent') as launch:
            for phase, state, volume in ((runner.preflight, fresh, fresh.parent),
                                         (runner.warmup, self.state, self.state),
                                         (runner.run_pairs, self.state, self.state)):
                with self.subTest(phase=phase.__name__), self.assertRaisesRegex(RuntimeError, 'bad hardware'):
                    phase(self.root, state)
                gate.assert_called_with('model', volume)
            launch.assert_not_called()
        self.assertFalse(fresh.exists())
        self.assertFalse((self.state / 'warmup').exists())
        self.assertFalse((self.state / 'running.json').exists())

    def test_mismatched_receipt_prevents_recovery(self):
        runner.atomic_json(self.state / 'running.json', self.attempts[1])
        path = self.state / 'attempts/01-case-B/result.json'
        path.parent.mkdir(parents=True)
        runner.atomic_json(path, dict(self.attempts[1], seed=42, reason='pass'))
        with self.assertRaisesRegex(ValueError, 'does not match'):
            runner.recover_pair(self.state, 'interruption')
        self.assertTrue(path.exists())
        self.assertFalse((self.state / 'interruptions').exists())

    def test_interrupted_pair_is_preserved_and_repeated_together(self):
        self.check_interrupted_pair()

    def test_interruption_after_edited_success_allows_recovery(self):
        self.attempts.reverse()
        self.check_interrupted_pair()

    def check_interrupted_pair(self):
        expected = [(a['arm'], a['seed']) for a in self.attempts]
        calls = []
        def attempt(root, state, data, task, item):
            calls.append((item['arm'], item['seed']))
            path = state / 'attempts' / f"01-case-{item['arm']}"
            path.mkdir()
            (path / 'evidence.txt').write_text(item['arm'])
            if len(calls) == 2:
                raise RuntimeError('external interruption')
            result = {**item, 'passed': True, 'status': 'pass', 'reason': 'pass',
                      'actual_seconds': 10, 'charged_seconds': 10}
            runner.atomic_json(path / 'result.json', result)
            return result

        with patch.object(runner.integrity, 'load_frozen', return_value=self.data), \
             patch.object(runner.machine, 'require_benchmark_hardware'), \
             patch.object(runner.dependency_integrity, 'verify'), patch.object(runner, 'attempt_one', side_effect=attempt):
            with self.assertRaisesRegex(RuntimeError, 'external interruption'):
                runner.run_pairs(self.root, self.state)
            self.assertFalse((self.state / 'attempts.jsonl').exists())
            self.assertTrue((self.state / 'running.json').exists())
            with self.assertRaisesRegex(RuntimeError, 'explicitly recovered'):
                runner.run_pairs(self.root, self.state)
            runner.run_pairs(self.root, self.state, recover='external interruption')
            self.assertEqual(calls, expected * 2)
            rows = runner.read_rows(self.state / 'attempts.jsonl')
            self.assertEqual([(r['arm'], r['seed']) for r in rows], expected)
            self.assertEqual([r['charged_seconds'] for r in rows], [10, 10])
            self.assertFalse((self.state / 'running.json').exists())
            saved = list((self.state / 'interruptions').iterdir())
            self.assertEqual(len(saved), 1)
            self.assertEqual((saved[0] / 'reason.txt').read_text(), 'external interruption\n')
            self.assertTrue((saved[0] / '01-case-A/evidence.txt').exists())
            self.assertTrue((saved[0] / '01-case-B/evidence.txt').exists())
            runner.run_pairs(self.root, self.state)
            self.assertEqual(len(calls), 4)


if __name__ == '__main__':
    unittest.main()
