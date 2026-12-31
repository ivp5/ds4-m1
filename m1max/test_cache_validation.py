#!/usr/bin/env python3
"""Regression tests for benchmark completeness and server shutdown."""
import argparse
import io
import json
from bench_cache import validate
from pathlib import Path
import re
import runpy
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
LOG = '''cache start remap=1 compact=1 budgets=64/8/0
cache totals slots=3584 resident=0
cache injection checkpoint=8 tier=moderate
cache shrink tier=moderate remap=1 compact=1 before=3584 after=3520 released=1 moved=1 rescued=0 bytes=0 deferred=0
cache totals slots=3520
cache resume_ms=60.000 output_index=11
cache totals slots=3520
'''

class Validation(unittest.TestCase):
    def validate(self, log):
        return validate(argparse.Namespace(after=8, resume_index=None), log, 'moderate', 'on', 'on', 3584, 3520)[1]

    def test_complete(self):
        self.assertEqual([], self.validate(LOG))

    def test_missing_resume(self):
        self.assertTrue(self.validate(re.sub(r'(?m)^cache resume_ms=.*\n', '', LOG)))

    def test_bad_resume(self):
        self.assertTrue(self.validate(LOG.replace('output_index=11', 'output_index=bad')))

    def test_missing_final_totals(self):
        self.assertTrue(self.validate(LOG[:LOG.rfind('cache totals ')]))

    def test_server_shutdown_crash_and_timeout(self):
        for mode in ('crash', 'timeout'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp) / 'result'
                class FakeServer:
                    def __init__(self, *args, stdout, **kwargs):
                        self.out = stdout
                        self.returncode = None
                        self.out.write(b'cache shrink tier=moderate released=1 deferred=0\n' * 2)
                        self.out.flush()
                    def poll(self): return self.returncode
                    def send_signal(self, sig):
                        if mode == 'crash': self.returncode = -11
                    def wait(self, timeout=None):
                        if self.returncode is None: raise subprocess.TimeoutExpired('server', timeout)
                        return self.returncode
                    def terminate(self): self.returncode = 0
                    def kill(self): self.returncode = -9
                calls = []
                def response(req, timeout):
                    if not req.data: return io.BytesIO(b'{}')
                    messages = json.loads(req.data)['messages']
                    calls.append(1)
                    if len(calls) in (2, 4):
                        with (out / 'server.log').open('a') as f:
                            f.write('cache lend count=1\n' if len(calls) == 2 else 'cache takeback count=1\n')
                    return io.BytesIO(json.dumps({'choices': [{'message': {'content': messages[0]['content']}}]}).encode())
                with patch.object(Path, 'is_file', return_value=True), patch('subprocess.Popen', FakeServer), patch('urllib.request.urlopen', response), patch('socket.socket') as sock, patch.object(sys, 'argv', ['test_cache_server.py', '--model', tmp, '--output', str(out)]):
                    sock.return_value.__enter__.return_value.getsockname.return_value = ('127.0.0.1', 8000)
                    with self.assertRaises(SystemExit):
                        runpy.run_path(str(ROOT / 'm1max/test_cache_server.py'), run_name='__main__')
                self.assertTrue(json.loads((out / 'result.json').read_text())['errors'])

if __name__ == '__main__': unittest.main()
