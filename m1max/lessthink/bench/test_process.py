import os
import sys
import tempfile
import unittest
from process import run_agent


class ProcessProtocol(unittest.TestCase):
    def run_child(self, code, **kwargs):
        with tempfile.TemporaryDirectory() as cwd:
            return run_agent([sys.executable, '-c', code], b'example prompt', cwd=cwd,
                             env=os.environ.copy(), **kwargs)

    def test_ready_and_clean_exit(self):
        code = ("import sys; print('+DWARFSTAR_WAITING', file=sys.stderr, flush=True); "
                "assert sys.stdin.buffer.read() == b'example prompt'; print('private')")
        result = self.run_child(code, startup_timeout=3, deadline=3)
        self.assertEqual(result['status'], 'exited')
        self.assertEqual(result['exit_code'], 0)
        self.assertNotIn('private', str(result))

    def test_crash_before_ready(self):
        result = self.run_child('raise SystemExit(3)', startup_timeout=3)
        self.assertEqual(result['status'], 'startup_failure')

    def test_timeout(self):
        code = ("import sys,time; print('+DWARFSTAR_WAITING', file=sys.stderr, flush=True); "
                "sys.stdin.read(); time.sleep(10)")
        result = self.run_child(code, startup_timeout=3, deadline=.1)
        self.assertEqual(result['status'], 'timeout')

    def test_separate_process_group_is_cleaned_after_parent_exits(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, 'pid')
            code = """import os,sys,time
p=os.fork()
if p == 0:
    os.setpgid(0,0)
    time.sleep(30)
    os._exit(0)
open(sys.argv[1], 'w').write(str(p))
print('+DWARFSTAR_WAITING',file=sys.stderr,flush=True)
sys.stdin.read()
"""
            result = run_agent([sys.executable,'-c',code,path], b'go', cwd=td,
                               env=os.environ.copy(), startup_timeout=3, deadline=3)
            self.assertEqual(result['status'], 'exited')
            with open(path) as f:
                child = int(f.read())
            with self.assertRaises(ProcessLookupError):
                os.getsid(child)

    def test_wrong_marker_is_not_ready(self):
        result = self.run_child("import sys; print('x+DWARFSTAR_WAITING', file=sys.stderr)",
                                startup_timeout=3)
        self.assertEqual(result['status'], 'startup_failure')


if __name__ == '__main__':
    unittest.main()
