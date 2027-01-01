import importlib.metadata
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from dependency_integrity import snapshot, verify


class DependencyIntegrityTests(unittest.TestCase):
    def test_interpreter_and_version(self):
        frozen = snapshot(sys.executable, [])
        verify(frozen)
        frozen['python_sha256'] = '0' * 64
        with self.assertRaises(ValueError): verify(frozen)

    def test_reject_unpinned(self):
        for req in ['pytest', 'pytest>=1', 'pytest==1;python_version>3']:
            with self.assertRaises(ValueError): snapshot(sys.executable, [req])

    def test_detects_changed_distribution(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dist = root / 'sample-1.dist-info'
            dist.mkdir()
            (dist / 'METADATA').write_text('Name: sample\nVersion: 1\n')
            (dist / 'RECORD').write_text('sample.py,,\nsample-1.dist-info/METADATA,,\nsample-1.dist-info/RECORD,,\n')
            (root / 'sample.py').write_text('VALUE = 1\n')
            # Exercise the same metadata scanner in a separate isolated subprocess.
            from dependency_integrity import PROBE
            import subprocess, json
            code = 'import sys; sys.path.insert(0, sys.argv.pop(1));\n' + PROBE
            def probe():
                return subprocess.check_output([sys.executable, '-I', '-B', '-c', code, str(root), json.dumps(['sample==1'])], text=True)
            old = probe()
            (root / 'sample.py').write_text('VALUE = 2\n')
            self.assertNotEqual(old, probe())
            (dist / 'RECORD').write_text('sample.py,sha256=bad,\nsample-1.dist-info/METADATA,,\nsample-1.dist-info/RECORD,,\n')
            with self.assertRaises(subprocess.CalledProcessError): probe()


if __name__ == '__main__': unittest.main()
