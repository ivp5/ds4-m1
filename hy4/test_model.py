"""Offline installer tests with a tiny two-shard stand-in."""
from contextlib import redirect_stdout
import hashlib
import io
from pathlib import Path
import tempfile
import unittest
from get_model import plan
from verify_files import verify


class Layout(unittest.TestCase):
    def test_plan_and_hashes(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as td:
            d = Path(td)
            second = 'converted-00002-of-00002.gguf'
            upstream = 'second.gguf'
            files = dict(first=b'weights', sidecar=b'layout')
            files[second] = b'copied'
            meta = dict(files={name:dict(bytes=len(b), sha256=hashlib.sha256(b).hexdigest())
                               for name, b in files.items()},
                        upstream_second_file='owner/source/' + upstream, upstream_revision='source-revision')
            cmd, link, n = plan(d, 'owner/converted', meta)
            self.assertEqual(n, sum(map(len, files.values())))
            self.assertEqual(len(cmd), 3)
            self.assertEqual([p.name for _, _, p, _ in cmd], ["first", "sidecar", upstream])
            self.assertIn('source-revision', cmd[2])
            self.assertEqual(link, (upstream, d / second))
            self.assertEqual(list(d.iterdir()), [])
            (d / upstream).write_bytes(files[second])
            cmd, link, n = plan(d, 'owner/converted', meta)
            self.assertEqual(len(cmd), 2)
            self.assertEqual(n, 13)
            link[1].symlink_to(link[0])
            for name in ('first', 'sidecar'):
                (d / name).write_bytes(files[name])
            self.assertEqual(plan(d, 'owner/converted', meta), ([], None, 0))
            with redirect_stdout(io.StringIO()):
                self.assertEqual(verify(d, meta), [])
                (d / upstream).write_bytes(b'broken')
                self.assertEqual(verify(d, meta), [second + ': incorrect SHA-256'])
            (d / upstream).write_bytes(b'x')
            with self.assertRaises(ValueError):
                plan(d, 'owner/converted', meta)
            with self.assertRaises(ValueError):
                plan(d, '--help', meta)

    def test_an_external_shard_is_linked_in_place(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as td:
            d = Path(td)
            source = d / 'already here.gguf'
            source.write_bytes(b'existing')
            meta = dict(files={'x-00002-of-00002.gguf':dict(bytes=8)},
                        upstream_second_file='a/b/other.gguf')
            c, pair, n = plan(d/'new', 'a/b', meta, source)
            self.assertEqual((c, n), ([], 0))
            self.assertEqual(pair[0], source.resolve())
