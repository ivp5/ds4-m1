import io
from pathlib import Path
import tarfile
import tempfile
import unittest
from grader import reconstruct, unpack


class Grader(unittest.TestCase):
    def test_reconstruct_and_reject_tampering(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            archive=root/'base.tar'
            with tarfile.open(archive, 'w') as tar:
                for name, data in [('a.py',b'old'),('locked.py',b'test')]:
                    info=tarfile.TarInfo(name)
                    info.size=len(data)
                    tar.addfile(info,io.BytesIO(data))
            submission=root/'submission'
            submission.mkdir()
            (submission/'a.py').write_text('fixed')
            (submission/'locked.py').write_text('test')
            self.assertEqual(reconstruct(archive,submission,root/'graded',['a.py']),['a.py'])
            self.assertEqual((root/'graded/a.py').read_text(),'fixed')
            (submission/'locked.py').write_text('weakened')
            with self.assertRaisesRegex(ValueError,'outside'):
                reconstruct(archive,submission,root/'bad',['a.py'])

    def test_document_aliases(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            archive = root / 'base.tar'
            for i, name in enumerate(('../a.md', '../../a.md')):
                with tarfile.open(archive, 'w') as tar:
                    info = tarfile.TarInfo('a.md')
                    info.size = 2
                    tar.addfile(info, io.BytesIO(b'ok'))
                    alias = tarfile.TarInfo('docs/a.md')
                    alias.type, alias.linkname = tarfile.SYMTYPE, name
                    tar.addfile(alias)
                if i:
                    with self.assertRaisesRegex(ValueError, 'escapes'):
                        unpack(archive, root / 'bad')
                else:
                    unpack(archive, root / 'tree')
                    copy = root / 'tree/docs/a.md'
                    self.assertFalse(copy.is_symlink())
                    self.assertEqual(copy.read_bytes(), b'ok')

    def test_rejects_symlinks(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            archive=root/'base.tar'
            with tarfile.open(archive,'w'): pass
            submission=root/'submission'
            submission.mkdir()
            (submission/'link').symlink_to('/etc/passwd')
            with self.assertRaisesRegex(ValueError,'link'):
                reconstruct(archive,submission,root/'graded',['link'])

if __name__ == '__main__': unittest.main()
