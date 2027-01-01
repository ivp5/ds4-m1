import os
import tempfile
import unittest
from pathlib import Path
from dulwich.ignore import IgnoreFilterManager
from dulwich.repo import Repo

class Check(unittest.TestCase):
    def test_linked_worktree_exclude(self):
        with tempfile.TemporaryDirectory() as tmp:
            with Repo.init(os.path.join(tmp, 'main'), mkdir=True) as repo:
                repo.get_worktree().commit(message=b'Initial', author=b'Test <a@b>', committer=b'Test <a@b>')
                Path(repo.controldir(), 'info', 'exclude').write_bytes(b'/excluded\n')
                with Repo._init_new_working_directory(os.path.join(tmp, 'linked'), repo, mkdir=True) as linked:
                    self.assertIs(True, IgnoreFilterManager.from_repo(linked).is_ignored('excluded'))

if __name__ == '__main__': unittest.main()
