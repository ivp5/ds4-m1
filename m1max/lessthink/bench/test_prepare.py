import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from prepare import prepare, digest
from unittest.mock import patch

class Prepare(unittest.TestCase):
    def test_freezes_pins_and_balances_pairs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root/'repos'/'sample'
            repo.mkdir(parents=True)
            def git(*args):
                return subprocess.check_output(['git','-C',str(repo),*args], stderr=subprocess.DEVNULL).decode().strip()
            git('init')
            (repo/'a.py').write_text('x=1\n')
            git('add','a.py')
            git('-c','user.name=test','-c','user.email=test@example.invalid','commit','-m','base')
            commit = git('rev-parse','HEAD')
            for project in range(5):
                (repo.parent/f'project{project}').symlink_to(repo, target_is_directory=True)
            cases = root/'cases'
            for i in range(20):
                case = cases/f'task-{i:02}'
                case.mkdir(parents=True)
                (case/'prompt.txt').write_text(f'prompt {i}')
                (case/'hidden.py').write_text('assert True\n')
                (case/'case.json').write_text(json.dumps({
                    'id':case.name,'project':f'project{i//4}','difficulty':('easy' if i%4<2 else 'hard'),'broken_commit':commit,
                    'reference_commit':commit,'prompt':'prompt.txt',
                    'allowed_files':['a.py'],'visible_tests':[['python3', '-c', 'pass']],
                    'hidden_tests':['hidden.py'],'dependency_lock':{'python':'3.14.7', 'requirements':[]}}))
            for name in ('stock','edited','vector'):
                (root/name).write_text(name)
            (root/'pack.json').write_text('{}')
            (root/'vector.json').write_text(json.dumps({'output_sha256': digest(root/'vector')}))
            out=root/'frozen'
            with patch('prepare.validate_releases', return_value=({'path': str(root/'stock'), 'sha256': digest(root/'stock'), 'commit': commit, 'helpers': {}}, {'path': str(root/'edited'), 'sha256': digest(root/'edited'), 'commit': commit, 'helpers': {}}, {})):
                prepare(cases,root/'repos',out,root/'stock',root/'edited',root/'vector',root/'pack.json',1214)
            m=json.loads((out/'manifest.json').read_text())
            self.assertEqual(len(m['attempts']),40)
            orders=[''.join(x['arm'] for x in m['attempts'][i:i+2]) for i in range(0,40,2)]
            self.assertEqual(orders.count('AB'),10)
            self.assertEqual(orders.count('BA'),10)
            by_id={v['id']:v for v in m['tasks']}
            for project in range(5):
                for difficulty in ('easy', 'hard'):
                    selected=[i for i in range(0,40,2)
                              if by_id[m['attempts'][i]['task_id']]['project']==f'project{project}'
                              and by_id[m['attempts'][i]['task_id']]['difficulty']==difficulty]
                    self.assertEqual(sorted(orders[i//2] for i in selected), ['AB','BA'])
            self.assertEqual((out/'manifest.sha256').read_text().strip(),digest(out/'manifest.json'))
            self.assertEqual(digest(out/m['tasks'][0]['archive']),m['tasks'][0]['archive_sha256'])
    def test_rejects_incomplete_cases(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'cases').mkdir()
            with self.assertRaisesRegex(ValueError,'20 distinct'):
                prepare(root/'cases',root,root/'out',root,root,root,root,1214)

if __name__ == '__main__': unittest.main()
