"""Freeze task recipes and local source archives before any scored attempt."""
import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
import subprocess
import sys
import dependency_integrity
from pathlib import Path

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def release(binary):
    binary = binary.absolute()
    directory = binary.parent
    commit = subprocess.check_output(['git', '-C', str(directory), 'rev-parse', 'HEAD'], text=True).strip()
    dirty = subprocess.check_output(['git', '-C', str(directory), 'status', '--porcelain',
                                     '--untracked-files=all'], text=True)
    if dirty:
        raise ValueError(f'worktree for {binary} must be clean')
    helpers = {}
    for name in ('MANIFEST', 'kernels.metal', 'hands', 'says.sh', 'trash/rm'):
        f = directory / name
        if f.is_file():
            helpers[name] = {'path': str(f.absolute()), 'sha256': digest(f)}
    if not {'MANIFEST', 'kernels.metal', 'hands', 'trash/rm'} <= helpers.keys():
        raise ValueError(f'required kernel, manifest or helper missing next to {binary}')
    return {'path': str(binary), 'sha256': digest(binary), 'commit': commit, 'helpers': helpers}


# Keep the recorded run reproducible and reject cross-generation comparisons.
PROJECTION_VERSIONS = {
    'f15e04dd6b9b0847fc329bbe9a204186867b2a3a': 1,
    'd7242879a81f0947ab35b7275ddf2179dc1ddf7f': 2,
    '385d65d8fb727555f5eed0dea88f6eca150f43e0': 3,
}


def validate_releases(stock, edited, pack_record):
    stock_build, edited_build = release(stock), release(edited)
    expected_base = stock_build['commit']
    if expected_base not in PROJECTION_VERSIONS or edited_build['commit'] == expected_base:
        raise ValueError('use distinct releases with stock at f15e04d, d724287 or 385d65d')
    subprocess.run(['git', '-C', str(edited.parent), 'merge-base', '--is-ancestor',
                    expected_base, edited_build['commit']], check=True)
    changed = subprocess.check_output(['git', '-C', str(edited.parent), 'diff', '--name-only',
                                       expected_base, edited_build['commit']], text=True).splitlines()
    if not changed or any(not f.startswith('m1max/') for f in changed):
        raise ValueError('edited source must change only m1max/')
    pack = json.loads(pack_record.read_text())
    if any(b['helpers']['MANIFEST']['sha256'] != pack.get('manifest_sha256')
           for b in (stock_build, edited_build)):
        raise ValueError('pack verification does not match both manifests')
    return stock_build, edited_build, pack


def prepare(cases, repos, output, stock, edited, vector, pack_record, seed, python=None):
    output.mkdir(parents=True, exist_ok=False)
    metadata = [json.loads(p.read_text()) for p in sorted(cases.glob('*/case.json'))]
    if len(metadata) != 20 or len({x['id'] for x in metadata}) != 20:
        raise ValueError('exactly 20 distinct prepared cases are required')
    groups = defaultdict(list)
    for case in metadata:
        if not re.fullmatch(r'[A-Za-z0-9_-]+', case.get('id', '')):
            raise ValueError('invalid task id')
        if case.get('difficulty') not in ('easy', 'hard'):
            raise ValueError(f'missing difficulty for {case["id"]}')
        groups[case['project'], case['difficulty']].append(case['id'])
    projects = Counter(c['project'] for c in metadata)
    if len(projects) != 5 or any(count != 4 for count in projects.values()):
        raise ValueError('require four tasks for each of five projects')
    if any(len(ids) != 2 for ids in groups.values()) or len(groups) != 10:
        raise ValueError('require two easy and two hard tasks per project')
    tasks = []
    for case in metadata:
        case_dir = cases / case['id']
        repo = repos / case['project']
        commit = case['broken_commit']
        if len(commit) != 40 or any(c not in '0123456789abcdef' for c in commit):
            raise ValueError(f'invalid commit for {case["id"]}')
        for key in ('prompt', 'allowed_files', 'visible_tests', 'hidden_tests', 'dependency_lock', 'reference_commit'):
            if key not in case:
                raise ValueError(f'missing {key} in {case["id"]}')
        if not case['visible_tests'] or not case['hidden_tests'] or not case['dependency_lock']:
            raise ValueError(f'unverified tests or dependencies in {case["id"]}')
        local = output / 'tasks' / case['id']
        local.mkdir(parents=True)
        archive = local / 'source.tar'
        with archive.open('wb') as f:
            subprocess.run(['git', '-C', str(repo), 'archive', '--format=tar', commit],
                           check=True, stdout=f)
        reference = local / 'reference.tar'
        ref_commit = case['reference_commit']
        if len(ref_commit) != 40 or any(c not in '0123456789abcdef' for c in ref_commit):
            raise ValueError(f'invalid reference commit for {case["id"]}')
        with reference.open('wb') as f:
            subprocess.run(['git', '-C', str(repo), 'archive', '--format=tar', ref_commit],
                           check=True, stdout=f)
        inputs = {}
        for name in [case['prompt'], *case['hidden_tests']]:
            src = (case_dir / name).resolve(strict=True)
            if not src.is_relative_to(case_dir.resolve()):
                raise ValueError('case input escapes its directory')
            target = local / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(src.read_bytes())
            inputs[name] = digest(target)
        lock = case['dependency_lock']
        if not isinstance(lock, dict):
            raise ValueError(f'invalid dependency lock for {case["id"]}')
        lock_inputs = {}
        for key in ('lock_file', 'wheel_hashes'):
            if key in lock:
                src = (case_dir / lock[key]).resolve(strict=True)
                if not src.is_relative_to(cases.resolve()):
                    raise ValueError('lock path escapes cases')
                target = local / ('dependency-' + key)
                target.write_bytes(src.read_bytes())
                lock_inputs[key] = {'path': str(target.relative_to(output)), 'sha256': digest(target)}
        tasks.append({**case, 'lock_inputs': lock_inputs, 'archive': str(archive.relative_to(output)),
                      'archive_sha256': digest(archive), 'reference_archive': str(reference.relative_to(output)),
                      'reference_sha256': digest(reference), 'input_sha256': inputs})
    randomizer = random.Random(seed)
    randomizer.shuffle(tasks)
    order_by_id = {}
    for key in sorted(groups):
        ids = list(groups[key])
        randomizer.shuffle(ids)
        order_by_id.update({ids[0]: 'AB', ids[1]: 'BA'})
    attempts = []
    for idx, case in enumerate(tasks):
        order = order_by_id[case['id']]
        pair_seed = randomizer.randrange(1, 2**31)
        attempts += [{'task_id': case['id'], 'arm': arm, 'order': idx + 1,
                      'seed': pair_seed} for arm in order]
    vector_path = vector.absolute()
    sidecar = Path(str(vector_path) + '.json')
    if not sidecar.is_file():
        raise ValueError('vector sidecar is required')
    if json.loads(sidecar.read_text()).get('output_sha256') != digest(vector_path):
        raise ValueError('vector sidecar does not match vector')
    requirements = sorted({r for t in tasks for r in t['dependency_lock']['requirements']})
    environment = dependency_integrity.snapshot(python or sys.executable, requirements)
    info = environment['environment']
    python_entry = Path(environment['python_path'])
    stock_build, edited_build, pack = validate_releases(stock, edited, pack_record)
    manifest = {'version': 1, 'seed': seed, 'tasks': tasks, 'attempts': attempts,
                'stock': stock_build,
                'edited': edited_build,
                'vector': {'path': str(vector_path), 'sha256': digest(vector_path),
                           'sidecar': str(sidecar), 'sidecar_sha256': digest(sidecar)},
                'python': {'path': str(python_entry), 'sha256': digest(python_entry),
                           'version': info['version'].split()[0]},
                'python_environment': environment,
                'dependency_paths': [info['prefix'], info['base_prefix']],
                'kernels': {name: {'path': str((p.parent / 'kernels.metal').absolute()),
                    'sha256': digest(p.parent / 'kernels.metal') if (p.parent / 'kernels.metal').is_file() else None}
                    for name, p in [('stock',stock),('edited',edited)]},
                'pack_verification': pack}
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
    (output / 'manifest.sha256').write_text(digest(output / 'manifest.json') + '\n')

def main():
    p = argparse.ArgumentParser()
    for opt in ('cases', 'repos', 'output', 'stock', 'edited', 'vector', 'pack-record'):
        p.add_argument('--' + opt, type=Path, required=True)
    p.add_argument('--seed', type=int, default=1214)
    p.add_argument('--python', type=Path, default=Path(sys.executable))
    a = p.parse_args()
    prepare(a.cases, a.repos, a.output, a.stock, a.edited, a.vector, a.pack_record, a.seed, a.python)

if __name__ == '__main__':
    main()
