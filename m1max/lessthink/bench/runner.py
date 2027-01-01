#!/usr/bin/env python3
"""Frozen, paired benchmark orchestration. Results remain outside agent sandboxes."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time

import blind_review
import dependency_integrity
import grader
import integrity
import machine
import prepare
import process
import report
import sandbox


STARTUP_FAILURES = ('startup_timeout', 'startup_failure', 'identity_failure')
BLOCKED_MESSAGE = 'B startup failure blocks this comparison; investigate and prepare a new freeze'


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + '.' + str(time.time_ns()) + '.new')
    with tmp.open('x') as f:
        json.dump(value, f, indent=2, sort_keys=True)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def clean_env(home, tmp, python):
    # Never pass credentials, steering settings, proxies or user customisations.
    return {'HOME': str(home), 'TMPDIR': str(tmp),
            'PATH': str(Path(python).parent) + ':/usr/bin:/bin:/usr/sbin:/sbin',
            'LANG': 'C.UTF-8', 'LC_ALL': 'C.UTF-8',
            'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONNOUSERSITE': '1',
            'PYTHONHASHSEED': '0', 'PYTEST_DISABLE_PLUGIN_AUTOLOAD': '1',
            'PYTEST_ADDOPTS': '-p no:cacheprovider',
            'GIT_CONFIG_NOSYSTEM': '1', 'GIT_TERMINAL_PROMPT': '0'}


def make_profile(path, workspace, readable, writable, *, agent_tmp_existing=None):
    path.write_text(sandbox.profile(workspace, readable, writable,
                                    agent_tmp_existing=agent_tmp_existing))


def run_checked(argv, *, cwd, env, seconds, logfile):
    if seconds <= 0:
        return 'timeout'
    end_by = time.monotonic() + seconds
    # Grade logs belong to the harness, outside the model's writable workspace.
    with logfile.open('wb') as log:
        proc = subprocess.Popen(argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                                stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)
        try:
            code = proc.wait(timeout=max(0, end_by - time.monotonic()))
        except subprocess.TimeoutExpired:
            return 'timeout'
        finally:
            process._stop_group(proc)
    return 'passed' if code == 0 else 'failed'


def validate_command(argv, python):
    if not isinstance(argv, list) or not argv or not all(isinstance(v, str) for v in argv):
        raise ValueError('each test must be an argument list')
    if argv[0] not in ('python', 'python3'):
        raise ValueError('test commands must use pinned python')
    return [python, *argv[1:]]


def fixture_paths(root, task):
    directory = root / 'tasks' / task['id']
    return directory, [directory / name for name in task['hidden_tests']]


def test_tree(root, task, tree, scratch, data, deadline, *, visible=True, hidden=True):
    """Run frozen tests in a separate sandbox and retain grading output."""
    scratch.mkdir(parents=True, exist_ok=False)
    home, tmp = scratch / 'home', scratch / 'tmp'
    home.mkdir()
    tmp.mkdir()
    python = data['python']['path']
    environment = clean_env(home, tmp, python)
    environment['PYTHONPATH'] = str(tree)
    case_dir, hidden_paths = fixture_paths(root, task)
    # Only trusted tests, not their containing directory, enter the grader.
    readable = [tree, Path(python).parent.parent, *hidden_paths]
    readable.extend(Path(p) for p in data.get('dependency_paths', []))
    writable = [tree, home, tmp]
    rules = scratch / 'grader.sb'
    make_profile(rules, tree, readable, writable)
    commands = []
    if visible:
        commands += [validate_command(cmd, python) for cmd in task['visible_tests']]
    if hidden:
        commands += [[python, str(p)] for p in hidden_paths]
    if not commands:
        raise ValueError('empty test suite')
    results = []
    for i, argv in enumerate(commands):
        result = run_checked(sandbox.command(rules, argv[0], argv[1:]), cwd=tree,
                             env=environment, seconds=deadline - time.monotonic(),
                             logfile=scratch / f'test-{i:02}.log')
        results.append(result)
        if result != 'passed':
            break
    return results


def check_dependencies(data):
    for task in data['tasks']:
        lock = task['dependency_lock']
        if not isinstance(lock, dict) or lock.get('python') != data['python']['version']:
            raise ValueError(f'invalid Python pin for {task["id"]}')
        if not isinstance(lock.get('requirements'), list):
            raise ValueError(f'invalid dependencies for {task["id"]}')
    # Package verification is handled by preflight in the same interpreter.
    required = sorted({r for t in data['tasks'] for r in t['dependency_lock']['requirements']})
    for item in required:
        if not isinstance(item, str) or not re.fullmatch(r'[A-Za-z0-9_.-]+==[A-Za-z0-9_.+-]+', item):
            raise ValueError('dependencies must be exact package version pins')
        package, expected = item.split('==')
        script = 'import importlib.metadata as m,sys; print(m.version(sys.argv[1]))'
        env = {'PATH': '/usr/bin:/bin', 'HOME': '/var/empty', 'PYTHONNOUSERSITE': '1'}
        actual = subprocess.check_output([data['python']['path'], '-c', script, package],
                                         env=env, text=True).strip()
        if actual != expected:
            raise ValueError(f'dependency {item} found {actual}')


def preflight(root, state):
    data = integrity.load_frozen(root)
    if state.exists():
        raise ValueError('preflight state already exists')
    # Check the destination volume before creating any benchmark state.
    state.parent.mkdir(parents=True, exist_ok=True)
    machine.require_benchmark_hardware(data['pack_verification']['pack'], state.parent)
    dependency_integrity.verify(data['python_environment'])
    check_dependencies(data)
    # A scoring run cannot start unless process, reconstruction, reports,
    # sandbox and synthetic harness checks pass in the pinned interpreter.
    test_dir = Path(__file__).parent
    subprocess.run([data['python']['path'], '-B', '-m', 'unittest', 'discover',
                    '-s', str(test_dir), '-p', 'test_*.py'], check=True)
    state.mkdir()
    for task in data['tasks']:
        for name in ('broken', 'reference'):
            temp = state / 'cases' / task['id'] / name
            for suite in ('visible', 'hidden'):
                tree = temp / suite / 'tree'
                tree.mkdir(parents=True)
                grader.unpack(root / task['archive'], tree)
                if name == 'reference':
                    reference = temp / suite / 'reference'
                    reference.mkdir()
                    grader.unpack(root / task['reference_archive'], reference)
                    # Replay only the allowed reference files into the broken
                    # revision. Tests and unrelated source stay at the baseline.
                    for rel in task['allowed_files']:
                        path = Path(rel)
                        if path.is_absolute() or '..' in path.parts:
                            raise ValueError('invalid permitted path')
                        src, dst = reference/path, tree/path
                        if src.is_file() and not src.is_symlink():
                            dst.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copy2(src, dst)
                        elif dst.is_file() and not dst.is_symlink():
                            dst.unlink()
                results = test_tree(root, task, tree, temp / (suite + '-logs'), data,
                                    time.monotonic() + 300,
                                    visible=suite == 'visible', hidden=suite == 'hidden')
                if suite == 'visible' and (not results or any(r != 'passed' for r in results)):
                    raise RuntimeError(f'{task["id"]} {name} visible tests failed')
                if suite == 'hidden' and name == 'broken' and (not results or results[0] != 'failed'):
                    raise RuntimeError(f'{task["id"]} hidden check did not fail cleanly')
                if suite == 'hidden' and name == 'reference' and (not results or any(r != 'passed' for r in results)):
                    raise RuntimeError(f'{task["id"]} reference check failed')
    atomic_json(state / 'preflight.json', {'manifest_sha256': integrity.digest(root/'manifest.json'),
                                            'status': 'passed'})
    print('Case, dependency and sandbox preflight passed. Warm both agents next.')


def agent_paths(data, arm):
    key = 'stock' if arm == 'A' else 'edited'
    agent = Path(data[key]['path'])
    files = [agent, Path(data['kernels'][key]['path']),
             Path(data['pack_verification']['pack'])]
    for f in ('hands', 'says.sh', 'trash/rm'):
        p = agent.parent / f
        if p.exists():
            files.append(p)
    if arm == 'B':
        files.extend([Path(data['vector']['path']), Path(data['vector']['sidecar'])])
    return agent, files


def execute_agent(data, task, attempt, tree, scratch, prompt, *, duration=900):
    home, tmp = scratch / 'home', scratch / 'tmp'
    home.mkdir(parents=True)
    tmp.mkdir()
    agent, readable = agent_paths(data, attempt['arm'])
    python = data['python']['path']
    readable.extend([Path(python).parent.parent, *map(Path, data.get('dependency_paths', []))])
    rules = scratch / 'agent.sb'
    engine_lock = Path.home() / 'Library/Caches/ds4m1/engine.lock'
    if not engine_lock.is_file():
        raise RuntimeError(f'engine lock missing: {engine_lock}')
    readable.append(engine_lock)
    # The stock agent writes tool output to a fixed /tmp template. Deny every
    # pre-existing matching path before allowing newly created output files.
    temporary = re.compile(r'ds4_agent_output_[A-Za-z0-9]{6}')
    existing = sorted(str(Path('/private/tmp') / name) for name in os.listdir('/private/tmp')
                      if temporary.fullmatch(name))
    atomic_json(scratch / 'existing-agent-tmp.json', existing)
    make_profile(rules, tree, readable, [tree, home, tmp, engine_lock],
                 agent_tmp_existing=existing)
    args = ['--non-interactive', '--model', data['pack_verification']['pack'],
            '--ctx', '200000', '--think-level', '75', '--batch', 'off',
            '--seed', str(attempt['seed'])]
    expected = None
    if attempt['arm'] == 'B':
        args += ['--lessthink', '1.0', '--lessthink-file', data['vector']['path']]
        expected = {'strength': '1', 'sha256': data['vector']['sha256'],
                    'version': prepare.PROJECTION_VERSIONS[data['stock']['commit']]}
    environment = clean_env(home, tmp, python)
    status = machine.power()
    if not status['ac']:
        raise RuntimeError('AC power is required for the paired benchmark')
    atomic_json(scratch/'machine.json', status)
    def launched(pid):
        atomic_json(scratch/'session.json', {'session': pid, 'command': [str(agent), *args]})
    def ready(pid):
        files = machine.verify_pack_use(pid, data['pack_verification']['pack'])
        atomic_json(scratch/'pack-open.json', {'files': files, 'ready': True})
    return process.run_agent(sandbox.command(rules, agent, args), prompt, cwd=tree,
                             env=environment, deadline=duration, expected_identity=expected,
                             on_launch=launched, on_ready=ready)


def warmup(root, state):
    data = integrity.load_frozen(root)
    if json.loads((state/'preflight.json').read_text())['manifest_sha256'] != integrity.digest(root/'manifest.json'):
        raise ValueError('preflight used a different manifest')
    platform = machine.require_benchmark_hardware(data['pack_verification']['pack'], state)
    target = state/'warmup'
    target.mkdir(exist_ok=False)
    atomic_json(target/'hardware.json', platform)
    summary = {}
    for arm in ('A', 'B'):
        scratch = target/arm
        tree = scratch/'work'
        tree.mkdir(parents=True)
        result = execute_agent(data, None, {'arm': arm, 'seed': 1214}, tree, scratch,
                               b"Use your shell tool to run printf 'warmup-ok' > .lessthink-warmup in this project. Then stop.\n", duration=300)
        summary[arm] = result
        probe = tree/'.lessthink-warmup'
        if (result['status'] != 'exited' or result['exit_code'] != 0
                or not probe.is_file() or probe.read_text() != 'warmup-ok'):
            atomic_json(target/'failed.json', summary)
            raise RuntimeError(f'{arm} warm-up failed to run the shell tool')
    atomic_json(state/'warmup.json', {'manifest_sha256': integrity.digest(root/'manifest.json'),
                                       'results': summary})
    print('Both agents warmed up successfully.')


def initialise_git(tree, environment):
    def git(*args):
        subprocess.run(['/usr/bin/git', '-C', str(tree), *args], env=environment,
                       stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, check=True)
    git('init', '-q')
    git('add', '--all', '--force')
    git('-c', 'user.name=Benchmark', '-c', 'user.email=benchmark@example.invalid',
        'commit', '-q', '--allow-empty', '-m', 'Frozen task')


def write_diff(original, graded, paths, output):
    import difflib
    import base64
    records = []
    for name in paths:
        old, new = original/name, graded/name
        before = old.read_bytes() if old.is_file() else None
        after = new.read_bytes() if new.is_file() else None
        if (before is not None and b'\0' in before) or (after is not None and b'\0' in after):
            records.append({'path': name, 'before_base64': base64.b64encode(before).decode() if before else None,
                            'after_base64': base64.b64encode(after).decode() if after else None})
        else:
            a = before.decode('utf-8', errors='surrogateescape').splitlines(keepends=True) if before else []
            b = after.decode('utf-8', errors='surrogateescape').splitlines(keepends=True) if after else []
            records.append({'path': name, 'diff': ''.join(difflib.unified_diff(a, b, fromfile='a/'+name, tofile='b/'+name))})
    output.write_text(json.dumps(records, ensure_ascii=True, indent=2) + '\n')


def block_comparison(state, name):
    atomic_json(state/'blocked.json', {'reason': 'B startup failure requires investigation and a new freeze',
                                       'attempt': name})


def attempt_one(root, state, data, task, attempt):
    name = f"{attempt['order']:02}-{attempt['task_id']}-{attempt['arm']}"
    run_dir = state/'attempts'/name
    # Both arms see exactly the same paths, without the case ID or arm.
    active = state/'active'
    active.mkdir(exist_ok=False)
    tree = active/'work'
    tree.mkdir()
    grader.unpack(root/task['archive'], tree)
    # A clean local history makes git status and diff useful without exposing
    # the reference commit or another attempt's files.
    env = clean_env(active, active, data['python']['path'])
    initialise_git(tree, env)
    prompt = (root/'tasks'/task['id']/task['prompt']).read_bytes()
    result = execute_agent(data, task, attempt, tree, active, prompt)
    run_dir.parent.mkdir(exist_ok=True)
    active.rename(run_dir)
    tree = run_dir/'work'
    startup = result['startup_seconds']
    agent_seconds = result.get('agent_seconds', 0.0)
    submitted = result.get('submitted_monotonic')
    if result['status'] in STARTUP_FAILURES:
        failure = {'task_id': task['id'], 'arm': attempt['arm'], 'order': attempt['order'],
                   'seed': attempt['seed'], 'status': 'fail', 'reason': result['status'],
                   'startup_seconds': startup, 'agent_seconds': 0.0, 'verification_seconds': 0.0,
                   'actual_seconds': 0.0, 'charged_seconds': 900.0, 'passed': False,
                   'changed_files': [],
                   'diagnostics': {'exit_code': result.get('exit_code'), 'post_deadline_seconds': 0.0,
                                   'lessthink_identities': result.get('lessthink_identities', [])}}
        atomic_json(run_dir/'result.json', failure)
        # A stock startup failure is a scored outcome. Finish the pair so
        # recovery cannot mistake the failure for an external interruption.
        if attempt['arm'] == 'A' and result['status'] != 'identity_failure':
            return failure
        if attempt['arm'] == 'B':
            block_comparison(state, name)
        raise RuntimeError(f"{name} agent startup failed: {result['status']}")
    deadline = submitted + 900 if submitted is not None else time.monotonic()
    reason = ''
    passed = False
    changed = []
    # Save evidence for successful and failed agent runs. The agent is already
    # stopped, and the comparison always starts from the trusted archive.
    try:
        original = run_dir/'original'
        original.mkdir()
        grader.unpack(root/task['archive'], original)
        before, after = grader.inventory(original), grader.inventory(tree)
        changed = sorted(name for name in before.keys() | after.keys()
                         if before.get(name) != after.get(name))
        write_diff(original, tree, changed, run_dir/'diff.json')
    except (ValueError, OSError) as exc:
        (run_dir/'diff-error.txt').write_text(str(exc) + '\n')
        reason = 'invalid_patch'

    if not reason and result['status'] != 'exited':
        reason = result['status']
    elif not reason and result['exit_code'] != 0:
        reason = 'agent_exit'
    elif not reason and submitted is None:
        reason = 'submission_failure'
    elif not reason:
        try:
            graded = run_dir/'graded'
            changed = grader.reconstruct(root/task['archive'], tree, graded, task['allowed_files'])
            if not changed:
                reason = 'empty_patch'
            else:
                checks = test_tree(root, task, graded, run_dir/'grading', data, deadline)
                if len(checks) != len(task['visible_tests']) + len(task['hidden_tests']):
                    reason = 'timeout' if checks and checks[-1] == 'timeout' else 'test_failure'
                elif any(v != 'passed' for v in checks):
                    reason = 'timeout' if 'timeout' in checks else 'test_failure'
                else:
                    passed = time.monotonic() <= deadline
                    reason = 'pass' if passed else 'timeout'
        except (ValueError, OSError) as exc:
            reason = 'invalid_patch'
            (run_dir/'error.txt').write_text(str(exc) + '\n')
    end = time.monotonic()
    elapsed = max(0.0, end - submitted) if submitted is not None else 0.0
    if elapsed > 900:
        passed, reason = False, 'timeout'
    # The deadline terminates the scored interval. Post-timeout evidence
    # collection and teardown are kept separately from both timing phases.
    actual = min(elapsed, 900.0)
    agent_seconds = min(agent_seconds, actual)
    verification = actual - agent_seconds
    row = {'task_id': task['id'], 'arm': attempt['arm'], 'order': attempt['order'],
           'seed': attempt['seed'], 'status': 'pass' if passed else 'fail', 'reason': reason,
           'startup_seconds': startup, 'agent_seconds': agent_seconds,
           'verification_seconds': verification, 'actual_seconds': actual,
           'charged_seconds': actual if passed else 900.0, 'passed': passed,
           'changed_files': changed,
           'diagnostics': {'exit_code': result.get('exit_code'), 'post_deadline_seconds': elapsed - actual,
                           'lessthink_identities': result.get('lessthink_identities', [])}}
    atomic_json(run_dir/'result.json', row)
    return row


def read_rows(path):
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text().splitlines() if line]
    if len(rows) % 2:
        raise ValueError('records contain an incomplete pair')
    return rows


def write_rows(path, rows):
    # Commit two attempts at a time. A crash cannot publish only half a pair.
    tmp = path.with_name(path.name + '.' + str(time.time_ns()) + '.new')
    with tmp.open('x') as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True) + '\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def pending_pair(state):
    """A saved B startup failure blocks recovery even if the marker write was interrupted."""
    if (state/'blocked.json').exists():
        raise RuntimeError(BLOCKED_MESSAGE)
    marker = state/'running.json'
    if not marker.exists():
        return None
    current = json.loads(marker.read_text())
    name = f"{current['order']:02}-{current['task_id']}-B"
    receipt = state/'attempts'/name/'result.json'
    if receipt.exists():
        result = json.loads(receipt.read_text())
        if (not isinstance(result, dict) or result.get('arm') != 'B'
                or not isinstance(result.get('reason'), str)
                or any(result.get(k) != current[k] for k in ('order', 'task_id', 'seed'))):
            raise ValueError('B result does not match the interrupted pair')
        if result['reason'] in STARTUP_FAILURES:
            block_comparison(state, name)
            raise RuntimeError(BLOCKED_MESSAGE)
    return current


def recover_pair(state, reason):
    current = pending_pair(state)
    if current is None or not reason.strip():
        raise ValueError('recovery requires an interrupted pair and a reason')
    active = state/'active'
    session = active/'session.json'
    if session.exists() and process._session_members(json.loads(session.read_text())['session']):
        raise RuntimeError('a process from the interrupted session is still running')
    # Preserve evidence from both arms. Never resume just one outcome.
    dest = state/'interruptions'/f"{current['order']:02}-{time.time_ns()}"
    dest.mkdir(parents=True)
    (dest/'reason.txt').write_text(reason.strip() + '\n')
    if active.exists():
        active.rename(dest/'active')
    for arm in ('A','B'):
        name = f"{current['order']:02}-{current['task_id']}-{arm}"
        source = state/'attempts'/name
        if source.exists():
            shutil.move(str(source), str(dest/name))
    shutil.move(str(state/'running.json'), str(dest/'running.json'))
    print('Preserved the interrupted pair. The full pair will be repeated.')


def run_pairs(root, state, recover=None):
    data = integrity.load_frozen(root)
    manifest_sha = integrity.digest(root/'manifest.json')
    for name in ('preflight', 'warmup'):
        if json.loads((state/(name+'.json')).read_text())['manifest_sha256'] != manifest_sha:
            raise ValueError(f'{name} belongs to a different freeze')
    old = pending_pair(state)
    (state/'attempts').mkdir(exist_ok=True)
    records = state/'attempts.jsonl'
    rows = read_rows(records)
    expected = data['attempts']
    if len(rows) > len(expected):
        raise ValueError('too many recorded attempts')
    if any((r['task_id'], r['arm'], r['order'], r['seed']) !=
           (a['task_id'], a['arm'], a['order'], a['seed']) for r,a in zip(rows, expected)):
        raise ValueError('records diverge from frozen order')
    if len(rows) < len(expected):
        # A resume can follow a move to a different volume or machine.
        machine.require_benchmark_hardware(data['pack_verification']['pack'], state)
    marker = state/'running.json'
    if old is not None:
        if len(rows) >= 2 * old['order']:
            marker.unlink()  # Both results were committed before interruption.
        elif recover:
            recover_pair(state, recover)
        else:
            raise RuntimeError('interrupted pair must be preserved and explicitly recovered')
    tasks = {t['id']: t for t in data['tasks']}
    for i in range(len(rows), len(expected), 2):
        integrity.load_frozen(root)
        dependency_integrity.verify(data['python_environment'])
        pair = expected[i:i+2]
        if (len(pair) != 2 or pair[0]['task_id'] != pair[1]['task_id']
                or pair[0]['order'] != pair[1]['order']
                or pair[0]['seed'] != pair[1]['seed']
                or {a['arm'] for a in pair} != {'A','B'}):
            raise ValueError('invalid frozen pair')
        atomic_json(marker, {'order': pair[0]['order'], 'task_id': pair[0]['task_id'],
                             'seed': pair[0]['seed'], 'started_unix': time.time()})
        print(f"Pair {pair[0]['order']}/20, {pair[0]['task_id']}", flush=True)
        pair_rows = [attempt_one(root, state, data, tasks[a['task_id']], a) for a in pair]
        rows.extend(pair_rows)
        write_rows(records, rows)
        marker.unlink()
    print('All pairs complete.')


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='operation', required=True)
    freeze = sub.add_parser('prepare')
    for opt in ('cases','repos','output','stock','edited','vector','pack-record'):
        freeze.add_argument('--'+opt, required=True, type=Path)
    freeze.add_argument('--seed', type=int, default=1214)
    freeze.add_argument('--python', type=Path, default=Path(sys.executable))
    for name in ('preflight','warmup','run','resume','report'):
        q = sub.add_parser(name)
        q.add_argument('--frozen', required=True, type=Path)
        q.add_argument('--state', required=True, type=Path)
        if name == 'resume':
            q.add_argument('--recover-interrupted', required=True,
                           help='document the external interruption and repeat both arms')
        if name == 'report':
            q.add_argument('--output', required=True, type=Path)
            q.add_argument('--bootstrap-seed', required=True, type=int)
            q.add_argument('--reviewed-records', required=True, type=Path)
    review_export = sub.add_parser('review-export')
    for key in ('state', 'review-file', 'private-map'):
        review_export.add_argument('--'+key, type=Path, required=True)
    review_export.add_argument('--seed', type=int, required=True)
    review_apply = sub.add_parser('review-apply')
    for key in ('state', 'review-file', 'private-map', 'decisions', 'adjusted'):
        review_apply.add_argument('--'+key, type=Path, required=True)
    a = p.parse_args()
    if a.operation == 'review-export':
        return blind_review.export_reviews(a.state/'attempts.jsonl', a.state,
                                           a.review_file, a.private_map, a.seed)
    if a.operation == 'review-apply':
        return blind_review.apply_reviews(a.state/'attempts.jsonl', a.review_file,
                                          a.private_map, a.decisions, a.adjusted)
    if a.operation == 'prepare':
        return prepare.prepare(a.cases, a.repos, a.output, a.stock, a.edited,
                               a.vector, a.pack_record, a.seed, a.python)
    root, state = a.frozen.resolve(strict=True), a.state.resolve()
    # State and frozen fixtures must not be within any allowed workspace.
    if root == state or root.is_relative_to(state) or state.is_relative_to(root):
        raise ValueError('frozen input and result directories must be separate')
    if a.operation == 'preflight':
        return preflight(root, state)
    if a.operation == 'warmup':
        return warmup(root, state)
    if a.operation in ('run', 'resume'):
        state.mkdir(parents=True, exist_ok=True)
        with (state/'runner.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return run_pairs(root, state, getattr(a, 'recover_interrupted', None))
    integrity.load_frozen(root)
    return report.report(root/'manifest.json', a.reviewed_records, a.output, a.bootstrap_seed)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f'benchmark: {exc}', file=sys.stderr)
        raise SystemExit(1)
