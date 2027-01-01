"""Freeze and recheck the exact offline Python environment used for scoring."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

# This code runs under the frozen interpreter with isolated import paths.
PROBE = r'''
import base64, hashlib, importlib.metadata as md, json, os, pathlib, re, sys
requirements = json.loads(sys.argv[1])
result = {'version': sys.version, 'prefix': sys.prefix, 'base_prefix': sys.base_prefix,
          'executable': sys.executable, 'distributions': {}}
for item in requirements:
    name, version = item.split('==', 1)
    dist = md.distribution(name)
    if dist.version != version: raise ValueError(f'{name}: expected {version}, found {dist.version}')
    files = dist.files
    if not files: raise ValueError(f'{name}: installed distribution has no RECORD')
    entries = []
    for entry in sorted(files, key=str):
        path = pathlib.Path(dist.locate_file(entry))
        if not path.is_file(): raise ValueError(f'{name}: missing installed file {path}')
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if entry.hash:
            algorithm = entry.hash.mode
            if algorithm not in hashlib.algorithms_available: raise ValueError(f'unsupported hash {algorithm}')
            actual = base64.urlsafe_b64encode(hashlib.new(algorithm, raw).digest()).rstrip(b'=').decode()
            if actual != entry.hash.value: raise ValueError(f'{name}: RECORD mismatch {path}')
        if entry.size is not None and len(raw) != entry.size: raise ValueError(f'{name}: size mismatch {path}')
        entries.append([str(entry), str(path.resolve()), len(raw), digest])
    result['distributions'][name] = {'version': dist.version, 'files': entries}
print(json.dumps(result, sort_keys=True))
'''


def snapshot(python_path, requirements):
    path = os.path.abspath(os.fspath(python_path))  # preserve the venv entry point
    if not os.path.isfile(path):
        raise ValueError(f'Python executable is missing: {path}')
    reqs = sorted(set(requirements))
    if any(not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*==[A-Za-z0-9][A-Za-z0-9.!+_-]*', req) for req in reqs):
        raise ValueError('dependencies must be exact name==version requirements')
    env = {'PATH': '/usr/bin:/bin', 'PYTHONNOUSERSITE': '1', 'PYTHONDONTWRITEBYTECODE': '1'}
    output = subprocess.check_output([path, '-I', '-B', '-c', PROBE, json.dumps(reqs)], env=env, text=True)
    info = json.loads(output)
    return {'python_path': path, 'python_sha256': hashlib.sha256(Path(path).read_bytes()).hexdigest(),
            'requirements': reqs, 'environment': info}


def verify(saved):
    current = snapshot(saved['python_path'], saved['requirements'])
    if current != saved:
        raise ValueError('Python interpreter or installed dependencies changed since freeze')
