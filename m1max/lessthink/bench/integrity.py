"""Fail-closed verification of the frozen benchmark inputs."""
import hashlib
import json
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def load_frozen(folder):
    root = Path(folder).resolve(strict=True)
    manifest = root / 'manifest.json'
    if digest(manifest) != (root / 'manifest.sha256').read_text().strip():
        raise ValueError('frozen manifest changed')
    data = json.loads(manifest.read_text())
    tasks = data['tasks']
    attempts = data['attempts']
    if len(tasks) != 20 or len({t['id'] for t in tasks}) != 20 or len(attempts) != 40:
        raise ValueError('frozen task count changed')
    for task in tasks:
        directory = root / 'tasks' / task['id']
        archive = root / task['archive']
        if not archive.resolve().is_relative_to(root) or digest(archive) != task['archive_sha256']:
            raise ValueError('source archive changed')
        reference = root / task['reference_archive']
        if not reference.resolve().is_relative_to(root) or digest(reference) != task['reference_sha256']:
            raise ValueError('reference archive changed')
        for name, expected in task['input_sha256'].items():
            path = (directory / name).resolve(strict=True)
            if not path.is_relative_to(directory.resolve()) or digest(path) != expected:
                raise ValueError('trusted input changed')
    for name in ('stock', 'edited', 'vector', 'python'):
        value = data[name]
        if digest(value['path']) != value['sha256']:
            raise ValueError(f'{name} changed')
    for value in data['kernels'].values():
        if not value['sha256'] or digest(value['path']) != value['sha256']:
            raise ValueError('kernel missing or changed')
    for task in tasks:
        for value in task['lock_inputs'].values():
            path = (root / value['path']).resolve(strict=True)
            if not path.is_relative_to(root) or digest(path) != value['sha256']:
                raise ValueError('dependency lock changed')
    vector = data['vector']
    if digest(vector['sidecar']) != vector['sidecar_sha256']:
        raise ValueError('vector sidecar changed')
    for role in ('stock', 'edited'):
        for value in data[role]['helpers'].values():
            if digest(value['path']) != value['sha256']:
                raise ValueError(f'{role} helper changed')
    pack = data['pack_verification']
    if not pack.get('pack') or not pack.get('manifest_sha256') or not pack.get('files'):
        raise ValueError('pack verification record incomplete')
    for name, value in pack['files'].items():
        root_pack = Path(pack['pack']).resolve(strict=True)
        path = (root_pack / name).resolve(strict=True)
        stat = path.stat()
        if (not path.is_relative_to(root_pack) or stat.st_size != value['size']
                or stat.st_mtime_ns != value['mtime_ns'] or stat.st_ino != value['ino']):
            raise ValueError(f'pack file changed: {name}')
    return data
