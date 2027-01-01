"""Reconstruct a submitted tree and check its permitted paths."""
import hashlib
import os
from pathlib import Path
import shutil
import tarfile


def file_hash(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def unpack(archive, directory):
    # Several repositories ship documentation aliases. Materialize only
    # links to regular files in the same Git archive, never filesystem links.
    root = directory.resolve()
    with tarfile.open(archive, 'r') as tar:
        members, links, files = [], [], set()
        for info in tar:
            target = (root / info.name).resolve()
            if not target.is_relative_to(root):
                raise ValueError('archive path escapes tree')
            if info.issym():
                referent = (target.parent / info.linkname).resolve()
                if Path(info.linkname).is_absolute() or not referent.is_relative_to(root):
                    raise ValueError('archive link escapes tree')
                links.append((target, referent))
            elif info.isdir() or info.isfile():
                members.append(info)
                if info.isfile():
                    files.add(target)
            else:
                raise ValueError('archive contains special file')
        tar.extractall(root, members=members, filter='data')
        for target, referent in links:
            if referent not in files or target.exists():
                raise ValueError('invalid archive link')
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(referent, target)


def inventory(root):
    result = {}
    for directory, dirs, files in os.walk(root, followlinks=False):
        parent = Path(directory)
        # The harness creates its own local Git repository. It is never used
        # for grading and may contain agent-controlled objects.
        if parent == root and '.git' in dirs:
            gitdir = parent / '.git'
            if gitdir.is_symlink() or not gitdir.is_dir():
                raise ValueError('invalid local Git directory')
            dirs.remove('.git')
        for name in dirs:
            path = parent / name
            if path.is_symlink():
                raise ValueError('submission contains a symlink')
        for name in files:
            path = parent / name
            if path.is_symlink() or not path.is_file():
                raise ValueError('submission contains a link or special file')
            result[path.relative_to(root).as_posix()] = (file_hash(path), path.stat().st_mode & 0o111)
    return result


def reconstruct(archive, submission, destination, allowed):
    """Restore stock sources, then overlay only permitted regular files."""
    submission, destination = Path(submission), Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    unpack(archive, destination)
    baseline, current = inventory(destination), inventory(submission)
    changed = {name for name in baseline.keys() | current.keys()
               if baseline.get(name) != current.get(name)}
    allowed = set(allowed)
    if any(Path(name).is_absolute() or '..' in Path(name).parts for name in allowed):
        raise ValueError('invalid allowed path')
    if not changed <= allowed:
        raise ValueError('submission changed files outside its scope')
    for name in sorted(changed):
        target = destination / name
        if name not in current:
            target.unlink()
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(submission / name, target)
            shutil.copymode(submission / name, target)
    return sorted(changed)
