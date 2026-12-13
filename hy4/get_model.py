"""Fetch missing Hy4 preview files with the hf CLI and verify all five SHA-256 digests."""
import argparse
import json
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys

from verify_files import verify


def plan(directory, repo, manifest, reuse=None):
    if not re.fullmatch(r'[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*', repo):
        raise ValueError('Give the Hugging Face model ID in owner/name form.')
    first = []
    total = 0
    second = next(n for n in manifest['files'] if n.endswith('00002-of-00002.gguf'))
    for name, expected in manifest['files'].items():
        path = directory / name
        if path.exists() or path.is_symlink():
            if not path.is_file() or path.stat().st_size != expected['bytes']:
                raise ValueError(f'Check existing file {path}. Its size differs or the link is broken.')
        elif name != second:
            first.append(name)
            total += expected['bytes']
    commands = []
    if first:
        commands.append(['hf', 'download', repo, *first, '--local-dir', str(directory)])
    link = None
    dest = directory / second
    if not dest.exists():
        owner, project, filename = manifest['upstream_second_file'].split('/')
        source = directory / filename if reuse is None else reuse
        if reuse is not None or source.exists() or source.is_symlink():
            if not source.is_file() or source.stat().st_size != manifest['files'][second]['bytes']:
                raise ValueError(f'Expected the pinned AngelSlim second shard at {source}.')
            source = source.resolve(strict=True)
        else:
            commands.append(['hf', 'download', f'{owner}/{project}', filename,
                             '--revision', manifest['upstream_revision'], '--local-dir', str(directory)])
            total += manifest['files'][second]['bytes']
        link = (source.name if source.parent == directory else source, dest)
    return commands, link, total


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('repo', help='Hugging Face ID of the four-file conversion in owner/name form')
    args.add_argument('directory', type=Path)
    args.add_argument('--reuse-second', type=Path, metavar='PATH', help='link an existing AngelSlim IQ2_AH second shard')
    args.add_argument('--plan', action='store_true', help='show required downloads without writing or contacting the Hub')
    opts = args.parse_args()
    manifest = json.loads(Path(__file__).with_name('release.json').read_text())
    directory = opts.directory.resolve()
    try:
        commands, link, total = plan(directory, opts.repo, manifest, opts.reuse_second)
        print(f'Missing model files total {total:,} bytes.', flush=True)
        volume = next(p for p in (directory, *directory.parents) if p.exists())
        free = shutil.disk_usage(volume).free
        print(f'Available space on the destination volume is {free:,} bytes.')
        if free < total:
            print(f'The missing files exceed current free space by {total-free:,} bytes. '
                  'Use another volume or reuse an existing second shard.', file=sys.stderr)
        for command in commands:
            print(shlex.join(command), flush=True)
        if link:
            print(f'Link {link[1]} to {link[0]}', flush=True)
        if opts.plan:
            return 0
        directory.mkdir(parents=True, exist_ok=True)
        for command in commands:
            subprocess.run(command, check=True)
        if link:
            link[1].symlink_to(link[0])
        failures = verify(directory, manifest)
        for failure in failures:
            print(failure, file=sys.stderr)
        return int(bool(failures))
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        args.exit(1, f'Could not prepare the model. {exc}\n')


if __name__ == '__main__':
    sys.exit(main())
