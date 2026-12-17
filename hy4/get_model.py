"""Plan and resume the pinned Hy4 Flash or DeepSeek V4.1 Flash pack."""
import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

from verify_files import verify

DEEPSEEK = 'ivp5/DeepSeek-V4.1-Flash-1017-ds4m1'


def plan(directory, repo, manifest, reuse=None):
    if not re.fullmatch(r'[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*', repo):
        raise ValueError('Give the Hugging Face model ID in owner/name form.')
    downloads = []
    link = None
    total = 0
    for name, expected in manifest['files'].items():
        dest = directory / name
        source = dest
        origin, revision = repo, manifest.get('revision', 'main')
        if name.endswith('00002-of-00002.gguf') and not (dest.exists() or dest.is_symlink()):
            origin, filename = manifest['upstream_second_file'].rsplit('/', 1)
            source = directory / filename if reuse is None else reuse.resolve(strict=True)
            link = (source.name if source.parent == directory else source, dest)
            if reuse is None and not source.exists():
                revision = manifest['upstream_revision']
        if source.exists() or source.is_symlink():
            if not source.is_file() or source.stat().st_size != expected['bytes']:
                raise ValueError(f'Check {source}. Its size differs or the link is broken.')
            continue
        downloads.append((origin, revision, source, expected['bytes']))
        total += expected['bytes']
    return downloads, link, total


def download(origin, revision, path, size):
    url = f'https://huggingface.co/{origin}/resolve/{revision}/{path.name}'
    partial = path.with_name(path.name + '.part')
    if shutil.which('aria2c'):
        cmd = ['aria2c', '--no-conf', '-c', '-x8', '-s8', '--file-allocation=none',
               '--auto-file-renaming=false', '-d', str(path.parent), '-o', partial.name, url]
    else:
        cmd = ['curl', '-q', '-fL', '--retry', '4', '-C', '-', '-o', str(partial), url]
    subprocess.run(cmd, check=True)
    if partial.stat().st_size != size:
        raise ValueError(f'Incomplete download of {path.name}. Repeat setup to resume.')
    partial.rename(path)


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('repo')
    args.add_argument('directory', type=Path)
    args.add_argument('--reuse-second', type=Path, metavar='PATH', help='link an existing AngelSlim IQ2_AH second shard')
    args.add_argument('--plan', action='store_true', help='show missing files without writing or contacting the Hub')
    opts = args.parse_args()
    here = Path(__file__).resolve().parent
    deep = opts.repo == DEEPSEEK
    manifest = json.loads((here.parent / 'docs/deepseek.json' if deep else here / 'release.json').read_text())
    directory = opts.directory.resolve()
    first = next(iter(manifest['files']))
    if deep and directory == here.parent / 'models/deepseek_m1' and not (directory / first).exists():
        for old in (here.parent / 'ds4m1', here.parent / 'build/deepseek/ds4m1'):
            if (old / first).is_file():
                directory = old
                break
    try:
        downloads, link, total = plan(directory, opts.repo, manifest, opts.reuse_second)
        print(f'{directory}\nMissing files total {total:,} bytes.', flush=True)
        volume = next(p for p in (directory, *directory.parents) if p.exists())
        print(f'Free space on destination volume {shutil.disk_usage(volume).free:,} bytes.')
        if deep:
            print('First run also unpacks about 18.4 GB in ~/Library/Caches/ds4m1.')
        for origin, rev, path, size in downloads:
            print(f'{size:>16,}  {origin}/{path.name} @ {rev[:12]}', flush=True)
        if link:
            print(f'Link {link[1]} to {link[0]}', flush=True)
        if opts.plan:
            return 0
        directory.mkdir(parents=True, exist_ok=True)
        for item in downloads:
            download(*item)
        if link:
            link[1].symlink_to(link[0])
        print('Checking every file against its published SHA-256 digest.', flush=True)
        failures = verify(directory, manifest)
        for failure in failures:
            print(failure, file=sys.stderr)
        if failures:
            print('Move the affected files aside and repeat setup.', file=sys.stderr)
        return int(bool(failures))
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        args.exit(1, f'Could not prepare the model. {exc}\n')


if __name__ == '__main__':
    sys.exit(main())
