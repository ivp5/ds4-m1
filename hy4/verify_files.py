"""Verify the five preview assets in a model directory using the Python standard library."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

def verify(directory, manifest):
    failures = []
    for name, expected in manifest['files'].items():
        path = directory / name
        try:
            if path.stat().st_size != expected['bytes']:
                failures.append(f'{name}: incorrect size')
                continue
            # The system Python on macOS can predate hashlib.file_digest.
            digest = hashlib.sha256()
            with path.open('rb') as f:
                for block in iter(lambda: f.read(4 << 20), b''):
                    digest.update(block)
            sha = digest.hexdigest()
            if sha != expected['sha256']:
                failures.append(f'{name}: incorrect SHA-256')
            else:
                print(f'{sha}  {name}', flush=True)
        except OSError as exc:
            failures.append(f'{name}: {exc.strerror}')
    return failures

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model_dir', type=Path)
    args = parser.parse_args()
    receipt = json.loads(Path(__file__).with_name('release.json').read_text())
    problems = verify(args.model_dir, receipt)
    for problem in problems:
        print(problem, file=sys.stderr)
    sys.exit(bool(problems))
