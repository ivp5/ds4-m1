"""Check the Hy4 native token protocol with a recorded two-turn tool call on the preview pack."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model_dir', type=Path)
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    directory = args.model_dir.resolve(strict=True)
    manifest = json.loads((here / 'release.json').read_text())
    for name, metadata in manifest['files'].items():
        if (directory / name).stat().st_size != metadata['bytes']:
            parser.error(f'incorrect size for {name}')
    fixture = json.loads((here / 'ref/install_round_trip.json').read_text())
    turns = fixture['turns']
    requests = ''.join('160 0 0 ' + ' '.join(map(str, turn['input_ids'])) + '\n' for turn in turns)
    env = {k:v for k,v in os.environ.items() if not k.startswith(('HY4', 'NEON_'))}
    env.update(HY4_MODEL_DIR=str(directory), HY4V_LORA='')
    run = subprocess.run([here.parent / 'hy4dsserve.sh'], env=env, input=requests,
                         stdout=subprocess.PIPE, text=True, timeout=180)
    if run.returncode:
        sys.exit(f'runner exited with status {run.returncode}')
    replies = []
    current = []
    for line in run.stdout.splitlines():
        fields = line.split()
        if fields[:1] == ['t']:
            current.append(int(fields[1]))
        elif fields[:2] == ['end', 'stop']:
            replies.append(current)
            current = []
        elif fields[:1] == ['end']:
            sys.exit(f'runner stopped unexpectedly: {line}')
    if current or replies != [turn['expected_ids'] for turn in turns]:
        sys.exit('tool call or receipt differs from the recorded native replies')
    print(f"Passed both turns. Tool ticket {fixture['ticket']}, returned receipt {fixture['receipt']}.")

if __name__ == '__main__':
    main()
