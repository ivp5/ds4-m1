#!/usr/bin/env python3
"""Exercise the native agent's idle controls and replay with a disposable terminal.

Run this unscored check separately from any benchmark or other local inference.
The test discards terminal output and uses the same sandbox as the benchmark,
plus ioctl access to its own pseudo-terminal. Requires macOS and Python 3.11+.
"""
import argparse
import json
import os
import pty
import re
import select
import subprocess
import sys
import tempfile
import termios
import time
from pathlib import Path

from bench import process, sandbox


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path)
    parser.add_argument("vector", type=Path)
    parser.add_argument("scratch", type=Path, help="existing directory for a disposable workspace")
    parser.add_argument("--agent", type=Path, default=Path(__file__).resolve().parents[1] / "ds4-agent")
    parser.add_argument("--timeout", type=float, default=300, help="seconds per step")
    args = parser.parse_args()
    if not 0 < args.timeout < float("inf"):
        parser.error("--timeout must be finite and positive")
    scratch = args.scratch.resolve(strict=True)
    binary = args.agent.resolve(strict=True)
    model = args.pack.resolve(strict=True)
    direction = args.vector.resolve(strict=True)
    lock = Path.home() / 'Library/Caches/ds4m1/engine.lock'
    readable = [binary, binary.parent / 'kernels.metal', model, direction,
                Path(str(direction) + '.json'), lock]
    readable += [p for p in (binary.parent / 'hands', binary.parent / 'says.sh',
                              binary.parent / 'trash/rm') if p.exists()]
    if not scratch.is_dir() or not all(p.exists() for p in readable):
        raise RuntimeError('scratch directory or required binary, model, vector, kernels, or engine lock missing')
    if not Path('/usr/bin/sandbox-exec').is_file():
        raise RuntimeError('macOS sandbox-exec is required')

    with tempfile.TemporaryDirectory(prefix='lessthink-interactive-', dir=scratch) as temp:
        base = Path(temp)
        work, home, tmp = (base / name for name in ('workspace', 'home', 'tmp'))
        for p in (work, home, tmp):
            p.mkdir()
        existing = [str(Path('/private/tmp') / name) for name in os.listdir('/private/tmp')
                    if re.fullmatch(r'ds4_agent_output_[A-Za-z0-9]{6}', name)]
        rules = base / 'agent.sb'
        env = {'HOME': str(home), 'TMPDIR': str(tmp), 'PATH': '/usr/bin:/bin:/usr/sbin:/sbin',
               'LANG': 'C.UTF-8', 'LC_ALL': 'C.UTF-8', 'TERM': 'dumb',
               'GIT_CONFIG_NOSYSTEM': '1', 'GIT_TERMINAL_PROMPT': '0'}
        argv = ['--model', str(model), '--ctx', '32768', '--tokens', '32', '--batch', 'off',
                '--nothink', '--seed', '1214', '--temp', '0',
                '--lessthink', '0', '--lessthink-file', str(direction)]
        master, slave = pty.openpty()
        proc = None
        try:
            terminal = json.dumps(os.ttyname(slave))
            rules.write_text(sandbox.profile(work, readable, [work, home, tmp, lock],
                                             agent_tmp_existing=existing)
                             + f'(allow file-ioctl (literal {terminal}))\n')
            termios.tcsetwinsize(slave, (36, 144))
            proc = subprocess.Popen(sandbox.command(rules, binary, argv), cwd=work, env=env,
                                    stdin=slave, stdout=slave, stderr=slave, start_new_session=True)
            os.close(slave)
            slave = -1

            def expect(label, pattern):
                deadline = time.monotonic() + args.timeout
                buf = b''
                while time.monotonic() < deadline:
                    ready, _, _ = select.select([master], [], [], max(0, min(1, deadline - time.monotonic())))
                    if ready:
                        try:
                            chunk = os.read(master, 8192)
                        except OSError:
                            chunk = b''
                        if not chunk:
                            raise RuntimeError(f'{label}: agent exited before expected response')
                        buf = (buf + chunk)[-65536:]
                        if b'\x1b[6n' in chunk:
                            os.write(master, b'\x1b[1;1R')
                        if b'Wait for all queued turns' in buf:
                            raise RuntimeError(f'{label}: command arrived while busy')
                        if b'LessThink unchanged.' in buf or b'| error:' in buf:
                            raise RuntimeError(f'{label}: agent reported an error')
                        # Remove styling and cursor controls before matching replies.
                        plain = re.sub(rb'\x1b(?:\[[0-?]*[ -/]*[@-~]|[78])', b'', buf)
                        if re.search(pattern, plain, re.DOTALL):
                            print(f'PASS {label}', flush=True)
                            return
                    if proc.poll() is not None:
                        raise RuntimeError(f'{label}: agent exited before expected response')
                raise RuntimeError(f'{label}: timed out')

            def command(text, label, pattern):
                os.write(master, text.encode('ascii') + b'\r')
                expect(label, pattern)

            expect('interactive startup', rb'ctx [1-9][0-9.kK]*/[0-9.kK]+ \| idle')
            command('/lessthink', 'initial status', rb'LessThink: 0\.')
            # An echoed prompt must never satisfy the expected answer.
            command('Remember the code word marigold. Without tools, reply with only the word yes in uppercase.',
                    'first local turn', rb'YES.*\| idle')
            command('/lessthink 1', 'enable', rb'LessThink: 1\. The transcript will be replayed on the next turn\.')
            command('/lessthink', 'enabled status', rb'LessThink: 1\.')
            command('/lessthink nope', 'invalid argument', rb'usage: /lessthink \[off\|0\.\.1\]')
            command('Without tools, reply with just the code word from the first message.',
                    'recall while enabled', rb'(?i)marigold.*\| idle')
            command('/lessthink off', 'disable', rb'LessThink: 0\. The transcript will be replayed on the next turn\.')
            command('/lessthink', 'disabled status', rb'LessThink: 0\.')
            command('Without tools, repeat just the code word again.',
                    'recall after disabling', rb'(?i)marigold.*\| idle')
            os.write(master, b'/quit\r')
            expect('exit prompt', rb'Save current session')
            os.write(master, b'n\r')
            try:
                code = proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                raise RuntimeError('agent did not exit after /quit') from None
            if code:
                raise RuntimeError(f'agent exited with status {code}')
            print('PASS clean exit')
        finally:
            if proc is not None:
                process._stop_group(proc)
            if slave >= 0:
                os.close(slave)
            os.close(master)


if __name__ == '__main__':
    try:
        main()
    except (OSError, RuntimeError, ValueError) as error:
        print(f'FAIL: {error}', file=sys.stderr)
        sys.exit(1)
