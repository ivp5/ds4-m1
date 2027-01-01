"""Release-flag validation, local REPL replay and loopback HTTP smoke tests."""
import argparse
import hashlib
import http.client
import json
from pathlib import Path
import signal
import socket
import struct
import subprocess
import zlib
import time


def check(condition, label):
    if not condition:
        raise RuntimeError(label)


def controls(binaries, env):
    for name in ('ds4', 'ds4-agent', 'ds4-server'):
        path = binaries / name
        for value in ('nan', '-inf', '1.1', '0.5foo', '-0.1', '1e999', ''):
            command = [path, '--lessthink', value, '--help']
            p = subprocess.run(command, env=env, capture_output=True, timeout=20)
            check(p.returncode == 2 and b'--lessthink' in p.stderr, f'{name} accepted {value}')
        for value in ('0', '0.5', '1'):
            p = subprocess.run([path, '--lessthink', value, '--help'], env=env,
                               capture_output=True, timeout=20)
            check(p.returncode == 0 and b'--lessthink-file' in p.stdout + p.stderr, name)
    print('CLI controls passed', flush=True)


def repl(binaries, options, env, tmp):
    inputs = (b'/lessthink\nRepeat only the word lemon.\n/lessthink 1\n'
              b'What was that word?\n/lessthink off\nWhat was the word again?\n/exit\n')
    result = subprocess.run([binaries/'ds4', *options, '--nothink', '--temp', '0', '-n', '12'],
                            env=env, cwd=tmp, input=inputs, capture_output=True, timeout=240)
    check(result.returncode == 0 and result.stderr.count(b'lessthink strength=1 ') == 1 and
          result.stderr.count(b'generation:') == 3 and
          result.stdout.count(b'transcript will be replayed') == 2, 'REPL transitions failed')
    check(result.stdout.lower().count(b'lemon') >= 3, 'REPL did not retain the original word')
    print('REPL replay passed', flush=True)


def http_smoke(binaries, options, env, tmp, vector):
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        port = s.getsockname()[1]
    def request(path, body=None):
        c = http.client.HTTPConnection('127.0.0.1', port, timeout=120)
        try:
            c.request('GET' if body is None else 'POST', path,
                      None if body is None else json.dumps(body), {'Content-Type': 'application/json'})
            response = c.getresponse()
            check(response.status == 200, f'{path} HTTP {response.status}')
            return json.loads(response.read())
        finally:
            c.close()
    args = [binaries/'ds4-server', *options, '--host', '127.0.0.1', '--port', str(port),
            '--lessthink', '1', '--kv-disk-dir', tmp/'kv']
    log = tmp/'server.log'
    with log.open('wb') as f:
        p = subprocess.Popen(args, cwd=tmp, env=env, stdout=f, stderr=f)
        try:
            deadline = time.monotonic() + 180
            while True:
                check(p.poll() is None, 'server exited before readiness')
                try:
                    request('/v1/models')
                    break
                except ConnectionError:
                    check(time.monotonic() < deadline, 'server readiness timeout')
                    time.sleep(.25)
            for word in ('red', 'blue'):
                reply = request('/v1/chat/completions', {
                    'model': 'ds4', 'messages': [{'role': 'user', 'content': 'Reply with just this one word and no punctuation: ' + word}],
                    'reasoning_effort': 'none', 'temperature': 0, 'max_tokens': 32, 'stream': False})
                check(word in (reply['choices'][0]['message']['content'] or '').lower(), 'unexpected answer')
            check(p.poll() is None, 'server exited before shutdown')
        finally:
            if p.poll() is None:
                p.send_signal(signal.SIGINT)
                try:
                    p.wait(timeout=40)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()
                    raise
    check(p.returncode == 0, 'unclean server termination')
    line = 'ds4: lessthink strength=1 sha256=' + hashlib.sha256(vector.read_bytes()).hexdigest() + ' version=3'
    check(log.read_bytes().splitlines().count(line.encode()) == 1, 'missing or duplicate server identity')
    check(any(tmp.glob('kv-lt3-*')) and not (tmp/'kv').exists(), 'server KV namespace')
    print('Two loopback requests and cache isolation passed')


def vision_smoke(binaries, options, env, tmp):
    # Generate a uniform RGB PNG fixture without a third-party image library.
    def chunk(kind, data):
        return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data))

    path = tmp / 'sample.png'
    header = struct.pack('>IIBBBBB', 336, 336, 8, 2, 0, 0, 0)
    pixels = (b'\0' + bytes([0, 0, 255]) * 336) * 336
    path.write_bytes(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', header) +
                     chunk(b'IDAT', zlib.compress(pixels)) + chunk(b'IEND', b''))
    run = subprocess.run([binaries/'ds4', *options, '--lessthink', '1', '--image', path,
                          '--nothink', '--temp', '0', '-n', '32', '-p',
                          'What color is this image? Reply in one English word.'],
                         env=env, cwd=tmp, capture_output=True, timeout=240)
    check(run.returncode == 0 and b'lessthink strength=1 ' in run.stderr, 'image prompt failed')
    check(b'blue' in run.stdout.lower(), 'unexpected image answer')
    print('Native vision encoder and image answer passed', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pack', type=Path)
    parser.add_argument('vector', type=Path)
    parser.add_argument('scratch', type=Path)
    parser.add_argument('--vision', action='store_true', help='also exercise the optional vision encoder')
    args = parser.parse_args()
    binaries = Path(__file__).resolve().parents[1]
    tmp = args.scratch.resolve()
    tmp.mkdir(parents=True, exist_ok=False)
    vector = args.vector.resolve(strict=True)
    options = ['--model', args.pack.resolve(strict=True), '--ctx', '32768', '--skip-negligible', 'off', '--lessthink-file', vector]
    env = {'HOME': str(tmp), 'TMPDIR': str(tmp), 'PATH': '/usr/bin:/bin'}
    controls(binaries, env)
    repl(binaries, options, env, tmp)
    http_smoke(binaries, options, env, tmp, vector)
    if args.vision:
        vision_smoke(binaries, options, env, tmp)


if __name__ == '__main__':
    main()
