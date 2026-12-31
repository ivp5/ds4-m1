#!/usr/bin/env python3
"""Exercise two local chat sessions and retain the server's cache diagnostics."""
import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--model', type=Path, default=ROOT / 'models/deepseek_1214')
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--ctx', type=int, default=32768)
parser.add_argument('--cache-experts', type=int, default=3584)
parser.add_argument('--timeout', type=float, default=1800)
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=False)
out = args.output.resolve()
model = args.model.resolve(strict=True)
binary = ROOT / 'm1max/ds4-server-cache-test'
assert binary.is_file(), 'Build with make -C m1max cache-native'

# Ask the kernel for an unused loopback port. Only this server is contacted.
with socket.socket() as sock:
    sock.bind(('127.0.0.1', 0))
    port = sock.getsockname()[1]
base = f'http://127.0.0.1:{port}'
env = os.environ.copy()
for key in list(env):
    if key.startswith('DS4_CACHE_'):
        del env[key]
env.update(DS4_CACHE_INJECT='cycle', DS4_CACHE_AFTER='2', DS4_CACHE_TRACE='1')
command = [str(binary), '--model', str(model), '--host', '127.0.0.1', '--port', str(port),
           '--ctx', str(args.ctx), '--batched-session', '2', '--keep-experts', 'off',
           '--ssd-streaming-cache-experts', str(args.cache_experts), '--kv-disk-dir', str(out / 'kv')]
result = {'command': command, 'environment': {k: env[k] for k in env if k.startswith('DS4_CACHE_')},
          'requests': [], 'errors': []}

def request(method, path, data=None, timeout=60):
    payload = None if data is None else json.dumps(data).encode()
    req = urllib.request.Request(base + path, payload, {'Content-Type': 'application/json'}, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response)

def chat(messages):
    start = time.monotonic()
    reply = request('POST', '/v1/chat/completions', {'model': 'ds4', 'messages': messages,
                    'reasoning_effort': 'none', 'max_tokens': 96, 'temperature': 0, 'stream': False}, args.timeout)
    choice = reply['choices'][0]
    text = choice['message'].get('content') or ''
    if not isinstance(text, str) or not text.strip():
        raise RuntimeError(f'empty answer: {choice!r}')
    return {'elapsed_seconds': time.monotonic() - start, 'response': reply, 'text': text}

logfile = out / 'server.log'
with logfile.open('wb') as log:
    proc = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=env)
    try:
        deadline = time.monotonic() + args.timeout
        while True:
            if proc.poll() is not None:
                raise RuntimeError(f'server exited during startup: {proc.returncode}')
            try:
                request('GET', '/v1/models', timeout=3)
                break
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                if time.monotonic() >= deadline:
                    raise RuntimeError('server startup timed out')
                time.sleep(.5)
        prompts = ['Remember the code word is lantern. Repeat the code word.',
                   'Remember the code word is meadow. Repeat the code word.']
        histories = [[{'role': 'user', 'content': p}] for p in prompts]
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(chat, h) for h in histories]
            answers = [f.result() for f in futures]
        result['requests'].extend(answers)
        # Wait until idle handling actually marks buffers volatile. Elapsed
        # time alone does not establish whether the scheduler invoked lend().
        deadline = time.monotonic() + min(args.timeout, 60)
        while True:
            trace = logfile.read_text(errors='replace')
            last_lend = trace.rfind('cache lend ')
            last_takeback = trace.rfind('cache takeback ')
            if last_lend >= 0 and last_lend > last_takeback:
                break
            if proc.poll() is not None:
                raise RuntimeError(f'server exited before idle lending: {proc.returncode}')
            if time.monotonic() >= deadline:
                raise RuntimeError('idle cache lend was not observed')
            time.sleep(.25)
        for history, answer in zip(histories, answers):
            history.extend([{'role': 'assistant', 'content': answer['text']},
                            {'role': 'user', 'content': 'What code word did I ask you to remember?'}])
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(chat, h) for h in histories]
            resumed = [f.result() for f in futures]
        trace = logfile.read_text(errors='replace')
        if trace.find('cache takeback ', last_lend) < 0:
            raise RuntimeError('cache takeback was not observed after idle lend and resume')
        result['requests'].extend(resumed)
        for answer, word in zip(resumed, ('lantern', 'meadow')):
            if word not in answer['text'].lower():
                raise RuntimeError(f'resumed answer did not contain {word}: {answer["text"]!r}')
    except Exception as exc:
        result['errors'].append(str(exc))
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT)
        else:
            result['errors'].append(f'server exited before shutdown: {proc.returncode}')
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            result['errors'].append('server did not exit after SIGINT')
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        result['exit_code'] = proc.returncode
        if proc.returncode != 0:
            result['errors'].append(f'server exited with status {proc.returncode}')

text = logfile.read_text(errors='replace')
shrinks = [line for line in text.splitlines() if line.startswith('cache shrink ')]
result['shrink_events'] = shrinks
if not any('tier=moderate' in line and 'released=1' in line for line in shrinks):
    result['errors'].append('No successful cycle shrink observed')
if sum('tier=moderate' in line and 'released=1 ' in line for line in shrinks) < 2:
    result['errors'].append('Repeated shrink after attempted regrowth was not observed')
result['note'] = 'Idle lend and takeback were checked in the live trace. No actual OS purge is required.'
(out / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
if result['errors']:
    raise SystemExit('; '.join(result['errors']))
print(f'Server validation passed. Results in {out}')
