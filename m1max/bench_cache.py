#!/usr/bin/env python3
"""Run isolated live cache-policy trials and retain raw output and provenance."""
import argparse
import datetime
import hashlib
import json
import math
import os
import pathlib
import re
import subprocess
import time

def parse_fields(line):
    return dict(re.findall(r'([a-z_]+)=([^\s]+)', line))


def validate(a, log, scenario, remap, compact, expected_start, expected_end):
    starts = [parse_fields(x) for x in log.splitlines() if x.startswith('cache start ')]
    totals = [parse_fields(x) for x in log.splitlines() if x.startswith('cache totals ')]
    shrinks = [parse_fields(x) for x in log.splitlines() if x.startswith('cache shrink ')]
    injections = [parse_fields(x) for x in log.splitlines() if x.startswith('cache injection ')]
    resumes = [parse_fields(x) for x in log.splitlines() if x.startswith('cache resume_ms=')]
    parsed = {'starts': starts, 'totals': totals, 'shrinks': shrinks, 'injections': injections, 'resumes': resumes}
    errors = []
    if (len(starts) != 1 or starts[0].get('remap') != str(int(remap == 'on')) or
            starts[0].get('compact') != str(int(compact == 'on')) or starts[0].get('budgets') != '64/8/0'):
        errors.append('missing or incorrect policy')
    if len(totals) < 2 or 'slots' not in totals[0]:
        errors.append('missing starting or ending capacity')
        return parsed, errors
    try:
        initial = int(totals[0]['slots'])
        parsed['initial_slots'] = initial
        if totals[0].get('resident') != '0':
            errors.append('expected an empty application cache at startup')
        if initial <= 1152 or initial % 64:
            errors.append('starting capacity cannot support the planned reductions')
        if expected_start is not None and initial != expected_start:
            errors.append(f'starting capacity {initial} differs from {expected_start}')
        if scenario == 'none':
            if shrinks or injections:
                errors.append('control had a shrink or injection')
            final = initial
        elif (len(injections) != 1 or injections[0].get('tier') != scenario or
              injections[0].get('checkpoint') != str(a.after) or len(shrinks) != 1):
            errors.append('expected exactly one injection and one shrink at the chosen checkpoint')
            final = None
        else:
            sh = shrinks[0]
            try:
                resume = resumes[0] if len(resumes) == 1 else {}
                resume_ms = float(resume['resume_ms'])
                resume_index = int(resume['output_index'])
                if not math.isfinite(resume_ms) or resume_ms < 0 or resume_index < 0:
                    raise ValueError('invalid resume')
                if a.resume_index is not None and resume_index != a.resume_index:
                    raise ValueError('unexpected resume index')
            except (KeyError, ValueError):
                errors.append('missing or invalid resume diagnostic')
            lines = log.splitlines()
            resume_lines = [i for i, line in enumerate(lines) if line.startswith('cache resume_ms=')]
            final_lines = [i for i, line in enumerate(lines) if line.startswith('cache totals ')]
            if len(final_lines) < 3 or len(resume_lines) != 1 or final_lines[-1] < resume_lines[0]:
                errors.append('missing final post-resume capacity snapshot')
            final = int(sh['after'])
            wanted = initial - 64 if scenario == 'moderate' else 1152
            budget = {'moderate': 64, 'high': 8, 'critical': 0}[scenario] if compact == 'on' else 0
            copied = int(sh['rescued'])
            if not 0 <= copied <= budget or int(sh['bytes']) != copied * 8912896:
                errors.append('invalid rescue count or payload size')
            if remap == 'off' and int(sh['moved']):
                errors.append('slabs moved while remapping was disabled')
            if (sh.get('tier') != scenario or sh.get('remap') != str(int(remap == 'on'))
                    or sh.get('compact') != str(int(compact == 'on'))
                    or int(sh['before']) != initial or final != wanted
                    or int(sh['released']) != (initial - wanted) // 64
                    or int(sh['deferred']) != 0):
                errors.append('injected shrink did not complete as requested')
        parsed['final_slots'] = final
        if expected_end is not None and final != expected_end:
            errors.append(f'ending capacity {final} differs from {expected_end}')
        if totals and int(totals[-1]['slots']) != final:
            errors.append('capacity changed after the requested shrink')
    except (ValueError, KeyError) as exc:
        errors.append(f'malformed cache diagnostics: {exc}')
    return parsed, errors


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True, help='1214 pack directory or core file')
    p.add_argument('--prompt-file', required=True)
    p.add_argument('--output', required=True, help='new results directory')
    p.add_argument('--binary', default='m1max/ds4-cache-test')
    p.add_argument('--trials', type=int, default=3)
    p.add_argument('--ctx', type=int, default=32768)
    p.add_argument('--tokens', type=int, default=256)
    p.add_argument('--cache-experts', type=int, default=3584)
    p.add_argument('--after', type=int, default=8, help='safe checkpoint at which to inject pressure (default 8)')
    p.add_argument('--protected-retries', type=int, default=0, help='maximum cold process retries after protected deferral')
    p.add_argument('--resume-index', type=int, help='require shrink to resume at this output token index')
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--skip-negligible', choices=['on', 'off'], default='on')
    p.add_argument('--keep-experts', choices=['on', 'off'], default='off')
    a = p.parse_args()
    if min(a.trials, a.ctx, a.tokens, a.cache_experts, a.after, a.seed) < 1:
        p.error('trials, ctx, tokens, cache-experts, after and seed must be positive')
    if a.protected_retries < 0 or (a.resume_index is not None and a.resume_index < 0):
        p.error('protected-retries and resume-index must be nonnegative')
    output = pathlib.Path(a.output)
    output.mkdir(parents=True, exist_ok=False)
    prompt = pathlib.Path(a.prompt_file).resolve(strict=True)
    binary = pathlib.Path(a.binary).resolve(strict=True)
    model = pathlib.Path(a.model).resolve(strict=True)
    common = [str(binary), '--model', str(model), '--prompt-file', str(prompt), '--ctx', str(a.ctx),
              '--tokens', str(a.tokens), '--seed', str(a.seed), '--temp', '0',
              '--skip-negligible', a.skip_negligible, '--keep-experts', a.keep_experts,
              '--ssd-streaming-cache-experts', str(a.cache_experts)]
    modes = [('legacy', 'off', 'off'), ('remap', 'on', 'off'),
             ('compact', 'off', 'on'), ('combined', 'on', 'on')]
    manifest = {'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
                'binary_sha256': hashlib.sha256(binary.read_bytes()).hexdigest(),
                'prompt_sha256': hashlib.sha256(prompt.read_bytes()).hexdigest(),
                'model': str(model), 'arguments': vars(a), 'runs': [],
                'limitations': 'Live trials do not guarantee identical initial expert layouts, demand traces or OS file cache state. Inspect diagnostics for actual pressure actions and capacities. Wall time includes model loading.'}
    environment = {'DS4_CLI_FORCE_SESSION': '1', 'DS4_CACHE_TRACE': '1',
                   'DS4_CACHE_AFTER': str(a.after), 'DS4_CACHE_COLD': '1'}
    manifest['environment'] = environment
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


    expected_start = None
    expected_ends = {}
    for scenario in ('none', 'moderate', 'high', 'critical'):
        for mode, remap, compact in modes:
            for trial in range(1, a.trials + 1):
                name = f'{scenario}-{mode}-{trial:02d}'
                cmd = common + ['--cache-remap', remap, '--cache-compact', compact,
                                '--cache-rescue-moderate', '64', '--cache-rescue-high', '8',
                                '--cache-rescue-critical', '0']
                env = os.environ.copy()
                for key in list(env):
                    if key.startswith('DS4_CACHE_'):
                        del env[key]
                env.update(environment)
                if scenario != 'none':
                    env['DS4_CACHE_INJECT'] = scenario
                for attempt in range(a.protected_retries + 1):
                    suffix = f'-attempt-{attempt + 1:02d}'
                    attempt_name = name + suffix
                    print(attempt_name, flush=True)
                    started = time.monotonic()
                    with (output / (attempt_name + '.stdout')).open('wb') as stdout, (output / (attempt_name + '.stderr')).open('wb') as stderr:
                        proc = subprocess.run(cmd, env=env, stdout=stdout, stderr=stderr, check=False)
                    elapsed = time.monotonic() - started
                    log = (output / (attempt_name + '.stderr')).read_text(errors='replace')
                    parsed, errors = validate(a, log, scenario, remap, compact, expected_start, expected_ends.get(scenario))
                    if not (output / (attempt_name + '.stdout')).stat().st_size:
                        errors.append('empty generated output')
                    if proc.returncode:
                        errors.append(f'process exited {proc.returncode}')
                    # A deferred injected attempt can later succeed within the same
                    # run. That changes the measured checkpoint and requires a cold restart.
                    shrinks = parsed['shrinks']
                    injections = parsed['injections']
                    retryable = (not proc.returncode and scenario != 'none' and len(injections) >= 1
                        and len(injections) == len(shrinks)
                        and all(x.get('tier') == scenario for x in injections)
                        and injections[0].get('checkpoint') == str(a.after)
                        and shrinks[0].get('reason') == 'protected'
                        and shrinks[0].get('deferred') == '1'
                        and shrinks[0].get('released') == '0'
                        and all(x.get('tier') == scenario for x in shrinks)
                        and len(parsed['starts']) == 1 and len(parsed['totals']) >= 2
                        and parsed['starts'][0].get('remap') == str(int(remap == 'on'))
                        and parsed['starts'][0].get('compact') == str(int(compact == 'on'))
                        and parsed['starts'][0].get('budgets') == '64/8/0'
                        and parsed['totals'][0].get('resident') == '0'
                        and (expected_start is None or parsed['totals'][0].get('slots') == str(expected_start)))
                    manifest['runs'].append({'name': name, 'attempt': attempt + 1, 'log_name': attempt_name, 'command': cmd,
                                             'injection': scenario, 'elapsed_seconds': elapsed,
                                             'exit_code': proc.returncode, 'diagnostics': parsed,
                                             'errors': errors, 'retryable_protected_deferral': retryable})
                    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
                    if not errors:
                        break
                    if retryable and attempt < a.protected_retries:
                        continue
                    raise SystemExit(f'{attempt_name} invalid: {"; ".join(errors)}; see {output / (attempt_name + ".stderr")}')
                if expected_start is None:
                    expected_start = parsed['initial_slots']
                expected_ends.setdefault(scenario, parsed['final_slots'])


if __name__ == "__main__":
    main()
