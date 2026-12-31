"""Check the actual front ends without starting inference."""
import subprocess

flags = ['--cache-remap','--cache-compact','--cache-rescue-moderate',
         '--cache-rescue-high','--cache-rescue-critical']
for exe in ('./ds4', './ds4-agent', './ds4-server'):
    def run(*args):
        return subprocess.run([exe, *args], capture_output=True, text=True, timeout=10)
    assert run('--help').returncode == 0
    for mode in ('on', 'off'):
        result = run('--cache-rescue-high', 'off', '--cache-remap', mode,
                     '--cache-compact', mode, '--cache-rescue-critical', '0',
                     '--cache-rescue-moderate', '64', '--cache-rescue-high', '8',
                     '--keep-experts', 'off', '--help', 'runtime')
        assert result.returncode == 0, result.stderr
        for flag in flags:
            assert flag in result.stdout + result.stderr, (exe, flag)
    for flag in flags:
        for bad in ([], ['65'], ['-1'], ['0.5'], ['99999999999999999999']):
            result = run('--cache-compact', 'off', flag, *bad)
            assert result.returncode == 2 and flag in result.stderr, (exe, flag, result)
    print(exe, 'cache options passed')
