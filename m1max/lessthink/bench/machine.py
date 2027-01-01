"""Minimal local evidence for the two-arm native M1 Max run."""
from pathlib import Path
import plistlib
import subprocess
import time
from xml.parsers.expat import ExpatError


def read(*args):
    process = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                             timeout=15, text=True)
    return process.stdout.strip() if process.returncode == 0 else None


def power():
    battery = read('/usr/bin/pmset', '-g', 'batt')
    return {'timestamp': time.time(), 'ac': 'AC Power' in (battery or ''),
            'mode': read('/usr/bin/pmset', '-g', 'custom'),
            'thermal': read('/usr/bin/pmset', '-g', 'therm'),
            'swap': read('/usr/sbin/sysctl', '-n', 'vm.swapusage'),
            'vm': read('/usr/bin/vm_stat')}


def storage(path):
    """Find the storage backing an existing path."""
    resolved = Path(path).resolve(strict=True)
    lines = (read('/bin/df', '-P', str(resolved)) or '').splitlines()
    if len(lines) < 2 or not lines[-1].split():
        raise RuntimeError(f'cannot identify storage for {path}')
    device = lines[-1].split()[0]
    disk = plistlib.loads(subprocess.check_output(
        ['/usr/sbin/diskutil', 'info', '-plist', device], timeout=15))
    if not isinstance(disk, dict):
        raise RuntimeError(f'cannot identify storage for {path}')
    return {k: disk.get(k) for k in ('Internal', 'SolidState', 'BusProtocol')}


def hardware(pack):
    return {'cpu': read('/usr/sbin/sysctl', '-n', 'machdep.cpu.brand_string'),
            'ram': read('/usr/sbin/sysctl', '-n', 'hw.memsize'),
            'macos': read('/usr/bin/sw_vers'), 'compiler': read('/usr/bin/cc', '--version'),
            'storage': storage(pack),
            'state': power()}


def require_benchmark_hardware(pack, state):
    """Validate and record the hardware and volumes used by the comparison."""
    try:
        platform = hardware(pack)
        platform['scratch_storage'] = storage(state)
        if platform['cpu'] != 'Apple M1 Max':
            raise RuntimeError('benchmark requires an Apple M1 Max')
        if int(platform['ram']) != 64 * 1024 ** 3:
            raise RuntimeError('benchmark requires 64 GiB of memory')
        if platform['state']['ac'] is not True:
            raise RuntimeError('benchmark requires AC power')
        for label, disk in (('model pack', platform['storage']),
                            ('scratch directory', platform['scratch_storage'])):
            if disk['Internal'] is not True or disk['SolidState'] is not True:
                raise RuntimeError(f'benchmark requires {label} on an internal SSD')
    except (OSError, subprocess.SubprocessError, ValueError, TypeError, KeyError,
            IndexError, plistlib.InvalidFileException, ExpatError) as exc:
        raise RuntimeError(f'cannot verify benchmark hardware: {exc}') from exc
    return platform


def verify_pack_use(pid, pack):
    # These descriptors remain open throughout native inference. lsof is
    # restricted to the child process and these two verified files.
    names = [str(Path(pack, rel).resolve(strict=True))
             for rel in ('FIRwide/00.fir', 'engram_iq4nl.bin')]
    listing = read('/usr/sbin/lsof', '-nP', '-a', '-p', str(pid), '-Fn', '--', *names)
    found = {line[1:] for line in (listing or '').splitlines() if line.startswith('n')}
    if found != set(names):
        raise RuntimeError('ready process does not have the verified pack open')
    return names
