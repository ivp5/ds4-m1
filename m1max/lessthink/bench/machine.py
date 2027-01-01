"""Minimal local evidence for the two-arm native M1 Max run."""
from pathlib import Path
import plistlib
import subprocess
import time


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


def hardware(pack):
    device = read('/bin/df', '-P', str(pack)).splitlines()[-1].split()[0]
    disk = plistlib.loads(subprocess.check_output(['/usr/sbin/diskutil', 'info', '-plist', device]))
    return {'cpu': read('/usr/sbin/sysctl', '-n', 'machdep.cpu.brand_string'),
            'ram': read('/usr/sbin/sysctl', '-n', 'hw.memsize'),
            'macos': read('/usr/bin/sw_vers'), 'compiler': read('/usr/bin/cc', '--version'),
            'storage': {k: disk.get(k) for k in ('Internal', 'SolidState', 'BusProtocol')},
            'state': power()}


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
