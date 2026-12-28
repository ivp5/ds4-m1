"""Fetch the model pack for m1max/, the image encoder with it, check every file, say how to start. Run it again after an interruption: it goes on where it stopped.
make deepseek-setup    see that this Mac has what the programs need, build them, then fetch and check the pack
make deepseek-plan     only say what is missing
DEEPSEEK_MODEL_DIR     another place for the pack than models/deepseek_1214
aria2c fetches when it is installed (brew install aria2): four files at a time, eight connections each. Without it curl does: sixteen pieces of 256 MB at a time."""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
HOME = HERE.parent / 'models/deepseek_1214'   # where the programs look
PACK = Path(os.environ.get('DEEPSEEK_MODEL_DIR') or HOME).expanduser().resolve()
HUB = 'https://huggingface.co/ivp5/DeepSeek-V4.1-Flash-1214-ds4m1/resolve/main/'
FILES = [(l.split()[2], int(l.split()[1]), l.split()[0]) for l in (HERE / 'MANIFEST').read_text().splitlines()]
SIZE = {name: size for name, size, _ in FILES}
DONE = PACK / '.checked'   # what has been checked once: name, size, time of the last change, SHA-256
BOOK = PACK / '.pieces'    # what curl has of every piece: [from, to, so far]
PIECE = 256 << 20
AGAIN = 'Then run make deepseek-setup again.'
NEEDS = '''#import <Metal/Metal.h>
int main(void) { MTLCompileOptions *o = [MTLCompileOptions new]; o.mathMode = MTLMathModeFast; id<MTLResidencySet> s = nil; return s != nil; }
'''


def said(*cmd, **more):
    try:
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True, **more)
        return p.returncode, p.stdout.strip()
    except OSError as x:
        return 127, str(x)


def builds(tools=None):   # do Apple's tools know everything the engine asks for?
    return said('cc', '-x', 'objective-c', '-fobjc-arc', '-fsyntax-only', '-', input=NEEDS, env=dict(os.environ, DEVELOPER_DIR=tools) if tools else None)


def shown(cmd):   # as it would be typed
    return ' '.join("'%s'" % c if re.search(r'[^\w@%+=:,./-]', c) else c for c in cmd)


def offer(question, *cmd):   # the command that mends it; at a terminal it is run on yes
    print('\n    ' + shown(cmd) + '\n')
    if sys.stdin.isatty() and input(question + ' [Y/n] ').strip().lower() in ('', 'y', 'yes'):
        return subprocess.call(cmd) == 0
    return False


def tools():   # what the programs need from this Mac, and how to get it
    if said('uname', '-sm')[1] != 'Darwin arm64':
        print('These programs run on a Mac with Apple silicon.')
        return 1
    system = said('sw_vers', '-productVersion')[1]
    if int(system.split('.')[0]) < 27:
        print('Metal 4.1 is missing. It comes with macOS 27, and this Mac has macOS %s.\nUpdate it: System Settings > General > Software Update. %s' % (system, AGAIN))
        offer('Open Software Update now?', 'open', 'x-apple.systempreferences:com.apple.Software-Update-Settings.extension')
        return 1
    now = said('xcode-select', '-p')
    rc, why = builds()
    print('macOS %s, Metal 4.1. Apple\'s tools: %s, SDK %s: %s' % (system, now[1], said('xcrun', '--show-sdk-version')[1].splitlines()[-1], 'they cannot build the programs.' if rc else 'good.'), flush=True)
    if not rc:
        print('Building the programs in %s:\n' % HERE, flush=True)
        return 0
    newer = [d for d in ('/Library/Developer/CommandLineTools', '/Applications/Xcode.app/Contents/Developer') if d != now[1] and Path(d).is_dir() and not builds(d)[0]]
    if 'license' in why.lower():
        print("The license of Apple's tools has not been accepted yet:")
        offer('Accept it now?', 'sudo', 'xcodebuild', '-license', 'accept')
    elif newer:
        print("Apple's tools in %s cannot build the programs, those in %s can:" % (now[1], newer[0]))
        offer('Use them from now on?', 'sudo', 'xcode-select', '--switch', newer[0])
    elif now[0] or 'invalid active developer path' in why or not Path(now[1]).is_dir():
        print("Apple's command line tools are missing:")
        offer('Open their installer now?', 'xcode-select', '--install')
        print('When the installer is done: make deepseek-setup')
        return 1
    else:
        print("Apple's command line tools are too old (SDK %s). Asking Software Update for new ones ..." % said('xcrun', '--show-sdk-version')[1].splitlines()[-1], flush=True)
        found = re.findall(r'Label: (Command Line Tools[^\n]*)', said('softwareupdate', '--list')[1])
        if found:
            offer('Install them now?', 'sudo', 'softwareupdate', '--install', found[-1])
        elif now[1].startswith('/Applications'):
            print('It has none. Update Xcode in the App Store. ' + AGAIN)
            return 1
        else:
            print('It has none. Move the old ones away and install them anew:\n\n    sudo mv /Library/Developer/CommandLineTools ~/.Trash/\n    xcode-select --install\n\n' + AGAIN)
            return 1
    rc, why = builds()
    if rc:
        print("The programs cannot be built yet. The compiler says:\n%s\n%s" % ('\n'.join(l for l in why.splitlines() if 'error' in l)[:600] or why[:600], AGAIN))
    return int(rc != 0)


def digest(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


def stamp(p):
    s = p.stat()
    return '%d %d' % (s.st_size, s.st_mtime_ns)


def part(name):
    return PACK / (name + '.part')


def control(name):   # aria2c keeps it beside a file that is not whole
    return PACK / (name + '.part.aria2')


def have(name):   # what is on the disk: the pieces lie scattered in the file
    return min(SIZE[name], part(name).stat().st_blocks * 512) if part(name).exists() else 0


def by_aria2(todo):
    wanted = PACK / '.wanted'
    wanted.write_text(''.join('%s%s\n out=%s.part\n' % (HUB, name, name) for name in todo))
    cmd = ['aria2c', '--no-conf', '--dir=%s' % PACK, '--input-file=%s' % wanted, '--continue=true', '--max-concurrent-downloads=4', '--split=8', '--max-connection-per-server=8', '--min-split-size=16M', '--file-allocation=none',
           '--allow-overwrite=true', '--auto-file-renaming=false', '--max-tries=20', '--retry-wait=3', '--console-log-level=warn', '--summary-interval=15', '--download-result=hide']
    print('\n$ %s\n' % shown(cmd), flush=True)
    try:
        subprocess.call(cmd)
    finally:
        wanted.unlink()
    return [name for name in todo if control(name).exists() or not part(name).exists() or part(name).stat().st_size != SIZE[name]]


def by_curl(todo):
    book = json.loads(BOOK.read_text()) if BOOK.exists() else {}
    for name in todo:
        if control(name).exists():   # begun by aria2c, whose list only aria2c can read
            control(name).unlink()
            part(name).unlink()
        if name not in book:   # a file that an earlier setup began holds everything up to its end
            n = min(part(name).stat().st_size, SIZE[name]) if part(name).exists() else 0
            book[name] = [[a, min(a + PIECE, SIZE[name]), min(max(a, n), min(a + PIECE, SIZE[name]))] for a in range(0, SIZE[name], PIECE)]
        part(name).parent.mkdir(parents=True, exist_ok=True)
        part(name).touch()
    wait = [(name, k) for name in todo for k, (a, b, at) in enumerate(book[name]) if at < b]
    missing = lambda: sum(b - at for name in todo for a, b, at in book[name])
    runs, failed, began, first, told, open_ = {}, 0, time.time(), missing(), 0., set(todo)
    print('\n$ curl -fsSL -r FROM-TO %sNAME >> %s/NAME.part      (%d pieces of at most 256 MB, 16 at a time)\n' % (HUB, PACK, len(wait)), flush=True)
    try:
        while (wait or runs) and failed < 60:
            while wait and len(runs) < 16:
                name, k = wait.pop(0)
                f = os.open(part(name), os.O_WRONLY)
                os.lseek(f, book[name][k][2], os.SEEK_SET)   # curl writes on from here
                runs[name, k] = f, subprocess.Popen(['curl', '-q', '-fsSL', '--connect-timeout', '20', '--speed-limit', '1000', '--speed-time', '60', '-r', '%d-%d' % (book[name][k][2], book[name][k][1] - 1), HUB + name], stdout=f, stderr=subprocess.DEVNULL)
            time.sleep(.5)
            for (name, k), (f, p) in list(runs.items()):
                over = p.poll() is not None
                book[name][k][2] = os.lseek(f, 0, os.SEEK_CUR)
                if over:
                    os.close(f)
                    del runs[name, k]
                    if book[name][k][2] < book[name][k][1]:   # broken off: the rest once more
                        failed += 1
                        wait.append((name, k))
            now = time.time()
            if now - told > 2 or not runs and not wait:
                told, left = now, missing()
                BOOK.write_text(json.dumps(book))
                rate = (first - left) / max(1, now - began)
                for name in [n for n in todo if n in open_ and all(at >= b for a, b, at in book[n])]:
                    open_.discard(name)
                    print('\r\x1b[K  fetched: %s' % (PACK / (name + '.part')))
                print('\r\x1b[K%.1f GB to go, %.0f MB/s, %s | %s' % (left / 1e9, rate / 1e6, '%d min' % (left / rate / 60 + 1) if rate else '...', ', '.join(sorted({n for n, _ in runs}))[:90]), end='', flush=True)
    finally:
        for f, p in runs.values():
            p.terminate()
            p.wait()
        for (name, k), (f, p) in runs.items():
            book[name][k][2] = os.lseek(f, 0, os.SEEK_CUR)
        bad = [name for name in todo if any(at < b for a, b, at in book[name])]
        book = {name: v for name, v in book.items() if name in bad or name not in todo}
        BOOK.write_text(json.dumps(book))
        if not book:
            BOOK.unlink()
    print()
    return bad


def main(again=False):
    checked = {}
    for l in DONE.read_text().splitlines() if DONE.exists() else []:
        w = l.split()
        if len(w) == 4 and len(w[3]) == 64:   # an older line without the SHA-256 is checked once more
            checked[w[0]] = ' '.join(w[1:])
    sums = {name: sha for name, _, sha in FILES}
    old = lambda name: name in checked and checked[name].startswith(stamp(PACK / name) + ' ') and not checked[name].endswith(sums[name])   # whole, but of an earlier version of the pack
    here = lambda name, size: (PACK / name).exists() and (PACK / name).stat().st_size == size and not old(name)
    todo = [f for f in FILES if not here(f[0], f[1])]
    left = sum(size - have(name) for name, size, _ in todo)
    disk = next(p for p in (PACK, *PACK.parents) if p.exists())
    free = shutil.disk_usage(disk).free
    print('\nThe model pack\n  from  %s\n  into  %s\n%d of its %d files are here. To fetch: %d files, %.1f GB; %.1f GB are free there.' % (HUB, PACK, len(FILES) - len(todo), len(FILES), len(todo), left / 1e9, free / 1e9), flush=True)
    for name, size, _ in todo:
        print('%10.1f MB  %s%s' % (size / 1e6, name, '   (%.1f MB of it are here, it goes on from there)' % (have(name) / 1e6) if have(name) else ''))
    if 'plan' in sys.argv[1:]:
        return 0
    if left + 4e9 > free:
        print('There is not enough room: %.1f GB are needed. Another disk: DEEPSEEK_MODEL_DIR=/Volumes/... make deepseek-setup' % ((left + 4e9) / 1e9))
        return 1
    PACK.mkdir(parents=True, exist_ok=True)
    staged = [name for name, _, _ in todo]
    if staged:
        aria2 = shutil.which('aria2c') and not BOOK.exists()   # what curl has begun it ends
        print('\nFetching with %s.' % ('aria2c, four files at a time, eight connections each' if aria2 else 'curl, which has begun these files' if shutil.which('aria2c') else 'curl' if left < 10e9 else 'curl. aria2c is often faster: Ctrl+C, brew install aria2, make deepseek-setup'), flush=True)
        bad = (by_aria2 if aria2 else by_curl)(staged)
        if bad:
            print('\nNot whole yet: %s. Run make deepseek-setup again, it goes on from here.' % ', '.join(bad))
            return 1
    bad = []
    new = [f for f in FILES if f[0] in staged or checked.get(f[0]) != stamp(PACK / f[0]) + ' ' + f[2]]
    if new:
        print('\nChecking %d files against their SHA-256:' % len(new), flush=True)
    for i, (name, size, sha) in enumerate(new):
        source = part(name) if name in staged else PACK / name
        print('  %3d of %d  %s ... ' % (i + 1, len(new), source), end='', flush=True)
        actual = digest(source)
        print('right' if actual == sha else 'WRONG', flush=True)
        if name not in staged:
            checked[name] = stamp(source) + ' ' + actual
        if actual != sha:
            if name in staged:
                source.unlink()  # Only the incomplete download. Keep the working file.
            bad.append(name)
    # Leave every installed file in place on a failed download or checksum.
    if not bad:
        for name, _, sha in todo:
            part(name).replace(PACK / name)
            checked[name] = stamp(PACK / name) + ' ' + sha
    if new:
        DONE.write_text(''.join('%s %s\n' % x for x in checked.items()))
    if bad and not again:
        print('\n%d files are of an earlier version of the pack or were damaged; they are fetched anew.' % len(bad), flush=True)
        return main(True)
    if bad:
        print('\nThese files still do not have the published SHA-256: %s. Run the setup again later.' % ', '.join(bad))
        return 1
    if HOME.resolve() != PACK:   # a link leads the programs to it
        if HOME.exists() and not HOME.is_symlink():
            print('\n%s holds another copy and the programs use that one. Move it away and run the setup again.' % HOME)
            return 1
        HOME.parent.mkdir(exist_ok=True)
        HOME.unlink(missing_ok=True)
        HOME.symlink_to(PACK)
        print('\n%s -> %s' % (HOME, PACK))
    print('\nAll %d files are whole. In the directory of a project:\n\n    %s\n\nAs a server for other programs:\n\n    %s --port 8000' % (len(FILES), HERE / 'ds4-agent', HERE / 'ds4-server'))
    return 0


try:
    sys.exit(tools() if 'tools' in sys.argv[1:] else main())
except KeyboardInterrupt:
    print('\nStopped. What has been fetched stays in %s; make deepseek-setup goes on from there.' % PACK)
    sys.exit(130)
