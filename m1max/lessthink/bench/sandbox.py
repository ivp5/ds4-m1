"""Generate a deny-by-default macOS sandbox for one disposable agent workspace."""
import json
import os
import re
from pathlib import Path


def _literal(path):
    # JSON string escaping is valid for the quoted strings in SBPL.
    return json.dumps(os.path.realpath(path))


def profile(workspace, readable, writable, *, agent_tmp_existing=None):
    """Return an SBPL profile. Each entry is a directory or exact file.

    Callers must make paths disjoint from credentials, hidden tests and logs.
    Denying network and using a fresh HOME is not sufficient unless all allowed
    directories are audited. Device and Mach access is necessary for Metal.
    """
    workspace = os.path.realpath(workspace)
    allowed = {os.path.realpath(p) for p in readable}
    writes = {os.path.realpath(p) for p in writable}
    if not os.path.isdir(workspace) or workspace not in writes:
        raise ValueError('workspace must exist and be writable')
    if any(p == '/' or not os.path.isabs(p) for p in allowed | writes):
        raise ValueError('invalid allowed path')
    lines = [
        '(version 1)',
        '(deny default)',
        '(allow process*)',
        '(allow sysctl-read)',
        '(allow mach-lookup)',
        '(allow ipc-posix*)',
        '(allow signal (target self))',
        '(allow file-read-metadata)',
        # The system runtime reads the root directory itself on startup.
        '(allow file-read-data (literal "/"))',
        '(allow file-read* (subpath "/System") (subpath "/usr") (subpath "/bin") '
        '(subpath "/Library/Apple") (subpath "/private/var/db/dyld") '
        '(literal "/dev/null") (literal "/dev/random") (literal "/dev/urandom"))',
        '(allow file-read* (subpath "/private/etc/ssl"))',
        '(allow file-write* (literal "/dev/null"))',
        '(allow iokit-open)',
    ]
    for path in sorted(allowed | writes):
        kind = 'subpath' if os.path.isdir(path) else 'literal'
        lines.append(f'(allow file-read* ({kind} {_literal(path)}))')
    for path in sorted(writes):
        lines.append(f'(allow file-write* (subpath {_literal(path)}))')
    if agent_tmp_existing is not None:
        # Stock agent bash uses a fixed /tmp mkstemp prefix. The caller must
        # snapshot existing names immediately before launching each attempt.
        pat = re.compile(r'^/private/tmp/ds4_agent_output_[A-Za-z0-9]{6}$')
        lines.append('(allow file-read* file-write* (regex #"^/private/tmp/ds4_agent_output_[A-Za-z0-9][A-Za-z0-9][A-Za-z0-9][A-Za-z0-9][A-Za-z0-9][A-Za-z0-9]$"))')
        for path in sorted(set(agent_tmp_existing)):
            path = os.path.abspath(path)
            if path.startswith('/tmp/'):
                path = '/private' + path
            if not pat.fullmatch(path):
                raise ValueError('invalid existing agent temporary filename')
            lines.append(f'(deny file-read* file-write* (literal {json.dumps(path)}))')
    return '\n'.join(lines) + '\n'


def command(profile_file, executable, args=()):
    return ['/usr/bin/sandbox-exec', '-f', str(Path(profile_file).resolve()),
            os.path.abspath(executable), *args]
