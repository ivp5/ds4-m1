"""Private output draining and deadline control for a single benchmark attempt."""
import os
import queue
import re
import signal
import subprocess
import threading
import time


def _session_members(session):
    """Include tools in separate process groups, even after their parent exits."""
    output = subprocess.check_output(['/bin/ps', '-axo', 'pid='], text=True)
    members = []
    for word in output.split():
        try:
            pid = int(word)
            if os.getsid(pid) == session:
                members.append(pid)
        except (ProcessLookupError, PermissionError):
            pass
    return members


def _stop_group(proc):
    # POSIX_SPAWN_SETPGROUP moves a tool to a new process group but leaves it
    # in the agent's session. Kill that entire session after each attempt.
    session = proc.pid
    for sig, wait in ((signal.SIGTERM, 3.0), (signal.SIGKILL, 3.0)):
        for pid in _session_members(session):
            try:
                if os.getsid(pid) == session:
                    os.kill(pid, sig)
            except ProcessLookupError:
                pass
        end = time.monotonic() + wait
        while time.monotonic() < end:
            proc.poll()
            if not _session_members(session):
                try:
                    proc.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    raise RuntimeError('agent leader still running after cleanup')
                return
            time.sleep(.05)
    if _session_members(session):
        raise RuntimeError('agent session still contains processes after cleanup')


def run_agent(command, prompt, *, cwd, env, startup_timeout=300, deadline=900, expected_identity=None,
              on_launch=None, on_ready=None):
    """Drain private output without storing it and submit only after readiness.

    The caller must place command inside a separately verified OS sandbox. This
    helper does not provide filesystem or network isolation.
    """
    started = time.monotonic()
    proc = subprocess.Popen(command, cwd=cwd, env=env, stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            start_new_session=True)
    markers = queue.Queue()
    identities = []

    def drain(stream, readiness):
        # A bounded line reader avoids retaining private output even without newlines.
        buf = b''
        while True:
            chunk = os.read(stream.fileno(), 4096)
            if not chunk:
                break
            if readiness:
                buf += chunk
                while b'\n' in buf:
                    line, buf = buf.split(b'\n', 1)
                    identity = re.fullmatch(rb'ds4: lessthink strength=(\S+) sha256=([0-9a-f]{64}) version=([123])', line.rstrip(b'\r'))
                    if identity:
                        identities.append({'strength': identity[1].decode('ascii'),
                                           'sha256': identity[2].decode('ascii'), 'version': int(identity[3])})
                    if line.rstrip(b'\r') == b'+DWARFSTAR_WAITING':
                        markers.put(time.monotonic())
                if len(buf) > 8192:
                    buf = buf[-8192:]
        if readiness:
            markers.put(None)

    readers = []
    for stream, readiness in ((proc.stdout, False), (proc.stderr, True)):
        thread = threading.Thread(target=drain, args=(stream, readiness), daemon=True)
        thread.start()
        readers.append(thread)
    try:
        if on_launch:
            on_launch(proc.pid)
        try:
            ready = markers.get(timeout=startup_timeout)
        except queue.Empty:
            return {'status': 'startup_timeout', 'startup_seconds': time.monotonic() - started}
        if ready is None:
            return {'status': 'startup_failure', 'startup_seconds': time.monotonic() - started}
        if expected_identity is not None and (len(identities) != 1 or
                identities[0] != expected_identity):
            return {'status': 'identity_failure', 'startup_seconds': ready - started,
                    'lessthink_identities': identities}
        if on_ready:
            on_ready(proc.pid)
        submitted = time.monotonic()
        sent = queue.Queue()
        def submit():
            try:
                proc.stdin.write(prompt)
                proc.stdin.flush()
                proc.stdin.close()
                sent.put(True)
            except (BrokenPipeError, OSError, ValueError):
                sent.put(False)
        threading.Thread(target=submit, daemon=True).start()
        try:
            if not sent.get(timeout=deadline):
                return {'status': 'submission_failure', 'startup_seconds': ready - started,
                        'agent_seconds': time.monotonic() - submitted, 'submitted_monotonic': submitted}
        except queue.Empty:
            return {'status': 'timeout', 'startup_seconds': ready - started,
                    'agent_seconds': time.monotonic() - submitted, 'submitted_monotonic': submitted}
        remaining = max(0, deadline - (time.monotonic() - submitted))
        try:
            code = proc.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            return {'status': 'timeout', 'startup_seconds': ready - started,
                    'agent_seconds': time.monotonic() - submitted, 'submitted_monotonic': submitted}
        return {'status': 'exited', 'exit_code': code, 'startup_seconds': ready - started,
                'agent_seconds': time.monotonic() - submitted, 'lessthink_identities': identities, 'submitted_monotonic': submitted}
    finally:
        _stop_group(proc)
        for reader in readers:
            reader.join(timeout=1)
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if not stream.closed:
                stream.close()
