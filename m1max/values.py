"""values.py -- what a failing Python program knew when it failed (ds4-agent --batch on). A bare 'assert f(x) == y' says neither side, an IndexError not the index: the next script then printed them, one reply and some ten seconds each time. Loaded as sitecustomize by every Python a script starts; behind the usual traceback it prints the two sides of the assertion, or the variables of the last frame that belongs to the project. Asked by the glance (HANDS_LINES), it also writes down which lines of the project a run went through."""
import os
import sys
_here = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if not p or os.path.abspath(p) != _here]
for _p in sys.path:   # the installation's own one still counts (Homebrew has one)
    _f = os.path.join(_p, 'sitecustomize.py')
    if _p and os.path.isfile(_f):
        with open(_f) as _s:
            exec(compile(_s.read(), _f, 'exec'), {'__name__': 'sitecustomize', '__file__': _f})
        break
_lines = os.environ.get('HANDS_LINES')
if _lines:   # which lines of the project this run goes through: what did not run is not to blame (ds4_batch.h: mend_where). Of a run of pytest or unittest only what its failing tests went through, and behind a colon how many of those that pass went through the same line
    import atexit
    _new = hasattr(sys, 'monitoring')
    _all, _now, _bad, _ok, _test, _else, _cwd = {}, {}, [], {}, [], [], os.getcwd() + os.sep   # what ran; since the last test began; of each failing test; of how many that passed; [has it failed, its name] while there is a test; of failing ones nobody asked for

    def _line(code, n):
        f = code.co_filename
        if f[:1] != '<' and os.path.abspath(f).startswith(_cwd) and 'site-packages' not in f:
            _now.setdefault((f, 'F' if code.co_flags & 1 else 'M'), set()).add(n)   # M: a module or the body of a class, which run when they are loaded
        return sys.monitoring.DISABLE if _new else None

    def _step(frame, event, arg):   # the way before Python 3.12: slower, so only in the files of the project
        f = frame.f_code.co_filename
        if event == 'call' and (f[:1] == '<' or not os.path.abspath(f).startswith(_cwd) or 'site-packages' in f):
            return None
        if event == 'line':
            _line(frame.f_code, frame.f_lineno)
        return _step

    def _test_begins(name=''):
        for k, v in _now.items():
            _all.setdefault(k, set()).update(v)
            if _test and not _test[0] and k[1] == 'F':
                ok = _ok.setdefault(k[0], {})
                for n in v:
                    ok[n] = ok.get(n, 0) + 1
        _test[:] = [False, name]
        _now.clear()
        if _new:
            sys.monitoring.restart_events()
        else:
            sys.settrace(_step)   # a run that measures its coverage had put its own there

    def _test_failed():
        name, want = _test[1] if _test else '', os.environ.get('HANDS_TEST', '')
        _test[:] = [True, name]
        to = _bad if not want or name.split('[')[0] == want else _else
        if len(to) < 4:
            to.append({k: set(v) for k, v in _now.items()})

    def _say_lines():
        sys.monitoring.set_events(3, 0) if _new else sys.settrace(None)
        _test_begins()
        bad = _bad or _else
        out = {k: v for k, v in _all.items() if k[1] == 'M' or not bad}
        for one in bad:
            for k, v in one.items():
                out.setdefault(k, set()).update(v)
        with open(_lines, 'a') as f:
            for (k, m), v in out.items():
                ok = _ok.get(k, {}) if m == 'F' and bad else {}
                f.write('%s\t%s %s\n' % (os.path.realpath(k), m, ' '.join('%d:%d' % (n, ok[n]) if n in ok else str(n) for n in sorted(v))))

    def _watch_unittest():
        import unittest.case
        run = unittest.case.TestCase.run

        def watched(self, result=None):
            _test_begins(self.id())
            had = len(result.failures) + len(result.errors) if result is not None and hasattr(result, 'failures') else 0
            r = run(self, result)
            if result is not None and hasattr(result, 'failures') and len(result.failures) + len(result.errors) > had:
                _test_failed()
            return r
        unittest.case.TestCase.run = watched
    try:
        if _new:
            sys.monitoring.use_tool_id(3, 'ds4')
            sys.monitoring.register_callback(3, sys.monitoring.events.LINE, _line)
        atexit.register(_say_lines)
        _argv = ' '.join(getattr(sys, 'orig_argv', []))
        if 'pytest' in _argv or 'py.test' in _argv:   # pytest runs the tests of unittest itself
            import types
            _p = types.ModuleType('ds4_went')
            _p.pytest_runtest_logstart = lambda nodeid, location: _test_begins(nodeid)
            _p.pytest_runtest_logreport = lambda report: _test_failed() if report.failed else None
            sys.modules['ds4_went'] = _p
            os.environ['PYTEST_ADDOPTS'] = (os.environ.get('PYTEST_ADDOPTS', '') + ' -p ds4_went').strip()
        else:
            _watch_unittest()
        if _new:
            sys.monitoring.set_events(3, sys.monitoring.events.LINE)
        else:
            import threading
            threading.settrace(_step)
            sys.settrace(_step)
    except ValueError:
        pass
_was = sys.excepthook


def _seen(kind, value, trace):
    _was(kind, value, trace)
    try:
        import ast
        import linecache
        import reprlib
        import types
        short = reprlib.Repr()
        short.maxlist = short.maxtuple = short.maxdict = short.maxset = short.maxfrozenset = short.maxdeque = 24
        short.maxstring = short.maxother = short.maxlong = 240
        cwd, at = os.getcwd() + os.sep, None
        while trace:
            name = trace.tb_frame.f_code.co_filename
            if name in ('<string>', '<stdin>') or (os.path.abspath(name).startswith(cwd) and 'site-packages' not in name):
                at = trace
            trace = trace.tb_next
        if at is None or not issubclass(kind, Exception):
            return
        f, line, say = at.tb_frame, at.tb_lineno, []
        if kind is AssertionError and not value.args:
            text = ''.join(linecache.getlines(f.f_code.co_filename, f.f_globals))
            argv = getattr(sys, 'orig_argv', [])
            if not text and '-c' in argv:
                text = argv[argv.index('-c') + 1]
            test = [n.test for n in ast.walk(ast.parse(text)) if isinstance(n, ast.Assert) and n.lineno <= line <= n.end_lineno][-1:]   # none where the program came through a pipe
            parts = [q for t in test for q in (t.values if isinstance(t, ast.BoolOp) else [t])]
            parts = [q for p in parts for q in ([p.left] + p.comparators if isinstance(p, ast.Compare) else [p.operand] if isinstance(p, ast.UnaryOp) else [p])]
            for p in parts:
                try:
                    ast.literal_eval(p)
                except ValueError:
                    say.append('  %s is %s' % (' '.join((ast.get_source_segment(text, p) or '?').split())[:160], short.repr(eval(compile(ast.Expression(p), '<seen>', 'eval'), f.f_globals, f.f_locals))))
        if not say:
            no = (types.ModuleType, types.FunctionType, types.BuiltinFunctionType, type)
            for k, v in list(f.f_locals.items()):
                if not k.startswith('__') and not isinstance(v, no) and len(say) < 10:
                    say.append('  %s = %s' % (k, short.repr(v)))
        if say:
            sys.stderr.write(('Values there:\n' + '\n'.join(say))[:1400] + '\n')
    except BaseException:
        pass


sys.excepthook = _seen
