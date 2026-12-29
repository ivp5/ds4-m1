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
if _lines and hasattr(sys, 'monitoring'):   # which lines of the project this run goes through: what did not run is not to blame (ds4_batch.h: mend_where)
    import atexit
    _went, _cwd = {}, os.getcwd() + os.sep

    def _line(code, n):
        f = code.co_filename
        if f[:1] != '<' and os.path.abspath(f).startswith(_cwd) and 'site-packages' not in f:
            _went.setdefault(f, set()).add(n)
        return sys.monitoring.DISABLE

    def _say_lines():
        sys.monitoring.set_events(3, 0)
        with open(_lines, 'a') as f:
            for k, v in list(_went.items()):
                f.write('%s\t%s\n' % (os.path.realpath(k), ' '.join(map(str, sorted(v)))))
    try:
        sys.monitoring.use_tool_id(3, 'ds4')
        sys.monitoring.register_callback(3, sys.monitoring.events.LINE, _line)
        sys.monitoring.set_events(3, sys.monitoring.events.LINE)
        atexit.register(_say_lines)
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
