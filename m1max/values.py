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
_lines, _held, _origin = os.environ.get('HANDS_LINES'), os.environ.get('HANDS_HELD'), os.environ.get('HANDS_ORIGIN')
_oat, _tested = [0, 0, False, 0, ''], any(x in ' '.join(getattr(sys, 'orig_argv', [])) for x in ('pytest', 'py.test', 'unittest'))   # which line of the test runs, how many texts so far, is it the statement that failed, where that is; is this a run of tests at all
if _lines or _held:   # which lines of the project this run goes through: what did not run is not to blame (ds4_batch.h: mend_where). Of a run of pytest or unittest only what its failing tests went through, and behind a colon how many of those that pass went through the same line
    import atexit
    _new = hasattr(sys, 'monitoring') and not _held
    if _held:   # what the lines of the functions in HANDS_WATCH ('FILE\tFROM-TO,FROM-TO' in each of its lines) held in the failing test: a debugger's view (hands.c: trail). A model that reads code runs it in its head, and gets it wrong: '<?>' fits <\?.*?\?>, IGNORE NULLS stands on the inner call
        import ast
        import linecache
        import re
        import reprlib
        import time
        import unicodedata
        _watch = {l.split('\t')[0]: [tuple(map(int, r.split('-'))) for r in l.split('\t')[1].split(',')] for l in os.environ.get('HANDS_WATCH', '').splitlines() if '\t' in l}
        _short = reprlib.Repr()
        _short.maxstring = _short.maxlong = 120
        _short.maxother = 100000   # cut below, at its end: a tree says at its beginning what it is
        _short.maxlist = _short.maxtuple = _short.maxset = _short.maxfrozenset = _short.maxdeque = _short.maxdict = 6
        _short.maxlevel = 3
        _since = {}
        _calls, _far, _often, _keep, _on, _spent, _file = {}, {}, {}, [], [True], [0.0, 0], {}   # function -> {line: what it held} OF ONE CALL, the last one that went through most of its lines: values of several calls side by side read like one that never was; (file, line) -> how often; both of the failing test; is this test to be recorded; seconds
        _born, _alive, _plain, _root = {}, [], (int, float, bool, type(None), type, type(re), type(lambda: 0), type(len), type(_short.repr)), os.path.realpath(os.getcwd()) + os.sep   # WHERE A VALUE WAS MADE: object -> the lines, innermost first, in which it was first seen. What is wrong in a value is seldom wrong where it shows
        _trees, _names, _reads = {}, {}, re.compile(r'\b([a-zA-Z_]\w*)\.([a-zA-Z_]\w*)\b(?!\s*[\w.\[]*\()')   # what a line reads of an object: 'state.pending'
        _sets = re.compile(r'\b([a-zA-Z_]\w*)\.(\w+)(?=\s*(?:[-+*/|&%^@]|//|\*\*|<<|>>)?=(?!=))')

    def _ours(code):   # the file, when somebody asks about this function or one inside it
        f = code.co_filename
        r = _file.get(f)
        if r is None:
            r = _file[f] = os.path.realpath(f) if f[:1] != '<' else ''
        return r if r in _watch and code.co_flags & 1 and any(a <= code.co_firstlineno <= b for a, b in _watch[r]) else ''

    def _text(v):
        try:
            if type(v).__repr__ is object.__repr__ and getattr(v, '__dict__', None):   # '<S object at 0x105b0da90>' says nothing
                t = '%s(%s)' % (type(v).__name__, ', '.join('%s=%s' % (k, _short.repr(w) if type(w).__repr__ is not object.__repr__ else type(w).__name__) for k, w in list(vars(v).items())[:5]))
            else:
                t = ' '.join(_short.repr(v).split())
            t = ''.join(c if c < '\x7f' or unicodedata.category(c) not in ('Mn', 'Mc', 'Me', 'Cf', 'Zs', 'Zl', 'Zp') else '\\u%04x' % ord(c) for c in t)
            t = t if len(t) < 170 else t[:160] + ' ...'
            if type(v) is str and len(v) == 1 and v > '\x7f':
                t += ' (%s, %s)' % (unicodedata.name(v, 'without a name').lower(), unicodedata.category(v))
            return t
        except BaseException:
            return '?'

    def _took(p, s, pos):   # which piece of a pattern took which letters. Whether '<?>' fits <\?[\s\S]*?\?> hangs on which letter is used up, and a model reads tokens, not letters: it went to and fro over that for 2,000 words. So the machine says it, in another representation than words (values.mjs has the same)
        if not isinstance(s, str) or not isinstance(p.pattern, str) or p.flags & re.X:
            return ''
        flags, lit = p.flags & ~re.U, re.compile(r'(?:[^\\[\](){}*+?.^$|]|\\[^A-Za-z0-9])$')

        def read(t, i, g):   # alternatives of pieces, up to a bracket that closes; g: how many groups have been opened
            alts = [[]]
            while i < len(t) and t[i] != ')':
                if t[i] == '|':
                    alts.append([])
                    i += 1
                    continue
                at, g0, inner, lead = i, g, None, ''
                if t[i] == '\\':
                    i += len(re.match(r'\\(?:x[0-9a-fA-F]{2}|u[0-9a-fA-F]{4}|U[0-9a-fA-F]{8}|N\{[^}]*\}|\d+|.)', t[i:], re.S).group())
                elif t[i] == '[':
                    i += 2 if t[i + 1:i + 2] != '^' else 3
                    while t[i] != ']':
                        i += 2 if t[i] == '\\' else 1
                    i += 1
                elif t[i] == '(':
                    lead = re.match(r'\((?:\?(?::|=|!|<=|<!|>|P<\w+>|[aiLmsux-]+:))?', t[i:]).group()
                    if t.startswith(('(?P=', '(?#', '(?('), i):
                        raise ValueError
                    g += lead == '(' or lead.startswith('(?P<')
                    inner, i, g = read(t, i + len(lead), g)
                    i += 1
                else:
                    i += 1
                q = re.match(r'(?:[*+?]|\{\d*(?:,\d*)?\})[?+]?', t[i:]) if i < len(t) else None
                i += len(q.group()) if q and q.group() not in ('{}', '{,}') else 0
                alts[-1].append(dict(t=t[at:i], q=bool(q), lead=lead, inner=inner, g0=g0, n=g - g0, shut=False))
            return alts, i, g

        def run(items, where):   # every piece in a group of its own; the numbers of \1 move along
            k, at = 0, []
            for x in items:
                at.append(k + 1)
                k += 1 + x['n']

            def moved(m):
                if m.group(1) == '\\':
                    return m.group()
                d = int(m.group(1))
                return next(('\\%d' % (at[j] + d - x['g0']) for j, x in enumerate(items) if x['g0'] < d <= x['g0'] + x['n']), '(?:)')
            try:
                m = re.compile(''.join('(' + re.sub(r'\(\?P<\w+>', '(', re.sub(r'\\(\\|[1-9]\d?)', moved, x['t'])) + ')' for x in items), flags).match(s, where)
            except re.error:
                m = None
            return (m, at) if m else None

        def says(t):
            t = _text(t)
            return t if len(t) < 90 else t[:50] + ' ... ' + t[-30:]

        def show(items, r):
            out = []
            for x, a in zip(items, r[1]):
                t, plain = r[0].group(a) or '', bool(lit.match(x['t']))
                if out and plain and out[-1][2]:
                    out[-1][0] += x['t']
                    out[-1][1] += t
                else:
                    out.append([x['t'], t, plain])
            return ', '.join(chr(96) + a[:70] + chr(96) + (' took ' + says(b) if b else ' is the end') for a, b, _ in out if b or a == '$')[:600]
        try:
            alts, end, _ = read(p.pattern, 0, 0)
            if end != len(p.pattern):
                return ''
            m0 = p.search(s, pos)
            if not m0:
                best = (0, '')
                for items in alts[:30]:
                    for i in range(len(items) - 1, 0, -1):
                        r = next((r for r in (run(items[:i], w) for w in range(pos, min(len(s), pos + 300) + 1)) if r and r[0].group()), None)
                        if r:
                            best = max(best, (len(r[0].group()), show(items[:i], r) + ', then ' + chr(96) + items[i]['t'][:70] + chr(96) + ' meets ' + says(s[r[0].end():r[0].end() + 24])))
                            break
                return 'no match' + (': ' + best[1] if best[1] else '')

            def pick(alts, a, b):
                for x in alts:
                    r = run(a + x + b, m0.start())
                    if r and r[0].group() == m0.group():
                        return a + x + b
            items = pick(alts, [], [])
            for _ in range(8):   # a group that is no more than a bracket is opened, and of its alternatives the one that took part stands there
                i = next((i for i, x in enumerate(items) if x['inner'] and not x['q'] and not x['shut'] and x['lead'] not in ('(?=', '(?!', '(?<=', '(?<!', '(?>')), None)
                if i is None:
                    break
                items[i] = dict(items[i], shut=True)
                new = pick(items[i]['inner'], items[:i], items[i + 1:])
                items = new if new and len(new) < 40 else items
            return show(items, run(items, m0.start()))
        except (ValueError, IndexError, TypeError, AttributeError):
            return ''

    def _asked(file, line):   # what stands to be decided in this line: the parts of its condition, and its calls of a pattern
        if file not in _trees:
            got = {}
            try:
                src = ''.join(linecache.getlines(file))
                for x in ast.walk(ast.parse(src)):
                    if isinstance(x, (ast.If, ast.While, ast.IfExp, ast.Assert)):
                        got.setdefault(x.test.lineno if isinstance(x, ast.IfExp) else x.lineno, [[], []])[0].append(x.test)
                    elif isinstance(x, ast.Call) and isinstance(x.func, ast.Attribute) and x.func.attr in ('match', 'search', 'fullmatch') and x.args:
                        got.setdefault(x.lineno, [[], []])[1].append(x)
                _trees[file] = got, src
            except (SyntaxError, ValueError):
                _trees[file] = {}, ''
        return _trees[file][0].get(line), _trees[file][1]

    def _simple(x):   # what can be asked once more without doing anything
        return all(isinstance(y, (ast.Name, ast.Attribute, ast.Constant, ast.Compare, ast.UnaryOp, ast.BinOp, ast.Subscript, ast.Slice, ast.Tuple, ast.List, ast.Set, ast.BoolOp, ast.expr_context, ast.operator, ast.unaryop, ast.cmpop, ast.boolop)) or (isinstance(y, ast.Call) and isinstance(y.func, ast.Name) and y.func.id in ('len', 'isinstance', 'issubclass', 'hasattr', 'callable', 'type', 'ord', 'min', 'max', 'abs') and not y.keywords) for y in ast.walk(x))

    def _decides(frame):   # the parts of the condition ahead, as far as they are asked, and which piece of a pattern takes what
        asked, src = _asked(frame.f_code.co_filename, frame.f_lineno)
        if not asked:
            return []
        out, here = [], frame.f_locals

        def get(x):
            return eval(compile(ast.Expression(x), '<asked>', 'eval'), frame.f_globals, dict(here))

        def go(x):   # its truth, or None when that cannot be asked
            if isinstance(x, ast.BoolOp):
                for y in x.values:
                    v = go(y)
                    if v is None or v == isinstance(x.op, ast.Or):
                        return v
                return isinstance(x.op, ast.And)
            if isinstance(x, ast.UnaryOp) and isinstance(x.op, ast.Not):
                v = go(x.operand)
                return None if v is None else not v
            if not _simple(x) or isinstance(x, ast.Constant):
                return None
            v = get(x)
            if len(out) < 6:
                out.append('%s is %s' % (' '.join((ast.get_source_segment(src, x) or '?').split())[:90], _text(v)))
            return bool(v)
        for x in asked[0][:2]:
            try:
                go(x)
            except Exception:
                pass
        for x in asked[1][:2]:
            try:
                if _simple(x.func.value) and all(_simple(a) for a in x.args):
                    p, a = get(x.func.value), [get(a) for a in x.args]
                    if p is re or getattr(p, '__name__', '') == 're':
                        p, a = re.compile(a[0], *a[2:3]), a[1:2]
                    if isinstance(p, re.Pattern) and a and isinstance(a[0], str):
                        way = _took(p, a[0], a[1] if len(a) > 1 and isinstance(a[1], int) else 0)
                        out += ['%s: %s' % ((ast.get_source_segment(src, x.args[0] if type(get(x.func.value)) is type(re) else x.func.value) or '?')[:60], way)] if way else []
            except Exception:
                pass
        return out

    def _made(frame):   # an object is being constructed: by whom
        v = frame.f_locals.get(frame.f_code.co_varnames[0]) if frame.f_code.co_argcount else None
        if v is None or id(v) in _born or len(_alive) > 300000:
            return
        way, f = [], frame.f_back
        while f and len(way) < 3:
            r = _file.get(f.f_code.co_filename)
            if r is None:
                r = _file[f.f_code.co_filename] = os.path.realpath(f.f_code.co_filename) if f.f_code.co_filename[:1] != '<' else ''
            if r.startswith(_root) and 'site-packages' not in r and f.f_code.co_name[:1] != '<' and f.f_code.co_name != '__init__':
                way.append((r[len(_root):], f.f_lineno, f.f_code.co_name))
            f = f.f_back
        _born[id(v)] = way
        _alive.append(v)

    def _recorder(name, frame):   # one call: which of its variables are others behind a line than before it
        seen, at, fails, gives, ahead, rows, me = {}, [frame.f_code.co_firstlineno], [False], 'gives' if frame.f_code.co_flags & 0x20 else 'returns', [], {}, (name, frame.f_code.co_firstlineno, frame.f_code.co_name)

        def reads(frame, here):   # of the line that comes next
            key = (name, frame.f_lineno)
            if key not in _names:
                text = linecache.getline(frame.f_code.co_filename, frame.f_lineno).split(' #')[0]
                _names[key] = [x for x in dict.fromkeys(_reads.findall(text)) if x not in _sets.findall(text)][:6]
            for o, a in _names[key]:
                v = here.get(o)
                if v is None or isinstance(v, _plain) or callable(getattr(type(v), a, None)):
                    continue
                try:
                    w = getattr(v, a)
                except BaseException:
                    continue
                if not callable(w):
                    m = (id(w), len(w) if type(w) in (list, dict, set) else 0)
                    if seen.get(o + '.' + a) != m and len(ahead) < 3:
                        seen[o + '.' + a] = m
                        ahead.append('%s.%s = %s' % (o, a, _text(w)))

        def look(frame, event, arg):
            t0 = time.perf_counter()
            say, here = ahead[:], frame.f_locals
            ahead.clear()
            for k, v in here.items():
                m = (id(v), len(v) if type(v) in (list, dict, set) else 0)
                if seen.get(k) != m:
                    seen[k] = m
                    if k not in ('self', 'cls') and k[:1] != '.' and k[:2] != '__':
                        way = _born.get(id(v), []) if event == 'call' else []
                        say.append('%s = %s%s' % (k, _text(v), ' [made at %s]' % ' < '.join('%s:%d %s' % w for w in way) if way and 'test' not in way[0][0] else ''))
            if event != 'call':
                for o, k in _sets.findall(linecache.getline(frame.f_code.co_filename, at[0])):
                    if o in here:
                        say.append('%s.%s = %s' % (o, k, _text(getattr(here[o], k, '?'))))
            if event == 'exception':
                fails[0] = True
                say.append('raises %s: %s' % (arg[0].__name__, _text(str(arg[1]))))
            elif event == 'return' and not (fails[0] and arg is None):
                say.append('%s %s' % (gives, _text(arg)))
            if event in ('call', 'line'):
                fails[0] = False
            if say or at[0] not in rows:
                rows[at[0]] = ', '.join(say)[:700]
            if event == 'line':
                at[0] = frame.f_lineno
                _often[(name, at[0])] = _often.get((name, at[0]), 0) + 1
                rows.setdefault(at[0], '')
                reads(frame, here)
                ahead.extend(_decides(frame))
            elif event == 'call':
                _often[(name, at[0])] = _often.get((name, at[0]), 0) + 1
            if event == 'return':   # of a function the last call that went furthest, and of all that went as far what came in and what they gave; those of the last line of the test that called it
                if _since.get(me) != _oat[0]:
                    _since[me] = _oat[0]
                    _calls.pop(me, None)
                    _far.pop(me, None)
                most = len(_calls.get(me, ()))
                if len(rows) >= most:
                    _calls[me] = rows
                if len(rows) > most + 1:
                    _far[me] = [0, []]
                if len(rows) >= most - 1:
                    f = _far.setdefault(me, [0, []])
                    f[0] += 1
                    f[1] = f[1][-7:] + ['%s gave %s' % (rows.get(me[1], '')[:116] or 'nothing', _text(arg)[:116] if not fails[0] else 'an error')]
            _spent[0] += time.perf_counter() - t0
            return look if _spent[0] < 6 else None
        return look(frame, 'call', None)

    def _hold(frame, event, arg):   # the first event of a call
        if not _on[0] or _spent[0] > 6:
            return None
        name = _ours(frame.f_code)
        if frame.f_code.co_name == '__init__':
            _made(frame)
        return _recorder(name, frame) if name else None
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
        if _held:
            want = os.environ.get('HANDS_TEST', '')
            _on[0] = not _keep and (not want or name.split('[')[0] == want)
            _calls.clear()
            _far.clear()
            _often.clear()
        if _new:
            sys.monitoring.restart_events()
        else:
            sys.settrace(_hold if _held else _step)   # a run that measures its coverage had put its own there

    def _test_failed():
        name, want = _test[1] if _test else '', os.environ.get('HANDS_TEST', '')
        _test[:] = [True, name]
        to = _bad if not want or name.split('[')[0] == want else _else
        if len(to) < 4:
            to.append({k: set(v) for k, v in _now.items()})
        if _held and _on[0] and not _keep:
            _keep.append((dict(_calls), dict(_often), dict(_far)))

    def _say_lines():
        sys.monitoring.set_events(3, 0) if _new else sys.settrace(None)
        if _held:
            with open(_held, 'a') as f:
                calls, often, far = _keep[0] if _keep else (_calls, _often, _far)
                for (k, head, called), rows in calls.items():
                    many, brief = far.get((k, head, called), [0, []])
                    if many > 1:
                        rows = dict(rows)
                        rows[head] = '%s. %d calls went as far as this one%s: %s' % (rows.get(head, ''), many, ', the last eight' if many > 8 else '', '; '.join('%d) %s' % (i + 1, t) for i, t in enumerate(brief)))
                    for n, text in sorted(rows.items()):
                        f.write('%s\t%d\t%d\t%s\n' % (k, n, often.get((k, n), 1), text.replace('\t', ' ').replace('\n', ' ')))
            return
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
        if _held and _tested:   # its second run is recorded, below
            pass
        elif 'pytest' in _argv or 'py.test' in _argv:   # pytest runs the tests of unittest itself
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
        elif not (_held and _tested):
            import threading
            threading.settrace(_hold if _held else _step)
            sys.settrace(_hold if _held else _step)
    except ValueError:
        pass
if _origin or (_held and _tested):   # WHERE THE WRONG PIECE WAS MADE. A failing test says: this came out, that was wanted. The first place where the two part lies inside some piece of text, and every text the project's own functions hold while the failing statement runs once more is known with the line that held it first. The smallest one over that place is where it went wrong, whatever its function is called: '\\ ' was made in escape.py, and the test, its message and its name all spoke of newlines
    import ast
    import atexit
    import linecache
    import re
    import reprlib
    import time
    _oroot, _otests = os.path.realpath(os.getcwd()) + os.sep, re.compile(r'(^|/)(tests?|testing)/|(^|/)(test_[^/]*|[^/]*_tests?|conftest|tests)\.py$')
    _kind, _birth, _objs, _attr, _alive, _handed, _ofail, _osets, _stmts, _last, _input = {}, {}, {}, {}, [], [], [], {}, {}, {}, set()   # text -> who held it first; object -> who made it; (object, name) -> who set it; what the test was handed; object -> who changed what it holds
    _ospent, _oplain = [0.0], (int, float, bool, complex, type(None), type, type(re), type(lambda: 0), type(len), str, bytes)
    _copies, _oall, _oshort = ('__deepcopy__', '__copy__', 'copy', 'deepcopy', 'clone', '_copy'), [True, 1.5], reprlib.Repr()   # the whole test, where that is quick; else only its failing statement
    _oshort.maxstring, _oshort.maxother, _oshort.maxlevel = 110, 90, 2

    def _of(code):   # 1: the project's own, 2: its tests, 0: neither
        f = code.co_filename
        k = _kind.get(f)
        if k is None:
            p = os.path.realpath(f) if f[:1] != '<' else ''
            k = _kind[f] = 0 if not p.startswith(_oroot) or 'site-packages' in p else 2 if _otests.search(p[len(_oroot):]) else 1
        return k

    def _note(v, frame, line, how):
        t = type(v)
        if t is str or isinstance(v, str):
            if 0 < len(v) < 20000:
                v = v if t is str else str.__str__(v)
                b = _birth.get(v)
                if b is None or b[0] != _oat[0]:
                    _oat[1] += 1
                    c = frame.f_code
                    own = [w for k, w in ((k, frame.f_locals.get(k)) for k in c.co_varnames[:c.co_argcount]) if k not in ('self', 'cls') and type(w) not in _oplain + (list, dict, tuple) and not hasattr(type(w), '_member_map_')]   # and out of what: the first thing it was given, no name of an enumeration, else what it belongs to
                    _birth[v] = (_oat[0], _oat[1], c.co_filename, line, c.co_name, how, own[0] if own else frame.f_locals.get('self'), not own)
            return
        if t in _oplain:
            return
        if t is list or t is tuple:
            for w in v if len(v) < 5 else v[-1:]:
                if type(w) is str:
                    _note(w, frame, line, how)
        if id(v) not in _objs and len(_alive) < 300000:
            _objs[id(v)] = (0, 0, frame.f_code.co_filename, line, frame.f_code.co_name, how, None)
            _alive.append(v)

    def _sizes(o):   # how much an object holds
        return [len(o) if isinstance(o, (list, dict, set)) else 0] + [len(v) for v in getattr(o, '__dict__', {}).values() if type(v) in (list, dict, set)]

    def _source(frame):   # one call of a function of the project
        f, back, had, long_, prev = frame.f_code.co_filename, frame.f_back, {}, {}, [frame.f_lineno]
        me = frame.f_locals.get('self') if frame.f_code.co_name != '__init__' else None
        size, mark = [_sizes(me)] if me is not None else None, [_oat[1]]
        of = _of(back.f_code) if back is not None else 0
        for k, v in frame.f_locals.items():
            had[k] = v
            if type(v) is list:
                long_[k] = len(v)
            if of == 1:
                _note(v, back, back.f_lineno, k)
            elif isinstance(v, str):
                _input.add(str.__str__(v))   # from the test: nobody here has made it

        def look(frame, event, arg):
            t0, here = time.perf_counter(), frame.f_locals
            for k, v in here.items():
                if had.get(k, had) is not v:
                    had[k] = v
                    if type(v) is list:
                        long_[k] = len(v)
                    _note(v, frame, prev[0], k)
                elif type(v) is list and len(v) != long_.get(k):
                    long_[k] = len(v)
                    if v and type(v[-1]) is str:
                        _note(v[-1], frame, prev[0], k)
            s = _osets.get((f, prev[0]))
            if s is None:
                s = _osets[(f, prev[0])] = re.findall(r'\b([a-zA-Z_]\w*)\.(\w+)(?=\s*(?:[-+*/|&%^@]|//|\*\*|<<|>>)?=(?!=))', linecache.getline(f, prev[0]))
            for o, a in s:
                if o in here:
                    try:
                        _note(getattr(here[o], a), frame, prev[0], o + '.' + a)
                        _attr[(id(here[o]), a)] = (0, 0, f, prev[0], frame.f_code.co_name, o + '.' + a, None)
                        _alive.append(here[o])
                    except Exception:
                        pass
            if size and _sizes(me) != size[0]:
                size[0] = _sizes(me)
                was_ = _last.setdefault(id(me), [])
                if not was_ or was_[-1][1] <= mark[0]:   # not by a call from here
                    _oat[1] += 1
                    was_.append((_oat[0], _oat[1], f, prev[0], frame.f_code.co_name, 'changes', None))
                    _alive.append(me)
            mark[0] = _oat[1]
            if event == 'return' and arg is not None:
                _note(arg, frame, frame.f_lineno, 'returns')
                if of == 2:
                    _handed.append((arg, (0, 0, f, frame.f_lineno, frame.f_code.co_name, 'returns', None)))
            prev[0] = frame.f_lineno
            _ospent[0] += time.perf_counter() - t0
            return look if _ospent[0] < _oall[1] else None
        return look

    def _sides(frame, line):   # of a bare assert: pytest leaves them in the frame
        text, l = ''.join(linecache.getlines(frame.f_code.co_filename)), frame.f_locals
        test = [x.test for x in ast.walk(ast.parse(text)) if isinstance(x, ast.Assert) and x.lineno <= line <= x.end_lineno][-1:]
        test = [y for t in test for y in (t.values if isinstance(t, ast.BoolOp) else [t]) if isinstance(y, ast.Compare) and isinstance(y.ops[0], (ast.Eq, ast.Is))][-1:]
        if not test:
            return None
        left = [v for _, v in sorted((int(k[10:]), v) for k, v in l.items() if k.startswith('@py_assert') and k[10:].isdigit()) if type(v) is not bool and not callable(v)] if any(k.startswith('@py_assert') for k in l) else []

        def known(x):
            try:
                return [ast.literal_eval(x)]
            except ValueError:
                return [l[x.id]] if isinstance(x, ast.Name) and x.id in l else []
        a, b = known(test[0].left), known(test[0].comparators[0])
        for me, other in ((a, b), (b, a)):
            if not me:
                c = [v for v in left if not other or (type(v) is type(other[0]) and v != other[0])] or left
                me += c[-1:]
                left = [v for v in left if not c or v is not c[-1]]
        return (a[0], b[0]) if a and b else None

    def _otest(frame, event, arg):   # a line of the test, or its failure
        if event == 'line':
            _oat[0] += 1
            if frame.f_code.co_name == _oat[4]:
                f = frame.f_code.co_filename
                if f not in _stmts:
                    _stmts[f] = [(x.lineno, x.end_lineno) for x in ast.walk(ast.parse(''.join(linecache.getlines(f)))) if isinstance(x, ast.stmt) and not hasattr(x, 'body')]
                _oat[2] = any(a <= frame.f_lineno <= b and a <= _oat[3] <= b for a, b in _stmts[f])
        elif event == 'exception' and _oat[2]:
            pair, t, last = None, arg[2], None
            while t:
                l = t.tb_frame.f_locals
                for a, b in (('first', 'second'), ('list1', 'list2'), ('d1', 'd2'), ('seq1', 'seq2'), ('set1', 'set2')) if _of(t.tb_frame.f_code) != 1 else ():
                    if a in l and b in l:
                        pair = (l[a], l[b])
                last, t = t, t.tb_next
            try:
                if pair is None and issubclass(arg[0], AssertionError) and last.tb_frame is frame:
                    pair = _sides(frame, frame.f_lineno)
            except Exception:
                pass
            if pair and not (_ofail and _ofail[0]):
                _ofail[:] = [pair]
        return _otest

    def _ocall(frame, event, arg):
        k = _of(frame.f_code)
        if k == 2:
            _oat[0] += 1
            return _otest
        if not k or not (_oat[2] or _oall[0]):
            return None
        if _held:
            return _hold(frame, event, arg) if _spent[0] < _oall[1] else None
        return _source(frame) if _ospent[0] < _oall[1] else None

    def _part(g, e, way='', of=None, name=''):   # down to the first thing in which they differ, and whose it is
        if isinstance(g, (list, tuple)) and isinstance(e, (list, tuple)):
            for i, (x, y) in enumerate(zip(g, e)):
                if x != y:
                    return _part(x, y, '%s[%d]' % (way, i), g)
        elif isinstance(g, dict) and isinstance(e, dict):
            for k in e:
                if k in g and g[k] != e[k]:
                    return _part(g[k], e[k], '%s[%r]' % (way, k), g)
        elif type(g) is type(e) and type(g) not in _oplain:
            for k in list(getattr(g, '__dict__', ())) or [s for c in type(g).__mro__ for s in getattr(c, '__slots__', ()) if isinstance(s, str)]:
                x, y = getattr(g, k, None), getattr(e, k, None)
                if x is not y and x != y:
                    return _part(x, y, '%s.%s' % (way, k), g, k)
        return g, e, way, of, name

    def _over(g, lo, hi):   # the smallest texts over this stretch of the result, each from another function
        found, funcs = [], []
        for v, b in _birth.items():
            i = g.find(v) if len(v) >= hi - lo and v not in _input else -1
            while i >= 0 and not (i <= lo and i + len(v) >= hi):
                i = g.find(v, i + 1)
            if i >= 0:
                found.append((len(v), -b[0], b[1], v, b))
        for _, _, _, v, b in sorted(found, key=lambda x: x[:3]):
            if (b[2], b[4]) not in [f[1] for f in funcs]:
                funcs.append(((v, b), (b[2], b[4])))
        return [f[0] for f in funcs]

    def _otell():
        import difflib
        places, built, says, name = [], [], [], lambda b: '%s:%d (%s)' % (os.path.realpath(b[2])[len(_oroot):], b[3], b[4])
        code = lambda b: name(b) + ': `%s`' % linecache.getline(b[2], b[3]).strip()[:140]

        def made(v, b):   # by whom, and out of what, itself made by whom
            t, o = '%s was made at %s' % (_oshort.repr(v), code(b)), b[6]
            by, then = _objs.get(id(o)), [c for c in _last.get(id(o), []) if c[0] < b[0]][-1:]   # changed by an earlier line of the test
            if by and by[4] in _copies:   # a copy was made by whoever made the thing it was copied from
                for p in [p for p in _alive if type(p) is type(o) and p is not o and _objs.get(id(p), by)[4] not in _copies][:2000]:
                    try:
                        if p == o:
                            by = _objs[id(p)]
                            break
                    except Exception:
                        break
            if then:
                places.append(then[0])
            if by and by[3:5] != b[3:5] and not b[7]:   # who made the parser says nothing
                places.append(by)
                t += ' out of a %s, itself made at %s%s' % (type(o).__name__, code(by), ' and last changed at %s' % code(then[0]) if then else '')
            elif then:
                t += ' out of a %s, last changed at %s' % (type(o).__name__, code(then[0]))
            places.append(b)   # the deepest cause first
            return t
        if _ofail and _ofail[0]:
            a, b = _ofail[0]
            own = lambda v: any(v is h[0] for h in _handed) or (v in _birth and v not in _input if isinstance(v, str) else id(v) in _objs)
            g, e, way, of, attr = _part(*((b, a) if own(b) and not own(a) else (a, b)))
            if isinstance(g, str) and isinstance(e, str):
                p = next((i for i, (x, y) in enumerate(zip(g, e)) if x != y), min(len(g), len(e)))
                s = next((i for i, (x, y) in enumerate(zip(g[p:][::-1], e[p:][::-1])) if x != y), min(len(g), len(e)) - p)
                says.append('The result%s parts from what the test wants behind %r: it has %r for %r.' % (way and ' at ' + way, g[max(0, p - 40):p], g[p:len(g) - s + 12][:90], e[p:len(e) - s + 12][:90]))
                cut = lambda t: re.findall(r'\w+|\s+|[^\w\s]', t)
                x, y, at, spots = cut(g[p:len(g) - s])[:1500], cut(e[p:len(e) - s])[:1500], [p], []
                for t in x:
                    at.append(at[-1] + len(t))
                for tag, i, j, k, m in difflib.SequenceMatcher(None, x, y, False).get_opcodes() if x and y else [('delete' if x else 'insert', 0, len(x), 0, len(y))]:
                    if tag != 'equal':
                        spots.append((at[i], at[j], ''.join(y[k:m])))
                moved = next(((a, b) for a in range(len(spots)) for b in range(len(spots)) if a != b and spots[a][0] == spots[a][1] and len(spots[a][2].strip()) > 2 and g[spots[b][0]:spots[b][1]].strip() == spots[a][2].strip()), None)
                if moved:   # it is there, and stands in the wrong place: where it was put is what counts
                    lo, hi, want = spots[moved[1]]
                    f = _over(g, lo, hi)
                    if f:
                        says[:] = ['The result has %r in another place than the test wants it: behind %r and not behind %r. There %s.' % (want.strip() or g[lo:hi].strip(), g[max(0, lo - 40):lo], g[max(0, p - 40):p], made(*f[0]))]
                        spots = []
                for i, (lo, hi, want) in enumerate(spots[:3]):
                    what = g[lo:hi]
                    if hi - lo < 2:
                        lo, hi = max(0, lo - 1), min(len(g), max(hi, lo + 1))
                    if i and len(what.strip()) < 3:
                        continue
                    f = _over(g, lo, hi)
                    if i and f and (f[0][1][7] or f[0][1][6] is None):
                        continue
                    if f:
                        says.append(('There ' if not i else 'What is too much, %r: ' % what[:60]) + made(*f[0]) + ('' if len(f) < 2 or len(f[1][0]) > 300 else ', and built into %s at %s' % (_oshort.repr(f[1][0]), name(f[1][1]))) + '.')
                        built.extend(b for _, b in f[1:2])
            else:
                says.append('The result%s is %s where the test wants %s.' % (way and ' at ' + way, _oshort.repr(g), _oshort.repr(e)))
                b = _attr.get((id(of), attr)) or next((h[1] for h in _handed[::-1] if h[0] is g or h[0] is of), None) or _objs.get(id(g))
                if b:
                    places.append(b)
                    says.append('It comes from %s.' % code(b))
        with open(_origin, 'a') as f:
            f.write(''.join('PLACE\t%s\t%d\n' % (os.path.realpath(b[2])[len(_oroot):], b[3]) for b in dict.fromkeys(b[:5] for b in places + built)) + (' '.join(says).replace('\n', ' ') + '\n' if says else '') + 'TIME\t%.2f\t%d\t%s\n' % (_ospent[0], len(_birth), _oall[0]))

    def _oagain(run, f, line, name):   # the test has failed: once more, and only what its failing statement does is written down
        if _oat[4]:
            return
        _oat[3:] = [line, name]
        was = sys.gettrace()
        for whole, most in ((True, 1.2), (False, 3)) if _held else ((True, 1.5), (False, 5)):
            _oall[:], _ospent[0], _oat[0], _oat[2] = [whole, most], 0.0, 0, False
            for x in (_birth, _objs, _attr, _alive, _handed, _ofail, _last, _input):
                x.clear()
            if _held:
                _spent[0], _on[0] = 0.0, True
                for x in (_calls, _often, _far, _since, _born):
                    x.clear()
            sys.settrace(_ocall)
            try:
                run()
            except BaseException:
                pass
            finally:
                sys.settrace(None)
            if (_spent[0] if _held else _ospent[0]) < most and (_held or _ofail):
                break
        if _held:
            _keep.append((dict(_calls), dict(_often), dict(_far)))
            _on[0] = False
            sys.settrace(was)
            return
        try:
            _otell()
        except Exception as e:
            sys.stderr.write('origin: %r\n' % e)
        sys.settrace(was)
    _owant = os.environ.get('HANDS_TEST', '')
    if 'pytest' in ' '.join(getattr(sys, 'orig_argv', [])):
        import types

        def _oreport(item, call):
            if call.when == 'call' and call.excinfo is not None and (not _owant or item.nodeid.split('[')[0] == _owant):
                t = call.excinfo.value.__traceback__
                while t and _of(t.tb_frame.f_code) != 2:
                    t = t.tb_next
                if t:
                    _oagain(item.runtest, t.tb_frame.f_code.co_filename, t.tb_lineno, t.tb_frame.f_code.co_name)
        _op = types.ModuleType('ds4_origin')
        _op.pytest_runtest_makereport = _oreport
        sys.modules['ds4_origin'] = _op
        os.environ['PYTEST_ADDOPTS'] = (os.environ.get('PYTEST_ADDOPTS', '') + ' -p ds4_origin').strip()
    else:
        import unittest
        import unittest.case
        _orun = unittest.case.TestCase.run

        def _owatched(self, result=None):
            r = _orun(self, result)
            told = [t for x, t in getattr(result, 'failures', []) + getattr(result, 'errors', []) if x is self] if not _oat[4] and (not _owant or self.id() == _owant) else []
            lines = [int(n) for f, n in re.findall(r'File "([^"]+)", line (\d+)', told[-1]) if os.path.realpath(f).startswith(_oroot) and _otests.search(os.path.realpath(f)[len(_oroot):])] if told else []
            if lines:
                _oagain(lambda: _orun(type(self)(self._testMethodName), unittest.TestResult()), '', lines[0], self._testMethodName)
            return r
        unittest.case.TestCase.run = _owatched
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
