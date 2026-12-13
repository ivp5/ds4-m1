"""Check the repair handoff without loading a model or executing a proposal."""
import unittest
from unittest.mock import mock_open, Mock
from ask import resolve, unique, FunctionEdit, proposed_python, save_change


def response(source):
    fence = chr(96) * 3
    return fence + "python\n" + source + "\n" + fence


class Evidence(unittest.TestCase):
    def test_all_binary_three_candidate_verdicts(self):
        # Independent integer oracle. Order of case IDs is irrelevant.
        def evidence(code):
            return {str(i):str((code>>i)&1) for i in range(3)}
        for mask in range(4096):
            target = mask & 7
            trials = [(mask>>shift)&7 for shift in (3,6,9)]
            got = resolve(dict(expected=evidence(target),
                               observed={str(i):evidence(v) for i,v in enumerate(trials)}))
            self.assertEqual(got,dict(matches=[str(i) for i,v in enumerate(trials) if v==target],generated=0))

    def test_missing_extra_duplicate_and_ambiguous_values(self):
        for row in ({}, {'0':'1','1':'1'}, {'0':True}, {'0':1}, {'1':'1'}):
            with self.assertRaises(ValueError):
                resolve(dict(expected={'0':'1'},observed={'trial':row}))
        with self.assertRaises(ValueError):
            unique([('x','yes'),('x','no')])


class ProposedFile(unittest.TestCase):
    def test_no_change_and_exclusive_create(self):
        dest = Mock()
        dest.open = mock_open()
        self.assertFalse(save_change(dest, b'same', b'same'))
        dest.open.assert_not_called()
        self.assertTrue(save_change(dest, b'old', b'new'))
        dest.open.assert_called_once_with('xb')
        dest.open().write.assert_called_once_with(b'new')
    def test_exact_source_without_execution(self):
        for source in ("π = '☀'", "raise RuntimeError('never run a candidate')",
                       "async def run(): await f()", "def stream():\n    yield 2"):
            with self.subTest(source=source):
                self.assertEqual(proposed_python(response(source)), source + "\n")

    def test_must_compile_as_file(self):
        for source in ("return 7", "break", "continue", "await f()", "nonlocal x",
                       "def f(x, x): pass", "from __future__ import unrecognized",
                       "__debug__ = False", "def f():\n    nonlocal absent",
                       "# coding: no-such-encoding\nx = 1", "x ="):
            with self.subTest(source=source), self.assertRaises(SyntaxError):
                proposed_python(response(source))

    def test_incomplete_response_is_not_a_file(self):
        for text in ("", "a description", response(""), "<think>unfinished",
                     response("x = 1")[:-1]):
            with self.subTest(text=text), self.assertRaises(ValueError):
                proposed_python(text)

    def test_bare_module_keeps_original_declarations(self):
        api = "class C: pass\nasync def fetch(): pass\ndef lookup(): pass"
        source = "'A module'\nimport json\n" + api
        self.assertEqual(proposed_python(source, api), source + "\n")
        self.assertEqual(proposed_python(response(source), api), source + "\n")
        for bad in ("Done", response(source)[:-1], "python\n" + source, source + "\nDone",
                    source.replace("class C", "class D"), source.replace("async ", ""),
                    source.replace("lookup", "other"), "def outer():\n    def lookup(): pass"):
            with self.subTest(text=bad), self.assertRaises((SyntaxError, ValueError)):
                proposed_python(bad, api)
        with self.assertRaises(ValueError):
            proposed_python("Done", "value = 1")


class OneFunction(unittest.TestCase):
    def test_preserve_bytes_outside_the_definition(self):
        prefix = b'\xef\xbb\xbf' + '# α\r\n@memo\r\n'.encode()
        suffix = ' # 後\r\n\r\nM = "untouched"'.encode()
        old = 'async def f(π: int = 3) -> int: return π'
        new = 'async def f(π: int = 3) -> int:\n    return π + 1'
        edit = FunctionEdit(prefix + old.encode() + suffix, 'f')
        proposal = proposed_python(response(new), edit.src)
        self.assertEqual(edit.splice(proposal),
                         prefix + new.replace('\n', '\r\n').encode() + suffix)

    def test_scope(self):
        original = b'def f(x): return x\n'
        for text in [original * 2, b'class C:\n    def f(self): pass',
                     b'# coding: latin-1\ndef f(x): return x']:
            with self.assertRaises(ValueError):
                FunctionEdit(text, 'f')
        edit = FunctionEdit(original, 'f')
        for response_text in ('def f(x=1): pass', 'def g(x): pass', 'async def f(x): pass',
                              'def f(x): pass\nrun()', '@memo\ndef f(x): pass',
                              'def f(x) -> int: return x'):
            with self.subTest(response_text), self.assertRaises(ValueError):
                edit.splice(response_text)


class Method(unittest.TestCase):
    def test_sibling_decorators_unicode_and_strings(self):
        prefix = b'\xef\xbb\xbf' + (
            '# α\r\nclass Library:\r\n\tclass Page:\r\n\t\t@classmethod\r\n\t\t').encode()
        original = b'def _read(cls): return 1'
        suffix = b' # untouched\r\nclass Other:\r\n    def _read(self): return 99\r\n'
        edit = FunctionEdit(prefix + original + suffix, 'Library.Page._read')
        self.assertNotIn('Other', edit.prompt('repair', True))
        self.assertIn('Other', edit.prompt('repair'))
        new = 'def _read(cls):\n    return """one\ntwo\n  three"""'
        expected = b'def _read(cls):\r\n\t\t    return """one\r\ntwo\r\n  three"""'
        for answer in (new, response(new), '    ' + new.replace('\n    return', '\n        return')):
            proposal = proposed_python(answer, edit.src, definition=True)
            self.assertEqual(edit.splice(proposal), prefix + expected + suffix)

    def test_literal_and_async_round_trip(self):
        src = b'class Worker:\n    async def run(self):\n        return """a\nb\n"""\n'
        edit = FunctionEdit(src, 'Worker.run')
        self.assertEqual(edit.splice(edit.src), src)
        for reply in ['def run(self): return 0', 'async def run(): return 0',
                      'async def run(self): pass\nextra = True', '@f\nasync def run(self): pass']:
            with self.assertRaises(ValueError):
                edit.splice(reply)

    def test_ambiguous_or_wrong_scope(self):
        src = b'class T:\n    def f(self): pass\n'
        for module, name in [(src, 'f'), (src, 'T'), (src, 'T.f.g'), (src*2, 'T.f'),
                             (src+b'    def f(self): pass\n', 'T.f')]:
            with self.assertRaises(ValueError):
                FunctionEdit(module, name)


if __name__ == "__main__":
    unittest.main()
