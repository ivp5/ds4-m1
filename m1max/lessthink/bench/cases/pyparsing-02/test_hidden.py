import unittest
import pyparsing as pp

class Check(unittest.TestCase):
    def test_whitespace_delimiter(self):
        old = pp.ParserElement.DEFAULT_WHITE_CHARS
        pp.ParserElement.set_default_whitespace_chars('')
        try:
            q = pp.QuotedString('\n;', multiline=True)
            self.assertEqual(q.parse_string('\n;hello;world\n;', parse_all=True).as_list(), ['hello;world'])
            for x in ('', ' ', '\n'):
                with self.assertRaises(ValueError): pp.QuotedString(x)
        finally:
            pp.ParserElement.set_default_whitespace_chars(old)

if __name__ == '__main__': unittest.main()
