import unittest
import pyparsing as pp

class Check(unittest.TestCase):
    def test_copied_word_reports_own_name(self):
        original = pp.Word(pp.alphas).set_name('old')
        copy = original.copy().set_name('new name')
        with self.assertRaises(pp.ParseException) as e:
            copy.parse_string('123', parse_all=True)
        self.assertIn('Expected new name', str(e.exception))
        with self.assertRaises(pp.ParseException) as e:
            original.parse_string('123', parse_all=True)
        self.assertIn('Expected old', str(e.exception))

if __name__ == '__main__': unittest.main()
