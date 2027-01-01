import unittest, sqlglot
class Check(unittest.TestCase):
 def test_roundtrip(self):
  q="SELECT TRIM(ARRAY_TO_STRING(ARRAY(SELECT val FROM UNNEST(ARRAY['a', 'b']) WITH ORDINALITY AS u(val, rn)), ' '))"
  self.assertEqual(sqlglot.transpile(q,read="postgres",write="postgres")[0],q)
if __name__=="__main__": unittest.main()
