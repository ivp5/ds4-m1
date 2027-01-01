import unittest, sqlglot
class Check(unittest.TestCase):
 def test_cast(self):
  q="SELECT CAST(payload AS JSON)"
  self.assertEqual(sqlglot.transpile(q,read="duckdb",write="snowflake")[0],"SELECT CAST(payload AS VARIANT)")
  self.assertEqual(sqlglot.transpile(q,read="duckdb",write="duckdb")[0],q)
if __name__=="__main__": unittest.main()
