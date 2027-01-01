import unittest, sqlglot
class Check(unittest.TestCase):
 def test_substr(self):
  self.assertEqual(sqlglot.transpile("SELECT SUBSTRING(name, 2, 3)",read="postgres",write="presto")[0],"SELECT SUBSTR(name, 2, 3)")
  self.assertEqual(sqlglot.transpile("SELECT SUBSTRING(name, 2)",read="postgres",write="presto")[0],"SELECT SUBSTR(name, 2)")
if __name__=="__main__": unittest.main()
