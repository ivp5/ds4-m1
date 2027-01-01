import unittest
import sqlglot

class Check(unittest.TestCase):
    def test_show_schema(self):
        for sql, full in [('SHOW TABLES IN inventory', False), ('SHOW FULL TABLES IN inventory', True)]:
            node = sqlglot.parse_one(sql, read='mysql')
            self.assertEqual(node.text('db'), 'inventory')
            self.assertEqual(bool(node.args.get('full')), full)
            self.assertEqual(node.sql(dialect='mysql'), sql.replace(' IN ', ' FROM '))
    def test_show_binlog(self):
        node = sqlglot.parse_one("SHOW BINLOG EVENTS IN 'x'", read='mysql')
        self.assertIn("'x'", node.sql(dialect='mysql'))

if __name__ == '__main__': unittest.main()
