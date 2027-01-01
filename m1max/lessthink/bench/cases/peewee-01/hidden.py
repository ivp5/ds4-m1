from peewee import Table
users = Table('users')
query = users.select(users.c.id).where().orwhere().having()
sql, params = query.sql()
assert sql == 'SELECT "t1"."id" FROM "users" AS "t1"', (sql, params)
assert params == [], params
query2 = users.select(users.c.id).where(users.c.id == 3).where()
sql2, params2 = query2.sql()
assert 'WHERE' in sql2 and params2 == [3], (sql2, params2)
