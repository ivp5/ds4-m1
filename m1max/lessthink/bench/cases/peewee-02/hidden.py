from peewee import SqliteDatabase
from playhouse.migrate import SqliteMigrator, migrate
db = SqliteDatabase(':memory:')
db.execute_sql('create table dnn (id integer primary key, x text not null check (x is not null or id > 0))')
migrate(SqliteMigrator(db).drop_not_null('dnn', 'x', legacy=True))
db.execute_sql('insert into dnn (x) values (null)')
assert db.execute_sql('select x from dnn').fetchall() == [(None,)]
