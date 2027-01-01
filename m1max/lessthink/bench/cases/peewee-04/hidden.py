from peewee import Model, SqliteDatabase, CharField, IntegerField

db = SqliteDatabase(':memory:')
class Base(Model):
    name = CharField()
    value = IntegerField()
    class Meta:
        database = db
Base.add_index(Base.name, Base.value.desc())
class Child(Base):
    pass
Base.create_table()
Child.create_table()
rows = db.execute_sql("select name, tbl_name from sqlite_master where type='index' order by name").fetchall()
assert ('base_name_value', 'base') in rows, rows
assert ('child_name_value', 'child') in rows, rows
