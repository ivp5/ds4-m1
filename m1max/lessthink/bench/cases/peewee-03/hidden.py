from peewee import Model, SqliteDatabase, TextField, ForeignKeyField

db = SqliteDatabase(':memory:')
class Node(Model):
    name = TextField()
    parent = ForeignKeyField('self', null=True, backref='children')
    class Meta:
        database = db

db.create_tables([Node])
root = Node.create(name='root')
for i in (1, 2):
    child = Node.create(name=f'c{i}', parent=root)
    Node.create(name=f'g{i}', parent=child)
RA, CA, GA = Node.alias(), Node.alias(), Node.alias()
children = CA.select().order_by(CA.name)
grandchildren = GA.select().where(GA.name != 'g2')
roots = RA.select().where(RA.parent.is_null()).prefetch(children, grandchildren)
assert [(r.name, [(c.name, [g.name for g in c.children]) for c in r.children]) for r in roots] == [('root', [('c1', ['g1']), ('c2', [])])]
