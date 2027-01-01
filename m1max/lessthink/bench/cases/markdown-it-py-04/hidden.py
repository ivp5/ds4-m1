from markdown_it.cli import parse
from tempfile import NamedTemporaryFile
from contextlib import redirect_stdout
from io import StringIO
with NamedTemporaryFile(suffix='.md') as f:
    f.write('\ufeff# title\n\nkeep\ufeffthis'.encode('utf-8'));f.flush()
    out=StringIO()
    with redirect_stdout(out): assert parse.main([f.name])==0
    assert out.getvalue() == '<h1>title</h1>\n<p>keep\ufeffthis</p>\n'
