from markdown_it import MarkdownIt
m=MarkdownIt(); original=m.get_active_rules()
try:
    with m.reset_rules():
        m.disable(['text_join','heading','emphasis'])
        raise RuntimeError('conversion failed')
except RuntimeError: pass
assert m.get_active_rules()==original
assert m.render('# *Title*') == '<h1><em>Title</em></h1>\n'
