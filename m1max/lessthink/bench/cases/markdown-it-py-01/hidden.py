from markdown_it import MarkdownIt
class R:
    def __call__(self, renderer, tokens, index, options, env):
        return '<em class="object">'
m=MarkdownIt()
m.add_render_rule('em_open', R())
assert m.render('*a*') == '<p><em class="object">a</em></p>\n'
