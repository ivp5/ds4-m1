from markdown_it import MarkdownIt, presets
config=presets.commonmark.make()
config['components']['inline']['rules']=[]
m=MarkdownIt(config)
assert m.renderInline('**bold** [link](https://example.com)') == '**bold** [link](https://example.com)'
