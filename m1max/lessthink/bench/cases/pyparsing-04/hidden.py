from pyparsing import Word, alphas, ZeroOrMore
word = Word(alphas)
for repetition in (word[0,1], word[...,1], word * (0,1)):
    named = repetition('value')
    assert named.parse_string('alpha', parse_all=True)['value'] == 'alpha'
    assert 'value' not in named.parse_string('', parse_all=True)
assert ZeroOrMore(word, max=1)('value').parse_string('alpha')['value'].as_list() == ['alpha']
