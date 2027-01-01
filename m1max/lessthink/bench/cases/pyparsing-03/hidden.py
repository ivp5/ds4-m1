from pyparsing import QuotedString
q = QuotedString('"', esc_char='\\')
for src, expected in [(r'"\101"', 'A'), (r'"\x41"', 'A'), (r'"\u0041"', 'A'), (r'"\043"', '#'), (r'"\0"', '\0')]:
    got = q.parse_string(src, parse_all=True)[0]
    assert got == expected, (src, got, expected)
