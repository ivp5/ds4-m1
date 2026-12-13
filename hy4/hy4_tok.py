"""Hy4 byte pair encoding and decoding."""
import re
import regex
_C = {}
_PIECES = {}   # 2026-11-25: piece -> ids for pieces of at most 64 characters, at most 4,096 of them (Astra's bounded cache; _bpe is pure given the one model's merges); hy4/tlp_tokcache_cpujob.py compares it with the uncached form
def _tables(M):
    if "v" not in _C:
        bs = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAC + 1)) + list(range(0xAE, 0xFF + 1)); cs = bs[:]; n = 0
        for b in range(256):
            if b not in bs: bs.append(b); cs.append(256 + n); n += 1
        _C["b2u"] = {b: chr(c) for b, c in zip(bs, cs)}; _C["u2b"] = {v: k for k, v in _C["b2u"].items()}
        _C["v"] = {t.decode("utf-8"): i for i, t in enumerate(M.vocab)}; _C["rank"] = {tuple(m.decode("utf-8").split(" ")): r for r, m in enumerate(M.meta["tokenizer.ggml.merges"])}
        tt = M.meta["tokenizer.ggml.token_type"]; sp = sorted((M.vocab[i].decode("utf-8") for i in range(len(M.vocab)) if int(tt[i]) in (3, 4)), key=len, reverse=True); _C["special"] = re.compile("|".join(re.escape(s) for s in sp))
        _C["splits"] = [regex.compile(r"\p{N}{1,3}"), regex.compile("[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+"),
                        regex.compile(r"""[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+""")]
    return _C
def _bpe(word, rank):
    w = list(word)
    while len(w) > 1:
        best = min(range(len(w) - 1), key=lambda i: rank.get((w[i], w[i + 1]), 1 << 60))
        if (w[best], w[best + 1]) not in rank: break
        a, b = w[best], w[best + 1]; out = []; i = 0
        while i < len(w):
            if i < len(w) - 1 and w[i] == a and w[i + 1] == b: out.append(a + b); i += 2
            else: out.append(w[i]); i += 1
        w = out
    return w
def encode(M, text):
    C = _tables(M); ids = []; pos = 0
    def isolate(pieces, rx):
        out = []
        for p in pieces:
            k = 0
            for m in rx.finditer(p):
                if m.start() > k: out.append(p[k:m.start()])
                if m.end() > m.start(): out.append(m.group(0))
                k = m.end()
            if k < len(p): out.append(p[k:])
        return out
    def plain(s):
        pieces = [s] if s else []
        for rx in C["splits"]: pieces = isolate(pieces, rx)
        for piece in pieces:
            got = _PIECES.get(piece) if len(piece) <= 64 else None
            if got is None:
                got = tuple(C["v"][tok] for tok in _bpe("".join(C["b2u"][b] for b in piece.encode("utf-8")), C["rank"]))
                if len(piece) <= 64 and len(_PIECES) < 4096: _PIECES[piece] = got
            ids.extend(got)
    for m in C["special"].finditer(text):
        plain(text[pos:m.start()]); ids.append(C["v"][m.group(0)]); pos = m.end()
    plain(text[pos:]); assert decode(M, ids) == text, "round trip failed"; return ids
def token_bytes(M, token):
    spelling = M.vocab[token]
    if int(M.meta["tokenizer.ggml.token_type"][token]) in (3, 4):
        return spelling
    byte_values = _tables(M)["u2b"]
    return bytes(byte_values[ch] for ch in spelling.decode("utf-8"))

def decode(M, ids):
    return b"".join(token_bytes(M, token) for token in ids).decode("utf-8", "replace")
