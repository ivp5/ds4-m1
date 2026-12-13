"""GGUF metadata reader for the pinned Hy4 model."""
import os, struct
import numpy as np
GT = {0: "F32", 1: "F16", 8: "Q8_0", 12: "Q4_K", 16: "IQ2_XXS", 30: "BF16", 43: "F8_E4M3", 26: "I32"}
def gguf_header(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        return (fd, *_parse_header(os.pread(fd, 8 << 20, 0)))
    except BaseException:
        os.close(fd)
        raise

def _parse_header(b):
    o = [4]
    if len(b) < 4:
        raise struct.error("incomplete GGUF magic")
    if b[:4] != b"GGUF":
        raise ValueError("invalid GGUF magic")
    def rd(fmt):
        v = struct.unpack_from("<" + fmt, b, o[0]); o[0] += struct.calcsize("<" + fmt); return v[0]
    def rstr():
        n = rd("Q"); s = b[o[0]:o[0] + n]; o[0] += n; return s
    T = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
    def rval(t):
        if t == 8: return rstr()
        if t == 9:
            et = rd("I"); n = rd("Q")
            if et in T and et != 7:
                a = np.frombuffer(b, dtype="<" + {"B": "u1", "b": "i1", "H": "u2", "h": "i2", "I": "u4", "i": "i4", "f": "f4", "Q": "u8", "q": "i8", "d": "f8"}[T[et]], count=n, offset=o[0]); o[0] += a.nbytes; return a
            return [rval(et) for _ in range(n)]
        return rd(T[t])
    rd("I"); nt = rd("Q"); nk = rd("Q"); meta = {}
    for _ in range(nk):
        k = rstr().decode(); t = rd("I"); meta[k] = rval(t)
    tens = {}
    for _ in range(nt):
        name = rstr().decode(); nd = rd("I"); dims = [rd("Q") for _ in range(nd)]; ty = rd("I"); off = rd("Q"); tens[name] = (GT.get(ty, f"type{ty}"), tuple(dims), off)
    al = int(meta.get("general.alignment", 32)); data0 = (o[0] + al - 1) // al * al
    return meta, tens, data0
