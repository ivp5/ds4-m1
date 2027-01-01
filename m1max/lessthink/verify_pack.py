"""Verify the local 1214 pack read-only, then write a receipt for preflight."""
import argparse
import hashlib
import json
from pathlib import Path

def verify(pack, manifest):
    root = pack.resolve(strict=True)
    data = manifest.read_bytes()
    files = {}
    for line in data.decode().splitlines():
        digest, size, name = line.split(maxsplit=2)
        path = root / name
        if not path.resolve(strict=True).is_relative_to(root) or name in files:
            raise ValueError(f'invalid manifest entry {name}')
        st = path.stat()
        if st.st_size != int(size):
            raise ValueError(f'wrong size for {name}')
        sha = hashlib.sha256()
        with path.open('rb') as src:
            while buf := src.read(8 << 20):
                sha.update(buf)
        end = path.stat()
        if (st.st_mtime_ns, st.st_ino, st.st_size) != (end.st_mtime_ns, end.st_ino, end.st_size) or sha.hexdigest() != digest:
            raise ValueError(f'changed or corrupt file {name}')
        files[name] = dict(sha256=digest, size=st.st_size, mtime_ns=st.st_mtime_ns, ino=st.st_ino)
        print(f'OK {name}', flush=True)
    return dict(pack=str(root), manifest_sha256=hashlib.sha256(data).hexdigest(), files=files)

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('pack', type=Path)
    p.add_argument('receipt', type=Path)
    args = p.parse_args()
    receipt = verify(args.pack, Path(__file__).resolve().parents[1] / 'MANIFEST')
    args.receipt.write_text(json.dumps(receipt, indent=2) + '\n')
    print(receipt['manifest_sha256'], len(receipt['files']), 'files verified')
