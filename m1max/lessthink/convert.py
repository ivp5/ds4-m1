#!/usr/bin/env -S uv run
# /// script
# dependencies = ["numpy>=1.26,<3"]
# ///
"""Convert the pinned LessThink direction to checked little-endian FP32."""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

import numpy as np

REVISION = '5880ba2b797d0eaaab09cfc9a1cb44fb165b55ef'
REPO = 'https://huggingface.co/CBNCBN/DeepSeek-V4.1-Flash-1214-oQ2.5h-lessthink-lora'
SOURCE_SHA = '7c1eda9c3ec432778ca471be690b036a769a768778899c52da3fa46a75227473'


def convert(source: Path, output: Path):
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    data = np.load(source, allow_pickle=False)
    if not isinstance(data, np.ndarray) or data.dtype.kind != 'f':
        raise ValueError('direction must be a real floating array')
    if data.size != 5120 or data.squeeze().shape != (5120,):
        raise ValueError('direction must have width 5120 with only singleton axes')
    if not np.isfinite(data).all():
        raise ValueError('direction contains nonfinite values')
    original_norm = float(np.linalg.norm(data.astype(np.float64).reshape(-1)))
    if not np.isfinite(original_norm) or original_norm == 0:
        raise ValueError('direction has invalid norm')
    vector = np.asarray(data.reshape(-1), dtype='<f4')
    output_norm = float(np.linalg.norm(vector.astype(np.float64)))
    if not np.isfinite(output_norm) or abs(output_norm - 1) >= 1e-4:
        raise ValueError('direction is not a unit vector after FP32 conversion')
    raw = vector.tobytes(order='C')
    metadata = {'source_url': REPO, 'source_revision': REVISION,
                'source_sha256': digest, 'output_sha256': hashlib.sha256(raw).hexdigest(),
                'shape': [5120], 'original_shape': list(data.shape),
                'original_norm': original_norm, 'output_norm': output_norm,
                'converter_version': 1, 'dtype': 'float32-le'}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(raw)
    Path(str(output) + '.json').write_text(json.dumps(metadata, indent=2, sort_keys=True) + '\n')
    return metadata


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, help='local direction_r.npy')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.input:
        metadata = convert(a.input, a.output)
    else:
        import tempfile
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / 'direction_r.npy'
            with urllib.request.urlopen(f'{REPO}/resolve/{REVISION}/direction_r.npy', timeout=60) as response:
                source.write_bytes(response.read())
            if hashlib.sha256(source.read_bytes()).hexdigest() != SOURCE_SHA:
                raise ValueError('pinned source checksum mismatch')
            metadata = convert(source, a.output)
    print(json.dumps(metadata, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
