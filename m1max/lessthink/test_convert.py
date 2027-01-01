import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import numpy as np
import convert as converter


class ConverterTests(unittest.TestCase):
    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as temp:
            source, target = Path(temp) / 'direction.npy', Path(temp) / 'direction.f32'
            x = np.zeros((1, 5120, 1), dtype=np.float64)
            x[0, 4, 0] = 1
            np.save(source, x)
            result = converter.convert(source, target)
            self.assertEqual(target.stat().st_size, 20480)
            self.assertEqual(result, json.loads(Path(str(target) + '.json').read_text()))
            self.assertEqual(result['output_sha256'], hashlib.sha256(target.read_bytes()).hexdigest())
            self.assertEqual(result['source_sha256'], hashlib.sha256(source.read_bytes()).hexdigest())
            self.assertEqual(result['source_kind'], 'local')
            self.assertIsNone(result['source_url'])
            self.assertIsNone(result['source_revision'])
            self.assertNotIn(str(source), json.dumps(result))
            self.assertEqual(np.frombuffer(target.read_bytes(), dtype='<f4')[4], 1)

    def test_pinned_local_and_download_match(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / 'direction.npy'
            local = Path(temp) / 'local.f32'
            online = Path(temp) / 'online.f32'
            x = np.zeros(5120, dtype=np.float32)
            x[4] = 1
            np.save(source, x)
            data = source.read_bytes()
            source_hash = hashlib.sha256(data).hexdigest()
            with patch.object(converter, 'SOURCE_SHA', source_hash):
                local_meta = converter.convert(source, local)
                with patch.object(converter.urllib.request, 'urlopen', return_value=io.BytesIO(data)) as urlopen, \
                     patch.object(sys, 'argv', ['convert.py', '--output', str(online)]), \
                     redirect_stdout(io.StringIO()):
                    converter.main()
                urlopen.assert_called_once_with(
                    f'{converter.REPO}/resolve/{converter.REVISION}/direction_r.npy', timeout=60)
            self.assertEqual(local.read_bytes(), online.read_bytes())
            self.assertEqual(Path(str(local) + '.json').read_bytes(), Path(str(online) + '.json').read_bytes())
            expected = {'source_url': converter.REPO, 'source_revision': converter.REVISION,
                        'source_sha256': source_hash, 'output_sha256': hashlib.sha256(local.read_bytes()).hexdigest(),
                        'shape': [5120], 'original_shape': [5120], 'original_norm': 1.0,
                        'output_norm': 1.0, 'converter_version': 1, 'dtype': 'float32-le'}
            self.assertEqual(local_meta, expected)
            self.assertEqual(Path(str(local) + '.json').read_text(),
                             json.dumps(expected, indent=2, sort_keys=True) + '\n')

    def test_download_rejects_unpinned_source(self):
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp) / 'direction.f32'
            with patch.object(converter.urllib.request, 'urlopen', return_value=io.BytesIO(b'bad download')), \
                 patch.object(sys, 'argv', ['convert.py', '--output', str(target)]):
                with self.assertRaisesRegex(ValueError, 'pinned source checksum mismatch'):
                    converter.main()
            self.assertFalse(target.exists())

    def test_invalid(self):
        with tempfile.TemporaryDirectory() as temp:
            source, target = Path(temp) / 'direction.npy', Path(temp) / 'direction.f32'
            cases = [np.zeros(5120), np.ones(5120), np.ones((80, 64)),
                     np.ones(5120, dtype=np.int32), np.full(5120, np.nan),
                     np.full(5120, np.inf), np.ones(5120, dtype=complex),
                     np.array([object()])]
            for data in cases:
                with self.subTest(shape=data.shape, dtype=data.dtype):
                    np.save(source, data)
                    with self.assertRaises(ValueError):
                        converter.convert(source, target)
                    self.assertFalse(target.exists())


if __name__ == '__main__':
    unittest.main()
