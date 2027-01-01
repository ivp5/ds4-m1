import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from convert import convert


class ConverterTests(unittest.TestCase):
    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as temp:
            source, target = Path(temp) / 'direction.npy', Path(temp) / 'direction.f32'
            x = np.zeros((1, 5120, 1), dtype=np.float64)
            x[0, 4, 0] = 1
            np.save(source, x)
            result = convert(source, target)
            self.assertEqual(target.stat().st_size, 20480)
            self.assertEqual(result, json.loads(Path(str(target) + '.json').read_text()))
            self.assertEqual(result['output_sha256'], hashlib.sha256(target.read_bytes()).hexdigest())
            self.assertEqual(np.frombuffer(target.read_bytes(), dtype='<f4')[4], 1)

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
                        convert(source, target)
                    self.assertFalse(target.exists())


if __name__ == '__main__':
    unittest.main()
