import hashlib
import struct
import unittest
from io import BytesIO
from dulwich.midx import MultiPackIndex, write_midx
from dulwich.objects import RawObjectID

class Check(unittest.TestCase):
    def test_three_gib_offset(self):
        sha = RawObjectID(b'\x02' * 20)
        stream = BytesIO()
        write_midx(stream, [('pack-large.idx', [(sha, 0, 0)])])
        data = stream.getvalue()
        body = data[:-24] + struct.pack('>L', 3 * 2**30)
        index = MultiPackIndex('test.midx', contents=body + hashlib.sha1(body).digest())
        self.addCleanup(index.close)
        self.assertEqual(('pack-large.idx', 3 * 2**30), index.object_offset(sha))

if __name__ == '__main__': unittest.main()
