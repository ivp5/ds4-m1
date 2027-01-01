import unittest
import tests.test_bitmap as bm

class Check(unittest.TestCase):
    def test_missing_bitmap(self):
        fixture = bm.PackEnsureBitmapTests(methodName="test_ensure_bitmap_creates_bitmap")
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.assertIsNone(fixture.pack.bitmap)

if __name__ == "__main__": unittest.main()
