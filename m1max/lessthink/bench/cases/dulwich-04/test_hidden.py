import unittest
import tests.test_patch as test_patch

class Check(unittest.TestCase):
    def test_insertions_without_context(self):
        diff = (b'diff --git a/f b/f\nindex de98044..2d934a2 100644\n--- a/f\n+++ b/f\n'
                b'@@ -0,0 +1 @@\n+X\n@@ -2,0 +4 @@ b\n+Y\n@@ -3,0 +6 @@ c\n+Z\n')
        fixture = test_patch.ApplyPatchTests(methodName='test_simple_modification')
        self.assertEqual([b'X\n', b'a\n', b'b\n', b'Y\n', b'c\n', b'Z\n'],
                         fixture._apply_diff(diff, [b'a\n', b'b\n', b'c\n']))

if __name__ == '__main__': unittest.main()
