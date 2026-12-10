"""Pass test for the two-object contact kernel."""

from __future__ import annotations

import unittest

import numpy as np

from memory.kernels.two_objects_touching import run_kernel
from memory.tools.recorder import READ, WRITE


class TwoObjectsTouchingTest(unittest.TestCase):
    def test_counts_and_contact_result(self) -> None:
        recorder, result, reference = run_kernel()

        self.assertEqual(recorder.count(READ), 6)
        self.assertEqual(recorder.count(WRITE), 1)
        self.assertEqual(recorder.bytes_moved(READ), 6 * 4)
        self.assertEqual(recorder.bytes_moved(WRITE), 4)
        self.assertEqual(int(result[0]), 1)
        np.testing.assert_array_equal(result, reference)


if __name__ == "__main__":
    unittest.main()
