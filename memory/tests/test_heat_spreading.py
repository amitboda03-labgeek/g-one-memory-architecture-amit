"""Pass test for the recorded heat-spreading kernel."""

from __future__ import annotations

import unittest

import numpy as np

from memory.kernels.heat_spreading import run_kernel
from memory.tools.recorder import READ, WRITE


class HeatSpreadingRecorderTest(unittest.TestCase):
    def test_counts_and_result(self) -> None:
        recorder, result, reference = run_kernel()

        # There are 60 boundary copies and 196 interior updates.
        self.assertEqual(recorder.count(READ), 60 + (14 * 14 * 5))
        self.assertEqual(recorder.count(WRITE), 16 * 16)
        self.assertEqual(recorder.bytes_moved(READ), 1040 * 4)
        self.assertEqual(recorder.bytes_moved(WRITE), 256 * 4)
        np.testing.assert_allclose(result, reference, rtol=0.0, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
