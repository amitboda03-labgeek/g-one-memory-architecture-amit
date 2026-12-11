"""Pass test for the 32-point Fourier transform."""

from __future__ import annotations

import unittest

import numpy as np

from memory.kernels.fourier_32_point import run_kernel
from memory.tools.recorder import READ, WRITE


class Fourier32PointTest(unittest.TestCase):
    def test_counts_and_result(self) -> None:
        recorder, result, reference = run_kernel()

        # Each of 32 outputs reads 32 input values and 32 twiddle values.
        self.assertEqual(recorder.count(READ), 32 * 32 * 2)
        self.assertEqual(recorder.count(WRITE), 32)
        self.assertEqual(recorder.bytes_moved(READ), 2048 * 8)
        self.assertEqual(recorder.bytes_moved(WRITE), 32 * 8)
        np.testing.assert_allclose(result, reference, rtol=1e-5, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
