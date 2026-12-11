"""Pass test for the recorded Runge-Kutta spring calculation."""

from __future__ import annotations

import unittest

import numpy as np

from memory.kernels.runge_kutta_spring import run_kernel
from memory.tools.recorder import READ, WRITE


class RungeKuttaSpringTest(unittest.TestCase):
    def test_counts_and_result(self) -> None:
        recorder, result, reference = run_kernel()

        # State and parameters: 5 reads. Scratch stages: 6 intermediate
        # reads and 8 final-combination reads.
        self.assertEqual(recorder.count(READ), 19)
        self.assertEqual(recorder.count(WRITE), 10)
        self.assertEqual(recorder.bytes_moved(READ), 19 * 4)
        self.assertEqual(recorder.bytes_moved(WRITE), 10 * 4)
        np.testing.assert_allclose(result, reference, rtol=1e-4, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
