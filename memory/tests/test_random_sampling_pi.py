"""Pass test for random sampling for pi."""

from __future__ import annotations

import unittest

import numpy as np

from memory.kernels.random_sampling_pi import run_kernel
from memory.tools.recorder import READ, WRITE


class RandomSamplingPiTest(unittest.TestCase):
    def test_counts_and_result(self) -> None:
        recorder, estimate, reference = run_kernel()

        # Every sample contributes one x read and one y read.
        self.assertEqual(recorder.count(READ), 1024 * 2)
        self.assertEqual(recorder.count(WRITE), 1)
        self.assertEqual(recorder.bytes_moved(READ), 2048 * 4)
        self.assertEqual(recorder.bytes_moved(WRITE), 4)
        self.assertEqual(recorder.records[-1].address, 0xE000)
        np.testing.assert_array_equal(estimate, reference)


if __name__ == "__main__":
    unittest.main()
