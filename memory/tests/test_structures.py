"""Tests for the first register-only and scratchpad structures."""

from __future__ import annotations

import unittest

from memory.kernels.matmul_16x16 import run_kernel
from memory.tools.structures import simulate_register_only, simulate_scratchpad


class StructureComparisonTest(unittest.TestCase):
    def test_register_only_sends_all_matrix_traffic_external(self) -> None:
        recorder, _, _ = run_kernel()
        result = simulate_register_only("matmul_16x16", recorder.records)

        self.assertEqual(result.status, "fits")
        self.assertEqual(result.external_bytes, 33792)
        self.assertEqual(result.external_requests, 8448)
        self.assertEqual(result.traffic_reduction_percent, 0.0)

    def test_scratchpad_reduces_matrix_external_traffic(self) -> None:
        recorder, _, _ = run_kernel()
        result = simulate_scratchpad(
            "matmul_16x16",
            recorder.records,
            scratchpad_bytes=4096,
        )

        self.assertEqual(result.status, "fits")
        self.assertEqual(result.trace_working_set_bytes, 3072)
        self.assertEqual(result.external_read_bytes, 2048)
        self.assertEqual(result.external_write_bytes, 1024)
        self.assertEqual(result.external_bytes, 3072)
        self.assertAlmostEqual(result.traffic_reduction_percent, 90.90909, places=4)

    def test_scratchpad_reports_when_working_set_does_not_fit(self) -> None:
        recorder, _, _ = run_kernel()
        result = simulate_scratchpad(
            "matmul_16x16",
            recorder.records,
            scratchpad_bytes=1024,
        )

        self.assertEqual(result.status, "does_not_fit")
        self.assertEqual(result.external_bytes, 33792)


if __name__ == "__main__":
    unittest.main()
