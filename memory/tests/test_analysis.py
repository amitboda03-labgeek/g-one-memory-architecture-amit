"""Tests for the memory trace analysis calculations."""

from __future__ import annotations

import unittest

from memory.tools.analyze import analyze_trace
from memory.tools.recorder import AccessRecord, READ, WRITE


class MemoryAnalysisTest(unittest.TestCase):
    def test_traffic_working_set_bandwidth_and_banks(self) -> None:
        records = (
            AccessRecord(0, "test", 0, READ, 0, 4),
            AccessRecord(0, "test", 0, READ, 32, 4),
            AccessRecord(1, "test", 0, WRITE, 64, 4),
        )

        analysis = analyze_trace(
            "test",
            records,
            steps_per_second=100.0,
            bank_counts=(8, 16),
            bank_granularity_bytes=4,
        )

        self.assertEqual(analysis.accesses, 3)
        self.assertEqual(analysis.reads, 2)
        self.assertEqual(analysis.writes, 1)
        self.assertEqual(analysis.total_bytes, 12)
        self.assertEqual(analysis.logical_steps, 2)
        self.assertEqual(analysis.bytes_per_step, 6.0)
        self.assertEqual(analysis.working_set_bytes, 12)
        self.assertEqual(analysis.required_bandwidth_bytes_per_second, 600.0)

        eight_banks, sixteen_banks = analysis.banks
        self.assertEqual(eight_banks.collision_pairs, 1)
        self.assertEqual(eight_banks.estimated_stall_cycles, 1)
        self.assertEqual(sixteen_banks.collision_pairs, 0)
        self.assertEqual(sixteen_banks.estimated_stall_cycles, 0)


if __name__ == "__main__":
    unittest.main()
