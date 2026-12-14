"""Tests for bank-count and core-count sweeps."""

from __future__ import annotations

import unittest

from memory.tools.recorder import AccessRecord, READ
from memory.tools.sweep import _sweep_rows, replicate_trace


class SweepTest(unittest.TestCase):
    def test_trace_is_replicated_for_each_core(self) -> None:
        records = (AccessRecord(0, "test", 0, READ, 0, 4),)
        replicated = replicate_trace(records, 3)

        self.assertEqual(len(replicated), 3)
        self.assertEqual([record.core for record in replicated], [0, 1, 2])

    def test_sweep_marks_one_best_bank_count_per_core_count(self) -> None:
        records = (
            AccessRecord(0, "test", 0, READ, 0, 4),
            AccessRecord(0, "test", 0, READ, 4, 4),
        )
        rows = _sweep_rows(
            "test",
            records,
            core_counts=(1, 2),
            bank_counts=(1, 4),
            scratchpad_bytes=1024,
            bank_word_bytes=4,
            request_latency_cycles=1,
        )

        self.assertEqual(len(rows), 4)
        self.assertEqual(
            sum(row["best_for_core_count"] for row in rows),
            2,
        )
        best_rows = [row for row in rows if row["best_for_core_count"]]
        self.assertTrue(all(row["bank_count"] == 4 for row in best_rows))


if __name__ == "__main__":
    unittest.main()
