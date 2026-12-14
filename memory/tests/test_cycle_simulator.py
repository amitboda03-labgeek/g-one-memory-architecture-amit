"""Tests for the cycle-level per-core scratchpad model."""

from __future__ import annotations

import unittest

from memory.tools.cycle_simulator import simulate_cycle_trace
from memory.tools.recorder import AccessRecord, READ


class CycleSimulatorTest(unittest.TestCase):
    def test_same_bank_requests_are_serialized(self) -> None:
        records = (
            AccessRecord(0, "test", 0, READ, 0, 4),
            AccessRecord(0, "test", 0, READ, 16, 4),
        )

        result = simulate_cycle_trace(
            "test",
            records,
            scratchpad_bytes=1024,
            bank_count=4,
            bank_word_bytes=4,
        )

        self.assertEqual(result.status, "fits")
        self.assertEqual(result.conflict_steps, 1)
        self.assertEqual(result.collision_pairs, 1)
        self.assertEqual(result.total_wait_cycles, 1)
        self.assertEqual(result.stalled_requests, 1)
        self.assertEqual(result.completion_cycle, 2)

    def test_different_banks_run_in_parallel(self) -> None:
        records = (
            AccessRecord(0, "test", 0, READ, 0, 4),
            AccessRecord(0, "test", 0, READ, 4, 4),
        )

        result = simulate_cycle_trace(
            "test",
            records,
            scratchpad_bytes=1024,
            bank_count=4,
            bank_word_bytes=4,
        )

        self.assertEqual(result.conflict_steps, 0)
        self.assertEqual(result.total_wait_cycles, 0)
        self.assertEqual(result.completion_cycle, 1)

    def test_working_set_must_fit_per_core(self) -> None:
        records = (
            AccessRecord(0, "test", 0, READ, 0, 4),
            AccessRecord(0, "test", 0, READ, 1024, 4),
        )

        result = simulate_cycle_trace(
            "test",
            records,
            scratchpad_bytes=4,
            bank_count=4,
            bank_word_bytes=4,
        )

        self.assertEqual(result.status, "does_not_fit")
        self.assertEqual(result.completion_cycle, -1)


if __name__ == "__main__":
    unittest.main()
