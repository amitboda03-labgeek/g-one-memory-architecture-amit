"""Tests for the shared-external-memory Version 1 model."""

from __future__ import annotations

import unittest

from memory.tools.recorder import AccessRecord, READ, WRITE
from memory.tools.shared_memory_simulator import simulate_shared_memory


class SharedMemorySimulatorTest(unittest.TestCase):
    def test_cores_share_one_external_memory(self) -> None:
        records = (
            AccessRecord(0, "test", 0, READ, 0, 4),
            AccessRecord(1, "test", 0, WRITE, 4, 4),
        )
        result = simulate_shared_memory(
            "test",
            records,
            core_count=2,
            scratchpad_bytes=1024,
            bank_count=4,
            bank_word_bytes=4,
            local_latency_cycles=1,
            external_latency_cycles=1,
            external_bytes_per_cycle=4,
        )
        self.assertEqual(result.status, "fits")
        self.assertEqual(result.requests, 4)
        self.assertEqual(result.preload_requests, 2)
        self.assertEqual(result.drain_requests, 2)
        self.assertEqual(result.external_bytes, 16)
        self.assertGreater(result.external_wait_cycles, 0)
        self.assertGreater(result.system_completion_cycle, 0)

    def test_private_banks_allow_different_banks_in_parallel(self) -> None:
        records = (
            AccessRecord(0, "test", 0, READ, 0, 4),
            AccessRecord(0, "test", 0, READ, 4, 4),
        )
        result = simulate_shared_memory(
            "test",
            records,
            core_count=2,
            scratchpad_bytes=1024,
            bank_count=4,
            bank_word_bytes=4,
        )
        self.assertEqual(result.local_collision_pairs, 0)
        self.assertEqual(result.local_wait_cycles, 0)

    def test_scratchpad_capacity_is_checked_per_core(self) -> None:
        records = (
            AccessRecord(0, "test", 0, READ, 0, 4),
            AccessRecord(0, "test", 0, READ, 1024, 4),
        )
        result = simulate_shared_memory(
            "test",
            records,
            core_count=8,
            scratchpad_bytes=4,
        )
        self.assertEqual(result.status, "does_not_fit")
        self.assertEqual(result.system_completion_cycle, -1)


if __name__ == "__main__":
    unittest.main()
