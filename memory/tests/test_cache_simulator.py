"""Tests for the per-core L1 cache model."""

from __future__ import annotations

import unittest

from memory.tools.cache_simulator import SetAssociativeCache, simulate_cache_trace
from memory.tools.recorder import AccessRecord, READ, WRITE


class CacheSimulatorTest(unittest.TestCase):
    def test_associativity_changes_conflicting_lines(self) -> None:
        direct = SetAssociativeCache(64, 32, 1)
        self.assertFalse(direct.access(0))
        self.assertFalse(direct.access(64))
        self.assertFalse(direct.access(0))

        two_way = SetAssociativeCache(64, 32, 2)
        self.assertFalse(two_way.access(0))
        self.assertFalse(two_way.access(64))
        self.assertTrue(two_way.access(0))

    def test_data_reuse_creates_a_hit(self) -> None:
        records = (
            AccessRecord(0, "test", 0, READ, 0, 4),
            AccessRecord(1, "test", 0, READ, 0, 4),
            AccessRecord(2, "test", 0, WRITE, 4, 4),
        )
        result = simulate_cache_trace(
            "test", records, core_count=1, l1i_bytes=64, l1d_bytes=64,
            line_bytes=32, associativity=1, instruction_footprint_bytes=32,
            external_latency_cycles=1, external_bytes_per_cycle=4,
        )
        self.assertEqual(result.data_misses, 1)
        self.assertEqual(result.data_hits, 2)
        self.assertEqual(result.external_read_bytes, 32 + 32)
        self.assertEqual(result.external_write_bytes, 4)
        self.assertGreater(result.instruction_hits, 0)

    def test_multiple_cores_share_external_memory(self) -> None:
        records = (AccessRecord(0, "test", 0, READ, 0, 4),)
        result = simulate_cache_trace(
            "test", records, core_count=2, l1i_bytes=64, l1d_bytes=64,
            line_bytes=32, associativity=1, instruction_footprint_bytes=32,
            external_latency_cycles=1, external_bytes_per_cycle=4,
        )
        self.assertEqual(result.data_misses, 2)
        self.assertGreater(result.external_wait_cycles, 0)
        self.assertGreater(result.system_completion_cycle, 0)


if __name__ == "__main__":
    unittest.main()
