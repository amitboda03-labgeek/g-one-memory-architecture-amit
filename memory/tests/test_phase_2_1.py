"""Pass test for the Phase 2.1 memory recorder."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from memory.kernels.matmul_16x16 import run_kernel
from memory.tools.recorder import CSV_FIELDS, READ, WRITE, records_from_csv


class Phase21RecorderTest(unittest.TestCase):
    def test_matmul_counts_and_result(self) -> None:
        recorder, result, reference = run_kernel()

        self.assertEqual(recorder.count(READ), 8192)
        self.assertEqual(recorder.count(WRITE), 256)
        self.assertEqual(recorder.bytes_moved(READ), 8192 * 4)
        self.assertEqual(recorder.bytes_moved(WRITE), 256 * 4)
        np.testing.assert_array_equal(result, reference)

    def test_csv_format_round_trip(self) -> None:
        recorder, _, _ = run_kernel()

        with tempfile.TemporaryDirectory() as temporary_directory:
            csv_path = Path(temporary_directory) / "matmul.csv"
            recorder.write_csv(csv_path)

            with csv_path.open(newline="", encoding="utf-8") as input_file:
                reader = csv.reader(input_file)
                self.assertEqual(tuple(next(reader)), CSV_FIELDS)

            loaded_records = tuple(records_from_csv(csv_path))
            self.assertEqual(len(loaded_records), 8448)
            self.assertEqual(loaded_records[0].operation, READ)
            self.assertEqual(loaded_records[-1].operation, WRITE)


if __name__ == "__main__":
    unittest.main()
