"""Naive 16x16 matrix multiplication with recorded memory accesses."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from memory.tools.recorder import MemoryRecorder, RecordedArray


SIZE = 16
ELEMENT_BYTES = 4
TASK = "matmul_16x16"


def make_inputs() -> tuple[np.ndarray, np.ndarray]:
    """Create deterministic integer inputs with exact NumPy comparison."""

    a = (np.arange(SIZE * SIZE, dtype=np.int32).reshape(SIZE, SIZE) % 7) - 3
    b = (
        (3 * np.arange(SIZE * SIZE, dtype=np.int32).reshape(SIZE, SIZE) + 1) % 5
    ) - 2
    return a, b


def run_kernel() -> tuple[MemoryRecorder, np.ndarray, np.ndarray]:
    """Run naive C[i,j] += A[i,k] * B[k,j] and return records and results."""

    a_input, b_input = make_inputs()
    recorder = MemoryRecorder()
    a = RecordedArray(
        recorder,
        data=a_input,
        base_address=0x0000,
        task=TASK,
    )
    b = RecordedArray(
        recorder,
        data=b_input,
        base_address=0x1000,
        task=TASK,
    )
    c = RecordedArray(
        recorder,
        data=np.zeros((SIZE, SIZE), dtype=np.int32),
        base_address=0x2000,
        task=TASK,
    )

    step = 0
    for i in range(SIZE):
        for j in range(SIZE):
            accumulator = 0
            for k in range(SIZE):
                accumulator += a.read((i, k), step=step) * b.read(
                    (k, j), step=step
                )
                step += 1
            c.write((i, j), accumulator, step=step)
            step += 1

    reference = a_input @ b_input
    return recorder, c.to_numpy(), reference


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run and record the Phase 2.1 16x16 matrix multiply."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("memory/results/matmul_16x16.csv"),
        help="Where to write the memory record CSV.",
    )
    args = parser.parse_args()

    recorder, result, reference = run_kernel()
    np.testing.assert_array_equal(result, reference)
    output_path = recorder.write_csv(args.csv)

    print("Phase 2.1 pass: calculated")
    print(f"CSV: {output_path}")
    print(f"Summary: {recorder.summary()}")
    print("Numerical result: matches NumPy reference")


if __name__ == "__main__":
    main()
