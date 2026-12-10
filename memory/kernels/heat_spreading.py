"""One recorded 16x16 heat-spreading grid update."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from memory.tools.recorder import MemoryRecorder, RecordedArray


GRID_SIZE = 16
ELEMENT_BYTES = 4
TASK = "heat_spreading"
CURRENT_BASE_ADDRESS = 0x4000
NEXT_BASE_ADDRESS = 0x5000


def make_grid() -> np.ndarray:
    """Create a deterministic grid with one hot cell in the centre."""

    grid = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
    grid[GRID_SIZE // 2, GRID_SIZE // 2] = np.float32(100.0)
    return grid


def _is_boundary(row: int, column: int) -> bool:
    return (
        row == 0
        or row == GRID_SIZE - 1
        or column == 0
        or column == GRID_SIZE - 1
    )


def run_kernel() -> tuple[MemoryRecorder, np.ndarray, np.ndarray]:
    """Run one double-buffered five-point heat update.

    Boundary cells keep their old values. They are copied to the next buffer
    through the recorder so that every output cell is written by the kernel.
    Each interior cell reads its centre and four neighbours, averages them,
    and writes the result to the separate next buffer.
    """

    input_grid = make_grid()
    recorder = MemoryRecorder()
    current = RecordedArray(
        recorder,
        data=input_grid,
        base_address=CURRENT_BASE_ADDRESS,
        task=TASK,
    )
    next_grid = RecordedArray(
        recorder,
        data=np.zeros_like(input_grid),
        base_address=NEXT_BASE_ADDRESS,
        task=TASK,
    )

    step = 0

    # Preserve fixed boundary values in the next buffer.
    for row in range(GRID_SIZE):
        for column in range(GRID_SIZE):
            if not _is_boundary(row, column):
                continue
            value = current.read((row, column), step=step)
            step += 1
            next_grid.write((row, column), value, step=step)
            step += 1

    # Five-point stencil: centre, north, south, west and east.
    for row in range(1, GRID_SIZE - 1):
        for column in range(1, GRID_SIZE - 1):
            centre = current.read((row, column), step=step)
            north = current.read((row - 1, column), step=step)
            south = current.read((row + 1, column), step=step)
            west = current.read((row, column - 1), step=step)
            east = current.read((row, column + 1), step=step)
            step += 1

            updated_value = np.float32(
                (centre + north + south + west + east) / 5.0
            )
            next_grid.write((row, column), updated_value, step=step)
            step += 1

    reference = input_grid.copy()
    reference[1:-1, 1:-1] = (
        input_grid[1:-1, 1:-1]
        + input_grid[:-2, 1:-1]
        + input_grid[2:, 1:-1]
        + input_grid[1:-1, :-2]
        + input_grid[1:-1, 2:]
    ) / np.float32(5.0)

    return recorder, next_grid.to_numpy(), reference


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run and record one Phase 2 heat-spreading update."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("memory/results/heat_spreading.csv"),
        help="Where to write the memory record CSV.",
    )
    args = parser.parse_args()

    recorder, result, reference = run_kernel()
    np.testing.assert_allclose(result, reference, rtol=0.0, atol=1e-6)
    output_path = recorder.write_csv(args.csv)

    print("Heat spreading pass: calculated")
    print(f"CSV: {output_path}")
    print(f"Summary: {recorder.summary()}")
    print("Numerical result: matches NumPy reference")


if __name__ == "__main__":
    main()
