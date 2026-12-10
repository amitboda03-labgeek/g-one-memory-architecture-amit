"""Recorded contact check for two circular objects."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from memory.tools.recorder import MemoryRecorder, RecordedArray


TASK = "two_objects_touching"
OBJECTS_BASE_ADDRESS = 0x6000
CONTACT_BASE_ADDRESS = 0x7000


def make_objects() -> np.ndarray:
    """Return two objects stored as x, y and radius float32 values."""

    return np.array(
        [
            [0.0, 0.0, 1.0],
            [2.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )


def run_kernel() -> tuple[MemoryRecorder, np.ndarray, np.ndarray]:
    """Check whether the two circular objects are touching.

    Contact is inclusive: two objects touch when the distance between their
    centres is less than or equal to the sum of their radii. The contact flag
    is written to a separate int32 result buffer.
    """

    object_input = make_objects()
    recorder = MemoryRecorder()
    objects = RecordedArray(
        recorder,
        data=object_input,
        base_address=OBJECTS_BASE_ADDRESS,
        task=TASK,
    )
    contact_output = RecordedArray(
        recorder,
        data=np.zeros(1, dtype=np.int32),
        base_address=CONTACT_BASE_ADDRESS,
        task=TASK,
    )

    compute_step = 0
    ax = objects.read((0, 0), step=compute_step)
    ay = objects.read((0, 1), step=compute_step)
    aradius = objects.read((0, 2), step=compute_step)
    bx = objects.read((1, 0), step=compute_step)
    by = objects.read((1, 1), step=compute_step)
    bradius = objects.read((1, 2), step=compute_step)

    delta_x = bx - ax
    delta_y = by - ay
    distance_squared = delta_x * delta_x + delta_y * delta_y
    radius_sum = aradius + bradius
    touching = int(distance_squared <= radius_sum * radius_sum)

    contact_output.write(0, touching, step=compute_step + 1)

    reference_distance_squared = (
        (object_input[1, 0] - object_input[0, 0]) ** 2
        + (object_input[1, 1] - object_input[0, 1]) ** 2
    )
    reference_radius_sum = object_input[0, 2] + object_input[1, 2]
    reference = np.array(
        [
            int(
                reference_distance_squared
                <= reference_radius_sum * reference_radius_sum
            )
        ],
        dtype=np.int32,
    )

    return recorder, contact_output.to_numpy(), reference


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run and record the two-object contact test."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("memory/results/two_objects_touching.csv"),
        help="Where to write the memory record CSV.",
    )
    args = parser.parse_args()

    recorder, result, reference = run_kernel()
    np.testing.assert_array_equal(result, reference)
    output_path = recorder.write_csv(args.csv)

    print("Two-object contact pass: calculated")
    print(f"CSV: {output_path}")
    print(f"Summary: {recorder.summary()}")
    print(f"Contact result: {'touching' if result[0] else 'not touching'}")
    print("Numerical result: matches reference")


if __name__ == "__main__":
    main()
