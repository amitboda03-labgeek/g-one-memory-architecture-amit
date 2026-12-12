"""Recorded Monte Carlo estimation of pi."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from memory.tools.recorder import MemoryRecorder, RecordedArray


SAMPLES = 1024
TASK = "random_sampling_pi"
SAMPLES_BASE_ADDRESS = 0xC000
RESULT_BASE_ADDRESS = 0xE000


def make_samples() -> np.ndarray:
    """Create repeatable random x,y samples in the unit square."""

    generator = np.random.default_rng(12345)
    return generator.random((SAMPLES, 2), dtype=np.float32)


def run_kernel() -> tuple[MemoryRecorder, np.ndarray, np.ndarray]:
    """Estimate pi from random points in the first quadrant.

    The random input buffer is generated before the recorded kernel starts.
    The kernel reads each x,y pair, counts points inside x^2+y^2 <= 1, and
    writes one float32 estimate of pi.
    """

    sample_input = make_samples()
    recorder = MemoryRecorder()
    samples = RecordedArray(
        recorder,
        data=sample_input,
        base_address=SAMPLES_BASE_ADDRESS,
        task=TASK,
    )
    result = RecordedArray(
        recorder,
        data=np.zeros(1, dtype=np.float32),
        base_address=RESULT_BASE_ADDRESS,
        task=TASK,
    )

    inside_count = 0
    for sample_index in range(SAMPLES):
        x = samples.read((sample_index, 0), step=sample_index)
        y = samples.read((sample_index, 1), step=sample_index)
        if x * x + y * y <= 1.0:
            inside_count += 1

    estimate = np.float32(4.0 * inside_count / SAMPLES)
    result.write(0, estimate, step=SAMPLES)

    reference_inside = np.count_nonzero(
        sample_input[:, 0] ** 2 + sample_input[:, 1] ** 2 <= 1.0
    )
    reference = np.array(
        [np.float32(4.0 * reference_inside / SAMPLES)],
        dtype=np.float32,
    )
    return recorder, result.to_numpy(), reference


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run and record random sampling for pi."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("memory/results/random_sampling_pi.csv"),
        help="Where to write the memory record CSV.",
    )
    args = parser.parse_args()

    recorder, estimate, reference = run_kernel()
    np.testing.assert_array_equal(estimate, reference)
    output_path = recorder.write_csv(args.csv)

    print("Random sampling pi pass: calculated")
    print(f"CSV: {output_path}")
    print(f"Summary: {recorder.summary()}")
    print(f"Pi estimate: {float(estimate[0])}")
    print("Numerical result: matches NumPy reference")


if __name__ == "__main__":
    main()
