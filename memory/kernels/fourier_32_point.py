"""Recorded direct 32-point Fourier transform."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from memory.tools.recorder import MemoryRecorder, RecordedArray


POINTS = 32
ELEMENT_BYTES = 8  # one complex64 value
TASK = "fourier_32_point"
INPUT_BASE_ADDRESS = 0x8000
TWIDDLE_BASE_ADDRESS = 0x9000
OUTPUT_BASE_ADDRESS = 0xA000


def make_input() -> np.ndarray:
    """Create deterministic complex64 input values."""

    indices = np.arange(POINTS, dtype=np.float32)
    real = (indices % 7.0) - 3.0
    imaginary = (2.0 * indices % 5.0) - 2.0
    return (real + 1j * imaginary).astype(np.complex64)


def make_twiddles() -> np.ndarray:
    """Create the 32 roots of unity used by the direct DFT."""

    indices = np.arange(POINTS, dtype=np.float32)
    return np.exp(-2j * np.pi * indices / POINTS).astype(np.complex64)


def run_kernel() -> tuple[MemoryRecorder, np.ndarray, np.ndarray]:
    """Run X[k] = sum_n x[n] * W[(k*n) mod 32]."""

    input_values = make_input()
    twiddle_values = make_twiddles()
    recorder = MemoryRecorder()
    input_buffer = RecordedArray(
        recorder,
        data=input_values,
        base_address=INPUT_BASE_ADDRESS,
        task=TASK,
    )
    twiddle_buffer = RecordedArray(
        recorder,
        data=twiddle_values,
        base_address=TWIDDLE_BASE_ADDRESS,
        task=TASK,
    )
    output_buffer = RecordedArray(
        recorder,
        data=np.zeros(POINTS, dtype=np.complex64),
        base_address=OUTPUT_BASE_ADDRESS,
        task=TASK,
    )

    step = 0
    for frequency in range(POINTS):
        accumulator = 0j
        for sample in range(POINTS):
            input_value = input_buffer.read(sample, step=step)
            twiddle_index = (frequency * sample) % POINTS
            twiddle = twiddle_buffer.read(twiddle_index, step=step)
            accumulator += input_value * twiddle
            step += 1

        output_buffer.write(
            frequency,
            np.complex64(accumulator),
            step=step,
        )
        step += 1

    reference = np.fft.fft(input_values).astype(np.complex64)
    return recorder, output_buffer.to_numpy(), reference


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run and record the 32-point Fourier transform."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("memory/results/fourier_32_point.csv"),
        help="Where to write the memory record CSV.",
    )
    args = parser.parse_args()

    recorder, result, reference = run_kernel()
    np.testing.assert_allclose(result, reference, rtol=1e-5, atol=1e-4)
    output_path = recorder.write_csv(args.csv)

    print("32-point Fourier pass: calculated")
    print(f"CSV: {output_path}")
    print(f"Summary: {recorder.summary()}")
    print("Numerical result: matches NumPy reference")


if __name__ == "__main__":
    main()
