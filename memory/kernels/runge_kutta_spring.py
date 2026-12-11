"""Recorded RK4 step for a simple one-dimensional spring."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from memory.tools.recorder import MemoryRecorder, RecordedArray


TASK = "runge_kutta_spring"
STATE_BASE_ADDRESS = 0xB000
PARAMETER_BASE_ADDRESS = 0xB100
STAGE_BASE_ADDRESS = 0xB200
OUTPUT_BASE_ADDRESS = 0xB300


def make_state() -> np.ndarray:
    """Return position and velocity for the starting spring state."""

    return np.array([1.0, 0.0], dtype=np.float32)


def make_parameters() -> np.ndarray:
    """Return spring stiffness, mass and time step."""

    return np.array([4.0, 1.0, 0.1], dtype=np.float32)


def _acceleration(position: float, stiffness: float, mass: float) -> float:
    return -(stiffness / mass) * position


def run_kernel() -> tuple[MemoryRecorder, np.ndarray, np.ndarray]:
    """Run one classical RK4 step for x'' = -(k/m)x.

    The four RK4 stages are stored in a scratch buffer. This makes the
    intermediate memory traffic visible in the record instead of hiding it in
    local Python variables.
    """

    state_input = make_state()
    parameter_input = make_parameters()
    recorder = MemoryRecorder()
    state = RecordedArray(
        recorder,
        data=state_input,
        base_address=STATE_BASE_ADDRESS,
        task=TASK,
    )
    parameters = RecordedArray(
        recorder,
        data=parameter_input,
        base_address=PARAMETER_BASE_ADDRESS,
        task=TASK,
    )
    stages = RecordedArray(
        recorder,
        data=np.zeros((4, 2), dtype=np.float32),
        base_address=STAGE_BASE_ADDRESS,
        task=TASK,
    )
    output = RecordedArray(
        recorder,
        data=np.zeros(2, dtype=np.float32),
        base_address=OUTPUT_BASE_ADDRESS,
        task=TASK,
    )

    step = 0
    position = state.read(0, step=step)
    velocity = state.read(1, step=step)
    stiffness = parameters.read(0, step=step)
    mass = parameters.read(1, step=step)
    delta_time = parameters.read(2, step=step)
    step += 1

    # k1 = f(state)
    stages.write((0, 0), np.float32(velocity), step=step)
    stages.write(
        (0, 1),
        np.float32(_acceleration(position, stiffness, mass)),
        step=step,
    )
    step += 1

    # k2 = f(state + dt*k1/2)
    k1_position = stages.read((0, 0), step=step)
    k1_velocity = stages.read((0, 1), step=step)
    stage_position = position + 0.5 * delta_time * k1_position
    stage_velocity = velocity + 0.5 * delta_time * k1_velocity
    step += 1
    stages.write((1, 0), np.float32(stage_velocity), step=step)
    stages.write(
        (1, 1),
        np.float32(_acceleration(stage_position, stiffness, mass)),
        step=step,
    )
    step += 1

    # k3 = f(state + dt*k2/2)
    k2_position = stages.read((1, 0), step=step)
    k2_velocity = stages.read((1, 1), step=step)
    stage_position = position + 0.5 * delta_time * k2_position
    stage_velocity = velocity + 0.5 * delta_time * k2_velocity
    step += 1
    stages.write((2, 0), np.float32(stage_velocity), step=step)
    stages.write(
        (2, 1),
        np.float32(_acceleration(stage_position, stiffness, mass)),
        step=step,
    )
    step += 1

    # k4 = f(state + dt*k3)
    k3_position = stages.read((2, 0), step=step)
    k3_velocity = stages.read((2, 1), step=step)
    stage_position = position + delta_time * k3_position
    stage_velocity = velocity + delta_time * k3_velocity
    step += 1
    stages.write((3, 0), np.float32(stage_velocity), step=step)
    stages.write(
        (3, 1),
        np.float32(_acceleration(stage_position, stiffness, mass)),
        step=step,
    )
    step += 1

    # Combine k1, k2, k3 and k4 into the next state.
    stage_values = []
    for stage in range(4):
        stage_values.append(
            (
                stages.read((stage, 0), step=step),
                stages.read((stage, 1), step=step),
            )
        )
    step += 1

    k1, k2, k3, k4 = stage_values
    next_position = position + (delta_time / 6.0) * (
        k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0]
    )
    next_velocity = velocity + (delta_time / 6.0) * (
        k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1]
    )
    output.write(0, np.float32(next_position), step=step)
    output.write(1, np.float32(next_velocity), step=step)

    # Exact solution for this initial condition: x(0)=1, v(0)=0.
    angular_frequency = np.sqrt(parameter_input[0] / parameter_input[1])
    reference = np.array(
        [
            np.cos(angular_frequency * parameter_input[2]),
            -angular_frequency * np.sin(angular_frequency * parameter_input[2]),
        ],
        dtype=np.float32,
    )

    return recorder, output.to_numpy(), reference


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run and record one RK4 spring calculation."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("memory/results/runge_kutta_spring.csv"),
        help="Where to write the memory record CSV.",
    )
    args = parser.parse_args()

    recorder, result, reference = run_kernel()
    np.testing.assert_allclose(result, reference, rtol=1e-4, atol=1e-4)
    output_path = recorder.write_csv(args.csv)

    print("Runge-Kutta spring pass: calculated")
    print(f"CSV: {output_path}")
    print(f"Summary: {recorder.summary()}")
    print("Numerical result: matches analytical reference")


if __name__ == "__main__":
    main()
