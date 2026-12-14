"""Sweep bank counts and synchronized core counts for the scratchpad model."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Iterable, Sequence

from memory.tools.cycle_simulator import (
    DEFAULT_SCRATCHPAD_BYTES,
    CycleTraceResult,
    simulate_cycle_trace,
)
from memory.tools.recorder import AccessRecord, records_from_csv


DEFAULT_BANK_COUNTS = (1, 2, 4, 8, 16, 32)
DEFAULT_CORE_COUNTS = (1, 2, 4, 8)


def replicate_trace(
    records: Iterable[AccessRecord],
    core_count: int,
) -> tuple[AccessRecord, ...]:
    """Make synchronized copies of one kernel trace for each core.

    This is a stress test in which every core runs the same recorded kernel at
    the same time. It is not a workload partitioning model yet.
    """

    if core_count <= 0:
        raise ValueError("core_count must be positive")
    source_records = tuple(records)
    return tuple(
        AccessRecord(
            step=record.step,
            task=record.task,
            core=core,
            operation=record.operation,
            address=record.address,
            bytes=record.bytes,
        )
        for core in range(core_count)
        for record in source_records
    )


def _sweep_rows(
    task: str,
    records: Sequence[AccessRecord],
    *,
    core_counts: Sequence[int],
    bank_counts: Sequence[int],
    scratchpad_bytes: int,
    bank_word_bytes: int,
    request_latency_cycles: int,
) -> list[dict[str, object]]:
    results: list[tuple[int, CycleTraceResult]] = []
    for core_count in core_counts:
        replicated = replicate_trace(records, core_count)
        for bank_count in bank_counts:
            result = simulate_cycle_trace(
                task,
                replicated,
                scratchpad_bytes=scratchpad_bytes,
                bank_count=bank_count,
                bank_word_bytes=bank_word_bytes,
                request_latency_cycles=request_latency_cycles,
            )
            results.append((core_count, result))

    best_by_core_count: dict[int, CycleTraceResult] = {}
    for core_count, result in results:
        previous = best_by_core_count.get(core_count)
        if previous is None or (
            result.completion_cycle,
            result.total_wait_cycles,
            result.bank_count,
        ) < (
            previous.completion_cycle,
            previous.total_wait_cycles,
            previous.bank_count,
        ):
            best_by_core_count[core_count] = result

    rows: list[dict[str, object]] = []
    for core_count, result in results:
        completion_cycle = max(result.completion_cycle, 1)
        rows.append(
            {
                "task": task,
                "core_count": core_count,
                "bank_count": result.bank_count,
                "best_for_core_count": result == best_by_core_count[core_count],
                "status": result.status,
                "scratchpad_bytes_per_core": result.scratchpad_bytes,
                "total_scratchpad_bytes": core_count * result.scratchpad_bytes,
                "bank_word_bytes": result.bank_word_bytes,
                "request_latency_cycles": result.request_latency_cycles,
                "requests": result.requests,
                "working_set_bytes": result.working_set_bytes,
                "logical_steps": result.logical_steps,
                "ideal_completion_cycle": result.ideal_completion_cycle,
                "completion_cycle": result.completion_cycle,
                "total_wait_cycles": result.total_wait_cycles,
                "stalled_requests": result.stalled_requests,
                "conflict_steps": result.conflict_steps,
                "collision_pairs": result.collision_pairs,
                "max_same_step_requests": result.max_same_step_requests,
                "requests_per_cycle": result.requests / completion_cycle,
                "wait_cycles_per_request": (
                    result.total_wait_cycles / result.requests
                ),
            }
        )
    return rows


REPORT_FIELDS = (
    "task",
    "core_count",
    "bank_count",
    "best_for_core_count",
    "status",
    "scratchpad_bytes_per_core",
    "total_scratchpad_bytes",
    "bank_word_bytes",
    "request_latency_cycles",
    "requests",
    "working_set_bytes",
    "logical_steps",
    "ideal_completion_cycle",
    "completion_cycle",
    "total_wait_cycles",
    "stalled_requests",
    "conflict_steps",
    "collision_pairs",
    "max_same_step_requests",
    "requests_per_cycle",
    "wait_cycles_per_request",
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sweep bank counts and synchronized core counts."
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("memory/results"),
        help="Directory containing kernel CSV records.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("memory/results/bank_core_sweep.csv"),
        help="Where to write the sweep report.",
    )
    parser.add_argument(
        "--scratchpad-bytes",
        type=int,
        default=DEFAULT_SCRATCHPAD_BYTES,
        help="Scratchpad capacity per core.",
    )
    parser.add_argument(
        "--bank-counts",
        type=int,
        nargs="+",
        default=list(DEFAULT_BANK_COUNTS),
        help="Bank counts to test.",
    )
    parser.add_argument(
        "--core-counts",
        type=int,
        nargs="+",
        default=list(DEFAULT_CORE_COUNTS),
        help="Synchronized core counts to test.",
    )
    parser.add_argument(
        "--bank-word-bytes",
        type=int,
        default=4,
        help="Address granularity used for bank mapping.",
    )
    parser.add_argument(
        "--request-latency-cycles",
        type=int,
        default=1,
        help="Fixed completion latency after service begins.",
    )
    args = parser.parse_args()

    if args.scratchpad_bytes <= 0:
        parser.error("--scratchpad-bytes must be positive")
    if any(value <= 0 for value in args.bank_counts + args.core_counts):
        parser.error("bank counts and core counts must be positive")

    output_path = args.output.resolve()
    rows: list[dict[str, object]] = []
    trace_count = 0
    for csv_path in sorted(args.results_dir.glob("*.csv")):
        if csv_path.resolve() == output_path:
            continue
        try:
            records = tuple(records_from_csv(csv_path))
        except ValueError:
            continue
        if not records:
            continue
        rows.extend(
            _sweep_rows(
                records[0].task,
                records,
                core_counts=args.core_counts,
                bank_counts=args.bank_counts,
                scratchpad_bytes=args.scratchpad_bytes,
                bank_word_bytes=args.bank_word_bytes,
                request_latency_cycles=args.request_latency_cycles,
            )
        )
        trace_count += 1

    if not rows:
        parser.error(f"no memory trace CSV files found in {args.results_dir}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=REPORT_FIELDS,
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Swept traces: {trace_count}")
    print(f"Core counts: {args.core_counts}")
    print(f"Bank counts: {args.bank_counts}")
    print(f"Scratchpad per core: {args.scratchpad_bytes} bytes")
    print(f"Sweep CSV: {args.output}")
    print("Best rows are marked in best_for_core_count.")


if __name__ == "__main__":
    main()
