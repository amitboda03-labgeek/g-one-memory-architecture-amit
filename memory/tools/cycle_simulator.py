"""Cycle-level replay model for a per-core banked scratchpad."""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from memory.tools.recorder import AccessRecord, records_from_csv


DEFAULT_SCRATCHPAD_BYTES = 16 * 1024
DEFAULT_BANK_COUNTS = (4,)
DEFAULT_BANK_WORD_BYTES = 4
DEFAULT_REQUEST_LATENCY_CYCLES = 1


def _merged_ranges(records: Iterable[AccessRecord]) -> list[tuple[int, int]]:
    ranges = sorted(
        (record.address, record.address + record.bytes) for record in records
    )
    if not ranges:
        return []

    merged: list[tuple[int, int]] = []
    start, end = ranges[0]
    for next_start, next_end in ranges[1:]:
        if next_start <= end:
            end = max(end, next_end)
        else:
            merged.append((start, end))
            start, end = next_start, next_end
    merged.append((start, end))
    return merged


def _range_bytes(records: Iterable[AccessRecord]) -> int:
    return sum(end - start for start, end in _merged_ranges(records))


@dataclass(frozen=True)
class CycleTraceResult:
    task: str
    status: str
    core_count: int
    scratchpad_bytes: int
    bank_count: int
    bank_word_bytes: int
    request_latency_cycles: int
    requests: int
    working_set_bytes: int
    logical_steps: int
    ideal_completion_cycle: int
    completion_cycle: int
    total_wait_cycles: int
    stalled_requests: int
    conflict_steps: int
    collision_pairs: int
    max_same_step_requests: int


def simulate_cycle_trace(
    task: str,
    records: Iterable[AccessRecord],
    *,
    scratchpad_bytes: int = DEFAULT_SCRATCHPAD_BYTES,
    bank_count: int = 4,
    bank_word_bytes: int = DEFAULT_BANK_WORD_BYTES,
    request_latency_cycles: int = DEFAULT_REQUEST_LATENCY_CYCLES,
) -> CycleTraceResult:
    """Replay accesses through independent banks for each core.

    A request arrives at its recorder ``step``. Each bank serves one request
    per cycle. Requests to the same bank are serialized in CSV order. The
    current model has private banks per core, so requests from different cores
    do not contend with one another.
    """

    records = tuple(records)
    if not records:
        raise ValueError("a trace must contain at least one record")
    if scratchpad_bytes <= 0:
        raise ValueError("scratchpad_bytes must be positive")
    if bank_count <= 0:
        raise ValueError("bank_count must be positive")
    if bank_word_bytes <= 0:
        raise ValueError("bank_word_bytes must be positive")
    if request_latency_cycles <= 0:
        raise ValueError("request_latency_cycles must be positive")

    cores = sorted({record.core for record in records})
    working_set_by_core = {
        core: _range_bytes(record for record in records if record.core == core)
        for core in cores
    }
    total_working_set = sum(working_set_by_core.values())
    logical_steps = max(record.step for record in records) + 1
    if any(size > scratchpad_bytes for size in working_set_by_core.values()):
        return CycleTraceResult(
            task=task,
            status="does_not_fit",
            core_count=len(cores),
            scratchpad_bytes=scratchpad_bytes,
            bank_count=bank_count,
            bank_word_bytes=bank_word_bytes,
            request_latency_cycles=request_latency_cycles,
            requests=len(records),
            working_set_bytes=total_working_set,
            logical_steps=logical_steps,
            ideal_completion_cycle=-1,
            completion_cycle=-1,
            total_wait_cycles=0,
            stalled_requests=0,
            conflict_steps=0,
            collision_pairs=0,
            max_same_step_requests=0,
        )

    # Each core owns one independent set of scratchpad banks.
    bank_available = {
        core: [0 for _ in range(bank_count)] for core in cores
    }
    same_step_bank_counts: dict[tuple[int, int], Counter[int]] = defaultdict(Counter)
    for record in records:
        bank = (record.address // bank_word_bytes) % bank_count
        same_step_bank_counts[(record.core, record.step)][bank] += 1

    total_wait = 0
    stalled_requests = 0
    completion_cycle = 0
    for record in records:
        bank = (record.address // bank_word_bytes) % bank_count
        arrival_cycle = record.step
        service_cycle = max(arrival_cycle, bank_available[record.core][bank])
        wait_cycles = service_cycle - arrival_cycle
        total_wait += wait_cycles
        if wait_cycles > 0:
            stalled_requests += 1
        bank_available[record.core][bank] = service_cycle + 1
        completion_cycle = max(
            completion_cycle,
            service_cycle + request_latency_cycles,
        )

    conflict_steps = 0
    collision_pairs = 0
    max_same_step_requests = 0
    for bank_counts in same_step_bank_counts.values():
        has_conflict = False
        for request_count in bank_counts.values():
            max_same_step_requests = max(max_same_step_requests, request_count)
            if request_count > 1:
                has_conflict = True
                collision_pairs += request_count * (request_count - 1) // 2
        if has_conflict:
            conflict_steps += 1

    ideal_completion_cycle = max(record.step for record in records) + request_latency_cycles
    return CycleTraceResult(
        task=task,
        status="fits",
        core_count=len(cores),
        scratchpad_bytes=scratchpad_bytes,
        bank_count=bank_count,
        bank_word_bytes=bank_word_bytes,
        request_latency_cycles=request_latency_cycles,
        requests=len(records),
        working_set_bytes=total_working_set,
        logical_steps=logical_steps,
        ideal_completion_cycle=ideal_completion_cycle,
        completion_cycle=completion_cycle,
        total_wait_cycles=total_wait,
        stalled_requests=stalled_requests,
        conflict_steps=conflict_steps,
        collision_pairs=collision_pairs,
        max_same_step_requests=max_same_step_requests,
    )


REPORT_FIELDS = (
    "task",
    "status",
    "core_count",
    "scratchpad_bytes",
    "bank_count",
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
)


def _row(result: CycleTraceResult) -> dict[str, object]:
    return {field: getattr(result, field) for field in REPORT_FIELDS}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Replay kernel traces through a per-core banked scratchpad."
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
        default=Path("memory/results/cycle_scratchpad.csv"),
        help="Where to write the cycle report.",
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
        help="Bank counts to compare.",
    )
    parser.add_argument(
        "--bank-word-bytes",
        type=int,
        default=DEFAULT_BANK_WORD_BYTES,
        help="Address granularity used for bank mapping.",
    )
    parser.add_argument(
        "--request-latency-cycles",
        type=int,
        default=DEFAULT_REQUEST_LATENCY_CYCLES,
        help="Fixed completion latency after service begins.",
    )
    args = parser.parse_args()

    if args.scratchpad_bytes <= 0:
        parser.error("--scratchpad-bytes must be positive")
    if any(bank_count <= 0 for bank_count in args.bank_counts):
        parser.error("--bank-counts must be positive")
    if args.bank_word_bytes <= 0:
        parser.error("--bank-word-bytes must be positive")
    if args.request_latency_cycles <= 0:
        parser.error("--request-latency-cycles must be positive")

    output_path = args.output.resolve()
    results: list[CycleTraceResult] = []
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
        task = records[0].task
        for bank_count in args.bank_counts:
            results.append(
                simulate_cycle_trace(
                    task,
                    records,
                    scratchpad_bytes=args.scratchpad_bytes,
                    bank_count=bank_count,
                    bank_word_bytes=args.bank_word_bytes,
                    request_latency_cycles=args.request_latency_cycles,
                )
            )
        trace_count += 1

    if not results:
        parser.error(f"no memory trace CSV files found in {args.results_dir}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=REPORT_FIELDS,
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(_row(result) for result in results)

    print(f"Simulated traces: {trace_count}")
    print(f"Scratchpad per core: {args.scratchpad_bytes} bytes")
    print(f"Bank counts: {args.bank_counts}")
    print(f"Bank word bytes: {args.bank_word_bytes}")
    print(f"Cycle report: {args.output}")


if __name__ == "__main__":
    main()
