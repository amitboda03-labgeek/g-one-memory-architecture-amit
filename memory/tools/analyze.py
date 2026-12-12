"""Analyze recorded memory traces before selecting a memory architecture."""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from memory.tools.recorder import AccessRecord, records_from_csv


DEFAULT_BANK_COUNTS = (8, 16, 32)
DEFAULT_BANK_GRANULARITY_BYTES = 4
DEFAULT_STEPS_PER_SECOND = 1_000_000.0


@dataclass(frozen=True)
class BankAnalysis:
    bank_count: int
    conflict_steps: int
    collision_pairs: int
    excess_requests: int
    estimated_stall_cycles: int
    max_requests_per_bank: int


@dataclass(frozen=True)
class TraceAnalysis:
    task: str
    accesses: int
    reads: int
    writes: int
    read_bytes: int
    write_bytes: int
    total_bytes: int
    logical_steps: int
    bytes_per_step: float
    working_set_bytes: int
    assumed_steps_per_second: float
    required_bandwidth_bytes_per_second: float
    bank_granularity_bytes: int
    banks: tuple[BankAnalysis, ...]


def _working_set_bytes(records: Sequence[AccessRecord]) -> int:
    """Return the union of byte ranges touched by the trace."""

    ranges = sorted(
        (record.address, record.address + record.bytes) for record in records
    )
    if not ranges:
        return 0

    merged_bytes = 0
    current_start, current_end = ranges[0]
    for start, end in ranges[1:]:
        if start <= current_end:
            current_end = max(current_end, end)
            continue
        merged_bytes += current_end - current_start
        current_start, current_end = start, end
    return merged_bytes + current_end - current_start


def _bank_analysis(
    records: Sequence[AccessRecord],
    bank_count: int,
    bank_granularity_bytes: int,
) -> BankAnalysis:
    """Estimate same-step bank conflicts with a simple modulo bank map.

    The bank map is:

        bank = (address // bank_granularity_bytes) % bank_count

    A step can serve one request per bank. Extra requests to an already-used
    bank are counted as excess requests and estimated stall cycles.
    """

    requests_by_step: dict[int, Counter[int]] = defaultdict(Counter)
    for record in records:
        bank = (record.address // bank_granularity_bytes) % bank_count
        requests_by_step[record.step][bank] += 1

    conflict_steps = 0
    collision_pairs = 0
    excess_requests = 0
    max_requests_per_bank = 0
    for bank_requests in requests_by_step.values():
        step_has_conflict = False
        for request_count in bank_requests.values():
            max_requests_per_bank = max(max_requests_per_bank, request_count)
            if request_count > 1:
                step_has_conflict = True
                collision_pairs += request_count * (request_count - 1) // 2
                excess_requests += request_count - 1
        if step_has_conflict:
            conflict_steps += 1

    return BankAnalysis(
        bank_count=bank_count,
        conflict_steps=conflict_steps,
        collision_pairs=collision_pairs,
        excess_requests=excess_requests,
        estimated_stall_cycles=excess_requests,
        max_requests_per_bank=max_requests_per_bank,
    )


def analyze_trace(
    task: str,
    records: Iterable[AccessRecord],
    *,
    steps_per_second: float = DEFAULT_STEPS_PER_SECOND,
    bank_counts: Sequence[int] = DEFAULT_BANK_COUNTS,
    bank_granularity_bytes: int = DEFAULT_BANK_GRANULARITY_BYTES,
) -> TraceAnalysis:
    """Calculate traffic, working-set and bank metrics for one trace."""

    records = tuple(records)
    if not records:
        raise ValueError("a trace must contain at least one record")
    if steps_per_second <= 0:
        raise ValueError("steps_per_second must be positive")
    if bank_granularity_bytes <= 0:
        raise ValueError("bank_granularity_bytes must be positive")
    if any(bank_count <= 0 for bank_count in bank_counts):
        raise ValueError("bank counts must be positive")

    logical_steps = max(record.step for record in records) + 1
    read_bytes = sum(record.bytes for record in records if record.operation == "read")
    write_bytes = sum(
        record.bytes for record in records if record.operation == "write"
    )
    total_bytes = read_bytes + write_bytes
    bytes_per_step = total_bytes / logical_steps

    return TraceAnalysis(
        task=task,
        accesses=len(records),
        reads=sum(record.operation == "read" for record in records),
        writes=sum(record.operation == "write" for record in records),
        read_bytes=read_bytes,
        write_bytes=write_bytes,
        total_bytes=total_bytes,
        logical_steps=logical_steps,
        bytes_per_step=bytes_per_step,
        working_set_bytes=_working_set_bytes(records),
        assumed_steps_per_second=steps_per_second,
        required_bandwidth_bytes_per_second=bytes_per_step * steps_per_second,
        bank_granularity_bytes=bank_granularity_bytes,
        banks=tuple(
            _bank_analysis(records, bank_count, bank_granularity_bytes)
            for bank_count in bank_counts
        ),
    )


def _report_rows(analysis: TraceAnalysis, source_csv: str) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for bank in analysis.banks:
        rows.append(
            {
                "task": analysis.task,
                "source_csv": source_csv,
                "accesses": analysis.accesses,
                "reads": analysis.reads,
                "writes": analysis.writes,
                "read_bytes": analysis.read_bytes,
                "write_bytes": analysis.write_bytes,
                "total_bytes": analysis.total_bytes,
                "logical_steps": analysis.logical_steps,
                "bytes_per_step": analysis.bytes_per_step,
                "working_set_bytes": analysis.working_set_bytes,
                "assumed_steps_per_second": analysis.assumed_steps_per_second,
                "required_bandwidth_bytes_per_second": (
                    analysis.required_bandwidth_bytes_per_second
                ),
                "required_bandwidth_gib_per_second": (
                    analysis.required_bandwidth_bytes_per_second / (1024**3)
                ),
                "bank_granularity_bytes": analysis.bank_granularity_bytes,
                "bank_count": bank.bank_count,
                "conflict_steps": bank.conflict_steps,
                "collision_pairs": bank.collision_pairs,
                "excess_requests": bank.excess_requests,
                "estimated_stall_cycles": bank.estimated_stall_cycles,
                "max_requests_per_bank": bank.max_requests_per_bank,
            }
        )
    return rows


REPORT_FIELDS = (
    "task",
    "source_csv",
    "accesses",
    "reads",
    "writes",
    "read_bytes",
    "write_bytes",
    "total_bytes",
    "logical_steps",
    "bytes_per_step",
    "working_set_bytes",
    "assumed_steps_per_second",
    "required_bandwidth_bytes_per_second",
    "required_bandwidth_gib_per_second",
    "bank_granularity_bytes",
    "bank_count",
    "conflict_steps",
    "collision_pairs",
    "excess_requests",
    "estimated_stall_cycles",
    "max_requests_per_bank",
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze all recorded memory CSV files."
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
        default=Path("memory/results/memory_analysis.csv"),
        help="Where to write the analysis report.",
    )
    parser.add_argument(
        "--steps-per-second",
        type=float,
        default=DEFAULT_STEPS_PER_SECOND,
        help="Assumed logical steps per second for bandwidth estimation.",
    )
    parser.add_argument(
        "--bank-granularity-bytes",
        type=int,
        default=DEFAULT_BANK_GRANULARITY_BYTES,
        help="Address granularity used by the simple bank map.",
    )
    parser.add_argument(
        "--bank-counts",
        type=int,
        nargs="+",
        default=list(DEFAULT_BANK_COUNTS),
        help="Bank counts to compare.",
    )
    args = parser.parse_args()

    output_path = args.output.resolve()
    rows: list[dict[str, object]] = []
    trace_count = 0
    for csv_path in sorted(args.results_dir.glob("*.csv")):
        if csv_path.resolve() == output_path:
            continue
        records = tuple(records_from_csv(csv_path))
        if not records:
            continue
        task = records[0].task
        analysis = analyze_trace(
            task,
            records,
            steps_per_second=args.steps_per_second,
            bank_counts=args.bank_counts,
            bank_granularity_bytes=args.bank_granularity_bytes,
        )
        rows.extend(_report_rows(analysis, str(csv_path)))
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

    print(f"Analyzed traces: {trace_count}")
    print(f"Assumed logical step rate: {args.steps_per_second:g} steps/s")
    print(f"Bank granularity bytes: {args.bank_granularity_bytes}")
    print(f"Bank counts: {args.bank_counts}")
    print(f"Analysis CSV: {args.output}")


if __name__ == "__main__":
    main()
