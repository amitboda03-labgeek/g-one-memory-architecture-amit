"""Compare simple memory structures using the recorded kernel traces."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from memory.tools.recorder import AccessRecord, READ, WRITE, records_from_csv


DEFAULT_SCRATCHPAD_BYTES = 16 * 1024


def _merge_ranges(records: Iterable[AccessRecord]) -> list[tuple[int, int]]:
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


def _range_bytes(ranges: Sequence[tuple[int, int]]) -> int:
    return sum(end - start for start, end in ranges)


def _ranges_for_core(
    records: Sequence[AccessRecord],
    *,
    core: int,
    operation: str | None = None,
) -> list[tuple[int, int]]:
    selected = (record for record in records if record.core == core)
    if operation is not None:
        selected = (record for record in selected if record.operation == operation)
    return _merge_ranges(selected)


@dataclass(frozen=True)
class StructureResult:
    task: str
    structure: str
    status: str
    core_count: int
    scratchpad_bytes: int
    trace_accesses: int
    trace_bytes: int
    trace_working_set_bytes: int
    local_accesses: int
    external_requests: int
    external_read_bytes: int
    external_write_bytes: int
    external_bytes: int
    traffic_reduction_percent: float


def _base_result(task: str, records: Sequence[AccessRecord]) -> dict[str, int]:
    cores = {record.core for record in records}
    read_bytes = sum(record.bytes for record in records if record.operation == READ)
    write_bytes = sum(
        record.bytes for record in records if record.operation == WRITE
    )
    working_set = _range_bytes(_merge_ranges(records))
    return {
        "core_count": len(cores),
        "trace_accesses": len(records),
        "trace_bytes": read_bytes + write_bytes,
        "trace_working_set_bytes": working_set,
    }


def simulate_register_only(
    task: str,
    records: Iterable[AccessRecord],
) -> StructureResult:
    """Model the baseline where every recorded access reaches external memory."""

    records = tuple(records)
    if not records:
        raise ValueError("a trace must contain at least one record")
    base = _base_result(task, records)
    read_bytes = sum(record.bytes for record in records if record.operation == READ)
    write_bytes = sum(
        record.bytes for record in records if record.operation == WRITE
    )
    return StructureResult(
        task=task,
        structure="register_only",
        status="fits",
        scratchpad_bytes=0,
        local_accesses=0,
        external_requests=len(records),
        external_read_bytes=read_bytes,
        external_write_bytes=write_bytes,
        external_bytes=base["trace_bytes"],
        traffic_reduction_percent=0.0,
        **base,
    )


def simulate_scratchpad(
    task: str,
    records: Iterable[AccessRecord],
    *,
    scratchpad_bytes: int,
) -> StructureResult:
    """Model a per-core scratchpad loaded before and drained after the kernel.

    All unique ranges read by a core are loaded once. Unique ranges written by
    a core are written back once at the end. The model requires each core's
    touched working set to fit in its scratchpad; it does not model DMA,
    tiling or scratchpad evictions yet.
    """

    records = tuple(records)
    if not records:
        raise ValueError("a trace must contain at least one record")
    if scratchpad_bytes <= 0:
        raise ValueError("scratchpad_bytes must be positive")

    base = _base_result(task, records)
    cores = sorted({record.core for record in records})
    preload_bytes = 0
    drain_bytes = 0
    external_requests = 0
    fits = True

    for core in cores:
        core_records = [record for record in records if record.core == core]
        core_working_set = _range_bytes(_merge_ranges(core_records))
        if core_working_set > scratchpad_bytes:
            fits = False

        read_ranges = _ranges_for_core(core_records, core=core, operation=READ)
        write_ranges = _ranges_for_core(core_records, core=core, operation=WRITE)
        preload_bytes += _range_bytes(read_ranges)
        drain_bytes += _range_bytes(write_ranges)
        external_requests += len(read_ranges) + len(write_ranges)

    external_bytes = preload_bytes + drain_bytes if fits else base["trace_bytes"]
    reduction = 100.0 * (1.0 - external_bytes / base["trace_bytes"])
    return StructureResult(
        task=task,
        structure="scratchpad",
        status="fits" if fits else "does_not_fit",
        scratchpad_bytes=scratchpad_bytes,
        local_accesses=base["trace_accesses"] if fits else 0,
        external_requests=external_requests if fits else base["trace_accesses"],
        external_read_bytes=preload_bytes if fits else sum(
            record.bytes for record in records if record.operation == READ
        ),
        external_write_bytes=drain_bytes if fits else sum(
            record.bytes for record in records if record.operation == WRITE
        ),
        external_bytes=external_bytes,
        traffic_reduction_percent=reduction if fits else 0.0,
        **base,
    )


REPORT_FIELDS = (
    "task",
    "structure",
    "status",
    "core_count",
    "scratchpad_bytes",
    "trace_accesses",
    "trace_bytes",
    "trace_working_set_bytes",
    "local_accesses",
    "external_requests",
    "external_read_bytes",
    "external_write_bytes",
    "external_bytes",
    "traffic_reduction_percent",
)


def _row(result: StructureResult) -> dict[str, object]:
    return {
        field: getattr(result, field) for field in REPORT_FIELDS
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare register-only and scratchpad memory structures."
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
        default=Path("memory/results/structure_comparison.csv"),
        help="Where to write the comparison report.",
    )
    parser.add_argument(
        "--scratchpad-bytes",
        type=int,
        default=DEFAULT_SCRATCHPAD_BYTES,
        help="Per-core scratchpad capacity.",
    )
    args = parser.parse_args()

    if args.scratchpad_bytes <= 0:
        parser.error("--scratchpad-bytes must be positive")

    output_path = args.output.resolve()
    results: list[StructureResult] = []
    trace_count = 0
    for csv_path in sorted(args.results_dir.glob("*.csv")):
        if csv_path.resolve() == output_path:
            continue
        try:
            records = tuple(records_from_csv(csv_path))
        except ValueError:
            # Ignore analysis reports, which do not use the access-record header.
            continue
        if not records:
            continue
        task = records[0].task
        results.append(simulate_register_only(task, records))
        results.append(
            simulate_scratchpad(
                task,
                records,
                scratchpad_bytes=args.scratchpad_bytes,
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

    print(f"Compared traces: {trace_count}")
    print(f"Per-core scratchpad: {args.scratchpad_bytes} bytes")
    print(f"Comparison CSV: {args.output}")


if __name__ == "__main__":
    main()
