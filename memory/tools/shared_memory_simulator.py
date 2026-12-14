"""Eight-core Version 1 model with private scratchpads and shared memory."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from math import ceil
from pathlib import Path
from typing import Iterable, Sequence

from memory.tools.cycle_simulator import (
    DEFAULT_SCRATCHPAD_BYTES,
    simulate_cycle_trace,
)
from memory.tools.recorder import AccessRecord, READ, records_from_csv


DEFAULT_CORE_COUNTS = (8,)
DEFAULT_BANK_COUNTS = (4, 8, 16, 32)
DEFAULT_BANK_WORD_BYTES = 4
DEFAULT_LOCAL_LATENCY_CYCLES = 1
DEFAULT_EXTERNAL_LATENCY_CYCLES = 1
DEFAULT_EXTERNAL_BYTES_PER_CYCLE = 4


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


def _range_bytes(ranges: Sequence[tuple[int, int]]) -> int:
    return sum(end - start for start, end in ranges)


def _replicate_trace(
    records: Sequence[AccessRecord],
    core_count: int,
) -> tuple[AccessRecord, ...]:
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
        for record in records
    )


@dataclass(frozen=True)
class ExternalRequest:
    core: int
    operation: str
    bytes: int
    ready_cycle: int
    start_cycle: int
    completion_cycle: int
    wait_cycles: int


class SharedExternalMemory:
    """One serialized external-memory service used by every core."""

    def __init__(
        self,
        *,
        latency_cycles: int,
        bytes_per_cycle: int,
    ) -> None:
        self.latency_cycles = latency_cycles
        self.bytes_per_cycle = bytes_per_cycle
        self.available_cycle = 0
        self.service_cycles = 0
        self.wait_cycles = 0
        self.requests: list[ExternalRequest] = []

    def schedule(
        self,
        *,
        core: int,
        operation: str,
        bytes_count: int,
        ready_cycle: int,
    ) -> ExternalRequest:
        transfer_cycles = max(1, ceil(bytes_count / self.bytes_per_cycle))
        start_cycle = max(ready_cycle, self.available_cycle)
        completion_cycle = start_cycle + self.latency_cycles + transfer_cycles
        request = ExternalRequest(
            core=core,
            operation=operation,
            bytes=bytes_count,
            ready_cycle=ready_cycle,
            start_cycle=start_cycle,
            completion_cycle=completion_cycle,
            wait_cycles=start_cycle - ready_cycle,
        )
        self.requests.append(request)
        self.wait_cycles += request.wait_cycles
        self.service_cycles += self.latency_cycles + transfer_cycles
        self.available_cycle = completion_cycle
        return request


@dataclass(frozen=True)
class SharedMemoryResult:
    task: str
    status: str
    core_count: int
    scratchpad_bytes_per_core: int
    total_scratchpad_bytes: int
    bank_count: int
    bank_word_bytes: int
    local_latency_cycles: int
    external_latency_cycles: int
    external_bytes_per_cycle: int
    requests: int
    working_set_bytes_per_core: int
    total_working_set_bytes: int
    preload_requests: int
    drain_requests: int
    external_read_bytes: int
    external_write_bytes: int
    external_bytes: int
    external_wait_cycles: int
    external_service_cycles: int
    local_conflict_steps: int
    local_collision_pairs: int
    local_wait_cycles: int
    local_stalled_requests: int
    system_completion_cycle: int
    total_core_idle_cycles: int
    max_core_idle_cycles: int


def simulate_shared_memory(
    task: str,
    records: Iterable[AccessRecord],
    *,
    core_count: int = 8,
    scratchpad_bytes: int = DEFAULT_SCRATCHPAD_BYTES,
    bank_count: int = 4,
    bank_word_bytes: int = DEFAULT_BANK_WORD_BYTES,
    local_latency_cycles: int = DEFAULT_LOCAL_LATENCY_CYCLES,
    external_latency_cycles: int = DEFAULT_EXTERNAL_LATENCY_CYCLES,
    external_bytes_per_cycle: int = DEFAULT_EXTERNAL_BYTES_PER_CYCLE,
) -> SharedMemoryResult:
    """Run synchronized copies of a trace on private scratchpads."""

    source_records = tuple(records)
    if not source_records:
        raise ValueError("a trace must contain at least one record")
    if core_count <= 0:
        raise ValueError("core_count must be positive")
    if scratchpad_bytes <= 0:
        raise ValueError("scratchpad_bytes must be positive")
    if bank_count <= 0:
        raise ValueError("bank_count must be positive")
    if bank_word_bytes <= 0:
        raise ValueError("bank_word_bytes must be positive")
    if local_latency_cycles <= 0:
        raise ValueError("local_latency_cycles must be positive")
    if external_latency_cycles <= 0:
        raise ValueError("external_latency_cycles must be positive")
    if external_bytes_per_cycle <= 0:
        raise ValueError("external_bytes_per_cycle must be positive")

    replicated = _replicate_trace(source_records, core_count)
    per_core_records = {
        core: tuple(record for record in replicated if record.core == core)
        for core in range(core_count)
    }
    working_set_by_core = {
        core: _range_bytes(_merged_ranges(per_core_records[core]))
        for core in range(core_count)
    }
    working_set_per_core = max(working_set_by_core.values())
    total_working_set = sum(working_set_by_core.values())
    total_requests = len(replicated)

    if working_set_per_core > scratchpad_bytes:
        return SharedMemoryResult(
            task=task,
            status="does_not_fit",
            core_count=core_count,
            scratchpad_bytes_per_core=scratchpad_bytes,
            total_scratchpad_bytes=core_count * scratchpad_bytes,
            bank_count=bank_count,
            bank_word_bytes=bank_word_bytes,
            local_latency_cycles=local_latency_cycles,
            external_latency_cycles=external_latency_cycles,
            external_bytes_per_cycle=external_bytes_per_cycle,
            requests=total_requests,
            working_set_bytes_per_core=working_set_per_core,
            total_working_set_bytes=total_working_set,
            preload_requests=0,
            drain_requests=0,
            external_read_bytes=0,
            external_write_bytes=0,
            external_bytes=0,
            external_wait_cycles=0,
            external_service_cycles=0,
            local_conflict_steps=0,
            local_collision_pairs=0,
            local_wait_cycles=0,
            local_stalled_requests=0,
            system_completion_cycle=-1,
            total_core_idle_cycles=0,
            max_core_idle_cycles=0,
        )

    external = SharedExternalMemory(
        latency_cycles=external_latency_cycles,
        bytes_per_cycle=external_bytes_per_cycle,
    )
    read_ranges = {
        core: _merged_ranges(
            record
            for record in per_core_records[core]
            if record.operation == READ
        )
        for core in range(core_count)
    }
    write_ranges = {
        core: _merged_ranges(
            record
            for record in per_core_records[core]
            if record.operation == "write"
        )
        for core in range(core_count)
    }

    preload_complete = {core: 0 for core in range(core_count)}
    preload_requests = 0
    external_read_bytes = 0
    max_preload_ranges = max(len(ranges) for ranges in read_ranges.values())
    for range_index in range(max_preload_ranges):
        for core in range(core_count):
            if range_index >= len(read_ranges[core]):
                continue
            start, end = read_ranges[core][range_index]
            request = external.schedule(
                core=core,
                operation=READ,
                bytes_count=end - start,
                ready_cycle=0,
            )
            preload_complete[core] = request.completion_cycle
            preload_requests += 1
            external_read_bytes += end - start

    local_results = {}
    compute_complete = {}
    local_conflict_steps = 0
    local_collision_pairs = 0
    local_wait_cycles = 0
    local_stalled_requests = 0
    for core in range(core_count):
        local_result = simulate_cycle_trace(
            task,
            per_core_records[core],
            scratchpad_bytes=scratchpad_bytes,
            bank_count=bank_count,
            bank_word_bytes=bank_word_bytes,
            request_latency_cycles=local_latency_cycles,
        )
        local_results[core] = local_result
        compute_complete[core] = preload_complete[core] + local_result.completion_cycle
        local_conflict_steps += local_result.conflict_steps
        local_collision_pairs += local_result.collision_pairs
        local_wait_cycles += local_result.total_wait_cycles
        local_stalled_requests += local_result.stalled_requests

    drain_complete = {}
    drain_requests = 0
    external_write_bytes = 0
    for core in sorted(range(core_count), key=lambda item: (compute_complete[item], item)):
        ready_cycle = compute_complete[core]
        for start, end in write_ranges[core]:
            request = external.schedule(
                core=core,
                operation="write",
                bytes_count=end - start,
                ready_cycle=ready_cycle,
            )
            ready_cycle = request.completion_cycle
            drain_requests += 1
            external_write_bytes += end - start
        drain_complete[core] = ready_cycle

    core_idle_cycles = {
        core: (
            preload_complete[core]
            + local_results[core].total_wait_cycles
            + max(0, drain_complete[core] - compute_complete[core])
        )
        for core in range(core_count)
    }
    return SharedMemoryResult(
        task=task,
        status="fits",
        core_count=core_count,
        scratchpad_bytes_per_core=scratchpad_bytes,
        total_scratchpad_bytes=core_count * scratchpad_bytes,
        bank_count=bank_count,
        bank_word_bytes=bank_word_bytes,
        local_latency_cycles=local_latency_cycles,
        external_latency_cycles=external_latency_cycles,
        external_bytes_per_cycle=external_bytes_per_cycle,
        requests=total_requests,
        working_set_bytes_per_core=working_set_per_core,
        total_working_set_bytes=total_working_set,
        preload_requests=preload_requests,
        drain_requests=drain_requests,
        external_read_bytes=external_read_bytes,
        external_write_bytes=external_write_bytes,
        external_bytes=external_read_bytes + external_write_bytes,
        external_wait_cycles=external.wait_cycles,
        external_service_cycles=external.service_cycles,
        local_conflict_steps=local_conflict_steps,
        local_collision_pairs=local_collision_pairs,
        local_wait_cycles=local_wait_cycles,
        local_stalled_requests=local_stalled_requests,
        system_completion_cycle=max(drain_complete.values()),
        total_core_idle_cycles=sum(core_idle_cycles.values()),
        max_core_idle_cycles=max(core_idle_cycles.values()),
    )


REPORT_FIELDS = (
    "task",
    "status",
    "core_count",
    "scratchpad_bytes_per_core",
    "total_scratchpad_bytes",
    "bank_count",
    "bank_word_bytes",
    "local_latency_cycles",
    "external_latency_cycles",
    "external_bytes_per_cycle",
    "requests",
    "working_set_bytes_per_core",
    "total_working_set_bytes",
    "preload_requests",
    "drain_requests",
    "external_read_bytes",
    "external_write_bytes",
    "external_bytes",
    "external_wait_cycles",
    "external_service_cycles",
    "local_conflict_steps",
    "local_collision_pairs",
    "local_wait_cycles",
    "local_stalled_requests",
    "system_completion_cycle",
    "total_core_idle_cycles",
    "max_core_idle_cycles",
)


def _row(result: SharedMemoryResult) -> dict[str, object]:
    return {field: getattr(result, field) for field in REPORT_FIELDS}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the shared-external-memory Version 1 model."
    )
    parser.add_argument("--results-dir", type=Path, default=Path("memory/results"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("memory/results/shared_memory_cores.csv"),
    )
    parser.add_argument("--core-counts", type=int, nargs="+", default=list(DEFAULT_CORE_COUNTS))
    parser.add_argument("--bank-counts", type=int, nargs="+", default=list(DEFAULT_BANK_COUNTS))
    parser.add_argument("--scratchpad-bytes", type=int, default=DEFAULT_SCRATCHPAD_BYTES)
    parser.add_argument("--bank-word-bytes", type=int, default=DEFAULT_BANK_WORD_BYTES)
    parser.add_argument("--local-latency-cycles", type=int, default=DEFAULT_LOCAL_LATENCY_CYCLES)
    parser.add_argument("--external-latency-cycles", type=int, default=DEFAULT_EXTERNAL_LATENCY_CYCLES)
    parser.add_argument("--external-bytes-per-cycle", type=int, default=DEFAULT_EXTERNAL_BYTES_PER_CYCLE)
    args = parser.parse_args()

    values = args.core_counts + args.bank_counts + [
        args.scratchpad_bytes,
        args.bank_word_bytes,
        args.local_latency_cycles,
        args.external_latency_cycles,
        args.external_bytes_per_cycle,
    ]
    if any(value <= 0 for value in values):
        parser.error("all configuration values must be positive")

    output_path = args.output.resolve()
    results: list[SharedMemoryResult] = []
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
        for core_count in args.core_counts:
            for bank_count in args.bank_counts:
                results.append(
                    simulate_shared_memory(
                        records[0].task,
                        records,
                        core_count=core_count,
                        scratchpad_bytes=args.scratchpad_bytes,
                        bank_count=bank_count,
                        bank_word_bytes=args.bank_word_bytes,
                        local_latency_cycles=args.local_latency_cycles,
                        external_latency_cycles=args.external_latency_cycles,
                        external_bytes_per_cycle=args.external_bytes_per_cycle,
                    )
                )
        trace_count += 1

    if not results:
        parser.error(f"no memory trace CSV files found in {args.results_dir}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=REPORT_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(_row(result) for result in results)

    print(f"Simulated traces: {trace_count}")
    print(f"Core counts: {args.core_counts}")
    print(f"Bank counts: {args.bank_counts}")
    print(f"Scratchpad per core: {args.scratchpad_bytes} bytes")
    print(f"External bytes per cycle: {args.external_bytes_per_cycle}")
    print(f"Shared-memory report: {args.output}")


if __name__ == "__main__":
    main()
