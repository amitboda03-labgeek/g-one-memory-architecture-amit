"""Per-core L1 instruction/data cache model for the recorded workloads."""

from __future__ import annotations

import argparse
import csv
import heapq
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from memory.tools.recorder import AccessRecord, READ, WRITE, records_from_csv
from memory.tools.shared_memory_simulator import SharedExternalMemory


DEFAULT_CORE_COUNTS = (8,)
DEFAULT_ASSOCIATIVITIES = (1, 2, 4)
DEFAULT_L1I_BYTES = 8 * 1024
DEFAULT_L1D_BYTES = 8 * 1024
DEFAULT_LINE_BYTES = 32
DEFAULT_INSTRUCTION_FOOTPRINT_BYTES = 256
DEFAULT_EXTERNAL_LATENCY_CYCLES = 1
DEFAULT_EXTERNAL_BYTES_PER_CYCLE = 4
DEFAULT_CACHE_LATENCY_CYCLES = 1
DEFAULT_BANK_COUNT_FOR_REPORT = 4
DEFAULT_BANK_WORD_BYTES = 4
INSTRUCTION_BASE_ADDRESS = 0x100000
INSTRUCTION_CORE_STRIDE = 0x10000


@dataclass
class _CacheLine:
    tag: int
    last_used: int


class SetAssociativeCache:
    """Small LRU set-associative cache used by the Python model."""

    def __init__(self, capacity_bytes: int, line_bytes: int, associativity: int):
        if capacity_bytes <= 0 or line_bytes <= 0 or associativity <= 0:
            raise ValueError("cache parameters must be positive")
        if capacity_bytes % (line_bytes * associativity) != 0:
            raise ValueError("capacity must divide into complete cache sets")
        self.capacity_bytes = capacity_bytes
        self.line_bytes = line_bytes
        self.associativity = associativity
        self.set_count = capacity_bytes // (line_bytes * associativity)
        self._sets: list[list[_CacheLine]] = [
            [] for _ in range(self.set_count)
        ]
        self._clock = 0
        self.hits = 0
        self.misses = 0

    def _location(self, address: int) -> tuple[int, int]:
        line_address = address // self.line_bytes
        return line_address % self.set_count, line_address // self.set_count

    def access(self, address: int) -> bool:
        """Return whether the address hit, then update the cache state."""

        set_index, tag = self._location(address)
        self._clock += 1
        cache_set = self._sets[set_index]
        for line in cache_set:
            if line.tag == tag:
                line.last_used = self._clock
                self.hits += 1
                return True

        self.misses += 1
        new_line = _CacheLine(tag=tag, last_used=self._clock)
        if len(cache_set) >= self.associativity:
            least_recent = min(
                range(len(cache_set)),
                key=lambda index: cache_set[index].last_used,
            )
            cache_set[least_recent] = new_line
        else:
            cache_set.append(new_line)
        return False


@dataclass(frozen=True)
class _CacheEvent:
    step: int
    sequence: int
    kind: str
    operation: str
    address: int
    bytes: int


@dataclass(frozen=True)
class CacheSimulationResult:
    task: str
    status: str
    core_count: int
    l1i_bytes: int
    l1d_bytes: int
    line_bytes: int
    associativity: int
    instruction_footprint_bytes: int
    cache_latency_cycles: int
    external_latency_cycles: int
    external_bytes_per_cycle: int
    instruction_fetches: int
    data_accesses: int
    instruction_hits: int
    instruction_misses: int
    data_hits: int
    data_misses: int
    external_read_requests: int
    external_write_requests: int
    external_read_bytes: int
    external_write_bytes: int
    external_bytes: int
    bank_conflict_pairs: int
    core_issue_wait_cycles: int
    core_idle_cycles: int
    max_core_idle_cycles: int
    external_wait_cycles: int
    system_completion_cycle: int


def _replicate_records(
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


def _events_for_core(
    records: Sequence[AccessRecord],
    *,
    core: int,
    instruction_footprint_bytes: int,
) -> tuple[_CacheEvent, ...]:
    events: list[_CacheEvent] = []
    instruction_words = instruction_footprint_bytes // 4
    instruction_steps = sorted({record.step for record in records})
    sequence = 0
    for step in instruction_steps:
        instruction_word = step % instruction_words
        events.append(
            _CacheEvent(
                step=step,
                sequence=sequence,
                kind="instruction",
                operation=READ,
                address=(
                    INSTRUCTION_BASE_ADDRESS
                    + core * INSTRUCTION_CORE_STRIDE
                    + instruction_word * 4
                ),
                bytes=4,
            )
        )
        sequence += 1

    for record in records:
        events.append(
            _CacheEvent(
                step=record.step,
                sequence=sequence,
                kind="data",
                operation=record.operation,
                address=record.address,
                bytes=record.bytes,
            )
        )
        sequence += 1

    return tuple(
        sorted(
            events,
            key=lambda event: (
                event.step,
                0 if event.kind == "instruction" else 1,
                event.sequence,
            ),
        )
    )


def _bank_conflict_pairs(
    records: Sequence[AccessRecord],
    *,
    bank_count: int,
    bank_word_bytes: int,
) -> int:
    requests: dict[tuple[int, int], Counter[int]] = defaultdict(Counter)
    for record in records:
        bank = (record.address // bank_word_bytes) % bank_count
        requests[(record.core, record.step)][bank] += 1
    return sum(
        count * (count - 1) // 2
        for bank_counts in requests.values()
        for count in bank_counts.values()
    )


def _schedule_external(
    external: SharedExternalMemory,
    *,
    core: int,
    operation: str,
    bytes_count: int,
    ready_cycle: int,
) -> int:
    request = external.schedule(
        core=core,
        operation=operation,
        bytes_count=bytes_count,
        ready_cycle=ready_cycle,
    )
    return request.completion_cycle


def simulate_cache_trace(
    task: str,
    records: Iterable[AccessRecord],
    *,
    core_count: int = 8,
    l1i_bytes: int = DEFAULT_L1I_BYTES,
    l1d_bytes: int = DEFAULT_L1D_BYTES,
    line_bytes: int = DEFAULT_LINE_BYTES,
    associativity: int = 1,
    instruction_footprint_bytes: int = DEFAULT_INSTRUCTION_FOOTPRINT_BYTES,
    cache_latency_cycles: int = DEFAULT_CACHE_LATENCY_CYCLES,
    external_latency_cycles: int = DEFAULT_EXTERNAL_LATENCY_CYCLES,
    external_bytes_per_cycle: int = DEFAULT_EXTERNAL_BYTES_PER_CYCLE,
    bank_count_for_report: int = DEFAULT_BANK_COUNT_FOR_REPORT,
    bank_word_bytes: int = DEFAULT_BANK_WORD_BYTES,
) -> CacheSimulationResult:
    """Replay data traces through private L1 I/D caches and shared memory."""

    source_records = tuple(records)
    if not source_records:
        raise ValueError("a trace must contain at least one record")
    if core_count <= 0 or associativity <= 0:
        raise ValueError("core_count and associativity must be positive")
    if line_bytes <= 0 or instruction_footprint_bytes < 4:
        raise ValueError("line must be positive and instruction footprint must be at least 4 bytes")
    if instruction_footprint_bytes % 4 != 0:
        raise ValueError("instruction footprint must contain whole words")
    if cache_latency_cycles <= 0 or external_latency_cycles <= 0:
        raise ValueError("latencies must be positive")
    if external_bytes_per_cycle <= 0:
        raise ValueError("external_bytes_per_cycle must be positive")

    data_records = _replicate_records(source_records, core_count)
    per_core_data = {
        core: tuple(record for record in data_records if record.core == core)
        for core in range(core_count)
    }
    instruction_caches = {
        core: SetAssociativeCache(l1i_bytes, line_bytes, associativity)
        for core in range(core_count)
    }
    data_caches = {
        core: SetAssociativeCache(l1d_bytes, line_bytes, associativity)
        for core in range(core_count)
    }
    events = {
        core: _events_for_core(
            per_core_data[core],
            core=core,
            instruction_footprint_bytes=instruction_footprint_bytes,
        )
        for core in range(core_count)
    }
    core_available = {core: 0 for core in range(core_count)}
    core_issue_wait = {core: 0 for core in range(core_count)}
    core_idle = {core: 0 for core in range(core_count)}
    heap: list[tuple[int, int, int]] = []
    for core in range(core_count):
        if events[core]:
            heapq.heappush(heap, (events[core][0].step, core, 0))

    external = SharedExternalMemory(
        latency_cycles=external_latency_cycles,
        bytes_per_cycle=external_bytes_per_cycle,
    )
    instruction_fetches = 0
    data_accesses = 0
    while heap:
        _, core, event_index = heapq.heappop(heap)
        event = events[core][event_index]
        issue_cycle = max(event.step, core_available[core])
        core_issue_wait[core] += issue_cycle - event.step

        if event.kind == "instruction":
            instruction_fetches += 1
            hit = instruction_caches[core].access(event.address)
            if hit:
                completion = issue_cycle + cache_latency_cycles
            else:
                completion = _schedule_external(
                    external,
                    core=core,
                    operation=READ,
                    bytes_count=line_bytes,
                    ready_cycle=issue_cycle,
                ) + cache_latency_cycles
        else:
            data_accesses += 1
            hit = data_caches[core].access(event.address)
            if hit:
                completion = issue_cycle + cache_latency_cycles
            else:
                completion = _schedule_external(
                    external,
                    core=core,
                    operation=READ,
                    bytes_count=line_bytes,
                    ready_cycle=issue_cycle,
                ) + cache_latency_cycles

            if event.operation == WRITE:
                # Initial policy: write-through and write-allocate.
                completion = _schedule_external(
                    external,
                    core=core,
                    operation=WRITE,
                    bytes_count=event.bytes,
                    ready_cycle=completion,
                ) + cache_latency_cycles

        core_available[core] = completion
        # The core is blocked by this request until its completion. This is
        # counted once per request, unlike the issue delay above, whose
        # intervals can overlap for several queued requests.
        core_idle[core] += completion - issue_cycle
        next_index = event_index + 1
        if next_index < len(events[core]):
            next_event = events[core][next_index]
            heapq.heappush(
                heap,
                (max(next_event.step, core_available[core]), core, next_index),
            )

    instruction_hits = sum(cache.hits for cache in instruction_caches.values())
    instruction_misses = sum(cache.misses for cache in instruction_caches.values())
    data_hits = sum(cache.hits for cache in data_caches.values())
    data_misses = sum(cache.misses for cache in data_caches.values())
    read_requests = [request for request in external.requests if request.operation == READ]
    write_requests = [request for request in external.requests if request.operation == WRITE]
    return CacheSimulationResult(
        task=task,
        status="fits",
        core_count=core_count,
        l1i_bytes=l1i_bytes,
        l1d_bytes=l1d_bytes,
        line_bytes=line_bytes,
        associativity=associativity,
        instruction_footprint_bytes=instruction_footprint_bytes,
        cache_latency_cycles=cache_latency_cycles,
        external_latency_cycles=external_latency_cycles,
        external_bytes_per_cycle=external_bytes_per_cycle,
        instruction_fetches=instruction_fetches,
        data_accesses=data_accesses,
        instruction_hits=instruction_hits,
        instruction_misses=instruction_misses,
        data_hits=data_hits,
        data_misses=data_misses,
        external_read_requests=len(read_requests),
        external_write_requests=len(write_requests),
        external_read_bytes=sum(request.bytes for request in read_requests),
        external_write_bytes=sum(request.bytes for request in write_requests),
        external_bytes=sum(request.bytes for request in external.requests),
        bank_conflict_pairs=_bank_conflict_pairs(
            data_records,
            bank_count=bank_count_for_report,
            bank_word_bytes=bank_word_bytes,
        ),
        core_issue_wait_cycles=sum(core_issue_wait.values()),
        core_idle_cycles=sum(core_idle.values()),
        max_core_idle_cycles=max(core_idle.values()),
        external_wait_cycles=external.wait_cycles,
        system_completion_cycle=max(core_available.values()),
    )


REPORT_FIELDS = (
    "task", "status", "core_count", "l1i_bytes", "l1d_bytes", "line_bytes",
    "associativity", "instruction_footprint_bytes", "cache_latency_cycles",
    "external_latency_cycles", "external_bytes_per_cycle", "instruction_fetches",
    "data_accesses", "instruction_hits", "instruction_misses", "data_hits",
    "data_misses", "external_read_requests", "external_write_requests",
    "external_read_bytes", "external_write_bytes", "external_bytes",
    "bank_conflict_pairs", "core_issue_wait_cycles", "core_idle_cycles",
    "max_core_idle_cycles",
    "external_wait_cycles", "system_completion_cycle",
)


def _row(result: CacheSimulationResult) -> dict[str, object]:
    return {field: getattr(result, field) for field in REPORT_FIELDS}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run per-core L1 instruction/data cache comparisons."
    )
    parser.add_argument("--results-dir", type=Path, default=Path("memory/results"))
    parser.add_argument("--output", type=Path, default=Path("memory/results/l1_cache_comparison.csv"))
    parser.add_argument("--core-counts", type=int, nargs="+", default=list(DEFAULT_CORE_COUNTS))
    parser.add_argument("--associativities", type=int, nargs="+", default=list(DEFAULT_ASSOCIATIVITIES))
    parser.add_argument("--l1i-bytes", type=int, default=DEFAULT_L1I_BYTES)
    parser.add_argument("--l1d-bytes", type=int, default=DEFAULT_L1D_BYTES)
    parser.add_argument("--line-bytes", type=int, default=DEFAULT_LINE_BYTES)
    parser.add_argument("--instruction-footprint-bytes", type=int, default=DEFAULT_INSTRUCTION_FOOTPRINT_BYTES)
    parser.add_argument("--cache-latency-cycles", type=int, default=DEFAULT_CACHE_LATENCY_CYCLES)
    parser.add_argument("--external-latency-cycles", type=int, default=DEFAULT_EXTERNAL_LATENCY_CYCLES)
    parser.add_argument("--external-bytes-per-cycle", type=int, default=DEFAULT_EXTERNAL_BYTES_PER_CYCLE)
    args = parser.parse_args()

    values = args.core_counts + args.associativities + [
        args.l1i_bytes, args.l1d_bytes, args.line_bytes,
        args.instruction_footprint_bytes, args.cache_latency_cycles,
        args.external_latency_cycles, args.external_bytes_per_cycle,
    ]
    if any(value <= 0 for value in values):
        parser.error("all configuration values must be positive")

    output_path = args.output.resolve()
    results: list[CacheSimulationResult] = []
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
            for associativity in args.associativities:
                results.append(
                    simulate_cache_trace(
                        records[0].task, records,
                        core_count=core_count,
                        l1i_bytes=args.l1i_bytes,
                        l1d_bytes=args.l1d_bytes,
                        line_bytes=args.line_bytes,
                        associativity=associativity,
                        instruction_footprint_bytes=args.instruction_footprint_bytes,
                        cache_latency_cycles=args.cache_latency_cycles,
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
    print(f"Associativities: {args.associativities}")
    print(f"L1 instruction bytes per core: {args.l1i_bytes}")
    print(f"L1 data bytes per core: {args.l1d_bytes}")
    print(f"Cache line bytes: {args.line_bytes}")
    print(f"Cache report: {args.output}")


if __name__ == "__main__":
    main()
