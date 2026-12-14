# Per-core L1 cache model

This is the next software model after the register-only and scratchpad
comparisons. It is a timing-and-traffic model in Python. It is not FPGA RTL
and it does not yet contain an AXI or TL-UL interface.

## What is being compared

Every worker gets its own private instruction cache and private data cache.
All workers share one serialized external memory service.

The default configuration is:

```text
workers                         8
L1 instruction cache/core       8 KiB
L1 data cache/core               8 KiB
total L1 capacity/core         16 KiB
cache line                      32 bytes
associativity                   1-way, 2-way and 4-way
replacement                    LRU
data write policy               write-through, write-allocate
prefetching                     disabled
external memory                 one shared service
external latency                1 cycle
external transfer rate          4 bytes/cycle
```

The 1-way cache is the direct-mapped comparison. The 2-way and 4-way caches
are the two alternatives requested in the implementation plan. The capacity,
line size, worker count and external memory stay fixed while associativity
changes.

## Why the instruction accesses are marked synthetic

The Phase 2 CSV files currently contain data accesses made by the six Python
kernels. They do not contain the processor's instruction fetch addresses.
Therefore the model adds one instruction fetch for each logical trace step.
Those fetches loop through a 256-byte instruction footprint for each core.

This lets us exercise the instruction-cache path, but it is an assumption. It
must be replaced by real instruction traces when the actual G-One core or an
instruction-level simulator is available.

The data accesses are the recorded kernel accesses. Each cache is private, so
the same trace is replayed independently by every core. A data-cache miss
fetches one complete cache line from external memory. A write miss first
fetches the line, then the write is sent to external memory because this first
model uses write-through, write-allocate behavior.

## Run it

```bash
python3 -m memory.tools.cache_simulator
```

The output is:

```text
memory/results/l1_cache_comparison.csv
```

To test a different fixed cache size or line size:

```bash
python3 -m memory.tools.cache_simulator \
  --l1i-bytes 8192 \
  --l1d-bytes 8192 \
  --line-bytes 32 \
  --core-counts 8 \
  --associativities 1 2 4
```

## Meaning of the report

`instruction_hits` and `instruction_misses` show the synthetic instruction
cache behavior. `data_hits` and `data_misses` show reuse of the recorded kernel
data.

`external_read_bytes` includes instruction-line fills and data-line fills.
`external_write_bytes` is the write-through traffic. `external_bytes` is their
sum. A smaller value means less traffic reaches the shared external memory.

`external_wait_cycles` is the time external requests wait behind other cores
at the one shared memory service. `system_completion_cycle` is when the last
core finishes. `core_issue_wait_cycles` is the queueing delay before requests
can issue. `core_idle_cycles` is the sum of the actual request-blocked time,
counted once per request. Both are estimates, not hardware counters.

`bank_conflict_pairs` is kept as a reference metric from the original data
trace using four 32-bit banks. It is not yet a measurement of physical cache
bank timing. Cache-bank organization is a later model choice.

All values in this report are `[calculated]` software-model results. They are
not FPGA measurements.

## What this model does not contain yet

- RTL implementation of the cache;
- AXI or TL-UL transactions;
- instruction/data cache coherence;
- branch predictor timing;
- data prefetching;
- cache banking or bank arbitration;
- a real instruction trace;
- FPGA timing or resource measurements.

Those should be added only after the software comparison gives us a cache
configuration worth implementing.
