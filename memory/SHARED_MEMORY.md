# Version 1: private scratchpads and one shared external memory

This model keeps the current decision of 16 KiB per core and adds the missing
shared external-memory behaviour.

Each core has:

```text
16 KiB private scratchpad
4 private banks by default
32-bit bank words
```

All cores share one external memory service.

## Order of work

1. Every core loads its unique read ranges through the shared external memory.
2. The core computes using its private banked scratchpad.
3. Same-bank local requests are serialized.
4. Each core writes its unique changed ranges back through shared memory.

The external service is intentionally simple:

```text
one shared queue
one request stream
4 bytes transferred per cycle by default
1 cycle request latency by default
```

These values are parameters, not final hardware specifications.

## Run the model

```bash
python3 -m unittest discover -s memory/tests -p 'test_*.py' -v
python3 -m memory.tools.shared_memory_simulator
```

The default run tests 8 cores and 4, 8, 16 and 32 private banks. The report is
written to:

```text
memory/results/shared_memory_cores.csv
```

Change the experiment parameters with:

```bash
python3 -m memory.tools.shared_memory_simulator \
  --core-counts 1 2 4 8 \
  --bank-counts 4 8 16 32 \
  --scratchpad-bytes 16384 \
  --external-latency-cycles 10 \
  --external-bytes-per-cycle 16
```

## What this model does not include yet

- AXI or TL-UL transactions;
- a real round-robin RTL arbiter;
- DMA descriptors;
- cache hits or misses;
- workload partitioning between cores;
- external-memory bursts or banks;
- branch prediction or prefetching.

The cores currently run synchronized copies of each recorded trace. This is a
stress test for the memory system, not the final G-One scheduler.
