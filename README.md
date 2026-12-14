# Gem5 memory experiments

This is the first implementation for the G-One memory architecture work.
It tests the memory traffic before adding a custom banked memory component.

The test has eight synthetic workers. They all send requests through one
shared memory path, which lets us change one thing at a time and observe:

- whether the memory latency makes workers wait;
- whether the requested total bandwidth can be sustained;
- what happens when all eight workers request data together;
- how a contiguous, attention-shaped strided, or random access pattern
  changes the result.

The attention profile uses the dimensions from the Transformer reference:
8 heads, 64 values per head, 32-bit values. One head row is 256 bytes and a
full 512-value model row is 2048 bytes. It is still a memory traffic model,
not a complete attention implementation.

## Run the first test

Build Gem5 separately and point `GEM5_ROOT` at that checkout:

```sh
GEM5_ROOT=/path/to/gem5
$GEM5_ROOT/build/X86/gem5.opt \
  -d gem5_out/attention-8cores \
  gem5_experiments/memory_traffic.py \
  --profile attention
```

The output directory contains Gem5's `stats.txt`. The same script can run the
other first tests:

```sh
$GEM5_ROOT/build/X86/gem5.opt -d gem5_out/stream-8cores \
  gem5_experiments/memory_traffic.py --profile stream

$GEM5_ROOT/build/X86/gem5.opt -d gem5_out/scatter-8cores \
  gem5_experiments/memory_traffic.py --profile scatter
```

To test the effect of changing one memory property:

```sh
$GEM5_ROOT/build/X86/gem5.opt -d gem5_out/slow-memory \
  gem5_experiments/memory_traffic.py \
  --profile attention --latency 100ns --bandwidth 4GiB/s
```

The first multi-bank comparison uses Gem5's eight-channel HBM2 stack. It keeps
the same workers and access profile, but changes the memory organization:

```sh
$GEM5_ROOT/build/X86/gem5.opt -d gem5_out/attention-hbm \
  gem5_experiments/memory_traffic.py \
  --profile attention --memory-model hbm
```

Keep the profile, number of cores, request size and duration fixed when
comparing two memory designs. Change only the memory design parameter first.

## Phase 2.1: calculated memory records

The Gem5 experiments above are the first `[simulated]` baseline. They use
selected traffic patterns. The `memory/` directory records accesses from
actual test kernels before choosing bank count, memory size or architecture.

Run the first recorder pass:

```sh
python3 -m unittest discover -s memory/tests -p 'test_*.py' -v
python3 -m memory.kernels.matmul_16x16
```

The naive 16 x 16 matrix multiplication passes when it records 8,192 reads,
256 writes, and produces the same result as NumPy. This output is labelled
`[calculated]`; it is not an FPGA measurement yet.

The next recorded kernel is a 16 x 16 heat-spreading update. It uses a
double-buffered five-point stencil, records 1,040 reads and 256 writes, and
compares its output with a NumPy reference.

The following recorded kernel checks two touching circular objects. It reads
their positions and radii, writes one contact flag, and records 6 reads and
1 write. Its output is also checked against a reference calculation.

The next recorded kernel is a direct 32-point Fourier transform. It records
2,048 reads and 32 writes, and compares its complex output with NumPy.

The following recorded kernel is one Runge-Kutta spring step. It records the
state, spring parameters, intermediate scratch stages and final state, with
19 reads and 10 writes checked against an analytical reference.

The final listed kernel estimates pi from 1,024 repeatable random samples. It
records 2,048 reads and 1 write, and checks the estimate against NumPy.

The six traces are analyzed by `memory/tools/analyze.py`. The report calculates
bytes per logical step, working-set size, bandwidth at an explicit assumed
step rate, and simple bank-conflict and stall estimates for 8, 16 and 32
banks. These results are `[calculated]`, not FPGA measurements.

The detailed report from the Fourier test onward is in
`memory/PHASE_2_FROM_FOURIER_REPORT.md`.

The first memory-structure comparison is now available in
`memory/STRUCTURES.md`. It compares a register-only baseline with a per-core
scratchpad using the same recorded traces.

The first cycle-level scratchpad replay is also available in
`memory/tools/cycle_simulator.py`. It keeps 16 KiB per core, uses four 32-bit
banks, and reports waiting caused by same-bank requests.

The bank/core sweep is available in `memory/tools/sweep.py`. It tests 1, 2, 4,
8, 16 and 32 banks with 1, 2, 4 and 8 synchronized cores while keeping 16
KiB per core.

The shared external-memory Version 1 model is in
`memory/tools/shared_memory_simulator.py`. It keeps 16 KiB per core and makes
the cores share one external-memory service during preload and write-back.

The per-core L1 cache comparison is now in
`memory/tools/cache_simulator.py`. It replays the same six recorded traces
through private 8 KiB instruction and 8 KiB data caches for each core, using
direct-mapped, 2-way and 4-way associativity. The current kernel traces do
not contain instruction addresses, so the instruction-cache stream is
explicitly synthetic until real instruction traces are available. The report
is written to `memory/results/l1_cache_comparison.csv`, with the design and
metric definitions in `memory/CACHES.md`.
