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
