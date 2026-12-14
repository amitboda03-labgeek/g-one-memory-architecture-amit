# Phase 2 memory records

The Gem5 work is the first `[simulated]` baseline. It used a selected traffic
pattern, so it does not yet tell us what the real G-One test kernels access.

This recorder is the next step. It records each memory access made by a test
kernel before we choose the memory size, number of banks or memory
architecture.

Each CSV row contains:

```text
step,task,core,operation,address,bytes
```

The address is a byte address. The first kernel uses 32-bit integers, so every
matrix element access is 4 bytes.

## Phase 2.1 pass test

Run the tests:

```bash
python3 -m unittest discover -s memory/tests -p 'test_*.py' -v
python3 -m memory.kernels.matmul_16x16
```

The naive 16 x 16 matrix multiplication must produce:

```text
8192 reads from A and B
256 writes to C
33792 total bytes moved
```

The result is also compared with the NumPy reference. The successful output is
labelled `[calculated]` because it comes from the Python kernel and recorder,
not from a Gem5 timing simulation or an FPGA measurement.

The generated record is:

```text
memory/results/matmul_16x16.csv
```

## Next recorded kernel: heat spreading

The heat test uses a 16 x 16 grid with one hot centre cell. It performs one
double-buffered update. Boundary cells are copied to the next buffer and
interior cells use a five-point stencil: centre, north, south, west and east.

Run it with:

```bash
python3 -m unittest discover -s memory/tests -p 'test_*.py' -v
python3 -m memory.kernels.heat_spreading
```

The trace contains 60 boundary reads, 980 stencil reads and 256 writes. The
total is 1040 reads, 256 writes and 5184 bytes moved. The output is compared
with a NumPy reference and labelled `[calculated]` when it passes.

The generated record is:

```text
memory/results/heat_spreading.csv
```

## Next recorded kernel: two objects touching

The contact test stores two circular objects as `x`, `y` and `radius`
float32 values. Object A is at `(0, 0)` with radius `1`, and object B is at
`(2, 0)` with radius `1`, so they touch exactly. The kernel reads both object
states, checks whether the centre distance is less than or equal to the sum
of the radii, and writes one int32 contact flag.

Run it with:

```bash
python3 -m unittest discover -s memory/tests -p 'test_*.py' -v
python3 -m memory.kernels.two_objects_touching
```

The trace contains 6 reads and 1 write, for 28 total bytes moved. This is a
contact-detection test only; collision response and movement are not included
yet.

The generated record is:

```text
memory/results/two_objects_touching.csv
```

## Next recorded kernel: 32-point Fourier transform

The Fourier test uses a direct 32-point DFT. Each complex value is stored as
`complex64`, which takes 8 bytes. For every one of the 32 output frequencies,
the kernel reads all 32 input values and the matching 32 roots of unity, then
writes one output value.

Run it with:

```bash
python3 -m unittest discover -s memory/tests -p 'test_*.py' -v
python3 -m memory.kernels.fourier_32_point
```

The trace contains 2048 reads and 32 writes, for 16640 total bytes moved.
The result is compared with `numpy.fft.fft` and labelled `[calculated]` when
it passes. This is a direct DFT first; an optimized FFT can be added later if
the G-One implementation requires that access pattern.

The generated record is:

```text
memory/results/fourier_32_point.csv
```

## Next recorded kernel: Runge-Kutta spring calculation

The spring test uses one one-dimensional mass-spring system. Its state is
position and velocity. One classical RK4 step is calculated using stiffness,
mass and time-step parameters. The four intermediate RK4 stages are stored in
a recorded scratch buffer so their reads and writes appear in the trace.

Run it with:

```bash
python3 -m unittest discover -s memory/tests -p 'test_*.py' -v
python3 -m memory.kernels.runge_kutta_spring
```

The trace contains 19 reads and 10 writes, for 116 total bytes moved. The
result is compared with the analytical NumPy reference for the spring and is
labelled `[calculated]` when it passes.

The generated record is:

```text
memory/results/runge_kutta_spring.csv
```

## Next recorded kernel: random sampling for pi

The pi test uses 1024 repeatable random `(x, y)` samples. For each sample,
the kernel reads `x` and `y`, checks whether the point is inside the unit
circle, and keeps the count locally. At the end it writes one float32 estimate
of pi. The random input is generated before the recorded kernel starts.

Run it with:

```bash
python3 -m unittest discover -s memory/tests -p 'test_*.py' -v
python3 -m memory.kernels.random_sampling_pi
```

The trace contains 2048 reads and 1 write, for 8196 total bytes moved. The
estimate is compared with the NumPy reference and labelled `[calculated]`
when it passes.

The generated record is:

```text
memory/results/random_sampling_pi.csv
```

## Analysis of all recorded kernels

The listed kernel records are now complete. The analysis tool reads every
kernel CSV and calculates bytes per logical step, working-set size, required
bandwidth at an assumed step rate, bank collisions and estimated excess stall
cycles for 8, 16 and 32 banks.

Run it with:

```bash
python3 -m unittest discover -s memory/tests -p 'test_*.py' -v
python3 -m memory.tools.analyze
```

The report is written to:

```text
memory/results/memory_analysis.csv
```

The first report assumes 1,000,000 logical steps per second and 4-byte bank
word granularity. These are explicit modelling assumptions and can be changed
on the command line. The results are `[calculated]`, not FPGA measurements.

## First memory structure comparison

The next comparison starts with the two structures requested by the team:

```text
register-only baseline
per-core scratchpad
```

Run it with:

```bash
python3 -m unittest discover -s memory/tests -p 'test_*.py' -v
python3 -m memory.tools.structures
```

The result is written to:

```text
memory/results/structure_comparison.csv
```

The model uses a 16 KiB scratchpad per core by default. This is only a traffic
comparison. Caches, AXI, TL-UL and FPGA RTL come after this baseline.

The next cycle-level replay keeps the same 16 KiB per-core setting and models
four 32-bit banks. Run it with:

```bash
python3 -m memory.tools.cycle_simulator
```

Its report is written to:

```text
memory/results/cycle_scratchpad.csv
```

To test multiple bank counts and synchronized core counts while keeping 16 KiB
per core:

```bash
python3 -m memory.tools.sweep
```

The default sweep tests 1, 2, 4, 8, 16 and 32 banks with 1, 2, 4 and 8
cores. The result is written to:

```text
memory/results/bank_core_sweep.csv
```

The shared external-memory Version 1 model is now also available. It keeps 16
KiB per core, gives every core private banks, and makes all cores share one
external-memory service during preload and write-back:

```bash
python3 -m memory.tools.shared_memory_simulator
```

The report is written to:

```text
memory/results/shared_memory_cores.csv
```

## Per-core L1 cache comparison

The next model follows the implementation plan: each core has a private L1
instruction cache and a private L1 data cache, while all cores use one shared
external memory service. The default total L1 capacity is 16 KiB per core,
split into 8 KiB instruction and 8 KiB data caches. The same six recorded
traces are replayed with direct-mapped, 2-way and 4-way caches.

Run it with:

```bash
python3 -m memory.tools.cache_simulator
```

The report is written to:

```text
memory/results/l1_cache_comparison.csv
```

The current kernel traces record data only. The cache model therefore adds a
small synthetic instruction stream so the instruction-cache path can be
exercised. Instruction-cache results are assumptions until real instruction
traces exist. The model has no prefetching, coherence, AXI, TL-UL or FPGA RTL
yet; it is the `[calculated]` comparison before those implementation choices.

The cache design and report columns are described in:

```text
memory/CACHES.md
```
