# G-One memory work report

## What this report covers

This report starts from the 32-point Fourier test and includes the Runge-Kutta
spring test, random sampling for pi and the analysis of all the memory traces.

The reason for doing this work is to understand what memory requests the
G-One math cores make before choosing memory size, bank count or a final
architecture.

The earlier Gem5 work is the first `[simulated]` baseline. These Python tests
produce `[calculated]` memory records from the actual test calculations.

## 1. 32-point Fourier test

### What was done

A direct 32-point Fourier transform was implemented.

For every output frequency it:

```text
reads all 32 input values
reads the matching Fourier twiddle values
multiplies and adds them
writes one output value
```

The values are `complex64`, so each value takes 8 bytes.

This is a direct DFT and not an optimized FFT. The plan only said 32-point
Fourier transform and did not specify FFT or DFT. The direct version was used
because the calculation and memory accesses are easier to follow and check.

### Why it was done

Fourier calculations repeatedly read input data and coefficient values. This
is a different memory pattern from matrix multiplication and heat spreading.
It shows repeated reads, coefficient reads and output writes.

### Result

```text
2048 reads
32 writes
16640 total bytes moved
Output matches NumPy
Result label: [calculated]
```

The working set is 768 bytes:

```text
256 bytes input
256 bytes twiddle values
256 bytes output
```

Files:

```text
memory/kernels/fourier_32_point.py
memory/tests/test_fourier_32_point.py
memory/results/fourier_32_point.csv
```

## 2. Runge-Kutta spring test

### What was done

A simple one-dimensional spring was implemented. The state has position and
velocity. The parameters are spring stiffness, mass and time step.

One classical RK4 step is calculated. RK4 uses four intermediate stages before
producing the next position and velocity.

The four intermediate stages were put into a recorded scratch buffer. This
means the temporary reads and writes appear in the memory trace instead of
being hidden as local Python variables.

### Why it was done

G-One is expected to work with physical values and repeated updates. A
Runge-Kutta calculation shows a small physical state, parameter reads,
temporary scratch data and final state writes.

### Result

```text
19 reads
10 writes
116 total bytes moved
Result matches the analytical spring reference
Result label: [calculated]
```

The working set is 60 bytes:

```text
8 bytes state
12 bytes parameters
32 bytes RK4 stages
8 bytes output state
```

Files:

```text
memory/kernels/runge_kutta_spring.py
memory/tests/test_runge_kutta_spring.py
memory/results/runge_kutta_spring.csv
```

## 3. Random sampling for pi

### What was done

1,024 repeatable random `(x, y)` points were created.

For every point the program reads `x` and `y`, checks whether:

```text
x² + y² <= 1
```

It keeps the inside-point count locally and writes one final pi estimate.
The random generator uses a fixed seed so the same trace is produced each
time.

### Why it was done

This gives a long stream of small input reads with very little output. It is a
different workload from the grid, matrix, Fourier and physical-state tests.

### Result

```text
2048 reads
1 write
8196 total bytes moved
Pi estimate: 3.21484375
Result matches the NumPy reference
Result label: [calculated]
```

The estimate is not exactly pi because only 1,024 samples are used. The check
is that the result matches the reference for the same samples.

The working set is 8,196 bytes:

```text
8192 bytes sample input
4 bytes result
```

Files:

```text
memory/kernels/random_sampling_pi.py
memory/tests/test_random_sampling_pi.py
memory/results/random_sampling_pi.csv
```

## 4. Analysis of all traces

After all six test kernels were recorded, an analysis tool was added. It reads
the CSV files and calculates:

```text
bytes per logical step
working-set size
required bandwidth
bank conflicts
estimated stall cycles for 8, 16 and 32 banks
```

The six traces are:

```text
matmul_16x16.csv
heat_spreading.csv
two_objects_touching.csv
fourier_32_point.csv
runge_kutta_spring.csv
random_sampling_pi.csv
```

Files:

```text
memory/tools/analyze.py
memory/tests/test_analysis.py
memory/ANALYSIS.md
memory/results/memory_analysis.csv
```

### Why the analysis was done

The memory architecture should not be chosen by guessing. The records now
show how much data each test moves and which addresses are requested together.
This gives a first comparison of 8, 16 and 32 banks before FPGA RTL is written.

## 5. How the analysis works

Bytes per logical step is:

```text
total bytes moved / number of logical recorder steps
```

The recorder step is only an ordering label. It is not yet a real hardware
clock cycle.

Working-set size counts unique byte ranges. If a value is read many times, it
is counted once in the working set but every read is counted in total traffic.

The first bandwidth report assumes:

```text
1,000,000 logical steps per second
```

The bandwidth calculation is:

```text
bytes per step × assumed steps per second
```

The first bank model uses 4-byte word granularity:

```text
bank = (address // 4) % number_of_banks
```

Two requests in the same logical step that map to the same bank are counted
as a conflict. The first stall estimate assumes one request per bank can be
served in one logical step. Extra requests are counted as estimated stalls.

These are calculated estimates. They are not FPGA measurements or Gem5 timing
results.

## 6. Current results

| Kernel | Total bytes | Working set | Bytes per step |
|---|---:|---:|---:|
| 16x16 matrix multiplication | 33792 | 3072 | 7.7647 |
| Heat spreading | 5184 | 2048 | 10.125 |
| Two objects touching | 28 | 28 | 14.0 |
| 32-point Fourier | 16640 | 768 | 15.7576 |
| Runge-Kutta spring | 116 | 60 | 11.6 |
| Random sampling for pi | 8196 | 8196 | 7.9961 |

Estimated stall counts from the first bank model:

| Kernel | 8 banks | 16 banks | 32 banks |
|---|---:|---:|---:|
| 16x16 matrix multiplication | 512 | 256 | 128 |
| Heat spreading | 392 | 392 | 196 |
| Two objects touching | 0 | 0 | 0 |
| 32-point Fourier | 512 | 320 | 192 |
| Runge-Kutta spring | 2 | 2 | 2 |
| Random sampling for pi | 0 | 0 | 0 |

## 7. What has been proven

```text
The recorder logs reads and writes.
Each kernel produces a CSV trace.
Each kernel has a numerical reference check.
All six listed kernels have been recorded.
Working-set and traffic calculations work.
The first 8, 16 and 32 bank comparison exists.
All eight tests pass together.
```

Current status:

```text
Gem5 baseline: [simulated]
Python kernel results: [calculated]
FPGA hardware: not measured yet
```

## 8. Limitations and next step

The final memory architecture has not been chosen yet.

The current limitations are:

- bandwidth uses an assumed step rate;
- bank mapping is a simple modulo calculation;
- stall cycles are not from a timing simulation;
- all traces currently use core 0;
- Fourier is a direct DFT, not an optimized FFT;
- the spring test is one simple RK4 step;
- the pi test uses 1,024 samples;
- no FPGA RTL has been built for this memory system.

The next step is to define the more realistic memory model: word size, bank
mapping, requests per bank per cycle, read and write latency, target step rate
and whether the buffers are scratchpad, cache or both. Then the same CSV traces
can be run through that model before FPGA RTL is started.
