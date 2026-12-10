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

The next kernels will use the same record format. After their records exist,
we can calculate working-set size, bytes per step, bandwidth, bank collisions
and estimated stall cycles for 8, 16 and 32 banks.
