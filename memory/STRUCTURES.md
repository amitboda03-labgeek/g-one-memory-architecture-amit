# First memory structure comparison

This is the first software model of the structures requested by the team
head. It uses the existing CSV traces. It is for traffic comparison and is
not AXI or TL-UL RTL yet.

## Version 0: register-only baseline

Every recorded access goes to the one external memory.

```text
registers -> external memory
```

This gives the baseline external traffic. There is no data cache and no
scratchpad in this version.

## Version 1: per-core scratchpad

Each core has a private scratchpad. The first model assumes:

1. data read by the kernel is loaded once from external memory;
2. the kernel then reads and writes the data locally;
3. unique written data is written back once at the end.

```text
registers -> per-core scratchpad -> external memory
```

The scratchpad is software-managed. This first model does not yet implement
DMA, tiling, eviction or a bus protocol. It only checks whether the working
set fits and how much external traffic could be removed if it fits.

The default test capacity is 16 KiB per core. It can be changed:

```bash
python3 -m memory.tools.structures --scratchpad-bytes 4096
```

## Run the comparison

```bash
python3 -m unittest discover -s memory/tests -p 'test_*.py' -v
python3 -m memory.tools.structures
```

The report is written to:

```text
memory/results/structure_comparison.csv
```

The comparison reports external bytes, external request count, scratchpad
status and estimated traffic reduction for every recorded kernel.

## Important limitation

The scratchpad result is a preload-and-drain model. It is a lower-level traffic
estimate, not a cycle-accurate performance result. The next version needs a
real data-movement schedule and then a bus model.

## Cycle-level scratchpad replay

The next model is now available:

```bash
python3 -m unittest discover -s memory/tests -p 'test_*.py' -v
python3 -m memory.tools.cycle_simulator
```

It keeps a 16 KiB scratchpad for every core and uses four 32-bit banks by
default. A request arrives at its recorder step. Each bank serves one request
per cycle. Two requests to the same bank are serialized; requests to different
banks can run in parallel.

The report is written to:

```text
memory/results/cycle_scratchpad.csv
```

This is still a Python model. It does not yet implement a real crossbar,
round-robin hardware arbiter, DMA, AXI, TL-UL or SystemVerilog.
