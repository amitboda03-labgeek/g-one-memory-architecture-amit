# Bank and core-count sweep

This sweep keeps the scratchpad at 16 KiB per core and runs synchronized copies
of each recorded kernel on different core counts.

The default experiment compares:

```text
core counts: 1, 2, 4, 8
bank counts: 1, 2, 4, 8, 16, 32
```

Run it with:

```bash
python3 -m unittest discover -s memory/tests -p 'test_*.py' -v
python3 -m memory.tools.sweep
```

The result is written to:

```text
memory/results/bank_core_sweep.csv
```

Each kernel trace is copied to every simulated core. All copies start at the
same logical step. This is a synchronized stress test, not a model of how the
work should be divided between cores.

Each core has its own banks, so cores do not contend with one another in this
version. More cores increase total requests and total local scratchpad
capacity, while the per-core completion time remains the main comparison.

The shared external memory used to load and drain the scratchpads is not yet
cycle-modelled. Therefore, `best_for_core_count` means best for this private
banked-scratchpad model, not the final G-One system.

The best row is selected by:

1. lowest completion cycle;
2. lowest total wait cycles;
3. lowest bank count when the first two values tie.
