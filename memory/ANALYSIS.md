# Memory trace analysis

The recorder has now produced one CSV trace for each listed test kernel. This
analysis reads those traces before a bank count or final memory architecture
is selected.

Run it with:

```bash
python3 -m unittest discover -s memory/tests -p 'test_*.py' -v
python3 -m memory.tools.analyze
```

The report is written to:

```text
memory/results/memory_analysis.csv
```

## What the columns mean

- `bytes_per_step`: total read and write bytes divided by the number of
  logical recorder steps. A recorder step is an ordering label, not a real
  hardware clock cycle.
- `working_set_bytes`: unique byte ranges touched by the trace. This is an
  estimate of the data that must be available for that kernel.
- `required_bandwidth_bytes_per_second`: `bytes_per_step` multiplied by the
  assumed logical step rate. The default is 1,000,000 steps per second and is
  a modelling assumption, not a measured clock rate.
- `bank_count`: the bank count being tested.
- `conflict_steps`: logical steps where two or more requests map to the same
  bank.
- `collision_pairs`: number of pairs of requests that map to the same bank
  during the same step.
- `excess_requests`: requests beyond the first request served by a bank in a
  step.
- `estimated_stall_cycles`: equal to `excess_requests` in this first simple
  model. It assumes one request per bank can be served per step.

The default bank map uses 4-byte words:

```text
bank = (address // 4) % bank_count
```

The 4-byte bank word and the 1,000,000 steps-per-second rate can be changed
when the team defines a more realistic memory timing model:

```bash
python3 -m memory.tools.analyze \
  --bank-granularity-bytes 32 \
  --steps-per-second 5000000
```

These results are still `[calculated]`. They are not FPGA measurements and
the stall estimate is not yet a Gem5 timing result.
