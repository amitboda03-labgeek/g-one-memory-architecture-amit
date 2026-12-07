# G-One Memory Architecture Gem5 Simulation Report

## Purpose

This first simulation tests the memory traffic created by eight independent
G-One maths workers. It measures memory bandwidth, read latency and contention
when all workers use one shared memory path.

## Setup

- 8 synthetic memory workers
- 64-byte memory requests
- 64 MiB simple memory
- 50 ns configured memory latency
- 8 GiB/s configured memory bandwidth
- 75% reads and 25% writes
- no cache hierarchy, so requests go directly to the shared memory path
- 50 microseconds of simulated time

This is a memory traffic test. It does not run the complete G-One processor or
the actual mathematical calculations yet.

## Results

| Measurement | Result |
|---|---:|
| Simulated time | 50 microseconds |
| Workers | 8 |
| Read requests | 5,128 |
| Write requests | 1,575 |
| Data read | 328,192 bytes |
| Data written | 100,800 bytes |
| Total bandwidth | 7.99 GiB/s |
| Average read latency | approximately 86.5 ns |
| Cache snoops | 0 |

The requested bandwidth was 8 workers multiplied by 1 GiB/s, which equals 8
GiB/s. The measured bandwidth was approximately 7.99 GiB/s, so the simple
memory almost reached the requested bandwidth.

The retry statistics show that workers sometimes had to wait because the
shared memory path was busy. This is the contention that a banked memory
system should reduce.

## Limitations

This baseline does not yet show actual G-One mathematical correctness, FPGA
timing, double buffering, or custom scratchpad behaviour. The next test is to
implement the banked memory and compare its latency, bandwidth and retry
statistics against this baseline.
