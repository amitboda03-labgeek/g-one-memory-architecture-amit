"""First G-One memory traffic experiment for Gem5.

This does not model the maths itself. It models the memory requests made by
the maths workers so we can measure latency, bandwidth and contention first.

The eight generator cores represent the eight independent G-One workers:

* ``linear`` is a contiguous tensor/grid stream.
* ``strided`` is a row/column style access pattern. The ``attention`` profile
  uses 8 heads, 64 values per head and 32-bit values, so one head row is
  64 * 4 = 256 bytes and one full model row is 512 * 4 = 2048 bytes.
* ``random`` is a simple gather/scatter stress case.

The traffic is connected through Gem5's NoCache hierarchy. This means the
requests from all workers reach the shared memory system instead of being
hidden by cache hits. The next step is to replace the single memory with a
banked/interleaved design and compare the same profiles.
"""

import argparse

from gem5.components.boards.test_board import TestBoard
from gem5.components.cachehierarchies.classic.no_cache import NoCache
from gem5.components.memory.hbm import HBM2Stack
from gem5.components.memory.simple import SingleChannelSimpleMemory
from gem5.components.processors.linear_generator import LinearGenerator
from gem5.components.processors.random_generator import RandomGenerator
from gem5.components.processors.strided_generator import StridedGenerator
from gem5.simulate.simulator import Simulator


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run a repeatable multi-worker Gem5 memory traffic test."
    )
    parser.add_argument(
        "--profile",
        choices=("stream", "attention", "scatter"),
        default="attention",
        help="Named access profile to run.",
    )
    parser.add_argument(
        "--pattern",
        choices=("linear", "strided", "random"),
        default=None,
        help="Override the pattern selected by --profile.",
    )
    parser.add_argument("--cores", type=int, default=8)
    parser.add_argument("--duration", default="50us")
    parser.add_argument(
        "--rate-per-core",
        default="1GiB/s",
        help="Requested traffic rate for each worker.",
    )
    parser.add_argument("--memory-size", default="64MiB")
    parser.add_argument(
        "--memory-model",
        choices=("simple", "hbm"),
        default="simple",
        help="Use one simple memory or Gem5's multi-channel HBM2 stack.",
    )
    parser.add_argument("--latency", default="50ns")
    parser.add_argument("--bandwidth", default="8GiB/s")
    parser.add_argument("--read-percentage", type=int, default=75)
    parser.add_argument("--block-size", type=int, default=None)
    parser.add_argument("--superblock-size", type=int, default=None)
    parser.add_argument("--stride-size", type=int, default=None)
    return parser.parse_args()


def make_generator(args, memory_size):
    profile_defaults = {
        "stream": {
            "pattern": "linear",
            "block_size": 64,
            "superblock_size": 64,
            "stride_size": 512,
        },
        "attention": {
            "pattern": "strided",
            # Gem5's traffic generator cannot issue a request larger than
            # the 64-byte cache line. Four requests make one 256-byte head
            # row, then stride to the next 512-value model row.
            "block_size": 64,
            "superblock_size": 256,
            "stride_size": 2048,
        },
        "scatter": {
            "pattern": "random",
            "block_size": 64,
            "superblock_size": 64,
            "stride_size": 512,
        },
    }[args.profile]

    pattern = args.pattern or profile_defaults["pattern"]
    block_size = args.block_size or profile_defaults["block_size"]
    superblock_size = (
        args.superblock_size or profile_defaults["superblock_size"]
    )
    stride_size = args.stride_size or profile_defaults["stride_size"]

    if args.cores < 1:
        raise ValueError("--cores must be at least 1")
    if not 0 <= args.read_percentage <= 100:
        raise ValueError("--read-percentage must be between 0 and 100")
    if memory_size <= block_size:
        raise ValueError("memory must be larger than one request block")

    common = dict(
        num_cores=args.cores,
        duration=args.duration,
        rate=args.rate_per_core,
        block_size=block_size,
        min_addr=0,
        max_addr=memory_size - block_size,
        rd_perc=args.read_percentage,
    )

    if pattern == "linear":
        return LinearGenerator(**common)
    if pattern == "random":
        return RandomGenerator(**common)
    if pattern == "strided":
        if superblock_size % block_size != 0:
            raise ValueError("superblock-size must be a multiple of block-size")
        if stride_size % superblock_size != 0:
            raise ValueError("stride-size must be a multiple of superblock-size")
        return StridedGenerator(
            **common,
            superblock_size=superblock_size,
            stride_size=stride_size,
        )
    raise ValueError(f"unsupported pattern: {pattern}")


args = parse_args()

if args.memory_model == "simple":
    memory = SingleChannelSimpleMemory(
        latency=args.latency,
        latency_var="0ns",
        bandwidth=args.bandwidth,
        size=args.memory_size,
    )
else:
    # HBM2Stack provides eight interleaved channels, each with two pseudo
    # channels. It is the first multi-bank comparison point for this work.
    # Use the stack's native 4 GiB capacity so the DRAM interfaces and the
    # assigned address range describe the same device size.
    memory = HBM2Stack()

generator = make_generator(args, memory.get_size())

# Passing NoCache instead of None allows TestBoard to connect all generator
# cores to one shared bus. There are no cache hits hiding the memory traffic.
board = TestBoard(
    clk_freq="1GHz",
    generator=generator,
    memory=memory,
    cache_hierarchy=NoCache(),
)

print(
    "G-One memory test: "
    f"profile={args.profile} "
    f"pattern={args.pattern or {'stream': 'linear', 'attention': 'strided', 'scatter': 'random'}[args.profile]} "
    f"cores={args.cores} "
    f"duration={args.duration} "
    f"rate_per_core={args.rate_per_core} "
    f"memory_model={args.memory_model} "
    f"memory={args.memory_size if args.memory_model == 'simple' else 'HBM2Stack default'} "
    f"latency={args.latency} "
    f"bandwidth={args.bandwidth}"
)

simulator = Simulator(board=board)
simulator.run()

print(
    "Exiting @ tick {} because {}.".format(
        simulator.get_current_tick(), simulator.get_last_exit_event_cause()
    )
)
