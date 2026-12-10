# Memory record format

This is the Phase 2 memory-record format. Every row represents one scalar
memory access made by a recorded kernel.

| Column | Meaning | Unit |
|---|---|---|
| `step` | Logical issue step. Multiple accesses can happen in one step. | integer |
| `task` | Kernel or task that caused the access. | text |
| `core` | Maths-core identifier. | integer |
| `operation` | Either `read` or `write`. | text |
| `address` | Byte address of the first byte accessed. | byte address |
| `bytes` | Number of bytes accessed. | bytes |

Addresses are byte addresses and values are stored in row-major order for
multi-dimensional arrays. The recorder does not choose banks. The later bank
model applies a bank mapping to these addresses so that the memory choice can
be compared using the same records.

The first kernel uses 32-bit integer values, so each scalar record moves
4 bytes. The first result is labelled **calculated** because it comes from a
Python kernel and a hand-counted pass mark, not from FPGA measurement.
