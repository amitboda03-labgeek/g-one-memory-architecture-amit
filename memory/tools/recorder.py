"""Record the memory accesses made by a G-One test kernel.

The recorder is deliberately separate from Gem5. Gem5 can tell us how a
chosen traffic pattern behaves, but this tool records the pattern produced by
an actual kernel. Those records become the input to the later bank-collision
model and the shared simulator.
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np


CSV_FIELDS = ("step", "task", "core", "operation", "address", "bytes")
READ = "read"
WRITE = "write"


@dataclass(frozen=True)
class AccessRecord:
    """One logical memory access made by a kernel."""

    step: int
    task: str
    core: int
    operation: str
    address: int
    bytes: int


class MemoryRecorder:
    """Collect memory accesses and write them to the Phase 2 CSV format."""

    def __init__(self) -> None:
        self._records: list[AccessRecord] = []

    @property
    def records(self) -> tuple[AccessRecord, ...]:
        return tuple(self._records)

    def record(
        self,
        *,
        step: int,
        task: str,
        core: int,
        operation: str,
        address: int,
        nbytes: int,
    ) -> None:
        """Append one access after checking the fields used by the model."""

        if operation not in (READ, WRITE):
            raise ValueError("operation must be 'read' or 'write'")
        if not isinstance(task, str) or not task:
            raise ValueError("task must be a non-empty string")
        if step < 0 or core < 0 or address < 0 or nbytes <= 0:
            raise ValueError(
                "step, core and address must be non-negative; bytes must be "
                "positive"
            )

        self._records.append(
            AccessRecord(
                step=int(step),
                task=task,
                core=int(core),
                operation=operation,
                address=int(address),
                bytes=int(nbytes),
            )
        )

    def count(self, operation: str | None = None) -> int:
        """Return the number of all accesses or accesses of one type."""

        if operation is None:
            return len(self._records)
        return sum(record.operation == operation for record in self._records)

    def bytes_moved(self, operation: str | None = None) -> int:
        """Return the number of bytes moved by all or one access type."""

        if operation is None:
            return sum(record.bytes for record in self._records)
        return sum(
            record.bytes for record in self._records if record.operation == operation
        )

    def summary(self) -> dict[str, int]:
        """Return the counters used by the Phase 2 pass marks."""

        return {
            "accesses": self.count(),
            "reads": self.count(READ),
            "writes": self.count(WRITE),
            "read_bytes": self.bytes_moved(READ),
            "write_bytes": self.bytes_moved(WRITE),
            "total_bytes": self.bytes_moved(),
        }

    def write_csv(self, path: str | Path) -> Path:
        """Write all records with the required six-column header."""

        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with output_path.open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(
                output,
                fieldnames=CSV_FIELDS,
                lineterminator="\n",
            )
            writer.writeheader()
            for record in self._records:
                writer.writerow(asdict(record))

        return output_path


class RecordedArray:
    """A NumPy array whose scalar reads and writes are logged.

    The array owns a contiguous copy of the supplied data. Addresses are byte
    addresses, and the address of an element is calculated in row-major order
    from ``base_address``.
    """

    def __init__(
        self,
        recorder: MemoryRecorder,
        *,
        data: np.ndarray,
        base_address: int,
        task: str,
        core: int = 0,
    ) -> None:
        self._recorder = recorder
        self._data = np.ascontiguousarray(data).copy()
        self._base_address = int(base_address)
        self._task = task
        self._core = int(core)
        self._element_bytes = int(self._data.dtype.itemsize)

    @property
    def shape(self) -> tuple[int, ...]:
        return self._data.shape

    @property
    def element_bytes(self) -> int:
        return self._element_bytes

    def _flat_offset(self, index: int | Sequence[int]) -> int:
        if isinstance(index, tuple) or isinstance(index, list):
            if len(index) != self._data.ndim:
                raise IndexError("index dimensionality does not match the array")
            flat_offset = 0
            for axis, value in enumerate(index):
                axis_size = self._data.shape[axis]
                value = int(value)
                if value < 0:
                    value += axis_size
                if not 0 <= value < axis_size:
                    raise IndexError("array index out of range")
                flat_offset = flat_offset * axis_size + value
            return flat_offset

        if self._data.ndim != 1:
            raise IndexError("multi-dimensional arrays require a tuple index")
        value = int(index)
        if value < 0:
            value += self._data.shape[0]
        if not 0 <= value < self._data.shape[0]:
            raise IndexError("array index out of range")
        return value

    def _address(self, index: int | Sequence[int]) -> int:
        return self._base_address + self._flat_offset(index) * self._element_bytes

    def read(self, index: int | Sequence[int], *, step: int):
        """Read one scalar and record the byte address."""

        self._recorder.record(
            step=step,
            task=self._task,
            core=self._core,
            operation=READ,
            address=self._address(index),
            nbytes=self._element_bytes,
        )
        return self._data[index].item()

    def write(self, index: int | Sequence[int], value, *, step: int) -> None:
        """Write one scalar and record the byte address."""

        self._recorder.record(
            step=step,
            task=self._task,
            core=self._core,
            operation=WRITE,
            address=self._address(index),
            nbytes=self._element_bytes,
        )
        self._data[index] = value

    def to_numpy(self) -> np.ndarray:
        """Return a copy for comparison with a reference implementation."""

        return self._data.copy()


def records_from_csv(path: str | Path) -> Iterable[AccessRecord]:
    """Read a CSV produced by :meth:`MemoryRecorder.write_csv`."""

    with Path(path).open(newline="", encoding="utf-8") as input_file:
        reader = csv.DictReader(input_file)
        if tuple(reader.fieldnames or ()) != CSV_FIELDS:
            raise ValueError(f"CSV header must be {CSV_FIELDS}")
        for row in reader:
            yield AccessRecord(
                step=int(row["step"]),
                task=row["task"],
                core=int(row["core"]),
                operation=row["operation"],
                address=int(row["address"]),
                bytes=int(row["bytes"]),
            )
