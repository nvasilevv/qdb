from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Literal


class OutputFormat(StrEnum):
    """The type of DataFrame returned by reads.

    Accepted wherever an ``output_format`` argument is, as the enum or a case-insensitive
    string (``"pandas"``, ``"pyarrow"``, ``"polars"``).
    """

    PANDAS = "pandas"
    PYARROW = "pyarrow"
    POLARS = "polars"

    @classmethod
    def resolve(cls, value: OutputFormat | str | None, default: OutputFormat) -> OutputFormat:
        if value is None:
            return default
        if isinstance(value, OutputFormat):
            return value
        try:
            return cls(str(value).lower())
        except ValueError:
            options = ", ".join(f.value for f in cls)
            raise ValueError(
                f"unknown output_format {value!r}; expected one of {options}"
            ) from None


@dataclass(frozen=True)
class LibraryOptions:
    """Options fixed when a library is created.

    Attributes:
        rows_per_segment: Maximum rows stored in one segment (row slice).
        columns_per_segment: Maximum data columns stored in one segment (column group).
        compression: Segment compression: ``"lz4"`` (fast), ``"zstd"`` (smaller) or ``"none"``.
            With ``"lz4"`` or ``"zstd"``, segments with low-cardinality, repetitive or
            mostly-missing columns are stored as Parquet (dictionary and run-length encoded)
            when that is at least 10% smaller; ``"none"`` always stores plain Arrow IPC.
    """

    rows_per_segment: int = 100_000
    columns_per_segment: int = 127
    compression: Literal["lz4", "zstd", "none"] = "lz4"
