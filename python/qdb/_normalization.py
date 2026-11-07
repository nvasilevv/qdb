"""Conversion between client objects (pandas, Polars, Arrow) and Arrow tables.

The engine stores Arrow tables. Everything a client needs to rebuild its original object
(pandas index layout, Series names) travels in a small JSON "normalization" document stored
with each version.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import pandas as pd
import pyarrow as pa

from qdb.exceptions import InvalidInput, UnsortedIndex
from qdb.options import OutputFormat

try:
    import polars as pl
except ImportError:  # polars is an optional dependency
    pl = None

SERIES_COLUMN = "__qdb_series__"


@dataclass
class Normalized:
    table: pa.Table
    index_column: str | None
    normalization: dict[str, Any]

    def normalization_json(self) -> str:
        return json.dumps(self.normalization, separators=(",", ":"))


def _check_column_names(df: pd.DataFrame) -> None:
    bad = [c for c in df.columns if not isinstance(c, str)]
    if bad:
        raise InvalidInput(f"column names must be strings, got {bad[:5]!r}")
    if isinstance(df.columns, pd.MultiIndex):
        raise InvalidInput("MultiIndex columns are not supported")


def _from_pandas_frame(df: pd.DataFrame, kind: str, extra: dict[str, Any]) -> Normalized:
    _check_column_names(df)
    index = df.index
    if isinstance(index, pd.RangeIndex):
        table = pa.Table.from_pandas(df, preserve_index=False)
        norm = {
            "kind": kind,
            "index": {
                "type": "range",
                "name": index.name,
                "start": index.start,
                "step": index.step,
            },
            **extra,
        }
        return Normalized(table, None, norm)

    table = pa.Table.from_pandas(df, preserve_index=True)
    if isinstance(index, pd.DatetimeIndex):
        if index.hasnans:
            raise InvalidInput("DatetimeIndex must not contain NaT")
        if not index.is_monotonic_increasing:
            raise UnsortedIndex("DatetimeIndex must be sorted ascending; call sort_index() first")
        index_column = table.schema.pandas_metadata["index_columns"][0]
        norm = {"kind": kind, "index": {"type": "datetime"}, **extra}
        return Normalized(table, index_column, norm)

    norm = {"kind": kind, "index": {"type": "other"}, **extra}
    return Normalized(table, None, norm)


def normalize(data: Any, index_column: str | None = None) -> Normalized:
    """Convert a supported object to an Arrow table plus normalization info."""
    if isinstance(data, pd.DataFrame):
        if index_column is not None:
            raise InvalidInput(
                "index_column is only for Arrow/Polars input; pandas uses the DataFrame index"
            )
        return _from_pandas_frame(data, "pandas_df", {})

    if isinstance(data, pd.Series):
        if index_column is not None:
            raise InvalidInput("index_column is only for Arrow/Polars input")
        if data.name is not None and not isinstance(data.name, str):
            raise InvalidInput("Series name must be a string or None")
        frame = data.to_frame(SERIES_COLUMN)
        return _from_pandas_frame(frame, "pandas_series", {"name": data.name})

    if pl is not None and isinstance(data, pl.DataFrame):
        return Normalized(data.to_arrow(), index_column, {"kind": "polars_df"})

    if pl is not None and isinstance(data, pl.Series):
        table = data.to_frame(data.name or SERIES_COLUMN).to_arrow()
        return Normalized(table, index_column, {"kind": "polars_series", "name": data.name})

    if isinstance(data, pa.Table):
        return Normalized(data, index_column, {"kind": "arrow"})

    if isinstance(data, pa.RecordBatch):
        return Normalized(pa.Table.from_batches([data]), index_column, {"kind": "arrow"})

    if hasattr(data, "__arrow_c_stream__"):
        return Normalized(pa.table(data), index_column, {"kind": "arrow"})

    raise InvalidInput(
        f"cannot store {type(data).__name__}; expected a pandas DataFrame/Series, "
        "a Polars DataFrame/Series or a pyarrow Table"
    )


def _parse(normalization: str | None) -> dict[str, Any]:
    if not normalization:
        return {"kind": "arrow"}
    try:
        return json.loads(normalization)
    except ValueError:
        return {"kind": "arrow"}


def _to_pandas(
    table: pa.Table, norm: dict[str, Any], index_column: str | None, first_row: int
) -> pd.DataFrame | pd.Series:
    kind = norm.get("kind", "arrow")
    df = table.to_pandas()
    index_info = norm.get("index") or {}

    if kind.startswith("pandas"):
        if index_info.get("type") == "range":
            start = index_info.get("start", 0) + index_info.get("step", 1) * first_row
            step = index_info.get("step", 1)
            df.index = pd.RangeIndex(
                start, start + step * len(df), step, name=index_info.get("name")
            )
    elif index_column is not None and index_column in df.columns:
        df = df.set_index(index_column)
    else:
        df.index = pd.RangeIndex(first_row, first_row + len(df))

    if kind in ("pandas_series", "polars_series"):
        column = SERIES_COLUMN if SERIES_COLUMN in df.columns else df.columns[0]
        series = df[column]
        series.name = norm.get("name")
        return series
    return df


def denormalize(
    table: pa.Table,
    normalization: str | None,
    index_column: str | None,
    first_row: int,
    output_format: OutputFormat,
) -> Any:
    norm = _parse(normalization)
    if output_format is OutputFormat.PYARROW:
        return table
    if output_format is OutputFormat.POLARS:
        if pl is None:
            raise ImportError("output_format='polars' requires polars: pip install polars")
        frame = pl.from_arrow(table)
        if isinstance(frame, pl.Series):
            frame = frame.to_frame()
        if index_column is not None and index_column in frame.columns:
            frame = frame.with_columns(pl.col(index_column).set_sorted())
        if norm.get("kind") == "polars_series" and frame.width == 1:
            return frame.to_series().alias(norm.get("name") or "")
        return frame
    return _to_pandas(table, norm, index_column, first_row)
