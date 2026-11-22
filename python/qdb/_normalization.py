"""Conversion between client objects (pandas, Polars, Arrow) and Arrow tables.

The engine stores Arrow tables. Everything a client needs to rebuild its original object
(pandas index layout, Series names) travels in a small JSON "normalization" document stored
with each version.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

from qdb import _qdb
from qdb.exceptions import InvalidInput, UnsortedIndex
from qdb.options import OutputFormat

try:
    import polars as pl
except ImportError:  # polars is an optional dependency
    pl = None

SERIES_COLUMN = "__qdb_series__"

_PANDAS_MAJOR = int(pd.__version__.split(".")[0])
_ARROW_TIME_UNITS = ("s", "ms", "us", "ns")
# A string column is decoded through a dictionary when a sample has at most this share of
# distinct values: every distinct string becomes one Python object, shared by all its rows.
_LOW_CARDINALITY = 0.25
_CARDINALITY_SAMPLE = 10_000


def _fast_array(values: pd.Series | pd.Index) -> pa.Array | None:
    """Zero-copy Arrow array for contiguous numeric, boolean and naive datetime data.

    Floats keep NaN as NaN (they are not turned into nulls). Returns None for anything
    else, which then goes through pyarrow's general pandas conversion.
    """
    dtype = values.dtype
    if not isinstance(dtype, np.dtype) or not dtype.isnative or dtype.kind not in "biufmM":
        return None
    if dtype.kind in "mM":
        unit = np.datetime_data(dtype)[0]
        if unit not in _ARROW_TIME_UNITS:
            return None
        array = values.to_numpy(copy=False)
        if not array.flags.c_contiguous:
            return None
        # For a DatetimeIndex with no NaT, wrap the buffer directly without scanning for NaT.
        if dtype.kind == "M" and isinstance(values, pd.DatetimeIndex) and not values.hasnans:
            return pa.Array.from_buffers(
                pa.timestamp(unit), len(array), [None, pa.py_buffer(array)]
            )
        return pa.array(array)
    array = values.to_numpy(copy=False)
    if not array.flags.c_contiguous:
        return None
    return pa.array(array)


def _matrix_columns(df: pd.DataFrame) -> list[pa.Array] | None:
    """Columns of a frame backed by one row-major 2-D numeric array (e.g. built from a NumPy
    matrix), split into contiguous Arrow arrays in Rust. None if the frame is not like that.
    """
    if df.shape[1] < 2 or len(df) == 0:
        return None
    dtypes = set(df.dtypes)
    if len(dtypes) != 1:
        return None
    dtype = dtypes.pop()
    if not isinstance(dtype, np.dtype) or dtype.kind not in "iuf" or not dtype.isnative:
        return None
    matrix = df.to_numpy(copy=False)
    if matrix.ndim != 2 or not matrix.flags.c_contiguous:
        return None
    rows, cols = matrix.shape
    column_bytes = rows * dtype.itemsize
    # One buffer from pyarrow's memory pool (reused across writes, so no page fault per 4 KB on
    # fresh memory), filled column by column in Rust; each column is a zero-copy slice of it.
    buffer = pa.allocate_buffer(column_bytes * cols)
    _qdb.split_columns_into(matrix, f"{dtype.kind}{dtype.itemsize}", buffer)
    arrow_type = pa.from_numpy_dtype(dtype)
    return [
        pa.Array.from_buffers(
            arrow_type, rows, [None, buffer.slice(i * column_bytes, column_bytes)]
        )
        for i in range(cols)
    ]


_COLUMN_METADATA: dict[np.dtype, dict[str, Any]] = {}


def _column_metadata(dtype: np.dtype) -> dict[str, Any]:
    """pyarrow's pandas-metadata entry for a column of `dtype` (cached; entries differ only by
    name)."""
    entry = _COLUMN_METADATA.get(dtype)
    if entry is None:
        empty = pd.DataFrame({"x": np.empty(0, dtype=dtype)})
        entry = pa.Table.from_pandas(empty, preserve_index=False).schema.pandas_metadata["columns"][
            0
        ]
        _COLUMN_METADATA[dtype] = entry
    return entry


def _pandas_schema_metadata(
    df: pd.DataFrame, preserve_index: bool
) -> tuple[list[str], dict[bytes, bytes]]:
    """Field names and pandas schema metadata, as ``pa.Table.from_pandas`` would produce.

    pyarrow builds this at ~0.1 ms per column, which dominates for wide frames. For plain
    NumPy dtypes with unique string column names it is assembled from cached per-dtype
    entries instead.
    """
    simple = (
        isinstance(df.columns, pd.Index)
        and not isinstance(df.columns, pd.MultiIndex)
        and df.columns.is_unique
        and all(isinstance(d, np.dtype) and d.kind in "biufmM" for d in df.dtypes.unique())
    )
    if not simple:
        schema = pa.Table.from_pandas(df.iloc[:0], preserve_index=preserve_index).schema
        return schema.names, dict(schema.metadata)
    # Index layout and column-index description from a frame with no data columns.
    index_schema = pa.Table.from_pandas(df.iloc[:0, :0], preserve_index=preserve_index).schema
    meta = index_schema.pandas_metadata
    data_entries = [
        {**_column_metadata(dtype), "name": name, "field_name": name}
        for name, dtype in zip(df.columns, df.dtypes, strict=True)
    ]
    meta["columns"] = data_entries + meta["columns"]
    names = [str(c) for c in df.columns] + index_schema.names
    return names, {b"pandas": json.dumps(meta).encode()}


def _object_strings(values: pd.Series | pd.Index) -> pa.Array | None:
    """Arrow strings for an object column of Python str/None, converted natively."""
    if values.dtype != object:
        return None
    array = values.to_numpy(copy=False)
    if array.ndim != 1:
        return None
    if not array.flags.c_contiguous:
        array = np.ascontiguousarray(array)
    return _qdb.strings_from_objects(array)


def _column_array(values: pd.Series | pd.Index) -> pa.Array:
    """One column as Arrow, by the fastest conversion that applies."""
    array = _fast_array(values)
    if array is None:
        array = _object_strings(values)
    if array is None:
        array = pa.array(values, from_pandas=True)
    return array


def _table_from_pandas(df: pd.DataFrame, preserve_index: bool) -> pa.Table:
    """``pa.Table.from_pandas`` without its per-value and per-column overheads where possible.

    Equivalent output, except float NaN stays NaN instead of becoming null.
    """
    names, metadata = _pandas_schema_metadata(df, preserve_index)
    index_levels = (
        [df.index.get_level_values(i) for i in range(df.index.nlevels)] if preserve_index else []
    )
    if len(names) != df.shape[1] + len(index_levels):
        return pa.Table.from_pandas(df, preserve_index=preserve_index)
    data_arrays = _matrix_columns(df)
    if data_arrays is None:
        data_arrays = [_column_array(values) for _, values in df.items()]
    arrays = [*data_arrays, *map(_column_array, index_levels)]
    fields = [pa.field(name, array.type) for name, array in zip(names, arrays, strict=True)]
    return pa.Table.from_arrays(arrays, schema=pa.schema(fields, metadata=metadata))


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


def _native_byte_order(df: pd.DataFrame) -> pd.DataFrame:
    """Columns with non-native byte order (e.g. big-endian data from files or the network),
    converted to native order; Arrow only supports native byte order."""
    if all(not isinstance(d, np.dtype) or d.isnative for d in df.dtypes.unique()):
        return df
    swapped = {
        name: dtype.newbyteorder("=")
        for name, dtype in df.dtypes.items()
        if isinstance(dtype, np.dtype) and not dtype.isnative
    }
    return df.astype(swapped) if swapped else df


def _from_pandas_frame(df: pd.DataFrame, kind: str, extra: dict[str, Any]) -> Normalized:
    _check_column_names(df)
    df = _native_byte_order(df)
    index = df.index
    if isinstance(index, pd.RangeIndex):
        table = _table_from_pandas(df, preserve_index=False)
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

    table = _table_from_pandas(df, preserve_index=True)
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


def _normalize_pandas(data: pd.DataFrame | pd.Series, index_column: str | None) -> Normalized:
    if isinstance(data, pd.DataFrame):
        if index_column is not None:
            raise InvalidInput(
                "index_column is only for Arrow/Polars input; pandas uses the DataFrame index"
            )
        return _from_pandas_frame(data, "pandas_df", {})
    if index_column is not None:
        raise InvalidInput("index_column is only for Arrow/Polars input")
    if data.name is not None and not isinstance(data.name, str):
        raise InvalidInput("Series name must be a string or None")
    return _from_pandas_frame(data.to_frame(SERIES_COLUMN), "pandas_series", {"name": data.name})


def _to_arrow_table(data: Any) -> pa.Table | None:
    if isinstance(data, pa.Table):
        return data
    if isinstance(data, pa.RecordBatch):
        return pa.Table.from_batches([data])
    if hasattr(data, "__arrow_c_stream__"):
        return pa.table(data)
    return None


def normalize(data: Any, index_column: str | None = None) -> Normalized:
    """Convert a supported object to an Arrow table plus normalization info."""
    if isinstance(data, pd.DataFrame | pd.Series):
        return _normalize_pandas(data, index_column)
    if pl is not None and isinstance(data, pl.DataFrame):
        return Normalized(data.to_arrow(), index_column, {"kind": "polars_df"})
    if pl is not None and isinstance(data, pl.Series):
        table = data.to_frame(data.name or SERIES_COLUMN).to_arrow()
        return Normalized(table, index_column, {"kind": "polars_series", "name": data.name})
    if (table := _to_arrow_table(data)) is not None:
        return Normalized(table, index_column, {"kind": "arrow"})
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


def _is_low_cardinality(column: pa.ChunkedArray) -> bool:
    """Whether at most ``_LOW_CARDINALITY`` of a sample of the column's values are distinct."""
    sample = column.slice(0, _CARDINALITY_SAMPLE)
    if len(sample) == 0:
        return False
    return pc.count_distinct(sample).as_py() <= len(sample) * _LOW_CARDINALITY


def _shared_strings(
    table: pa.Table, pandas_meta: dict[str, Any], index_columns: set[str]
) -> dict[str, np.ndarray]:
    """Low-cardinality string data columns as object arrays, with one Python object per
    distinct value shared by its rows.

    Only columns pandas would rebuild as plain object strings: extension dtypes such as
    pd.StringDtype must go through pyarrow so their dtype is restored.
    """
    numpy_types = {c.get("field_name"): c.get("numpy_type") for c in pandas_meta.get("columns", [])}
    shared = {}
    for field in table.schema:
        if field.name in index_columns:
            continue
        if numpy_types.get(field.name, "object") != "object":
            continue
        if not (pa.types.is_large_string(field.type) or pa.types.is_string(field.type)):
            continue
        column = table.column(field.name)
        if _is_low_cardinality(column):
            shared[field.name] = column.to_pandas(deduplicate_objects=True).to_numpy()
    return shared


def _table_to_pandas(table: pa.Table) -> pd.DataFrame:
    """``table.to_pandas()``, faster for string columns before pandas 3.

    Before pandas 3, strings become Python objects. Low-cardinality columns share one object per
    distinct value (pyarrow's de-duplication); the rest skip that de-duplication, which is
    slow when most values are distinct. pandas 3 keeps strings in Arrow memory, so the
    default conversion is already fast there.
    """
    if _PANDAS_MAJOR >= 3:
        return table.to_pandas()
    if len(set(table.column_names)) != len(table.column_names):
        # Columns are looked up by name below; QDB never stores duplicate names, but keep
        # such a table readable.
        return table.to_pandas(deduplicate_objects=False)
    pandas_meta = table.schema.pandas_metadata or {}
    index_columns = {c for c in pandas_meta.get("index_columns", []) if isinstance(c, str)}
    special = _shared_strings(table, pandas_meta, index_columns)
    if not special:
        return table.to_pandas(deduplicate_objects=False)
    df = table.drop_columns(list(special)).to_pandas(deduplicate_objects=False)
    order = [c for c in table.column_names if c not in index_columns]
    for loc, name in enumerate(order):
        if name in special:
            df.insert(loc, name, special[name])
    return df


def _range_index(info: dict[str, Any], first_row: int, rows: int) -> pd.RangeIndex:
    """The stored RangeIndex ``info`` for ``rows`` rows starting at row ``first_row``."""
    step = info.get("step", 1)
    start = info.get("start", 0) + step * first_row
    return pd.RangeIndex(start, start + step * rows, step, name=info.get("name"))


def _to_pandas(
    table: pa.Table, norm: dict[str, Any], index_column: str | None, first_row: int
) -> pd.DataFrame | pd.Series:
    kind = norm.get("kind", "arrow")
    df = _table_to_pandas(table)
    index_info = norm.get("index") or {}

    if kind.startswith("pandas"):
        if index_info.get("type") == "range":
            df.index = _range_index(index_info, first_row, len(df))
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


def index_name(column: str | None) -> str | None:
    """The pandas name of an index stored as ``column``: pandas' unnamed indexes are stored
    as ``__index_level_N__``."""
    return None if column is None or column.startswith("__index_level_") else column


def _build_block_index(
    result: Any,
    index_values: Any,
    normalization: str | None,
    first_row: int,
    rows: int,
) -> pd.Index:
    """Build the pandas index for a fast-path block, mixed-column, or groupby read."""
    if index_values is not None:
        name = result.block_index_name
        index_dtype = result.index_dtype
        if index_dtype == "object":
            return pd.Index(index_values, name=name, copy=False)
        if index_dtype is not None:
            values = np.frombuffer(index_values, dtype=np.dtype(index_dtype), count=rows)
            return pd.Index(values, name=name, copy=False)
        if result.index_tz:
            # Converted by pyarrow itself so the tzinfo object matches the table path exactly
            # (pytz or zoneinfo depending on the pandas/pyarrow versions).
            stamps = pa.Array.from_buffers(
                pa.timestamp(result.index_unit, tz=result.index_tz), rows, [None, index_values]
            )
            return pd.DatetimeIndex(stamps.to_pandas().array, name=name)
        values = np.frombuffer(index_values, dtype=f"datetime64[{result.index_unit}]", count=rows)
        return pd.DatetimeIndex(values, name=name, copy=False)
    norm = _parse(normalization)
    if norm.get("kind") == "pandas_df" and (norm.get("index") or {}).get("type") == "range":
        return _range_index(norm["index"], first_row, rows)
    return pd.RangeIndex(first_row, first_row + rows)


def block_to_pandas(
    result: Any, normalization: str | None, index_column: str | None, first_row: int
) -> pd.DataFrame:
    """Build a DataFrame from a read result in pandas-block form, without copying.

    The block is Python-owned, writable memory filled by the engine in the layout pandas
    uses for a 2-D block, so the DataFrame wraps it as is.
    """
    _ = index_column
    data, index_values = result.take_block()
    labels = result.block_columns
    rows = result.block_rows
    block = np.frombuffer(data, dtype=np.dtype(result.block_dtype), count=len(labels) * rows)
    block = block.reshape(len(labels), rows)
    columns = pd.Index(labels, name=result.block_column_index_name)
    index = _build_block_index(result, index_values, normalization, first_row, rows)
    return pd.DataFrame(block.T, index=index, columns=columns, copy=False)


def mixed_to_pandas(
    result: Any, normalization: str | None, index_column: str | None, first_row: int
) -> pd.DataFrame:
    """Build a DataFrame from mixed numeric pool buffers and prebuilt object-string arrays."""
    _ = index_column
    raw_cols, index_values = result.take_mixed()
    labels = result.block_columns
    rows = result.block_rows
    data: dict[str, np.ndarray] = {}
    for label, (dtype_code, buf_or_arr) in zip(labels, raw_cols, strict=True):
        if dtype_code is not None:
            data[label] = np.frombuffer(buf_or_arr, dtype=np.dtype(dtype_code), count=rows)
        else:
            data[label] = buf_or_arr
    index = _build_block_index(result, index_values, normalization, first_row, rows)
    df = pd.DataFrame(data, index=index, copy=False)
    if result.block_column_index_name is not None:
        df.columns.name = result.block_column_index_name
    return df


def arrow_pool_to_table(result: Any) -> pa.Table:
    """Wrap a pool-backed single-chunk Arrow buffer as a `pyarrow.Table` without copying."""
    buf, raw_schema, col_spans, rows = result.take_arrow_pool()
    schema = pa.schema(raw_schema)
    arrays = [
        pa.Array.from_buffers(field.type, rows, [None, buf.slice(off, nbytes)])
        for field, (off, nbytes) in zip(schema, col_spans, strict=True)
    ]
    return pa.Table.from_arrays(arrays, schema=schema)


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
