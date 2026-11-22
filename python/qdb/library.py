from __future__ import annotations

import pickle
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import TYPE_CHECKING, Any

import pandas as pd
import pyarrow as pa

from qdb import _qdb
from qdb._normalization import (
    _PANDAS_MAJOR,
    arrow_pool_to_table,
    block_to_pandas,
    denormalize,
    index_name,
    mixed_to_pandas,
    normalize,
)
from qdb._scan import scan
from qdb.exceptions import InvalidInput
from qdb.options import LibraryOptions, OutputFormat
from qdb.query import (
    _I64_MAX,
    _I64_MIN,
    QueryBuilder,
    _anchor_resamples,
    _date_clause,
    _ns,
    _row_clause,
    _wire,
)

if TYPE_CHECKING:
    import polars as pl

Timestamp = pd.Timestamp | datetime | date | str | int
AsOf = int | str | Timestamp | None


@dataclass(frozen=True)
class VersionedItem:
    """The result of a read or write: the data (for reads) plus where it came from."""

    symbol: str
    library: str
    version: int
    metadata: Any
    created: pd.Timestamp
    data: Any = None

    def __repr__(self) -> str:
        return (
            f"VersionedItem(symbol={self.symbol!r}, library={self.library!r}, "
            f"version={self.version}, created={self.created})"
        )


@dataclass(frozen=True)
class VersionInfo:
    symbol: str
    version: int
    created: pd.Timestamp
    snapshots: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class SymbolDescription:
    symbol: str
    version: int
    created: pd.Timestamp
    row_count: int
    index_column: str | None
    date_range: tuple[pd.Timestamp, pd.Timestamp] | None
    schema: pa.Schema
    num_row_slices: int
    num_column_groups: int

    @property
    def columns(self) -> list[tuple[str, pa.DataType]]:
        return [(f.name, f.type) for f in self.schema]


def _date_range(value: tuple[Timestamp | None, Timestamp | None] | None) -> tuple[int, int] | None:
    if value is None:
        return None
    try:
        start, end = value
    except (TypeError, ValueError):
        raise InvalidInput("date_range must be a (start, end) tuple") from None
    return (
        _I64_MIN if start is None else _ns(start),
        _I64_MAX if end is None else _ns(end),
    )


def _as_of(as_of: AsOf) -> dict[str, Any]:
    if as_of is None:
        return {}
    if isinstance(as_of, bool):
        raise InvalidInput("as_of must be a version number, snapshot name or timestamp")
    if isinstance(as_of, int):
        if as_of < 0:
            raise InvalidInput("as_of version must be non-negative")
        return {"version": as_of}
    if isinstance(as_of, str):
        return {"snapshot": as_of}
    if isinstance(as_of, pd.Timestamp | datetime | date):
        ts = pd.Timestamp(as_of)
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        return {"timestamp_ns": int(ts.as_unit("ns").value)}
    raise InvalidInput(f"unsupported as_of {as_of!r}")


def _created(ns: int) -> pd.Timestamp:
    return pd.Timestamp(ns, unit="ns", tz="UTC")


def _pack(metadata: Any) -> bytes | None:
    return None if metadata is None else pickle.dumps(metadata, protocol=5)


def _unpack(raw: bytes | None) -> Any:
    # Metadata is a pickle, like ArcticDB's: only read libraries you trust.
    return None if raw is None else pickle.loads(raw)


def _query_output(table: pa.Table, index: str | None, fmt: OutputFormat) -> Any:
    """A query result with a new shape (aggregated or projected) in the requested format."""
    if fmt is OutputFormat.PYARROW:
        return table
    if fmt is OutputFormat.POLARS:
        return denormalize(table, None, index, 0, fmt)
    df = table.to_pandas()
    if index is not None and index in df.columns:
        df = df.set_index(index)
        df.index.name = index_name(index)
    return df


def _query_data(result: Any, fmt: OutputFormat) -> Any:
    """The data of an engine query result in the requested format."""
    out = result.data
    info = out.version
    if out.has_block:
        # Data columns over the stored index, built like a plain read. `first_row` is the
        # engine's position of the first row when only positional clauses selected the
        # rows, else 0.
        return block_to_pandas(out, info.normalization, info.index_column, out.first_row)
    if out.has_mixed:
        return mixed_to_pandas(out, info.normalization, info.index_column, out.first_row)
    table = arrow_pool_to_table(out) if out.has_arrow_pool else pa.table(out.take_table())
    if result.preserves_schema:
        # Only rows were dropped: the stored normalization still applies. A RangeIndex keeps
        # the labels of a plain read for positional selections; filters renumber from the
        # start, as ArcticDB does.
        return denormalize(table, info.normalization, info.index_column, out.first_row, fmt)
    if result.index is None and result.first_row is not None:
        # apply on a symbol without a timeseries index: the rows are still a contiguous
        # window of it, so it keeps the stored RangeIndex labels, like a plain read.
        return denormalize(table, info.normalization, None, result.first_row, fmt)
    return _query_output(table, result.index, fmt)


class Library:
    """A namespace of versioned symbols. Get one from :class:`qdb.Arctic`."""

    def __init__(self, inner: _qdb.Library, arctic_uri: str, output_format: OutputFormat):
        self._inner = inner
        self._uri = arctic_uri
        self._output_format = output_format

    def __repr__(self) -> str:
        return f"Library(name={self.name!r}, uri={self._uri!r})"

    def __contains__(self, symbol: str) -> bool:
        return self.has_symbol(symbol)

    @property
    def name(self) -> str:
        return self._inner.name

    @property
    def options(self) -> LibraryOptions:
        return LibraryOptions(
            rows_per_segment=self._inner.rows_per_segment,
            columns_per_segment=self._inner.columns_per_segment,
            compression=self._inner.compression,
        )

    @property
    def output_format(self) -> OutputFormat:
        return self._output_format

    def _item(self, info: _qdb.VersionInfo, data: Any = None) -> VersionedItem:
        return VersionedItem(
            symbol=info.symbol,
            library=self.name,
            version=info.version,
            metadata=_unpack(info.metadata),
            created=_created(info.created_ns),
            data=data,
        )

    # ------------------------------------------------------------------ writes

    def write(
        self,
        symbol: str,
        data: Any,
        metadata: Any = None,
        prune_previous_versions: bool = False,
        index_column: str | None = None,
    ) -> VersionedItem:
        """Write ``data`` as a new version of ``symbol``.

        Args:
            data: pandas DataFrame/Series, Polars DataFrame/Series or pyarrow Table. A pandas
                ``DatetimeIndex`` becomes the symbol's timeseries index (it must be sorted).
            metadata: Any picklable object stored with the version.
            prune_previous_versions: Delete older versions after writing.
            index_column: For Arrow/Polars input, the timestamp column to use as the sorted
                timeseries index (enables ``date_range`` reads and ``update``).
        """
        n = normalize(data, index_column)
        info = self._inner.write(
            symbol,
            n.table,
            index_column=n.index_column,
            metadata=_pack(metadata),
            normalization=n.normalization_json(),
            prune_previous_versions=prune_previous_versions,
        )
        return self._item(info)

    def append(
        self,
        symbol: str,
        data: Any,
        metadata: Any = None,
        prune_previous_versions: bool = False,
        index_column: str | None = None,
    ) -> VersionedItem:
        """Add rows to the end of ``symbol`` (creating it if needed).

        Columns and dtypes must match the stored data. For timeseries symbols the new rows
        must not start before the stored data ends.
        """
        n = normalize(data, index_column)
        info = self._inner.append(
            symbol,
            n.table,
            index_column=n.index_column,
            metadata=_pack(metadata),
            normalization=n.normalization_json(),
            prune_previous_versions=prune_previous_versions,
        )
        return self._item(info)

    def update(
        self,
        symbol: str,
        data: Any,
        date_range: tuple[Timestamp | None, Timestamp | None] | None = None,
        upsert: bool = False,
        metadata: Any = None,
        prune_previous_versions: bool = False,
        index_column: str | None = None,
    ) -> VersionedItem:
        """Replace the rows of a timeseries symbol in a date range with ``data``.

        The range defaults to the first and last index values of ``data``; pass
        ``date_range`` to replace a wider span (an empty ``data`` deletes the span).
        """
        n = normalize(data, index_column)
        info = self._inner.update(
            symbol,
            n.table,
            date_range=_date_range(date_range),
            upsert=upsert,
            index_column=n.index_column,
            metadata=_pack(metadata),
            normalization=n.normalization_json(),
            prune_previous_versions=prune_previous_versions,
        )
        return self._item(info)

    def write_metadata(self, symbol: str, metadata: Any) -> VersionedItem:
        """Create a new version with the same data and new metadata."""
        return self._item(self._inner.write_metadata(symbol, _pack(metadata)))

    # ------------------------------------------------------------------ reads

    def _read(
        self,
        symbol: str,
        as_of: AsOf,
        columns: Iterable[str] | None,
        output_format: OutputFormat | str | None,
        **kwargs: Any,
    ) -> VersionedItem:
        fmt = OutputFormat.resolve(output_format, self._output_format)
        if isinstance(columns, str):
            raise InvalidInput("columns must be a list of names, not a string")
        is_pandas = fmt is OutputFormat.PANDAS
        result = self._inner.read(
            symbol,
            columns=None if columns is None else list(columns),
            pandas_block=is_pandas,
            object_strings=is_pandas and _PANDAS_MAJOR < 3,
            **_as_of(as_of),
            **kwargs,
        )
        info = result.version
        if result.has_block:
            data = block_to_pandas(result, info.normalization, info.index_column, result.first_row)
        elif result.has_mixed:
            data = mixed_to_pandas(result, info.normalization, info.index_column, result.first_row)
        else:
            table = (
                arrow_pool_to_table(result)
                if result.has_arrow_pool
                else pa.table(result.take_table())
            )
            data = denormalize(table, info.normalization, info.index_column, result.first_row, fmt)
        return self._item(info, data)

    def read(
        self,
        symbol: str,
        as_of: AsOf = None,
        date_range: tuple[Timestamp | None, Timestamp | None] | None = None,
        row_range: tuple[int | None, int | None] | None = None,
        columns: Iterable[str] | None = None,
        output_format: OutputFormat | str | None = None,
        query_builder: QueryBuilder | None = None,
    ) -> VersionedItem:
        """Read a symbol.

        Args:
            as_of: Version number, snapshot name or timestamp (latest version at that time).
            date_range: Inclusive ``(start, end)`` on the timeseries index; either may be None.
            row_range: ``(start, end)`` row positions, Python-slice style (negatives allowed).
            columns: Columns to return. The index is always returned.
            output_format: ``"pandas"`` (default), ``"pyarrow"`` or ``"polars"``.
            query_builder: Filters, projections and aggregations to run in the engine
                (see ``qdb.QueryBuilder``), applied after ``date_range`` and ``row_range``.
        """
        if query_builder is not None:
            return self._query(
                symbol, as_of, date_range, row_range, columns, output_format, query_builder
            )
        return self._read(
            symbol,
            as_of,
            columns,
            output_format,
            date_range=_date_range(date_range),
            row_range=None if row_range is None else tuple(row_range),
        )

    def _query(
        self,
        symbol: str,
        as_of: AsOf,
        date_range: tuple[Timestamp | None, Timestamp | None] | None,
        row_range: tuple[int | None, int | None] | None,
        columns: Iterable[str] | None,
        output_format: OutputFormat | str | None,
        query_builder: QueryBuilder,
    ) -> VersionedItem:
        """``read`` with a QueryBuilder: run the plan in the engine and convert the result."""
        if not isinstance(query_builder, QueryBuilder):
            raise InvalidInput("query_builder must be a qdb.QueryBuilder")
        if isinstance(columns, str):
            raise InvalidInput("columns must be a list of names, not a string")
        fmt = OutputFormat.resolve(output_format, self._output_format)
        # Same order as a plain read: the row range first, then the date range within it.
        clauses = _row_clause(row_range) + _date_clause(date_range) + query_builder._clauses
        version = _as_of(as_of)
        if any(c["type"] == "resample" for c in clauses):
            # Resample buckets depend on the index time zone (see _anchor_resamples).
            desc = self.get_description(symbol, as_of)
            clauses = _anchor_resamples(clauses, desc.schema, desc.index_column, desc.date_range)
            if as_of is None:
                version = {"version": desc.version}  # the version the anchors came from
        is_pandas = fmt is OutputFormat.PANDAS
        result = self._inner.query(
            symbol,
            _wire(clauses),
            columns=None if columns is None else list(columns),
            pandas_block=is_pandas,
            object_strings=is_pandas and _PANDAS_MAJOR < 3,
            **version,
        )
        return self._item(result.data.version, _query_data(result, fmt))

    def scan(self, symbol: str, as_of: AsOf = None) -> pl.LazyFrame:
        """A Polars ``LazyFrame`` over ``symbol``: query it with the Polars API, then collect.

        The version is resolved now; every collect reads that version. Polars runs the
        query while QDB streams the data one row slice at a time, fetching only the columns
        the query uses and, for filters on the timeseries index, only the matching rows.
        Columns appear as stored (as with ``output_format="polars"``). Requires polars.

        >>> lib.scan("prices").filter(pl.col("date") >= datetime(2024, 1, 1)).group_by(
        ...     "ticker").agg(pl.col("close").mean()).collect()
        """
        return scan(self._inner, symbol, _as_of(as_of))

    def head(
        self,
        symbol: str,
        n: int = 5,
        as_of: AsOf = None,
        columns: Iterable[str] | None = None,
        output_format: OutputFormat | str | None = None,
    ) -> VersionedItem:
        """First ``n`` rows (all but the last ``-n`` if negative)."""
        return self._read(symbol, as_of, columns, output_format, head=n)

    def tail(
        self,
        symbol: str,
        n: int = 5,
        as_of: AsOf = None,
        columns: Iterable[str] | None = None,
        output_format: OutputFormat | str | None = None,
    ) -> VersionedItem:
        """Last ``n`` rows (all but the first ``-n`` if negative)."""
        return self._read(symbol, as_of, columns, output_format, tail=n)

    def read_metadata(self, symbol: str, as_of: AsOf = None) -> VersionedItem:
        """Version information and metadata without reading the data."""
        return self._item(self._inner.read_metadata(symbol, **_as_of(as_of)))

    def get_description(self, symbol: str, as_of: AsOf = None) -> SymbolDescription:
        d = self._inner.get_description(symbol, **_as_of(as_of))
        info = d.version
        schema = pa.schema(d.schema)
        date_range = None
        if d.index_start_ns is not None and d.index_end_ns is not None:
            tz = getattr(schema.field(info.index_column).type, "tz", None)
            start, end = pd.Timestamp(d.index_start_ns), pd.Timestamp(d.index_end_ns)
            if tz is not None:
                start, end = (
                    start.tz_localize("UTC").tz_convert(tz),
                    end.tz_localize("UTC").tz_convert(tz),
                )
            date_range = (start, end)
        return SymbolDescription(
            symbol=info.symbol,
            version=info.version,
            created=_created(info.created_ns),
            row_count=d.num_rows,
            index_column=info.index_column,
            date_range=date_range,
            schema=schema,
            num_row_slices=d.num_row_slices,
            num_column_groups=d.num_column_groups,
        )

    # ------------------------------------------------------------------ listing & deletion

    def list_symbols(self) -> list[str]:
        return self._inner.list_symbols()

    def has_symbol(self, symbol: str) -> bool:
        return self._inner.has_symbol(symbol)

    def list_versions(self, symbol: str | None = None) -> list[VersionInfo]:
        """Live versions, newest first, for one symbol or every symbol."""
        return [
            VersionInfo(symbol=s, version=v, created=_created(c), snapshots=list(snaps))
            for s, v, c, snaps in self._inner.list_versions(symbol)
        ]

    def delete(self, symbol: str, versions: int | Iterable[int] | None = None) -> None:
        """Delete a symbol, or only the given versions of it.

        Data captured in snapshots stays readable through those snapshots.
        """
        if versions is None:
            self._inner.delete(symbol)
        elif isinstance(versions, int):
            self._inner.delete_versions(symbol, [versions])
        else:
            self._inner.delete_versions(symbol, list(versions))

    def prune_previous_versions(self, symbol: str) -> None:
        """Delete every version of ``symbol`` except the latest."""
        self._inner.prune_previous_versions(symbol)

    # ------------------------------------------------------------------ snapshots

    def snapshot(
        self,
        snapshot_name: str,
        metadata: Any = None,
        skip_symbols: Iterable[str] | None = None,
        versions: Mapping[str, int] | None = None,
    ) -> None:
        """Record the latest version of every symbol under a name.

        Args:
            skip_symbols: Symbols to leave out.
            versions: Pin these symbols to specific versions instead of their latest.
        """
        self._inner.snapshot(
            snapshot_name,
            metadata=_pack(metadata),
            symbols=None,
            skip_symbols=None if skip_symbols is None else list(skip_symbols),
            versions=None if versions is None else dict(versions),
        )

    def list_snapshots(self) -> dict[str, Any]:
        """Snapshot names mapped to their metadata."""
        return {s.name: _unpack(s.metadata) for s in self._inner.list_snapshots()}

    def delete_snapshot(self, snapshot_name: str) -> None:
        self._inner.delete_snapshot(snapshot_name)
