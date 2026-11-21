"""Lazy Polars queries over a symbol (``Library.scan``).

Polars plans and executes the query; QDB is its data source (a Polars IO plugin) and streams
the symbol one row slice at a time. What Polars pushes down to the source is applied there:

- projection: only the referenced columns are fetched;
- predicate: comparisons of the timeseries index with datetimes become a ``date_range``, so
  only overlapping row slices are fetched; the whole predicate is applied to each slice;
- ``head``/``limit`` (without a filter): only the first rows are fetched.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import pyarrow as pa

from qdb import _qdb
from qdb.query import _I64_MAX, _I64_MIN

try:
    import polars as pl
    from polars.io.plugins import register_io_source
except ImportError:  # polars is an optional dependency
    pl = None

_NS_PER_UNIT = {"Nanoseconds": 1, "Microseconds": 1_000, "Milliseconds": 1_000_000}
# `lit <op> col` is `col <flipped op> lit`.
_FLIPPED = {"Lt": "Gt", "LtEq": "GtEq", "Gt": "Lt", "GtEq": "LtEq", "Eq": "Eq"}
# is_between(lo, hi, closed) as (operator against lo, operator against hi).
_BETWEEN = {
    "Both": ("GtEq", "LtEq"),
    "Left": ("GtEq", "Lt"),
    "Right": ("Gt", "LtEq"),
    "None": ("Gt", "Lt"),
}


def _datetime_ns(node: Any) -> int | None:
    """A datetime literal in nanoseconds, clamped to int64 (stored index values fit in it)."""
    try:
        value, unit, _tz = node["Literal"]["Scalar"]["Datetime"]
        return max(_I64_MIN, min(value * _NS_PER_UNIT[unit], _I64_MAX))
    except (KeyError, TypeError, ValueError):
        return None


def _bound(op: str, ns: int) -> tuple[int, int] | None:
    """Inclusive ``(lo, hi)`` containing every ``index`` with ``index <op> ns``, or None."""
    if op == "Eq":
        return ns, ns
    if op in ("Gt", "GtEq"):
        return min(ns + (op == "Gt"), _I64_MAX), _I64_MAX
    if op in ("Lt", "LtEq"):
        return _I64_MIN, max(ns - (op == "Lt"), _I64_MIN)
    return None


def index_bounds(predicate: pl.Expr, index: str) -> tuple[int, int] | None:
    """Inclusive nanosecond bounds on column ``index`` implied by ``predicate``, if any.

    Recognizes conjunctions (``&``) of comparisons and ``is_between`` with datetime literals,
    read from Polars' JSON form of the expression (as Polars passes it to IO plugins).
    That form is not stable across Polars releases; whatever is not recognized is
    simply not pushed down (the predicate is always applied in full afterwards), so this can
    only make a scan read less.
    """
    try:
        nodes = [json.loads(predicate.meta.serialize(format="json"))]
    except Exception:
        return None
    column = {"Column": index}
    lo, hi, found = _I64_MIN, _I64_MAX, False
    while nodes:
        node = nodes.pop()
        if not isinstance(node, dict):
            continue
        if binary := node.get("BinaryExpr"):
            op, left, right = binary.get("op"), binary.get("left"), binary.get("right")
            if op == "And":
                nodes += [left, right]
                continue
            constraints = []
            if left == column:
                constraints.append((op, right))
            elif right == column and op in _FLIPPED:
                constraints.append((_FLIPPED[op], left))
        else:
            constraints = _between(node.get("Function"), column)
        for op, literal in constraints:
            ns = _datetime_ns(literal)
            if ns is None or (bound := _bound(op, ns)) is None:
                continue
            lo, hi, found = max(lo, bound[0]), min(hi, bound[1]), True
    return (lo, hi) if found else None


def _between(function: Any, column: dict[str, str]) -> list[tuple[str, Any]]:
    """The comparisons of ``column.is_between(lo, hi, closed)``, if ``function`` is one."""
    if not isinstance(function, dict):
        return []
    args = function.get("input")
    between = (function.get("function") or {}).get("Boolean")
    if not (isinstance(between, dict) and "IsBetween" in between):
        return []
    if not (isinstance(args, list) and len(args) == 3 and args[0] == column):
        return []
    closed = _BETWEEN.get(between["IsBetween"].get("closed"), ())
    return list(zip(closed, args[1:], strict=False))


def scan(inner: _qdb.Library, symbol: str, as_of: dict[str, Any]) -> pl.LazyFrame:
    """A LazyFrame over the version of ``symbol`` that ``as_of`` resolves to now."""
    # Older Polars can silently drop filters it fails to hand to an IO plugin.
    if pl is None or tuple(int(p) for p in pl.__version__.split(".")[:2]) < (1, 39):
        raise ImportError("Library.scan requires polars>=1.39: pip install -U polars")
    description = inner.get_description(symbol, **as_of)
    info = description.version
    # Every collect of the LazyFrame reads the version resolved now. Snapshots keep their
    # name: they can hold versions that have since been deleted.
    pinned = as_of if "snapshot" in as_of else {"version": info.version}
    index = info.index_column
    schema = pl.from_arrow(pa.schema(description.schema).empty_table()).schema

    def source(
        with_columns: list[str] | None,
        predicate: pl.Expr | None,
        n_rows: int | None,
        _batch_size: int | None,
    ) -> Iterator[pl.DataFrame]:
        """The IO plugin: stream row slices, applying what Polars pushed down."""
        options: dict[str, Any] = dict(pinned)
        if with_columns is not None:
            options["columns"] = with_columns
        # Polars passes a row limit only without a predicate; with one, it stops pulling
        # batches itself once it has enough rows.
        if predicate is None:
            if n_rows is not None:
                options["head"] = n_rows
        elif index is not None and (bounds := index_bounds(predicate, index)) is not None:
            options["date_range"] = bounds
        stream = inner.scan(symbol, **options)
        for batch in iter(stream.next_batch, None):
            frame = pl.DataFrame(batch)  # zero-copy via the Arrow PyCapsule interface
            if index is not None:
                frame = frame.with_columns(pl.col(index).set_sorted())
            if predicate is not None:
                frame = frame.filter(predicate)
            if with_columns is not None:
                # The engine always returns the index column; drop it unless projected.
                frame = frame.select(with_columns)
            if frame.height:
                yield frame

    return register_io_source(source, schema=schema)
