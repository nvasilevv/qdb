"""ArcticDB-style ``QueryBuilder``: filters, projections, group-by and resample run in the engine.

>>> q = QueryBuilder()
>>> q = q[(q["price"] > 100) & q["ticker"].isin(["AAPL", "MSFT"])]
>>> q = q.groupby("ticker").agg({"volume": "sum", "vwap": ("price", "mean")})
>>> lib.read("trades", query_builder=q).data

The builder only records clauses; ``Library.read`` sends them to the engine as JSON.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping
from datetime import date, datetime
from typing import Any

import numpy as np
import pandas as pd
from pandas.tseries.frequencies import to_offset

from qdb.exceptions import InvalidInput

_AGGREGATIONS = ("sum", "mean", "min", "max", "count", "first", "last")
_ORIGINS = ("epoch", "start", "end", "start_day", "end_day")


def _ns(value: Any) -> int:
    ts = pd.Timestamp(value)
    if ts is pd.NaT:
        raise InvalidInput("timestamp must not be NaT")
    return int(ts.as_unit("ns").value)


def _scalar(value: Any) -> Any:
    """A literal in wire form: a JSON scalar, or ``{"ts": ns}`` for timestamps."""
    if value is None or isinstance(value, str | bool):
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, int | np.integer):
        return int(value)
    if isinstance(value, float | np.floating):
        value = float(value)
        if np.isnan(value):
            return None  # compares like a missing value: never equal, always unequal
        if np.isinf(value):
            raise InvalidInput("infinite literals are not supported")
        return value
    if isinstance(value, pd.Timestamp | datetime | date | np.datetime64):
        return {"ts": _ns(value)}
    raise InvalidInput(f"unsupported literal {value!r} of type {type(value).__name__}")


def _node(value: Any) -> dict[str, Any]:
    if isinstance(value, ExpressionNode):
        return value._node
    scalar = _scalar(value)
    return scalar if isinstance(scalar, dict) else {"value": scalar}


def _values(args: tuple[Any, ...]) -> list[Any]:
    if len(args) == 1 and isinstance(
        args[0], list | tuple | set | frozenset | np.ndarray | pd.Index
    ):
        args = tuple(args[0])
    return [_scalar(v) for v in args]


class ExpressionNode:
    """A column, literal or operation in a query expression (built with ``q["col"]``)."""

    __slots__ = ("_node",)

    def __init__(self, node: dict[str, Any]):
        self._node = node

    def _op(self, op: str, *others: Any) -> ExpressionNode:
        return ExpressionNode({"op": op, "args": [self._node, *(_node(o) for o in others)]})

    def _rop(self, op: str, other: Any) -> ExpressionNode:
        return ExpressionNode({"op": op, "args": [_node(other), self._node]})

    def __eq__(self, other: Any) -> ExpressionNode:  # type: ignore[override]
        return self._op("eq", other)

    def __ne__(self, other: Any) -> ExpressionNode:  # type: ignore[override]
        return self._op("ne", other)

    def __lt__(self, other: Any) -> ExpressionNode:
        return self._op("lt", other)

    def __le__(self, other: Any) -> ExpressionNode:
        return self._op("le", other)

    def __gt__(self, other: Any) -> ExpressionNode:
        return self._op("gt", other)

    def __ge__(self, other: Any) -> ExpressionNode:
        return self._op("ge", other)

    def __and__(self, other: Any) -> ExpressionNode:
        return self._op("and", other)

    def __or__(self, other: Any) -> ExpressionNode:
        return self._op("or", other)

    def __xor__(self, other: Any) -> ExpressionNode:
        return self._op("xor", other)

    def __rand__(self, other: Any) -> ExpressionNode:
        return self._rop("and", other)

    def __ror__(self, other: Any) -> ExpressionNode:
        return self._rop("or", other)

    def __rxor__(self, other: Any) -> ExpressionNode:
        return self._rop("xor", other)

    def __invert__(self) -> ExpressionNode:
        return self._op("not")

    def __neg__(self) -> ExpressionNode:
        return self._op("neg")

    def __abs__(self) -> ExpressionNode:
        return self._op("abs")

    def __add__(self, other: Any) -> ExpressionNode:
        return self._op("add", other)

    def __sub__(self, other: Any) -> ExpressionNode:
        return self._op("sub", other)

    def __mul__(self, other: Any) -> ExpressionNode:
        return self._op("mul", other)

    def __truediv__(self, other: Any) -> ExpressionNode:
        return self._op("div", other)

    def __pow__(self, other: Any) -> ExpressionNode:
        return self._op("pow", other)

    def __radd__(self, other: Any) -> ExpressionNode:
        return self._rop("add", other)

    def __rsub__(self, other: Any) -> ExpressionNode:
        return self._rop("sub", other)

    def __rmul__(self, other: Any) -> ExpressionNode:
        return self._rop("mul", other)

    def __rtruediv__(self, other: Any) -> ExpressionNode:
        return self._rop("div", other)

    def __rpow__(self, other: Any) -> ExpressionNode:
        return self._rop("pow", other)

    def __bool__(self) -> bool:
        raise InvalidInput("use & | ~ instead of and / or / not in query expressions")

    __hash__ = None  # type: ignore[assignment]

    def isin(self, *values: Any) -> ExpressionNode:
        return ExpressionNode({"op": "isin", "args": [self._node], "values": _values(values)})

    def isnotin(self, *values: Any) -> ExpressionNode:
        return ExpressionNode({"op": "isnotin", "args": [self._node], "values": _values(values)})

    def isnull(self) -> ExpressionNode:
        return self._op("isnull")

    def notnull(self) -> ExpressionNode:
        return self._op("notnull")

    isna = isnull
    notna = notnull

    def regex_match(self, pattern: str) -> ExpressionNode:
        if not isinstance(pattern, str):
            raise InvalidInput("regex_match takes a pattern string")
        return ExpressionNode({"op": "regex_match", "args": [self._node], "pattern": pattern})

    def __repr__(self) -> str:
        return f"ExpressionNode({json.dumps(self._node)})"


def where(condition: Any, left: Any, right: Any) -> ExpressionNode:
    """``left`` where ``condition`` holds, else ``right`` (like ``numpy.where``)."""
    return ExpressionNode({"op": "where", "args": [_node(condition), _node(left), _node(right)]})


class QueryBuilder:
    """Clauses applied in order when passed to ``Library.read(query_builder=...)``.

    Supported: filters (``q[expr]``), ``apply``, ``groupby(...).agg(...)``,
    ``resample(...).agg(...)``, ``head``, ``tail``, ``row_range`` and ``date_range``.
    Aggregations: sum, mean, min, max, count, first, last (missing values and NaN are
    skipped). Group-by results are sorted by key; resample drops empty buckets.
    """

    def __init__(self) -> None:
        self._clauses: list[dict[str, Any]] = []

    def __getitem__(self, item: Any) -> Any:
        if isinstance(item, str):
            return ExpressionNode({"col": item})
        if isinstance(item, ExpressionNode):
            self._clauses.append({"type": "filter", "expr": item._node})
            return self
        raise InvalidInput(f"expected a column name or an expression, got {item!r}")

    def __getattr__(self, name: str) -> ExpressionNode:
        if name.startswith("_"):
            raise AttributeError(name)
        return ExpressionNode({"col": name})

    def apply(self, name: str, expr: Any) -> QueryBuilder:
        """Add (or replace) column ``name`` with the value of ``expr``."""
        if not isinstance(name, str):
            raise InvalidInput("apply takes a column name string")
        self._clauses.append({"type": "apply", "name": name, "expr": _node(expr)})
        return self

    def groupby(self, name: str) -> QueryBuilder:
        """Group by one column; must be followed by ``agg``."""
        if not isinstance(name, str):
            raise InvalidInput("groupby takes one column name")
        self._clauses.append({"type": "groupby", "column": name})
        return self

    def resample(
        self,
        rule: str | pd.DateOffset,
        closed: str | None = None,
        label: str | None = None,
        offset: str | pd.Timedelta | None = None,
        origin: str | pd.Timestamp = "epoch",
    ) -> QueryBuilder:
        """Bucket a timeseries by a fixed frequency (ns, us, ms, s, min, h, D and multiples
        such as ``1h30min``); must be followed by ``agg``."""
        try:
            rule_ns = int(to_offset(rule).nanos)
        except (ValueError, TypeError):
            raise InvalidInput(
                f"frequency {rule!r} is not supported: use a fixed frequency such as "
                "'5min', '1h30min' or '2D'"
            ) from None
        try:
            offset_ns = int(pd.Timedelta(offset).value) if offset else 0
        except (ValueError, TypeError):
            raise InvalidInput(f"offset must be a timedelta, got {offset!r}") from None
        if isinstance(origin, str):
            if origin not in _ORIGINS:
                raise InvalidInput(f"origin must be a timestamp or one of {_ORIGINS}")
            wire_origin: Any = origin
        else:
            wire_origin = {"ts": _ns(origin)}
        default = "right" if origin in ("end", "end_day") else "left"
        for name, value in (("closed", closed), ("label", label)):
            if value not in (None, "left", "right"):
                raise InvalidInput(f"{name} must be 'left', 'right' or None, got {value!r}")
        self._clauses.append(
            {
                "type": "resample",
                "rule_ns": rule_ns,
                "offset_ns": offset_ns,
                "origin": wire_origin,
                "closed": closed or default,
                "label": label or default,
            }
        )
        return self

    def agg(self, aggregations: Mapping[str, str | tuple[str, str]]) -> QueryBuilder:
        """Aggregate the preceding ``groupby`` or ``resample``.

        ``{"col": "sum"}`` aggregates ``col`` into a column of the same name;
        ``{"out": ("col", "max")}`` names the output.
        """
        last = self._clauses[-1] if self._clauses else {}
        if last.get("type") not in ("groupby", "resample") or "aggs" in last:
            raise InvalidInput("agg only makes sense right after groupby or resample")
        if not aggregations:
            raise InvalidInput("agg needs at least one aggregation")
        specs = []
        for out, spec in aggregations.items():
            if isinstance(spec, str):
                column, fn = out, spec
            elif (
                isinstance(spec, tuple) and len(spec) == 2 and all(isinstance(s, str) for s in spec)
            ):
                column, fn = spec
            else:
                raise InvalidInput(f"aggregation for {out!r} must be 'fn' or ('column', 'fn')")
            fn = fn.lower()
            if fn not in _AGGREGATIONS:
                raise InvalidInput(f"unknown aggregation {fn!r}; expected one of {_AGGREGATIONS}")
            specs.append([out, column, fn])
        last["aggs"] = specs
        return self

    def head(self, n: int = 5) -> QueryBuilder:
        """The first ``n`` rows (all but the last ``-n`` if negative)."""
        self._clauses.append({"type": "head", "n": int(n)})
        return self

    def tail(self, n: int = 5) -> QueryBuilder:
        """The last ``n`` rows (all but the first ``-n`` if negative)."""
        self._clauses.append({"type": "tail", "n": int(n)})
        return self

    def row_range(self, row_range: tuple[int | None, int | None]) -> QueryBuilder:
        """Rows ``[start, end)`` by position, like ``df.iloc[start:end]``."""
        start, end = row_range
        for v in (start, end):
            if v is not None and not isinstance(v, int | np.integer):
                raise InvalidInput("row_range bounds must be integers or None")
        if end is None and not start:
            return self
        self._clauses.append({"type": "row_range", "start": start, "end": end})
        return self

    def date_range(self, date_range: tuple[Any, Any]) -> QueryBuilder:
        """Rows whose index is in the inclusive ``(start, end)``; either may be None."""
        try:
            start, end = date_range
        except (TypeError, ValueError):
            raise InvalidInput("date_range must be a (start, end) tuple") from None
        self._clauses.append(
            {
                "type": "date_range",
                "start": None if start is None else _ns(start),
                "end": None if end is None else _ns(end),
            }
        )
        return self

    def then(self, other: QueryBuilder) -> QueryBuilder:
        """Append ``other``'s clauses."""
        self._clauses = self._clauses + copy.deepcopy(other._clauses)
        return self

    def prepend(self, other: QueryBuilder) -> QueryBuilder:
        """Insert ``other``'s clauses before these."""
        self._clauses = copy.deepcopy(other._clauses) + self._clauses
        return self

    def _plan(self, prefix: list[dict[str, Any]] | None = None) -> str:
        clauses = [*(prefix or []), *self._clauses]
        for c in clauses:
            if c["type"] in ("groupby", "resample") and "aggs" not in c:
                raise InvalidInput(f"{c['type']} must be followed by agg")
        return json.dumps({"clauses": clauses}, allow_nan=False)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, QueryBuilder) and self._clauses == other._clauses

    __hash__ = None  # type: ignore[assignment]

    def __repr__(self) -> str:
        return f"QueryBuilder({json.dumps(self._clauses)})"


def _date_clause(date_range: tuple[Any, Any] | None) -> list[dict[str, Any]]:
    if date_range is None:
        return []
    return QueryBuilder().date_range(date_range)._clauses


def _row_clause(row_range: tuple[int | None, int | None] | None) -> list[dict[str, Any]]:
    if row_range is None:
        return []
    return QueryBuilder().row_range(tuple(row_range))._clauses


__all__ = ["ExpressionNode", "QueryBuilder", "where"]
