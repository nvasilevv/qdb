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
import pyarrow as pa
from pandas.tseries.frequencies import to_offset
from pandas.tseries.offsets import Day, Tick

from qdb.exceptions import InvalidInput

_AGGREGATIONS = ("sum", "mean", "min", "max", "count", "first", "last")
_ORIGINS = ("epoch", "start", "end", "start_day", "end_day")
_DAY_NS = 86_400_000_000_000
_I64_MIN = -(2**63)
_I64_MAX = 2**63 - 1
_UTC_NAMES = {"UTC", "Etc/UTC", "utc", "Z", "+00:00"}
# Clauses after which a resample's rows are not the stored rows.
_NARROWING = ("filter", "head", "tail", "row_range", "date_range", "groupby", "resample")


def _ns(value: Any) -> int:
    """Nanoseconds since the epoch (UTC for tz-aware values)."""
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


def _rule_ns(rule: str | pd.DateOffset) -> tuple[int, bool]:
    """A resample rule's length in ns, and whether it is in calendar days.

    On a timezone-aware index pandas bins ``D`` rules by local calendar day, following DST
    (in every supported pandas version, although pandas < 3 calls ``Day`` a ``Tick``); hours
    and smaller are fixed lengths.
    """
    try:
        offset = to_offset(rule)
    except (ValueError, TypeError):
        offset = None
    if isinstance(offset, Day) and offset.n > 0:
        return int(offset.n) * _DAY_NS, True
    if isinstance(offset, Tick) and offset.n > 0:
        return int(offset.nanos), False
    raise InvalidInput(
        f"frequency {rule!r} is not supported: use a fixed frequency such as "
        "'5min', '1h30min' or '2D'"
    )


def _node(value: Any) -> dict[str, Any]:
    """An expression or a literal as a wire-format node."""
    if isinstance(value, ExpressionNode):
        return value._node
    scalar = _scalar(value)
    return scalar if isinstance(scalar, dict) else {"value": scalar}


def _values(args: tuple[Any, ...]) -> list[Any]:
    """``isin`` arguments as wire literals; one list-like argument is unpacked."""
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
        """``self <op> others``."""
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
        """True where the string contains a match for ``pattern`` (a search, not a full match)."""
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
        """``q["col"]`` is a column; ``q[expr]`` adds a filter."""
        if isinstance(item, str):
            return ExpressionNode({"col": item})
        if isinstance(item, ExpressionNode):
            self._clauses.append({"type": "filter", "expr": item._node})
            return self
        raise InvalidInput(f"expected a column name or an expression, got {item!r}")

    def __getattr__(self, name: str) -> ExpressionNode:
        """``q.col`` is ``q["col"]``."""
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
        such as ``1h30min``); must be followed by ``agg``.

        On a timezone-aware index buckets are anchored in local time, as in pandas; calendar
        days (``D``) are only supported in UTC, use ``24h`` elsewhere.
        """
        rule_ns, calendar_day = _rule_ns(rule)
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
                # Not sent to the engine: checked against the index time zone at read time.
                "_calendar_day": calendar_day,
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
        last["aggs"] = [_agg_spec(out, spec) for out, spec in aggregations.items()]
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
        """The plan JSON for the engine, after ``prefix`` clauses."""
        return _wire([*(prefix or []), *self._clauses])

    def __eq__(self, other: object) -> bool:
        """Builders are equal when they hold the same clauses."""
        return isinstance(other, QueryBuilder) and self._clauses == other._clauses

    __hash__ = None  # type: ignore[assignment]

    def __repr__(self) -> str:
        return f"QueryBuilder({json.dumps(self._clauses)})"


def _agg_spec(out: str, spec: str | tuple[str, str]) -> list[str]:
    """One ``agg`` entry as the engine's ``[out, column, fn]``."""
    if isinstance(spec, str):
        column, fn = out, spec
    elif isinstance(spec, tuple) and len(spec) == 2 and all(isinstance(s, str) for s in spec):
        column, fn = spec
    else:
        raise InvalidInput(f"aggregation for {out!r} must be 'fn' or ('column', 'fn')")
    fn = fn.lower()
    if fn not in _AGGREGATIONS:
        raise InvalidInput(f"unknown aggregation {fn!r}; expected one of {_AGGREGATIONS}")
    return [out, column, fn]


def _wire(clauses: list[dict[str, Any]]) -> str:
    """Validate clauses and encode them as the engine's plan JSON (private keys dropped)."""
    for c in clauses:
        if c["type"] in ("groupby", "resample") and "aggs" not in c:
            raise InvalidInput(f"{c['type']} must be followed by agg")
    public = [{k: v for k, v in c.items() if not k.startswith("_")} for c in clauses]
    return json.dumps({"clauses": public}, allow_nan=False)


# Aggregations whose output has the input column's type (the engine casts back).
_SAME_TYPE_AGGREGATIONS = ("first", "last", "min", "max", "mean")


def _anchor_resamples(
    clauses: list[dict[str, Any]],
    schema: Any,
    index: str | None,
    span: tuple[pd.Timestamp, pd.Timestamp] | None,
) -> list[dict[str, Any]]:
    """Make resample buckets on a timezone-aware index match pandas.

    pandas anchors them in the index's local time: ``origin="epoch"`` is local 1970-01-01
    00:00 and ``start_day``/``end_day`` are local midnights. The engine buckets UTC
    nanoseconds, so those origins are rewritten as the UTC instants pandas uses.

    Each resample is checked against the type of its *current* index, tracked through the
    clauses: stored columns have their stored types (``schema``), ``apply`` outputs are
    unknown (rejected as a resample index), and after a group-by or resample the key keeps
    its type while first/last/min/max/mean outputs take their input's. Calendar days follow
    DST, which fixed-length buckets cannot, so they are rejected outside UTC;
    ``start_day``/``end_day`` after a clause that changes the rows would need local midnights
    of rows only the engine sees (``span`` is the stored index's), so they are rejected too.
    """
    types: dict[str, Any] = {field.name: field.type for field in schema}
    current = index
    out = []
    for position, clause in enumerate(clauses):
        kind = clause["type"]
        if kind == "apply":
            types[clause["name"]] = None  # unknown until the engine evaluates it
        if kind in ("groupby", "resample"):
            key = clause["column"] if kind == "groupby" else current
            if kind == "resample" and key is not None:
                clause = _anchor_one(clause, key, types, clauses[:position], span)
            outputs = {}
            for name, column, fn in clause.get("aggs", []):
                same = fn in _SAME_TYPE_AGGREGATIONS
                outputs[name] = types.get(column) if same else pa.float64()
            if key is not None:
                outputs[key] = types.get(key)  # the key stays the index (outputs may not clash)
            types, current = outputs, key
        out.append(clause)
    return out


def _anchor_one(
    clause: dict[str, Any],
    key: str,
    types: dict[str, Any],
    earlier: list[dict[str, Any]],
    span: tuple[pd.Timestamp, pd.Timestamp] | None,
) -> dict[str, Any]:
    """One resample on index ``key`` (see ``_anchor_resamples``)."""
    if key in types and types[key] is None:
        raise InvalidInput(
            f"cannot resample on '{key}': it is made by apply, so its time zone is not known "
            "before the query runs"
        )
    tz = getattr(types.get(key), "tz", None)
    if tz is None or str(tz) in _UTC_NAMES:
        return clause  # naive or UTC (or not a timestamp, which the engine rejects)
    if clause.get("_calendar_day"):
        raise InvalidInput(
            f"resampling by calendar days on an index in time zone {tz} is not supported "
            "(days there are not always 24 hours); use '24h' for fixed-length days"
        )
    clause = dict(clause)
    origin = clause["origin"]
    if origin == "epoch":
        clause["origin"] = {"ts": _ns(pd.Timestamp("1970-01-01", tz=tz))}
    elif origin in ("start_day", "end_day"):
        if any(c["type"] in _NARROWING for c in earlier):
            raise InvalidInput(
                f"origin {origin!r} after a filter, row or date range or aggregation is not "
                f"supported on an index in time zone {tz}; use 'start'/'end' or a timestamp"
            )
        if span is not None:
            first, last = span
            local = first.normalize() if origin == "start_day" else last.ceil("D")
            clause["origin"] = {"ts": _ns(local)}
    return clause


def _date_clause(date_range: tuple[Any, Any] | None) -> list[dict[str, Any]]:
    """``read``'s ``date_range`` as a clause (empty if not given)."""
    if date_range is None:
        return []
    return QueryBuilder().date_range(date_range)._clauses


def _row_clause(row_range: tuple[int | None, int | None] | None) -> list[dict[str, Any]]:
    """``read``'s ``row_range`` as a clause (empty if not given)."""
    if row_range is None:
        return []
    return QueryBuilder().row_range(tuple(row_range))._clauses


__all__ = ["ExpressionNode", "QueryBuilder", "where"]
