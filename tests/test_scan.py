from datetime import UTC, date, datetime, timedelta

import numpy as np
import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from polars.testing import assert_frame_equal

import qdb
from qdb import _scan
from qdb.exceptions import SymbolNotFound

START = datetime(2024, 1, 1)
# The Polars release from which predicates reach IO plugins in the form QDB pushes down.
PUSHDOWN = tuple(int(p) for p in pl.__version__.split(".")[:2]) >= (1, 39)
pushdown = pytest.mark.skipif(not PUSHDOWN, reason="index filters push down from polars 1.39")


def frame(n=20, tz=None, unit="ns"):
    ts = pl.datetime_range(
        START, START + timedelta(days=n - 1), "1d", eager=True, time_unit=unit, time_zone=tz
    )
    return pl.DataFrame(
        {
            "ts": ts,
            "x": np.arange(n, dtype=np.int64),
            "y": np.arange(n) * 0.5,
            "g": [f"g{i % 3}" for i in range(n)],
            "z": [None if i % 4 == 0 else i for i in range(n)],
        }
    )


class Spy:
    """Records the options of every engine scan."""

    def __init__(self, inner):
        self.inner = inner
        self.scans = []

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def scan(self, symbol, **options):
        self.scans.append(options)
        return self.inner.scan(symbol, **options)


@pytest.fixture
def ts_lib(small_lib):
    # Written, appended and partly updated (with the same values), so the scan crosses
    # appended row slices and windows into existing segments.
    df = frame()
    small_lib.write("p", df.head(11), index_column="ts")
    small_lib.append("p", df.tail(9), index_column="ts")
    small_lib.update("p", df.slice(4, 4), index_column="ts")
    return small_lib


def d(day):
    return START + timedelta(days=day)


# Queries in the spirit of ArcticDB's QueryBuilder (filter, project, groupby, resample,
# head/tail, row and date ranges) plus general Polars: each must match running the same query
# on the eagerly read frame.
QUERIES = {
    "all": lambda lf: lf,
    "select": lambda lf: lf.select("y", "g"),
    "filter": lambda lf: lf.filter((pl.col("x") > 3) & (pl.col("y") < 8) | (pl.col("g") == "g1")),
    "isin_null": lambda lf: lf.filter(pl.col("g").is_in(["g0", "g2"]) & pl.col("z").is_null()),
    "not": lambda lf: lf.filter(~(pl.col("x") % 2 == 0)),
    "project": lambda lf: lf.with_columns(
        w=pl.col("x") * pl.col("y") + 1, u=pl.col("g").str.len_chars()
    ),
    "groupby": lambda lf: (
        lf.group_by("g")
        .agg(
            pl.col("x").sum(),
            pl.col("y").mean().alias("mean"),
            pl.col("y").min().alias("min"),
            pl.col("y").max().alias("max"),
            pl.col("z").count(),
            pl.col("x").first().alias("first"),
            pl.col("x").last().alias("last"),
        )
        .sort("g")
    ),
    "resample": lambda lf: lf.group_by_dynamic("ts", every="3d").agg(pl.col("y").sum()),
    "head": lambda lf: lf.head(4),
    "tail": lambda lf: lf.tail(4),
    "slice": lambda lf: lf.slice(5, 7),
    "date_range": lambda lf: lf.filter(pl.col("ts").is_between(d(4), d(9))),
    "date_range_head": lambda lf: lf.filter(pl.col("ts") > d(4)).head(2),
    "date_and_value": lambda lf: lf.filter(
        pl.col("ts") >= d(2), pl.col("ts") < d(15), pl.col("x") % 3 == 0
    ),
    "date_or_value": lambda lf: lf.filter((pl.col("ts") > d(16)) | (pl.col("x") == 1)),
    "date_literal": lambda lf: lf.filter(pl.col("ts") <= date(2024, 1, 5)),
    "empty": lambda lf: lf.filter(pl.col("ts") > d(100)),
    "sort": lambda lf: lf.sort("g", "x", descending=[False, True]),
    "window": lambda lf: lf.with_columns(c=pl.col("x").cum_sum().over("g")),
    "count": lambda lf: lf.select(pl.len()),
    "unique": lambda lf: lf.select(pl.col("g").unique().sort()),
}


@pytest.mark.parametrize("query", QUERIES.values(), ids=QUERIES.keys())
def test_query_matches_eager_polars(ts_lib, query):
    expected = query(ts_lib.read("p", output_format="polars").data.lazy()).collect()
    assert_frame_equal(query(ts_lib.scan("p")).collect(), expected)


def test_join_and_concat_of_scans(ts_lib):
    ts_lib.write("q", frame(5).select("g", v=pl.col("x") * 10))
    eager = ts_lib.read("p", output_format="polars").data
    joined = ts_lib.scan("p").join(ts_lib.scan("q").unique("g"), on="g").sort("x").collect()
    assert joined.height == eager.height
    stacked = pl.concat([ts_lib.scan("p"), ts_lib.scan("p")]).collect()
    assert_frame_equal(stacked, pl.concat([eager, eager]))


@pushdown
def test_pushdown(ts_lib, monkeypatch):
    spy = Spy(ts_lib._inner)
    monkeypatch.setattr(ts_lib, "_inner", spy)
    lf = ts_lib.scan("p")

    lf.select("y").collect()
    assert spy.scans[-1]["columns"] == ["y"]

    lf.head(3).collect()
    assert spy.scans[-1]["head"] == 3

    ns = int(np.datetime64(d(4), "ns").astype(np.int64))
    lf.filter(pl.col("ts") >= d(4), pl.col("x") > 0).collect()
    assert spy.scans[-1]["date_range"] == (ns, 2**63 - 1)

    lf.filter((pl.col("ts") >= d(4)) | (pl.col("x") > 0)).collect()
    assert "date_range" not in spy.scans[-1]


@pytest.mark.parametrize(
    ("tz", "unit"), [(None, "ns"), ("America/New_York", "ns"), (None, "us"), ("UTC", "ms")]
)
def test_index_filter_with_time_zones_and_units(small_lib, monkeypatch, tz, unit):
    df = frame(tz=tz, unit=unit)
    small_lib.write("p", df, index_column="ts")
    spy = Spy(small_lib._inner)
    monkeypatch.setattr(small_lib, "_inner", spy)
    lo, hi = df["ts"][3], df["ts"][11]
    out = small_lib.scan("p").filter(pl.col("ts") > lo, pl.col("ts") <= hi).collect()
    assert out["x"].to_list() == list(range(4, 12))
    if PUSHDOWN:
        # Polars widens bounds given in microseconds to cover nanosecond columns.
        start, end = spy.scans[-1]["date_range"]
        ns = df["ts"].dt.epoch("ns")
        assert ns[3] < start <= ns[4] and ns[11] <= end < ns[12]


MAX = 2**63 - 1
MIN = -(2**63)


def ns(day):
    return int(np.datetime64(d(day), "ns").astype(np.int64))


@pytest.mark.parametrize(
    ("closed", "expected"),
    [
        ("both", (ns(3), ns(6))),
        ("left", (ns(3), ns(6) - 1)),
        ("right", (ns(3) + 1, ns(6))),
        ("none", (ns(3) + 1, ns(6) - 1)),
    ],
)
@pushdown
def test_index_bounds_is_between(closed, expected):
    assert _scan.index_bounds(pl.col("ts").is_between(d(3), d(6), closed=closed), "ts") == expected


@pushdown
def test_index_bounds_recognized_shapes():
    bounds, ts, lit = _scan.index_bounds, pl.col("ts"), pl.lit(d(2))
    assert bounds(ts == lit, "ts") == (ns(2), ns(2))
    assert bounds(lit < ts, "ts") == (ns(2) + 1, MAX)
    assert bounds(lit >= ts, "ts") == (MIN, ns(2))
    assert bounds((ts <= d(5)) & (ts > lit) & (pl.col("x") > 1), "ts") == (ns(2) + 1, ns(5))
    assert bounds(pl.col("other") > lit, "ts") is None
    assert bounds(ts.is_null(), "ts") is None
    assert bounds(ts != lit, "ts") is None
    # Bounds stay within int64 even for extreme literals.
    assert bounds(ts > datetime(9999, 12, 31), "ts") == (MAX, MAX)
    assert bounds(pl.lit(datetime(1, 1, 1)) <= ts, "ts") == (MIN, MAX)
    assert bounds(~(ts > lit), "ts") is None
    assert bounds((ts > lit) | (ts < lit), "ts") is None


@settings(max_examples=40, deadline=None)
@given(
    st.lists(
        st.tuples(
            st.sampled_from(["<", "<=", ">", ">=", "==", "between"]),
            st.integers(-2, 22),
            st.integers(-2, 22),
        ),
        min_size=1,
        max_size=3,
    )
)
def test_index_filters_match_eager(conditions):
    lib = qdb.Arctic("mem://").create_library("h", qdb.LibraryOptions(rows_per_segment=3))
    df = frame()
    lib.write("p", df, index_column="ts")
    ts = pl.col("ts")
    ops = {
        "<": lambda a, _: ts < d(a),
        "<=": lambda a, _: ts <= d(a),
        ">": lambda a, _: ts > d(a),
        ">=": lambda a, _: ts >= d(a),
        "==": lambda a, _: ts == d(a),
        "between": lambda a, b: ts.is_between(d(a), d(b)),
    }
    predicates = [ops[op](a, b) for op, a, b in conditions]
    assert_frame_equal(lib.scan("p").filter(*predicates).collect(), df.filter(*predicates))


def test_version_is_pinned_when_scanned(ts_lib):
    lf = ts_lib.scan("p")
    ts_lib.write("p", frame(3), index_column="ts")
    assert lf.select(pl.len()).collect().item() == 20
    assert ts_lib.scan("p").select(pl.len()).collect().item() == 3
    assert ts_lib.scan("p", as_of=0).select(pl.len()).collect().item() == 11


def test_snapshot_scan_survives_version_deletion(ts_lib):
    ts_lib.snapshot("snap")
    ts_lib.write("p", frame(3), index_column="ts")
    ts_lib.delete("p", versions=[0, 1, 2])
    assert ts_lib.scan("p", as_of="snap").select(pl.len()).collect().item() == 20


def test_symbols_without_an_index_and_from_pandas(small_lib):
    small_lib.write("plain", pl.DataFrame({"a": [5, 1, 4, 2, 3]}))
    out = small_lib.scan("plain").filter(pl.col("a") > 2).head(2).collect()
    assert out["a"].to_list() == [5, 4]
    pdf = frame(7).to_pandas().set_index("ts")
    small_lib.write("pd", pdf)
    assert_frame_equal(
        small_lib.scan("pd").collect(), small_lib.read("pd", output_format="polars").data
    )


def test_empty_symbol(small_lib):
    small_lib.write("e", frame().head(0), index_column="ts")
    out = small_lib.scan("e").filter(pl.col("ts") > d(1)).collect()
    assert out.height == 0
    assert out.schema == frame().schema


def test_missing_symbol_raises_eagerly(small_lib):
    with pytest.raises(SymbolNotFound):
        small_lib.scan("nope")


def test_scan_requires_polars(ts_lib, monkeypatch):
    monkeypatch.setattr(_scan, "pl", None)
    with pytest.raises(ImportError, match="polars"):
        ts_lib.scan("p")


def test_scan_rejects_polars_that_drops_filters(ts_lib, monkeypatch):
    monkeypatch.setattr(pl, "__version__", "1.27.1")
    with pytest.raises(ImportError, match=r"polars>=1\.28"):
        ts_lib.scan("p")


def test_tz_aware_literal_on_naive_index_is_rejected_by_polars(ts_lib):
    with pytest.raises(pl.exceptions.PolarsError):
        ts_lib.scan("p").filter(pl.col("ts") > datetime(2024, 1, 2, tzinfo=UTC)).collect()
