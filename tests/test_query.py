"""QueryBuilder results checked against the same operations in pandas."""

import copy

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

import qdb.library as qdb_library
from qdb import QueryBuilder, where
from qdb.exceptions import InvalidInput, SymbolNotFound

N = 60


@pytest.fixture
def df():
    rng = np.random.default_rng(7)
    f = rng.normal(size=N)
    f[[3, 17, 40]] = np.nan
    s = rng.choice(["apple", "banana", "cherry", "date"], size=N).astype(object)
    s[[5, 22]] = None
    return pd.DataFrame(
        {
            "i": rng.integers(-50, 50, size=N),
            "u": rng.integers(0, 10, size=N).astype("uint16"),
            "f": f,
            "s": s,
            "b": rng.random(N) > 0.5,
            "g": rng.choice(["x", "y", "z"], size=N),
        },
        index=pd.date_range("2024-01-01 00:07", periods=N, freq="7min", name="ts"),
    )


@pytest.fixture
def lib(small_lib, df):
    small_lib.write("ts", df)
    small_lib.write("plain", df.reset_index(drop=True))
    return small_lib


def run(lib, q, symbol="ts", **kwargs):
    return lib.read(symbol, query_builder=q, **kwargs).data


FILTERS = [
    (lambda q: q["i"] > 10, lambda d: d.i > 10),
    (lambda q: q["f"] <= 0.25, lambda d: d.f <= 0.25),
    (lambda q: q["f"] != 0.5, lambda d: d.f != 0.5),
    (lambda q: q["u"] == 3, lambda d: d.u == 3),
    (lambda q: 0 < q["i"], lambda d: 0 < d.i),  # noqa: SIM300 (reflected operator)
    (lambda q: q["i"] > 2.5, lambda d: d.i > 2.5),
    (lambda q: (q["i"] > 0) & (q["f"] > 0), lambda d: (d.i > 0) & (d.f > 0)),
    (lambda q: (q["i"] > 30) | (q["s"] == "apple"), lambda d: (d.i > 30) | (d.s == "apple")),
    (lambda q: (q["i"] > 0) ^ q["b"], lambda d: (d.i > 0) ^ d.b),
    (lambda q: ~(q["s"] == "apple"), lambda d: ~(d.s == "apple")),
    (lambda q: q["b"], lambda d: d.b),
    (lambda q: q["s"].isin(["apple", "date"]), lambda d: d.s.isin(["apple", "date"])),
    (lambda q: q["s"].isnotin("apple", "date"), lambda d: ~d.s.isin(["apple", "date"])),
    (lambda q: q["u"].isin([1, 2, 300]), lambda d: d.u.isin([1, 2, 300])),
    (lambda q: q["f"].isnull(), lambda d: d.f.isna()),
    (lambda q: q["s"].notnull(), lambda d: d.s.notna()),
    (lambda q: q["s"].regex_match("an"), lambda d: d.s.str.contains("an", na=False)),
    (lambda q: q["i"] * 2 + q["u"] > 20, lambda d: d.i * 2 + d.u.astype(int) > 20),
    (lambda q: abs(q["i"]) < 10, lambda d: d.i.abs() < 10),
    (lambda q: -q["i"] > 10, lambda d: -d.i > 10),
    (lambda q: q["i"] / 4 > 2, lambda d: d.i / 4 > 2),
    (lambda q: q["u"] ** 2 > 40, lambda d: d.u.astype(int) ** 2 > 40),
    (
        lambda q: where(q["b"], q["i"] > 0, q["f"] > 0),
        lambda d: np.where(d.b, d.i > 0, d.f > 0),
    ),
    (
        lambda q: q["ts"] >= pd.Timestamp("2024-01-01 03:00"),
        lambda d: d.index >= pd.Timestamp("2024-01-01 03:00"),
    ),
    (
        lambda q: (q["ts"] > pd.Timestamp("2024-01-01 02:00")) & (q["i"] > 0),
        lambda d: (d.index > pd.Timestamp("2024-01-01 02:00")) & (d.i > 0),
    ),
]


@pytest.mark.parametrize("make_q, make_mask", FILTERS)
def test_filters_match_pandas(lib, df, make_q, make_mask):
    q = QueryBuilder()
    q = q[make_q(q)]
    expected = df[np.asarray(make_mask(df), dtype=bool)]
    pd.testing.assert_frame_equal(run(lib, q), expected, check_freq=False)


def test_filter_on_range_indexed_symbol(lib, df):
    q = QueryBuilder()
    q = q[q["i"] > 0]
    got = run(lib, q, "plain")
    expected = df.reset_index(drop=True)
    expected = expected[expected.i > 0].reset_index(drop=True)
    pd.testing.assert_frame_equal(got, expected)


def test_apply_adds_and_replaces_columns(lib, df):
    q = QueryBuilder()
    q = q.apply("ratio", q["i"] / (q["u"] + 1))
    q = q.apply("i", q["i"] * 10)
    q = q.apply("pick", where(q["b"], q["i"], 0))
    got = run(lib, q)
    expected = df.assign(ratio=df.i / (df.u.astype(int) + 1), i=df.i * 10)
    expected["pick"] = np.where(expected.b, expected.i, 0)
    pd.testing.assert_frame_equal(got, expected, check_freq=False)


def test_columns_limit_output(lib, df):
    q = QueryBuilder()
    q = q[q["f"] > 0].apply("double", q["i"] * 2)
    got = run(lib, q, columns=["u"])
    sub = df[df.f > 0]
    expected = pd.DataFrame({"u": sub.u, "double": sub.i * 2}, index=sub.index)
    pd.testing.assert_frame_equal(got, expected, check_freq=False)


AGGS = ["sum", "mean", "min", "max", "count", "first", "last"]


@pytest.mark.parametrize("column", ["i", "u", "f", "b"])
def test_groupby_matches_pandas(lib, df, column):
    """Every aggregation of every column type matches DataFrame.groupby."""
    aggs = {f"{column}_{fn}": (column, fn) for fn in AGGS}
    q = QueryBuilder().groupby("g").agg(aggs)
    got = run(lib, q)
    expected = df.groupby("g").agg(**{k: (c, fn) for k, (c, fn) in aggs.items()})
    pd.testing.assert_frame_equal(got, expected, check_dtype=False)


def test_groupby_strings_and_missing_keys(lib, df):
    q = QueryBuilder().groupby("s").agg({"n": ("i", "count"), "first": ("g", "first")})
    got = run(lib, q)
    expected = df.groupby("s").agg(n=("i", "count"), first=("g", "first"))
    pd.testing.assert_frame_equal(got, expected, check_dtype=False)


RESAMPLES = [
    {"rule": "30min"},
    {"rule": "1h", "closed": "right"},
    {"rule": "1h", "closed": "right", "label": "right"},
    {"rule": "45min", "offset": "10min"},
    {"rule": "1h30min", "origin": "start"},
    {"rule": "40min", "origin": "start_day"},
    {"rule": "40min", "origin": "end"},
    {"rule": "40min", "origin": "end_day"},
    {"rule": "50min", "origin": pd.Timestamp("2023-12-31 23:55")},
    {"rule": "1D"},
    {"rule": "2D", "origin": "start_day"},
]


@pytest.mark.parametrize("kwargs", RESAMPLES)
def test_resample_matches_pandas(lib, df, kwargs):
    """Resample options (closed, label, offset, origin) match DataFrame.resample."""
    aggs = {"i_sum": ("i", "sum"), "f_mean": ("f", "mean"), "f_last": ("f", "last")}
    aggs |= {"s_first": ("s", "first"), "u_max": ("u", "max"), "n": ("f", "count")}
    q = QueryBuilder().resample(**kwargs).agg(aggs)
    got = run(lib, q)
    grouper = df.resample(**kwargs)
    expected = grouper.agg(**{k: (c, fn) for k, (c, fn) in aggs.items()})
    expected = expected[grouper.size() > 0]  # QDB, like ArcticDB, drops empty buckets
    pd.testing.assert_frame_equal(got, expected, check_dtype=False, check_freq=False)


TZ_RESAMPLES = [
    {"rule": "1h"},
    {"rule": "4h"},
    {"rule": "45min", "offset": "10min"},
    {"rule": "3h", "origin": "start_day"},
    {"rule": "3h", "origin": "end_day"},
    {"rule": "5h", "origin": "start"},
    {"rule": "24h"},
]


@pytest.mark.parametrize("tz", ["Asia/Kolkata", "America/New_York", "UTC"])
@pytest.mark.parametrize("kwargs", TZ_RESAMPLES)
def test_resample_on_timezone_aware_index_matches_pandas(small_lib, tz, kwargs):
    # Hourly-ish data across the US spring-forward change (2024-03-10).
    idx = pd.date_range("2024-03-09 18:20", "2024-03-11 06:00", freq="37min", tz=tz, name="ts")
    df = pd.DataFrame({"v": np.arange(len(idx), dtype="int64")}, index=idx)
    small_lib.write("tz", df)
    q = QueryBuilder().resample(**kwargs).agg({"v": "sum", "n": ("v", "count")})
    got = run(small_lib, q, "tz")
    grouper = df.resample(**kwargs)
    expected = grouper.agg(v=("v", "sum"), n=("v", "count"))[grouper.size() > 0]
    pd.testing.assert_frame_equal(got, expected, check_dtype=False, check_freq=False)


def test_calendar_days_in_a_time_zone(small_lib):
    """pandas bins D by local calendar day (23 hours on a DST day): rejected outside UTC."""
    idx = pd.date_range("2024-03-09", "2024-03-12", freq="h", tz="America/New_York", name="ts")
    df = pd.DataFrame({"v": np.arange(len(idx), dtype="int64")}, index=idx)
    small_lib.write("tz", df)
    with pytest.raises(InvalidInput, match="calendar days"):
        run(small_lib, QueryBuilder().resample("1D").agg({"v": "sum"}), "tz")
    # Fixed-length days work and match pandas.
    q = QueryBuilder().resample("24h").agg({"v": "sum"})
    expected = df.resample("24h").agg({"v": "sum"})
    pd.testing.assert_frame_equal(run(small_lib, q, "tz"), expected, check_freq=False)
    # In UTC a calendar day is 24 hours.
    small_lib.write("utc", df.tz_convert("UTC"))
    q = QueryBuilder().resample("1D").agg({"v": "sum"})
    expected = df.tz_convert("UTC").resample("1D").agg({"v": "sum"})
    pd.testing.assert_frame_equal(run(small_lib, q, "utc"), expected, check_freq=False)


NARROWING = [
    ("filter", lambda q: q[q["i"] > -45]),
    ("row_range", lambda q: q.row_range((7, -5))),
    ("date_range", lambda q: q.date_range(("2024-01-01 00:40", "2024-01-01 05:00"))),
]


@pytest.mark.parametrize("origin", ["start", "end", "start_day", "end_day"])
@pytest.mark.parametrize("narrow", [n for _, n in NARROWING], ids=[k for k, _ in NARROWING])
def test_anchored_resample_anchors_on_the_rows_it_receives(lib, df, origin, narrow):
    """start/end origins follow the narrowed rows, as in pandas and ArcticDB."""
    q = narrow(QueryBuilder()).resample("40min", origin=origin).agg({"i": "sum", "f": "max"})
    got = run(lib, q)
    rows = run(lib, narrow(QueryBuilder()))
    grouper = rows.resample("40min", origin=origin)
    expected = grouper.agg({"i": "sum", "f": "max"})[grouper.size() > 0]
    pd.testing.assert_frame_equal(got, expected, check_dtype=False, check_freq=False)


def test_local_day_origins_after_narrowing_are_rejected(small_lib):
    """Local midnights of rows only the engine sees cannot be computed up front."""
    idx = pd.date_range("2024-03-09 18:20", periods=60, freq="37min", tz="Asia/Kolkata", name="ts")
    small_lib.write("tz", pd.DataFrame({"v": np.arange(60, dtype="int64")}, index=idx))
    q = QueryBuilder()
    q = q[q["v"] > 3].resample("3h", origin="start_day").agg({"v": "sum"})
    with pytest.raises(InvalidInput, match="start_day"):
        run(small_lib, q, "tz")
    # 'start' is an instant, so the engine anchors it on the filtered rows itself.
    q = QueryBuilder()
    q = q[q["v"] > 3].resample("3h", origin="start").agg({"v": "sum"})
    df = small_lib.read("tz").data
    df = df[df.v > 3]
    grouper = df.resample("3h", origin="start")
    expected = grouper.agg({"v": "sum"})[grouper.size() > 0]
    pd.testing.assert_frame_equal(run(small_lib, q, "tz"), expected, check_freq=False)


def test_resample_after_groupby_uses_the_group_keys_time_zone(small_lib):
    """A timestamp group key becomes the index: its zone, not the stored index's, applies."""
    stored = pd.date_range("2024-03-09", periods=48, freq="h", tz="UTC", name="ts")
    keys = pd.date_range("2024-03-09 20:00", periods=12, freq="2h", tz="America/New_York")
    df = pd.DataFrame({"t": np.repeat(keys, 4), "v": np.arange(48, dtype="int64")}, index=stored)
    small_lib.write("g", df)
    grouped = QueryBuilder().groupby("t").agg({"v": "sum"})
    with pytest.raises(InvalidInput, match="calendar days"):
        run(small_lib, copy.deepcopy(grouped).resample("1D").agg({"v": "sum"}), "g")
    q = copy.deepcopy(grouped).resample("5h").agg({"v": "sum"})
    by_key = df.groupby("t").agg({"v": "sum"})
    grouper = by_key.resample("5h", origin="epoch")  # QDB, like ArcticDB, defaults to epoch
    expected = grouper.agg({"v": "sum"})[grouper.size() > 0]
    pd.testing.assert_frame_equal(run(small_lib, q, "g"), expected, check_freq=False)
    with pytest.raises(InvalidInput, match="made by apply"):
        q = QueryBuilder()
        q = q.apply("t2", q["t"]).groupby("t2").agg({"v": "sum"}).resample("5h")
        run(small_lib, q.agg({"v": "sum"}), "g")


def test_then_and_prepend_compose_in_order(lib, df):
    """then appends and prepend inserts the other builder's clauses, copying them."""

    def positive():
        q = QueryBuilder()
        return q[q["i"] > 0]

    filter_then_head = positive().then(QueryBuilder().head(5))
    head_then_filter = positive().prepend(QueryBuilder().head(5))
    pd.testing.assert_frame_equal(
        run(lib, filter_then_head), df[df.i > 0].head(5), check_freq=False
    )
    head = df.head(5)
    pd.testing.assert_frame_equal(run(lib, head_then_filter), head[head.i > 0], check_freq=False)

    other = QueryBuilder().head(5)
    before = copy.deepcopy(other._clauses)
    composed = positive().then(other)
    composed._clauses[-1]["n"] = 1
    assert other._clauses == before


@pytest.mark.parametrize("origin", ["start_day", "end_day"])
def test_day_origins_follow_the_narrowed_rows_across_days(small_lib, origin):
    """7h does not divide 24h, so the day the anchor falls on changes the buckets.

    The data runs from Jan 1 to Jan 3; the filter keeps rows from Jan 2 only, so both the
    first and the last row move to a different day than the symbol's.
    """
    idx = pd.date_range("2024-01-01 05:10", periods=96, freq="37min", name="ts")
    small_lib.write("days", pd.DataFrame({"v": np.arange(96, dtype="int64")}, index=idx))
    q = QueryBuilder()
    q = q[(q["v"] > 30) & (q["v"] < 70)].resample("7h", origin=origin).agg({"v": "sum"})
    rows = small_lib.read("days").data
    rows = rows[(rows.v > 30) & (rows.v < 70)]
    assert rows.index[0].day == 2 and rows.index[-1].day == 2
    grouper = rows.resample("7h", origin=origin)
    expected = grouper.agg({"v": "sum"})[grouper.size() > 0]
    pd.testing.assert_frame_equal(run(small_lib, q, "days"), expected, check_freq=False)


@pytest.mark.parametrize(
    "bounds, positional",
    [
        ({"row_range": (5, None)}, lambda q: q),
        ({}, lambda q: q.tail(7)),
        ({}, lambda q: q.row_range((10, 20))),
        ({"row_range": (5, 40)}, lambda q: q.head(-3)),
    ],
)
def test_positional_queries_keep_range_index_labels(lib, df, bounds, positional):
    """Positional selections on a RangeIndex symbol label rows like a plain read."""
    plain = df.reset_index(drop=True)
    rows = plain.iloc[slice(*bounds.get("row_range", (None, None)))]
    expected = positional_reference(positional, rows)
    got = lib.read("plain", query_builder=positional(QueryBuilder()), **bounds).data
    pd.testing.assert_frame_equal(got, expected)


def positional_reference(positional, rows):
    """Apply the same positional clause to a pandas frame."""
    q = positional(QueryBuilder())
    for clause in q._clauses:
        if clause["type"] == "tail":
            rows = rows.tail(clause["n"])
        elif clause["type"] == "head":
            rows = rows.head(clause["n"])
        elif clause["type"] == "row_range":
            rows = rows.iloc[clause["start"] : clause["end"]]
    return rows


def test_apply_keeps_range_index_labels(small_lib, df):
    """apply adds a column without moving rows, so RangeIndex labels match a plain read."""
    plain = df.reset_index(drop=True)
    plain.index = pd.RangeIndex(100, 100 + len(plain))  # a stored RangeIndex not at 0
    small_lib.write("ri", plain)

    def doubled():
        q = QueryBuilder()
        return q.apply("x", q["i"] * 2)

    got = small_lib.read("ri", query_builder=doubled()).data
    pd.testing.assert_frame_equal(got, plain.assign(x=plain.i * 2))
    got = small_lib.read("ri", row_range=(5, None), query_builder=doubled()).data
    rows = plain.iloc[5:]
    pd.testing.assert_frame_equal(got, rows.assign(x=rows.i * 2))
    q = doubled()
    got = small_lib.read("ri", query_builder=q[q["i"] > 0]).data
    assert list(got.index) == list(range(len(got)))  # a filter still renumbers


@pytest.mark.parametrize("tz", [None, "Europe/Berlin"])
def test_numeric_results_build_pandas_blocks(small_lib, monkeypatch, tz):
    """Numeric columns over the stored index come back through the pandas block, as a read."""
    rng = np.random.default_rng(3)
    idx = pd.date_range("2024-01-01", periods=N, freq="7min", name="ts", tz=tz)
    num = pd.DataFrame({"a": rng.normal(size=N), "b": rng.normal(size=N)}, index=idx)
    small_lib.write("num", num)
    plain = num.reset_index(drop=True)
    plain.index = pd.RangeIndex(100, 100 + N)
    small_lib.write("plain", plain)
    unnamed = num.rename_axis(None)
    small_lib.write("unnamed", unnamed)

    # A filter labels its rows from the stored start, like the table path.
    def renumbered(rows):
        return rows.set_axis(pd.RangeIndex(100, 100 + len(rows)))

    calls = []
    real = qdb_library.block_to_pandas
    monkeypatch.setattr(qdb_library, "block_to_pandas", lambda *a: calls.append(a) or real(*a))

    cases = [
        ("num", lambda q: q[q["a"] > 0], num[num.a > 0]),
        ("num", lambda q: q.apply("c", q["a"] * 2 + q["b"]), num.assign(c=num.a * 2 + num.b)),
        ("num", lambda q: q.resample("1h").agg({"a": "sum"}), num.resample("1h").agg({"a": "sum"})),
        ("plain", lambda q: q[q["a"] > 0], renumbered(plain[plain.a > 0])),
        ("plain", lambda q: q.head(5), plain.head(5)),
        ("unnamed", lambda q: q.apply("c", q["a"] + 1), unnamed.assign(c=unnamed.a + 1)),
        (
            "unnamed",
            lambda q: q.resample("1h").agg({"a": "sum"}),
            unnamed.resample("1h").agg({"a": "sum"}),
        ),
    ]
    for symbol, build, expected in cases:
        calls.clear()
        got = run(small_lib, build(QueryBuilder()), symbol)
        pd.testing.assert_frame_equal(got, expected, check_freq=False)
        assert len(calls) == 1


def test_filtered_range_index_is_renumbered(lib, df):
    """Filters renumber a RangeIndex from the start, as ArcticDB does."""
    q = QueryBuilder()
    got = lib.read("plain", query_builder=q[q["i"] > 0]).data
    assert list(got.index) == list(range(len(got)))


def test_resample_index_type_follows_aggregation_outputs(small_lib):
    """An aggregation output named like a stored column has the type of its input column."""
    stored = pd.date_range("2024-03-09", periods=48, freq="h", tz="UTC", name="ts")
    ny = pd.date_range("2024-03-09 20:00", periods=12, freq="2h", tz="America/New_York")
    df = pd.DataFrame(
        {
            "g": np.repeat([f"k{i:02d}" for i in range(12)], 4),
            "utc_time": stored,
            "ny_time": np.repeat(ny, 4),
            "v": np.arange(48, dtype="int64"),
        },
        index=stored,
    )
    small_lib.write("agg", df)

    def build():
        q = QueryBuilder().groupby("g").agg({"utc_time": ("ny_time", "first"), "v": "sum"})
        return q.groupby("utc_time").agg({"v": "sum"})

    with pytest.raises(InvalidInput, match="calendar days"):
        run(small_lib, build().resample("1D").agg({"v": "sum"}), "agg")
    got = run(small_lib, build().resample("5h").agg({"v": "sum"}), "agg")
    by_g = df.groupby("g").agg(utc_time=("ny_time", "first"), v=("v", "sum"))
    by_time = by_g.groupby("utc_time").agg({"v": "sum"})
    grouper = by_time.resample("5h", origin="epoch")
    expected = grouper.agg({"v": "sum"})[grouper.size() > 0]
    pd.testing.assert_frame_equal(got, expected, check_freq=False)


def test_aggregation_outputs_must_not_clash_with_the_key(small_lib):
    """An output named like the key would make the result's index ambiguous."""
    stored = pd.date_range("2024-03-09", periods=48, freq="h", tz="UTC", name="ts")
    ny = pd.date_range("2024-03-09 20:00", periods=12, freq="2h", tz="America/New_York")
    df = pd.DataFrame(
        {"ny_time": np.repeat(ny, 4), "utc_time": stored, "v": np.arange(48, dtype="int64")},
        index=stored,
    )
    small_lib.write("clash", df)
    # The reported bypass: the index is the New York key, so D is rejected either way (by
    # the time-zone check, which sees the key's type, or by the clash check in the engine).
    q = QueryBuilder().groupby("ny_time").agg({"ny_time": ("utc_time", "first"), "v": "sum"})
    with pytest.raises(InvalidInput, match=r"calendar days|clashes with the key"):
        run(small_lib, q.resample("1D").agg({"v": "sum"}), "clash")
    q = QueryBuilder().groupby("ny_time").agg({"ny_time": ("utc_time", "first")})
    with pytest.raises(InvalidInput, match="clashes with the key"):
        run(small_lib, q, "clash")
    q = QueryBuilder().resample("1h").agg({"ts": ("v", "sum")})
    with pytest.raises(InvalidInput, match="clashes with the key"):
        run(small_lib, q, "clash")


def test_columns_keep_the_requested_order(lib, df):
    """As a plain read, `columns` come back in the order asked for."""
    q = QueryBuilder()
    q = q[q["i"] > 0]
    got = lib.read("ts", columns=["u", "i"], query_builder=q).data
    assert list(got.columns) == ["u", "i"]
    plain = lib.read("ts", columns=["u", "i"]).data
    pd.testing.assert_frame_equal(got, plain[plain.i > 0], check_freq=False)


def test_read_bounds_apply_in_the_same_order_as_read(lib, df):
    bounds = {
        "date_range": (pd.Timestamp("2024-01-01 01:00"), None),
        "row_range": (5, 20),
    }
    plain = lib.read("ts", **bounds).data
    queried = lib.read("ts", query_builder=QueryBuilder(), **bounds).data
    pd.testing.assert_frame_equal(queried, plain, check_freq=False)
    assert len(plain) > 0


def test_clauses_chain_in_order(lib, df):
    q = QueryBuilder()
    q = q[q["f"].notnull()]
    q = q.groupby("g").agg({"total": ("i", "sum"), "n": ("i", "count")})
    q = q[q["n"] > 5]
    q = q.apply("avg", q["total"] / q["n"])
    got = run(lib, q)
    expected = df[df.f.notna()].groupby("g").agg(total=("i", "sum"), n=("i", "count"))
    expected = expected[expected.n > 5].assign(avg=lambda e: e.total / e.n)
    pd.testing.assert_frame_equal(got, expected, check_dtype=False)


@pytest.mark.parametrize(
    "positional, select",
    [
        (lambda q: q.head(4), lambda d: d.head(4)),
        (lambda q: q.head(-4), lambda d: d.head(-4)),
        (lambda q: q.tail(3), lambda d: d.tail(3)),
        (lambda q: q.tail(-50), lambda d: d.tail(-50)),
        (lambda q: q.row_range((2, -3)), lambda d: d.iloc[2:-3]),
    ],
)
def test_positional_clauses_before_and_after_filters(lib, df, positional, select):
    first = positional(QueryBuilder())
    pd.testing.assert_frame_equal(run(lib, first), select(df), check_freq=False)
    q = QueryBuilder()
    q = positional(q[q["i"] > 0])
    pd.testing.assert_frame_equal(run(lib, q), select(df[df.i > 0]), check_freq=False)


def test_date_range_from_read_and_from_the_query(lib, df):
    window = (pd.Timestamp("2024-01-01 01:00"), pd.Timestamp("2024-01-01 03:00"))
    q = QueryBuilder()
    q = q[q["i"] > 0]
    got = run(lib, q, date_range=window)
    sub = df.loc[window[0] : window[1]]
    pd.testing.assert_frame_equal(got, sub[sub.i > 0], check_freq=False)

    q = QueryBuilder()
    q = q[q["i"] > 0].date_range(window)
    pd.testing.assert_frame_equal(run(lib, q), sub[sub.i > 0], check_freq=False)

    q = QueryBuilder().date_range((window[1], window[0]))
    assert run(lib, q).empty


def test_empty_results_keep_their_schema(lib, df):
    """Queries matching nothing still return the right columns."""
    q = QueryBuilder()
    q = q[q["i"] > 1000]
    got = run(lib, q)
    assert list(got.columns) == list(df.columns) and got.empty
    q = QueryBuilder()
    q = q[q["i"] > 1000].groupby("g").agg({"i": "sum"})
    got = run(lib, q, output_format="pyarrow")
    assert got.num_rows == 0 and got.column_names == ["g", "i"]


def test_output_formats(lib, df):
    """Aggregated results convert to pyarrow and polars."""
    q = QueryBuilder().groupby("g").agg({"i": "sum"})
    table = run(lib, q, output_format="pyarrow")
    assert isinstance(table, pa.Table) and table.column_names == ["g", "i"]
    polars = pytest.importorskip("polars")
    frame = run(lib, q, output_format="polars")
    assert isinstance(frame, polars.DataFrame) and frame["g"].to_list() == ["x", "y", "z"]


def test_versions(lib, df):
    lib.write("ts", df.head(10))
    q = QueryBuilder().groupby("g").agg({"n": ("i", "count")})
    assert run(lib, q).n.sum() == 10
    assert lib.read("ts", as_of=0, query_builder=q).data.n.sum() == N


def test_invalid_queries(lib):
    with pytest.raises(InvalidInput, match="right after groupby"):
        QueryBuilder().agg({"i": "sum"})
    with pytest.raises(InvalidInput, match="followed by agg"):
        run(lib, QueryBuilder().groupby("g"))
    with pytest.raises(InvalidInput, match="not supported"):
        QueryBuilder().resample("1M")
    with pytest.raises(InvalidInput, match="unknown aggregation"):
        QueryBuilder().groupby("g").agg({"i": "median"})
    with pytest.raises(InvalidInput, match="not supported for column 's'"):
        run(lib, QueryBuilder().groupby("g").agg({"s": "sum"}))
    q = QueryBuilder()
    with pytest.raises(InvalidInput, match="does not exist"):
        run(lib, q[q["nope"] > 1])
    with pytest.raises(InvalidInput, match="cannot combine"):
        q = QueryBuilder()
        run(lib, q[q["s"] > 1])
    with pytest.raises(InvalidInput, match="timeseries index"):
        run(lib, QueryBuilder().resample("1h").agg({"i": "sum"}), "plain")
    with pytest.raises(InvalidInput, match="instead of and"):
        q = QueryBuilder()
        bool(q["i"] > 1)
    with pytest.raises(SymbolNotFound):
        run(lib, QueryBuilder(), "missing")
