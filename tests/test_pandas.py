import ctypes
import functools
import sys

import numpy as np
import pandas as pd
import pandas.testing
import pyarrow as pa
import pytest

from qdb import Arctic, QueryBuilder, _qdb
from qdb.exceptions import (
    InvalidInput,
    SchemaMismatch,
    SymbolNotFound,
    UnsortedIndex,
    VersionNotFound,
)
from qdb.query import _wire

# Index frequency is not stored (ArcticDB does not store it either).
assert_frame_equal = functools.partial(pandas.testing.assert_frame_equal, check_freq=False)
assert_series_equal = functools.partial(pandas.testing.assert_series_equal, check_freq=False)


def timeseries(n=10, start="2024-01-01", seed=0, tz=None):
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=n, freq="D", tz=tz, name="date")
    return pd.DataFrame(
        {
            "i": np.arange(n, dtype=np.int64) + seed * 1000,
            "f": rng.normal(size=n),
            "s": [f"v{k}" for k in range(n)],
            "b": np.arange(n) % 2 == 0,
            "u8": np.arange(n, dtype=np.uint8),
        },
        index=idx,
    )


def test_round_trip_timeseries(small_lib):
    df = timeseries()
    small_lib.write("ts", df)
    assert_frame_equal(small_lib.read("ts").data, df)


def test_round_trip_dtypes(small_lib):
    df = pd.DataFrame(
        {
            "i8": np.array([1, -2, 3], dtype=np.int8),
            "i16": np.array([1, -2, 3], dtype=np.int16),
            "i32": np.array([1, -2, 3], dtype=np.int32),
            "u64": np.array([1, 2, 2**63], dtype=np.uint64),
            "f32": np.array([1.5, np.nan, 3.0], dtype=np.float32),
            "f64": [1.0, np.nan, -np.inf],
            "b": [True, False, True],
            "dt": pd.to_datetime(["2020-01-01 00:00", None, "2021-06-30 12:00"]),
            "td": pd.to_timedelta([1, 2, 3], unit="s"),
            "nullable_int": pd.array([1, None, 3], dtype="Int64"),
            "cat": pd.Categorical(["a", "b", "a"]),
        }
    )
    small_lib.write("dtypes", df)
    assert_frame_equal(small_lib.read("dtypes").data, df)


def test_strings_with_missing_values(small_lib):
    df = pd.DataFrame({"s": ["a", None, "ccc", "", "üñï"]})
    small_lib.write("s", df)
    assert_frame_equal(small_lib.read("s").data, df)


def test_range_index_start_and_step(small_lib):
    df = pd.DataFrame({"x": np.arange(7)}, index=pd.RangeIndex(10, 24, 2, name="r"))
    small_lib.write("r", df)
    assert_frame_equal(small_lib.read("r").data, df)
    assert_frame_equal(small_lib.read("r", row_range=(2, 5)).data, df.iloc[2:5])
    assert_frame_equal(small_lib.tail("r", 2).data, df.iloc[-2:])


def test_timezone_index(small_lib):
    df = timeseries(tz="America/New_York")
    small_lib.write("tz", df)
    out = small_lib.read("tz").data
    assert str(out.index.tz) == "America/New_York"
    assert_frame_equal(out, df)


def test_unnamed_datetime_index(small_lib):
    df = timeseries()
    df.index.name = None
    small_lib.write("ts", df)
    assert_frame_equal(small_lib.read("ts").data, df)


def test_other_index_types(small_lib):
    df = pd.DataFrame({"x": [1, 2, 3]}, index=pd.Index(["a", "b", "c"], name="key"))
    small_lib.write("str_index", df)
    assert_frame_equal(small_lib.read("str_index").data, df)

    mi = pd.MultiIndex.from_product([["x", "y"], [1, 2]], names=["l0", "l1"])
    df = pd.DataFrame({"v": [1.0, 2.0, 3.0, 4.0]}, index=mi)
    small_lib.write("multi", df)
    assert_frame_equal(small_lib.read("multi").data, df)


def test_series(small_lib):
    s = pd.Series(np.arange(5.0), index=pd.date_range("2024", periods=5), name="px")
    small_lib.write("s", s)
    assert_series_equal(small_lib.read("s").data, s)
    unnamed = pd.Series([1, 2, 3])
    small_lib.write("u", unnamed)
    assert_series_equal(small_lib.read("u").data, unnamed)


def test_empty_frame(small_lib):
    df = timeseries(0)
    small_lib.write("empty", df)
    out = small_lib.read("empty").data
    assert len(out) == 0
    assert list(out.columns) == list(df.columns)


def test_date_range(small_lib):
    df = timeseries(10)
    small_lib.write("ts", df)
    out = small_lib.read("ts", date_range=("2024-01-03", "2024-01-06")).data
    assert_frame_equal(out, df.loc["2024-01-03":"2024-01-06"])
    out = small_lib.read("ts", date_range=(None, pd.Timestamp("2024-01-02"))).data
    assert_frame_equal(out, df.iloc[:2])
    out = small_lib.read("ts", date_range=("2024-01-09 12:00", None)).data
    assert_frame_equal(out, df.iloc[9:])
    assert small_lib.read("ts", date_range=("2030", "2031")).data.empty


def test_date_range_needs_index(small_lib):
    small_lib.write("plain", pd.DataFrame({"x": [1, 2]}))
    with pytest.raises(InvalidInput):
        small_lib.read("plain", date_range=("2024", "2025"))


def test_row_range_head_tail_columns(small_lib):
    df = timeseries(10)
    small_lib.write("ts", df)
    assert_frame_equal(small_lib.read("ts", row_range=(2, 8)).data, df.iloc[2:8])
    assert_frame_equal(small_lib.read("ts", row_range=(-3, None)).data, df.iloc[-3:])
    assert_frame_equal(small_lib.head("ts", 4).data, df.head(4))
    assert_frame_equal(small_lib.head("ts", -7).data, df.head(-7))
    assert_frame_equal(small_lib.tail("ts", 3).data, df.tail(3))
    assert_frame_equal(small_lib.tail("ts", -8).data, df.tail(-8))
    assert_frame_equal(small_lib.read("ts", columns=["s", "i"]).data, df[["s", "i"]])
    assert_frame_equal(small_lib.read("ts", columns=[]).data, df[[]])
    with pytest.raises(InvalidInput):
        small_lib.read("ts", columns=["missing"])
    with pytest.raises(InvalidInput):
        small_lib.read("ts", columns="i")


def test_append(small_lib):
    df = timeseries(10)
    small_lib.write("ts", df.iloc[:4])
    small_lib.append("ts", df.iloc[4:7])
    item = small_lib.append("ts", df.iloc[7:])
    assert item.version == 2
    assert_frame_equal(small_lib.read("ts").data, df)
    assert_frame_equal(small_lib.read("ts", as_of=0).data, df.iloc[:4])


def test_append_range_index(small_lib):
    df = pd.DataFrame({"x": np.arange(6)})
    small_lib.write("r", df.iloc[:2])
    small_lib.append("r", df.iloc[2:].reset_index(drop=True))
    assert_frame_equal(small_lib.read("r").data, df)


def test_append_validation(small_lib):
    df = timeseries(5)
    small_lib.write("ts", df)
    with pytest.raises(UnsortedIndex):
        small_lib.append("ts", df.iloc[:2])
    with pytest.raises(SchemaMismatch):
        small_lib.append("ts", timeseries(2, start="2025-01-01")[["i", "f"]])
    with pytest.raises(SchemaMismatch):
        bad = timeseries(2, start="2025-01-01")
        bad["i"] = bad["i"].astype("float64")
        small_lib.append("ts", bad)


def test_unsorted_datetime_index_rejected(small_lib):
    df = timeseries(5).iloc[::-1]
    with pytest.raises(UnsortedIndex):
        small_lib.write("ts", df)


def test_update(small_lib):
    df = timeseries(10)
    small_lib.write("ts", df)
    patch = timeseries(3, start="2024-01-04", seed=1)
    small_lib.update("ts", patch)
    expected = pd.concat([df.iloc[:3], patch, df.iloc[6:]])
    assert_frame_equal(small_lib.read("ts").data, expected)

    # A wider date_range clears everything in it before inserting.
    patch2 = timeseries(1, start="2024-01-05", seed=2)
    small_lib.update("ts", patch2, date_range=("2024-01-02", "2024-01-08"))
    expected = pd.concat([df.iloc[:1], patch2, df.iloc[8:]])
    assert_frame_equal(small_lib.read("ts").data, expected)

    with pytest.raises(SymbolNotFound):
        small_lib.update("missing", patch)
    small_lib.update("missing", patch, upsert=True)
    assert_frame_equal(small_lib.read("missing").data, patch)


def test_metadata_and_versions(small_lib):
    df = timeseries(3)
    v0 = small_lib.write("ts", df, metadata={"source": "vendor", "n": [1, 2]})
    assert v0.version == 0
    assert v0.metadata == {"source": "vendor", "n": [1, 2]}
    small_lib.write("ts", df.iloc[:1])
    item = small_lib.read("ts", as_of=0)
    assert item.metadata == {"source": "vendor", "n": [1, 2]}
    assert_frame_equal(item.data, df)
    assert small_lib.read("ts").metadata is None

    v2 = small_lib.write_metadata("ts", "new")
    assert v2.version == 2
    assert small_lib.read_metadata("ts").metadata == "new"
    assert_frame_equal(small_lib.read("ts").data, df.iloc[:1])

    at_time = small_lib.read("ts", as_of=v0.created)
    assert at_time.version == 0
    with pytest.raises(VersionNotFound):
        small_lib.read("ts", as_of=v0.created - pd.Timedelta("1s"))
    with pytest.raises(VersionNotFound):
        small_lib.read("ts", as_of=99)
    with pytest.raises(SymbolNotFound):
        small_lib.read("nope")


def test_non_string_columns_rejected(small_lib):
    with pytest.raises(InvalidInput):
        small_lib.write("bad", pd.DataFrame({0: [1]}))


def test_unsupported_type_rejected(small_lib):
    with pytest.raises(InvalidInput):
        small_lib.write("bad", [1, 2, 3])


def test_append_with_different_datetime_resolution(small_lib):
    ns_index = pd.DatetimeIndex(np.array(["2024-01-01"], dtype="datetime64[ns]"), name="d")
    us_index = pd.DatetimeIndex(np.array(["2024-01-02T10:00"], dtype="datetime64[us]"), name="d")
    small_lib.write("ts", pd.DataFrame({"x": [1]}, index=ns_index))
    small_lib.append("ts", pd.DataFrame({"x": [2]}, index=us_index))
    out = small_lib.read("ts").data
    assert out["x"].tolist() == [1, 2]
    assert list(out.index) == [pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-02 10:00")]


def test_low_cardinality_strings_keep_column_order(small_lib):
    n = 3_000
    rng = np.random.default_rng(1)
    df = pd.DataFrame(
        {
            "qty": np.arange(n),
            "ticker": np.array(["AAA", "BBB", "CCC"], dtype=object)[rng.integers(0, 3, n)],
            "px": rng.normal(size=n),
            "order_id": [f"o{i}" for i in range(n)],
            "side": np.array(["B", "S"], dtype=object)[rng.integers(0, 2, n)],
        },
        index=pd.date_range("2024-01-01", periods=n, freq="s", name="ts"),
    )
    small_lib.write("orders", df)
    assert_frame_equal(small_lib.read("orders").data, df)
    assert_frame_equal(
        small_lib.read("orders", columns=["side", "qty", "ticker"]).data,
        df[["side", "qty", "ticker"]],
    )
    assert_frame_equal(small_lib.tail("orders", 7).data, df.tail(7))


def test_float_nan_and_frames_from_2d_arrays(small_lib):
    values = np.random.default_rng(2).normal(size=(1_000, 4))
    values[::7, 1] = np.nan
    df = pd.DataFrame(values, columns=list("abcd"))  # columns are strided views
    small_lib.write("strided", df)
    assert_frame_equal(small_lib.read("strided").data, df)
    contiguous = pd.DataFrame({c: np.ascontiguousarray(df[c]) for c in df.columns})
    small_lib.write("contiguous", contiguous)
    assert_frame_equal(small_lib.read("contiguous").data, contiguous)


def test_datetime_and_timedelta_columns_with_missing_values(small_lib):
    df = pd.DataFrame(
        {
            "when": pd.to_datetime(["2024-01-01 00:00", None, "2024-03-01 12:30"]),
            "took": pd.to_timedelta(["1s", None, "3min"]),
            "flag": [True, False, True],
            "small": np.array([1, 2, 3], dtype=np.int16),
        }
    )
    small_lib.write("dt", df)
    assert_frame_equal(small_lib.read("dt").data, df)


@pytest.mark.parametrize("dtype", ["f8", "f4", "i8", "i4", "i2", "i1", "u8", "u2", "u1"])
def test_frames_from_2d_arrays_of_every_numeric_dtype(mem_lib, dtype):
    rng = np.random.default_rng(3)
    rows, cols = 9_001, 5  # crosses the transpose's row blocks and thread splits
    values = (rng.normal(size=(rows, cols)) * 100).astype(dtype)
    df = pd.DataFrame(values, columns=[f"c{i}" for i in range(cols)])
    df.index = pd.date_range("2024-01-01", periods=rows, freq="min", name="t")
    mem_lib.write("m", df)
    assert_frame_equal(mem_lib.read("m").data, df)


def test_object_columns_of_every_kind(small_lib):
    df = pd.DataFrame(
        {
            "text": ["plain", "ünïcødé 日本", "", None, "emoji 🎉"],
            "nan_missing": ["a", float("nan"), "c", "d", None],
            "raw": [b"\x00\x01", b"", b"bytes", b"x", b"yz"],
        }
    )
    small_lib.write("objects", df)
    out = small_lib.read("objects").data
    assert out["text"].tolist()[:3] == ["plain", "ünïcødé 日本", ""]
    assert pd.isna(out["text"][3])
    assert out["text"][4] == "emoji 🎉"
    assert out["nan_missing"].isna().tolist() == [False, True, False, False, True]
    assert out["raw"].tolist() == [b"\x00\x01", b"", b"bytes", b"x", b"yz"]


def test_mixed_object_column_is_rejected(small_lib):
    with pytest.raises(Exception, match=r"(?i)str|int|convert|type"):
        small_lib.write("mixed", pd.DataFrame({"m": ["a", 1, "c"]}))
    assert not small_lib.has_symbol("mixed")


def test_all_missing_object_column_accepts_later_types(small_lib):
    small_lib.write("n", pd.DataFrame({"c": pd.Series([None, None], dtype=object)}))
    small_lib.append("n", pd.DataFrame({"c": [1, 2]}))
    assert small_lib.read("n").data["c"].tolist()[2:] == [1, 2]


def test_string_dtype_round_trips_at_any_cardinality(small_lib):
    low = pd.DataFrame({"s": pd.array(["a", "b"] * 2_000, dtype="string")})
    high = pd.DataFrame({"s": pd.array([f"v{i}" for i in range(4_000)], dtype="string")})
    for name, df in (("low", low), ("high", high)):
        small_lib.write(name, df)
        assert_frame_equal(small_lib.read(name).data, df)


def _uses_block(lib, symbol, **kwargs):
    return lib._inner.read(symbol, pandas_block=True, **kwargs).has_block


@pytest.mark.parametrize("dtype", ["f8", "f4", "i8", "i4", "i2", "i1", "u8", "u4", "u2", "u1"])
def test_numeric_frames_read_through_the_block_path(small_lib, dtype):
    rng = np.random.default_rng(5)
    df = pd.DataFrame(
        (rng.normal(size=(1_000, 3)) * 50).astype(dtype),
        columns=["a", "b", "c"],
        index=pd.date_range("2024-01-01", periods=1_000, freq="min", name="ts"),
    )
    small_lib.write("n", df)
    assert _uses_block(small_lib, "n")
    out = small_lib.read("n").data
    assert_frame_equal(out, df)
    out.iloc[0, 0] = 1  # the result must be writable
    assert out.iloc[0, 0] == 1
    assert_frame_equal(small_lib.read("n", columns=["c"]).data, df[["c"]])
    assert_frame_equal(small_lib.read("n", row_range=(10, 20)).data, df.iloc[10:20])
    empty = small_lib.read("n", date_range=("2030-01-01", "2030-01-02")).data
    assert_frame_equal(empty, df.iloc[:0])


def test_block_path_index_variants(small_lib):
    tz = timeseries(6, tz="Asia/Tokyo")[["i", "f"]]
    small_lib.write("tz", tz)
    assert _uses_block(small_lib, "tz") is False  # mixed int/float dtypes use the table path
    assert_frame_equal(small_lib.read("tz").data, tz)

    floats = pd.DataFrame(
        {"x": np.arange(6.0), "y": np.arange(6.0) * 2},
        index=pd.date_range("2024", periods=6, tz="Europe/London", name="when"),
    )
    small_lib.write("ftz", floats)
    assert _uses_block(small_lib, "ftz")
    assert_frame_equal(small_lib.read("ftz").data, floats)

    unnamed = floats.tz_localize(None)
    unnamed.index.name = None
    small_lib.write("unnamed", unnamed)
    assert_frame_equal(small_lib.read("unnamed").data, unnamed)

    micro = pd.DataFrame(
        {"x": [1.0, 2.0]},
        index=pd.DatetimeIndex(np.array(["2024-01-01", "2024-01-02"], dtype="datetime64[us]")),
    )
    small_lib.write("micro", micro)
    assert_frame_equal(small_lib.read("micro").data, micro)

    ranged = pd.DataFrame({"x": np.arange(9.0)}, index=pd.RangeIndex(5, 23, 2, name="r"))
    small_lib.write("ranged", ranged)
    assert _uses_block(small_lib, "ranged")
    assert_frame_equal(small_lib.read("ranged", row_range=(3, 7)).data, ranged.iloc[3:7])
    assert_frame_equal(small_lib.tail("ranged", 2).data, ranged.tail(2))


def test_block_path_for_arrow_written_data(small_lib):
    table = pa.table(
        {
            "ts": pa.array(pd.date_range("2024", periods=4).values),
            "v": pa.array([1.0, 2.0, 3.0, 4.0]),
        }
    )
    small_lib.write("arrow", table, index_column="ts")
    assert _uses_block(small_lib, "arrow")
    out = small_lib.read("arrow").data
    assert out.index.name == "ts" and out["v"].tolist() == [1.0, 2.0, 3.0, 4.0]
    small_lib.write("plain", pa.table({"v": [1, 2, 3]}))
    out = small_lib.read("plain", row_range=(1, None)).data
    assert out.index.tolist() == [1, 2] and out["v"].tolist() == [2, 3]


def test_block_path_falls_back_when_it_does_not_apply(small_lib):
    nullable = pd.DataFrame({"a": pd.array([1, None, 3], dtype="Int64")})
    small_lib.write("nullable", nullable)
    assert not _uses_block(small_lib, "nullable")
    assert_frame_equal(small_lib.read("nullable").data, nullable)

    series = pd.Series([1.0, 2.0], name="s")
    small_lib.write("series", series)
    assert not _uses_block(small_lib, "series")
    assert_series_equal(small_lib.read("series").data, series)

    keyed = pd.DataFrame({"v": [1.0, 2.0]}, index=pd.Index([10, 20], name="key"))
    small_lib.write("keyed", keyed)
    assert not _uses_block(small_lib, "keyed")
    assert_frame_equal(small_lib.read("keyed").data, keyed)


def test_fixed_offset_timezone_matches_between_read_paths(small_lib):
    idx = pd.date_range("2024-01-01", periods=4, tz="+05:30", name="t")
    floats = pd.DataFrame({"a": np.arange(4.0), "b": np.arange(4.0)}, index=idx)
    mixed = pd.DataFrame({"a": np.arange(4.0), "b": np.arange(4)}, index=idx)
    small_lib.write("floats", floats)  # block path
    small_lib.write("mixed", mixed)  # table path
    assert _uses_block(small_lib, "floats") and not _uses_block(small_lib, "mixed")
    a = small_lib.read("floats").data
    b = small_lib.read("mixed").data
    assert type(a.index.tz) is type(b.index.tz)
    pd.testing.assert_index_equal(a.index, b.index)


@pytest.mark.skipif(
    int(pd.__version__.split(".")[0]) >= 3, reason="pandas 3 keeps strings in Arrow"
)
def test_low_cardinality_strings_share_objects_with_correct_refcounts(small_lib):
    values = ["alpha", "beta", None, "alpha", "gamma", "alpha"] * 500
    small_lib.write("s", pd.DataFrame({"s": values}))
    out = small_lib.read("s").data["s"].to_numpy()
    first = out[0]
    assert all(out[i] is first for i in range(0, len(out), 6))
    occurrences = sum(1 for v in out if v is first)
    # One reference per occurrence plus the local name and getrefcount's argument.
    assert sys.getrefcount(first) - 2 >= occurrences
    assert sys.getrefcount(first) - 2 <= occurrences + 2
    assert out[2] is None
    del out


@pytest.mark.parametrize("dtype", [">f8", ">i4", "<f8"])
def test_frames_from_non_native_byte_order_matrices(small_lib, dtype):
    values = (np.arange(60).reshape(20, 3) * 1.5).astype(dtype)  # C-contiguous 2-D
    if values.dtype.kind == "f":
        values[4, 1] = np.nan
    df = pd.DataFrame(values, columns=["a", "b", "c"])
    small_lib.write("m", df)
    out = small_lib.read("m").data
    np.testing.assert_array_equal(out.to_numpy(), values.astype(values.dtype.newbyteorder("=")))
    table = small_lib.read("m", output_format="pyarrow").data
    assert table.column("b").null_count == 0


def test_transpose_rejects_non_native_byte_order():
    matrix = np.arange(6, dtype=">f8").reshape(3, 2)
    with pytest.raises(Exception, match="byte order"):
        _qdb.split_columns_into(matrix, "f8", pa.allocate_buffer(48))


def test_tiled_transpose_handles_non_tile_aligned_wide_matrices(small_lib):
    # Exercises partial tiles across both row (32) and column (16) tile boundaries.
    rng = np.random.default_rng(123)
    values = rng.normal(size=(75, 43))
    df = pd.DataFrame(values, columns=[f"c{i}" for i in range(43)])
    small_lib.write("tiled", df)
    assert_frame_equal(small_lib.read("tiled").data, df)


def test_strings_from_objects_overflow_and_nulls(small_lib):
    # First 64 samples are tiny so pool buffer overflows on later long strings.
    values = ["a"] * 100 + ["x" * 200] * 50 + [None, float("nan"), "end"]
    df = pd.DataFrame({"s": pd.Series(values, dtype=object)})
    small_lib.write("overflow_str", df)
    out = small_lib.read("overflow_str").data
    expected = [None if (isinstance(v, float) and np.isnan(v)) else v for v in values]
    assert [None if pd.isna(v) else v for v in out["s"].tolist()] == expected


def test_lmdb_arrow_pool_and_mixed_and_groupby_fast_paths(tmp_path):
    arctic = Arctic(f"lmdb://{tmp_path / 'db'}")
    lib = arctic.create_library("t")
    idx = pd.date_range("2024-01-01", periods=500, freq="s", name="ts")
    num_df = pd.DataFrame(
        {"a": np.arange(500, dtype=np.float64), "b": np.arange(500, dtype=np.int64)},
        index=idx,
    )
    lib.write("num", num_df)

    # Pool-backed single-chunk Arrow read from LMDB, plus mixed numeric-only block on pandas 2 & 3.
    raw = lib._inner.read("num", pandas_block=False)
    assert raw.has_arrow_pool
    assert lib._inner.read("num", pandas_block=True, object_strings=False).has_mixed
    assert_frame_equal(lib.read("num").data, num_df)
    tbl = lib.read("num", output_format="pyarrow").data
    assert all(col.num_chunks == 1 for col in tbl.columns)
    assert tbl.column("a").to_pylist() == num_df["a"].tolist()
    assert tbl.column("b").to_pylist() == num_df["b"].tolist()

    # Mixed numeric + string DataFrame + groupby fast path.
    mix_df = pd.DataFrame(
        {
            "ticker": ["AAA", "BBB", "CCC", "DDD"] * 125,
            "note": [f"row-{i}" for i in range(500)],
            "qty": np.arange(500, dtype=np.int64),
        },
        index=idx,
    )
    lib.write("mix", mix_df)
    assert_frame_equal(lib.read("mix").data, mix_df)

    qb = QueryBuilder().groupby("ticker").agg({"qty": "sum"})
    got = lib.read("mix", query_builder=qb).data
    expected = mix_df.groupby("ticker")[["qty"]].sum()
    assert_frame_equal(got, expected)

    # Filtered string query with regex_match and isin matches pandas.
    qb_re = QueryBuilder()
    qb_re = qb_re[qb_re["note"].regex_match("7$")]
    assert_frame_equal(
        lib.read("mix", query_builder=qb_re).data, mix_df[mix_df["note"].str.contains("7$")]
    )
    qb_in = QueryBuilder()
    qb_in = qb_in[qb_in["ticker"].isin(["AAA", "CCC"])]
    assert_frame_equal(
        lib.read("mix", query_builder=qb_in).data, mix_df[mix_df["ticker"].isin(["AAA", "CCC"])]
    )

    # Filtered string query with subset / reordered `columns=` and 0-row matches must keep schema
    # and batch columns aligned even when `object_strings=True` preserves Parquet dictionaries.
    qb_eq = QueryBuilder()
    qb_eq = qb_eq[qb_eq["ticker"] == "AAA"]
    assert_frame_equal(
        lib.read("mix", columns=["qty"], query_builder=qb_eq).data,
        mix_df.loc[mix_df["ticker"] == "AAA", ["qty"]],
    )
    assert_frame_equal(
        lib.read("mix", columns=["qty", "ticker"], query_builder=qb_eq).data,
        mix_df.loc[mix_df["ticker"] == "AAA", ["qty", "ticker"]],
    )
    qb_none = QueryBuilder()
    qb_none = qb_none[qb_none["ticker"] == "NO_SUCH_TICKER"]
    empty_out = lib.read("mix", columns=["qty"], query_builder=qb_none).data
    assert list(empty_out.columns) == ["qty"]
    assert len(empty_out) == 0

    # Exercise the mixed object-string path directly on pandas 3 as well as pandas < 3.
    mix_obj_df = pd.DataFrame(
        {
            "ticker": pd.Series(["AAA", "BBB", "CCC", "DDD"] * 125, index=idx, dtype=object),
            "note": pd.Series([f"row-{i}" for i in range(500)], index=idx, dtype=object),
            "qty": np.arange(500, dtype=np.int64),
        },
        index=idx,
    )
    lib.write("mix_obj", mix_obj_df)
    raw_mix = lib._inner.read("mix_obj", pandas_block=True, object_strings=True)
    assert raw_mix.has_mixed
    raw_q_sub = lib._inner.query(
        "mix_obj",
        _wire(qb_eq._clauses),
        columns=["qty"],
        pandas_block=True,
        object_strings=True,
    )
    assert raw_q_sub.data.has_block
    assert raw_q_sub.data.block_columns == ["qty"]
    raw_q_reorder = lib._inner.query(
        "mix_obj",
        _wire(qb_eq._clauses),
        columns=["qty", "ticker"],
        pandas_block=True,
        object_strings=True,
    )
    assert raw_q_reorder.data.has_mixed
    assert raw_q_reorder.data.block_columns == ["qty", "ticker"]
    cols, _ = raw_q_reorder.data.take_mixed()
    assert cols[0][0] == "i8"
    assert cols[1][0] is None and all(v == "AAA" for v in cols[1][1])

    # Fallback-to-PyTable path with `object_strings=True` across mixed Parquet-dict + IPC segments
    # (a bool column forces PyTable fallback, reconciling schema metadata across all batches).
    idx_a = pd.date_range("2024-02-01", periods=200, freq="s", name="ts")
    idx_b = pd.date_range("2024-02-01 00:10:00", periods=20, freq="s", name="ts")
    df_pq = pd.DataFrame(
        {
            "s": pd.Series(["AAA", "BBB"] * 100, index=idx_a, dtype=object),
            "b": [True, False] * 100,
        },
        index=idx_a,
    )
    df_ipc = pd.DataFrame(
        {
            "s": pd.Series([f"uniq-{i}" for i in range(20)], index=idx_b, dtype=object),
            "b": [False, True] * 10,
        },
        index=idx_b,
    )
    lib.write("fallback_mix", df_pq)
    lib.append("fallback_mix", df_ipc)
    fb_raw = lib._inner.read("fallback_mix", pandas_block=True, object_strings=True)
    assert not fb_raw.has_block and not fb_raw.has_mixed
    fb_tbl = pa.table(fb_raw.take_table())
    assert fb_tbl.num_rows == 220
    assert fb_tbl.column("s").to_pylist()[:2] == ["AAA", "BBB"]
    assert fb_tbl.column("s").to_pylist()[-1] == "uniq-19"
    qb_fb = QueryBuilder()
    qb_fb = qb_fb[qb_fb["b"]]
    fb_q = lib._inner.query(
        "fallback_mix", _wire(qb_fb._clauses), pandas_block=True, object_strings=True
    )
    fb_q_tbl = pa.table(fb_q.data.take_table())
    assert fb_q_tbl.num_rows == 110


def test_strings_from_objects_edge_cases_and_safety(small_lib):
    # Genuine NULL (`0x0`) PyObject* slots via ctypes.memset must be treated as missing.
    arr = np.empty(6, dtype=object)
    arr[0] = "alpha"
    arr[3] = "beta"
    ptr_size = ctypes.sizeof(ctypes.c_void_p)
    ctypes.memset(arr.ctypes.data + 1 * ptr_size, 0, ptr_size)
    ctypes.memset(arr.ctypes.data + 5 * ptr_size, 0, ptr_size)
    out = _qdb.strings_from_objects(arr)
    # Restore valid None entries before GC frees `arr`.
    arr[1] = None
    arr[5] = None
    assert out is not None
    assert out.to_pylist() == ["alpha", None, None, "beta", None, None]

    # Empty object array returns None cleanly (falls back to pyarrow).
    assert _qdb.strings_from_objects(np.empty(0, dtype=object)) is None

    # Lone UTF-16 surrogate raises UnicodeEncodeError cleanly without leaving error pending.
    bad = np.array(["\ud800", "ok"], dtype=object)
    with pytest.raises(UnicodeEncodeError):
        _qdb.strings_from_objects(bad)
    # Subsequent Python/pyarrow call must work cleanly.
    ok = _qdb.strings_from_objects(np.array(["ok", "fine"], dtype=object))
    assert ok.to_pylist() == ["ok", "fine"]

    # Heavy-tailed string length (10 MB string at index 0, None elsewhere) must not over-allocate.
    sparse_huge = np.empty(100_000, dtype=object)
    sparse_huge[0] = "x" * (10 << 20)
    before = pa.total_allocated_bytes()
    res = _qdb.strings_from_objects(sparse_huge)
    assert res is not None and res[0].as_py() == sparse_huge[0] and res[1].as_py() is None
    assert pa.total_allocated_bytes() - before < (200 << 20)
    del res

    # `split_columns_into` handles unaligned mutable buffers and rejects overlapping buffers.
    src = np.arange(20, dtype=np.float64).reshape(5, 4)
    backing = bytearray(src.nbytes + 1)
    unaligned = pa.py_buffer(memoryview(backing)[1:])
    assert unaligned.is_mutable and unaligned.address % 8 != 0
    _qdb.split_columns_into(src, "f8", unaligned)
    cols = np.frombuffer(unaligned, dtype=np.float64).reshape(4, 5)
    np.testing.assert_array_equal(cols.T, src)
    with pytest.raises(Exception, match="overlap"):
        _qdb.split_columns_into(src, "f8", pa.py_buffer(src))


def test_zero_row_resample_categorical_and_multi_dict_segments(tmp_path):
    arctic = Arctic(f"lmdb://{tmp_path / 'db'}")
    lib = arctic.create_library("t")
    cats = ["red", "blue", "green"]
    idx1 = pd.date_range("2024-01-01", periods=200, freq="s", name="ts")
    df1 = pd.DataFrame(
        {
            "a": np.arange(200, dtype=np.float64),
            "ticker": ["AAA", "BBB"] * 100,
            "cat": pd.Categorical(["red", "blue"] * 100, categories=cats),
        },
        index=idx1,
    )
    lib.write("s", df1)

    # Append a second segment with a disjoint dictionary set.
    idx2 = pd.date_range("2024-01-01 00:10:00", periods=200, freq="s", name="ts")
    df2 = pd.DataFrame(
        {
            "a": np.arange(200, 400, dtype=np.float64),
            "ticker": ["CCC", "DDD"] * 100,
            "cat": pd.Categorical(["green", "red"] * 100, categories=cats),
        },
        index=idx2,
    )
    lib.append("s", df2)
    full = pd.concat([df1, df2])

    # 0-row resample routed through pandas_block::fill must succeed cleanly.
    qb_empty = QueryBuilder()
    qb_empty = qb_empty[qb_empty["a"] > 1e9].resample("1min").agg({"a": "sum"})
    empty_res = lib.read("s", query_builder=qb_empty).data
    assert len(empty_res) == 0

    # Categorical filter (`Dictionary(Int8, Utf8)`) matches pandas.
    qb_cat = QueryBuilder()
    qb_cat = qb_cat[qb_cat["cat"] == "red"]
    assert_frame_equal(lib.read("s", query_builder=qb_cat).data, full[full["cat"] == "red"])

    # Multi-segment differing Parquet dictionaries filter & groupby accurately.
    qb_in = QueryBuilder()
    qb_in = qb_in[qb_in["ticker"].isin(["AAA", "DDD"])]
    assert_frame_equal(
        lib.read("s", query_builder=qb_in).data,
        full[full["ticker"].isin(["AAA", "DDD"])],
    )
    qb_gb = QueryBuilder().groupby("ticker").agg({"a": "sum"})
    assert_frame_equal(
        lib.read("s", query_builder=qb_gb).data,
        full.groupby("ticker")[["a"]].sum(),
    )

    # Non-native byte-order DatetimeIndex round-trips accurately.
    idx1_ns = idx1.as_unit("ns")
    be_idx = pd.DatetimeIndex(idx1_ns.asi8.astype(">i8").view(">M8[ns]"), name="ts")
    df_be = pd.DataFrame({"x": np.arange(200, dtype=np.float64)}, index=be_idx)
    lib.write("be_ts", df_be)
    assert_frame_equal(
        lib.read("be_ts").data,
        pd.DataFrame({"x": np.arange(200, dtype=np.float64)}, index=idx1_ns),
        check_freq=False,
    )

    # Sequential chained filters must only evaluate later clauses on rows surviving earlier ones.
    pow_df = pd.DataFrame({"x": [2, 3, 4, 5], "e": [1, -1, 2, -2]})
    lib.write("pow_filter", pow_df)
    qb_pow = QueryBuilder()
    qb_pow = qb_pow[qb_pow["e"] >= 0]
    qb_pow = qb_pow[(qb_pow["x"] ** qb_pow["e"]) > 3]
    assert_frame_equal(
        lib.read("pow_filter", query_builder=qb_pow).data.reset_index(drop=True),
        pd.DataFrame({"x": [4], "e": [2]}),
    )

    # Comparing two integer Categorical columns (`Dictionary(Int8, Int64)`) must work.
    icat_df = pd.DataFrame(
        {
            "c1": pd.Categorical([1, 2, 3, 2], categories=[1, 2, 3]),
            "c2": pd.Categorical([1, 3, 3, 1], categories=[1, 2, 3]),
        }
    )
    lib.write("icat", icat_df)
    qb_ic = QueryBuilder()
    qb_ic = qb_ic[qb_ic["c1"] == qb_ic["c2"]]
    assert_frame_equal(
        lib.read("icat", query_builder=qb_ic).data.reset_index(drop=True),
        icat_df[icat_df["c1"] == icat_df["c2"]].reset_index(drop=True),
    )

    # Registered primitive-backed Arrow ExtensionType must bypass `arrow_pool` on LMDB and
    # round-trip cleanly via PyTable.
    class _Int64ExtType(pa.ExtensionType):
        def __init__(self):
            super().__init__(pa.int64(), "qdb.test_int64_ext")

        def __arrow_ext_serialize__(self):
            return b""

        @classmethod
        def __arrow_ext_deserialize__(cls, storage_type, serialized):
            return cls()

    ext_type = _Int64ExtType()
    pa.register_extension_type(ext_type)
    try:
        storage_arr = pa.array([10, 20, 30, 40], type=pa.int64())
        ext_arr = pa.ExtensionArray.from_storage(ext_type, storage_arr)
        tbl = pa.table({"ext": ext_arr, "v": pa.array([1.0, 2.0, 3.0, 4.0])})
        lib.write("ext_tbl", tbl)
        raw_ext = lib._inner.read("ext_tbl", pandas_block=False)
        assert not raw_ext.has_arrow_pool
        got_tbl = lib.read("ext_tbl", output_format="pyarrow").data
        assert got_tbl.schema.field("ext").type == ext_type
        assert got_tbl.column("ext").to_pylist() == [10, 20, 30, 40]
    finally:
        pa.unregister_extension_type("qdb.test_int64_ext")
