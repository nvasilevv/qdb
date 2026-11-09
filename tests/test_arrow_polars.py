from datetime import datetime

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest
from polars.testing import assert_frame_equal as pl_assert_frame_equal
from polars.testing import assert_series_equal as pl_assert_series_equal

from qdb import Arctic, OutputFormat
from qdb.exceptions import InvalidInput, SchemaMismatch, UnsortedIndex


def polars_ts(n=10, start=datetime(2024, 1, 1), offset=0):
    return pl.DataFrame(
        {
            "ts": pl.datetime_range(
                start, start + pl.duration(days=n - 1), interval="1d", eager=True, time_unit="ns"
            )
            if n
            else pl.Series("ts", [], dtype=pl.Datetime("ns")),
            "x": np.arange(n, dtype=np.int64) + offset,
            "name": [f"n{i + offset}" for i in range(n)],
        }
    )


def test_polars_round_trip(small_lib):
    df = polars_ts()
    small_lib.write("p", df)
    out = small_lib.read("p", output_format="polars").data
    pl_assert_frame_equal(out, df)


def test_polars_index_column_enables_date_range(small_lib):
    df = polars_ts()
    small_lib.write("p", df, index_column="ts")
    out = small_lib.read(
        "p", date_range=("2024-01-03", "2024-01-05"), output_format=OutputFormat.POLARS
    ).data
    pl_assert_frame_equal(out, df.slice(2, 3))
    assert out["ts"].flags["SORTED_ASC"]


def test_polars_append_and_update(small_lib):
    small_lib.write("p", polars_ts(4), index_column="ts")
    small_lib.append("p", polars_ts(3, start=datetime(2024, 1, 5), offset=4), index_column="ts")
    expected = polars_ts(7)
    pl_assert_frame_equal(small_lib.read("p", output_format="polars").data, expected)

    patch = polars_ts(2, start=datetime(2024, 1, 2), offset=100)
    small_lib.update("p", patch)
    out = small_lib.read("p", output_format="polars").data
    assert out["x"].to_list() == [0, 100, 101, 3, 4, 5, 6]

    with pytest.raises(UnsortedIndex):
        small_lib.append("p", polars_ts(1), index_column="ts")


def test_polars_series(small_lib):
    s = pl.Series("vals", [1.5, 2.5, None])
    small_lib.write("s", s)
    pl_assert_series_equal(small_lib.read("s", output_format="polars").data, s)
    pd.testing.assert_series_equal(
        small_lib.read("s").data, pd.Series([1.5, 2.5, None], name="vals")
    )


def test_polars_to_pandas_uses_index_column(small_lib):
    df = polars_ts(3)
    small_lib.write("p", df, index_column="ts")
    out = small_lib.read("p").data
    assert isinstance(out.index, pd.DatetimeIndex)
    assert out.index.name == "ts"
    assert out["x"].tolist() == [0, 1, 2]


def test_pyarrow_round_trip(small_lib):
    table = pa.table(
        {
            "a": pa.array([1, 2, 3], pa.int32()),
            "b": pa.array(["x", None, "z"], pa.string()),
            "c": pa.array([[1], [], [2, 3]], pa.list_(pa.int64())),
            "d": pa.array([1.0, 2.0, None]),
        }
    )
    small_lib.write("t", table)
    out = small_lib.read("t", output_format="pyarrow").data
    # Variable-width strings are stored as large_string.
    assert out.schema.field("b").type == pa.large_string()
    assert out.cast(table.schema).equals(table)

    batch = pa.record_batch({"a": [1, 2]})
    small_lib.write("batch", batch)
    assert small_lib.read("batch", output_format="pyarrow").data.column("a").to_pylist() == [1, 2]


def test_pandas_written_read_as_arrow_and_polars(small_lib):
    df = pd.DataFrame(
        {"x": np.arange(5), "y": list("abcde")},
        index=pd.date_range("2024", periods=5, name="when"),
    )
    small_lib.write("df", df)
    table = small_lib.read("df", output_format="pyarrow").data
    assert table.column_names[0] == "when"
    assert table.num_rows == 5
    # pandas metadata survives, so pyarrow can rebuild the DataFrame itself.
    pd.testing.assert_frame_equal(table.to_pandas(), df, check_freq=False)

    pdf = small_lib.read("df", output_format="polars").data
    assert pdf.columns == ["when", "x", "y"]
    assert pdf["y"].to_list() == list("abcde")


def test_mixed_producers_append(small_lib):
    df = pd.DataFrame({"x": [1, 2], "s": ["a", "b"]})
    small_lib.write("mixed", df)
    small_lib.append("mixed", pl.DataFrame({"x": [3], "s": ["c"]}))
    out = small_lib.read("mixed").data
    assert out["x"].tolist() == [1, 2, 3]
    assert out["s"].tolist() == ["a", "b", "c"]


def test_arrow_input_validation(small_lib):
    with pytest.raises(InvalidInput):
        small_lib.write("p", polars_ts(), index_column="x")  # not a timestamp
    with pytest.raises(InvalidInput):
        small_lib.write("p", polars_ts(), index_column="nope")
    with pytest.raises(InvalidInput):
        small_lib.write("p", pd.DataFrame({"a": [1]}), index_column="a")
    small_lib.write("p", polars_ts(3), index_column="ts")
    with pytest.raises(SchemaMismatch):
        small_lib.append("p", polars_ts(3, start=datetime(2025, 1, 1)).drop("name"))


def test_output_format_defaults(tmp_path):
    uri = f"lmdb://{tmp_path}"
    ac = Arctic(uri, output_format="polars")
    lib = ac.create_library("lib")
    lib.write("s", pd.DataFrame({"a": [1]}))
    assert isinstance(lib.read("s").data, pl.DataFrame)
    assert isinstance(lib.read("s", output_format="pandas").data, pd.DataFrame)
    arrow_lib = ac.get_library("lib", output_format="pyarrow")
    assert isinstance(arrow_lib.head("s").data, pa.Table)
    assert isinstance(Arctic(uri)["lib"].read("s").data, pd.DataFrame)
    with pytest.raises(ValueError):
        lib.read("s", output_format="excel")


def test_any_arrow_stream_object(small_lib):
    class Stream:
        def __init__(self, table):
            self._table = table

        def __arrow_c_stream__(self, requested_schema=None):
            return self._table.__arrow_c_stream__(requested_schema)

    small_lib.write("stream", Stream(pa.table({"v": [1, 2, 3]})))
    assert small_lib.read("stream", output_format="pyarrow").data.column("v").to_pylist() == [
        1,
        2,
        3,
    ]


def test_pandas_nan_reads_back_as_nan_in_polars(small_lib):
    # NaN is a float value, not a missing marker (matches ArcticDB); None/NA are nulls.
    small_lib.write("f", pd.DataFrame({"x": [1.0, float("nan")]}))
    out = small_lib.read("f", output_format="polars").data
    assert out["x"].is_nan().to_list() == [False, True]
    assert out["x"].null_count() == 0
