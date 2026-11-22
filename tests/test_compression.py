"""Segment sizes against Parquet written by pyarrow for the same data."""

from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import qdb
from qdb import LibraryOptions

N = 300_000


def repetitive_frame() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    words = np.array(["alpha", "beta", "gamma", "delta", "epsilon"])
    sparse = rng.normal(size=N)
    sparse[rng.random(N) < 0.95] = np.nan
    return pd.DataFrame(
        {
            "category": words[rng.integers(0, 5, N)],
            "category_mostly_missing": np.where(
                rng.random(N) < 0.8, None, words[rng.integers(0, 5, N)]
            ),
            "code": rng.integers(0, 5, N),
            "constant": np.full(N, 42),
            "sparse": sparse,
            "price": np.round(100 + np.cumsum(rng.normal(size=N)) * 0.01, 2),
        },
        index=pd.date_range("2024-01-01", periods=N, freq="s", name="t"),
    )


def numeric_frame(rows: int = 200_000, cols: int = 10) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    idx = pd.date_range("2020-01-01", periods=rows, freq="s", name="ts")
    return pd.DataFrame(
        rng.standard_normal((rows, cols)),
        index=idx,
        columns=[f"c{i}" for i in range(cols)],
    )


def strings_frame(rows: int = 200_000) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    tickers = np.array([f"SYM{i:03d}" for i in range(100)])
    return pd.DataFrame(
        {
            "ticker": tickers[rng.integers(0, len(tickers), size=rows)],
            "order_id": [f"ORD-{i:08d}" for i in range(rows)],
            "qty": rng.integers(1, 1000, size=rows),
        },
        index=pd.date_range("2020-01-01", periods=rows, freq="s", name="ts"),
    )


def wide_frame(rows: int = 5_000, cols: int = 400) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    return pd.DataFrame(
        rng.standard_normal((rows, cols)),
        index=pd.date_range("2020-01-01", periods=rows, freq="min", name="ts"),
        columns=[f"f{i}" for i in range(cols)],
    )


def data_bytes(root: Path) -> int:
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file() and "data" in p.parts)


@pytest.mark.parametrize(("compression", "parquet_codec"), [("lz4", "snappy"), ("zstd", "zstd")])
@pytest.mark.parametrize(
    ("name", "builder"),
    [
        ("repetitive", repetitive_frame),
        ("numeric", numeric_frame),
        ("strings", strings_frame),
        ("wide", wide_frame),
    ],
)
def test_datasets_are_smaller_than_parquet(tmp_path, compression, parquet_codec, name, builder):
    df = builder()
    lib = qdb.Arctic(f"file://{tmp_path / 'qdb'}").create_library(
        "lib", LibraryOptions(compression=compression)
    )
    lib.write(name, df)
    pd.testing.assert_frame_equal(lib.read(name).data, df, check_freq=False)

    parquet = tmp_path / f"{name}.parquet"
    pq.write_table(pa.Table.from_pandas(df), parquet, compression=parquet_codec)
    stored = data_bytes(tmp_path / "qdb")
    assert stored < parquet.stat().st_size, (name, compression, stored, parquet.stat().st_size)


def test_lmdb_direct_read_round_trips_slices_and_formats(tmp_path):
    """Exercise DirectRead (LMDB QDB4 direct-into-pool decode) across slices and output formats."""
    df = numeric_frame(rows=150_000, cols=6)
    lib = qdb.Arctic(f"lmdb://{tmp_path / 'lmdb'}").create_library("lib")
    lib.write("num", df)

    # Full pandas, pyarrow, and polars reads.
    pd.testing.assert_frame_equal(lib.read("num").data, df, check_freq=False)
    tbl = lib.read("num", output_format="pyarrow").data
    assert isinstance(tbl, pa.Table)
    assert tbl.num_rows == len(df)
    np.testing.assert_array_equal(tbl.column("c0").to_numpy(), df["c0"].to_numpy())
    pl_df = lib.read("num", output_format="polars").data
    assert isinstance(pl_df, pl.DataFrame)
    np.testing.assert_array_equal(pl_df["c5"].to_numpy(), df["c5"].to_numpy())

    # Column projection, date_range, row_range, head, and tail across segment boundaries.
    pd.testing.assert_frame_equal(
        lib.read("num", columns=["c2", "c4"]).data, df[["c2", "c4"]], check_freq=False
    )
    pd.testing.assert_frame_equal(
        lib.read("num", date_range=(df.index[25_000], df.index[125_000])).data,
        df.iloc[25_000:125_001],
        check_freq=False,
    )
    pd.testing.assert_frame_equal(
        lib.read("num", row_range=(90_000, 110_000)).data,
        df.iloc[90_000:110_000],
        check_freq=False,
    )
    pd.testing.assert_frame_equal(lib.head("num", n=100).data, df.head(100), check_freq=False)
    pd.testing.assert_frame_equal(lib.tail("num", n=100).data, df.tail(100), check_freq=False)


@pytest.mark.parametrize("backend", ["lmdb", "file"])
def test_small_and_delta_tail_frames_round_trip(tmp_path, backend):
    """Regression test for short bitpack runs (< 8 bytes) and 1024-row delta-block tails."""
    uri = f"{backend}://{tmp_path / backend}"
    lib = qdb.Arctic(uri).create_library("lib")

    # 10-row frame with repeated long string + small integers (triggers <8-byte bitpack).
    small_df = pd.DataFrame(
        {"s": ["x" * 200] * 10, "i": [0, 4095, 1, 2, 3, 4, 5, 6, 7, 8]},
        index=pd.RangeIndex(10),
    )
    lib.write("small", small_df)
    pd.testing.assert_frame_equal(lib.read("small").data, small_df)

    # 1,027-row irregular tick frame (1024 + 3 rows -> 3-row delta tail < 8 bytes) + mixed dtypes.
    rng = np.random.default_rng(7)
    n = 1027
    steps = rng.integers(1, 50, size=n)
    ts = pd.to_datetime(1_704_067_200_000_000_000 + np.cumsum(steps) * 1_000_000, unit="ns")
    ticks = pd.DataFrame(
        {
            "price": np.round(100.0 + np.cumsum(rng.normal(0, 0.05, size=n)), 2),
            "qty": rng.integers(1, 500, size=n),
        },
        index=pd.DatetimeIndex(ts, name="ts"),
    )
    lib.write("ticks", ticks)
    pd.testing.assert_frame_equal(lib.read("ticks").data, ticks, check_freq=False)


def test_forward_filled_floats_do_not_regress_against_ipc(tmp_path):
    """Forward-filled floats with short runs should fall back to compressed IPC when smaller."""
    rng = np.random.default_rng(123)
    base = rng.standard_normal(33_333)
    ffill = np.repeat(base, 3)
    df = pd.DataFrame({"x": ffill}, index=pd.RangeIndex(len(ffill)))

    lib = qdb.Arctic(f"file://{tmp_path / 'qdb'}").create_library(
        "lib", LibraryOptions(compression="lz4")
    )
    lib.write("ffill", df)
    pd.testing.assert_frame_equal(lib.read("ffill").data, df)

    stored = data_bytes(tmp_path / "qdb")
    # Uncompressed is ~800 KB; ALPRD alone is ~679 KB; LZ4 IPC is ~334 KB.
    assert stored < 450_000, stored
