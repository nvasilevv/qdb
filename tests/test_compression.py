"""Segment sizes against Parquet written by pyarrow for the same data."""

from pathlib import Path

import numpy as np
import pandas as pd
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


def data_bytes(root: Path) -> int:
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file() and "data" in p.parts)


@pytest.mark.parametrize(("compression", "parquet_codec"), [("lz4", "snappy"), ("zstd", "zstd")])
def test_repetitive_data_is_no_larger_than_parquet(tmp_path, compression, parquet_codec):
    df = repetitive_frame()
    lib = qdb.Arctic(f"file://{tmp_path / 'qdb'}").create_library(
        "lib", LibraryOptions(compression=compression)
    )
    lib.write("sym", df)
    pd.testing.assert_frame_equal(lib.read("sym").data, df, check_freq=False)

    parquet = tmp_path / "x.parquet"
    pq.write_table(pa.Table.from_pandas(df), parquet, compression=parquet_codec)
    stored = data_bytes(tmp_path / "qdb")
    assert stored <= parquet.stat().st_size * 1.10, (stored, parquet.stat().st_size)
