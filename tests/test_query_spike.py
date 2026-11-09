"""Query engine spike: filters and projections pushed into the engine via the binding."""

import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

import qdb
from qdb.exceptions import InvalidInput, SymbolNotFound


@pytest.fixture
def frame():
    n = 50
    return pd.DataFrame(
        {
            "a": np.arange(n, dtype="int64"),
            "b": np.arange(n) / 2.0,
            "c": [("x", "y", "z")[i % 3] for i in range(n)],
        },
        index=pd.date_range("2024-01-01", periods=n, freq="D", name="ts"),
    )


def _query(lib, symbol, filter=None, **kwargs):
    raw = lib._inner.query(symbol, None if filter is None else json.dumps(filter), **kwargs)
    return raw.version, pa.table(raw.take_table())


def test_filter_and_projection_across_backends(small_lib, frame):
    small_lib.write("s", frame)
    start = pd.Timestamp("2024-01-31").value
    filter = {
        "op": "and",
        "args": [
            {"op": "ge", "args": [{"col": "ts"}, {"ts": start}]},
            {"op": "isin", "args": [{"col": "c"}], "values": ["x", "z"]},
        ],
    }
    version, table = _query(small_lib, "s", filter, columns=["b"])

    expected = frame[(frame.index >= "2024-01-31") & frame.c.isin(["x", "z"])]
    assert version.version == 0
    assert table.column_names == ["ts", "b"]
    assert table.column("b").to_pylist() == expected.b.tolist()
    assert table.column("ts").to_pandas().tolist() == list(expected.index)


def test_query_errors_map_to_qdb_exceptions(small_lib, frame):
    small_lib.write("s", frame)
    with pytest.raises(SymbolNotFound):
        _query(small_lib, "missing")
    with pytest.raises(InvalidInput):
        _query(small_lib, "s", {"op": "gt", "args": [{"col": "nope"}, {"lit": 1}]})
    with pytest.raises(InvalidInput):
        small_lib._inner.query("s", "{not json")


@pytest.mark.skipif(not hasattr(qdb._qdb.Library, "sql"), reason="built without the sql feature")
def test_sql_aggregation(small_lib, frame):
    small_lib.write("s", frame)
    raw = small_lib._inner.sql("s", "SELECT c, sum(a) AS total FROM s GROUP BY c ORDER BY c")
    table = pa.table(raw.take_table())
    expected = frame.groupby("c").a.sum()
    assert table.column("c").to_pylist() == expected.index.tolist()
    assert table.column("total").to_pylist() == expected.tolist()
