"""Benchmark QDB against ArcticDB and DuckDB on the same machine, disk and data.

Each engine runs in its own subprocess (so memory, caches and thread pools do not interfere).
QDB and ArcticDB use a fresh LMDB directory with identical segment sizes (100k rows x 127
columns) and LZ4 compression. DuckDB uses a fresh database file per library, one table per
symbol with the index stored as a ``ts`` column (see ``DuckDBLibrary``); it has no versions
or per-symbol metadata, so those operations are not measured for it. Every operation gets
one warm-up run; the reported number is the median of the timed runs. The whole suite is
repeated for several rounds, rotating the engine order, and the median across rounds is kept.

Query operations (filters, ``apply``, group-by and resample with each aggregation) are timed
one at a time, through ``QueryBuilder`` on QDB and ArcticDB and the equivalent SQL on DuckDB.

Storage is measured once, in its own process: each dataset in ``STORAGE_DATASETS`` is written
alone into a fresh library of every engine, and as a Parquet file (pyarrow defaults) for
reference, and the allocated disk blocks are summed.

Usage:
    python benchmarks/compare_arcticdb.py --rounds 3 --out results.json
    python benchmarks/compare_arcticdb.py --verify --rounds 3 --out results.json
    python benchmarks/compare_arcticdb.py --verify --rounds 0   # only check data equality
    python benchmarks/compare_arcticdb.py --engines qdb,arcticdb,duckdb --out results.json

The output JSON records every timing sample, the command, the git revision, the CPU, a hash
of each engine's native extension and whether the data equality check ran.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa

ROWS_PER_SEGMENT = 100_000
COLUMNS_PER_SEGMENT = 127
MAP_SIZE = "16GB"

# Dataset sizes, chosen to fit comfortably in ~3 GB of free RAM.
LONG_ROWS = 5_000_000
LONG_COLS = 10
STRING_ROWS = 1_000_000
WIDE_ROWS = 10_000
WIDE_COLS = 2_000
REPETITIVE_ROWS = 1_000_000
SMALL_ROWS = 100
SMALL_SYMBOLS = 300
APPENDS = 30
APPEND_ROWS = 1_000
SETTLE_SECONDS = 5


# --------------------------------------------------------------------------- data


def long_frame() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    idx = pd.date_range("2000-01-01", periods=LONG_ROWS, freq="s", name="ts")
    return pd.DataFrame(
        rng.normal(size=(LONG_ROWS, LONG_COLS)),
        index=idx,
        columns=[f"c{i}" for i in range(LONG_COLS)],
    )


def string_frame() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    idx = pd.date_range("2000-01-01", periods=STRING_ROWS, freq="s", name="ts")
    tickers = np.array([f"SYM{i:03d}" for i in range(100)], dtype=object)
    return pd.DataFrame(
        {
            "ticker": tickers[rng.integers(0, 100, STRING_ROWS)],
            "order_id": [f"ord-{i:012d}" for i in range(STRING_ROWS)],
            "qty": rng.integers(1, 1000, STRING_ROWS),
        },
        index=idx,
    )


def wide_frame() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    idx = pd.date_range("2000-01-01", periods=WIDE_ROWS, freq="min", name="ts")
    return pd.DataFrame(
        rng.normal(size=(WIDE_ROWS, WIDE_COLS)),
        index=idx,
        columns=[f"w{i}" for i in range(WIDE_COLS)],
    )


def repetitive_frame() -> pd.DataFrame:
    """Low-cardinality, constant and mostly missing columns, as in tick or reference data."""
    rng = np.random.default_rng(11)
    n = REPETITIVE_ROWS
    idx = pd.date_range("2000-01-01", periods=n, freq="s", name="ts")
    tickers = np.array([f"SYM{i:03d}" for i in range(100)], dtype=object)
    venues = np.array(["XNYS", "XNAS", "ARCX", "BATS"], dtype=object)
    bid = rng.normal(size=n)
    bid[rng.random(n) < 0.9] = np.nan
    return pd.DataFrame(
        {
            "ticker": tickers[rng.integers(0, 100, n)],
            "side": np.array(["buy", "sell"], dtype=object)[rng.integers(0, 2, n)],
            "venue": np.where(rng.random(n) < 0.8, None, venues[rng.integers(0, 4, n)]),
            "currency": np.full(n, "USD", dtype=object),
            "qty": rng.integers(1, 10, n) * 100,
            "price": np.round(100 + np.cumsum(rng.normal(size=n)) * 0.01, 2),
            "bid": bid,
        },
        index=idx,
    )


STORAGE_DATASETS = {
    "numeric 5Mx10": long_frame,
    "strings 1M": string_frame,
    "wide 10kx2000": wide_frame,
    "repetitive 1M": repetitive_frame,
}


def small_frame(seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2000-01-01", periods=SMALL_ROWS, freq="D", name="ts")
    return pd.DataFrame({"a": rng.normal(size=SMALL_ROWS), "b": np.arange(SMALL_ROWS)}, index=idx)


def tail_frame(start: pd.Timestamp, rows: int, cols: list[str], seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=rows, freq="s", name="ts")
    return pd.DataFrame(rng.normal(size=(rows, len(cols))), index=idx, columns=cols)


# --------------------------------------------------------------------------- engines


# Engines are imported inside open_library on purpose: each benchmark child process
# imports only the engine it measures, so the other engine's native library (its thread pools
# and allocator) is never loaded into the process being timed.


class _Result:
    """Holds a read result in ``.data``, like ArcticDB's VersionedItem."""

    __slots__ = ("data",)

    def __init__(self, data):
        self.data = data


def _ident(name: str) -> str:
    """Quote a SQL identifier."""
    return '"' + name.replace('"', '""') + '"'


def _ts(value: pd.Timestamp) -> str:
    """Format a timestamp as a SQL literal."""
    return f"TIMESTAMP '{pd.Timestamp(value).isoformat()}'"


class DuckDBLibrary:
    """The part of the Library API the suite uses, on one DuckDB database file.

    A symbol is a table holding the index as a ``ts`` column. Plain scans return rows in
    insertion order (DuckDB's ``preserve_insertion_order`` default), so head, tail and
    row_range are positional, as in ArcticDB. ``update`` inserts its rows at the end, so an
    updated table is no longer in index order; the suite's only read after an update is a
    date_range that excludes the updated rows. pandas output has ``ts`` set back as the index
    so every engine returns the same frame.
    """

    def __init__(self, path: Path):
        import duckdb

        path.mkdir(parents=True, exist_ok=True)
        self.con = duckdb.connect(str(path / "bench.duckdb"))

    def _insert(self, sql: str, data) -> None:
        """Run ``sql`` with ``data`` (pandas index reset to a column) registered as ``_src``."""
        if isinstance(data, pd.DataFrame):
            data = data.reset_index()
        self.con.register("_src", data)
        try:
            self.con.execute(sql)
        finally:
            self.con.unregister("_src")

    def write(self, symbol: str, data, index_column=None) -> None:
        """Create or replace the symbol's table from ``data``."""
        self._insert(f"CREATE OR REPLACE TABLE {_ident(symbol)} AS SELECT * FROM _src", data)

    def append(self, symbol: str, data) -> None:
        """Append ``data`` to the symbol's table."""
        self._insert(f"INSERT INTO {_ident(symbol)} SELECT * FROM _src", data)

    def update(self, symbol: str, data: pd.DataFrame) -> None:
        """Replace the rows in ``data``'s index range with ``data``, in one transaction."""
        start, end = _ts(data.index[0]), _ts(data.index[-1])
        self.con.execute("BEGIN TRANSACTION")
        try:
            self.con.execute(f"DELETE FROM {_ident(symbol)} WHERE ts BETWEEN {start} AND {end}")
            self._insert(f"INSERT INTO {_ident(symbol)} SELECT * FROM _src", data)
            self.con.execute("COMMIT")
        except BaseException:
            self.con.execute("ROLLBACK")
            raise

    def delete(self, symbol: str) -> None:
        """Drop the symbol's table."""
        self.con.execute(f"DROP TABLE {_ident(symbol)}")

    def checkpoint(self) -> None:
        """Merge the write-ahead log into the database file."""
        self.con.execute("CHECKPOINT")

    def read(self, symbol, columns=None, date_range=None, row_range=None, output_format="pandas"):
        """Read a symbol, optionally filtered by columns, date range or row range."""
        select = "*" if columns is None else ", ".join(_ident(c) for c in ["ts", *columns])
        sql = f"SELECT {select} FROM {_ident(symbol)}"
        if date_range is not None:
            start, end = date_range
            conds = []
            if start is not None:
                conds.append(f"ts >= {_ts(start)}")
            if end is not None:
                conds.append(f"ts <= {_ts(end)}")
            if conds:
                sql += " WHERE " + " AND ".join(conds)
        if row_range is not None:
            sql += f" LIMIT {row_range[1] - row_range[0]} OFFSET {row_range[0]}"
        rel = self.con.sql(sql)
        if output_format == "pyarrow":
            return _Result(rel.to_arrow_table())
        if output_format == "polars":
            return _Result(rel.pl())
        return _Result(rel.df().set_index("ts"))

    def head(self, symbol: str, n: int):
        """First ``n`` rows in insertion order."""
        return self.read(symbol, row_range=(0, n))

    def tail(self, symbol: str, n: int):
        """Last ``n`` rows in insertion order."""
        ((count,),) = self.con.execute(f"SELECT count(*) FROM {_ident(symbol)}").fetchall()
        return self.read(symbol, row_range=(max(count - n, 0), count))

    def list_symbols(self) -> list[str]:
        """Names of all tables."""
        return [r[0] for r in self.con.execute("SELECT table_name FROM duckdb_tables()").fetchall()]


ENGINES = ("qdb", "arcticdb", "duckdb")
# Operations an engine has no equivalent for; they are left out of its results.
UNSUPPORTED = {"duckdb": {"read_metadata", "list_versions"}}


def open_library(engine: str, path: Path):
    """Open a fresh library of ``engine`` in ``path``."""
    if engine == "duckdb":
        return DuckDBLibrary(path)
    uri = f"lmdb://{path}?map_size={MAP_SIZE}"
    if engine == "qdb":
        import qdb

        ac = qdb.Arctic(uri)
        opts = qdb.LibraryOptions(
            rows_per_segment=ROWS_PER_SEGMENT,
            columns_per_segment=COLUMNS_PER_SEGMENT,
            compression="lz4",
        )
        return ac.create_library("bench", opts)
    if engine == "arcticdb":
        import arcticdb

        ac = arcticdb.Arctic(uri)
        opts = arcticdb.LibraryOptions(
            rows_per_segment=ROWS_PER_SEGMENT, columns_per_segment=COLUMNS_PER_SEGMENT
        )
        return ac.create_library("bench", opts)
    raise ValueError(engine)


def write_polars(engine: str, lib, symbol: str, df: pl.DataFrame):
    """Write a Polars frame whose ``ts`` column is the index."""
    if engine in ("qdb", "duckdb"):
        return lib.write(symbol, df, index_column="ts")
    # Arrow/Polars input is experimental in ArcticDB 6.x and off by default.
    lib._nvs._set_allow_arrow_input(True)
    return lib.write(symbol, df, index_column=True)


def disk_bytes(path: Path) -> int:
    return sum(f.stat().st_blocks * 512 for f in path.rglob("*") if f.is_file())


# --------------------------------------------------------------------------- queries


@dataclass(frozen=True)
class Query:
    """One query, timed on its own: a QueryBuilder (QDB and ArcticDB share the API) and the
    equivalent DuckDB SQL (``{t}`` is the table)."""

    name: str
    dataset: str  # "long" or "strings"
    build: Callable  # (QueryBuilder(), where) -> QueryBuilder
    sql: str
    # Output index: the group-by column, else the timeseries index.
    index: str = "ts"
    # ArcticDB does not order group-by output, so the equality check sorts it first.
    unordered: bool = False


TICKERS = ["SYM001", "SYM050", "SYM099"]
GROUPBY_AGGREGATIONS = ("sum", "mean", "min", "max", "count")
# ArcticDB supports first/last for resample but not for group-by.
RESAMPLE_AGGREGATIONS = (*GROUPBY_AGGREGATIONS, "first", "last")


def sql_aggregate(fn: str, column: str) -> str:
    """DuckDB spelling of a QueryBuilder aggregation; first/last follow index order and skip
    missing values, as QDB's and ArcticDB's do (DuckDB's own first/last keep NULLs)."""
    if fn == "mean":
        return f"avg({column})"
    if fn in ("first", "last"):
        return f"{fn}({column} ORDER BY ts) FILTER (WHERE {column} IS NOT NULL)"
    return f"{fn}({column})"


def make_queries() -> list[Query]:
    """Every QueryBuilder operation on its own (chaining them is left to the user)."""
    queries = [
        Query(
            "query filter c0 > 1 (16% of rows)",
            "long",
            lambda q, where: q[q["c0"] > 1.0],
            "SELECT * FROM {t} WHERE c0 > 1.0",
        ),
        Query(
            "query filter c0 > 0 & c1 < 0",
            "long",
            lambda q, where: q[(q["c0"] > 0) & (q["c1"] < 0)],
            "SELECT * FROM {t} WHERE c0 > 0 AND c1 < 0",
        ),
        Query(
            "query filter isin 3 of 100 tickers",
            "strings",
            lambda q, where: q[q["ticker"].isin(TICKERS)],
            "SELECT * FROM {t} WHERE ticker IN (" + ", ".join(f"'{x}'" for x in TICKERS) + ")",
        ),
        Query(
            "query filter regex_match",
            "strings",
            lambda q, where: q[q["order_id"].regex_match("7$")],
            "SELECT * FROM {t} WHERE regexp_matches(order_id, '7$')",
        ),
        Query(
            "query apply c0 * 2 + c1",
            "long",
            lambda q, where: q.apply("x", q["c0"] * 2 + q["c1"]),
            "SELECT *, c0 * 2 + c1 AS x FROM {t}",
        ),
        Query(
            "query apply where(c0 > 0, c1, c2)",
            "long",
            lambda q, where: q.apply("x", where(q["c0"] > 0, q["c1"], q["c2"])),
            "SELECT *, CASE WHEN c0 > 0 THEN c1 ELSE c2 END AS x FROM {t}",
        ),
    ]
    for fn in GROUPBY_AGGREGATIONS:
        queries.append(
            Query(
                f"query groupby 100 tickers: {fn}(qty)",
                "strings",
                lambda q, where, fn=fn: q.groupby("ticker").agg({"qty": fn}),
                f"SELECT ticker, {sql_aggregate(fn, 'qty')} AS qty FROM {{t}} "
                "GROUP BY ticker ORDER BY ticker",
                index="ticker",
                unordered=True,
            )
        )
    for fn in RESAMPLE_AGGREGATIONS:
        queries.append(
            Query(
                f"query resample 1min: {fn}(c0)",
                "long",
                lambda q, where, fn=fn: q.resample("1min").agg({"c0": fn}),
                f"SELECT time_bucket(INTERVAL '1 minute', ts) AS ts, {sql_aggregate(fn, 'c0')} "
                "AS c0 FROM {t} GROUP BY 1 ORDER BY 1",
            )
        )
    return queries


QUERIES = make_queries()


def query_runner(engine: str) -> Callable[[Query, object, str], object]:
    """A function running a query on (library, symbol) and returning a pandas frame."""
    if engine == "duckdb":

        def run_sql(query: Query, lib: DuckDBLibrary, symbol: str):
            return lib.con.sql(query.sql.format(t=_ident(symbol))).df().set_index(query.index)

        return run_sql
    if engine == "qdb":
        from qdb import QueryBuilder, where
    else:
        from arcticdb import QueryBuilder, where

    def run(query: Query, lib, symbol: str):
        return lib.read(symbol, query_builder=query.build(QueryBuilder(), where)).data

    return run


# --------------------------------------------------------------------------- timing


def timeit(fn: Callable[[], object], reps: int, warmup: int = 1) -> dict:
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(reps):
        gc.collect()
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return {"median": statistics.median(times), "min": min(times), "reps": reps, "samples": times}


def run_suite(engine: str, workdir: Path) -> dict:
    """Run every benchmark for one engine and return the timings by operation."""
    results: dict[str, dict] = {}

    def record(name: str, stats: dict, **extra):
        stats.update(extra)
        results[name] = stats
        print(f"  [{engine}] {name}: {stats['median'] * 1000:.1f} ms", file=sys.stderr, flush=True)

    # ---- long numeric timeseries ------------------------------------------------
    df = long_frame()
    lib = open_library(engine, workdir / "long")
    counter = iter(range(1000))
    record(
        "write numeric 5Mx10",
        timeit(lambda: lib.write(f"w{next(counter)}", df), reps=3),
        mb=df.memory_usage().sum() / 1e6,
    )
    for i in range(4):  # free the space the timed writes used, as for every engine
        lib.delete(f"w{i}")
    lib.write("long", df)

    # Everything the later steps need from the source frame, so it can be freed before the
    # reads (identical for every engine; keeps memory pressure off the timed reads).
    mid = df.index[LONG_ROWS // 2]
    dr = (mid, mid + pd.Timedelta(seconds=LONG_ROWS // 100 - 1))
    cols = list(df.columns)
    next_start = df.index[-1] + pd.Timedelta(seconds=1)
    update_start = df.index[LONG_ROWS // 3]
    df = None
    gc.collect()

    record("read numeric 5Mx10 -> pandas", timeit(lambda: lib.read("long").data, reps=5))
    record(
        "read numeric 5Mx10 -> pyarrow",
        timeit(lambda: lib.read("long", output_format="pyarrow").data, reps=5),
    )
    record(
        "read numeric 5Mx10 -> polars",
        timeit(lambda: lib.read("long", output_format="polars").data, reps=5),
    )
    record(
        "read 2 of 10 columns",
        timeit(lambda: lib.read("long", columns=["c3", "c7"]).data, reps=5),
    )
    record("read date_range 1%", timeit(lambda: lib.read("long", date_range=dr).data, reps=20))
    record(
        "read row_range 1%",
        timeit(
            lambda: (
                lib.read("long", row_range=(LONG_ROWS // 2, LONG_ROWS // 2 + LONG_ROWS // 100)).data
            ),
            reps=20,
        ),
    )
    record("head(100)", timeit(lambda: lib.head("long", 100).data, reps=50))
    record("tail(100)", timeit(lambda: lib.tail("long", 100).data, reps=50))
    if "read_metadata" not in UNSUPPORTED.get(engine, ()):
        record("read_metadata", timeit(lambda: lib.read_metadata("long"), reps=100))
    run_query = query_runner(engine)
    for query in QUERIES:
        if query.dataset == "long":
            record(query.name, timeit(lambda q=query: run_query(q, lib, "long"), reps=5))

    appends = [
        tail_frame(next_start + pd.Timedelta(seconds=i * APPEND_ROWS), APPEND_ROWS, cols, i)
        for i in range(APPENDS + 1)
    ]
    it = iter(appends)
    record("append 1k rows", timeit(lambda: lib.append("long", next(it)), reps=APPENDS))

    patch = tail_frame(update_start, 10_000, cols, 99)
    record("update 10k rows (middle)", timeit(lambda: lib.update("long", patch), reps=5))
    if "list_versions" not in UNSUPPORTED.get(engine, ()):
        record("list_versions (~40 versions)", timeit(lambda: lib.list_versions("long"), reps=20))
    record(
        "read after 30 appends",
        timeit(lambda: lib.read("long", date_range=(next_start, None)).data, reps=20),
    )
    appends = patch = None
    gc.collect()

    # ---- polars input ---------------------------------------------------------------
    pdf = pl.from_pandas(long_frame().reset_index())
    lib_pl = open_library(engine, workdir / "polars")
    counter_pl = iter(range(1000))
    record(
        "write polars 5Mx10",
        timeit(lambda: write_polars(engine, lib_pl, f"p{next(counter_pl)}", pdf), reps=3),
    )
    for i in range(4):
        lib_pl.delete(f"p{i}")
    write_polars(engine, lib_pl, "p", pdf)
    pdf = None
    gc.collect()
    record(
        "read polars-written -> polars",
        timeit(lambda: lib_pl.read("p", output_format="polars").data, reps=5),
    )
    pdf = None
    gc.collect()

    # ---- strings ----------------------------------------------------------------------
    sdf = string_frame()
    lib_s = open_library(engine, workdir / "strings")
    counter_s = iter(range(1000))
    record("write strings 1Mx3", timeit(lambda: lib_s.write(f"s{next(counter_s)}", sdf), reps=3))
    for i in range(4):
        lib_s.delete(f"s{i}")
    lib_s.write("s", sdf)
    sdf = None
    gc.collect()
    record("read strings 1Mx3 -> pandas", timeit(lambda: lib_s.read("s").data, reps=5))
    record(
        "read strings 1Mx3 -> pyarrow",
        timeit(lambda: lib_s.read("s", output_format="pyarrow").data, reps=5),
    )
    for query in QUERIES:
        if query.dataset == "strings":
            record(query.name, timeit(lambda q=query: run_query(q, lib_s, "s"), reps=10))
    sdf = None
    gc.collect()

    # ---- wide -------------------------------------------------------------------------
    wdf = wide_frame()
    lib_w = open_library(engine, workdir / "wide")
    counter_w = iter(range(1000))
    record("write wide 10kx2000", timeit(lambda: lib_w.write(f"x{next(counter_w)}", wdf), reps=3))
    for i in range(4):
        lib_w.delete(f"x{i}")
    lib_w.write("wide", wdf)
    wdf = None
    gc.collect()
    record("read wide 10kx2000", timeit(lambda: lib_w.read("wide").data, reps=5))
    some = [f"w{i}" for i in range(0, WIDE_COLS, WIDE_COLS // 10)]
    record(
        "read 10 of 2000 columns", timeit(lambda: lib_w.read("wide", columns=some).data, reps=10)
    )
    wdf = None
    gc.collect()

    # ---- many small symbols -----------------------------------------------------------
    lib_m = open_library(engine, workdir / "small")
    smalls = [small_frame(i) for i in range(SMALL_SYMBOLS + 1)]
    it_w = iter(range(SMALL_SYMBOLS + 1))
    record(
        "write small (100 rows)",
        timeit(
            lambda: (lambda i: lib_m.write(f"sym{i}", smalls[i]))(next(it_w)), reps=SMALL_SYMBOLS
        ),
    )
    it_r = iter(range(10_000))
    record(
        "read small (100 rows)",
        timeit(lambda: lib_m.read(f"sym{next(it_r) % SMALL_SYMBOLS}").data, reps=SMALL_SYMBOLS),
    )
    record(f"list_symbols ({SMALL_SYMBOLS} symbols)", timeit(lambda: lib_m.list_symbols(), reps=20))
    return results


# --------------------------------------------------------------------------- storage


def storage(workdir: Path, engines: list[str]) -> dict[str, dict[str, float]]:
    """On-disk MB of each dataset per engine, plus ``parquet`` (pandas ``to_parquet``)."""
    sizes: dict[str, dict[str, float]] = {e: {} for e in [*engines, "parquet"]}
    for name, make in STORAGE_DATASETS.items():
        df = make()
        for engine in sizes:
            path = workdir / engine
            if engine == "parquet":
                path.mkdir()
                df.to_parquet(path / "data.parquet")
            else:
                lib = open_library(engine, path)
                lib.write("data", df)
                if engine == "duckdb":
                    lib.checkpoint()  # move the data out of the write-ahead log into the file
                del lib
                gc.collect()
            sizes[engine][name] = disk_bytes(path) / 1e6
            print(f"storage {name}: {engine} {sizes[engine][name]:.1f} MB", file=sys.stderr)
            shutil.rmtree(path)
        del df
        gc.collect()
    return sizes


# --------------------------------------------------------------------------- verify


def verify(workdir: Path, engines: list[str]) -> None:
    """Every engine must return the same data as QDB for the benchmarked reads and queries.

    Datasets are checked one at a time and compared natively (no object conversion) to keep
    peak memory low.
    """
    libs = {e: open_library(e, workdir / e) for e in dict.fromkeys(["qdb", *engines])}
    runners = {e: query_runner(e) for e in libs}
    for name, make in (("long", long_frame), ("strings", string_frame), ("wide", wide_frame)):
        df = make()
        for lib in libs.values():
            lib.write(name, df)
        mid = df.index[len(df) // 2]
        reads = {
            "full": {},
            "date_range": {"date_range": (mid, mid + pd.Timedelta(hours=1))},
            "columns": {"columns": list(df.columns[:2])},
        }
        df = None
        gc.collect()
        for label, kwargs in reads.items():
            q = libs["qdb"].read(name, **kwargs).data
            for engine, lib in libs.items():
                if engine == "qdb":
                    continue
                other = lib.read(name, **kwargs).data
                pd.testing.assert_frame_equal(
                    q, other, check_freq=False, check_dtype=False, check_index_type=False
                )
                print(f"verified {name}/{label}: {engine} == qdb, {len(q)} rows", file=sys.stderr)
                del other
                gc.collect()
            del q
            gc.collect()
        for query in QUERIES:
            if query.dataset != name:
                continue
            q = runners["qdb"](query, libs["qdb"], name)
            for engine, lib in libs.items():
                if engine == "qdb":
                    continue
                other = runners[engine](query, lib, name)
                if query.unordered:
                    other = other.sort_index()
                pd.testing.assert_frame_equal(
                    q, other, check_freq=False, check_dtype=False, check_index_type=False
                )
                print(f"verified {query.name}: {engine} == qdb, {len(q)} rows", file=sys.stderr)
                del other
                gc.collect()
            del q
            gc.collect()


# --------------------------------------------------------------------------- main


EXTENSION_MODULES = {"qdb": "qdb._qdb", "arcticdb": "arcticdb_ext", "duckdb": "_duckdb"}


def extension_identity(engine: str) -> dict:
    """Path and SHA-256 of the engine's native extension, which the child has already loaded."""
    module = sys.modules.get(EXTENSION_MODULES[engine]) or sys.modules[engine]
    path = Path(module.__file__)
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def child(engine: str, out: Path, engines: list[str]) -> None:
    """Run the suite (or the equality check) in this process and write the results."""
    workdir = Path(tempfile.mkdtemp(prefix=f"bench-{engine}-", dir=out.parent))
    try:
        if engine == "verify":
            verify(workdir, engines)
            return
        if engine == "storage":
            out.write_text(json.dumps(storage(workdir, engines)))
            return
        results = run_suite(engine, workdir)
        out.write_text(json.dumps({"build": extension_identity(engine), "results": results}))
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def git_revision() -> dict:
    repo = Path(__file__).resolve().parent
    try:
        rev = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"], cwd=repo, capture_output=True, text=True, check=True
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return {"revision": None, "dirty": None}
    return {"revision": rev, "dirty": bool(status.strip())}


def cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def installed_version(package: str) -> str | None:
    """Version of an installed package, or None."""
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def environment(engines: list[str]) -> dict:
    """Machine and library versions recorded with the results."""
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu": cpu_model(),
        "cpus": os.cpu_count(),
        **{engine: installed_version(engine) for engine in engines},
        "pandas": pd.__version__,
        "pyarrow": pa.__version__,
        "polars": pl.__version__,
        "numpy": np.__version__,
    }


def main() -> None:
    """Parse arguments and run the rounds (or, with ``--child``, one engine)."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--child", choices=[*ENGINES, "verify", "storage"])
    parser.add_argument(
        "--engines",
        default="qdb,arcticdb",
        help=f"comma-separated engines to benchmark, from {', '.join(ENGINES)}",
    )
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--out", type=Path, default=Path("results.json"))
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--workdir", type=Path, default=None)
    parser.add_argument(
        "--engine-order",
        default=None,
        help="comma-separated engine order used in every round, e.g. 'arcticdb,qdb' "
        "(default: rotate the order between rounds)",
    )
    args = parser.parse_args()
    engines = [e.strip() for e in (args.engine_order or args.engines).split(",")]
    unknown = set(engines) - set(ENGINES)
    if unknown:
        parser.error(f"unknown engines: {', '.join(sorted(unknown))}")

    if args.child:
        child(args.child, args.out, engines)
        return

    base = Path(tempfile.mkdtemp(prefix="qdb-bench-", dir=args.workdir))
    try:
        # Each in its own process, so the timed runs share the memory cap with nothing else.
        def run_child(kind: str) -> Path:
            out = base / kind
            subprocess.run(
                [
                    sys.executable,
                    __file__,
                    "--child",
                    kind,
                    "--engines",
                    ",".join(engines),
                    "--out",
                    str(out),
                ],
                check=True,
            )
            return out

        if args.verify:
            run_child("verify")
        if args.rounds == 0:
            return
        sizes = json.loads(run_child("storage").read_text())
        rounds: dict[str, list[dict]] = {e: [] for e in engines}
        builds: dict[str, list[dict]] = {e: [] for e in engines}
        orders: list[list[str]] = []
        os.sync()  # every engine, including the first, starts on a settled disk
        time.sleep(SETTLE_SECONDS)
        for r in range(args.rounds):
            shift = 0 if args.engine_order else r % len(engines)
            order = engines[shift:] + engines[:shift]
            orders.append(order)
            for engine in order:
                print(f"round {r + 1}/{args.rounds}: {engine}", file=sys.stderr, flush=True)
                out = base / f"{engine}-{r}.json"
                subprocess.run(
                    [sys.executable, __file__, "--child", engine, "--out", str(out)], check=True
                )
                data = json.loads(out.read_text())
                rounds[engine].append(data["results"])
                builds[engine].append(data["build"])
                # Let the previous engine's file deletions and writeback finish so they do not
                # slow down whichever engine runs next.
                os.sync()
                time.sleep(SETTLE_SECONDS)
        summary = {}
        for engine, runs in rounds.items():
            summary[engine] = {}
            for op in runs[0]:
                key = "value" if "value" in runs[0][op] else "median"
                summary[engine][op] = statistics.median(run[op][key] for run in runs)
        args.out.write_text(
            json.dumps(
                {
                    "environment": environment(engines),
                    "engines": engines,
                    "command": [Path(sys.executable).name, *sys.argv],
                    "source": git_revision(),
                    "builds": builds,
                    "verified": args.verify,
                    # Engine order of each round; rounds[engine][i] ran in round i.
                    "orders": orders,
                    "rounds": rounds,
                    "summary": summary,
                    # On-disk MB by engine (and "parquet") and dataset.
                    "storage": sizes,
                },
                indent=1,
            )
        )
        print_table(summary)
        print_storage(sizes)
    finally:
        shutil.rmtree(base, ignore_errors=True)


def print_storage(sizes: dict) -> None:
    """Print the on-disk sizes as a plain-text table, MB."""
    columns = list(sizes)
    print(f"\n{'disk (MB)':40}" + "".join(f" {c:>12}" for c in columns))
    for name in STORAGE_DATASETS:
        print(f"{name:40}" + "".join(f" {sizes[c][name]:>12.1f}" for c in columns))


def print_table(summary: dict) -> None:
    """Print the summary as a plain-text table, ms (MB for disk sizes)."""
    engines = list(summary)
    ops = list(dict.fromkeys(op for e in engines for op in summary[e]))
    print(f"{'operation':40}" + "".join(f" {e:>12}" for e in engines))
    for op in ops:
        cells = []
        for e in engines:
            v = summary[e].get(op)
            if v is None:
                cells.append("n/a")
            else:
                cells.append(f"{v:.1f}" if "MB" in op else f"{v * 1000:.2f}")
        print(f"{op:40}" + "".join(f" {c:>12}" for c in cells))


if __name__ == "__main__":
    main()
