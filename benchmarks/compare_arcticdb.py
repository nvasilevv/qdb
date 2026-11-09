"""Benchmark QDB against ArcticDB on the same machine, storage backend and data.

Each engine runs in its own subprocess (so memory, caches and thread pools do not interfere),
against a fresh LMDB directory with identical segment sizes (100k rows x 127 columns) and LZ4
compression. Every operation gets one warm-up run; the reported number is the median of the
timed runs. The whole suite is repeated for several rounds, alternating engine order, and the
median across rounds is kept.

Usage:
    python benchmarks/compare_arcticdb.py --rounds 3 --out results.json
    python benchmarks/compare_arcticdb.py --verify --rounds 3 --out results.json
    python benchmarks/compare_arcticdb.py --verify --rounds 0   # only check data equality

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
from importlib.metadata import version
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


def open_library(engine: str, path: Path):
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
    if engine == "qdb":
        return lib.write(symbol, df, index_column="ts")
    # Arrow/Polars input is experimental in ArcticDB 6.x and off by default.
    lib._nvs._set_allow_arrow_input(True)
    return lib.write(symbol, df, index_column=True)


def disk_bytes(path: Path) -> int:
    return sum(f.stat().st_blocks * 512 for f in path.rglob("*") if f.is_file())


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

    size_lib = open_library(engine, workdir / "size")
    size_lib.write("long", df)
    results["disk numeric 5Mx10 (MB)"] = {"value": disk_bytes(workdir / "size") / 1e6}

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
    record("read_metadata", timeit(lambda: lib.read_metadata("long"), reps=100))

    appends = [
        tail_frame(next_start + pd.Timedelta(seconds=i * APPEND_ROWS), APPEND_ROWS, cols, i)
        for i in range(APPENDS + 1)
    ]
    it = iter(appends)
    record("append 1k rows", timeit(lambda: lib.append("long", next(it)), reps=APPENDS))

    patch = tail_frame(update_start, 10_000, cols, 99)
    record("update 10k rows (middle)", timeit(lambda: lib.update("long", patch), reps=5))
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


# --------------------------------------------------------------------------- verify


def verify(workdir: Path) -> None:
    """Both engines must return the same data for the benchmarked reads.

    Datasets are checked one at a time and compared natively (no object conversion) to keep
    peak memory low.
    """
    libs = {e: open_library(e, workdir / e) for e in ("qdb", "arcticdb")}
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
            a = libs["arcticdb"].read(name, **kwargs).data
            pd.testing.assert_frame_equal(q, a, check_freq=False, check_dtype=False)
            print(f"verified {name}/{label}: {len(q)} rows equal", file=sys.stderr)
            del q, a
            gc.collect()


# --------------------------------------------------------------------------- main


EXTENSION_MODULES = {"qdb": "qdb._qdb", "arcticdb": "arcticdb_ext"}


def extension_identity(engine: str) -> dict:
    """Path and SHA-256 of the engine's native extension, which the child has already loaded."""
    path = Path(sys.modules[EXTENSION_MODULES[engine]].__file__)
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def child(engine: str, out: Path) -> None:
    workdir = Path(tempfile.mkdtemp(prefix=f"bench-{engine}-", dir=out.parent))
    try:
        if engine == "verify":
            verify(workdir)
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


def environment() -> dict:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu": cpu_model(),
        "cpus": os.cpu_count(),
        "qdb": version("qdb"),
        "arcticdb": version("arcticdb"),
        "pandas": pd.__version__,
        "pyarrow": pa.__version__,
        "polars": pl.__version__,
        "numpy": np.__version__,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--child", choices=["qdb", "arcticdb", "verify"])
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--out", type=Path, default=Path("results.json"))
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--workdir", type=Path, default=None)
    parser.add_argument(
        "--engine-order",
        default=None,
        help="comma-separated engine order used in every round, e.g. 'arcticdb,qdb' "
        "(default: alternate the order between rounds)",
    )
    args = parser.parse_args()

    if args.child:
        child(args.child, args.out)
        return

    base = Path(tempfile.mkdtemp(prefix="qdb-bench-", dir=args.workdir))
    try:
        if args.verify:
            # In its own process, so the timed runs share the memory cap with nothing else.
            subprocess.run(
                [sys.executable, __file__, "--child", "verify", "--out", str(base / "verify")],
                check=True,
            )
        if args.rounds == 0:
            return
        rounds: dict[str, list[dict]] = {"qdb": [], "arcticdb": []}
        builds: dict[str, list[dict]] = {"qdb": [], "arcticdb": []}
        orders: list[list[str]] = []
        os.sync()  # every engine, including the first, starts on a settled disk
        time.sleep(SETTLE_SECONDS)
        for r in range(args.rounds):
            if args.engine_order:
                order = [e.strip() for e in args.engine_order.split(",")]
            else:
                order = ["qdb", "arcticdb"] if r % 2 == 0 else ["arcticdb", "qdb"]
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
                    "environment": environment(),
                    "command": [Path(sys.executable).name, *sys.argv],
                    "source": git_revision(),
                    "builds": builds,
                    "verified": args.verify,
                    # Engine order of each round; rounds[engine][i] ran in round i.
                    "orders": orders,
                    "rounds": rounds,
                    "summary": summary,
                },
                indent=1,
            )
        )
        print_table(summary)
    finally:
        shutil.rmtree(base, ignore_errors=True)


def print_table(summary: dict) -> None:
    print(f"{'operation':40} {'QDB':>12} {'ArcticDB':>12} {'ArcticDB/QDB':>13}")
    for op, q in summary["qdb"].items():
        a = summary["arcticdb"][op]
        unit = "MB" if "MB" in op else "ms"
        fmt = (lambda v: f"{v:.1f}") if unit == "MB" else (lambda v: f"{v * 1000:.2f}")
        print(f"{op:40} {fmt(q):>12} {fmt(a):>12} {a / q:>12.2f}x")


if __name__ == "__main__":
    main()
