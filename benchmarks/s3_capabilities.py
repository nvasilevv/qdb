"""End-to-end S3 and R2 capability verification without AWS or Cloudflare accounts.

Starts an ephemeral local S3-compatible server (``versitygw`` when available, else
``moto``; or connects to ``--endpoint``) and verifies QDB's capabilities over both
``s3://`` and ``r2://``:

* Library lifecycle (create, list, get_or_create, delete + object cleanup)
* R2 environment-variable configuration (``R2_ENDPOINT``, ``R2_ACCESS_KEY_ID``,
  ``R2_SECRET_ACCESS_KEY`` with no credentials in the URI)
* CRUD across pandas, Polars and pyarrow formats, append, mid-range update, slices,
  head/tail, description and metadata
* Versioning, time travel (by version, timestamp and snapshot), snapshots surviving
  deletion, pruning and GC object reclamation
* ``QueryBuilder`` filters, ``isin``, ``regex_match``, ``apply``/``where``, ``groupby``
  and ``resample``
* Streaming Polars ``Library.scan`` with column projection and index filter pushdown
* HTTP byte-range column reads (``206 Partial Content``, verifying fewer bytes on the wire)
* Bounded ``read_memory`` (smaller than one segment) and ``read_concurrency``
* Optimistic concurrency via conditional PUT (multi-threaded writes + conflicting appends)
* Renewable S3 ``credentials=`` callback executed off the caller's Python thread
* QDB4 columnar storage compression compared with Parquet on object storage

Usage::

    python benchmarks/s3_capabilities.py
    python benchmarks/s3_capabilities.py --server versitygw --schemes s3,r2 --out s3_caps.json
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import sys
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from polars.testing import assert_frame_equal as assert_polars_equal

import qdb
from qdb import LibraryOptions, QueryBuilder, where
from qdb.exceptions import (
    ConcurrentModification,
    LibraryExists,
    LibraryNotFound,
    SnapshotNotFound,
    VersionNotFound,
)

# Ensure sibling imports work whether invoked as a script or imported from tests.
_BENCH_DIR = str(Path(__file__).resolve().parent)
if _BENCH_DIR not in sys.path:
    sys.path.insert(0, _BENCH_DIR)

from local_s3 import (  # noqa: E402
    DEFAULT_ACCESS_KEY,
    DEFAULT_BUCKET,
    DEFAULT_REGION,
    DEFAULT_SECRET_KEY,
    LocalS3,
    local_s3,
)

R2_ENV_KEYS = (
    "R2_ACCOUNT_ID",
    "CLOUDFLARE_ACCOUNT_ID",
    "R2_ACCESS_KEY_ID",
    "R2_SECRET_ACCESS_KEY",
    "R2_SESSION_TOKEN",
    "R2_ENDPOINT",
    "R2_JURISDICTION",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
)


# --------------------------------------------------------------------------- counting proxy


class _ProxyHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def _forward(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length) if length > 0 else b""
        conn = http.client.HTTPConnection(
            self.server.upstream_host, self.server.upstream_port, timeout=30
        )
        try:
            # Preserve the signed Host header verbatim so SigV4 validation succeeds upstream.
            conn.putrequest(self.command, self.path, skip_host=True, skip_accept_encoding=True)
            for name, value in self.headers.items():
                if name.lower() in ("connection", "proxy-connection", "keep-alive"):
                    continue
                conn.putheader(name, value)
            conn.putheader("Connection", "close")
            conn.endheaders(body if body else None)
            resp = conn.getresponse()
            resp_body = resp.read()
        finally:
            conn.close()

        if self.command == "GET":
            with self.server.lock:
                self.server.get_requests += 1
                if resp.status == 206:
                    self.server.range_requests += 1
                self.server.get_bytes += len(resp_body)

        self.send_response(resp.status, resp.reason)
        is_head = self.command == "HEAD"
        for name, value in resp.getheaders():
            lower = name.lower()
            if lower in ("transfer-encoding", "connection") or (
                not is_head and lower == "content-length"
            ):
                continue
            self.send_header(name, value)
        if not is_head:
            self.send_header("Content-Length", str(len(resp_body)))
        self.send_header("Connection", "close")
        self.end_headers()
        if not is_head:
            self.wfile.write(resp_body)

    do_GET = _forward
    do_PUT = _forward
    do_HEAD = _forward
    do_DELETE = _forward
    do_POST = _forward


class CountingProxy:
    """Transparent HTTP forwarder that counts GET requests, HTTP 206 range hits and bytes."""

    def __init__(self, upstream_endpoint: str):
        parsed = urlsplit(upstream_endpoint)
        if parsed.scheme != "http" or not parsed.hostname:
            raise ValueError(
                f"counting proxy requires an http:// endpoint, got {upstream_endpoint}"
            )
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _ProxyHandler)
        self._server.upstream_host = parsed.hostname
        self._server.upstream_port = parsed.port or 80
        self._server.lock = threading.Lock()
        self._server.get_requests = 0
        self._server.range_requests = 0
        self._server.get_bytes = 0
        self._thread = threading.Thread(
            target=self._server.serve_forever, args=(0.01,), daemon=True
        )

    @property
    def endpoint(self) -> str:
        return f"http://127.0.0.1:{self._server.server_address[1]}"

    def reset(self) -> tuple[int, int, int]:
        """Reset counters and return ``(get_requests, range_206_requests, get_bytes)``."""
        with self._server.lock:
            out = (
                self._server.get_requests,
                self._server.range_requests,
                self._server.get_bytes,
            )
            self._server.get_requests = 0
            self._server.range_requests = 0
            self._server.get_bytes = 0
            return out

    def __enter__(self) -> CountingProxy:
        self._thread.start()
        return self

    def __exit__(self, *args) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join()


# --------------------------------------------------------------------------- helpers


def _ts_frame(rows: int = 200, cols: int = 4, seed: int = 1, start: str = "2024-01-01"):
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=rows, freq="s", name="ts")
    return pd.DataFrame(
        rng.normal(size=(rows, cols)), index=idx, columns=[f"c{i}" for i in range(cols)]
    )


@contextmanager
def _scoped_prefix(s3: LocalS3, label: str):
    prefix = f"caps/{label}-{uuid.uuid4().hex[:10]}"
    try:
        yield prefix
    finally:
        s3.delete_prefix(prefix)


@contextmanager
def _patched_env(updates: dict[str, str | None]):
    saved = {k: os.environ.get(k) for k in updates}
    try:
        for k, v in updates.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# --------------------------------------------------------------------------- capability checks


def check_library_lifecycle(s3: LocalS3, scheme: str) -> str:
    with _scoped_prefix(s3, f"{scheme}-lifecycle") as prefix:
        ac = qdb.Arctic(s3.qdb_uri(scheme, prefix))
        assert ac.list_libraries() == []
        lib_a = ac.create_library("alpha", LibraryOptions(rows_per_segment=50, compression="zstd"))
        assert lib_a.options == LibraryOptions(rows_per_segment=50, compression="zstd")
        try:
            ac.create_library("alpha")
            raise AssertionError("expected LibraryExists")
        except LibraryExists:
            pass
        try:
            ac.get_library("missing")
            raise AssertionError("expected LibraryNotFound")
        except LibraryNotFound:
            pass
        lib_b = ac.get_library("beta", create_if_missing=True)
        assert ac.has_library("alpha") and "beta" in ac
        assert ac.list_libraries() == ["alpha", "beta"]
        lib_a.write("s", _ts_frame(60))
        lib_b.write("s", _ts_frame(20))
        before_objs, _ = s3.prefix_stats(prefix)
        assert before_objs > 0
        ac.delete_library("alpha")
        ac.delete_library("beta")
        assert ac.list_libraries() == []
        after_objs, _ = s3.prefix_stats(prefix)
        assert after_objs == 0, f"expected 0 objects after deleting libraries, found {after_objs}"
        return f"cleaned {before_objs} -> 0 objects"


def check_r2_env_config(s3: LocalS3, scheme: str) -> str:
    assert scheme == "r2"
    with _scoped_prefix(s3, "r2-env") as prefix:
        env_patch: dict[str, str | None] = dict.fromkeys(R2_ENV_KEYS, None)
        env_patch.update(s3.r2_env())
        with _patched_env(env_patch):
            allow_http = "?allow_http=true" if s3.endpoint.startswith("http://") else ""
            uri = f"r2://{s3.bucket}/{prefix}{allow_http}"
            ac = qdb.Arctic(uri)
            lib = ac.create_library("envlib")
            df = _ts_frame(50, cols=3, seed=9)
            lib.write("sym", df)
            got = lib.read("sym").data
            pd.testing.assert_frame_equal(got, df, check_freq=False)
        return "opened r2:// from R2_* env vars"


def check_crud_and_formats(s3: LocalS3, scheme: str) -> str:
    with _scoped_prefix(s3, f"{scheme}-crud") as prefix:
        ac = qdb.Arctic(s3.qdb_uri(scheme, prefix))
        lib = ac.create_library("crud", LibraryOptions(rows_per_segment=80, columns_per_segment=3))

        df = _ts_frame(200, cols=5, seed=2)
        lib.write("pd_sym", df, metadata={"source": scheme, "rev": 1})

        # pandas / pyarrow / polars read interop
        pd.testing.assert_frame_equal(lib.read("pd_sym").data, df, check_freq=False)
        tbl = lib.read("pd_sym", output_format="pyarrow").data
        assert isinstance(tbl, pa.Table) and tbl.num_rows == 200
        pl_out = lib.read("pd_sym", output_format="polars").data
        assert isinstance(pl_out, pl.DataFrame) and pl_out.height == 200

        # Slices, head/tail, description, metadata
        mid = df.index[90]
        dr_end = df.index[140]
        pd.testing.assert_frame_equal(
            lib.read("pd_sym", date_range=(mid, dr_end), columns=["c1", "c4"]).data,
            df.loc[mid:dr_end, ["c1", "c4"]],
            check_freq=False,
        )
        pd.testing.assert_frame_equal(
            lib.read("pd_sym", row_range=(40, 120)).data, df.iloc[40:120], check_freq=False
        )
        pd.testing.assert_frame_equal(lib.head("pd_sym", 15).data, df.head(15), check_freq=False)
        pd.testing.assert_frame_equal(lib.tail("pd_sym", 15).data, df.tail(15), check_freq=False)
        desc = lib.get_description("pd_sym")
        assert desc.row_count == 200 and desc.num_row_slices == 3 and desc.num_column_groups == 2
        assert lib.read_metadata("pd_sym").metadata == {"source": scheme, "rev": 1}

        # Append + mid-range update (segment windows) + write_metadata
        tail = _ts_frame(40, cols=5, seed=3, start=str(df.index[-1] + pd.Timedelta(seconds=1)))
        lib.append("pd_sym", tail)
        patch = _ts_frame(20, cols=5, seed=4, start=str(df.index[70]))
        lib.update("pd_sym", patch)
        lib.write_metadata("pd_sym", {"source": scheme, "rev": 2})

        expected = pd.concat([df, tail])
        expected.loc[patch.index] = patch
        pd.testing.assert_frame_equal(lib.read("pd_sym").data, expected, check_freq=False)
        assert lib.read_metadata("pd_sym").metadata == {"source": scheme, "rev": 2}

        # Direct Polars and pyarrow writes
        pl_in = pl.from_pandas(df.head(50).reset_index())
        lib.write("pl_sym", pl_in, index_column="ts")
        assert lib.read("pl_sym", output_format="polars").data.equals(pl_in)
        pa_in = pa.Table.from_pandas(df.head(30))
        lib.write("pa_sym", pa_in)
        assert lib.read("pa_sym", output_format="pyarrow").data.num_rows == 30
        return "pandas/Polars/Arrow + append/update/slices ok"


def check_versioning_snapshots_gc(s3: LocalS3, scheme: str) -> str:
    with _scoped_prefix(s3, f"{scheme}-versions") as prefix:
        ac = qdb.Arctic(s3.qdb_uri(scheme, prefix))
        lib = ac.create_library("ver", LibraryOptions(rows_per_segment=50))
        v0 = lib.write("a", _ts_frame(60, cols=2, seed=10))
        lib.write("b", _ts_frame(40, cols=2, seed=11))
        lib.write("a", _ts_frame(60, cols=2, seed=12))
        lib.snapshot("eod", metadata={"tag": "close"})
        lib.write("a", _ts_frame(60, cols=2, seed=13))
        lib.delete("b")

        assert [v.version for v in lib.list_versions("a")] == [2, 1, 0]
        assert lib.list_snapshots() == {"eod": {"tag": "close"}}
        assert lib.read("a", as_of=0).version == 0
        assert lib.read("a", as_of=v0.created).version == 0
        assert lib.read("a", as_of="eod").version == 1
        assert len(lib.read("b", as_of="eod").data) == 40

        peak_objs, peak_bytes = s3.prefix_stats(prefix)
        lib.delete_snapshot("eod")
        try:
            lib.read("b", as_of="eod")
            raise AssertionError("expected SnapshotNotFound")
        except SnapshotNotFound:
            pass
        lib.prune_previous_versions("a")
        assert [v.version for v in lib.list_versions("a")] == [2]
        try:
            lib.read("a", as_of=0)
            raise AssertionError("expected VersionNotFound")
        except VersionNotFound:
            pass
        after_prune_objs, after_prune_bytes = s3.prefix_stats(prefix)
        assert after_prune_objs < peak_objs and after_prune_bytes < peak_bytes, (
            f"GC did not reclaim objects: {peak_objs} ({peak_bytes}B) -> "
            f"{after_prune_objs} ({after_prune_bytes}B)"
        )
        return f"GC reclaimed {peak_objs} -> {after_prune_objs} objects"


def check_query_builder(s3: LocalS3, scheme: str) -> str:
    with _scoped_prefix(s3, f"{scheme}-query") as prefix:
        ac = qdb.Arctic(s3.qdb_uri(scheme, prefix))
        lib = ac.create_library("q", LibraryOptions(rows_per_segment=500))
        rng = np.random.default_rng(7)
        n = 1_500
        idx = pd.date_range("2024-01-01", periods=n, freq="s", name="ts")
        tickers = np.array([f"T{i:02d}" for i in range(10)], dtype=object)
        df = pd.DataFrame(
            {
                "ticker": tickers[rng.integers(0, 10, n)],
                "order_id": [f"ord-{i:06d}" for i in range(n)],
                "qty": rng.integers(1, 500, n),
                "x": rng.normal(size=n),
                "y": rng.normal(size=n),
            },
            index=idx,
        )
        lib.write("trades", df)

        # Compound filter + apply(where)
        q = QueryBuilder()
        q = q[(q["x"] > 0.0) & (q["ticker"].isin(["T01", "T05", "T09"]))]
        q = q.apply("score", where(q["y"] > 0.0, q["x"] * 2.0, q["y"]))
        got = lib.read("trades", query_builder=q).data
        want = df[(df["x"] > 0.0) & (df["ticker"].isin(["T01", "T05", "T09"]))].copy()
        want["score"] = np.where(want["y"] > 0.0, want["x"] * 2.0, want["y"])
        pd.testing.assert_frame_equal(got, want, check_freq=False, check_dtype=False)

        # regex_match + groupby
        q2 = QueryBuilder()
        q2 = q2[q2["order_id"].regex_match("7$")].groupby("ticker").agg({"qty": "sum"})
        got_gb = lib.read("trades", query_builder=q2).data.sort_index()
        want_gb = (
            df[df["order_id"].str.endswith("7")]
            .groupby("ticker", as_index=True)[["qty"]]
            .sum()
            .sort_index()
        )
        pd.testing.assert_frame_equal(got_gb, want_gb, check_dtype=False)

        # resample
        q3 = QueryBuilder().resample("1min").agg({"qty": "sum", "x": "mean"})
        got_rs = lib.read("trades", query_builder=q3).data
        want_rs = df.resample("1min").agg({"qty": "sum", "x": "mean"})
        pd.testing.assert_frame_equal(got_rs, want_rs, check_freq=False, check_dtype=False)
        return "filter/isin/regex/apply/groupby/resample ok"


def check_polars_scan(s3: LocalS3, scheme: str) -> str:
    with _scoped_prefix(s3, f"{scheme}-scan") as prefix:
        ac = qdb.Arctic(s3.qdb_uri(scheme, prefix))
        lib = ac.create_library("scan", LibraryOptions(rows_per_segment=300))
        rng = np.random.default_rng(13)
        n = 1_000
        ts = pl.datetime_range(
            datetime(2024, 1, 1),
            datetime(2024, 1, 1) + timedelta(seconds=n - 1),
            "1s",
            eager=True,
            time_unit="ns",
        )
        df = pl.DataFrame(
            {
                "ts": ts,
                "g": [f"g{i % 5}" for i in range(n)],
                "v": rng.normal(size=n),
            }
        )
        lib.write("s", df, index_column="ts")
        cutoff = datetime(2024, 1, 1) + timedelta(seconds=400)
        got = (
            lib.scan("s")
            .filter(pl.col("ts") >= cutoff, pl.col("v") > 0)
            .group_by("g")
            .agg(pl.col("v").sum().alias("sum_v"))
            .sort("g")
            .collect()
        )
        want = (
            df.lazy()
            .filter(pl.col("ts") >= cutoff, pl.col("v") > 0)
            .group_by("g")
            .agg(pl.col("v").sum().alias("sum_v"))
            .sort("g")
            .collect()
        )
        assert_polars_equal(got, want)
        head = lib.scan("s").select("ts", "g").head(10).collect()
        assert_polars_equal(head, df.select("ts", "g").head(10))
        return "lazy pushdown filter/projection/head/groupby ok"


def check_byte_range_reads(s3: LocalS3, scheme: str) -> str:
    # 25k x 15 float64 produces ~2.6 MB QDB4 segments (well above the 1 MiB range threshold).
    with _scoped_prefix(s3, f"{scheme}-range") as prefix, CountingProxy(s3.endpoint) as proxy:
        ac = qdb.Arctic(s3.qdb_uri(scheme, prefix, endpoint=proxy.endpoint))
        lib = ac.create_library("ranged", LibraryOptions(rows_per_segment=25_000))
        df = _ts_frame(50_000, cols=15, seed=21)
        lib.write("wide15", df)

        proxy.reset()
        full = lib.read("wide15").data
        _, _, full_bytes = proxy.reset()
        pd.testing.assert_frame_equal(full, df, check_freq=False)

        projected = lib.read("wide15", columns=["c1"]).data
        _, range_206, proj_bytes = proxy.reset()
        pd.testing.assert_frame_equal(projected, df[["c1"]], check_freq=False)

        assert range_206 > 0, (
            "expected HTTP 206 Partial Content range reads for 1-of-15 column read"
        )
        ratio = proj_bytes / full_bytes
        assert ratio < 0.45, (
            f"1-of-15 column read transferred {proj_bytes}/{full_bytes} bytes ({ratio:.0%})"
        )
        return (
            f"{range_206} HTTP 206 ranges: {ratio:.0%} of full read "
            f"({proj_bytes / 1e6:.2f} vs {full_bytes / 1e6:.2f} MB)"
        )


def check_read_memory_and_concurrency(s3: LocalS3, scheme: str) -> str:
    with _scoped_prefix(s3, f"{scheme}-budget") as prefix:
        # 64 KB budget is far smaller than a single 20k x 10 (~1.6 MB) segment.
        uri = s3.qdb_uri(scheme, prefix, read_memory="64KB", read_concurrency="8")
        lib = qdb.Arctic(uri).create_library("budget", LibraryOptions(rows_per_segment=20_000))
        df = _ts_frame(60_000, cols=10, seed=31)
        lib.write("big", df)
        pd.testing.assert_frame_equal(lib.read("big").data, df, check_freq=False)
        pd.testing.assert_frame_equal(
            lib.read("big", columns=["c4"]).data, df[["c4"]], check_freq=False
        )
        q = QueryBuilder()
        q = q[q["c1"] > 0.5]
        pd.testing.assert_frame_equal(
            lib.read("big", query_builder=q).data, df[df["c1"] > 0.5], check_freq=False
        )
        scanned = lib.scan("big").select("c0").collect()
        assert scanned.height == len(df)
        return "64KB read_memory + read_concurrency=8 ok"


def check_optimistic_concurrency(s3: LocalS3, scheme: str) -> str:
    with _scoped_prefix(s3, f"{scheme}-conc") as prefix:
        ac = qdb.Arctic(s3.qdb_uri(scheme, prefix))
        lib = ac.create_library("conc", LibraryOptions(rows_per_segment=50))

        # 1) Multi-threaded concurrent writes on distinct + shared symbols all succeed.
        def writer(i: int) -> None:
            for step in range(3):
                lib.write(f"s{i}", _ts_frame(10, cols=2, seed=i * 10 + step))
                lib.write("shared", _ts_frame(10, cols=2, seed=100 + i * 10 + step))

        with ThreadPoolExecutor(max_workers=6) as pool:
            for fut in [pool.submit(writer, i) for i in range(6)]:
                fut.result(timeout=60)
        assert len(lib.list_versions("shared")) == 18
        assert set(lib.list_symbols()) == {"shared", *(f"s{i}" for i in range(6))}

        # 2) Concurrent appends from the same base version exercise conditional PUT conflicts.
        # Use a plain RangeIndex frame so any late arriver after another commit is still valid.
        base = pd.DataFrame({"a": np.arange(10, dtype=np.int64)})
        lib.write("race", base)
        barrier = threading.Barrier(6)
        ok_count = 0
        conflict_count = 0
        lock = threading.Lock()

        def racer(i: int) -> None:
            nonlocal ok_count, conflict_count
            chunk = pd.DataFrame({"a": np.full(5, i, dtype=np.int64)})
            barrier.wait()
            try:
                lib.append("race", chunk)
                with lock:
                    ok_count += 1
            except ConcurrentModification:
                with lock:
                    conflict_count += 1

        with ThreadPoolExecutor(max_workers=6) as pool:
            for fut in [pool.submit(racer, i) for i in range(6)]:
                fut.result(timeout=60)
        assert ok_count >= 1
        assert ok_count + conflict_count == 6
        assert len(lib.read("race").data) == 10 + 5 * ok_count
        return f"18/18 shared writes ok; append race {ok_count} ok / {conflict_count} conflicts"


def check_s3_credentials_callback(s3: LocalS3, scheme: str) -> str:
    assert scheme == "s3"
    with _scoped_prefix(s3, "s3-creds") as prefix:
        caller_thread = threading.get_ident()
        seen_threads: set[int] = set()
        calls = 0

        def supply():
            nonlocal calls
            calls += 1
            seen_threads.add(threading.get_ident())
            return (s3.access_key, s3.secret_key, None, datetime.now(UTC) + timedelta(hours=1))

        uri = s3.qdb_uri("s3", prefix, include_credentials=False)
        ac = qdb.Arctic(uri, credentials=supply)
        lib = ac.create_library("credlib")
        df = _ts_frame(40, cols=2, seed=41)
        lib.write("sym", df)
        pd.testing.assert_frame_equal(lib.read("sym").data, df, check_freq=False)
        assert calls == 1, f"expected cached credential (1 call), got {calls}"
        assert caller_thread not in seen_threads, "credentials callback ran on caller thread"
        return "credentials callback invoked on engine thread & cached"


def check_storage_compression(s3: LocalS3, scheme: str) -> str:
    with _scoped_prefix(s3, f"{scheme}-compress") as prefix, tempfile.TemporaryDirectory() as tmp:
        rng = np.random.default_rng(11)
        n = 200_000
        idx = pd.date_range("2024-01-01", periods=n, freq="s", name="ts")
        tickers = np.array([f"SYM{i:03d}" for i in range(100)], dtype=object)
        df = pd.DataFrame(
            {
                "ticker": tickers[rng.integers(0, 100, n)],
                "side": np.array(["buy", "sell"], dtype=object)[rng.integers(0, 2, n)],
                "qty": rng.integers(1, 10, n) * 100,
                "price": np.round(100 + np.cumsum(rng.normal(size=n)) * 0.01, 2),
            },
            index=idx,
        )
        lib = qdb.Arctic(s3.qdb_uri(scheme, prefix)).create_library("comp")
        lib.write("rep", df)
        pd.testing.assert_frame_equal(lib.read("rep").data, df, check_freq=False)
        _, stored_bytes = s3.prefix_stats(prefix)

        parquet_path = Path(tmp) / "rep.parquet"
        pq.write_table(pa.Table.from_pandas(df), parquet_path, compression="snappy")
        parquet_bytes = parquet_path.stat().st_size
        assert stored_bytes < parquet_bytes, (
            f"expected QDB4 on {scheme} ({stored_bytes}B) < Parquet ({parquet_bytes}B)"
        )
        return (
            f"{stored_bytes / 1e6:.2f} MB vs {parquet_bytes / 1e6:.2f} MB Parquet "
            f"({parquet_bytes / stored_bytes:.2f}x smaller)"
        )


COMMON_CHECKS = (
    ("library_lifecycle", check_library_lifecycle),
    ("crud_and_formats", check_crud_and_formats),
    ("versioning_snapshots_gc", check_versioning_snapshots_gc),
    ("query_builder", check_query_builder),
    ("polars_scan", check_polars_scan),
    ("byte_range_reads", check_byte_range_reads),
    ("read_memory_and_concurrency", check_read_memory_and_concurrency),
    ("optimistic_concurrency", check_optimistic_concurrency),
    ("storage_compression", check_storage_compression),
)

SCHEME_CHECKS = {
    "s3": (*COMMON_CHECKS, ("s3_credentials_callback", check_s3_credentials_callback)),
    "r2": (("r2_env_config", check_r2_env_config), *COMMON_CHECKS),
}


def run_capabilities(s3: LocalS3, schemes: list[str]) -> dict:
    """Run all capability checks for ``schemes`` and return a structured result dict."""
    results: list[dict] = []
    passed = 0
    failed = 0
    for scheme in schemes:
        if scheme not in SCHEME_CHECKS:
            raise ValueError(f"unsupported scheme {scheme!r}, expected 's3' or 'r2'")
        for name, fn in SCHEME_CHECKS[scheme]:
            t0 = time.perf_counter()
            try:
                detail = fn(s3, scheme)
                elapsed = time.perf_counter() - t0
                passed += 1
                results.append(
                    {
                        "scheme": scheme,
                        "name": name,
                        "ok": True,
                        "seconds": round(elapsed, 4),
                        "detail": detail,
                    }
                )
                print(
                    f"  [PASS] {scheme}://{name} ({elapsed * 1000:.0f} ms): {detail}",
                    file=sys.stderr,
                    flush=True,
                )
            except Exception as exc:
                elapsed = time.perf_counter() - t0
                failed += 1
                results.append(
                    {
                        "scheme": scheme,
                        "name": name,
                        "ok": False,
                        "seconds": round(elapsed, 4),
                        "detail": f"{type(exc).__name__}: {exc}",
                    }
                )
                print(
                    f"  [FAIL] {scheme}://{name} ({elapsed * 1000:.0f} ms): {exc}",
                    file=sys.stderr,
                    flush=True,
                )
    return {
        "server": s3.server_kind,
        "schemes": schemes,
        "passed": passed,
        "failed": failed,
        "checks": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify QDB capabilities over S3 and R2 without cloud accounts."
    )
    parser.add_argument("--schemes", default="s3,r2", help="comma-separated schemes from s3,r2")
    parser.add_argument("--server", choices=["auto", "versitygw", "moto"], default="auto")
    parser.add_argument("--endpoint", default=None, help="Existing S3-compatible endpoint URL")
    parser.add_argument("--bucket", default=DEFAULT_BUCKET)
    parser.add_argument("--region", default=DEFAULT_REGION)
    parser.add_argument("--access-key", default=DEFAULT_ACCESS_KEY)
    parser.add_argument("--secret-key", default=DEFAULT_SECRET_KEY)
    parser.add_argument("--workdir", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None, help="Write JSON results to PATH")
    args = parser.parse_args()

    schemes = [s.strip() for s in args.schemes.split(",") if s.strip()]
    unknown = set(schemes) - set(SCHEME_CHECKS)
    if unknown:
        parser.error(f"unknown schemes: {', '.join(sorted(unknown))}")

    with local_s3(
        server=args.server,
        endpoint=args.endpoint,
        bucket=args.bucket,
        region=args.region,
        access_key=args.access_key,
        secret_key=args.secret_key,
        workdir=args.workdir,
    ) as s3:
        print(
            f"Running S3/R2 capability suite on {s3.server_kind} ({s3.endpoint}) "
            f"for {', '.join(schemes)}...",
            file=sys.stderr,
            flush=True,
        )
        report = run_capabilities(s3, schemes)

    if args.out:
        args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(
        f"S3/R2 capabilities: {report['passed']}/{report['passed'] + report['failed']} passed "
        f"(server={report['server']})"
    )
    if report["failed"] > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
