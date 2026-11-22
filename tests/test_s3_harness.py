"""Tests for the account-free local S3/R2 harness, capability suite and report renderer."""

from __future__ import annotations

import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from urllib.parse import parse_qs, urlsplit

import pytest

BENCHMARKS = Path(__file__).resolve().parent.parent / "benchmarks"
if str(BENCHMARKS) not in sys.path:
    sys.path.insert(0, str(BENCHMARKS))

import compare_arcticdb  # noqa: E402
import local_s3  # noqa: E402
import render_comparison  # noqa: E402
import s3_capabilities  # noqa: E402


def test_local_s3_uri_builders_and_posix_stats(tmp_path):
    (tmp_path / "bucket" / "p1" / "sub").mkdir(parents=True)
    (tmp_path / "bucket" / "p1" / "a.bin").write_bytes(b"12345")
    (tmp_path / "bucket" / "p1" / "sub" / "b.bin").write_bytes(b"6789012")

    s3 = local_s3.LocalS3(
        endpoint="http://127.0.0.1:9000",
        bucket="bucket",
        region="auto",
        access_key="ak",
        secret_key="sk",
        server_kind="versitygw",
        data_dir=tmp_path,
    )

    s3_uri = s3.qdb_uri("s3", "/p1/", read_memory="64KB")
    parsed = urlsplit(s3_uri)
    q = parse_qs(parsed.query)
    assert parsed.scheme == "s3"
    assert parsed.netloc == "bucket"
    assert parsed.path == "/p1"
    assert q["endpoint"] == ["http://127.0.0.1:9000"]
    assert q["allow_http"] == ["true"]
    assert q["region"] == ["auto"]
    assert q["access_key_id"] == ["ak"]
    assert q["secret_access_key"] == ["sk"]
    assert q["read_memory"] == ["64KB"]

    r2_uri = s3.qdb_uri("r2", "p1", include_credentials=False)
    r2_q = parse_qs(urlsplit(r2_uri).query)
    assert urlsplit(r2_uri).scheme == "r2"
    assert "region" not in r2_q
    assert "access_key_id" not in r2_q
    assert r2_q["allow_http"] == ["true"]

    assert s3.r2_env() == {
        "R2_ENDPOINT": "http://127.0.0.1:9000",
        "R2_ACCESS_KEY_ID": "ak",
        "R2_SECRET_ACCESS_KEY": "sk",
    }

    adb_uri = s3.arcticdb_uri("/p1/sub/")
    adb_parsed = urlsplit(adb_uri)
    adb_q = parse_qs(adb_parsed.query)
    assert adb_parsed.scheme == "s3"
    assert adb_parsed.netloc == "127.0.0.1:bucket"
    assert adb_q["port"] == ["9000"]
    assert adb_q["use_virtual_addressing"] == ["false"]
    assert adb_q["path_prefix"] == ["p1/sub"]
    assert "path_prefix=p1/sub" in adb_uri  # '/' must stay literal for ArcticDB's URI parser
    assert adb_q["region"] == ["auto"]

    https_s3 = local_s3.LocalS3(endpoint="https://s3.example.test", bucket="b")
    assert https_s3.arcticdb_uri().startswith("s3s://s3.example.test:b?")
    assert "allow_http" not in https_s3.qdb_uri("s3")

    with pytest.raises(ValueError, match="unsupported scheme"):
        s3.qdb_uri("gcs")

    assert s3.prefix_stats("p1") == (2, 12)
    s3.delete_prefix("p1")
    assert s3.prefix_stats("p1") == (0, 0)


def test_counting_proxy_preserves_host_and_counts_206():
    seen_hosts: list[str | None] = []

    class Upstream(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def do_HEAD(self):
            seen_hosts.append(self.headers.get("Host"))
            self.send_response(200)
            self.send_header("Content-Length", "12345")
            self.end_headers()

        def do_GET(self):
            seen_hosts.append(self.headers.get("Host"))
            if self.headers.get("Range"):
                body = b"part"
                self.send_response(206)
            else:
                body = b"full-payload"
                self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
    t = Thread(target=upstream.serve_forever, args=(0.01,), daemon=True)
    t.start()
    try:
        upstream_url = f"http://127.0.0.1:{upstream.server_address[1]}"
        with s3_capabilities.CountingProxy(upstream_url) as proxy:
            import http.client

            p = urlsplit(proxy.endpoint)
            conn = http.client.HTTPConnection(p.hostname, p.port)
            conn.request("GET", "/obj")
            assert conn.getresponse().read() == b"full-payload"
            conn.close()

            conn = http.client.HTTPConnection(p.hostname, p.port)
            conn.request("GET", "/obj", headers={"Range": "bytes=0-3"})
            resp = conn.getresponse()
            assert resp.status == 206
            assert resp.read() == b"part"
            conn.close()

            conn = http.client.HTTPConnection(p.hostname, p.port)
            conn.request("HEAD", "/obj")
            head_resp = conn.getresponse()
            assert head_resp.status == 200
            assert head_resp.getheader("Content-Length") == "12345"
            head_resp.read()
            conn.close()

            gets, ranges, nbytes = proxy.reset()
            assert (gets, ranges, nbytes) == (2, 1, len(b"full-payload") + len(b"part"))
            assert seen_hosts == [f"127.0.0.1:{p.port}"] * 3
    finally:
        upstream.shutdown()
        upstream.server_close()
        t.join()


def test_render_comparison_with_s3_capabilities_and_results():
    base_env = {
        "python": "3.12.0",
        "platform": "Linux",
        "cpu": "EPYC",
        "cpus": 4,
        "qdb": "0.1.0",
        "arcticdb": "6.28.3",
        "duckdb": "2.0.1",
        "pandas": "2.3.3",
        "pyarrow": "26.0.1",
        "polars": "2.1.0",
        "numpy": "2.5.4",
    }
    local_data = {
        "environment": base_env,
        "engines": ["qdb", "arcticdb", "duckdb"],
        "source": {"revision": "abcdef1234567890"},
        "verified": True,
        "rounds": {"qdb": [{}], "arcticdb": [{}], "duckdb": [{}]},
        "summary": {
            "qdb": {"read": 0.010},
            "arcticdb": {"read": 0.020},
            "duckdb": {"read": 0.030},
        },
        "storage": {
            "qdb": {"numeric 5Mx10": 350.0},
            "arcticdb": {"numeric 5Mx10": 430.0},
            "duckdb": {"numeric 5Mx10": 370.0},
            "parquet": {"numeric 5Mx10": 445.0},
        },
    }
    caps = {
        "server": "versitygw",
        "schemes": ["s3", "r2"],
        "passed": 2,
        "failed": 0,
        "checks": [
            {
                "scheme": "s3",
                "name": "byte_range_reads",
                "ok": True,
                "seconds": 0.12,
                "detail": "4 HTTP 206 ranges: 22% of full read",
            },
            {
                "scheme": "r2",
                "name": "byte_range_reads",
                "ok": True,
                "seconds": 0.11,
                "detail": "4 HTTP 206 ranges: 22% of full read",
            },
        ],
    }
    s3_data = {
        "environment": base_env,
        "engines": ["qdb-s3", "qdb-r2", "arcticdb-s3"],
        "storage_backend": "s3",
        "s3_server": "versitygw",
        "source": {"revision": "abcdef1234567890"},
        "verified": True,
        "rounds": {"qdb-s3": [{}], "qdb-r2": [{}], "arcticdb-s3": [{}]},
        "summary": {
            "qdb-s3": {"read": 0.100},
            "qdb-r2": {"read": 0.102},
            "arcticdb-s3": {"read": 0.150},
        },
        "storage": {
            "qdb-s3": {"numeric 5Mx10": 348.0},
            "qdb-r2": {"numeric 5Mx10": 348.0},
            "arcticdb-s3": {"numeric 5Mx10": 433.0},
            "parquet": {"numeric 5Mx10": 446.0},
        },
    }

    combined = render_comparison.render(
        local_data,
        "https://example.test/run/1",
        s3_capabilities=caps,
        s3_results=s3_data,
    )
    assert "## S3 / R2 capabilities (local emulator)" in combined
    assert "**2/2 checks passed** against local `versitygw`" in combined
    assert (
        "## S3 / R2 performance: QDB (S3) 0.1.0 vs QDB (R2) 0.1.0 vs ArcticDB (S3) 6.28.3"
        in combined
    )
    assert "### Object storage size (S3 / R2)" in combined
    assert "ArcticDB (S3) ÷ QDB (S3)" in combined

    standalone_s3 = render_comparison.render(s3_data, None)
    assert (
        "## Performance comparison: QDB (S3) vs QDB (R2) 0.1.0 vs ArcticDB (S3) 6.28.3"
        in standalone_s3
    )
    assert "### Object storage size (S3 / R2)" in standalone_s3


def test_compare_arcticdb_s3_helpers(tmp_path):
    assert compare_arcticdb.base_engine("qdb-r2") == "qdb"
    assert compare_arcticdb.base_engine("arcticdb-s3") == "arcticdb"
    assert compare_arcticdb.is_s3_engine("qdb-s3")
    assert not compare_arcticdb.is_s3_engine("qdb")

    assert compare_arcticdb._verify_baseline(["qdb", "arcticdb"]) == "qdb"
    assert compare_arcticdb._verify_baseline(["qdb-s3", "qdb-r2", "arcticdb-s3"]) == "qdb-s3"
    assert compare_arcticdb._verify_baseline(["qdb-r2"]) == "qdb-r2"
    assert compare_arcticdb._verify_baseline(["arcticdb-s3"]) == "qdb-s3"

    s3 = local_s3.LocalS3(
        endpoint="http://127.0.0.1:9000",
        bucket="qdb-test",
        region="auto",
        access_key="ak",
        secret_key="sk",
        server_kind="versitygw",
        data_dir=tmp_path,
    )
    child_args = compare_arcticdb._s3_child_args(s3)
    assert "--s3-endpoint" in child_args and "http://127.0.0.1:9000" in child_args
    assert "--s3-data-dir" in child_args and str(tmp_path) in child_args
    assert compare_arcticdb._s3_child_args(None) == []


def test_s3_capabilities_suite_runs_against_configured_emulator():
    """Run s3_capabilities end-to-end when QDB_TEST_S3_URI is set (CI's s3 job or local_s3.py)."""
    raw = os.environ.get("QDB_TEST_S3_URI")
    if not raw:
        pytest.skip("QDB_TEST_S3_URI not set")
    parsed = urlsplit(raw)
    params = parse_qs(parsed.query)
    endpoint = params.get("endpoint", [None])[0]
    if not endpoint:
        pytest.skip("QDB_TEST_S3_URI has no custom endpoint")
    raw_data_dir = os.environ.get("QDB_TEST_S3_DATA_DIR")
    data_dir = Path(raw_data_dir) if raw_data_dir else None
    if data_dir is None:
        pytest.importorskip("boto3")
    s3 = local_s3.LocalS3(
        endpoint=endpoint.rstrip("/"),
        bucket=parsed.netloc,
        region=params.get("region", ["us-east-1"])[0],
        access_key=params.get("access_key_id", ["test"])[0],
        secret_key=params.get("secret_access_key", ["test"])[0],
        server_kind="versitygw" if data_dir is not None else "external",
        data_dir=data_dir,
    )
    schemes = ["s3", "r2"] if os.environ.get("QDB_TEST_R2_URI") else ["s3"]
    report = s3_capabilities.run_capabilities(s3, schemes)
    assert report["failed"] == 0, report
    assert report["passed"] >= 10
