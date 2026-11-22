"""Ephemeral local S3-compatible server for account-free S3 and R2 testing.

Starts a local S3 server on a loopback port with no AWS or Cloudflare accounts,
creates the test bucket, builds ``s3://`` and ``r2://`` URIs for QDB (and ``s3://``
URIs for ArcticDB), and cleans up on exit.

Supports:
* ``versitygw`` (preferred for performance): single Go binary backed by a local POSIX
  directory, with keep-alive, byte-range reads, conditional PUTs and ``--region auto``.
* ``moto`` (pure-Python fallback): reuses ``ci/s3_emulator.py`` (moto + waitress).
* ``--endpoint URL``: connects to an already-running S3-compatible server (MinIO,
  RustFS, VersityGW, moto, LocalStack).

Can also wrap any test command with ``QDB_TEST_S3_URI`` and ``QDB_TEST_R2_URI`` set::

    python benchmarks/local_s3.py -- pytest -k "s3 or r2"
    python benchmarks/local_s3.py -- cargo test -p qdb-storage --test conformance s3_backend
"""

from __future__ import annotations

import argparse
import http.client
import importlib.util
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlencode, urlsplit

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BUCKET = "qdb-test"
DEFAULT_REGION = "auto"
DEFAULT_ACCESS_KEY = "test"
DEFAULT_SECRET_KEY = "test"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _clean_prefix(prefix: str) -> str:
    return prefix.strip("/")


def _read_log(log_file) -> str:
    log_file.flush()
    log_file.seek(0)
    return log_file.read().decode(errors="replace")[-4000:]


def _wait_for_port(
    port: int, proc: subprocess.Popen[bytes], log_file, timeout: float = 15.0
) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            output = _read_log(log_file)
            raise RuntimeError(f"local S3 server exited early (code {proc.returncode}):\n{output}")
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                return
        except OSError:
            time.sleep(0.05)
    raise RuntimeError(f"local S3 server did not listen on 127.0.0.1:{port} within {timeout}s")


def _ensure_moto_bucket(port: int, bucket: str, proc: subprocess.Popen[bytes], log_file) -> None:
    deadline = time.monotonic() + 20.0
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            output = _read_log(log_file)
            raise RuntimeError(f"moto S3 emulator exited early (code {proc.returncode}):\n{output}")
        conn: http.client.HTTPConnection | None = None
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2.0)
            conn.request("PUT", f"/{bucket}")
            resp = conn.getresponse()
            resp.read()
            if resp.status in (200, 409):
                return
        except OSError as exc:
            last_err = exc
            time.sleep(0.1)
        finally:
            if conn is not None:
                conn.close()
    raise RuntimeError(f"moto S3 emulator did not respond on 127.0.0.1:{port}: {last_err}")


@dataclass(frozen=True)
class LocalS3:
    """Connection settings and helpers for an S3-compatible endpoint."""

    endpoint: str
    bucket: str = DEFAULT_BUCKET
    region: str = DEFAULT_REGION
    access_key: str = DEFAULT_ACCESS_KEY
    secret_key: str = DEFAULT_SECRET_KEY
    server_kind: str = "external"
    data_dir: Path | None = None

    def qdb_uri(
        self,
        scheme: str,
        prefix: str = "",
        *,
        include_credentials: bool = True,
        **extra_params: str,
    ) -> str:
        """Build a QDB ``s3://`` or ``r2://`` URI pointing at this endpoint."""
        if scheme not in ("s3", "r2"):
            raise ValueError(f"unsupported scheme {scheme!r}, expected 's3' or 'r2'")
        clean = _clean_prefix(prefix)
        location = f"{self.bucket}/{clean}" if clean else self.bucket
        endpoint = extra_params.get("endpoint", self.endpoint)
        params: dict[str, str] = {"endpoint": endpoint}
        if endpoint.startswith("http://"):
            params["allow_http"] = "true"
        if scheme == "s3":
            params["region"] = self.region
        if include_credentials:
            params["access_key_id"] = self.access_key
            params["secret_access_key"] = self.secret_key
        params.update(extra_params)
        return f"{scheme}://{location}?{urlencode(params)}"

    def r2_env(self) -> dict[str, str]:
        """Environment variables for opening ``r2://`` without URI credentials."""
        return {
            "R2_ENDPOINT": self.endpoint,
            "R2_ACCESS_KEY_ID": self.access_key,
            "R2_SECRET_ACCESS_KEY": self.secret_key,
        }

    def arcticdb_uri(self, prefix: str = "") -> str:
        """Build an ArcticDB path-style ``s3://`` (or ``s3s://``) URI for this endpoint."""
        parsed = urlsplit(self.endpoint)
        if not parsed.hostname:
            raise ValueError(f"endpoint has no hostname: {self.endpoint!r}")
        scheme = "s3s" if parsed.scheme == "https" else "s3"
        port = parsed.port or (443 if scheme == "s3s" else 80)
        params: dict[str, str] = {
            "port": str(port),
            "use_virtual_addressing": "false",
            "access": self.access_key,
            "secret": self.secret_key,
            "region": self.region,
        }
        clean = _clean_prefix(prefix)
        if clean:
            params["path_prefix"] = clean
        # ArcticDB's C++ URI parser does not percent-decode path_prefix, so keep '/' literal.
        return f"{scheme}://{parsed.hostname}:{self.bucket}?{urlencode(params, safe='/')}"

    def _posix_prefix_path(self, prefix: str) -> Path:
        assert self.data_dir is not None
        bucket_root = (self.data_dir / self.bucket).resolve()
        clean = _clean_prefix(prefix)
        target = (bucket_root / clean).resolve() if clean else bucket_root
        if not target.is_relative_to(bucket_root):
            raise ValueError(f"prefix escapes bucket root: {prefix!r}")
        return target

    def _boto3_client(self):
        try:
            import boto3
        except ImportError as exc:
            raise RuntimeError(
                "boto3 is required to inspect or clean prefixes on non-POSIX S3 endpoints"
            ) from exc
        return boto3.client(
            "s3",
            endpoint_url=self.endpoint,
            region_name=self.region,
            aws_access_key_id=self.access_key,
            aws_secret_access_key=self.secret_key,
        )

    def prefix_stats(self, prefix: str) -> tuple[int, int]:
        """Return ``(object_count, total_payload_bytes)`` stored under ``prefix``."""
        if self.data_dir is not None:
            target = self._posix_prefix_path(prefix)
            if not target.exists():
                return (0, 0)
            if target.is_file():
                return (1, target.stat().st_size)
            count = 0
            total = 0
            for path in target.rglob("*"):
                if path.is_file() and ".sgwtmp" not in path.parts:
                    count += 1
                    total += path.stat().st_size
            return (count, total)

        client = self._boto3_client()
        clean = _clean_prefix(prefix)
        list_prefix = f"{clean}/" if clean else ""
        count = 0
        total = 0
        paginator = client.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=self.bucket, Prefix=list_prefix):
            for obj in page.get("Contents", ()):
                count += 1
                total += int(obj["Size"])
        return (count, total)

    def delete_prefix(self, prefix: str) -> None:
        """Delete all objects stored under ``prefix``."""
        clean = _clean_prefix(prefix)
        if not clean:
            raise ValueError("refusing to delete an empty prefix")
        if self.data_dir is not None:
            target = self._posix_prefix_path(clean)
            if target.is_dir():
                shutil.rmtree(target, ignore_errors=True)
            elif target.exists():
                target.unlink(missing_ok=True)
            # Prune now-empty intermediate prefix directories up to the bucket root.
            bucket_root = (self.data_dir / self.bucket).resolve()
            parent = target.parent
            while parent != bucket_root and parent.is_relative_to(bucket_root):
                try:
                    parent.rmdir()
                except OSError:
                    break
                parent = parent.parent
            return

        client = self._boto3_client()
        paginator = client.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=self.bucket, Prefix=f"{clean}/"):
            keys = [{"Key": obj["Key"]} for obj in page.get("Contents", ())]
            for i in range(0, len(keys), 1000):
                client.delete_objects(Bucket=self.bucket, Delete={"Objects": keys[i : i + 1000]})


def resolve_versitygw(explicit: str | None = None) -> str | None:
    """Locate the ``versitygw`` binary from an explicit path, ``$VERSITYGW_BIN`` or ``PATH``."""
    candidate = explicit or os.environ.get("VERSITYGW_BIN")
    if candidate:
        return candidate if Path(candidate).is_file() else shutil.which(candidate)
    return shutil.which("versitygw")


def _moto_available() -> bool:
    return (
        importlib.util.find_spec("moto") is not None
        and importlib.util.find_spec("waitress") is not None
    )


def _terminate(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)


@contextmanager
def local_s3(
    *,
    server: str = "auto",
    endpoint: str | None = None,
    bucket: str = DEFAULT_BUCKET,
    region: str = DEFAULT_REGION,
    access_key: str = DEFAULT_ACCESS_KEY,
    secret_key: str = DEFAULT_SECRET_KEY,
    workdir: Path | None = None,
    versitygw_bin: str | None = None,
) -> Iterator[LocalS3]:
    """Start an ephemeral local S3-compatible server (or wrap an external ``endpoint``)."""
    if endpoint:
        s3 = LocalS3(
            endpoint=endpoint.rstrip("/"),
            bucket=bucket,
            region=region,
            access_key=access_key,
            secret_key=secret_key,
            server_kind="external",
        )
        yield s3
        return

    if server not in ("auto", "versitygw", "moto"):
        raise ValueError(f"unknown S3 server {server!r}, expected 'auto', 'versitygw' or 'moto'")

    vgw = resolve_versitygw(versitygw_bin)
    chosen = server
    if chosen == "auto":
        if vgw:
            chosen = "versitygw"
        elif _moto_available():
            chosen = "moto"
        else:
            raise RuntimeError(
                "No local S3 server available. Install versitygw "
                "(https://github.com/versity/versitygw/releases) or "
                '`pip install "moto[server]" boto3 waitress`, or pass --endpoint URL.'
            )

    port = _free_port()
    if chosen == "versitygw":
        if not vgw:
            raise RuntimeError(
                "versitygw binary not found on PATH or $VERSITYGW_BIN. "
                "Install it from https://github.com/versity/versitygw/releases "
                "or use --server moto."
            )
        data_dir = Path(tempfile.mkdtemp(prefix="qdb-vgw-", dir=workdir))
        (data_dir / bucket).mkdir(parents=True, exist_ok=True)
        env = {
            **os.environ,
            "ROOT_ACCESS_KEY": access_key,
            "ROOT_SECRET_KEY": secret_key,
        }
        with tempfile.TemporaryFile() as log_file:
            proc = subprocess.Popen(
                [
                    vgw,
                    "--port",
                    f"127.0.0.1:{port}",
                    "--region",
                    region,
                    "--keep-alive",
                    "--quiet",
                    "posix",
                    str(data_dir),
                ],
                env=env,
                stdout=log_file,
                stderr=subprocess.STDOUT,
            )
            try:
                _wait_for_port(port, proc, log_file)
                yield LocalS3(
                    endpoint=f"http://127.0.0.1:{port}",
                    bucket=bucket,
                    region=region,
                    access_key=access_key,
                    secret_key=secret_key,
                    server_kind="versitygw",
                    data_dir=data_dir,
                )
            finally:
                _terminate(proc)
                shutil.rmtree(data_dir, ignore_errors=True)
        return

    if not _moto_available():
        raise RuntimeError('moto S3 emulator requires `pip install "moto[server]" boto3 waitress`.')
    emulator = REPO_ROOT / "ci" / "s3_emulator.py"
    with tempfile.TemporaryFile() as log_file:
        proc = subprocess.Popen(
            [sys.executable, str(emulator), str(port)],
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )
        try:
            _ensure_moto_bucket(port, bucket, proc, log_file)
            yield LocalS3(
                endpoint=f"http://127.0.0.1:{port}",
                bucket=bucket,
                region=region,
                access_key=access_key,
                secret_key=secret_key,
                server_kind="moto",
            )
        finally:
            _terminate(proc)


def main() -> None:
    """Start a local S3 server, set ``QDB_TEST_S3_URI`` / ``QDB_TEST_R2_URI``, and run a command."""
    parser = argparse.ArgumentParser(
        description="Run a command with an ephemeral local S3/R2 server (no cloud accounts)."
    )
    parser.add_argument("--server", choices=["auto", "versitygw", "moto"], default="auto")
    parser.add_argument("--endpoint", default=None, help="Use an existing S3-compatible endpoint")
    parser.add_argument("--bucket", default=DEFAULT_BUCKET)
    parser.add_argument("--region", default=DEFAULT_REGION)
    parser.add_argument("--access-key", default=DEFAULT_ACCESS_KEY)
    parser.add_argument("--secret-key", default=DEFAULT_SECRET_KEY)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    cmd = args.command
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        parser.error("provide a command after '--', e.g. -- pytest -k 's3 or r2'")

    with local_s3(
        server=args.server,
        endpoint=args.endpoint,
        bucket=args.bucket,
        region=args.region,
        access_key=args.access_key,
        secret_key=args.secret_key,
    ) as s3:
        env = {
            **os.environ,
            "QDB_TEST_S3_URI": s3.qdb_uri("s3", "local-s3"),
            "QDB_TEST_R2_URI": s3.qdb_uri("r2", "local-r2"),
        }
        if s3.data_dir is not None:
            env["QDB_TEST_S3_DATA_DIR"] = str(s3.data_dir)
        else:
            env.pop("QDB_TEST_S3_DATA_DIR", None)
        print(
            f"[local_s3] started {s3.server_kind} at {s3.endpoint} (bucket={s3.bucket})",
            file=sys.stderr,
            flush=True,
        )
        raise SystemExit(subprocess.run(cmd, env=env).returncode)


if __name__ == "__main__":
    main()
