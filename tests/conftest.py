import os
import uuid

import pytest

import qdb
from qdb import LibraryOptions


def _uri(kind: str, tmp_path) -> str:
    if kind == "mem":
        return "mem://"
    if kind == "lmdb":
        # Small initial map: LMDB pre-allocates it on Windows; it grows automatically.
        return f"lmdb://{tmp_path / 'lmdb'}?map_size=16MB"
    if kind == "file":
        return f"file://{tmp_path / 'files'}"
    if kind in ("s3", "r2"):
        base = os.environ[f"QDB_TEST_{kind.upper()}_URI"]
        location, _, query = base.partition("?")
        return f"{location.rstrip('/')}/{uuid.uuid4().hex}" + (f"?{query}" if query else "")
    raise ValueError(kind)


BACKENDS = ["mem", "lmdb", "file"]
if os.environ.get("QDB_TEST_S3_URI"):
    BACKENDS.append("s3")
if os.environ.get("QDB_TEST_R2_URI"):
    BACKENDS.append("r2")


@pytest.fixture(params=BACKENDS)
def arctic(request, tmp_path):
    return qdb.Arctic(_uri(request.param, tmp_path))


@pytest.fixture
def lib(arctic):
    return arctic.create_library("test")


@pytest.fixture
def small_lib(arctic):
    """Tiny segments so every test crosses row-slice and column-group boundaries."""
    return arctic.create_library(
        "small", LibraryOptions(rows_per_segment=3, columns_per_segment=2, compression="zstd")
    )


@pytest.fixture
def mem_lib():
    return qdb.Arctic("mem://").create_library(
        "mem", LibraryOptions(rows_per_segment=4, columns_per_segment=2)
    )
