import threading

import numpy as np
import pandas as pd
import pytest

import qdb
from qdb import LibraryOptions
from qdb.exceptions import (
    LibraryExists,
    LibraryNotFound,
    QdbException,
    SnapshotExists,
    SnapshotNotFound,
    SymbolNotFound,
    VersionNotFound,
)


def frame(n=6, offset=0):
    return pd.DataFrame(
        {"x": np.arange(n) + offset}, index=pd.date_range("2024-01-01", periods=n, name="d")
    )


def test_library_lifecycle(arctic):
    assert arctic.list_libraries() == []
    lib = arctic.create_library("a", LibraryOptions(rows_per_segment=10, compression="zstd"))
    assert lib.options == LibraryOptions(rows_per_segment=10, compression="zstd")
    with pytest.raises(LibraryExists):
        arctic.create_library("a")
    with pytest.raises(LibraryNotFound):
        arctic.get_library("missing")
    created = arctic.get_library("b", create_if_missing=True)
    assert created.name == "b"
    assert "b" in arctic
    assert arctic["a"].options.rows_per_segment == 10
    assert arctic.list_libraries() == ["a", "b"]
    arctic["a"].write("sym", frame())
    arctic.delete_library("a")
    assert arctic.list_libraries() == ["b"]
    arctic.delete_library("a")
    assert not arctic.has_library("a")


def test_exception_hierarchy():
    assert issubclass(SymbolNotFound, QdbException)
    assert issubclass(QdbException, Exception)


def test_symbols_versions_and_deletion(small_lib):
    small_lib.write("a", frame())
    small_lib.write("a", frame(3))
    later = pd.date_range("2024-02-01", periods=2, name="d")
    small_lib.append("a", frame(2, offset=10).set_axis(later))
    small_lib.write("B b", frame(1))
    assert small_lib.list_symbols() == ["B b", "a"]
    assert "a" in small_lib
    versions = small_lib.list_versions("a")
    assert [v.version for v in versions] == [2, 1, 0]
    assert all(v.symbol == "a" for v in versions)
    assert versions[0].created >= versions[-1].created
    assert {(v.symbol, v.version) for v in small_lib.list_versions()} == {
        ("a", 2),
        ("a", 1),
        ("a", 0),
        ("B b", 0),
    }

    small_lib.delete("a", versions=[0])
    assert [v.version for v in small_lib.list_versions("a")] == [2, 1]
    with pytest.raises(VersionNotFound):
        small_lib.read("a", as_of=0)
    small_lib.prune_previous_versions("a")
    assert [v.version for v in small_lib.list_versions("a")] == [2]
    assert small_lib.read("a").data["x"].tolist() == [0, 1, 2, 10, 11]

    small_lib.delete("a")
    assert not small_lib.has_symbol("a")
    assert small_lib.list_symbols() == ["B b"]
    with pytest.raises(SymbolNotFound):
        small_lib.delete("a")


def test_prune_on_write(small_lib):
    small_lib.write("a", frame())
    small_lib.write("a", frame(2), prune_previous_versions=True)
    assert [v.version for v in small_lib.list_versions("a")] == [1]


def test_snapshots(small_lib):
    small_lib.write("a", frame(4))
    small_lib.write("b", frame(2))
    small_lib.snapshot("eod", metadata={"day": 1})
    with pytest.raises(SnapshotExists):
        small_lib.snapshot("eod")
    small_lib.write("a", frame(1, offset=100))
    small_lib.delete("b")

    assert small_lib.read("a", as_of="eod").data["x"].tolist() == [0, 1, 2, 3]
    assert small_lib.read("b", as_of="eod").data["x"].tolist() == [0, 1]
    assert small_lib.read("a").data["x"].tolist() == [100]
    assert small_lib.list_snapshots() == {"eod": {"day": 1}}
    assert small_lib.list_versions("a")[1].snapshots == ["eod"]

    small_lib.snapshot("pinned", versions={"a": 1})
    assert small_lib.read("a", as_of="pinned").data["x"].tolist() == [100]
    small_lib.write("c", frame(1))
    small_lib.snapshot("pin-a-0", versions={"a": 0})
    assert small_lib.read("a", as_of="pin-a-0").data["x"].tolist() == [0, 1, 2, 3]
    assert small_lib.read("c", as_of="pin-a-0").data["x"].tolist() == [0]
    small_lib.snapshot("skip", skip_symbols=["a"])
    assert set(small_lib.list_snapshots()) == {"eod", "pinned", "pin-a-0", "skip"}
    with pytest.raises(VersionNotFound):
        small_lib.read("a", as_of="skip")

    small_lib.delete_snapshot("eod")
    with pytest.raises(SnapshotNotFound):
        small_lib.read("b", as_of="eod")
    with pytest.raises(SnapshotNotFound):
        small_lib.delete_snapshot("eod")


def test_get_description(small_lib):
    df = frame(7)
    df["s"] = "text"
    df["f"] = 1.5
    small_lib.write("a", df)
    desc = small_lib.get_description("a")
    assert desc.row_count == 7
    assert desc.index_column == "d"
    assert desc.date_range == (pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-07"))
    assert [name for name, _ in desc.columns] == ["d", "x", "s", "f"]
    assert desc.num_row_slices == 3
    assert desc.num_column_groups == 2
    tz = frame(2).tz_localize("Asia/Tokyo")
    small_lib.write("tz", tz)
    assert small_lib.get_description("tz").date_range == (tz.index[0], tz.index[-1])
    plain = small_lib.write("plain", pd.DataFrame({"x": [1]}))
    assert small_lib.get_description("plain", as_of=plain.version).date_range is None


def test_threads_share_a_library(arctic):
    lib = arctic.create_library("threads")
    errors = []

    def work(i):
        try:
            for k in range(5):
                lib.write(f"s{i}", frame(3, offset=k))
                assert lib.read(f"s{i}").data["x"].tolist() == [k, k + 1, k + 2]
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert lib.list_symbols() == [f"s{i}" for i in range(6)]


def test_reopen_persists(tmp_path):
    uri = f"lmdb://{tmp_path}"
    qdb.Arctic(uri).create_library("lib").write("a", frame())
    assert qdb.Arctic(uri)["lib"].read("a").data["x"].tolist() == list(range(6))


def test_bad_uri():
    with pytest.raises(QdbException):
        qdb.Arctic("nope://x")
    with pytest.raises(QdbException):
        qdb.Arctic("not a uri")


def test_read_memory_budget_smaller_than_a_segment(tmp_path):
    # Segments of 20k rows x 10 float columns (1.6 MB) against a 64 KB budget: each read
    # fetches one segment at a time and streams one row slice per chunk, with the same result.
    lib = qdb.Arctic(f"file://{tmp_path}?read_memory=64KB").create_library(
        "lib", LibraryOptions(rows_per_segment=20_000)
    )
    rng = np.random.default_rng(0)
    df = pd.DataFrame({f"c{i}": rng.random(100_000) for i in range(10)})
    lib.write("a", df)
    pd.testing.assert_frame_equal(lib.read("a").data, df)
    pd.testing.assert_frame_equal(lib.read("a", columns=["c4"]).data, df[["c4"]])
    q = qdb.QueryBuilder()
    q = q[q["c1"] < 0.5]
    pd.testing.assert_frame_equal(
        lib.read("a", query_builder=q).data.reset_index(drop=True),
        df[df["c1"] < 0.5].reset_index(drop=True),
    )


def test_bad_read_memory(tmp_path):
    for bad in ["0", "lots"]:
        with pytest.raises(QdbException):
            qdb.Arctic(f"file://{tmp_path / 'never'}?read_memory={bad}")
    assert not (tmp_path / "never").exists()


def test_list_versions_timestamps_are_utc(small_lib):
    small_lib.write("a", frame(1))
    small_lib.write("a", frame(2))
    versions = small_lib.list_versions("a")
    assert [v.version for v in versions] == [1, 0]
    assert all(str(v.created.tz) == "UTC" for v in versions)
    assert versions[0].created >= versions[1].created
    assert small_lib.list_versions("missing") == []


R2_ENV = (
    "R2_ACCOUNT_ID",
    "CLOUDFLARE_ACCOUNT_ID",
    "R2_ACCESS_KEY_ID",
    "R2_SECRET_ACCESS_KEY",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "R2_ENDPOINT",
    "R2_JURISDICTION",
)


def test_r2_uris_explain_missing_settings(monkeypatch):
    for name in R2_ENV:
        monkeypatch.delenv(name, raising=False)
    account = "0123456789abcdef0123456789abcdef"
    with pytest.raises(QdbException, match="R2_ACCOUNT_ID"):
        qdb.Arctic("r2://bucket?access_key_id=a&secret_access_key=s")
    with pytest.raises(QdbException, match="R2_ACCESS_KEY_ID"):
        qdb.Arctic(f"r2://bucket?account_id={account}")
    with pytest.raises(QdbException, match="account id"):
        qdb.Arctic("r2://bucket?account_id=nope&access_key_id=a&secret_access_key=s")
    with pytest.raises(QdbException, match="jurisdiction"):
        qdb.Arctic(
            f"r2://bucket?account_id={account}&jurisdiction=mars&access_key_id=a&secret_access_key=s"
        )
    # Fully specified: opening does not touch the network.
    qdb.Arctic(f"r2://bucket/prefix?account_id={account}&access_key_id=a&secret_access_key=s")
    monkeypatch.setenv("R2_ACCOUNT_ID", account)
    monkeypatch.setenv("R2_ACCESS_KEY_ID", "a")
    monkeypatch.setenv("R2_SECRET_ACCESS_KEY", "s")
    qdb.Arctic("r2://bucket")
