# CLAUDE.md

QDB is a serverless, versioned, Arrow-native DataFrame database: a Rust engine with Python
bindings. Read `docs/ARCHITECTURE.md` and `docs/FORMAT.md` before changing the engine.

## Layout

| Path | What |
|---|---|
| `crates/qdb-storage` | `Storage` trait and backends (memory, LMDB, object_store: file/S3/R2/Azure/GCS), URI parsing |
| `crates/qdb-core` | Engine: versions, segments, read/write/append/update, snapshots, GC |
| `crates/qdb-python` | PyO3 bindings (`qdb._qdb`), abi3 for Python >= 3.11 |
| `python/qdb` | Public Python API and pandas/Polars/Arrow normalization |
| `tests/` | pytest suite (runs over mem, lmdb, file; s3/r2 when `QDB_TEST_S3_URI`/`QDB_TEST_R2_URI` are set) |

## Commands

```bash
source .venv/bin/activate
maturin develop --profile dev   # rebuild extension after Rust changes
pytest
cargo test                      # qdb-storage + qdb-core (qdb-python is excluded by default)
cargo clippy --workspace --all-targets -- -D warnings
cargo fmt --all
ruff check python tests && ruff format python tests
```

## Rules

- Every behaviour change comes with a test that fails without it.
- On-disk format changes must update `docs/FORMAT.md`; incompatible ones bump `FORMAT_VERSION`.
- No blocking work on async tasks: LMDB writes and decoding of large segments go through
  `spawn_blocking`. LMDB reads are the documented exception (zero-copy map lookups, run
  inline with a non-blocking `try_read` of the resize lock and a blocking-pool fallback);
  see "Threading" in `docs/ARCHITECTURE.md`.
- Python bindings release the GIL for every engine call (`run` in `crates/qdb-python/src/lib.rs`).
- Supported: Python >= 3.11, NumPy >= 2.0, pandas >= 2.2.2, pyarrow >= 16, Polars >= 1.28 (optional).
  CI tests the minimums; keep them working.
- Keep Python imports at module scope; polars is the only optional import.
- Ask before pushing to `main`.
