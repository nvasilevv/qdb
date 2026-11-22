# Benchmarks

`compare_arcticdb.py` times QDB, ArcticDB and DuckDB on identical data, each engine in its own
process; `render_comparison.py` turns its JSON output into a Markdown table.

```bash
pip install . arcticdb duckdb polars
python benchmarks/compare_arcticdb.py --verify --rounds 3 --engines qdb,arcticdb,duckdb --out results.json
python benchmarks/render_comparison.py results.json
```

Query operations are timed one at a time: filters (numeric, compound, `isin`, `regex_match`),
`apply` (arithmetic and `where`), group-by with each aggregation (sum, mean, min, max, count)
and resample with each aggregation (those plus first and last). QDB and ArcticDB run the same
`QueryBuilder`; DuckDB runs the equivalent SQL (`time_bucket` for resample). `--verify` checks
every query returns the same frame on every engine (group-by output sorted first, since
ArcticDB does not order it). The queries are defined once, in `make_queries()`.

Storage is measured once per run, in its own process: every dataset in `STORAGE_DATASETS`
(numeric 5Mx10, strings 1M, wide 10kx2000, and a 1M-row frame of low-cardinality, constant and
mostly missing columns) is written alone into a fresh library of each engine, and as a Parquet
file (`DataFrame.to_parquet`, pyarrow defaults) for reference. The reported size is the disk
space actually allocated (blocks, after a DuckDB checkpoint), shown in the report's "Storage on
disk" table.

DuckDB stores each symbol as a table with the index in a `ts` column. It has no versions or
per-symbol metadata, so `read_metadata` and `list_versions` are not measured for it.

## Local S3 / R2 testing (no AWS or Cloudflare accounts)

`local_s3.py` starts an ephemeral local S3-compatible server on loopback (`versitygw` when
installed, else the `moto` emulator in `ci/s3_emulator.py`, or an existing `--endpoint` such as
MinIO or RustFS), using `--region auto` so both `s3://` and `r2://` work with no cloud accounts.

```bash
# Verify QDB's capabilities over both s3:// and r2:// (lifecycle, R2 env config, CRUD,
# versioning/snapshots/GC, QueryBuilder, Polars scan, HTTP 206 byte-range reads, read_memory
# budget, optimistic concurrency, S3 credentials callback, QDB4 compression):
python benchmarks/s3_capabilities.py --schemes s3,r2 --out s3_capabilities.json

# Benchmark QDB (s3:// and r2://) vs ArcticDB (s3://) on the same suite and datasets:
python benchmarks/compare_arcticdb.py --verify --rounds 3 \
  --engines qdb-s3,qdb-r2,arcticdb-s3 --out s3_results.json
python benchmarks/render_comparison.py s3_results.json

# Run QDB's Rust conformance or Python pytest S3/R2 suites without manual emulator setup:
python benchmarks/local_s3.py -- pytest -k "s3 or r2"
python benchmarks/local_s3.py -- cargo test -p qdb-storage --test conformance -- s3_backend r2_backend
```

For full-scale S3/R2 benchmarks, install [`versitygw`](https://github.com/versity/versitygw/releases)
(Apache 2.0 single binary, POSIX backend); `moto` works for the capability suite and unit tests
without external binaries.

## In CI

`.github/workflows/perf-comparison.yml` runs both the local (LMDB / DuckDB) comparison and the
local `versitygw` S3/R2 capability suite + `qdb-s3` / `qdb-r2` / `arcticdb-s3` benchmark when a
PR is opened or reopened, and posts the combined report as a PR comment (updated in place on
later runs; fork and Dependabot PRs only get the job summary). Run it on demand from the Actions
tab ("Performance comparison" → "Run workflow"): pick the branch, and optionally a PR number, the
number of rounds or an ArcticDB version. Results from shared runners are noisy; `RESULTS.md`
holds the controlled measurements.
