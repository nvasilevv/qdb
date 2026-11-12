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

## In CI

`.github/workflows/perf-comparison.yml` runs the comparison against the latest ArcticDB and
DuckDB releases when a PR is opened or reopened, and posts the table as a PR comment (updated
in place on later runs; fork and Dependabot PRs only get the job summary). Run it on
demand from the Actions tab ("Performance comparison" → "Run workflow"): pick the branch, and
optionally a PR number, the number of rounds or an ArcticDB version. Results from shared
runners are noisy; `RESULTS.md` holds the controlled measurements.
