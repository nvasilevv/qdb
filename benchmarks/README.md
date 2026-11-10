# Benchmarks

`compare_arcticdb.py` times QDB, ArcticDB and DuckDB on identical data, each engine in its own
process; `render_comparison.py` turns its JSON output into a Markdown table.

```bash
pip install . arcticdb duckdb polars
python benchmarks/compare_arcticdb.py --verify --rounds 3 --engines qdb,arcticdb,duckdb --out results.json
python benchmarks/render_comparison.py results.json
```

Query operations are timed one at a time: filters (numeric, compound, `isin`, regex), computed
columns (arithmetic and `when/then`), group-by with each aggregation (sum, mean, min, max,
count) and resample with each aggregation (those plus first and last), i.e. ArcticDB's
`QueryBuilder` set. QDB runs them as lazy Polars queries over `Library.scan` and returns a
Polars frame; ArcticDB runs the `QueryBuilder` and DuckDB the equivalent SQL, both returning
pandas. `--verify` checks every query returns the same frame on every engine. The queries are
defined once, in `make_queries()`.

DuckDB stores each symbol as a table with the index in a `ts` column. It has no versions or
per-symbol metadata, so `read_metadata` and `list_versions` are not measured for it.

## In CI

`.github/workflows/perf-comparison.yml` runs the comparison against the latest ArcticDB and
DuckDB releases when a PR is opened or reopened, and posts the table as a PR comment (updated
in place on later runs; fork and Dependabot PRs only get the job summary). Run it on
demand from the Actions tab ("Performance comparison" → "Run workflow"): pick the branch, and
optionally a PR number, the number of rounds or an ArcticDB version. Results from shared
runners are noisy; `RESULTS.md` holds the controlled measurements.
