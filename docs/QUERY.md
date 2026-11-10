# Query engine

Filters, projections and aggregations run in the engine, next to the data: the ArcticDB
`QueryBuilder` surface for one symbol, written directly on Arrow kernels inside `qdb-core`.

```python
from qdb import QueryBuilder, where

q = QueryBuilder()
q = q[(q["price"] > 100) & q["ticker"].isin(["AAPL", "MSFT"])]
q = q.resample("5min").agg({"volume": "sum", "close": ("price", "last")})
lib.read("trades", query_builder=q).data
```

## Surface (ArcticDB parity, single symbol)

| ArcticDB | QDB |
|---|---|
| `q[expr]` filters: `== != < <= > >=`, `& \| ^ ~`, `isin`/`isnotin`, `isnull`/`notnull` (`isna`/`notna`), `regex_match` | yes |
| arithmetic `+ - * / **`, unary `-`, `abs`, `where(cond, a, b)` | yes |
| `apply(name, expr)` | yes (replaces an existing column, cannot overwrite the index) |
| `groupby(col).agg(...)`: sum, mean, min, max, count, first, last | yes; output sorted by key |
| `resample(rule, closed, label, offset, origin).agg(...)` | yes; fixed frequencies, empty buckets dropped |
| `head`, `tail`, `row_range`, `date_range`, `then`, `prepend` | yes |
| `concat` (multi-symbol), `optimise_for_*` hints | no (needs the batch APIs) |

Semantics follow pandas/ArcticDB: NaN and missing values never compare true (`!=` is true
for them); aggregations skip them; integer arithmetic stays integer except `/`; string
columns support count/first/last only; sum is not defined on timestamps.

Resampling a timezone-aware index matches pandas: buckets are anchored in local time
(`origin="epoch"` is local midnight on 1970-01-01, `start_day`/`end_day` are local
midnights) and labelled in the index's zone. `D` rules, which pandas bins by local calendar
day (following DST), are only supported in UTC; use `24h` for fixed-length days elsewhere.

Python: `qdb.QueryBuilder`, `qdb.where`, `lib.read(symbol, query_builder=q)`. Beyond this
surface, `lib.scan(symbol)` hands the same streaming read to Polars as a `LazyFrame` (see
"Lazy queries" in `docs/ARCHITECTURE.md`). `read`'s own
`date_range`/`row_range` apply first, as in ArcticDB.

## Design

- `crates/qdb-core/src/query/`: `expr.rs` (wire format, coercion, evaluation), `agg.rs`
  (group-by/resample accumulators), `mod.rs` (plan, pushdown, execution). ~2,200 lines of
  Rust without tests; `python/qdb/query.py` is the builder.
- Dependencies added: `arrow-arith` and `regex`; `ahash` is now direct (it, `arrow-ord`,
  `arrow-select` and `arrow-cast` were already in the tree).
- Pushdown: a leading `row_range`/`head`/`tail` and leading `date_range`s become the read's
  row/date window; index comparisons inside leading filters narrow the date window too.
- Column pruning: only referenced columns are read (all, if the query keeps every column).
- Streaming: row slices are fetched 32 at a time while the previous chunk is processed.
  Filters/`apply` run per slice in parallel on the blocking pool; a following group-by or
  resample aggregates each chunk (one partial per core, merged in row order), so only
  groups are held. `head(n)` after a filter stops fetching once it has `n` rows.
- Values aggregate in three widths (i64/u64/f64) and min/max/first/last are cast back, which
  keeps the generic code (and binary) small.
- Wire format: the Python builder sends the clauses as JSON (documented in
  `crates/qdb-core/src/query/mod.rs` and `expr.rs`), so other front ends can use the engine.
- Tests: pandas comparisons for every filter, aggregation and resample option across the
  mem/LMDB/file backends (`tests/test_query.py`), segment-fetch counts for pruning and early
  stop (`crates/qdb-core/tests/query.rs`), unit tests for coercion and bucket edges.
  `benchmarks/compare_arcticdb.py` times every operation against ArcticDB and DuckDB.

## Why not DataFusion

Embedding DataFusion was prototyped first. It covers far more (SQL, joins, window functions)
but costs most of what QDB is trying to stay small on:

Linux x86_64, 4 cores, `maturin build --release` (thin LTO, codegen-units 4), clean target
directory; rows marked CI ran on GitHub's (slower) runners. The DataFusion prototype also
needed DataFusion's development branch: its releases trailed QDB's arrow version.

| Build | Wheel | `.so` | `.so` stripped | Clean build | Peak rustc |
|---|---|---|---|---|---|
| main (no query engine) | 9.5 MB | 31.3 MB | 25.0 MB | 2 m 32 s | 0.7 GB (CI) |
| **QDB query engine** | **10.9 MB** | **36.3 MB** | **28.9 MB** | **2 m 41 s** | **0.8 GB** |
| DataFusion, no SQL | 29.5 MB | 111.7 MB | 80.3 MB | 10 m 46 s | 1.5 GB |
| DataFusion fat LTO + opt-s (CI) | 21.0 MB | 65.5 MB | 53.0 MB | 13 m 53 s | 4.8 GB |

Query speed, 10M rows (LMDB, 100k-row slices), best of 5, Arrow output:

| Query | QDB query engine | DataFusion prototype | read all + pyarrow |
|---|---|---|---|
| filter `(a > 0) & (b < 0.5)` (25% kept), all columns | 143 ms | 252 ms | 166–221 ms |
| group-by 4 string keys: `sum(a)`, `mean(b)` | 152 ms | 120 ms (SQL) | 228–258 ms |

The prototype's scan read every selected slice before executing, which is why its filter
trails; its group-by uses vectorised hashing. QDB's group-by relies on `&str` key lookups
(no per-row allocation), `ahash`, and one partial aggregate per core merged in row order.

## Limitations

- Group keys: integers, booleans, timestamps and strings; float keys are rejected.
- Filtered results of a RangeIndex symbol get a fresh RangeIndex.
- No per-segment column statistics yet (see the roadmap), so only index filters prune.
- One symbol per query; `concat` across symbols waits for the batch APIs.
