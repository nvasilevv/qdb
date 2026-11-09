# Query engine spike: lean, hand-written

Branch `spike/lean-query`. The alternative to the DataFusion spike (`spike/datafusion`,
`docs/QUERY_ENGINE_SPIKE.md` there): the minimum ArcticDB `QueryBuilder` surface, written
directly on Arrow kernels inside `qdb-core`.

## Surface (ArcticDB parity, single symbol)

| ArcticDB | Here |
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

Python: `qdb.QueryBuilder`, `qdb.where`, `lib.read(symbol, query_builder=q)`. `read`'s own
`date_range`/`row_range` apply first, as in ArcticDB.

## Design

- `crates/qdb-core/src/query/`: `expr.rs` (wire format, coercion, evaluation), `agg.rs`
  (group-by/resample accumulators), `mod.rs` (plan, pushdown, execution). ~2,200 lines of
  Rust without tests; 380 lines of Python.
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
- Tests: pandas comparisons for every filter, aggregation and resample option across the
  mem/LMDB/file backends (`tests/test_query.py`), segment-fetch counts for pruning and early
  stop (`crates/qdb-core/tests/query.rs`), unit tests for coercion and bucket edges.

## Measurements

Linux x86_64, 4 cores, `maturin build --release` (thin LTO, codegen-units 4), clean target
directory. DataFusion rows are from the `spike/datafusion` branch, measured the same way;
rows marked CI ran on GitHub's (slower) runners via `.github/workflows/binary-size.yml`.

| Build | Wheel | `.so` | `.so` stripped | Clean build | Peak rustc |
|---|---|---|---|---|---|
| main (no query engine) | 9.5 MB | 31.3 MB | 25.0 MB | 2 m 32 s | 0.7 GB (CI) |
| **lean** | **10.9 MB** | **36.3 MB** | **28.9 MB** | **2 m 41 s** | **0.8 GB** |
| DataFusion, no SQL | 29.5 MB | 111.7 MB | 80.3 MB | 10 m 46 s | 1.5 GB |
| DataFusion fat LTO + opt-s (CI) | 21.0 MB | 65.5 MB | 53.0 MB | 13 m 53 s | 4.8 GB |

Query speed, 10M rows (LMDB, 100k-row slices), best of 5, Arrow output:

| Query | lean | DataFusion spike | read all + pyarrow |
|---|---|---|---|
| filter `(a > 0) & (b < 0.5)` (25% kept), all columns | 143 ms | 252 ms | 166–221 ms |
| group-by 4 string keys: `sum(a)`, `mean(b)` | 152 ms | 120 ms (SQL) | 228–258 ms |

The DataFusion spike's scan reads every selected slice before executing, which is why its
filter trails; its group-by uses vectorised hashing. The lean group-by got there through
three fixes: `&str` key lookups (no per-row allocation), `ahash`, and one partial aggregate
per core merged in row order.

## Gaps

- Group keys: integers, booleans, timestamps and strings; float keys are rejected.
- Filtered results of a RangeIndex symbol get a fresh RangeIndex.
- No per-segment column statistics yet (roadmap item 6), so only index filters prune.
