# Query engine spike: DataFusion

Branch `spike/datafusion`. Goal: measure what embedding DataFusion as QDB's query engine
costs (binary size, build time, dependency constraints) with a minimal working integration.

## What was built

- `crates/qdb-query`: `SymbolTable`, a DataFusion `TableProvider` pinned to one symbol
  version (snapshots stay readable through the snapshot).
  - Projection pushdown: only the column groups the plan touches are fetched.
  - Index pushdown: `<, <=, >, >=, =, BETWEEN` on the timeseries index, inside any `AND`,
    become a `date_range` read, so unrelated row slices are never fetched. Filters are
    `Inexact`: DataFusion re-applies them, pruning only has to be conservative.
  - Row slices are split into contiguous, index-sorted partitions, so filters and
    aggregates run in parallel and index order is restored by a merge, not a sort.
  - `expr::parse`: a JSON expression tree (`col`, `lit`, `ts`, comparison, boolean,
    arithmetic, `isin`/`isnotin`, `isnull`/`notnull`, `regex_match`) — the wire format a
    Python `QueryBuilder` would serialise to.
  - `query()` (filter + projection, rows in index order) and `sql()` behind the `sql`
    feature.
- Binding: `_qdb.Library.query(symbol, filter_json, columns, as_of...)` and, with the `sql`
  feature, `_qdb.Library.sql(symbol, sql, as_of...)`. No public Python API yet.
- Tests: `crates/qdb-query/tests/query.rs` (a counting storage proves which segments are
  fetched), `tests/test_query_spike.py`.

## Measurements

Linux x86_64, 4 cores, `maturin build --release` (thin LTO, codegen-units 4, unstripped),
clean target directory.

| Build | Wheel | `.so` | `.so` stripped | Clean build |
|---|---|---|---|---|
| main (no DataFusion) | 9.5 MB | 31.3 MB | 25.0 MB | 2 m 30 s |
| + DataFusion, no SQL | 29.5 MB | 111.7 MB | 80.3 MB | 10 m 46 s |
| + DataFusion + SQL | 41.5 MB | 153.1 MB | 110.3 MB | ~10 m (feature change rebuilds most crates) |

Growth is almost all machine code (`.text` 17 → 60 MB): DataFusion's operators, aggregates
and kernels monomorphised over Arrow types. No single crate dominates, so feature trimming
has little left to remove; `datafusion` was already built with `default-features = false`.

Size-tuned profiles (fat LTO + `codegen-units = 1`, optionally `opt-level = "s"` for the
DataFusion crates) need more memory than the dev box has; the
`.github/workflows/binary-size.yml` workflow measures every variant, including a `main`
baseline, on GitHub runners and writes a table to the job summary.

## Findings

1. **Arrow version lock-step is real.** The latest release, DataFusion 55.2, is built on
   arrow 59; QDB is on arrow 60.1 and uses `try_fb_to_schema` (new in 60) so a corrupt
   footer is an error, not a panic. The spike pins DataFusion `main` (57.0.0-dev, arrow
   60.1) by commit. Shipping needs a DataFusion release on the same arrow major as QDB and
   `pyo3-arrow`; every arrow upgrade then waits for all three.
2. **Binary size roughly triples** (wheel 9.5 → 29.5 MB, 41.5 MB with SQL). Workable
   (comparable to other Rust dataframe wheels) but well above the earlier +15–30 MB
   estimate. SQL alone adds 12 MB to the wheel; keep it out of the default build or behind
   a separate extra.
3. **Build time ~4x** (2.5 → ~11 min clean on 4 cores). Five wheel jobs plus clippy/test in
   CI all pay it; cargo caching becomes necessary.
4. **No new architecture work.** DataFusion is pure Rust; the existing five-target wheel
   matrix is unaffected.
5. **The integration itself is small** (~500 lines with the expression parser) and the pushdown hooks map cleanly onto
   QDB's existing segment pruning.

## Gaps before this is real

- The scan reads all selected segments at plan time; it should stream row slices
  (a custom `ExecutionPlan` per partition) to bound memory.
- DataFusion runs CPU work on tokio; give it its own runtime (or a dedicated pool) so it
  cannot starve the I/O runtime (CLAUDE.md threading rule).
- `limit` is not pushed down; `head`/`tail`/`row_range` are not exposed in queries.
- Symbols without an index run in one partition to keep stored order.
- pandas semantics: NaN vs null, integer `mean`, output index and pandas metadata
  (categoricals etc.) are not restored on query output.
- Per-segment column statistics (roadmap item 6) would extend pruning beyond the index.
- Group-by, resample (`date_bin`), and a Python `QueryBuilder` are not started.
