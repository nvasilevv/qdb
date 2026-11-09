# Roadmap

## Done in 0.1

- Storage: memory, LMDB, local files, S3 (and compatible), Cloudflare R2, Azure Blob, GCS.
- Versioned symbols: write, append, update, metadata, time travel (version, timestamp,
  snapshot), version deletion and pruning with garbage collection, snapshots.
- Row slicing and column grouping; column projection, `row_range`, `head`/`tail` and
  `date_range` read only the segments they need.
- Arrow-native storage; pandas, Polars and pyarrow input and output.
- Optimistic concurrency for version commits.
- abi3 wheels for Linux (x86_64, aarch64), macOS (arm64, x86_64) and Windows (x64).

## Next

Roughly in priority order; ArcticDB equivalents in brackets.

1. **Query engine**: filters, projections, group-by/aggregation and resampling pushed down to
   the engine [`QueryBuilder`, `LazyDataFrame`]. Candidate: evaluate Polars or DataFusion
   expressions over segments before assembling the result.
2. **Batch APIs**: `read_batch`, `write_batch`, `append_batch`, `update_batch`,
   `delete_batch` running symbols in parallel.
3. **Dynamic schema**: append/update with new or missing columns and type promotion
   [`LibraryOptions(dynamic_schema=True)`].
4. **Staged writes**: parallel `stage` + `finalize_staged_data` for many writers on one
   symbol.
5. **Compaction**: merge small row slices left by many appends [`defragment_symbol_data`,
   `compact_data`].
6. **Column statistics**: per-segment min/max to skip segments on filters.
7. **Merge/upsert** by key.
8. **Unsorted timeseries**: allow unsorted datetime indexes (no `date_range`/`update`).
9. **Symbol list cache** for libraries with very many symbols on object storage.
10. Admin tools: storage size per symbol, consistency checker, library copy between storages.
