# Roadmap

## Done in 0.1

- Storage: memory, LMDB, local files, S3 (and compatible), Cloudflare R2, Azure Blob, GCS.
- Versioned symbols: write, append, update, metadata, time travel (version, timestamp,
  snapshot), version deletion and pruning with garbage collection, snapshots.
- Row slicing and column grouping; column projection, `row_range`, `head`/`tail` and
  `date_range` read only the segments they need.
- Arrow-native storage; pandas, Polars and pyarrow input and output.
- Query engine with ArcticDB `QueryBuilder` parity for one symbol: filters, `apply`,
  group-by and resample aggregation, positional and date clauses (`docs/QUERY.md`).
- Lazy Polars queries: `Library.scan` returns a `LazyFrame` over a symbol, so the whole
  Polars API (joins, window functions, ...) works on stored data. Projections, filters on
  the timeseries index and `head` are pushed down to the engine's streaming scan.
- Optimistic concurrency for version commits.
- abi3 wheels for Linux (x86_64, aarch64) and Windows (x64). macOS wheels and CI are paused for
  budget reasons.

## Next

Roughly in priority order; ArcticDB equivalents in brackets.

1. **Batch APIs**: `read_batch`, `write_batch`, `append_batch`, `update_batch`,
   `delete_batch` running symbols in parallel, and `concat` of query results across
   symbols [`LazyDataFrame`].
2. **Dynamic schema**: append/update with new or missing columns and type promotion
   [`LibraryOptions(dynamic_schema=True)`].
3. **Staged writes**: parallel `stage` + `finalize_staged_data` for many writers on one
   symbol.
4. **Compaction**: merge small row slices left by many appends [`defragment_symbol_data`,
   `compact_data`].
5. **Column statistics**: per-segment min/max to skip segments on filters.
6. **Merge/upsert** by key.
7. **Unsorted timeseries**: allow unsorted datetime indexes (no `date_range`/`update`).
8. **Symbol list cache** for libraries with very many symbols on object storage.
9. Admin tools: storage size per symbol, consistency checker, library copy between storages.
