# Architecture

```
 Python user code
       │  pandas / Polars / pyarrow objects
 ┌─────▼──────────────────────────────────────────────┐
 │ qdb (Python package)            python/qdb/        │
 │  Arctic, Library, VersionedItem                    │
 │  _normalization: client object ⇄ Arrow table +     │
 │                  normalization JSON                │
 └─────┬──────────────────────────────────────────────┘
       │  Arrow C stream (PyCapsule, zero-copy)
 ┌─────▼──────────────────────────────────────────────┐
 │ qdb._qdb (PyO3, abi3)          crates/qdb-python   │
 │  releases the GIL, runs engine futures on a shared │
 │  tokio runtime, maps errors to exception classes   │
 └─────┬──────────────────────────────────────────────┘
 ┌─────▼──────────────────────────────────────────────┐
 │ qdb-core                       crates/qdb-core     │
 │  Arctic → Library → symbol → versions              │
 │  frame: normalize input, index validation, slicing │
 │  library: write/append/update/read, snapshots, GC  │
 │  query: QueryBuilder plans (filter/agg/resample)   │
 │  codec: QDB4 columnar / Arrow IPC / legacy Parquet  │
 │  model/keys: JSON metadata objects, key layout     │
 └─────┬──────────────────────────────────────────────┘
 ┌─────▼──────────────────────────────────────────────┐
 │ qdb-storage                    crates/qdb-storage  │
 │  trait Storage { get, put(Overwrite | CreateNew |  │
 │                  CreateIdempotent), put_if_match,  │
 │                  delete, delete_many, list,        │
 │                  list_entries }                    │
 │  MemoryStorage · LmdbStorage (heed) ·              │
 │  ObjectStorage (object_store: fs, S3, Azure, GCS)  │
 └────────────────────────────────────────────────────┘
```

## Layers

**qdb-storage** knows nothing about dataframes. A backend needs four core operations: get, atomic
put, atomic create-if-absent, and prefix listing (plus optional conditional update `put_if_match`
and `list_entries_after` for format v5 remote manifest compaction and incremental version-list
validation). Adding a backend means implementing `Storage` and a URI scheme in `uri.rs`; the
conformance suite in `crates/qdb-storage/tests` defines the required behaviour.

**qdb-core** is the engine. Its unit of exchange is an Arrow `RecordBatch`, so it has no
dependency on Python, pandas or Polars. Any other front end (a Rust API, a CLI, another
language binding) sits directly on it.

**qdb-python** is a thin binding. Data crosses the boundary through the Arrow PyCapsule
interface (`__arrow_c_stream__`), so no copy is made and any Arrow producer works as input.

**qdb (Python)** converts client objects to Arrow tables and back. pandas index layout is
recorded in a per-version "normalization" JSON document; pyarrow's own pandas metadata
(stored in the schema) handles dtypes such as categoricals and nullable integers.

## Data model

- An **Arctic** is a storage location. It holds **libraries**.
- A library holds **symbols**. Each symbol has a chain of immutable **versions**.
- A version points at an **index object** listing its **segments**. A segment is one row
  slice (default 100,000 rows) × one column group (default 127 columns), stored in QDB's native
  `QDB4` columnar format whenever compression saves at least 5% over uncompressed IPC (using
  ALP/ALPRD float compression, linear/FOR/delta bit-packing, dictionary and prefix-delta string
  coding, and sparse-sentinel coding; see `docs/FORMAT.md`), or as an Arrow IPC file otherwise
  (with legacy v3 Parquet segments still supported on read). A timeseries index column is repeated
  in every segment of a row slice.
- Versions share segments: `append` adds segments and reuses the old ones, `update` keeps
  the untouched rows of overlapping segments as windows into the existing files (rewriting
  only leftovers smaller than an eighth of a segment) and writes only the new rows, and
  `write_metadata` reuses the whole index.
- **Snapshots** embed copies of version records, so pinned data stays readable after the
  live versions are deleted.

## Queries

`Library::query` runs a `QueryBuilder` plan against one version (`src/query/`, design and
semantics in `docs/QUERY.md`). Leading row/date clauses and index conditions become the read
window; only referenced columns are fetched. Leading filters on single-group segments are pushed
into segment decode (two-phase late materialization with selective row gather on `QDB4` columnar
segments and `RowSelection` on legacy Parquet, and parallel batch filtering on IPC), and leading
aggregations on LMDB run a fused parallel decode + partial aggregate on the blocking pool. Other
queries stream row slices through `Scan` in chunks (up to 32 slices, or 64 on LMDB; fewer when they
would exceed the read memory budget; see "Threading"):
row-wise clauses and partial aggregates run on the blocking pool (one part per core, merged in
row order) while the next chunk downloads. When a view-keeping LMDB query fits in a single read
transaction (up to 64 slices with no tail clauses or row limit), all slices are fetched in one
transaction and copied once at the Python boundary.

`Scan` (`Library::scan`) is the one streaming read: a `ReadPlan` (version, columns, selected
row slices, trimming, shared with `read`) is fetched a chunk of slices at a time, with the next
chunk prefetched as a task and aborted when the scan is dropped. Its public batches are always
owned, so no LMDB transaction is held between chunks (only internal view-keeping query scans
disable prefetching).

## Concurrency

Version records are created with an atomic create-if-absent write: conditional PUT on
S3/GCS/Azure, `O_EXCL`-style creation on the filesystem, a transaction on LMDB. Two writers
can never both create version *N*.

- `write` retries on the next version number, so concurrent writes all succeed.
- `append`, `update` and `write_metadata` derive from a specific version. If another writer
  committed first they fail with `ConcurrentModification` (nothing is lost; retry) and the
  objects they uploaded are removed.

Readers never block writers: everything except version and symbol-registry entries is
immutable once written.

On remote object stores (`Storage::is_remote`), `Arctic` shares a byte- and count-bounded LRU
`MetaCache` across its libraries to avoid redundant metadata GETs while staying strongly
consistent with concurrent writers:

- Version records, snapshots, and symbol manifests are validated on every lookup against the
  live `(etag, version, size)` returned by `ListObjectsV2` (`Storage::list_entries`).
  Delete-then-recreate cycles or concurrent updates produce a different tag or size and miss the
  cache immediately.
- Per-symbol version lists on format version 5 remote libraries validate cached entries with a
  `ListObjectsV2` `start-after` (`Storage::list_entries_after`) from `last_version - 1`, checking
  the latest cached version's tag, the `{lib}/versions/{sym}/~d` deletion-epoch marker, and the
  absence of any `{lib}/versions/{sym}/~p/` pending-delete marker (written before deleting version
  records, removed after `~d` is bumped, and reaped on later deletes if expired after a crash).
  Full listings promote to the `start-after` cache only after observing the same `~d` epoch
  without pending `~p/` markers across two consecutive listings, preventing torn multi-page
  listings from caching deleted versions while keeping every call to a single `ListObjectsV2`.
- Index objects carry fresh UUIDv4 keys and are strictly immutable, so they are cached by key.
- Format version 5 libraries use unique per-write add markers (`{lib}/symbols/.a/{sym}/{uuid}`),
  pre- and post-delete tombstones (`{lib}/symbols/.d/{sym}/{uuid}`), and best-effort lock-free
  conditional PUT compaction (`CreateNew` / `put_if_match` using ETag and/or GCS generation from
  `GET` metadata) into `{lib}/symbols/.m` on remote stores (triggered lazily on `list_symbols` and
  opportunistically every 64 commits), keeping `list_symbols` to a single small listing while never
  failing read-only callers or losing concurrently recreated symbols.

### Lost responses

An object store can apply a write and lose the response. The client then either retries the
request itself (`object_store` does after a 5xx answer) or reports the transport error (it
does not retry a create after a timeout). A create that was retried finds its own object in
place and is told it already exists. The three `PutMode`s say what each write needs:

| Mode | Used for | A write whose response was lost |
|---|---|---|
| `Overwrite` | segments and index objects (fresh random keys, nothing to guard), symbol registry entries | retried freely |
| `CreateIdempotent` | version records, snapshots | succeeds: the key is read back and holds exactly the bytes being written, which no other writer can produce (they name this writer's index object or carry its timestamp), so it is this write. Any other content is a conflict |
| `CreateNew` | library configurations | may be reported as a conflict: the bytes are the same for every caller, so "already exists" cannot be told from another caller creating the same library |

## Deletion and garbage collection

Deleting versions first works out which index and data objects will no longer be reachable
from any remaining version or snapshot of that symbol, then deletes the version records and
then those objects. If a retained index cannot be read (for example one written by a newer
QDB) nothing is deleted. Deleting a snapshot runs the same reachability check. Objects are
never shared across symbols.

## Threading

The engine is async. Python calls release the GIL and block on a process-wide multi-threaded
tokio runtime. Segment uploads, downloads and decoding run in parallel. Uploads keep up to 16
in flight. Downloads keep `Storage::read_concurrency()` in flight: 16 on local stores, and 64 on
S3, R2, Azure and GCS (set with `?read_concurrency=N` in the URI), where each request costs a
network round trip. Fetches and decodes complete in any order, so one slow request holds only
its own slot rather than stalling the read behind it.

Memory for reads is bounded by the store's read memory budget (`ReadBudget`, 1 GB by default,
`?read_memory=` in the URI), shared by every reader of the store. A fetch reserves its object's
size (recorded in the index; estimated from the schema for older index objects) from the
download half before it starts, and releases it once the object is decoded, so downloads in
flight never hold more than half the budget whatever `read_concurrency` is; an object larger
than that is fetched alone. A streaming read (`scan`, queries) fetches chunks of row slices,
the next chunk prefetched while the current one is consumed. A chunk holds as many slices as
fit a quarter of the budget once decoded (estimated from the schema, then measured from the
chunks fetched so far), up to `max(4, read_concurrency / 4)` slices for `scan` and 32 for
queries. LMDB and in-memory stores have no budget (their values are not fresh memory); their
streaming reads size chunks from the default.

On object stores (`Storage::prefers_range_reads`), a read of a few columns of a large `QDB4`
columnar or Arrow IPC segment fetches byte ranges instead of the whole object (`src/partial.rs`):
first the head of the file (magic, schema, and column directory or record batch metadata, 64 KB),
then the span of each column it needs that does not already lie inside that initial 64 KB head
(object_store merges nearby spans into one request; spans already covered by the head—such as a
compact `CODEC_LINEAR_I64` timestamp index—are reused without a second HTTP request). For
`QDB4`, each column payload is decoded directly from its fetched span; for IPC, the spans are
packed into a compact body and a copy of the batch metadata is patched to point at them so Arrow
decodes them as usual and skips the columns left out. This applies to `QDB4` and IPC segments of
at least 1 MB whose index entry records their size, when the columns needed are estimated at no
more than half of the segment (and for IPC, every column has a type laid out in fixed buffers). It
costs a second round trip per segment, so small segments and reads of most columns fetch whole
objects. Legacy Parquet segments are always fetched whole.

- **LMDB reads run inline on the async worker.** They are zero-copy lookups in the memory
  map (no data is copied), and a hop to the blocking pool cost more than the lookup itself:
  running them inline halved per-call operations such as `read_metadata` and `list_symbols`.
  They only `try_read` the map-resize lock; when a resize holds it they retry on the blocking
  pool, so an async worker never waits on the lock (a waiting resize can therefore never
  stall the runtime). On a cold page cache an inline lookup can take a page fault on the
  worker; that is the accepted trade-off.
- **LMDB writes run on the blocking pool**, since they sync to disk. Uncompressed IPC segments
  stream directly into LMDB's reserved page space (`put_reserved`) without an extra Arrow IPC
  buffer allocation, batching up to 512 MiB of streamed segments (or 384 MiB of freshly
  materialized compressed `QDB4` buffers) per atomic write transaction, with the version record
  checked first. Because LMDB is opened without `WRITEMAP`, a write transaction holds its dirty
  pages on the heap until commit (up to ~512 MiB peak for large uncompressed writes, or ~768 MiB
  when combining materialized `QDB4` buffers and dirty pages on large compressed commits).
- **Segment decoding** of segments of 256 KB or more runs on the blocking pool (small `QDB4`
  segments of at most 4,096 rows decode inline); smaller segments are decoded on the calling task,
  where the hop would cost more than the work. Legacy Parquet segments always decode on the
  blocking pool: a few bytes can expand to megabytes.
- **Query evaluation** (filters, projections, aggregation) runs on the blocking pool.
- **Python credential callables** (`qdb.Arctic(uri, credentials=...)`) run on the blocking
  pool, where they take the GIL: they may block on the network. Python threads inside the
  engine have released the GIL, so the callable cannot deadlock with its caller.

## Lazy queries

`Library.scan` returns a Polars `LazyFrame` whose source is a Polars IO plugin
(`python/qdb/_scan.py`). Polars optimizes and runs the query; the source receives the
projected columns, the filter predicate and a row limit, and reads through the engine's
`Scan` (see "Queries") in chunks of row slices (size under "Threading"), one Arrow batch per
slice. The source applies the predicate to every batch, and derives a `date_range` from
comparisons of the index column with datetime literals (read from Polars' JSON form of the
expression) so only overlapping row slices are fetched. That JSON form is not a stable
Polars interface: if a Polars release changes it, index filters still give correct results
but read every row slice, and the pushdown tests in `tests/test_scan.py` fail.

## Memory

- Arrow decodes uncompressed IPC buffers as views of the fetched object. A read that keeps all
  of an object's columns keeps those views (no copy). When the kept columns use less than half
  of the object (a projection, or a small window left by `update`), they are copied out so the
  rest of the object is freed rather than held for as long as the result lives.
- Reads from LMDB are zero-copy: values point into the memory map while a single read
  transaction is pinned, and the engine copies out (once) only the columns a result keeps before
  returning to Python. Map growth waits for pinned reads, so storage values are never held
  across writes or across multiple read transactions.
- pandas reads of single-dtype numeric frames, mixed numeric/object-string frames, and groupby
  results—as well as single-chunk Arrow/Polars reads of fixed-width data—are written straight into
  buffers from pyarrow's memory pool (jemalloc or mimalloc); for fixed-width non-null `QDB4`
  segments, `DirectRead` (on LMDB) and `StreamingDirectPlan` (on remote/object stores) decode
  compressed columns in parallel straight into those pool buffers with no intermediate Arrow
  batches or extra copies. On non-pinned stores, reads plan once and reuse both the `ReadPlan`
  and any already-fetched whole segments on fallback (caching immutable non-direct
  `(index_key, fields)` keys so nullable or schema-evolved columns skip direct decode on repeat
  reads without disabling direct decode for non-null column subsets); `StreamingDirectPlan`
  pipelines concurrent downloads (paced by in-flight bytes so early segments finish quickly) with
  blocking-pool direct decodes drained on drop/unwind, and `ObjectStorage` pools reusable download
  buffers (64 KiB–16 MiB, capped by both 128 MiB and half the store's download read budget, with
  size-class matching) to avoid per-segment `mmap`/`munmap` and minor page faults. The write-side
  transpose for frames built from 2-D arrays and the fast object-string encoder use the same
  pool. The pool reuses freed memory, which avoids a page fault per 4 KB of every large result.
  As a consequence, memory freed by a large DataFrame stays resident in the pool for a while
  (RSS does not drop at once) and `pyarrow.total_allocated_bytes()` includes those DataFrames.
