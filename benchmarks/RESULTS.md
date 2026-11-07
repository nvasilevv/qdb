# QDB vs ArcticDB 6.28.3

## Current results (branch `perf/arcticdb-parity`, commit 8fd7426)

Independent review run (separate agent), three harness rounds with ArcticDB first and QDB
second (`--engine-order arcticdb,qdb`), each engine in its own process under a 2.8 GB memory
cap, on a disk with 24 GB free. Medians of three rounds; ratio = ArcticDB time ÷ QDB time
(above 1 means QDB is faster). Raw data: `results/2026-11-07-r6-round{1,2,3}.json`.

| Group | Operation | ArcticDB | QDB | Ratio |
|---|---|---:|---:|---:|
| Bulk reads | read numeric 5M × 10 → pandas | 85.5 | 29.4 | 2.91 |
| | → pyarrow | 38.6 | 39.6 | 0.97 ¹ |
| | → polars | 43.3 | 45.0 | 0.96 ¹ |
| | read 2 of 10 columns | 18.0 | 10.0 | 1.80 |
| | read Polars-written → polars | 45.3 | 41.0 | 1.11 |
| | read strings → pandas | 107.8 | 86.7 | 1.24 |
| | read strings → pyarrow | 25.7 | 19.3 | 1.33 |
| | read wide 10k × 2,000 | 42.0 | 18.0 | 2.33 |
| | read 10 of 2,000 columns | 10.7 | 7.1 | 1.49 |
| Bulk writes | write numeric 5M × 10 | 662 | 750 | 0.88 ¹ |
| | write Polars 5M × 10 | 688 | 707 | 0.97 |
| | write strings 1M × 3 | 95.9 | 90.4 | 1.06 |
| | write wide 10k × 2,000 | 285 | 295 | 0.97 |
| | update 10k rows | 7.86 | 5.33 | 1.47 |
| Small / partial reads | date_range 1% / row_range 1% | 3.7 / 3.8 | 1.5 / 1.5 | 2.5 |
| | head(100) / tail(100) | 4.0 / 3.9 | 1.2 / 1.2 | 3.3 |
| | read 30 appended slices | 2.80 | 2.07 | 1.35 |
| | read small symbol | 1.70 | 1.36 | 1.25 |
| Per-call overhead | read_metadata | 0.42 | 0.11 | 3.8 |
| | append 1k rows | 6.38 | 3.67 | 1.74 |
| | write small symbol | 7.54 | 3.71 | 2.03 |
| | list_versions (~40) | 0.58 | 0.36 | 1.60 |
| | list_symbols (300) | 0.46 | 0.13 | 3.5 |
| Disk | numeric 5M × 10 | 433 MB | 440 MB | 0.98 |

¹ **Run order matters on this machine.** Whichever engine runs second in an invocation is
5-10% slower on bulk writes and large reads, even with a sync and 5 s pause between engines.
With the order reversed (`results/2026-11-07-r6-reversed-order.json`) the ratios become:
write numeric 0.94, write Polars 1.12, write wide 1.11, read → pyarrow 1.08, read → polars
1.09. Same-process interleaved A/Bs (no ordering effect) agree: numeric write 1.04 (with page
reuse) and 1.11 (growing file); reads → pyarrow 1.18-1.48, → polars 1.18-1.29, → pandas
2.06-2.84. For publication-quality ratios use the default alternating order (`--rounds N`
without `--engine-order`).

**Verdict:** every group is at parity or faster. QDB is ahead on all reads in controlled
comparisons, on every small/partial read (1.25-3.35×) and on every per-call operation
(1.6-3.8×); bulk writes are at parity, update is 1.47× faster.

### What changed to get here

1. **Zero-copy LMDB reads**: values are returned straight from the memory map (they pin a
   read transaction; map growth waits for them), decoded in place with arrow's
   `FileDecoder` so only projected columns are touched, and copied out once.
2. **In-place updates**: an update keeps the untouched rows of overlapping segments as
   windows of the existing files (format version 2 for such index objects only) and writes
   only the new rows; small leftovers are rewritten to bound fragmentation.
3. **pandas block path**: single-dtype numeric frames are copied once, straight into the
   layout of a pandas block in a pyarrow memory-pool buffer (no page faults on reuse).
4. **pandas → Arrow without per-value work**: zero-copy numeric columns, a multi-threaded
   Rust transpose for frames built from 2-D arrays (into pool memory), native conversion of
   `str` object columns, pandas metadata from cached per-dtype templates.
5. **Write pipeline**: adaptive per-segment compression (skipped when a sample predicts
   under 10% saving), batched LMDB transactions, the last batch committed together with the
   index and version, strings stored with 32-bit offsets inside segments.
6. **Per-call overhead**: inline LMDB reads (with a non-blocking lock so a map resize can never
   block the async runtime), batched `get_many`, faster version listing.

Tried and reverted: `MADV_HUGEPAGE` for result buffers (slower: synchronous compaction),
serializing segments directly into LMDB's reserved pages (slower: arrow-ipc buffers the body
anyway), a Rust string-to-object converter (no faster than pyarrow's de-duplication).

---

## Baseline: QDB 0.1.0 before optimization

Run on 2026-11-07 with `benchmarks/compare_arcticdb.py --rounds 3`. Raw data:
`results/2026-11-07-qdb-0.1.0-vs-arcticdb-6.28.3.json`.

**Setup.** Linux x86_64, 4 vCPUs, 7.7 GB RAM (about 3 GB free, shared machine), local disk.
Python 3.12.3, pandas 2.3.3 (ArcticDB 6.28 requires pandas < 3), pyarrow 26.0.1, polars 2.1.0,
NumPy 2.5.4. Both engines use LMDB in a fresh directory, 100,000 rows × 127 columns per segment
and LZ4 compression. QDB is a release build. Each engine runs in its own process. Every
operation has one warm-up run; numbers are the median of the timed runs, then the median of
three rounds with the engine order alternated. Spread between rounds was within about 10%
except where noted. Both engines were checked to return identical data for all benchmarked
reads (`--verify`).

Times in milliseconds. **Ratio = ArcticDB time ÷ QDB time: above 1 means QDB is faster.**

| Operation | QDB | ArcticDB | Ratio |
|---|---:|---:|---:|
| write numeric 5M rows × 10 floats (400 MB) | 908 | 675 | 0.74 |
| read numeric → pandas | 134 | 85 | 0.63 |
| read numeric → pyarrow | 100 | 37 | 0.37 |
| read numeric → polars | 89 | 41 | 0.46 |
| read 2 of 10 columns | 90 | 18 | **0.20** |
| read date_range (1% of rows) | 6.3 | 3.8 | 0.59 |
| read row_range (1% of rows) | 6.1 | 3.4 | 0.56 |
| head(100) / tail(100) | 5.6 | 3.8 | 0.69 |
| read_metadata | 0.26 | 0.36 | **1.39** |
| append 1,000 rows | 7.2 | 8.3 | **1.15** |
| update 10,000 rows in the middle | 31.6 | 9.7 | **0.31** |
| list_versions (~40 versions) | 0.98 | 0.60 | 0.61 |
| read the 30 appended slices | 4.0 | 3.0 | 0.76 |
| write Polars 5M × 10 ¹ | 721 | 694 | 0.96 |
| read Polars-written → polars | 88 | 44 | 0.49 |
| write strings 1M rows × (low-card, unique, int) | 185 | 88 | 0.47 |
| read strings → pandas | 251 | 98 | **0.39** |
| read strings → pyarrow | 25 | 27 | 1.09 |
| write wide 10k rows × 2,000 floats | 465 | 284 | 0.61 |
| read wide | 62 | 43 | 0.70 |
| read 10 of 2,000 columns | 23 | 11 | 0.47 |
| write small symbol (100 rows) | 6.3 | 7.9 | **1.24** |
| read small symbol (100 rows) | 1.7 | 1.7 | 1.01 |
| list_symbols (300 symbols) | 0.23 | 0.46 | **1.97** |
| disk size of the 5M × 10 symbol | 432 MB | 434 MB | 1.00 |

¹ ArcticDB 6.28 only accepts Polars/Arrow input behind a private experimental flag
(`lib._nvs._set_allow_arrow_input(True)`); it becomes public in 7.0.

## Summary

- **ArcticDB is faster at moving bulk data**: 1.4–2.7× on full reads and writes, 5× on reading a
  column subset, 3× on update and 2.5× on string reads into pandas.
- **QDB is faster on per-call overhead**: metadata reads (1.4×), listing symbols (2×), writing
  small symbols (1.24×) and appending (1.15×).
- **Even**: reading strings into pyarrow, reading small symbols, writing Polars, and disk size.

The gap is not "Rust vs C++". Profiling shows it comes from specific design choices in QDB 0.1,
all fixable without changing the format.

## Where the time goes

Measured with `crates/qdb-core/examples/phases.rs` (engine only, no Python), py-spy on the
Python side, and single-variable experiments (compression on/off, conversion in isolation).

1. **QDB copies every LMDB value; ArcticDB does not.** QDB's LMDB backend copies each segment
   out of the memory map (`Bytes::copy_from_slice`), then decompresses into a new buffer.
   ArcticDB decodes directly from the mapped pages (`Segment::from_bytes(..., copy_data=false)`)
   and writes with `MDB_RESERVE`, serializing straight into LMDB's pages. A raw sequential `get`
   of one 8.8 MB segment costs ~12 ms in QDB. The engine alone takes 94–110 ms to read the
   400 MB frame, against ArcticDB's 37 ms all the way to a pyarrow table.

2. **Column projection does not reduce I/O in QDB.** With 10 columns, all of them share one
   column group, so every segment holds all 10. QDB fetches and copies the whole segment, then
   decodes the 2 requested columns. That is why reading 2 columns (90 ms) costs the same as
   reading all 10. ArcticDB touches only the requested columns' bytes in the map (18 ms). The
   zero-copy read in (1) fixes most of this; a range read of only the needed IPC buffers fixes
   the rest on object storage.

3. **pandas → Arrow conversion is a large part of every QDB write.** QDB converts with
   `pa.Table.from_pandas`, which on this frame takes 164 ms of the ~900 ms. Most of that is
   copying columns that are strided because the frame was built from a 2-D NumPy array, plus
   scanning every float for NaN to build null bitmaps QDB does not need. Converting column by
   column with `pa.array(col, from_pandas=False)` makes contiguous numeric columns zero-copy and
   skips the NaN scan. For strings, `from_pandas` takes 112 of the 185 ms.

4. **Strings into pandas are dominated by Arrow → Python object conversion.** The engine is
   level with ArcticDB (pyarrow output: 25 vs 27 ms), but `to_pandas` takes 229 ms to build
   2 million Python strings. ArcticDB stores strings in a deduplicated pool and builds each
   distinct string object once, which pays off on the low-cardinality `ticker` column. Options:
   dictionary-encode low-cardinality columns at write time, or return pandas' Arrow-backed
   string dtype instead of object strings.

5. **Update rewrites more than it needs to.** A 10k-row update decodes and re-encodes the whole
   overlapping 100k-row slice, then commits the index, the version and the symbol entry as three
   separate LMDB transactions, each synced to disk. ArcticDB does the same splice with fewer
   commits (9.7 vs 31.6 ms). Batching the commits into one transaction, and skipping the symbol
   entry rewrite when it already exists, are the first fixes.

6. **Compression is not the main bottleneck.** Turning LZ4 off made QDB reads 10–30% faster
   (engine-only and end-to-end runs respectively) but writes slower (more bytes to write to
   LMDB), so LZ4 stays the default.

7. **Why QDB wins small operations.** QDB's metadata is a few small JSON objects with a flat key
   layout, so `read_metadata` is one list plus one get, and `list_symbols` is a prefix listing of
   one key per symbol. Its Python layer is also thinner per call. These advantages matter most
   on object storage, where each request costs milliseconds; the next benchmark should run on S3.

## Fix list, by expected impact

| Fix | Affects | Expected effect |
|---|---|---|
| Zero-copy LMDB reads (borrow from the map inside a read transaction) | all reads, update | reads ~2× faster; column subsets several times faster |
| Write with `MDB_RESERVE` (serialize into LMDB pages) | all writes | removes one full copy per write |
| Per-column zero-copy pandas → Arrow conversion | pandas writes | ~150 ms off a 400 MB write |
| One LMDB transaction per commit (index + version + symbol entry) | update, append, small writes | fewer syncs; update ~2× faster |
| Dictionary-encode low-cardinality strings / Arrow-backed pandas strings | string reads into pandas | up to ~2× |
| Ranged reads of only the needed column buffers | column subsets on S3/Azure/GCS | proportional to columns skipped |

Not covered yet: S3/object storage (where QDB's lower request count should matter more),
concurrency under many readers and writers, and memory usage.
