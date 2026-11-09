# QDB vs ArcticDB 6.28.3

## Current results (branch `perf/arcticdb-parity`, commit a33947e)

Four harness rounds with the engine order alternated (QDB first in rounds 1 and 3, ArcticDB
first in rounds 2 and 4), each engine in its own process under a 2.8 GB memory cap, preceded
by a data equality check of both engines (`--verify --rounds 4`). Values are medians over
the four rounds in ms; ratio = ArcticDB time ÷ QDB time (above 1 means QDB is faster). Raw
data, with every timing sample, the order of each round, the command, the source revision,
the CPU and the hash of each engine's native extension:
`results/2026-11-09-verified-alternating-rounds4.json`.

| Group | Operation | ArcticDB | QDB | Ratio |
|---|---|---:|---:|---:|
| Bulk reads | read numeric 5M × 10 → pandas | 75.4 | 21.2 | 3.55 |
| | → pyarrow | 41.0 | 34.4 | 1.19 |
| | → polars | 41.4 | 36.7 | 1.13 |
| | read 2 of 10 columns | 17.9 | 8.4 | 2.13 |
| | read Polars-written → polars | 41.3 | 35.9 | 1.15 |
| | read strings → pandas | 99.2 | 87.5 | 1.13 |
| | read strings → pyarrow | 24.5 | 17.0 | 1.44 |
| | read wide 10k × 2,000 | 40.9 | 16.6 | 2.47 |
| | read 10 of 2,000 columns | 10.6 | 7.0 | 1.53 |
| Bulk writes | write numeric 5M × 10 | 629 | 706 | 0.89 ¹ |
| | write Polars 5M × 10 | 653 | 653 | 1.00 |
| | write strings 1M × 3 | 92.2 | 89.9 | 1.03 |
| | write wide 10k × 2,000 | 290 | 277 | 1.05 |
| | update 10k rows | 7.80 | 5.00 | 1.56 |
| Small / partial reads | date_range 1% / row_range 1% | 3.7 / 3.4 | 1.5 / 1.4 | 2.5 |
| | head(100) / tail(100) | 3.9 / 3.8 | 1.2 / 1.2 | 3.3 |
| | read 30 appended slices | 2.94 | 2.01 | 1.46 |
| | read small symbol | 1.63 | 1.30 | 1.26 |
| Per-call overhead | read_metadata | 0.38 | 0.11 | 3.6 |
| | append 1k rows | 6.31 | 3.61 | 1.75 |
| | write small symbol | 7.30 | 3.68 | 1.98 |
| | list_versions (~40) | 0.59 | 0.36 | 1.66 |
| | list_symbols (300) | 0.45 | 0.12 | 3.9 |
| Disk | numeric 5M × 10 | 434 MB | 440 MB | 0.98 |

¹ Per-round ratios 0.87, 0.84, 0.92 and 0.94 (QDB 671-729 ms, ArcticDB 616-633 ms). An
earlier alternating-order run of the same engine code (commit 62ef8a1, without per-sample
provenance) gave 0.93 (0.79-0.98 per round). QDB's numeric bulk write is consistently slower
than ArcticDB's on this machine: it took 6-18% longer in each round of this run.

**Verdict:** QDB is faster on every read (1.13-3.55×), every small/partial read (1.26-3.3×)
and every per-call operation (1.66-3.9×), and update is 1.56× faster. Bulk writes of Polars,
string and wide frames are at parity (1.00-1.05). Numeric 5M × 10 writes from pandas are the
one group behind, at 0.89.

### Earlier fixed-order run (diagnostic)

An independent review run on commit 8fd7426 ran ArcticDB first and QDB second in all three
rounds (`--engine-order arcticdb,qdb`, raw data `results/2026-11-07-r6-round{1,2,3}.json`).
On this machine whichever engine runs second is 5-10% slower on bulk writes and large
reads, even with a sync and a 5 s pause between engines. That run gave QDB 0.96-0.97 on
reads to pyarrow and polars and 0.88 on numeric writes. With the order reversed
(`results/2026-11-07-r6-reversed-order.json`) those became 1.08, 1.09 and 0.94. The
alternating-order run above replaces it as the headline.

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
three rounds with the engine order alternated. Several results varied substantially between
rounds (for example QDB's pandas read 108-145 ms and ArcticDB's read of Polars-written data
39-91 ms); the per-round numbers are in the raw data file. Both engines were checked to
return identical data for all benchmarked reads (`--verify`).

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

The gap is not "Rust vs C++". Profiling shows it comes from specific design choices in QDB 0.1.
Most were fixable without changing the format; making `update` keep untouched rows in place
(the "update" item below) needed segment windows, which are format version 2 for the index
objects that use them (see `docs/FORMAT.md`).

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
