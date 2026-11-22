# On-disk format (format versions 1–5)

All objects live in one flat key space. Metadata objects are JSON; data segments are native
`QDB4` columnar files, Arrow IPC files, or (legacy v3) Parquet files. Any change older readers
cannot interpret must bump `FORMAT_VERSION` (`crates/qdb-core/src/model.rs`); readers refuse
objects with a newer version.

## Name escaping

Library, symbol and snapshot names are escaped into keys: bytes `[a-z0-9_-]` pass through,
every other byte of the UTF-8 encoding becomes `%XX` (upper-case hex). Upper-case letters are
escaped too, so `AAPL` and `aapl` never collide on case-insensitive filesystems. Names must
be 1–255 bytes with no control characters. `_qdb` is reserved as a library name.

## Keys

| Key | Content | Mutability |
|---|---|---|
| `_qdb/libraries/{lib}` | `LibraryConfig` | created once |
| `{lib}/symbols/{sym}` | symbol name (UTF-8); its presence lists the symbol (v1–v4) | overwritten |
| `{lib}/symbols/.m` | `SymbolListManifest` (format version 5) | CAS-updated (`If-Match` / generation) |
| `{lib}/symbols/.a/{sym}/{uuid}` | empty per-write add marker (format version 5) | created once, deleted on compaction |
| `{lib}/symbols/.d/{sym}/{uuid}` | empty deletion tombstone (format version 5) | created once, deleted on compaction |
| `{lib}/versions/{sym}/{version:020}` | `VersionRecord` | created once (atomic create) |
| `{lib}/versions/{sym}/~d/{ts}_{uuid}` | pending version-deletion marker (format version 5) | created before delete, removed after `~e` |
| `{lib}/versions/{sym}/~e` | random deletion-epoch nonce (format version 5) | overwritten on version delete |
| `{lib}/index/{sym}/{uuid}` | `IndexRecord` | immutable |
| `{lib}/data/{sym}/{uuid}` | `QDB4` columnar, Arrow IPC, or legacy Parquet segment | immutable |
| `{lib}/snapshots/{snap}` | `SnapshotRecord` | created once |

`{lib}`, `{sym}` and `{snap}` are escaped names. Version numbers are zero-padded so keys sort
numerically. The latest version is the highest-numbered version key.

## Objects

### LibraryConfig

```json
{"format_version": 1, "name": "research",
 "options": {"rows_per_segment": 100000, "columns_per_segment": 127, "compression": "lz4"}}
```

Libraries created on local stores (`mem://`, `file://`, `lmdb://`) write `format_version: 1`.
Libraries created on remote object stores (`s3://`, `r2://`, `gs://`, `az://`) write
`format_version: 5` to opt into symbol-list compaction (`SymbolListManifest` and tombstones under
`{lib}/symbols/`) and version-deletion epoch markers (`{lib}/versions/{sym}/~e`, which sort after
all decimal version keys so readers can validate cached version lists with `ListObjectsV2`
`start-after`). Existing v1–v4 remote libraries stay uncompacted and continue to work without
migration.

`compression` is `lz4`, `zstd` or `none`. It is a preference, applied per segment:

- With `none`, segments are always uncompressed Arrow IPC (`format_version: 1`).
- With `lz4` or `zstd`, writers encode the segment in QDB's native `QDB4` columnar format first
  (skipping it if any column exceeds the 512 MiB per-column decoded limit or `u32` length bounds).
  `QDB4` is kept when it is at least 5% smaller than the narrowed uncompressed IPC size and beats
  compressed Arrow IPC (checked via a fast LZ4 sample estimate, falling back to full compressed IPC
  encoding when the sample predicts IPC may be smaller, such as forward-filled floats or mostly
  nested columns). Otherwise the writer stores compressed IPC (if ≥10% smaller than raw) or
  uncompressed zero-copy IPC.
- Note: even in `lz4` libraries, `QDB4` uses Zstd level 1 for small sparse/null bitmaps and
  `Alprd32` top-8-bit streams where entropy coding substantially outperforms LZ4.
- Readers continue to decode v1–v3 Arrow IPC and Parquet segments transparently.

### VersionRecord

```json
{"format_version": 1, "symbol": "AAPL", "version": 3, "created_ns": 1730000000000000000,
 "index_key": "research/index/%41%41%50%4C/5f0c...", "num_rows": 1250000,
 "index_column": "date", "metadata": "<base64>", "normalization": "<json string>"}
```

- `index_column`: name of the sorted timeseries index column, or null.
- `metadata`: opaque bytes, base64. The Python client stores a pickle.
- `normalization`: opaque client data. The Python client stores JSON describing the original
  object: `{"kind": "pandas_df" | "pandas_series" | "polars_df" | "polars_series" | "arrow",
  "index": {"type": "range" | "datetime" | "other", ...}, "name": ...}`.

### IndexRecord

```json
{"format_version": 1, "schema": "<base64 Arrow IPC stream with schema only>",
 "index_column": "date", "num_rows": 1250000,
 "column_groups": [[1, 2, 3], [4, 5]],
 "segments": [{"key": "research/data/...", "row_start": 0, "row_end": 100000, "group": 0,
               "index_start": 1704067200000000000, "index_end": 1712000000000000000}]}
```

- `schema`: the full table schema including schema-level metadata (pyarrow's `pandas` key).
  If there is an index column it is field 0. All fields are nullable.
- `column_groups`: schema field positions stored in each group, excluding the index column.
  A table with no data columns has one empty group.
- `segments`: sorted by `row_start` then `group`. All groups of a row slice share
  `row_start`/`row_end`. `index_start`/`index_end` are the first/last index values in
  nanoseconds (null without an index).
- `offset` (format version 2 only, optional): the entry is a window into its segment file,
  covering `row_end - row_start` rows starting at row `offset` of the file. Absent means the
  entry covers the whole file. `update` uses windows to keep the untouched rows of a segment
  without rewriting them; windows smaller than an eighth of `rows_per_segment` are rewritten
  instead. An index object containing any window has `format_version: 2`, so older readers
  reject it rather than misread it; all other objects keep `format_version: 1`. Several
  entries (and versions) may reference the same file; garbage collection keeps a file while
  any retained version or snapshot references it.
- `encoding` (format versions 3–4, optional): `"columnar"` for a native `QDB4` columnar segment
  file (format version 4), or `"parquet"` for a legacy Parquet segment file (format version 3).
  Absent means Arrow IPC. An index object with any `"columnar"` segment has `format_version: 4`;
  one with `"parquet"` (and no `"columnar"`) has `format_version: 3`; both may also contain
  windows. Older readers reject them. Readers identify the container by the file's magic bytes
  (`QDB4` / `PAR1` / `ARROW1`).
- `size` (optional, any format version): the size of the segment file in bytes. Readers use
  it to budget memory for fetches and to decide whether to fetch only the byte ranges of the
  columns a read needs. Writers record it on every new segment; windows carry the size of the
  file they view. Absent in index objects written before it was added, which readers handle
  by estimating. It does not change `format_version`: older readers ignore unknown fields.

Variable-width types are widened in the schema: `utf8`/`utf8_view` as `large_utf8`, `binary`/
`binary_view` as `large_binary`. Inside a segment such a column may be stored with 32-bit
offsets (`utf8`/`binary`) when its data fits; readers cast segment columns to the schema type. A column stored as Arrow `null` type (no values seen yet)
takes the type of the first non-null data appended to it; older segments are cast on read.
Timestamps appended with a different unit but the same time zone are converted to the stored
unit when that is exact, and rejected otherwise.

### Segment

The index column (if any) followed by the group's columns, in schema order, as one of:

- a **`QDB4` columnar file** (`crates/qdb-core/src/columnar/`):
  All multi-byte integers are little-endian. Decoders enforce a 512 MiB per-column decoded-size
  cap (writers fall back to Arrow IPC for any column above that cap).
  - **Header**:
    - `[0..4]` magic `b"QDB4"`
    - `[4..8]` `num_rows: u32`
    - `[8..12]` `num_cols: u32`
    - `[12..16]` `schema_len: u32`
    - `[16..16+schema_len]` bare Arrow IPC stream schema (no schema-level metadata)
    - **Column directory**: `num_cols × 16` bytes at the front of the file so projection and
      object-store byte-range reads locate any column in O(1). Each 16-byte entry is:
      `offset: u64`, `length: u32`, `codec: u8`, `flags: u8`, `reserved: u16` (0).
    - **Flags**: bit 0 = `FLAG_HAS_NULLS` (`0x01`), bit 1 = `FLAG_DICT_STRINGS` (`0x02`, marks a
      `CODEC_DICT` UTF-8 column whose dictionary fits in `i32` offsets and may decode directly as
      `Dictionary(Int32, Utf8)`).
    - **Buffer compression tags** (`comp_tag: u8`): `0` = raw, `1` = LZ4 block (`lz4_flex`),
      `2` = Zstd bulk frame.
    - **Varint**: unsigned LEB128 (`u32`, 7 bits per byte, MSB continuation bit).
  - **Null section** (present at the start of the column payload iff `codec != CODEC_RAW` and
    `FLAG_HAS_NULLS` is set):
    - `null_count: u32`. If `null_count == num_rows`, no bitmap or value body follows (the entire
      column is null, including `DataType::Null`).
    - Otherwise followed by `bm_tag: u8` (`0` = raw or `2` = Zstd), `stored_len: u32`, and
      `stored_len` bytes decompressing to `ceil(num_rows / 8)` LSB-first Arrow validity bits
      (`1` = valid). The subsequent codec body encodes only the `num_rows - null_count` valid
      values densely.
  - **Per-column codecs** (`codec: u8`):
    - `0` (`CODEC_RAW`): `[comp_tag: u8][raw_len: u32][stored]` wrapping a single-column Arrow IPC
      stream (used for nested/exotic types such as `List`, `Struct`, `Decimal`, `FixedSizeBinary`,
      `Boolean`, `Dictionary`, `Interval`).
    - `1` (`CODEC_PLAIN_FIXED`): `[comp_tag: u8][stored]` holding densely packed fixed-width values.
    - `2` (`CODEC_CONSTANT`): single fixed-width value (`1`/`2`/`4`/`8` bytes), or `[len: u32][bytes]`
      for strings/binary.
    - `3` (`CODEC_LINEAR_I64`): `[start: i64][step: i64]` (`val[i] = start.wrapping_add(i * step)`),
      supporting O(1) date-window arithmetic on monotonic nanosecond timestamps.
    - `4` (`CODEC_BITPACK_INT`): `[mode: u8]` followed by:
      - `mode = 0` (`MODE_FOR_SCALED`): `[min_v: i64][scale: u64][width: u8][packed]` (LSB-first
        `width`-bit unsigned `(v - min_v) / scale`).
      - `mode = 2` (`MODE_FOR_SCALED_COMPRESSED`): `[min_v: i64][scale: u64][width: u8][comp_tag: u8][stored]`
        (LZ4/Zstd-compressed packed buffer for periodic/run-heavy integers).
      - `mode = 1` (`MODE_DELTA_BLOCK`): `[num_blocks: u32][offsets: u32 * num_blocks][blocks]`,
        with 1,024 rows per block; each block is `[first: i64]` and (if `m > 1`)
        `[min_d: i64][width: u8][packed deltas]`.
    - `5` (`CODEC_ALP64`): lossless decimal `f64`: `[exp: u8 (0..=15)][exc_count: u32]`
      `[exc_indices: u32 * exc_count (strictly increasing)][exc_bits: u64 * exc_count]`
      `[ints_codec: u8][ints_len: u32][ints_payload]`, where `ints_payload` is encoded by the `i64`
      encoder (`Constant` / `LinearI64` / `BitPackInt` / `Dict` / `PlainFixed`) and values restore
      as `(q as f64) / 10^exp` patched by exact exception bits (`-0.0`, `NaN`, `±Inf`, etc.).
    - `6` (`CODEC_ALPRD64`): Adaptive Lossless Floating-Point for IEEE-754 `f64`:
      `[dict_len: u8 (1..=254)][dict: u16 * dict_len (top 12 bits)][right_52]`
      `[huff_syms: u8][huff_pairs: (sym: u8, len: u8) * huff_syms]`
      `[chunk_rows: u32 (16384)][num_chunks: u32][chunk_meta: (tag: u8, len: u32) * num_chunks]`
      `[chunk_data][exc_count: u32][exc_indices: u32 * exc_count][exc_lefts: u16 * exc_count]`.
      `right_52` packs pairs of 52-bit mantissas into 13 bytes plus 2 trailing zero slack bytes
      (`(n / 2) * 13 + (n % 2) * 7 + 2`). Chunk code tags: `0` = all-zero, `1` = 4-bit packed,
      `2` = raw `u8`, `3` = Zstd `u8`, `4` = 4-way interleaved LSB-first canonical Huffman
      (`MAX_HUFF_BITS = 10`, `[len0: u16][len1: u16][len2: u16][s0][s1][s2][s3]`). Escape code
      `255` is patched from `exc_indices` / `exc_lefts`.
    - `7` (`CODEC_ALPRD32`): IEEE-754 `f32`: `[tag: u8 (3 = Zstd)][top_len: u32][top_8_zstd]`
      `[right_24: 3 * n + 1 bytes]` (top 8 sign+exponent bits Zstd-compressed, 24-bit mantissas
      packed 3 bytes/value with 1 trailing zero slack byte).
    - `8` (`CODEC_SPARSE_SENTINEL`): dominant-value `f64` (e.g. `NaN` or `0.0`):
      `[sentinel: u64][bm_tag: u8][bm_len: u32][bm_stored (1 = non-sentinel)][non_sent_count: u32]`
      `[inner_codec: u8 (!= 8)][inner_payload]`.
    - `9` (`CODEC_DICT`): dictionary coding for strings, binary, and 8-byte primitives (`Int64`,
      `UInt64`, `Float64`, etc.).
      - Strings/binary: `[dict_len: u32][dict_comp: u8][dict_raw_len: u32][dict_stored_len: u32]`
        `[dict_stored ([u32; dict_len+1] offsets + bytes)][bit_width: u8][codes_comp: u8]`
        `[codes_stored_len: u32][codes_stored]`.
      - 8-byte primitives: `[dict_len: u32][dict_vals: u64 * dict_len][bit_width: u8]`
        `[codes_comp: u8][codes_stored_len: u32][codes_stored]`.
    - `10` (`CODEC_PREFIX_DELTA_BYTES`): 4,096-row blocks:
      `[num_blocks: u32][offsets: u32 * num_blocks][blocks]`, each block
      `[comp_tag: u8][raw_len: u32][stored_len: u32][stored]` decompressing to
      `[p_len_bytes: u32][s_len_bytes: u32][varint prefix lens][varint suffix lens][suffix bytes]`.
    - `11` (`CODEC_PLAIN_BYTES`): 8,192-row blocks:
      `[num_blocks: u32][offsets: u32 * num_blocks][blocks]`, each block
      `[comp_tag: u8][raw_len: u32][stored_len: u32][stored]` decompressing to
      `[lens_bytes: u32][varint lens][raw bytes]`.
- an Arrow IPC **file** holding one record batch. Its schema carries no schema-level
  metadata; or
- a legacy v3 Parquet file with one row group and the Arrow schema embedded (`ARROW:schema`
  key-value metadata), so types restore exactly.

### SnapshotRecord

```json
{"format_version": 1, "name": "eod", "created_ns": 1730000000000000000,
 "metadata": "<base64>", "versions": [<VersionRecord>, ...]}
```

### SymbolListManifest

Used by libraries with `LibraryConfig.format_version >= 5` (created by default on remote object
stores; also readable if copied to local disk):

```json
{"format_version": 5, "nonce": "8f2a...", "symbols": ["AAPL", "MSFT"]}
```

- Stored at `{lib}/symbols/.m`. Because name escaping encodes `.` as `%2E`, `.m`, `.a/...`, and
  `.d/...` can never collide with any escaped symbol name (and any unknown dot-prefixed key is
  ignored by readers).
- Writers place a unique empty add marker at `{lib}/symbols/.a/{sym}/{uuid}` on commit (and
  periodically trigger best-effort compaction so markers stay bounded on write-heavy workloads).
  Deleting the last live version of a symbol writes a pre-emptive tombstone at
  `{lib}/symbols/.d/{sym}/{uuid}` before removing the version objects and a second one after
  (so a concurrent compaction during deletion cannot lose the tombstone).
- `list_symbols` lists `{lib}/symbols/`, merges the manifest (if present) with any pending add
  markers, checks every tombstoned symbol against `{lib}/versions/{sym}/` (keeping it if live
  versions exist, dropping it otherwise), and—on remote stores, once at least 32 deltas accumulate
  or tombstones exist alongside a manifest—verifies newly added symbols against
  `{lib}/versions/{sym}/` and attempts a best-effort conditional PUT (`CreateNew` for the first
  manifest, `put_if_match` using ETag and/or GCS generation from `GET` metadata thereafter) with a
  fresh random `nonce`. Compaction errors (such as read-only credentials) never fail `list_symbols`,
  and only the CAS winner deletes observed add markers first and observed tombstones only after
  add-marker deletion succeeds.
- Compaction needs a store that enforces these conditional PUTs (`If-None-Match: *`, `If-Match`,
  or the GCS generation precondition), as S3, R2, GCS and Azure do. On a store that ignores them,
  two compactors can both commit and the second can drop a symbol only the first one saw.

### Version-list markers

Libraries with `LibraryConfig.format_version >= 5` keep two kinds of marker next to the version
records. Both sort after every decimal version key, and `~d/` sorts before `~e`:

- Deleting versions writes `{lib}/versions/{sym}/~d/{unix_secs:012}_{uuid}`, deletes the version
  records, overwrites `{lib}/versions/{sym}/~e` with a fresh random nonce, then removes its `~d/`
  marker.
- Readers cache a symbol's version list only when no `~d/` marker is present, and revalidate it
  with a `start-after` listing from the second-newest cached version. That listing returns the
  newest version, `~e` and any `~d/` marker; a changed `~e` or any `~d/` marker drops the cache.
- A `~d/` marker older than one hour, by the clock of the client that sees it, is treated as left
  by a crashed deleter and removed by the next delete of that symbol. This assumes deletes finish,
  and client clocks agree, within an hour.
