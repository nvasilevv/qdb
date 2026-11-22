# On-disk format (format versions 1–3)

All objects live in one flat key space. Metadata objects are JSON; data segments are Arrow
IPC or Parquet files. Any change older readers cannot interpret must bump `FORMAT_VERSION`
(`crates/qdb-core/src/model.rs`); readers refuse objects with a newer version.

## Name escaping

Library, symbol and snapshot names are escaped into keys: bytes `[a-z0-9_-]` pass through,
every other byte of the UTF-8 encoding becomes `%XX` (upper-case hex). Upper-case letters are
escaped too, so `AAPL` and `aapl` never collide on case-insensitive filesystems. Names must
be 1–255 bytes with no control characters. `_qdb` is reserved as a library name.

## Keys

| Key | Content | Mutability |
|---|---|---|
| `_qdb/libraries/{lib}` | `LibraryConfig` | created once |
| `{lib}/symbols/{sym}` | symbol name (UTF-8); its presence lists the symbol | overwritten |
| `{lib}/versions/{sym}/{version:020}` | `VersionRecord` | created once (atomic create) |
| `{lib}/index/{sym}/{uuid}` | `IndexRecord` | immutable |
| `{lib}/data/{sym}/{uuid}` | Arrow IPC or Parquet file (one segment) | immutable |
| `{lib}/snapshots/{snap}` | `SnapshotRecord` | created once |

`{lib}`, `{sym}` and `{snap}` are escaped names. Version numbers are zero-padded so keys sort
numerically. The latest version is the highest-numbered version key.

## Objects

### LibraryConfig

```json
{"format_version": 1, "name": "research",
 "options": {"rows_per_segment": 100000, "columns_per_segment": 127, "compression": "lz4"}}
```

`compression` is `lz4`, `zstd` or `none`. It is a preference, applied per segment:

- An IPC segment uses it as Arrow IPC body compression, unless its compressed size would not
  be at least 10% smaller than its raw size; then it is stored uncompressed. Each IPC batch
  records its own codec, so readers handle both.
- With `lz4` or `zstd`, a segment is stored as Parquet instead (`LZ4_RAW` or `ZSTD` pages;
  writers use zstd level 3, as for IPC) when that is at least 10% smaller than the IPC file
  (with `lz4`, segments whose Parquet size is already ≤65% of the LZ4-sampled IPC estimate skip
  the throwaway IPC encode). Parquet is tried when a column has at most a quarter as many
  distinct values as non-null values, or a quarter or more nulls: its dictionary, run-length and
  bit-packed encodings store such columns far below what byte-level compression of Arrow buffers
  reaches. With `none`, segments are always IPC.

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
- `encoding` (format version 3 only, optional): `"parquet"` for a Parquet segment file.
  Absent means Arrow IPC. An index object with any Parquet segment has `format_version: 3`
  (it may also contain windows); older readers reject it. Readers identify the container by
  the file's magic bytes (`PAR1` / `ARROW1`).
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

The index column (if any) followed by the group's columns, in schema order, as either:

- an Arrow IPC **file** holding one record batch. Its schema carries no schema-level
  metadata; or
- a Parquet file with one row group and the Arrow schema embedded (`ARROW:schema`
  key-value metadata), so types restore exactly. Dictionary encoding is enabled only for
  columns where it pays (see `compression`); no statistics are written. Columns of types
  Parquet cannot store or restore exactly (e.g. `interval[month_day_nano]`) keep their
  segment in IPC.

### SnapshotRecord

```json
{"format_version": 1, "name": "eod", "created_ns": 1730000000000000000,
 "metadata": "<base64>", "versions": [<VersionRecord>, ...]}
```
