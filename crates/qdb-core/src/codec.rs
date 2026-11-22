//! Arrow IPC encoding of schemas and segments.

use std::io::Cursor;
use std::sync::Arc;

use arrow_array::{
    ArrayRef, BooleanArray, RecordBatch, RecordBatchOptions, RecordBatchReader, make_array,
};
use arrow_buffer::Buffer;
use arrow_data::ArrayData;
use arrow_data::transform::MutableArrayData;
use arrow_ipc::CompressionType;
use arrow_ipc::convert::try_fb_to_schema;
use arrow_ipc::reader::{FileDecoder, StreamReader, read_footer_length};
use arrow_ipc::root_as_footer;
use arrow_ipc::writer::{FileWriter, IpcWriteOptions, StreamWriter};
use arrow_schema::{DataType, Field, FieldRef, Schema, SchemaRef};
use bytes::Bytes;
#[cfg(test)]
use parquet::arrow::ArrowWriter;
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::{
    ArrowReaderMetadata, ArrowReaderOptions, ParquetRecordBatchReaderBuilder, RowSelection,
    RowSelector,
};
use parquet::basic::Encoding;
#[cfg(test)]
use parquet::basic::{Compression as ParquetCompression, ZstdLevel};
#[cfg(test)]
use parquet::file::properties::{EnabledStatistics, WriterProperties};
#[cfg(test)]
use parquet::schema::types::ColumnPath;

use crate::error::{QdbError, Result};
use crate::model::{Compression, SegmentEncoding};

pub fn encode_schema(schema: &Schema) -> Result<Vec<u8>> {
    let mut buf = Vec::new();
    let mut writer = StreamWriter::try_new(&mut buf, schema)?;
    writer.finish()?;
    drop(writer);
    Ok(buf)
}

pub fn decode_schema(key: &str, bytes: &[u8]) -> Result<SchemaRef> {
    let reader =
        StreamReader::try_new(Cursor::new(bytes), None).map_err(|e| QdbError::corrupt(key, e))?;
    Ok(reader.schema())
}

/// Segments whose compressed size is above this share of their raw size are stored
/// uncompressed: decoding them is then free, at a small cost in space.
const MIN_COMPRESSION_SAVING: f64 = 0.10;

/// Minimum saving over uncompressed IPC required to store a segment in `QDB4` columnar format.
const MIN_COLUMNAR_SAVING: f64 = 0.05;

/// zstd level for Parquet segments (used when encoding Parquet in tests / compatibility paths).
#[cfg(test)]
const PARQUET_ZSTD_LEVEL: i32 = 3;

/// Encoded segment ready to write to storage: either materialized bytes or an uncompressed IPC
/// batch that can stream directly into reserved storage space (e.g. LMDB `MDB_RESERVE`).
pub enum EncodedSegment {
    Bytes(Bytes, SegmentEncoding),
    UncompressedIpc { batch: RecordBatch, len: usize },
}

impl EncodedSegment {
    pub fn encoding(&self) -> SegmentEncoding {
        match self {
            Self::Bytes(_, enc) => *enc,
            Self::UncompressedIpc { .. } => SegmentEncoding::Ipc,
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Self::Bytes(b, _) => b.len(),
            Self::UncompressedIpc { len, .. } => *len,
        }
    }
}

/// Encode a segment with `compression` as Arrow IPC, or as Parquet when that is smaller (see
/// `compression` in `docs/FORMAT.md`).
#[cfg(test)]
pub fn encode_segment(
    batch: &RecordBatch,
    compression: Compression,
) -> Result<(Bytes, SegmentEncoding)> {
    match encode_segment_for_write(batch, compression, false)? {
        EncodedSegment::Bytes(b, enc) => Ok((b, enc)),
        EncodedSegment::UncompressedIpc { batch, .. } => Ok((
            encode_batch(&batch, Compression::None)?,
            SegmentEncoding::Ipc,
        )),
    }
}

/// Apply physical narrowing (`LargeUtf8 -> Utf8`, `LargeBinary -> Binary`) to a segment batch
/// before Arrow IPC encoding (Parquet stores `Utf8` and `LargeUtf8` identically on disk, so
/// Parquet segments skip this copy).
fn to_physical_batch(batch: &RecordBatch) -> Result<RecordBatch> {
    let schema = batch.schema();
    let needs_narrow = schema
        .fields()
        .iter()
        .any(|f| matches!(f.data_type(), DataType::LargeUtf8 | DataType::LargeBinary));
    if !needs_narrow {
        return Ok(batch.clone());
    }
    let mut fields = Vec::with_capacity(batch.num_columns());
    let mut arrays = Vec::with_capacity(batch.num_columns());
    for (field, col) in schema.fields().iter().zip(batch.columns()) {
        let (f, a) = crate::frame::physical(field, col)?;
        fields.push(f);
        arrays.push(a);
    }
    Ok(RecordBatch::try_new_with_options(
        crate::frame::bare_schema(fields),
        arrays,
        &RecordBatchOptions::new().with_row_count(Some(batch.num_rows())),
    )?)
}

/// Encode a segment for writing. When `streaming` is true and the chosen encoding is uncompressed
/// IPC, returns [`EncodedSegment::UncompressedIpc`] with its exact serialized byte length so the
/// storage backend can stream directly into reserved space without an intermediate buffer copy.
pub fn encode_segment_for_write(
    batch: &RecordBatch,
    compression: Compression,
    streaming: bool,
) -> Result<EncodedSegment> {
    let raw_ipc = |phys: &RecordBatch| -> Result<EncodedSegment> {
        if streaming {
            Ok(EncodedSegment::UncompressedIpc {
                len: ipc_uncompressed_size(phys)?,
                batch: phys.clone(),
            })
        } else {
            Ok(EncodedSegment::Bytes(
                encode_batch(phys, Compression::None)?,
                SegmentEncoding::Ipc,
            ))
        }
    };
    if compression == Compression::None {
        let phys = to_physical_batch(batch)?;
        return raw_ipc(&phys);
    }

    // Try native QDB4 columnar encoding first: per-column codecs (Linear, FOR/Delta bitpacking,
    // ALP/ALPRD floats, sparse sentinels, dictionaries, prefix-delta strings) beat both IPC and
    // Parquet on size while preserving fast O(1) projection, windowing, and range reads.
    // Errors or oversized columns fall back cleanly to Arrow IPC.
    let raw_est = narrowed_raw_size(batch);
    let qdb4 = match crate::columnar::encode_segment(batch, compression) {
        Ok(Some(b)) if (b.len() as f64) <= raw_est as f64 * (1.0 - MIN_COLUMNAR_SAVING) => Some(b),
        Ok(_) | Err(_) => None,
    };
    if let Some(col_bytes) = qdb4 {
        // When a quick LZ4 sample predicts compressed IPC might beat QDB4 (e.g. forward-filled
        // floats with short runs or mostly-RAW nested columns), compare against compressed IPC and
        // keep whichever is smaller.
        let ipc_est = raw_est as f64 * (1.0 - predicted_saving(batch));
        if (col_bytes.len() as f64) <= ipc_est * 0.95 {
            return Ok(EncodedSegment::Bytes(col_bytes, SegmentEncoding::Columnar));
        }
        let phys = to_physical_batch(batch)?;
        let ipc = encode_batch(&phys, compression)?;
        if ipc.len() < col_bytes.len() {
            return Ok(EncodedSegment::Bytes(ipc, SegmentEncoding::Ipc));
        }
        return Ok(EncodedSegment::Bytes(col_bytes, SegmentEncoding::Columnar));
    }

    // Incompressible or tiny segment: keep IPC (compressed only if it beats the 10% threshold,
    // otherwise uncompressed zero-copy IPC).
    let phys = to_physical_batch(batch)?;
    if predicted_saving(&phys) < MIN_COMPRESSION_SAVING {
        return raw_ipc(&phys);
    }
    let compressed = encode_batch(&phys, compression)?;
    if (compressed.len() as f64) > raw_size(&phys) as f64 * (1.0 - MIN_COMPRESSION_SAVING) {
        return raw_ipc(&phys);
    }
    Ok(EncodedSegment::Bytes(compressed, SegmentEncoding::Ipc))
}

#[cfg(test)]
fn encode_ipc_segment(batch: &RecordBatch, compression: Compression) -> Result<Bytes> {
    // Skip the full compression pass when a sample says it would not pay off.
    if predicted_saving(batch) < MIN_COMPRESSION_SAVING {
        return encode_batch(batch, Compression::None);
    }
    let compressed = encode_batch(batch, compression)?;
    if (compressed.len() as f64) > raw_size(batch) as f64 * (1.0 - MIN_COMPRESSION_SAVING) {
        return encode_batch(batch, Compression::None);
    }
    Ok(compressed)
}

/// Encode a segment as a Parquet file with one row group and the Arrow schema embedded,
/// without statistics. `dictionary[i] == Some(false)` disables dictionary encoding of column
/// `i`. `None` for types Parquet cannot store or restore exactly.
#[cfg(test)]
fn encode_parquet(
    batch: &RecordBatch,
    compression: Compression,
    dictionary: &[Option<bool>],
) -> Option<Bytes> {
    let codec = match compression {
        Compression::Lz4 => ParquetCompression::LZ4_RAW,
        Compression::Zstd => ParquetCompression::ZSTD(ZstdLevel::try_new(PARQUET_ZSTD_LEVEL).ok()?),
        Compression::None => ParquetCompression::UNCOMPRESSED,
    };
    let rows = batch.num_rows().max(1);
    let raw = raw_size(batch);
    // Write one data page per normal segment (up to 100k rows / 16 MiB raw) instead of slicing
    // into micro-batches, while capping page rows for very wide/large-string segments so
    // `data_page_size_limit(8 MiB)` remains effective.
    let page_rows = if raw <= (16 << 20) {
        rows.min(100_000)
    } else {
        let per_row = (raw / rows).max(1);
        ((8 << 20) / per_row).clamp(1024, 100_000)
    };
    let mut props = WriterProperties::builder()
        .set_compression(codec)
        .set_statistics_enabled(EnabledStatistics::None)
        .set_max_row_group_row_count(Some(rows))
        .set_write_batch_size(page_rows)
        .set_data_page_row_count_limit(page_rows)
        .set_data_page_size_limit(8 << 20);
    for (field, dict) in batch.schema().fields().iter().zip(dictionary) {
        if *dict == Some(false) {
            let path = ColumnPath::new(vec![field.name().clone()]);
            props = props.set_column_dictionary_enabled(path, false);
        }
    }
    let mut buf = Vec::with_capacity(raw_size(batch) / 2 + (64 << 10));
    let mut writer = ArrowWriter::try_new(&mut buf, batch.schema(), Some(props.build())).ok()?;
    writer.write(batch).ok()?;
    writer.close().ok()?;
    let bytes = Bytes::from(buf);
    // Only keep files whose footer restores the input's types (no data is decoded).
    let back = ParquetRecordBatchReaderBuilder::try_new(bytes.clone()).ok()?;
    (back.schema().fields() == batch.schema().fields()).then_some(bytes)
}

/// 262,144-bit (32 KiB, L1-resident) pigeonhole bitset for fast exact rejection of
/// high-cardinality columns in [`dictionary_pays_with`].
#[cfg(test)]
const DICT_BITSET_WORDS: usize = 4096;
#[cfg(test)]
const DICT_BITSET_MAX_LIMIT: usize = 180_000;

#[cfg(test)]
#[inline]
fn hash_u64_to_18(v: u64) -> usize {
    // Mix both high bits (IEEE-754 sign/exponent/high mantissa) and low bits (integers).
    let x = (v ^ (v >> 32)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (x >> 46) as usize
}

/// Mark `bit` in `bits` and increment `seen` if newly set; returns `true` once `seen > limit`.
#[cfg(test)]
#[inline]
fn bitset_mark(bits: &mut [u64], bit: usize, seen: &mut usize, limit: usize) -> bool {
    let word = &mut bits[bit >> 6];
    let mask = 1u64 << (bit & 63);
    if (*word & mask) == 0 {
        *word |= mask;
        *seen += 1;
        return *seen > limit;
    }
    false
}

/// Whether dictionary encoding shrinks a flat column: distinct values are at most a quarter of
/// the non-null values. Parquet's writer only drops a dictionary past its page limit, which a
/// segment of unique values never reaches. `None` for types that are not counted.
#[cfg(test)]
fn dictionary_pays_with(column: &ArrayRef, bits: &mut [u64]) -> Option<bool> {
    use arrow_array::Array;
    use arrow_array::cast::AsArray;
    use arrow_schema::DataType;

    fn few_distinct_bytes<'a>(
        mut values: impl Iterator<Item = &'a [u8]>,
        limit: usize,
        cap: usize,
    ) -> bool {
        let mut seen = ahash::AHashSet::with_capacity(cap);
        values.all(|v| !(seen.insert(v) && seen.len() > limit))
    }

    fn few_distinct_u64(
        values: impl Iterator<Item = u64> + Clone,
        limit: usize,
        bits: &mut [u64],
    ) -> bool {
        let mut cap = 0;
        if limit < DICT_BITSET_MAX_LIMIT {
            bits.fill(0);
            let mut seen = 0usize;
            for v in values.clone() {
                if bitset_mark(bits, hash_u64_to_18(v), &mut seen, limit) {
                    // By the pigeonhole principle, distinct values >= set bits > limit.
                    return false;
                }
            }
            // Probabilistic early-accept heuristic: when set bits are at most half the limit
            // on a large column (low fill of 262k bits), skip the exact second pass.
            if limit >= 256 && seen * 2 <= limit {
                return true;
            }
            cap = seen;
        }
        let mut exact = ahash::AHashSet::with_capacity(cap);
        for v in values {
            if exact.insert(v) && exact.len() > limit {
                return false;
            }
        }
        true
    }

    fn few_distinct_str_or_bin<'a>(
        values: impl Iterator<Item = &'a [u8]> + Clone,
        non_null: usize,
        limit: usize,
        bits: &mut [u64],
    ) -> bool {
        let mut cap = 0;
        if limit < DICT_BITSET_MAX_LIMIT && non_null > 512 {
            bits.fill(0);
            let state = ahash::RandomState::with_seeds(1, 2, 3, 4);
            let mut seen = 0usize;
            for v in values.clone() {
                let bit = (state.hash_one(v) >> 46) as usize;
                if bitset_mark(bits, bit, &mut seen, limit) {
                    return false;
                }
            }
            if limit >= 256 && seen * 2 <= limit {
                return true;
            }
            cap = seen;
        }
        few_distinct_bytes(values, limit, cap)
    }

    let len = column.len();
    let null_count = column.null_count();
    let non_null = len - null_count;
    let limit = non_null / 4;
    if non_null == 0 {
        return Some(true);
    }
    Some(match column.data_type() {
        DataType::Utf8 => {
            let a = column.as_string::<i32>();
            if null_count == 0 {
                few_distinct_str_or_bin(
                    (0..len).map(|i| a.value(i).as_bytes()),
                    non_null,
                    limit,
                    bits,
                )
            } else {
                few_distinct_str_or_bin(
                    (0..len)
                        .filter(|&i| a.is_valid(i))
                        .map(|i| a.value(i).as_bytes()),
                    non_null,
                    limit,
                    bits,
                )
            }
        }
        DataType::LargeUtf8 => {
            let a = column.as_string::<i64>();
            if null_count == 0 {
                few_distinct_str_or_bin(
                    (0..len).map(|i| a.value(i).as_bytes()),
                    non_null,
                    limit,
                    bits,
                )
            } else {
                few_distinct_str_or_bin(
                    (0..len)
                        .filter(|&i| a.is_valid(i))
                        .map(|i| a.value(i).as_bytes()),
                    non_null,
                    limit,
                    bits,
                )
            }
        }
        DataType::Binary => {
            let a = column.as_binary::<i32>();
            if null_count == 0 {
                few_distinct_str_or_bin((0..len).map(|i| a.value(i)), non_null, limit, bits)
            } else {
                few_distinct_str_or_bin(
                    (0..len).filter(|&i| a.is_valid(i)).map(|i| a.value(i)),
                    non_null,
                    limit,
                    bits,
                )
            }
        }
        DataType::LargeBinary => {
            let a = column.as_binary::<i64>();
            if null_count == 0 {
                few_distinct_str_or_bin((0..len).map(|i| a.value(i)), non_null, limit, bits)
            } else {
                few_distinct_str_or_bin(
                    (0..len).filter(|&i| a.is_valid(i)).map(|i| a.value(i)),
                    non_null,
                    limit,
                    bits,
                )
            }
        }
        dt => {
            let width = dt.primitive_width()?;
            let data = column.to_data();
            let bytes =
                &data.buffers()[0].as_slice()[data.offset() * width..(data.offset() + len) * width];
            match width {
                1 => {
                    if limit >= 256 {
                        return Some(true);
                    }
                    let mut seen_bits = [0u64; 4];
                    let mut seen = 0usize;
                    for (i, &b) in bytes.iter().enumerate() {
                        if null_count > 0 && !column.is_valid(i) {
                            continue;
                        }
                        if bitset_mark(&mut seen_bits, b as usize, &mut seen, limit) {
                            return Some(false);
                        }
                    }
                    true
                }
                2 => {
                    // Direct 65,536-bit exact lookup in the first 1024 words of `bits`.
                    let words = &mut bits[..1024];
                    words.fill(0);
                    let mut seen = 0usize;
                    for (i, &chunk) in bytes.as_chunks::<2>().0.iter().enumerate() {
                        if null_count > 0 && !column.is_valid(i) {
                            continue;
                        }
                        let v = u16::from_ne_bytes(chunk) as usize;
                        if bitset_mark(words, v, &mut seen, limit) {
                            return Some(false);
                        }
                    }
                    true
                }
                4 => {
                    let chunks = bytes.as_chunks::<4>().0;
                    if null_count == 0 {
                        let iter = chunks.iter().map(|&c| u64::from(u32::from_ne_bytes(c)));
                        few_distinct_u64(iter, limit, bits)
                    } else {
                        let iter = chunks
                            .iter()
                            .enumerate()
                            .filter(|&(i, _)| column.is_valid(i))
                            .map(|(_, &c)| u64::from(u32::from_ne_bytes(c)));
                        few_distinct_u64(iter, limit, bits)
                    }
                }
                8 => {
                    let chunks = bytes.as_chunks::<8>().0;
                    // Fast exact monotonic pass for sorted timestamps (the index column): O(n)
                    // with zero memory writes.
                    if null_count == 0 && matches!(dt, DataType::Timestamp(..)) {
                        if limit == 0 {
                            return Some(false);
                        }
                        let mut iter = chunks.iter();
                        if let Some(&first) = iter.next() {
                            let mut prev = i64::from_ne_bytes(first);
                            let mut distinct = 1usize;
                            let mut monotonic = true;
                            for &c in iter {
                                let cur = i64::from_ne_bytes(c);
                                if cur < prev {
                                    monotonic = false;
                                    break;
                                }
                                if cur != prev {
                                    distinct += 1;
                                    if distinct > limit {
                                        return Some(false);
                                    }
                                    prev = cur;
                                }
                            }
                            if monotonic {
                                return Some(true);
                            }
                        }
                    }
                    if null_count == 0 {
                        let iter = chunks.iter().map(|&c| u64::from_ne_bytes(c));
                        few_distinct_u64(iter, limit, bits)
                    } else {
                        let iter = chunks
                            .iter()
                            .enumerate()
                            .filter(|&(i, _)| column.is_valid(i))
                            .map(|(_, &c)| u64::from_ne_bytes(c));
                        few_distinct_u64(iter, limit, bits)
                    }
                }
                _ => {
                    let valid = (0..len).filter(|&i| column.is_valid(i));
                    few_distinct_bytes(valid.map(|i| &bytes[i * width..(i + 1) * width]), limit, 0)
                }
            }
        }
    })
}

/// Whether `bytes` is a Parquet file rather than an Arrow IPC file (which starts `ARROW1`).
pub fn is_parquet(bytes: &[u8]) -> bool {
    bytes.len() >= 12 && bytes.starts_with(b"PAR1") && bytes.ends_with(b"PAR1")
}

/// Whether `bytes` is a `QDB4` native columnar segment.
pub fn is_columnar(bytes: &[u8]) -> bool {
    crate::columnar::is_columnar(bytes)
}

/// Number of rows declared in a `QDB4` columnar segment header, if valid.
pub fn columnar_num_rows(bytes: &[u8]) -> Option<usize> {
    if is_columnar(bytes) {
        Some(u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize)
    } else {
        None
    }
}

/// Two-phase filtered decode on a `QDB4` native columnar segment.
#[allow(clippy::too_many_arguments)]
pub fn decode_columnar_filtered(
    key: &str,
    bytes: &[u8],
    cols: &[usize],
    target_types: &[DataType],
    output_dict_positions: &[usize],
    window: Option<(usize, usize)>,
    filter_cols: &[usize],
    filter_target_types: &[DataType],
    filter_dict_positions: &[usize],
    eval_mask: &(dyn Fn(&RecordBatch) -> Result<BooleanArray> + Sync),
) -> Result<RecordBatch> {
    crate::columnar::decode_segment_filtered(
        key,
        bytes,
        cols,
        target_types,
        output_dict_positions,
        window,
        filter_cols,
        filter_target_types,
        filter_dict_positions,
        eval_mask,
    )
}

/// Per-column decode hints for Parquet segments.
#[derive(Clone, Default)]
pub struct DecodeHints<'a> {
    /// Target Arrow types for each projected column (same length as `projection`). Allows Parquet
    /// to decode `Utf8 -> LargeUtf8` / `Binary -> LargeBinary` directly instead of casting later.
    pub target_types: Option<&'a [DataType]>,
    /// Indices into `projection` (`0..projection.len()`) that may stay dictionary-encoded
    /// (`Dictionary(Int32, Utf8)`) when stored with a dictionary page in Parquet.
    pub dict_positions: &'a [usize],
}

/// Apply compatible target-type and dictionary-preservation overrides to Parquet reader metadata
/// without reparsing the footer.
fn override_parquet_metadata(
    key: &str,
    meta: ArrowReaderMetadata,
    projection: &[usize],
    hints: &DecodeHints<'_>,
) -> Result<ArrowReaderMetadata> {
    let corrupt = |e: &dyn std::fmt::Display| QdbError::corrupt(key, e);
    let orig = meta.schema();
    let pq_schema = meta.parquet_schema();
    let flat_leaves = pq_schema.num_columns() == orig.fields().len()
        && orig.fields().iter().all(|f| !f.data_type().is_nested())
        && meta.metadata().num_row_groups() == 1;
    let mut fields: Option<Vec<FieldRef>> = None;

    for (pos, &col) in projection.iter().enumerate() {
        let field = orig.field(col);
        let col_chunk = flat_leaves.then(|| meta.metadata().row_group(0).column(col));
        let all_pages_dict = col_chunk.is_some_and(|cc| {
            cc.dictionary_page_offset().is_some()
                && cc.page_encoding_stats_mask().is_some_and(|mask| {
                    mask.is_only(Encoding::RLE_DICTIONARY)
                        || mask.is_only(Encoding::PLAIN_DICTIONARY)
                })
        });
        let want_dict = hints.dict_positions.contains(&pos)
            && all_pages_dict
            && matches!(field.data_type(), DataType::Utf8 | DataType::LargeUtf8);
        let replacement = if want_dict {
            Some(DataType::Dictionary(
                Box::new(DataType::Int32),
                Box::new(DataType::Utf8),
            ))
        } else if let Some(target) = hints.target_types.and_then(|t| t.get(pos)) {
            match (field.data_type(), target) {
                (DataType::Utf8, DataType::LargeUtf8) => Some(DataType::LargeUtf8),
                (DataType::Binary, DataType::LargeBinary) => Some(DataType::LargeBinary),
                _ => None,
            }
        } else {
            None
        };
        if let Some(dt) = replacement {
            let list = fields.get_or_insert_with(|| orig.fields().iter().cloned().collect());
            list[col] = Arc::new(field.as_ref().clone().with_data_type(dt));
        }
    }

    let Some(fields) = fields else {
        return Ok(meta);
    };
    let supplied = Arc::new(Schema::new_with_metadata(fields, orig.metadata().clone()));
    ArrowReaderMetadata::try_new(
        meta.metadata().clone(),
        ArrowReaderOptions::new().with_schema(supplied),
    )
    .map_err(|e| corrupt(&e))
}

fn read_parquet_with(
    key: &str,
    bytes: Bytes,
    meta: ArrowReaderMetadata,
    projection: Option<Vec<usize>>,
    selection: Option<RowSelection>,
    batch_size: usize,
) -> Result<RecordBatch> {
    let corrupt = |e: &dyn std::fmt::Display| QdbError::corrupt(key, e);
    let mut builder = ParquetRecordBatchReaderBuilder::new_with_metadata(bytes, meta);
    if let Some(p) = projection {
        if let Some(&bad) = p.iter().find(|&&i| i >= builder.schema().fields().len()) {
            return Err(corrupt(&format!("column {bad} outside the segment")));
        }
        let mask = ProjectionMask::roots(builder.parquet_schema(), p);
        builder = builder.with_projection(mask);
    }
    if let Some(sel) = selection {
        builder = builder.with_row_selection(sel);
    }
    let reader = builder
        .with_batch_size(batch_size.max(1))
        .build()
        .map_err(|e| corrupt(&e))?;
    let schema = reader.schema();
    let batches = reader
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|e| corrupt(&e))?;
    one_batch(&schema, batches)
}

fn decode_parquet(
    key: &str,
    bytes: Bytes,
    projection: Option<Vec<usize>>,
    hints: &DecodeHints<'_>,
) -> Result<RecordBatch> {
    let corrupt = |e: &dyn std::fmt::Display| QdbError::corrupt(key, e);
    let meta =
        ArrowReaderMetadata::load(&bytes, ArrowReaderOptions::new()).map_err(|e| corrupt(&e))?;
    let rows =
        usize::try_from(meta.metadata().file_metadata().num_rows()).map_err(|e| corrupt(&e))?;
    let meta = match &projection {
        Some(p) => {
            if let Some(&bad) = p.iter().find(|&&i| i >= meta.schema().fields().len()) {
                return Err(corrupt(&format!("column {bad} outside the segment")));
            }
            override_parquet_metadata(key, meta, p, hints)?
        }
        None => meta,
    };
    read_parquet_with(key, bytes, meta, projection, None, rows)
}

/// Build a `RowSelection` covering `window` (if any), validating it against `total_rows`.
fn window_selection(
    key: &str,
    total_rows: usize,
    window: Option<(usize, usize)>,
) -> Result<Option<RowSelection>> {
    let Some((first, rows)) = window else {
        return Ok(None);
    };
    if first.checked_add(rows).is_none_or(|end| end > total_rows) {
        return Err(QdbError::corrupt(key, "row window outside the segment"));
    }
    let mut selectors = Vec::with_capacity(3);
    if first > 0 {
        selectors.push(RowSelector::skip(first));
    }
    selectors.push(RowSelector::select(rows));
    let tail = total_rows - first - rows;
    if tail > 0 {
        selectors.push(RowSelector::skip(tail));
    }
    Ok(Some(RowSelection::from(selectors)))
}

/// Two-phase Parquet decode with late materialization for a leading filter:
/// 1. Decode only `filter_cols` (preserving dictionaries where allowed) over `window`.
/// 2. Evaluate `eval_mask` to obtain the surviving rows.
/// 3. Decode only `cols \ filter_cols` using `RowSelection` so rejected rows are skipped.
#[allow(clippy::too_many_arguments)]
pub fn decode_parquet_filtered(
    key: &str,
    bytes: Bytes,
    cols: &[usize],
    target_types: &[DataType],
    output_dict_positions: &[usize],
    window: Option<(usize, usize)>,
    filter_cols: &[usize],
    filter_target_types: &[DataType],
    filter_dict_positions: &[usize],
    eval_mask: &(dyn Fn(&RecordBatch) -> Result<BooleanArray> + Sync),
) -> Result<RecordBatch> {
    let corrupt = |e: &dyn std::fmt::Display| QdbError::corrupt(key, e);
    if cols.len() != target_types.len() || filter_cols.len() != filter_target_types.len() {
        return Err(QdbError::invalid(
            "decode_parquet_filtered target_types length must match cols",
        ));
    }
    let base_meta =
        ArrowReaderMetadata::load(&bytes, ArrowReaderOptions::new()).map_err(|e| corrupt(&e))?;
    let n_fields = base_meta.schema().fields().len();
    for (label, list) in [("cols", cols), ("filter_cols", filter_cols)] {
        if let Some(&bad) = list.iter().find(|&&i| i >= n_fields) {
            return Err(corrupt(&format!("column {bad} outside the segment")));
        }
        if list.windows(2).any(|w| w[0] >= w[1]) {
            return Err(QdbError::invalid(format!(
                "decode_parquet_filtered requires strictly increasing {label}"
            )));
        }
    }
    let total_rows = usize::try_from(base_meta.metadata().file_metadata().num_rows())
        .map_err(|e| corrupt(&e))?;
    let win_sel = window_selection(key, total_rows, window)?;
    let win_rows = window.map_or(total_rows, |(_, r)| r);

    // Phase 1: decode only the filter columns.
    let p1_hints = DecodeHints {
        target_types: Some(filter_target_types),
        dict_positions: filter_dict_positions,
    };
    let p1_meta = override_parquet_metadata(key, base_meta.clone(), filter_cols, &p1_hints)?;
    let mut p1_batch = read_parquet_with(
        key,
        bytes.clone(),
        p1_meta,
        Some(filter_cols.to_vec()),
        win_sel,
        win_rows,
    )?;
    // Cast any non-dict schema-evolved columns (e.g. Null -> target) before evaluating filter.
    let mut cast_cols: Option<Vec<ArrayRef>> = None;
    for (i, want) in filter_target_types.iter().enumerate() {
        let col = p1_batch.column(i);
        if col.data_type() != want && !matches!(col.data_type(), DataType::Dictionary(..)) {
            let list = cast_cols.get_or_insert_with(|| p1_batch.columns().to_vec());
            list[i] = arrow_cast::cast(col, want)?;
        }
    }
    if let Some(columns) = cast_cols {
        let fields: Vec<FieldRef> = p1_batch
            .schema()
            .fields()
            .iter()
            .zip(&columns)
            .map(|(f, c)| Arc::new(f.as_ref().clone().with_data_type(c.data_type().clone())))
            .collect();
        p1_batch = RecordBatch::try_new_with_options(
            Arc::new(Schema::new(fields)),
            columns,
            &RecordBatchOptions::new().with_row_count(Some(p1_batch.num_rows())),
        )?;
    }

    let mask = eval_mask(&p1_batch)?;
    // `RowSelection::from_filters` requires a mask with no nulls (null = false).
    let mask = if arrow_array::Array::null_count(&mask) > 0 {
        arrow_select::filter::prep_null_mask_filter(&mask)
    } else {
        mask
    };
    let kept = mask.true_count();
    let orig_schema = base_meta.schema();
    if kept == 0 {
        let fields: Vec<FieldRef> = cols
            .iter()
            .zip(target_types)
            .map(|(&c, dt)| Arc::new(Field::new(orig_schema.field(c).name(), dt.clone(), true)))
            .collect();
        return Ok(RecordBatch::new_empty(Arc::new(Schema::new(fields))));
    }

    // Filter already-decoded columns that are also requested in `cols`.
    let mut p1_filtered: Vec<Option<ArrayRef>> = vec![None; filter_cols.len()];
    for (idx, &fc) in filter_cols.iter().enumerate() {
        if let Some(out_pos) = cols.iter().position(|&c| c == fc) {
            let filtered = if kept == p1_batch.num_rows() {
                p1_batch.column(idx).clone()
            } else {
                arrow_select::filter::filter(p1_batch.column(idx).as_ref(), &mask)?
            };
            let want = &target_types[out_pos];
            let keep_dict = output_dict_positions.contains(&out_pos)
                && matches!(filtered.data_type(), DataType::Dictionary(..));
            p1_filtered[idx] = Some(if keep_dict || filtered.data_type() == want {
                filtered
            } else {
                arrow_cast::cast(&filtered, want)?
            });
        }
    }
    drop(p1_batch);

    // Phase 2: decode only the remaining columns for surviving rows.
    let mut rem_cols = Vec::new();
    let mut rem_targets = Vec::new();
    let mut rem_dict_positions = Vec::new();
    for (out_pos, (&c, dt)) in cols.iter().zip(target_types).enumerate() {
        if !filter_cols.contains(&c) {
            if output_dict_positions.contains(&out_pos) {
                rem_dict_positions.push(rem_cols.len());
            }
            rem_cols.push(c);
            rem_targets.push(dt.clone());
        }
    }
    let p2_batch = if rem_cols.is_empty() {
        None
    } else {
        let p2_sel = if kept == win_rows {
            window_selection(key, total_rows, window)?
        } else {
            let inner = RowSelection::from_filters(&[mask]);
            if let Some((first, rows)) = window {
                let mut sels = Vec::new();
                if first > 0 {
                    sels.push(RowSelector::skip(first));
                }
                sels.extend(inner.iter().copied());
                let tail = total_rows - first - rows;
                if tail > 0 {
                    sels.push(RowSelector::skip(tail));
                }
                Some(RowSelection::from(sels))
            } else {
                Some(inner)
            }
        };
        let p2_hints = DecodeHints {
            target_types: Some(&rem_targets),
            dict_positions: &rem_dict_positions,
        };
        let p2_meta = override_parquet_metadata(key, base_meta.clone(), &rem_cols, &p2_hints)?;
        Some(read_parquet_with(
            key,
            bytes,
            p2_meta,
            Some(rem_cols.clone()),
            p2_sel,
            kept,
        )?)
    };

    // Assemble columns in `cols` order, casting any schema-evolved column to `target_types`.
    let mut out_fields = Vec::with_capacity(cols.len());
    let mut out_cols = Vec::with_capacity(cols.len());
    for (out_pos, (&c, want)) in cols.iter().zip(target_types).enumerate() {
        let arr = if let Some(idx) = filter_cols.iter().position(|&fc| fc == c) {
            p1_filtered[idx].take().expect("filtered above")
        } else {
            let idx = rem_cols
                .iter()
                .position(|&rc| rc == c)
                .expect("in rem_cols");
            let arr = p2_batch.as_ref().expect("phase 2").column(idx).clone();
            let keep_dict = output_dict_positions.contains(&out_pos)
                && matches!(arr.data_type(), DataType::Dictionary(..));
            if keep_dict || arr.data_type() == want {
                arr
            } else {
                arrow_cast::cast(&arr, want)?
            }
        };
        out_fields.push(Arc::new(Field::new(
            orig_schema.field(c).name(),
            arr.data_type().clone(),
            true,
        )));
        out_cols.push(arr);
    }
    Ok(RecordBatch::try_new_with_options(
        Arc::new(Schema::new(out_fields)),
        out_cols,
        &RecordBatchOptions::new().with_row_count(Some(kept)),
    )?)
}

fn one_batch(schema: &SchemaRef, mut batches: Vec<RecordBatch>) -> Result<RecordBatch> {
    Ok(match batches.len() {
        0 => RecordBatch::new_empty(schema.clone()),
        1 => batches.pop().expect("one batch"),
        _ => arrow_select::concat::concat_batches(schema, &batches)?,
    })
}

fn raw_size(batch: &RecordBatch) -> usize {
    batch
        .columns()
        .iter()
        .map(|c| c.to_data().get_slice_memory_size().unwrap_or(0))
        .sum()
}

/// Raw buffer size adjusted for `LargeUtf8 -> Utf8` / `LargeBinary -> Binary` 32-bit offset
/// narrowing performed by `to_physical_batch` when encoding IPC.
fn narrowed_raw_size(batch: &RecordBatch) -> usize {
    let mut size = raw_size(batch);
    let offset_saving = 4usize.saturating_mul(batch.num_rows() + 1);
    for col in batch.columns() {
        if matches!(col.data_type(), DataType::LargeUtf8 | DataType::LargeBinary) {
            size = size.saturating_sub(offset_saving);
        }
    }
    size
}

/// Estimated share of bytes compression would save, from LZ4-compressing samples at the start,
/// middle and end of buffers (sampling a representative stride of columns on wide segments),
/// weighted by buffer size.
fn predicted_saving(batch: &RecordBatch) -> f64 {
    const SAMPLE: usize = 4 << 10;
    const MAX_SAMPLED_COLS: usize = 32;
    fn sample_slice(bytes: &[u8], scratch: &mut [u8], total: &mut f64, saved: &mut f64) {
        if bytes.is_empty() {
            return;
        }
        let (sampled, compressed) = if bytes.len() <= SAMPLE {
            let c = lz4_flex::block::compress_into(bytes, scratch).unwrap_or(bytes.len());
            (bytes.len(), c)
        } else {
            let mut s = 0usize;
            let mut c = 0usize;
            for start in [0, bytes.len() / 2, bytes.len().saturating_sub(SAMPLE)] {
                let sample = &bytes[start..(start + SAMPLE).min(bytes.len())];
                s += sample.len();
                c += lz4_flex::block::compress_into(sample, scratch).unwrap_or(sample.len());
            }
            (s, c)
        };
        let ratio = (compressed as f64 / sampled as f64).min(1.0);
        *total += bytes.len() as f64;
        *saved += bytes.len() as f64 * (1.0 - ratio);
    }
    fn visit(data: &ArrayData, scratch: &mut [u8], total: &mut f64, saved: &mut f64) {
        match data.data_type() {
            DataType::Utf8 | DataType::Binary if data.buffers().len() >= 2 => {
                let off_raw = data.buffers()[0].as_slice();
                let s = data.offset() * 4;
                let e = (data.offset() + data.len() + 1) * 4;
                if e <= off_raw.len() {
                    let offs = &off_raw[s..e];
                    sample_slice(offs, scratch, total, saved);
                    let first = i32::from_ne_bytes(offs[..4].try_into().expect("4 bytes")) as usize;
                    let last =
                        i32::from_ne_bytes(offs[offs.len() - 4..].try_into().expect("4 bytes"))
                            as usize;
                    let vals_raw = data.buffers()[1].as_slice();
                    if first <= last && last <= vals_raw.len() {
                        sample_slice(&vals_raw[first..last], scratch, total, saved);
                    }
                    return;
                }
            }
            DataType::LargeUtf8 | DataType::LargeBinary if data.buffers().len() >= 2 => {
                let off_raw = data.buffers()[0].as_slice();
                let s = data.offset() * 8;
                let e = (data.offset() + data.len() + 1) * 8;
                if e <= off_raw.len() {
                    let offs = &off_raw[s..e];
                    sample_slice(offs, scratch, total, saved);
                    let first = i64::from_ne_bytes(offs[..8].try_into().expect("8 bytes")) as usize;
                    let last =
                        i64::from_ne_bytes(offs[offs.len() - 8..].try_into().expect("8 bytes"))
                            as usize;
                    let vals_raw = data.buffers()[1].as_slice();
                    if first <= last && last <= vals_raw.len() {
                        sample_slice(&vals_raw[first..last], scratch, total, saved);
                    }
                    return;
                }
            }
            _ => {}
        }
        let prim_slice = data
            .data_type()
            .primitive_width()
            .map(|w| (data.offset() * w, (data.offset() + data.len()) * w));
        for (bi, buffer) in data.buffers().iter().enumerate() {
            let raw = buffer.as_slice();
            let bytes = match prim_slice {
                Some((s, e)) if bi == 0 && e <= raw.len() => &raw[s..e],
                _ => raw,
            };
            sample_slice(bytes, scratch, total, saved);
        }
        for child in data.child_data() {
            visit(child, scratch, total, saved);
        }
    }
    let mut scratch = vec![0u8; lz4_flex::block::get_maximum_output_size(SAMPLE)];
    let (mut total, mut saved) = (0.0, 0.0);
    let cols = batch.columns();
    let step = (cols.len() / MAX_SAMPLED_COLS).max(1);
    for column in cols.iter().step_by(step) {
        visit(&column.to_data(), &mut scratch, &mut total, &mut saved);
    }
    if total == 0.0 { 0.0 } else { saved / total }
}

/// Sink that only counts bytes written, used to measure exact uncompressed IPC size without
/// allocating or copying data buffers.
struct CountingWriter(usize);

impl std::io::Write for CountingWriter {
    #[inline]
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0 += buf.len();
        Ok(buf.len())
    }
    #[inline]
    fn write_all(&mut self, buf: &[u8]) -> std::io::Result<()> {
        self.0 += buf.len();
        Ok(())
    }
    #[inline]
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Exact byte length of `batch` encoded as an uncompressed Arrow IPC file.
pub fn ipc_uncompressed_size(batch: &RecordBatch) -> Result<usize> {
    let mut counter = CountingWriter(0);
    let mut writer = FileWriter::try_new_with_options(
        &mut counter,
        &batch.schema(),
        IpcWriteOptions::default(),
    )?;
    writer.write(batch)?;
    writer.finish()?;
    Ok(counter.0)
}

/// Stream `batch` as an uncompressed Arrow IPC file directly into `writer` (e.g. LMDB reserved
/// space) without materializing an intermediate buffer.
pub fn write_ipc_uncompressed(
    batch: &RecordBatch,
    writer: &mut dyn std::io::Write,
) -> std::io::Result<()> {
    let mut w =
        FileWriter::try_new_with_options(writer, &batch.schema(), IpcWriteOptions::default())
            .map_err(std::io::Error::other)?;
    w.write(batch).map_err(std::io::Error::other)?;
    w.finish().map_err(std::io::Error::other)?;
    Ok(())
}

pub fn encode_batch(batch: &RecordBatch, compression: Compression) -> Result<Bytes> {
    let codec = match compression {
        Compression::Lz4 => Some(CompressionType::LZ4_FRAME),
        Compression::Zstd => Some(CompressionType::ZSTD),
        Compression::None => None,
    };
    let options = IpcWriteOptions::default().try_with_compression(codec)?;
    // Sized up front: growing the buffer while writing re-copies the data several times.
    let mut buf = Vec::with_capacity(raw_size(batch) + (64 << 10));
    let mut writer = FileWriter::try_new_with_options(&mut buf, &batch.schema(), options)?;
    writer.write(batch)?;
    writer.finish()?;
    drop(writer);
    Ok(buf.into())
}

/// Decode a segment, optionally keeping only the given column positions and a row window
/// `(first_row, rows)`.
///
/// Arrow decodes uncompressed buffers (including ones the writer left uncompressed because
/// they did not shrink) as views into `bytes`. With `owned`, such columns are copied so the
/// result does not keep `bytes` alive, which matters when `bytes` pins storage resources
/// (an LMDB read transaction).
#[cfg(test)]
pub fn decode_batch(
    key: &str,
    bytes: Bytes,
    projection: Option<Vec<usize>>,
    owned: bool,
    window: Option<(usize, usize)>,
) -> Result<RecordBatch> {
    let (batch, input) = decode_view(key, bytes, projection)?;
    let batch = apply_window(key, &batch, window)?;
    if owned {
        copy_aliased(batch, &input)
    } else {
        Ok(batch)
    }
}

/// Decode a segment whose columns may view `bytes`; also returns the address range of
/// `bytes`, for [`copy_aliased`].
#[cfg(test)]
pub fn decode_view(
    key: &str,
    bytes: Bytes,
    projection: Option<Vec<usize>>,
) -> Result<(RecordBatch, std::ops::Range<usize>)> {
    decode_view_with(key, bytes, projection, &DecodeHints::default())
}

/// Like [`decode_view`], passing decode hints to Parquet and `QDB4` columnar segments.
#[cfg(test)]
pub fn decode_view_with(
    key: &str,
    bytes: Bytes,
    projection: Option<Vec<usize>>,
    hints: &DecodeHints<'_>,
) -> Result<(RecordBatch, std::ops::Range<usize>)> {
    decode_view_windowed(key, bytes, projection, hints, None)
}

/// Decode a segment, optionally passing `window` directly into `QDB4` columnar codecs so only
/// the requested rows are decoded. For IPC and Parquet segments, `window` is ignored here and
/// callers apply [`apply_window`] afterwards (returns `window_applied`).
pub fn decode_view_windowed(
    key: &str,
    bytes: Bytes,
    projection: Option<Vec<usize>>,
    hints: &DecodeHints<'_>,
    window: Option<(usize, usize)>,
) -> Result<(RecordBatch, std::ops::Range<usize>)> {
    let input = bytes.as_ptr() as usize..bytes.as_ptr() as usize + bytes.len();
    let batch = if is_columnar(&bytes) {
        crate::columnar::decode_segment(key, &bytes, projection.as_deref(), hints, window)?
    } else if is_parquet(&bytes) {
        decode_parquet(key, bytes, projection, hints)?
    } else {
        decode_inner(key, bytes, projection)?
    };
    Ok((batch, input))
}

/// Rows `first..first + rows` of a decoded segment (all of it for `None`).
pub fn apply_window(
    key: &str,
    batch: &RecordBatch,
    window: Option<(usize, usize)>,
) -> Result<RecordBatch> {
    match window {
        None => Ok(batch.clone()),
        Some((first, rows)) => {
            if first
                .checked_add(rows)
                .is_none_or(|end| end > batch.num_rows())
            {
                return Err(QdbError::corrupt(key, "row window outside the segment"));
            }
            Ok(batch.slice(first, rows))
        }
    }
}

/// Length of an IPC block from the (untrusted) footer fields, or `None` if they overflow or
/// are negative.
fn block_length(meta: i32, body: i64) -> Option<usize> {
    i64::from(meta)
        .checked_add(body)
        .and_then(|n| usize::try_from(n).ok())
}

/// Decode in place from `bytes`: only the projected columns' buffers are read, and
/// uncompressed buffers become views of `bytes` rather than copies.
fn decode_inner(key: &str, bytes: Bytes, projection: Option<Vec<usize>>) -> Result<RecordBatch> {
    let corrupt = |e: &dyn std::fmt::Display| QdbError::corrupt(key, e);
    let buffer = Buffer::from(bytes);
    let len = buffer.len();
    if len < 10 {
        return Err(corrupt(&"segment is too short"));
    }
    let trailer: [u8; 10] = buffer[len - 10..].try_into().expect("10 bytes");
    let footer_len = read_footer_length(trailer).map_err(|e| corrupt(&e))?;
    let footer_start = (len - 10)
        .checked_sub(footer_len)
        .ok_or_else(|| corrupt(&"invalid footer length"))?;
    let footer = root_as_footer(&buffer[footer_start..len - 10]).map_err(|e| corrupt(&e))?;
    let schema = Arc::new(
        try_fb_to_schema(footer.schema().ok_or_else(|| corrupt(&"missing schema"))?)
            .map_err(|e| corrupt(&e))?,
    );
    let mut decoder = FileDecoder::new(schema.clone(), footer.version());
    let out_schema = match &projection {
        Some(p) => Arc::new(schema.project(p)?),
        None => schema.clone(),
    };
    if let Some(p) = projection {
        decoder = decoder.with_projection(p);
    }
    let block_data = |offset: i64, meta: i32, body: i64| -> Result<Buffer> {
        let start = usize::try_from(offset).map_err(|e| corrupt(&e))?;
        let block_len = block_length(meta, body).ok_or_else(|| corrupt(&"invalid block length"))?;
        if start
            .checked_add(block_len)
            .is_none_or(|end| end > footer_start)
        {
            return Err(corrupt(&"block outside the file"));
        }
        Ok(buffer.slice_with_length(start, block_len))
    };
    for block in footer.dictionaries().iter().flatten() {
        let data = block_data(block.offset(), block.metaDataLength(), block.bodyLength())?;
        decoder
            .read_dictionary(block, &data)
            .map_err(|e| corrupt(&e))?;
    }
    let mut batches = Vec::new();
    for block in footer.recordBatches().iter().flatten() {
        let data = block_data(block.offset(), block.metaDataLength(), block.bodyLength())?;
        if let Some(batch) = decoder
            .read_record_batch(block, &data)
            .map_err(|e| corrupt(&e))?
        {
            batches.push(batch);
        }
    }
    one_batch(&out_schema, batches)
}

fn aliases_any(data: &ArrayData, ranges: &[std::ops::Range<usize>]) -> bool {
    let inside = |ptr: *const u8| {
        let ptr = ptr as usize;
        let i = ranges.partition_point(|r| r.start <= ptr);
        i > 0 && ranges[i - 1].contains(&ptr)
    };
    data.buffers().iter().any(|b| inside(b.as_ptr()))
        || data.nulls().is_some_and(|n| inside(n.buffer().as_ptr()))
        || data.child_data().iter().any(|c| aliases_any(c, ranges))
}

fn aliases(data: &ArrayData, input: &std::ops::Range<usize>) -> bool {
    aliases_any(data, std::slice::from_ref(input))
}

fn copy_data_deep(data: &ArrayData, ranges: &[std::ops::Range<usize>]) -> Result<ArrayData> {
    if !aliases_any(data, ranges) {
        return Ok(data.clone());
    }
    // `MutableArrayData` reuses a single dictionary's `values` child by reference; copy both the
    // keys buffers and the dictionary values child so no storage views escape for categoricals.
    if let DataType::Dictionary(key_dt, _) = data.data_type()
        && data.child_data().len() == 1
    {
        let keys_data = ArrayData::builder((**key_dt).clone())
            .len(data.len())
            .offset(data.offset())
            .buffers(data.buffers().to_vec())
            .nulls(data.nulls().cloned())
            .build()?;
        let owned_keys = copy_data_deep(&keys_data, ranges)?;
        let owned_vals = copy_data_deep(&data.child_data()[0], ranges)?;
        return Ok(ArrayData::builder(data.data_type().clone())
            .len(owned_keys.len())
            .offset(owned_keys.offset())
            .buffers(owned_keys.buffers().to_vec())
            .nulls(owned_keys.nulls().cloned())
            .child_data(vec![owned_vals])
            .build()?);
    }
    let mut copy = MutableArrayData::new(vec![data], false, data.len());
    copy.try_extend(0, 0, data.len())?;
    Ok(copy.freeze())
}

/// Copy the columns of `batch` that view memory in any of `ranges` (sorted by start).
pub fn copy_aliased_any(
    batch: RecordBatch,
    ranges: &[std::ops::Range<usize>],
) -> Result<RecordBatch> {
    if ranges.is_empty() {
        return Ok(batch);
    }
    let columns = batch
        .columns()
        .iter()
        .map(|column| {
            let data = column.to_data();
            if !aliases_any(&data, ranges) {
                return Ok(column.clone());
            }
            Ok(make_array(copy_data_deep(&data, ranges)?))
        })
        .collect::<Result<Vec<ArrayRef>>>()?;
    Ok(RecordBatch::try_new_with_options(
        batch.schema(),
        columns,
        &RecordBatchOptions::new().with_row_count(Some(batch.num_rows())),
    )?)
}

/// Bytes of the columns of `batches` that view memory in `input`, counting only the rows each
/// column covers (a window of a segment keeps the whole file alive but uses part of it).
pub fn aliased_bytes(batches: &[RecordBatch], input: &std::ops::Range<usize>) -> usize {
    batches
        .iter()
        .flat_map(|b| b.columns())
        .map(|c| c.to_data())
        .filter(|d| aliases(d, input))
        .map(|d| d.get_slice_memory_size().unwrap_or(0))
        .sum()
}

/// Whether results that view `input` should be copied out so `input` can be freed: true when
/// they would keep alive more than twice the bytes they use (a projection of some of a
/// segment's columns, or a small window of it). Copying costs one pass over the kept bytes.
pub fn copy_pays(batches: &[RecordBatch], input: &std::ops::Range<usize>) -> bool {
    let used = aliased_bytes(batches, input);
    used > 0 && used.saturating_mul(2) < input.len()
}

/// Copy the columns of `batch` that still view memory in `input`.
pub fn copy_aliased(batch: RecordBatch, input: &std::ops::Range<usize>) -> Result<RecordBatch> {
    copy_aliased_any(batch, std::slice::from_ref(input))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::{Float64Array, RecordBatch};

    use super::*;

    #[test]
    fn owned_decode_never_aliases_the_input() {
        let batch = RecordBatch::try_from_iter(vec![(
            "x",
            Arc::new(Float64Array::from(
                (0..10_000).map(f64::from).collect::<Vec<_>>(),
            )) as ArrayRef,
        )])
        .unwrap();
        let bytes = encode_batch(&batch, Compression::None).unwrap();
        let input = bytes.as_ptr() as usize..bytes.as_ptr() as usize + bytes.len();

        let borrowed = decode_batch("k", bytes.clone(), None, false, None).unwrap();
        assert!(
            aliases(&borrowed.column(0).to_data(), &input),
            "uncompressed decode is a view"
        );

        let owned = decode_batch("k", bytes.clone(), None, true, None).unwrap();
        assert!(!aliases(&owned.column(0).to_data(), &input));
        assert_eq!(owned, batch);

        let window = decode_batch("k", bytes.clone(), None, true, Some((100, 50))).unwrap();
        assert_eq!(window.num_rows(), 50);
        assert_eq!(window, batch.slice(100, 50));
        assert!(!aliases(&window.column(0).to_data(), &input));
        assert!(decode_batch("k", bytes, None, true, Some((9_990, 20))).is_err());
    }
}

#[cfg(test)]
mod adaptive_tests {
    use std::sync::Arc;

    use arrow_array::{Int64Array, RecordBatch};

    use super::*;

    fn batch(values: Vec<i64>) -> RecordBatch {
        RecordBatch::try_from_iter(vec![("x", Arc::new(Int64Array::from(values)) as ArrayRef)])
            .unwrap()
    }

    #[test]
    fn compressible_segments_stay_compressed() {
        let b = batch(vec![7; 100_000]);
        let (bytes, _) = encode_segment(&b, Compression::Lz4).unwrap();
        assert!(bytes.len() < 100_000);
        assert_eq!(decode_batch("k", bytes, None, true, None).unwrap(), b);
    }

    #[test]
    fn incompressible_segments_are_stored_raw() {
        let mut state = 1u64;
        let noise: Vec<i64> = (0..100_000)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                state as i64
            })
            .collect();
        let b = batch(noise);
        let (adaptive, encoding) = encode_segment(&b, Compression::Lz4).unwrap();
        assert_eq!(encoding, SegmentEncoding::Ipc);
        let raw = encode_batch(&b, Compression::None).unwrap();
        assert_eq!(adaptive.len(), raw.len());
        assert_eq!(decode_batch("k", adaptive, None, true, None).unwrap(), b);
    }
}

#[cfg(test)]
mod footer_tests {
    use super::*;

    #[test]
    fn block_lengths_from_corrupt_footers_are_rejected() {
        assert_eq!(block_length(16, 100), Some(116));
        assert_eq!(
            block_length(i32::MAX, i64::MAX),
            None,
            "overflow must not panic"
        );
        assert_eq!(block_length(-200, 100), None);
        assert_eq!(block_length(0, -1), None);
    }
}

#[cfg(test)]
mod parquet_tests {
    use std::sync::Arc;

    use arrow_array::builder::ListBuilder;
    use arrow_array::*;
    use arrow_schema::{DataType, Field, Fields};

    use super::*;

    const N: usize = 50_000;

    fn single(name: &str, array: ArrayRef) -> RecordBatch {
        let field = Field::new(name, array.data_type().clone(), true);
        RecordBatch::try_new(Arc::new(Schema::new(vec![field])), vec![array]).unwrap()
    }

    /// Low-cardinality data with nulls, which Parquet's dictionary encoding wins on.
    fn cyclic(i: usize) -> Option<i64> {
        (i % 7 != 3).then_some((i % 5) as i64)
    }

    fn arrays() -> Vec<ArrayRef> {
        use arrow_schema::TimeUnit::*;
        let words = ["alpha", "beta", "gamma", "delta", "epsilon"];
        let ints: ArrayRef = Arc::new(Int64Array::from_iter((0..N).map(cyclic)));
        let strs: ArrayRef = Arc::new(StringArray::from_iter(
            (0..N).map(|i| cyclic(i).map(|v| words[v as usize])),
        ));
        let tz = |name: &str| Some(Arc::from(name));
        let from_ints = [
            DataType::Int8,
            DataType::Int16,
            DataType::Int32,
            DataType::Int64,
            DataType::UInt8,
            DataType::UInt16,
            DataType::UInt32,
            DataType::UInt64,
            DataType::Float32,
            DataType::Boolean,
            DataType::Date32,
            DataType::Date64,
            DataType::Timestamp(Nanosecond, tz("Europe/Sofia")),
            DataType::Timestamp(Nanosecond, None),
            DataType::Timestamp(Microsecond, None),
            DataType::Timestamp(Second, tz("UTC")),
            DataType::Time64(Nanosecond),
            DataType::Duration(Nanosecond),
            DataType::Duration(Second),
            DataType::Decimal128(20, 4),
        ];
        let from_strs = [
            DataType::Utf8,
            DataType::LargeUtf8,
            DataType::Binary,
            DataType::LargeBinary,
            DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
        ];
        let mut out: Vec<ArrayRef> = from_ints
            .iter()
            .map(|dt| arrow_cast::cast(&ints, dt).unwrap())
            .chain(
                from_strs
                    .iter()
                    .map(|dt| arrow_cast::cast(&strs, dt).unwrap()),
            )
            .collect();
        let mut list = ListBuilder::new(arrow_array::builder::Int64Builder::new());
        for i in 0..N {
            list.append_option(cyclic(i).map(|v| [Some(v), None]));
        }
        let struct_fields = Fields::from(vec![
            Field::new("a", DataType::Int64, true),
            Field::new("b", DataType::Utf8, true),
        ]);
        let ints32 = arrow_cast::cast(&ints, &DataType::Int32).unwrap();
        out.extend([
            arrow_cast::cast(&ints32, &DataType::Time32(Millisecond)).unwrap(),
            // NaN is a value, distinct from null, and must survive.
            Arc::new(Float64Array::from_iter((0..N).map(|i| {
                cyclic(i).map(|v| if v == 4 { f64::NAN } else { v as f64 })
            }))),
            Arc::new(IntervalMonthDayNanoArray::from_iter((0..N).map(|i| {
                cyclic(i).map(|v| arrow_buffer::IntervalMonthDayNano::new(v as i32, 1, v))
            }))),
            Arc::new(NullArray::new(N)),
            Arc::new(list.finish()),
            Arc::new(StructArray::new(struct_fields, vec![ints, strs], None)),
        ]);
        out
    }

    #[test]
    fn every_type_round_trips_through_either_container() {
        for compression in [Compression::Lz4, Compression::Zstd] {
            for array in arrays() {
                let dt = array.data_type().clone();
                let batch = single("x", array);
                let (bytes, encoding) = encode_segment(&batch, compression).unwrap();
                assert_eq!(is_columnar(&bytes), encoding == SegmentEncoding::Columnar);
                assert_eq!(is_parquet(&bytes), encoding == SegmentEncoding::Parquet);
                let back = decode_batch("k", bytes, None, true, None).unwrap();
                // Array equality ignores null slots and compares floats bitwise (NaN == NaN).
                assert_eq!(back, batch, "{dt} via {encoding:?}");
            }
        }
    }

    #[test]
    fn low_cardinality_and_sparse_columns_use_columnar() {
        let words = ["alpha", "beta", "gamma", "delta", "epsilon"];
        let cases: Vec<ArrayRef> = vec![
            Arc::new(Int64Array::from_iter_values(
                (0..N).map(|i| (i * 7 % 5) as i64),
            )),
            Arc::new(LargeStringArray::from_iter_values(
                (0..N).map(|i| words[i * 7 % 5]),
            )),
            Arc::new(LargeStringArray::from_iter(
                (0..N).map(|i| (i % 5 == 0).then_some(words[i % 3])),
            )),
        ];
        for array in cases {
            let dt = array.data_type().clone();
            let batch = single("x", array);
            let (bytes, encoding) = encode_segment(&batch, Compression::Lz4).unwrap();
            let ipc = encode_ipc_segment(&batch, Compression::Lz4).unwrap();
            assert_eq!(encoding, SegmentEncoding::Columnar, "{dt}");
            assert!(
                bytes.len() * 2 < ipc.len(),
                "{dt}: {} vs {}",
                bytes.len(),
                ipc.len()
            );
        }
    }

    /// A time index at pandas' default nanosecond resolution beside a low-cardinality column
    /// stays compact in both QDB4 columnar and legacy Parquet encodings.
    #[test]
    fn nanosecond_time_index_stays_compact() {
        use arrow_schema::TimeUnit::Nanosecond;
        let words = ["alpha", "beta", "gamma", "delta", "epsilon"];
        let start = 1_704_067_200_000_000_000_i64; // 2024-01-01, one row per second
        let index = TimestampNanosecondArray::from_iter_values(
            (0..N as i64).map(|i| start + i * 1_000_000_000),
        );
        let category = LargeStringArray::from_iter_values((0..N).map(|i| words[i * 7 % 5]));
        let schema = Schema::new(vec![
            Field::new("t", DataType::Timestamp(Nanosecond, None), true),
            Field::new("category", DataType::LargeUtf8, true),
        ]);
        let batch =
            RecordBatch::try_new(Arc::new(schema), vec![Arc::new(index), Arc::new(category)])
                .unwrap();
        for compression in [Compression::Lz4, Compression::Zstd] {
            let (bytes, encoding) = encode_segment(&batch, compression).unwrap();
            assert_eq!(encoding, SegmentEncoding::Columnar, "{compression:?}");
            // Linear timestamp + 3-bit dict category should be far smaller than legacy Parquet.
            let pq = encode_parquet(&batch, compression, &[Some(false), Some(true)]).unwrap();
            assert!(
                bytes.len() < pq.len(),
                "{compression:?}: {} vs {}",
                bytes.len(),
                pq.len()
            );
            assert_eq!(decode_batch("k", pq, None, true, None).unwrap(), batch);
        }
    }

    #[test]
    fn uncompressed_libraries_stay_ipc() {
        let batch = single("x", Arc::new(Int64Array::from(vec![1; N])));
        let (bytes, encoding) = encode_segment(&batch, Compression::None).unwrap();
        assert_eq!(encoding, SegmentEncoding::Ipc);
        assert!(!is_parquet(&bytes));
        assert!(!is_columnar(&bytes));
    }

    #[test]
    fn columnar_and_parquet_segments_decode_with_projection_and_window() {
        let scramble = |i: usize| (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 62;
        let a = Arc::new(Int64Array::from_iter_values(
            (0..N).map(|i| scramble(i) as i64),
        ));
        let b = Arc::new(LargeStringArray::from_iter_values(
            (0..N).map(|i| ["x", "y"][scramble(i + 1) as usize % 2]),
        ));
        let c = Arc::new(Float64Array::from_iter_values(
            (0..N).map(|i| scramble(i + 2) as f64),
        ));
        let batch = RecordBatch::try_from_iter(vec![
            ("a", a as ArrayRef),
            ("b", b as ArrayRef),
            ("c", c as ArrayRef),
        ])
        .unwrap();
        let (col_bytes, encoding) = encode_segment(&batch, Compression::Lz4).unwrap();
        assert_eq!(encoding, SegmentEncoding::Columnar);
        let pq_bytes = encode_parquet(
            &batch,
            Compression::Lz4,
            &[Some(true), Some(true), Some(true)],
        )
        .unwrap();

        for (label, bytes) in [("columnar", col_bytes), ("parquet", pq_bytes)] {
            let back =
                decode_batch("k", bytes.clone(), Some(vec![0, 2]), true, Some((10, 20))).unwrap();
            assert_eq!(
                back,
                batch.project(&[0, 2]).unwrap().slice(10, 20),
                "{label}"
            );
            let back = decode_batch("k", bytes.clone(), Some(vec![]), true, None).unwrap();
            assert_eq!(back.num_rows(), N, "{label}");
            assert_eq!(back.num_columns(), 0, "{label}");
            assert!(decode_batch("k", bytes.clone(), Some(vec![3]), true, None).is_err());
            assert!(decode_batch("k", bytes, None, true, Some((N - 5, 10))).is_err());
        }
    }

    #[test]
    fn truncated_columnar_and_parquet_segments_are_corrupt() {
        let batch = single("x", Arc::new(Int64Array::from(vec![1; N])));
        let (col_bytes, encoding) = encode_segment(&batch, Compression::Lz4).unwrap();
        assert_eq!(encoding, SegmentEncoding::Columnar);
        let cut_col = col_bytes[..col_bytes.len() / 2].to_vec();
        let err = decode_batch("k", Bytes::from(cut_col), None, true, None).unwrap_err();
        assert!(matches!(err, QdbError::Corrupt { .. }), "{err}");

        let pq_bytes = encode_parquet(&batch, Compression::Lz4, &[Some(true)]).unwrap();
        let mut cut = pq_bytes[..pq_bytes.len() / 2].to_vec();
        cut.extend_from_slice(b"PAR1");
        let err = decode_batch("k", Bytes::from(cut), None, true, None).unwrap_err();
        assert!(matches!(err, QdbError::Corrupt { .. }), "{err}");
    }

    #[test]
    fn dictionary_pays_across_widths_and_patterns() {
        let mut bits = vec![0u64; DICT_BITSET_WORDS];
        let mut check = |arr: ArrayRef, want: bool, label: &str| {
            assert_eq!(dictionary_pays_with(&arr, &mut bits), Some(want), "{label}");
        };
        // Exact boundary: 400 non-null -> limit = 100.
        check(
            Arc::new(UInt8Array::from_iter_values(
                (0..400).map(|i| (i % 100) as u8),
            )),
            true,
            "u8 at limit",
        );
        check(
            Arc::new(UInt8Array::from_iter_values(
                (0..400).map(|i| (i % 101) as u8),
            )),
            false,
            "u8 above limit",
        );
        check(
            Arc::new(UInt16Array::from_iter_values(
                (0..400).map(|i| (i % 100) as u16),
            )),
            true,
            "u16 at limit",
        );
        check(
            Arc::new(UInt16Array::from_iter_values(
                (0..400).map(|i| (i % 101) as u16),
            )),
            false,
            "u16 above limit",
        );
        check(
            Arc::new(Int32Array::from_iter_values((0..400).map(|i| i % 100))),
            true,
            "i32 at limit",
        );
        check(
            Arc::new(Int32Array::from_iter_values((0..400).map(|i| i % 101))),
            false,
            "i32 above limit",
        );
        // Floats whose varying bits live in the top 16 bits (1.0, 2.0, ...).
        check(
            Arc::new(Float64Array::from_iter_values(
                (0..400).map(|i| (i % 100) as f64),
            )),
            true,
            "f64 at limit",
        );
        check(
            Arc::new(Float64Array::from_iter_values(
                (0..400).map(|i| (i % 101) as f64),
            )),
            false,
            "f64 above limit",
        );
        // Monotonic and unsorted timestamps.
        check(
            Arc::new(TimestampNanosecondArray::from_iter_values(
                (0..400_i64).map(|i| i / 4),
            )),
            true,
            "monotonic ts at limit",
        );
        check(
            Arc::new(TimestampNanosecondArray::from_iter_values(0..400_i64)),
            false,
            "monotonic ts unique",
        );
        check(
            Arc::new(TimestampNanosecondArray::from_iter_values(
                (0..400_i64).rev().map(|i| i % 100),
            )),
            true,
            "unsorted ts at limit",
        );
        // Strings with nulls.
        check(
            Arc::new(StringArray::from_iter(
                (0..1000).map(|i| (i % 2 == 0).then(|| format!("v{}", i % 100))),
            )),
            true,
            "utf8 nullable low card",
        );
        check(
            Arc::new(StringArray::from_iter(
                (0..1000).map(|i| (i % 2 == 0).then(|| format!("v{i}"))),
            )),
            false,
            "utf8 nullable high card",
        );
    }

    #[test]
    fn ipc_uncompressed_streaming_matches_encode_batch_byte_for_byte() {
        let base = RecordBatch::try_from_iter(vec![
            (
                "f",
                Arc::new(Float64Array::from(vec![
                    Some(1.0),
                    None,
                    Some(f64::NAN),
                    Some(4.0),
                    Some(5.0),
                ])) as ArrayRef,
            ),
            (
                "s",
                Arc::new(StringArray::from(vec![
                    Some("a"),
                    Some("bb"),
                    None,
                    Some("ccc"),
                    Some(""),
                ])) as ArrayRef,
            ),
        ])
        .unwrap();
        for batch in [
            base.clone(),
            base.slice(1, 3),
            RecordBatch::new_empty(base.schema()),
        ] {
            let expected = encode_batch(&batch, Compression::None).unwrap();
            let size = ipc_uncompressed_size(&batch).unwrap();
            assert_eq!(size, expected.len());
            let mut out = Vec::with_capacity(size);
            write_ipc_uncompressed(&batch, &mut out).unwrap();
            assert_eq!(out, expected.as_ref());
        }
    }

    #[test]
    fn decode_parquet_filtered_preserves_dicts_windows_and_empty_matches() {
        use arrow_array::cast::AsArray;
        let words = ["AAA", "BBB", "CCC", "DDD"];
        let ticker: ArrayRef = Arc::new(StringArray::from_iter_values(
            (0..2000).map(|i| words[i % words.len()]),
        ));
        let payload: ArrayRef = Arc::new(StringArray::from_iter_values(
            (0..2000).map(|i| format!("row-{i:04}")),
        ));
        let qty: ArrayRef = Arc::new(Int64Array::from_iter_values(0..2000_i64));
        let batch = RecordBatch::try_from_iter(vec![
            ("ticker", ticker),
            ("payload", payload),
            ("qty", qty),
        ])
        .unwrap();
        let (col_bytes, enc) = encode_segment(&batch, Compression::Lz4).unwrap();
        assert_eq!(enc, SegmentEncoding::Columnar);
        let bytes = encode_parquet(
            &batch,
            Compression::Lz4,
            &[Some(true), Some(false), Some(false)],
        )
        .unwrap();

        let cols = [0, 1, 2];
        let targets = [DataType::LargeUtf8, DataType::LargeUtf8, DataType::Int64];
        // Also verify QDB4 two-phase filtered decode preserves dicts, windows, and empty matches.
        let col_kept = decode_columnar_filtered(
            "k",
            &col_bytes,
            &cols,
            &targets,
            &[0],
            Some((100, 400)),
            &[0],
            &[DataType::LargeUtf8],
            &[0],
            &|b| {
                let d = b.column(0).as_dictionary::<arrow_array::types::Int32Type>();
                let v = d.values().as_string::<i32>();
                Ok(BooleanArray::from_iter(
                    d.keys()
                        .values()
                        .iter()
                        .map(|&k| Some(v.value(k as usize) == "AAA")),
                ))
            },
        )
        .unwrap();
        assert_eq!(col_kept.num_rows(), 100);
        assert!(matches!(
            col_kept.column(0).data_type(),
            DataType::Dictionary(..)
        ));
        assert_eq!(col_kept.column(1).data_type(), &DataType::LargeUtf8);
        assert_eq!(
            col_kept
                .column(2)
                .as_primitive::<arrow_array::types::Int64Type>()
                .value(0),
            100
        );
        assert_eq!(
            col_kept
                .column(2)
                .as_primitive::<arrow_array::types::Int64Type>()
                .value(99),
            496
        );
        // Filter on `ticker == "AAA"` over window `(100, 400)` keeping dict on output col 0.
        let kept = decode_parquet_filtered(
            "k",
            bytes.clone(),
            &cols,
            &targets,
            &[0],
            Some((100, 400)),
            &[0],
            &[DataType::LargeUtf8],
            &[0],
            &|b| {
                let d = b.column(0).as_dictionary::<arrow_array::types::Int32Type>();
                let v = d.values().as_string::<i32>();
                Ok(BooleanArray::from_iter(
                    d.keys()
                        .values()
                        .iter()
                        .map(|&k| Some(v.value(k as usize) == "AAA")),
                ))
            },
        )
        .unwrap();
        assert_eq!(kept.num_rows(), 100);
        assert!(matches!(
            kept.column(0).data_type(),
            DataType::Dictionary(..)
        ));
        assert_eq!(kept.column(1).data_type(), &DataType::LargeUtf8);
        assert_eq!(
            kept.column(2)
                .as_primitive::<arrow_array::types::Int64Type>()
                .value(0),
            100
        );
        assert_eq!(
            kept.column(2)
                .as_primitive::<arrow_array::types::Int64Type>()
                .value(99),
            496
        );

        // Empty match returns 0 rows with requested target types.
        let empty = decode_parquet_filtered(
            "k",
            bytes.clone(),
            &cols,
            &targets,
            &[],
            None,
            &[0],
            &[DataType::LargeUtf8],
            &[0],
            &|b| Ok(BooleanArray::from(vec![false; b.num_rows()])),
        )
        .unwrap();
        assert_eq!(empty.num_rows(), 0);
        assert_eq!(empty.column(0).data_type(), &DataType::LargeUtf8);

        // Nullable mask from `eval_mask` treats nulls as false without panicking.
        let nullable = decode_parquet_filtered(
            "k",
            bytes.clone(),
            &cols,
            &targets,
            &[],
            None,
            &[0],
            &[DataType::LargeUtf8],
            &[0],
            &|b| {
                Ok(BooleanArray::from_iter(
                    (0..b.num_rows()).map(|i| if i % 2 == 0 { None } else { Some(i == 1) }),
                ))
            },
        )
        .unwrap();
        assert_eq!(nullable.num_rows(), 1);

        // Out-of-bounds and unsorted projections return errors instead of panicking/misaligning.
        let oob = decode_parquet_filtered(
            "k",
            bytes.clone(),
            &[0, 99],
            &[DataType::LargeUtf8, DataType::Int64],
            &[],
            None,
            &[0],
            &[DataType::LargeUtf8],
            &[],
            &|b| Ok(BooleanArray::from(vec![true; b.num_rows()])),
        );
        assert!(matches!(oob, Err(QdbError::Corrupt { .. })));
        let unsorted = decode_parquet_filtered(
            "k",
            bytes,
            &[2, 0],
            &[DataType::Int64, DataType::LargeUtf8],
            &[],
            None,
            &[0],
            &[DataType::LargeUtf8],
            &[],
            &|b| Ok(BooleanArray::from(vec![true; b.num_rows()])),
        );
        assert!(matches!(unsorted, Err(QdbError::InvalidInput(_))));
    }

    #[test]
    fn small_monotonic_timestamp_and_zstd_parquet_threshold() {
        use arrow_array::TimestampNanosecondArray;
        let mut bits = vec![0u64; DICT_BITSET_WORDS];
        for n in 1..=3 {
            let ts: ArrayRef = Arc::new(TimestampNanosecondArray::from_iter_values(
                (0..n).map(|i| i as i64 * 1_000),
            ));
            assert_eq!(dictionary_pays_with(&ts, &mut bits), Some(false));
        }

        // On Zstd, a segment with one low-cardinality flag and a random-walk i64 column
        // compresses dramatically smaller with QDB4 columnar (1-bit flag + delta-packed walk).
        let n = 20_000usize;
        let flag = Int64Array::from_iter_values((0..n).map(|i| (i % 2) as i64));
        let mut x = 0i64;
        let walk = Int64Array::from_iter_values((0..n).map(|i| {
            x = x.wrapping_add(((i as i64).wrapping_mul(1103515245) >> 16) & 0xff);
            x
        }));
        let rb = RecordBatch::try_from_iter(vec![
            ("flag", Arc::new(flag) as ArrayRef),
            ("walk", Arc::new(walk) as ArrayRef),
        ])
        .unwrap();
        let seg = encode_segment_for_write(&rb, Compression::Zstd, false).unwrap();
        let ipc_zstd = encode_batch(&rb, Compression::Zstd).unwrap();
        assert_eq!(seg.encoding(), SegmentEncoding::Columnar);
        assert!(
            seg.len() * 3 < ipc_zstd.len() * 2,
            "QDB4 columnar should be much smaller than Zstd IPC: {} vs {}",
            seg.len(),
            ipc_zstd.len()
        );

        // Parquet column whose dictionary exceeds the 1 MiB dictionary page limit emits a
        // dictionary page for early data pages and falls back to PLAIN for later pages;
        // `override_parquet_metadata` must detect the mixed encoding mask and skip Dictionary.
        let n_big = 25_000usize;
        let big_strs: Vec<String> = (0..n_big)
            .map(|i| {
                // First 12k rows repeat 100 short keys (written to a dictionary page), then
                // later rows introduce 2,000 distinct 800-byte strings (> 1 MiB) forcing PLAIN.
                if i < 12_000 {
                    format!("short-{}", i % 100)
                } else {
                    format!("big-{:04}-{}", i % 2_000, "x".repeat(800))
                }
            })
            .collect();
        let big_rb = RecordBatch::try_from_iter(vec![(
            "s",
            Arc::new(arrow_array::LargeStringArray::from_iter_values(
                big_strs.iter().map(String::as_str),
            )) as ArrayRef,
        )])
        .unwrap();
        let props = WriterProperties::builder()
            .set_compression(ParquetCompression::LZ4_RAW)
            .set_write_batch_size(2_000)
            .set_data_page_row_count_limit(4_000)
            .build();
        let mut pq_buf = Vec::new();
        let mut writer = ArrowWriter::try_new(&mut pq_buf, big_rb.schema(), Some(props)).unwrap();
        writer.write(&big_rb).unwrap();
        writer.close().unwrap();
        let big_pq = Bytes::from(pq_buf);
        let meta = ArrowReaderMetadata::load(&big_pq, ArrowReaderOptions::new()).unwrap();
        let cc = meta.metadata().row_group(0).column(0);
        assert!(
            cc.dictionary_page_offset().is_some(),
            "expected a dictionary page before PLAIN fallback"
        );
        assert!(
            cc.page_encoding_stats_mask().is_some_and(|m| {
                !m.is_only(Encoding::RLE_DICTIONARY) && !m.is_only(Encoding::PLAIN_DICTIONARY)
            }),
            "expected mixed dictionary + PLAIN data pages"
        );
        let hints = DecodeHints {
            target_types: Some(&[DataType::LargeUtf8]),
            dict_positions: &[0],
        };
        let (decoded, _) = decode_view_with("big_dict_fallback", big_pq, Some(vec![0]), &hints)
            .expect("dictionary fallback column must decode cleanly");
        assert_eq!(decoded.num_rows(), n_big);
        assert_eq!(decoded.column(0).data_type(), &DataType::LargeUtf8);
    }
}
