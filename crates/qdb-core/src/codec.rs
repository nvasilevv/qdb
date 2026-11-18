//! Arrow IPC encoding of schemas and segments.

use std::io::Cursor;
use std::sync::Arc;

use arrow_array::{ArrayRef, RecordBatch, RecordBatchOptions, RecordBatchReader, make_array};
use arrow_buffer::Buffer;
use arrow_data::ArrayData;
use arrow_data::transform::MutableArrayData;
use arrow_ipc::CompressionType;
use arrow_ipc::convert::try_fb_to_schema;
use arrow_ipc::reader::{FileDecoder, StreamReader, read_footer_length};
use arrow_ipc::root_as_footer;
use arrow_ipc::writer::{FileWriter, IpcWriteOptions, StreamWriter};
use arrow_schema::{Schema, SchemaRef};
use bytes::Bytes;
use parquet::arrow::ArrowWriter;
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::basic::{Compression as ParquetCompression, ZstdLevel};
use parquet::file::properties::{EnabledStatistics, WriterProperties};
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

/// zstd level for Parquet segments: the level Arrow IPC compresses with. The Parquet writer's
/// default (1) compresses some columns far worse, e.g. a nanosecond time index to almost twice
/// its level-3 size, which kept segments with such an index out of Parquet.
const PARQUET_ZSTD_LEVEL: i32 = 3;

/// Parquet segments must be at least this much smaller than the IPC encoding to be kept:
/// IPC decodes faster and without copies.
const MIN_PARQUET_SAVING: f64 = 0.10;

/// Encode a segment with `compression` as Arrow IPC, or as Parquet when that is smaller (see
/// `compression` in `docs/FORMAT.md`).
pub fn encode_segment(
    batch: &RecordBatch,
    compression: Compression,
) -> Result<(Bytes, SegmentEncoding)> {
    if compression == Compression::None {
        return Ok((encode_batch(batch, compression)?, SegmentEncoding::Ipc));
    }
    let ipc = encode_ipc_segment(batch, compression)?;
    let dictionary: Vec<Option<bool>> = batch.columns().iter().map(dictionary_pays).collect();
    // Parquet stores no slot for a null; Arrow keeps the full value buffer.
    let sparse = batch
        .columns()
        .iter()
        .any(|c| c.null_count() * 4 >= c.len().max(1));
    if (dictionary.contains(&Some(true)) || sparse)
        && let Some(parquet) = encode_parquet(batch, compression, &dictionary)
        && (parquet.len() as f64) <= ipc.len() as f64 * (1.0 - MIN_PARQUET_SAVING)
    {
        return Ok((parquet, SegmentEncoding::Parquet));
    }
    Ok((ipc, SegmentEncoding::Ipc))
}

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
    let mut props = WriterProperties::builder()
        .set_compression(codec)
        .set_statistics_enabled(EnabledStatistics::None)
        .set_max_row_group_row_count(Some(batch.num_rows().max(1)));
    for (field, dict) in batch.schema().fields().iter().zip(dictionary) {
        if *dict == Some(false) {
            let path = ColumnPath::new(vec![field.name().clone()]);
            props = props.set_column_dictionary_enabled(path, false);
        }
    }
    let mut buf = Vec::new();
    let mut writer = ArrowWriter::try_new(&mut buf, batch.schema(), Some(props.build())).ok()?;
    writer.write(batch).ok()?;
    writer.close().ok()?;
    let bytes = Bytes::from(buf);
    // Only keep files whose footer restores the input's types (no data is decoded).
    let back = ParquetRecordBatchReaderBuilder::try_new(bytes.clone()).ok()?;
    (back.schema().fields() == batch.schema().fields()).then_some(bytes)
}

/// Whether dictionary encoding shrinks a flat column: distinct values are at most a quarter of
/// the non-null values. Parquet's writer only drops a dictionary past its page limit, which a
/// segment of unique values never reaches. `None` for types that are not counted.
fn dictionary_pays(column: &ArrayRef) -> Option<bool> {
    use arrow_array::Array;
    use arrow_array::cast::AsArray;
    use arrow_schema::DataType;

    fn few_distinct<'a>(mut values: impl Iterator<Item = &'a [u8]>, limit: usize) -> bool {
        let mut seen = ahash::AHashSet::new();
        values.all(|v| !(seen.insert(v) && seen.len() > limit))
    }
    let limit = (column.len() - column.null_count()) / 4;
    let valid = (0..column.len()).filter(|&i| column.is_valid(i));
    Some(match column.data_type() {
        DataType::Utf8 => {
            let a = column.as_string::<i32>();
            few_distinct(valid.map(|i| a.value(i).as_bytes()), limit)
        }
        DataType::LargeUtf8 => {
            let a = column.as_string::<i64>();
            few_distinct(valid.map(|i| a.value(i).as_bytes()), limit)
        }
        DataType::Binary => {
            let a = column.as_binary::<i32>();
            few_distinct(valid.map(|i| a.value(i)), limit)
        }
        DataType::LargeBinary => {
            let a = column.as_binary::<i64>();
            few_distinct(valid.map(|i| a.value(i)), limit)
        }
        dt => {
            let width = dt.primitive_width()?;
            let data = column.to_data();
            let bytes = &data.buffers()[0].as_slice()[data.offset() * width..];
            few_distinct(valid.map(|i| &bytes[i * width..(i + 1) * width]), limit)
        }
    })
}

/// Whether `bytes` is a Parquet file rather than an Arrow IPC file (which starts `ARROW1`).
pub fn is_parquet(bytes: &[u8]) -> bool {
    bytes.len() >= 12 && bytes.starts_with(b"PAR1") && bytes.ends_with(b"PAR1")
}

fn decode_parquet(key: &str, bytes: Bytes, projection: Option<Vec<usize>>) -> Result<RecordBatch> {
    let corrupt = |e: &dyn std::fmt::Display| QdbError::corrupt(key, e);
    let mut builder = ParquetRecordBatchReaderBuilder::try_new(bytes).map_err(|e| corrupt(&e))?;
    let rows =
        usize::try_from(builder.metadata().file_metadata().num_rows()).map_err(|e| corrupt(&e))?;
    if let Some(p) = projection {
        if let Some(&bad) = p.iter().find(|&&i| i >= builder.schema().fields().len()) {
            return Err(corrupt(&format!("column {bad} outside the segment")));
        }
        let mask = ProjectionMask::roots(builder.parquet_schema(), p);
        builder = builder.with_projection(mask);
    }
    let reader = builder
        .with_batch_size(rows.max(1))
        .build()
        .map_err(|e| corrupt(&e))?;
    let schema = reader.schema();
    let batches = reader
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|e| corrupt(&e))?;
    one_batch(&schema, batches)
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

/// Estimated share of bytes compression would save, from LZ4-compressing samples at the start,
/// middle and end of every buffer, weighted by buffer size.
fn predicted_saving(batch: &RecordBatch) -> f64 {
    const SAMPLE: usize = 16 << 10;
    fn visit(data: &ArrayData, total: &mut f64, saved: &mut f64) {
        for buffer in data.buffers() {
            let bytes = buffer.as_slice();
            if bytes.is_empty() {
                continue;
            }
            let mut sampled = 0usize;
            let mut compressed = 0usize;
            for start in [0, bytes.len() / 2, bytes.len().saturating_sub(SAMPLE)] {
                let sample = &bytes[start..(start + SAMPLE).min(bytes.len())];
                sampled += sample.len();
                compressed += lz4_flex::block::compress(sample).len();
            }
            let ratio = (compressed as f64 / sampled as f64).min(1.0);
            *total += bytes.len() as f64;
            *saved += bytes.len() as f64 * (1.0 - ratio);
        }
        for child in data.child_data() {
            visit(child, total, saved);
        }
    }
    let (mut total, mut saved) = (0.0, 0.0);
    for column in batch.columns() {
        visit(&column.to_data(), &mut total, &mut saved);
    }
    if total == 0.0 { 0.0 } else { saved / total }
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
pub fn decode_view(
    key: &str,
    bytes: Bytes,
    projection: Option<Vec<usize>>,
) -> Result<(RecordBatch, std::ops::Range<usize>)> {
    let input = bytes.as_ptr() as usize..bytes.as_ptr() as usize + bytes.len();
    let batch = if is_parquet(&bytes) {
        decode_parquet(key, bytes, projection)?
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

fn aliases(data: &ArrayData, input: &std::ops::Range<usize>) -> bool {
    let inside = |ptr: *const u8| input.contains(&(ptr as usize));
    data.buffers().iter().any(|b| inside(b.as_ptr()))
        || data.nulls().is_some_and(|n| inside(n.buffer().as_ptr()))
        || data.child_data().iter().any(|c| aliases(c, input))
}

/// Copy the columns of `batch` that view memory in any of `ranges` (sorted by start).
pub fn copy_aliased_any(
    batch: RecordBatch,
    ranges: &[std::ops::Range<usize>],
) -> Result<RecordBatch> {
    fn inside(ranges: &[std::ops::Range<usize>], ptr: usize) -> bool {
        let i = ranges.partition_point(|r| r.start <= ptr);
        i > 0 && ranges[i - 1].contains(&ptr)
    }
    fn aliases_any(data: &ArrayData, ranges: &[std::ops::Range<usize>]) -> bool {
        data.buffers()
            .iter()
            .any(|b| inside(ranges, b.as_ptr() as usize))
            || data
                .nulls()
                .is_some_and(|n| inside(ranges, n.buffer().as_ptr() as usize))
            || data.child_data().iter().any(|c| aliases_any(c, ranges))
    }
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
            let mut copy = MutableArrayData::new(vec![&data], false, data.len());
            copy.try_extend(0, 0, data.len())?;
            Ok(make_array(copy.freeze()))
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
    let columns = batch
        .columns()
        .iter()
        .map(|column| {
            let data = column.to_data();
            if !aliases(&data, input) {
                return Ok(column.clone());
            }
            let mut copy = MutableArrayData::new(vec![&data], false, data.len());
            copy.try_extend(0, 0, data.len())?;
            Ok(make_array(copy.freeze()))
        })
        .collect::<Result<Vec<ArrayRef>>>()?;
    Ok(RecordBatch::try_new_with_options(
        batch.schema(),
        columns,
        &RecordBatchOptions::new().with_row_count(Some(batch.num_rows())),
    )?)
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
                assert_eq!(is_parquet(&bytes), encoding == SegmentEncoding::Parquet);
                let back = decode_batch("k", bytes, None, true, None).unwrap();
                // Array equality ignores null slots and compares floats bitwise (NaN == NaN).
                assert_eq!(back, batch, "{dt} via {encoding:?}");
            }
        }
    }

    #[test]
    fn low_cardinality_and_sparse_columns_use_parquet() {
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
            assert_eq!(encoding, SegmentEncoding::Parquet, "{dt}");
            assert!(
                bytes.len() * 2 < ipc.len(),
                "{dt}: {} vs {}",
                bytes.len(),
                ipc.len()
            );
        }
    }

    /// A time index at pandas' default nanosecond resolution beside a low-cardinality column.
    /// At zstd level 1 the index alone made the Parquet file larger than the IPC one.
    #[test]
    fn nanosecond_time_index_does_not_keep_segments_out_of_parquet() {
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
            let (_, encoding) = encode_segment(&batch, compression).unwrap();
            assert_eq!(encoding, SegmentEncoding::Parquet, "{compression:?}");
        }
    }

    #[test]
    fn uncompressed_libraries_stay_ipc() {
        let batch = single("x", Arc::new(Int64Array::from(vec![1; N])));
        let (bytes, encoding) = encode_segment(&batch, Compression::None).unwrap();
        assert_eq!(encoding, SegmentEncoding::Ipc);
        assert!(!is_parquet(&bytes));
    }

    #[test]
    fn parquet_segments_decode_with_projection_and_window() {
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
        let (bytes, encoding) = encode_segment(&batch, Compression::Lz4).unwrap();
        assert_eq!(encoding, SegmentEncoding::Parquet);

        let back =
            decode_batch("k", bytes.clone(), Some(vec![0, 2]), true, Some((10, 20))).unwrap();
        assert_eq!(back, batch.project(&[0, 2]).unwrap().slice(10, 20));
        let back = decode_batch("k", bytes.clone(), Some(vec![]), true, None).unwrap();
        assert_eq!(back.num_rows(), N);
        assert_eq!(back.num_columns(), 0);
        assert!(decode_batch("k", bytes.clone(), Some(vec![3]), true, None).is_err());
        assert!(decode_batch("k", bytes, None, true, Some((N - 5, 10))).is_err());
    }

    #[test]
    fn truncated_parquet_segments_are_corrupt() {
        let batch = single("x", Arc::new(Int64Array::from(vec![1; N])));
        let (bytes, encoding) = encode_segment(&batch, Compression::Lz4).unwrap();
        assert_eq!(encoding, SegmentEncoding::Parquet);
        let mut cut = bytes[..bytes.len() / 2].to_vec();
        cut.extend_from_slice(b"PAR1");
        let err = decode_batch("k", Bytes::from(cut), None, true, None).unwrap_err();
        assert!(matches!(err, QdbError::Corrupt { .. }), "{err}");
    }
}
