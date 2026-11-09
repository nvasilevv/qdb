//! Arrow IPC encoding of schemas and segments.

use std::io::Cursor;
use std::sync::Arc;

use arrow_array::{ArrayRef, RecordBatch, RecordBatchOptions, make_array};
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

use crate::error::{QdbError, Result};
use crate::model::Compression;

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

/// Encode a segment with `compression`, falling back to no compression when it saves less
/// than [`MIN_COMPRESSION_SAVING`]. Each IPC batch records its own codec, so readers handle
/// both.
pub fn encode_segment(batch: &RecordBatch, compression: Compression) -> Result<Bytes> {
    if compression == Compression::None {
        return encode_batch(batch, Compression::None);
    }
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
    Ok((decode_inner(key, bytes, projection)?, input))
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
    match batches.len() {
        0 => Ok(RecordBatch::new_empty(out_schema)),
        1 => Ok(batches.pop().expect("one batch")),
        _ => Ok(arrow_select::concat::concat_batches(&out_schema, &batches)?),
    }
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
        let bytes = encode_segment(&b, Compression::Lz4).unwrap();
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
        let adaptive = encode_segment(&b, Compression::Lz4).unwrap();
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
