//! Arrow IPC encoding of schemas and segments.

use std::io::Cursor;

use arrow_array::RecordBatch;
use arrow_ipc::CompressionType;
use arrow_ipc::reader::{FileReaderBuilder, StreamReader};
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

pub fn encode_batch(batch: &RecordBatch, compression: Compression) -> Result<Bytes> {
    let codec = match compression {
        Compression::Lz4 => Some(CompressionType::LZ4_FRAME),
        Compression::Zstd => Some(CompressionType::ZSTD),
        Compression::None => None,
    };
    let options = IpcWriteOptions::default().try_with_compression(codec)?;
    let mut buf = Vec::new();
    let mut writer = FileWriter::try_new_with_options(&mut buf, &batch.schema(), options)?;
    writer.write(batch)?;
    writer.finish()?;
    drop(writer);
    Ok(buf.into())
}

/// Decode a segment, optionally keeping only the given column positions.
pub fn decode_batch(
    key: &str,
    bytes: Bytes,
    projection: Option<Vec<usize>>,
) -> Result<RecordBatch> {
    let mut builder = FileReaderBuilder::new();
    if let Some(projection) = projection {
        builder = builder.with_projection(projection);
    }
    let reader = builder
        .build(Cursor::new(bytes))
        .map_err(|e| QdbError::corrupt(key, e))?;
    let schema = reader.schema();
    let batches = reader
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|e| QdbError::corrupt(key, e))?;
    match batches.len() {
        0 => Ok(RecordBatch::new_empty(schema)),
        1 => Ok(batches.into_iter().next().expect("one batch")),
        _ => Ok(arrow_select::concat::concat_batches(&schema, &batches)?),
    }
}
