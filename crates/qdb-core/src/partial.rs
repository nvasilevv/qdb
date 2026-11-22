//! Decoding some columns of an Arrow IPC segment from byte ranges of the file, so a read of a
//! few columns of a large segment fetches those columns rather than the whole object.
//!
//! A segment file is the `ARROW1` magic (padded), a schema message, then one record batch message
//! whose metadata lists the offset and length of every buffer of the body that follows it
//! (see `docs/FORMAT.md`). A reader fetches the head of the file (magic, schema and batch
//! metadata; [`parse_head`]), works out the byte span of each column it needs
//! ([`Layout::spans`]), fetches those spans and decodes them ([`Layout::decode`]): the spans are
//! packed into a compact body and a copy of the batch metadata is patched to point at them.
//! Buffers of the columns left out point at nothing; the decoder skips them without reading.

use std::ops::Range;
use std::sync::Arc;

use arrow_array::{RecordBatch, RecordBatchOptions};
use arrow_buffer::{Buffer, MutableBuffer};
use arrow_ipc::convert::try_fb_to_schema;
use arrow_ipc::reader::FileDecoder;
use arrow_ipc::{Block, MessageHeader, MetadataVersion, root_as_message};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use bytes::Bytes;

use crate::codec::DecodeHints;
use crate::columnar;
use crate::error::{QdbError, Result};

/// Bytes fetched from the start of a segment to read its head: room for the schema and batch
/// metadata of several hundred columns.
pub const HEAD_BYTES: u64 = 64 << 10;

/// Alignment of the packed buffers (Arrow's preferred alignment), so they decode zero-copy.
const ALIGN: usize = 64;

/// Size of one entry of the batch metadata's buffer list: offset and length, both `i64`.
const BUFFER_ENTRY: usize = 16;

/// Number of body buffers a column of this type has in an IPC record batch (Arrow format
/// version 5), or `None` for types this module does not lay out: dictionaries (their values
/// live in separate messages), views (a variable number of buffers), unions, run-end and
/// list-view types. Mirrors the buffer walk of `arrow_ipc`'s reader.
pub fn buffer_count(data_type: &DataType) -> Option<usize> {
    Some(match data_type {
        DataType::Null => 0,
        DataType::Boolean | DataType::FixedSizeBinary(_) => 2,
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Binary | DataType::LargeBinary => 3,
        DataType::List(child) | DataType::LargeList(child) | DataType::Map(child, _) => {
            2 + buffer_count(child.data_type())?
        }
        DataType::FixedSizeList(child, _) => 1 + buffer_count(child.data_type())?,
        DataType::Struct(fields) => {
            let mut n = 1;
            for f in fields {
                n += buffer_count(f.data_type())?;
            }
            n
        }
        dt if dt.primitive_width().is_some() => 2,
        _ => return None,
    })
}

/// Whether columns of this type can be read from byte ranges.
pub fn laid_out(field: &Field) -> bool {
    buffer_count(field.data_type()).is_some()
}

/// The parsed head of a segment.
#[derive(Debug)]
pub enum Head {
    Layout(Layout),
    /// The head is longer than the bytes given: parse again with this many from the start.
    NeedMore(u64),
    /// Not a segment this module reads from ranges (Parquet, dictionaries, view types, more
    /// than one batch): fetch it whole.
    Unsupported,
}

/// Where the buffers or payloads of a segment's columns are, from its head.
#[derive(Debug)]
pub enum Layout {
    Ipc(IpcLayout),
    Columnar(columnar::Header),
}

/// Where the buffers of an IPC segment's columns are, from its head.
#[derive(Debug)]
pub struct IpcLayout {
    schema: SchemaRef,
    version: MetadataVersion,
    /// The record batch message as stored: continuation marker, length, flatbuffer.
    meta: Vec<u8>,
    /// Position of the buffer list (`BUFFER_ENTRY` bytes per buffer) within `meta`.
    buffers_at: usize,
    /// Offset and length of every buffer within the body.
    buffers: Vec<(u64, u64)>,
    /// Buffers of each column of the segment, as a range of `buffers`.
    columns: Vec<Range<usize>>,
    /// File offset of the body.
    body_start: u64,
}

/// An encapsulated IPC message at `pos` of `buf`: (prefix length, metadata length).
fn message_at(buf: &[u8], pos: usize) -> std::result::Result<(usize, usize), u64> {
    let need = |n: usize| (n as u64).max(buf.len() as u64 + 1);
    let word = |at: usize| {
        buf.get(at..at + 4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
    };
    let first = word(pos).ok_or_else(|| need(pos + 8))?;
    let (prefix, len) = if first == u32::MAX {
        (8, word(pos + 4).ok_or_else(|| need(pos + 8))?)
    } else {
        (4, first)
    };
    let len = len as usize;
    if buf.len() < pos + prefix + len {
        return Err(need(pos + prefix + len));
    }
    Ok((prefix, len))
}

/// Buffer index range of each field in `schema`, and the total buffer count, or `None` if any
/// field's type cannot be laid out for range reads.
fn column_buffers(schema: &arrow_schema::Schema) -> Option<(Vec<Range<usize>>, usize)> {
    let mut columns = Vec::with_capacity(schema.fields().len());
    let mut n = 0;
    for field in schema.fields() {
        let count = buffer_count(field.data_type())?;
        columns.push(n..n + count);
        n += count;
    }
    Some((columns, n))
}

/// Validate and decode the buffer descriptors of a record batch message, returning the buffer
/// `(offset, length)` pairs and the byte offset of the buffer list inside `meta`.
fn parse_buffers(
    key: &str,
    batch: arrow_ipc::RecordBatch<'_>,
    meta: &[u8],
    expected: usize,
    body_len: u64,
) -> Result<(Vec<(u64, u64)>, usize)> {
    let corrupt = |e: &dyn std::fmt::Display| QdbError::corrupt(key, e);
    let list = batch
        .buffers()
        .ok_or_else(|| corrupt(&"record batch without buffers"))?;
    if list.len() != expected {
        return Err(corrupt(&format!(
            "record batch lists {} buffers, its schema {expected}",
            list.len()
        )));
    }
    let mut buffers = Vec::with_capacity(expected);
    for b in list.iter() {
        let (offset, length) = (
            u64::try_from(b.offset()).map_err(|e| corrupt(&e))?,
            u64::try_from(b.length()).map_err(|e| corrupt(&e))?,
        );
        if offset.checked_add(length).is_none_or(|e| e > body_len) {
            return Err(corrupt(&"buffer outside the record batch body"));
        }
        buffers.push((offset, length));
    }
    let buffers_at = list.bytes().as_ptr() as usize - meta.as_ptr() as usize;
    Ok((buffers, buffers_at))
}

/// Parse the head of a segment from its first bytes.
pub fn parse_head(key: &str, head: &[u8]) -> Result<Head> {
    let corrupt = |e: &dyn std::fmt::Display| QdbError::corrupt(key, e);
    if head.starts_with(columnar::MAGIC) {
        return Ok(match columnar::parse_head(key, head)? {
            columnar::HeadParse::Header(h) => Head::Layout(Layout::Columnar(h)),
            columnar::HeadParse::NeedMore(n) => Head::NeedMore(n),
        });
    }
    if columnar::MAGIC.starts_with(head) {
        return Ok(Head::NeedMore(HEAD_BYTES));
    }
    const MAGIC: &[u8] = b"ARROW1";
    if !head.starts_with(MAGIC) {
        return Ok(if MAGIC.starts_with(head) {
            Head::NeedMore(HEAD_BYTES)
        } else {
            Head::Unsupported
        });
    }
    // Schema message, after the magic and its padding (the writer aligns it to 8 or 64; every
    // message starts with a non-zero continuation marker).
    let mut pos = 6;
    while head.get(pos) == Some(&0) {
        pos += 1;
    }
    if pos == head.len() {
        return Ok(Head::NeedMore(head.len() as u64 + HEAD_BYTES));
    }
    let (prefix, len) = match message_at(head, pos) {
        Ok(m) => m,
        Err(need) => return Ok(Head::NeedMore(need)),
    };
    if len == 0 {
        return Ok(Head::Unsupported);
    }
    let message =
        root_as_message(&head[pos + prefix..pos + prefix + len]).map_err(|e| corrupt(&e))?;
    let Some(schema) = message.header_as_schema() else {
        return Ok(Head::Unsupported);
    };
    let schema = Arc::new(try_fb_to_schema(schema).map_err(|e| corrupt(&e))?);
    let Some((columns, expected_buffers)) = column_buffers(&schema) else {
        return Ok(Head::Unsupported);
    };
    pos += prefix + len;

    // Record batch message (a dictionary batch here means dictionary columns).
    let (prefix, len) = match message_at(head, pos) {
        Ok(m) => m,
        Err(need) => return Ok(Head::NeedMore(need)),
    };
    if len == 0 {
        return Ok(Head::Unsupported);
    }
    let end = pos + prefix + len;
    let message = root_as_message(&head[pos + prefix..end]).map_err(|e| corrupt(&e))?;
    if message.header_type() != MessageHeader::RecordBatch {
        return Ok(Head::Unsupported);
    }
    let batch = message
        .header_as_record_batch()
        .ok_or_else(|| corrupt(&"unreadable record batch metadata"))?;
    if batch.variadicBufferCounts().is_some_and(|v| !v.is_empty()) {
        return Ok(Head::Unsupported);
    }
    let body_len = u64::try_from(message.bodyLength()).map_err(|e| corrupt(&e))?;
    let meta = &head[pos..end];
    let (buffers, buffers_at) = parse_buffers(key, batch, meta, expected_buffers, body_len)?;
    Ok(Head::Layout(Layout::Ipc(IpcLayout {
        schema,
        version: message.version(),
        meta: meta.to_vec(),
        buffers_at,
        buffers,
        columns,
        body_start: end as u64,
    })))
}

impl Layout {
    /// File byte ranges holding columns `cols` (positions in the segment), in order; columns
    /// with no bytes have none.
    pub fn spans(&self, key: &str, cols: &[usize]) -> Result<Vec<Range<u64>>> {
        match self {
            Layout::Ipc(ipc) => ipc.spans(key, cols),
            Layout::Columnar(h) => {
                if let Some(&bad) = cols.iter().find(|&&c| c >= h.columns.len()) {
                    return Err(QdbError::corrupt(
                        key,
                        format!("column {bad} outside the segment"),
                    ));
                }
                let mut out = Vec::with_capacity(cols.len());
                for &c in cols {
                    let e = h.columns[c];
                    let end = e
                        .offset
                        .checked_add(u64::from(e.length))
                        .ok_or_else(|| QdbError::corrupt(key, "column span overflow"))?;
                    if e.length > 0 {
                        out.push(e.offset..end);
                    }
                }
                Ok(out)
            }
        }
    }

    /// Decode columns `cols` from `pieces`, the bytes of [`Layout::spans`] for the same columns.
    #[cfg(test)]
    pub fn decode(
        self,
        key: &str,
        cols: &[usize],
        pieces: Vec<Bytes>,
    ) -> Result<(RecordBatch, Range<usize>)> {
        self.decode_with(key, cols, pieces, &DecodeHints::default(), None)
    }

    /// Like [`Layout::decode`], passing decode hints and an optional row window (used by `QDB4`
    /// columnar segments).
    pub fn decode_with(
        self,
        key: &str,
        cols: &[usize],
        pieces: Vec<Bytes>,
        hints: &DecodeHints<'_>,
        window: Option<(usize, usize)>,
    ) -> Result<(RecordBatch, Range<usize>)> {
        match self {
            Layout::Ipc(ipc) => ipc.decode(key, cols, pieces),
            Layout::Columnar(h) => {
                if let Some(&bad) = cols.iter().find(|&&c| c >= h.columns.len()) {
                    return Err(QdbError::corrupt(
                        key,
                        format!("column {bad} outside the segment"),
                    ));
                }
                let out_rows = match window {
                    None => h.num_rows,
                    Some((first, rows)) => {
                        if first.checked_add(rows).is_none_or(|e| e > h.num_rows) {
                            return Err(QdbError::corrupt(key, "row window outside the segment"));
                        }
                        rows
                    }
                };
                let mut piece_iter = pieces.into_iter();
                let mut fields = Vec::with_capacity(cols.len());
                let mut arrays = Vec::with_capacity(cols.len());
                for (pos, &c) in cols.iter().enumerate() {
                    let entry = h.columns[c];
                    let payload = if entry.length > 0 {
                        let p = piece_iter.next().ok_or_else(|| {
                            QdbError::corrupt(key, "fetched ranges do not match the columns")
                        })?;
                        if p.len() != entry.length as usize {
                            return Err(QdbError::corrupt(
                                key,
                                "fetched range has the wrong length",
                            ));
                        }
                        p
                    } else {
                        Bytes::new()
                    };
                    let field = h.schema.field(c);
                    let target = hints.target_types.and_then(|t| t.get(pos));
                    let want_dict = hints.dict_positions.contains(&pos);
                    let arr = columnar::decode_column_payload(
                        key, entry, field, &payload, h.num_rows, target, want_dict, window, None,
                    )?;
                    fields.push(Arc::new(
                        field.clone().with_data_type(arr.data_type().clone()),
                    ));
                    arrays.push(arr);
                }
                if piece_iter.next().is_some() {
                    return Err(QdbError::corrupt(
                        key,
                        "fetched ranges do not match the columns",
                    ));
                }
                let batch = RecordBatch::try_new_with_options(
                    Arc::new(Schema::new(fields)),
                    arrays,
                    &RecordBatchOptions::new().with_row_count(Some(out_rows)),
                )?;
                Ok((batch, 0..0))
            }
        }
    }
}

impl IpcLayout {
    /// The file byte span of column `c`, or `None` if its buffers are all empty.
    fn span(&self, c: usize) -> Option<Range<u64>> {
        let used = self.buffers[self.columns[c].clone()]
            .iter()
            .filter(|(_, len)| *len > 0);
        let start = used.clone().map(|(off, _)| *off).min()?;
        let end = used.map(|(off, len)| off + len).max()?;
        Some(self.body_start + start..self.body_start + end)
    }

    fn check(&self, key: &str, cols: &[usize]) -> Result<()> {
        match cols.iter().find(|&&c| c >= self.columns.len()) {
            Some(bad) => Err(QdbError::corrupt(
                key,
                format!("column {bad} outside the segment"),
            )),
            None => Ok(()),
        }
    }

    /// File byte ranges holding columns `cols` (positions in the segment), in order; columns
    /// with no bytes have none.
    pub fn spans(&self, key: &str, cols: &[usize]) -> Result<Vec<Range<u64>>> {
        self.check(key, cols)?;
        Ok(cols.iter().filter_map(|&c| self.span(c)).collect())
    }

    /// Decode columns `cols` (sorted, distinct positions in the segment) from `pieces`, the
    /// bytes of [`Layout::spans`] for the same columns. Returns the batch and the address range
    /// of the memory its columns may view.
    pub fn decode(
        self,
        key: &str,
        cols: &[usize],
        pieces: Vec<Bytes>,
    ) -> Result<(RecordBatch, Range<usize>)> {
        let corrupt = |e: &dyn std::fmt::Display| QdbError::corrupt(key, e);
        self.check(key, cols)?;
        // Where each needed column's span goes in the packed body: (column, span, new start).
        let mut placed = Vec::new();
        let mut body = 0usize;
        for &c in cols {
            if let Some(span) = self.span(c) {
                body = body.next_multiple_of(ALIGN);
                placed.push((c, span.clone(), body));
                body += (span.end - span.start) as usize;
            }
        }
        if placed.len() != pieces.len() {
            return Err(corrupt(&"fetched ranges do not match the columns"));
        }

        // Point the buffers of needed columns at the packed body, the others at nothing.
        let mut meta = self.meta.clone();
        let mut entries = vec![(0u64, 0u64); self.buffers.len()];
        for (c, span, start) in &placed {
            let base = span.start - self.body_start;
            for i in self.columns[*c].clone() {
                let (offset, len) = self.buffers[i];
                if len > 0 {
                    entries[i] = (offset - base + *start as u64, len);
                }
            }
        }
        for (i, (offset, len)) in entries.iter().enumerate() {
            let at = self.buffers_at + i * BUFFER_ENTRY;
            meta[at..at + 8].copy_from_slice(&offset.to_le_bytes());
            meta[at + 8..at + 16].copy_from_slice(&len.to_le_bytes());
        }

        let meta_len = meta.len().next_multiple_of(ALIGN);
        let mut packed = MutableBuffer::from_len_zeroed(meta_len + body);
        packed.as_slice_mut()[..meta.len()].copy_from_slice(&meta);
        for ((_, span, start), piece) in placed.iter().zip(&pieces) {
            if piece.len() as u64 != span.end - span.start {
                return Err(corrupt(&"fetched range has the wrong length"));
            }
            let at = meta_len + start;
            packed.as_slice_mut()[at..at + piece.len()].copy_from_slice(piece);
        }
        drop(pieces);
        let packed: Buffer = packed.into();
        let input = packed.as_ptr() as usize..packed.as_ptr() as usize + packed.len();

        let block = Block::new(
            0,
            i32::try_from(meta_len).map_err(|e| corrupt(&e))?,
            body as i64,
        );
        let decoder =
            FileDecoder::new(self.schema.clone(), self.version).with_projection(cols.to_vec());
        let batch = decoder
            .read_record_batch(&block, &packed)
            .map_err(|e| corrupt(&e))?
            .ok_or_else(|| corrupt(&"empty record batch message"))?;
        Ok((batch, input))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::builder::{Int32Builder, ListBuilder, StringBuilder, StructBuilder};
    use arrow_array::types::Int32Type;
    use arrow_array::{
        ArrayRef, BooleanArray, Decimal128Array, DictionaryArray, FixedSizeBinaryArray,
        Float64Array, Int64Array, LargeStringArray, NullArray, RecordBatch, StringArray,
        StringViewArray, TimestampNanosecondArray,
    };
    use arrow_schema::{Field, Fields, Schema};

    use super::*;
    use crate::codec;
    use crate::model::Compression;

    /// Columns of most laid-out types, with nulls.
    fn varied(rows: usize) -> RecordBatch {
        let ints: Vec<Option<i64>> = (0..rows as i64)
            .map(|i| (i % 7 != 0).then_some(i))
            .collect();
        let floats: Vec<f64> = (0..rows).map(|i| i as f64 * 1.5).collect();
        let strings: Vec<Option<String>> = (0..rows)
            .map(|i| (i % 5 != 0).then(|| format!("value-{i}")))
            .collect();
        let bools: Vec<Option<bool>> = (0..rows)
            .map(|i| (i % 3 != 0).then_some(i % 2 == 0))
            .collect();
        let mut list = ListBuilder::new(Int32Builder::new());
        let mut structs = StructBuilder::from_fields(
            Fields::from(vec![
                Field::new("x", DataType::Int32, true),
                Field::new("y", DataType::Utf8, true),
            ]),
            rows,
        );
        for i in 0..rows {
            for j in 0..(i % 4) {
                list.values().append_value(j as i32);
            }
            list.append(i % 6 != 0);
            structs
                .field_builder::<Int32Builder>(0)
                .unwrap()
                .append_value(i as i32);
            structs
                .field_builder::<StringBuilder>(1)
                .unwrap()
                .append_option((i % 2 == 0).then(|| format!("s{i}")));
            structs.append(i % 9 != 0);
        }
        let fixed: Vec<[u8; 4]> = (0..rows as u32).map(|i| i.to_le_bytes()).collect();
        let columns: Vec<ArrayRef> = vec![
            Arc::new(TimestampNanosecondArray::from(
                (0..rows as i64).collect::<Vec<_>>(),
            )),
            Arc::new(Int64Array::from(ints)),
            Arc::new(Float64Array::from(floats)),
            Arc::new(StringArray::from(strings.clone())),
            Arc::new(LargeStringArray::from(strings)),
            Arc::new(BooleanArray::from(bools)),
            Arc::new(NullArray::new(rows)),
            Arc::new(list.finish()),
            Arc::new(structs.finish()),
            Arc::new(FixedSizeBinaryArray::try_from_iter(fixed.into_iter()).unwrap()),
            Arc::new(
                Decimal128Array::from((0..rows as i128).collect::<Vec<_>>())
                    .with_precision_and_scale(20, 2)
                    .unwrap(),
            ),
        ];
        let fields: Vec<Field> = columns
            .iter()
            .enumerate()
            .map(|(i, c)| Field::new(format!("f{i}"), c.data_type().clone(), true))
            .collect();
        RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap()
    }

    fn layout(bytes: &[u8]) -> Layout {
        match parse_head("k", bytes).unwrap() {
            Head::Layout(l) => l,
            other => panic!("unexpected {other:?}"),
        }
    }

    fn fetch(bytes: &Bytes, spans: &[Range<u64>]) -> Vec<Bytes> {
        spans
            .iter()
            .map(|r| bytes.slice(r.start as usize..r.end as usize))
            .collect()
    }

    fn decode_ranges(bytes: &Bytes, cols: &[usize]) -> RecordBatch {
        let l = layout(bytes);
        let spans = l.spans("k", cols).unwrap();
        l.decode("k", cols, fetch(bytes, &spans)).unwrap().0
    }

    #[test]
    fn decodes_any_subset_of_columns_as_the_whole_file_does() {
        let batch = varied(1000);
        for compression in [Compression::None, Compression::Lz4, Compression::Zstd] {
            let bytes = codec::encode_batch(&batch, compression).unwrap();
            let n = batch.num_columns();
            let subsets: Vec<Vec<usize>> = (0..n)
                .map(|c| vec![c])
                .chain([vec![0, 3], vec![1, 7, 8], vec![2, n - 1], (0..n).collect()])
                .collect();
            for cols in subsets {
                let (whole, _) =
                    codec::decode_view("k", bytes.clone(), Some(cols.clone())).unwrap();
                assert_eq!(
                    decode_ranges(&bytes, &cols),
                    whole,
                    "{compression:?} {cols:?}"
                );
            }
        }
    }

    #[test]
    fn fetches_only_the_columns_asked_for() {
        let batch = varied(10_000);
        let bytes = codec::encode_batch(&batch, Compression::None).unwrap();
        let l = layout(&bytes);
        let fetched: u64 = l
            .spans("k", &[2])
            .unwrap()
            .iter()
            .map(|r| r.end - r.start)
            .sum();
        assert_eq!(fetched, 10_000 * 8);
    }

    #[test]
    fn decoded_columns_view_only_the_packed_columns() {
        let batch = varied(10_000);
        let bytes = codec::encode_batch(&batch, Compression::None).unwrap();
        let l = layout(&bytes);
        let spans = l.spans("k", &[2]).unwrap();
        let (decoded, input) = l.decode("k", &[2], fetch(&bytes, &spans)).unwrap();
        assert!(input.len() < 10_000 * 8 + 4 * ALIGN + (HEAD_BYTES as usize));
        assert!(!codec::copy_pays(&[decoded], &input));
    }

    #[test]
    fn asks_for_more_when_the_head_is_cut_short() {
        let bytes = codec::encode_batch(&varied(10), Compression::None).unwrap();
        let mut given = 3;
        loop {
            match parse_head("k", &bytes[..given]).unwrap() {
                Head::NeedMore(n) => {
                    // Callers fetch at most the whole file.
                    assert!(
                        n as usize > given && given < bytes.len(),
                        "{n} after {given}"
                    );
                    given = (n as usize).min(bytes.len());
                }
                Head::Layout(_) => break,
                Head::Unsupported => panic!("unsupported"),
            }
        }
    }

    #[test]
    fn leaves_dictionaries_views_and_parquet_whole() {
        let dict: DictionaryArray<Int32Type> = vec!["a", "b", "a"].into_iter().collect();
        let views = StringViewArray::from(vec!["a", "b", "c"]);
        for column in [Arc::new(dict) as ArrayRef, Arc::new(views)] {
            let schema = Arc::new(Schema::new(vec![Field::new(
                "c",
                column.data_type().clone(),
                true,
            )]));
            let batch = RecordBatch::try_new(schema, vec![column]).unwrap();
            let bytes = codec::encode_batch(&batch, Compression::None).unwrap();
            assert!(matches!(
                parse_head("k", &bytes).unwrap(),
                Head::Unsupported
            ));
        }
        assert!(matches!(
            parse_head("k", b"PAR1....PAR1").unwrap(),
            Head::Unsupported
        ));
    }

    #[test]
    fn rejects_buffers_outside_the_body_and_columns_outside_the_segment() {
        let bytes = codec::encode_batch(&varied(100), Compression::None).unwrap();
        let Layout::Ipc(ipc) = layout(&bytes) else {
            panic!("expected IPC layout");
        };
        assert!(ipc.spans("k", &[99]).is_err());
        let meta_start = ipc.body_start as usize - ipc.meta.len();
        let mut bad = bytes.to_vec();
        let at = meta_start + ipc.buffers_at + 8;
        bad[at..at + 8].copy_from_slice(&(1u64 << 40).to_le_bytes());
        assert!(parse_head("k", &bad).is_err());
    }

    #[test]
    fn columnar_range_reads_decode_any_subset_and_window() {
        let batch = varied(1000);
        for compression in [Compression::Lz4, Compression::Zstd] {
            let bytes = columnar::encode_segment(&batch, compression)
                .unwrap()
                .unwrap();

            // Incremental NeedMore growth until the header is complete.
            let mut given = 2;
            loop {
                match parse_head("k", &bytes[..given]).unwrap() {
                    Head::NeedMore(n) => {
                        assert!(n as usize > given && given < bytes.len());
                        given = (n as usize).min(bytes.len());
                    }
                    Head::Layout(Layout::Columnar(_)) => break,
                    other => panic!("unexpected {other:?}"),
                }
            }

            let n = batch.num_columns();
            let subsets: Vec<Vec<usize>> = (0..n)
                .map(|c| vec![c])
                .chain([vec![0, 3], vec![1, 7, 8], vec![2, n - 1], (0..n).collect()])
                .collect();
            for cols in subsets {
                let l = layout(&bytes);
                let spans = l.spans("k", &cols).unwrap();
                let pieces = fetch(&bytes, &spans);
                let (got, _) = l
                    .decode_with(
                        "k",
                        &cols,
                        pieces,
                        &DecodeHints::default(),
                        Some((100, 250)),
                    )
                    .unwrap();
                let expected = batch.project(&cols).unwrap().slice(100, 250);
                assert_eq!(got, expected, "{compression:?} {cols:?}");
            }

            // Reading a single column fetches strictly less than the full segment.
            let l = layout(&bytes);
            let single_bytes: u64 = l
                .spans("k", &[2])
                .unwrap()
                .iter()
                .map(|r| r.end - r.start)
                .sum();
            assert!(single_bytes < bytes.len() as u64 / 2);

            // Out-of-bounds column and window are rejected as Corrupt.
            assert!(l.spans("k", &[99]).is_err());
            let spans = l.spans("k", &[0]).unwrap();
            let pieces = fetch(&bytes, &spans);
            assert!(
                l.decode_with("k", &[0], pieces, &DecodeHints::default(), Some((900, 200)))
                    .is_err()
            );
        }
    }
}
