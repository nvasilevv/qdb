//! Native compressed columnar segment format (`QDB4`, format version 4).
//!
//! Layout:
//! - `[0..4]`   magic `b"QDB4"`
//! - `[4..8]`   `num_rows: u32`
//! - `[8..12]`  `num_cols: u32`
//! - `[12..16]` `schema_len: u32`
//! - `[16..]`   bare Arrow IPC schema stream (`schema_len` bytes)
//! - column directory: `num_cols × 16` bytes (`offset: u64`, `length: u32`, `codec: u8`,
//!   `flags: u8`, `reserved: u16`)
//! - concatenated column payloads
//!
//! Putting the schema and column directory at the start of the file enables O(1) column
//! projection, single-round-trip range reads of compressed columns on object stores, O(1)
//! row-window slicing, and two-phase filtered late materialization.

mod bitpack;
mod float;
mod string;

use std::io::Cursor as IoCursor;
use std::mem::MaybeUninit;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::{
    Array, ArrayRef, BinaryArray, BooleanArray, LargeBinaryArray, LargeStringArray, RecordBatch,
    RecordBatchOptions, StringArray, make_array, new_null_array,
};
use arrow_buffer::{BooleanBuffer, Buffer, NullBuffer, OffsetBuffer, ScalarBuffer};
use arrow_data::ArrayData;
use arrow_ipc::reader::StreamReader;
use arrow_ipc::writer::StreamWriter;
use arrow_schema::{DataType, Field, FieldRef, Schema, SchemaRef};
use bytes::Bytes;

use crate::codec::{self, DecodeHints};
use crate::error::{QdbError, Result};
use crate::model::Compression;

pub const MAGIC: &[u8; 4] = b"QDB4";
const HEADER_PREFIX_LEN: usize = 16;
const COL_ENTRY_LEN: usize = 16;

pub const CODEC_RAW: u8 = 0;
const CODEC_PLAIN_FIXED: u8 = 1;
const CODEC_CONSTANT: u8 = 2;
const CODEC_LINEAR_I64: u8 = 3;
const CODEC_BITPACK_INT: u8 = 4;
const CODEC_ALP64: u8 = 5;
const CODEC_ALPRD64: u8 = 6;
const CODEC_ALPRD32: u8 = 7;
const CODEC_SPARSE_SENTINEL: u8 = 8;
const CODEC_DICT: u8 = 9;
const CODEC_PREFIX_DELTA_BYTES: u8 = 10;
const CODEC_PLAIN_BYTES: u8 = 11;

pub const FLAG_HAS_NULLS: u8 = 1 << 0;
const FLAG_DICT_STRINGS: u8 = 1 << 1;

pub(super) const COMP_RAW: u8 = 0;
pub(super) const COMP_LZ4: u8 = 1;
pub(super) const COMP_ZSTD: u8 = 2;

/// Minimum compression saving (10%) required to keep LZ4/Zstd on a buffer.
const MIN_BUF_SAVING: f64 = 0.10;
/// Cap decompressed/decoded payload size per column (512 MiB) to guard against corrupt headers;
/// columns exceeding this on write fall back to Arrow IPC cleanly.
pub(super) const MAX_DECOMPRESSED_BYTES: usize = 512 << 20;

/// Checked byte-allocation guard used across codecs before allocating decoded output buffers.
pub(super) fn check_alloc_bytes(key: &str, count: usize, elem_bytes: usize) -> Result<usize> {
    let bytes = count
        .checked_mul(elem_bytes)
        .ok_or_else(|| QdbError::corrupt(key, "decoded column size overflow"))?;
    if bytes > MAX_DECOMPRESSED_BYTES {
        return Err(QdbError::corrupt(key, "decoded column exceeds limit"));
    }
    Ok(bytes)
}

/// Whether `bytes` is a `QDB4` native columnar segment.
#[inline]
pub fn is_columnar(bytes: &[u8]) -> bool {
    bytes.len() >= HEADER_PREFIX_LEN && &bytes[..4] == MAGIC
}

// --------------------------------------------------------------------------- Cursor & helpers

pub(super) struct Cursor<'a> {
    key: &'a str,
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    pub fn new(key: &'a str, buf: &'a [u8]) -> Self {
        Self { key, buf, pos: 0 }
    }

    pub fn read_slice(&mut self, len: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| QdbError::corrupt(self.key, "cursor overflow"))?;
        if end > self.buf.len() {
            return Err(QdbError::corrupt(self.key, "truncated columnar segment"));
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    pub fn read_u8(&mut self) -> Result<u8> {
        Ok(self.read_slice(1)?[0])
    }

    pub fn read_u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.read_slice(2)?.try_into().unwrap()))
    }

    pub fn read_u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.read_slice(4)?.try_into().unwrap()))
    }

    pub fn read_u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.read_slice(8)?.try_into().unwrap()))
    }

    pub fn read_i64(&mut self) -> Result<i64> {
        Ok(i64::from_le_bytes(self.read_slice(8)?.try_into().unwrap()))
    }

    pub fn remaining(&self) -> &'a [u8] {
        &self.buf[self.pos..]
    }
}

pub(super) fn write_varint_u32(out: &mut Vec<u8>, mut v: u32) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

pub(super) fn read_varint_u32(buf: &[u8], pos: &mut usize) -> Option<u32> {
    let mut result = 0u32;
    let mut shift = 0u32;
    loop {
        let b = *buf.get(*pos)?;
        *pos += 1;
        result |= u32::from(b & 0x7F) << shift;
        if b < 0x80 {
            return Some(result);
        }
        shift += 7;
        if shift >= 35 {
            return None;
        }
    }
}

pub(super) fn compress_bytes(src: &[u8], compression: Compression) -> (u8, Vec<u8>) {
    if src.len() < 32 {
        return (COMP_RAW, src.to_vec());
    }
    let threshold = (src.len() as f64 * (1.0 - MIN_BUF_SAVING)) as usize;
    match compression {
        Compression::Lz4 => {
            let c = lz4_flex::block::compress(src);
            if c.len() <= threshold {
                (COMP_LZ4, c)
            } else {
                (COMP_RAW, src.to_vec())
            }
        }
        Compression::Zstd => {
            if let Ok(c) = zstd::bulk::compress(src, 3)
                && c.len() <= threshold
            {
                return (COMP_ZSTD, c);
            }
            (COMP_RAW, src.to_vec())
        }
        Compression::None => (COMP_RAW, src.to_vec()),
    }
}

/// Compress a small/sparse bitmap using Zstd-1 (entropy coding shrinks 80–90% sparse bitmaps to
/// ~half their raw size, where LZ4 cannot).
fn compress_bitmap(src: &[u8], compression: Compression) -> (u8, Vec<u8>) {
    if src.len() < 64 || compression == Compression::None {
        return (COMP_RAW, src.to_vec());
    }
    let level = if compression == Compression::Zstd {
        3
    } else {
        1
    };
    if let Ok(c) = zstd::bulk::compress(src, level)
        && c.len() * 10 <= src.len() * 9
    {
        return (COMP_ZSTD, c);
    }
    (COMP_RAW, src.to_vec())
}

pub(super) fn decompress_bytes(key: &str, tag: u8, raw_len: usize, src: &[u8]) -> Result<Vec<u8>> {
    match tag {
        COMP_RAW => {
            if src.len() != raw_len {
                return Err(QdbError::corrupt(key, "raw buffer length mismatch"));
            }
            Ok(src.to_vec())
        }
        COMP_LZ4 => {
            if raw_len > MAX_DECOMPRESSED_BYTES {
                return Err(QdbError::corrupt(key, "decompressed column exceeds limit"));
            }
            let out =
                lz4_flex::block::decompress(src, raw_len).map_err(|e| QdbError::corrupt(key, e))?;
            if out.len() != raw_len {
                return Err(QdbError::corrupt(key, "lz4 decompressed length mismatch"));
            }
            Ok(out)
        }
        COMP_ZSTD => {
            if raw_len > MAX_DECOMPRESSED_BYTES {
                return Err(QdbError::corrupt(key, "decompressed column exceeds limit"));
            }
            let out =
                zstd::bulk::decompress(src, raw_len).map_err(|e| QdbError::corrupt(key, e))?;
            if out.len() != raw_len {
                return Err(QdbError::corrupt(key, "zstd decompressed length mismatch"));
            }
            Ok(out)
        }
        _ => Err(QdbError::corrupt(key, "unknown compression tag")),
    }
}

// --------------------------------------------------------------------------- Header / Directory

#[derive(Debug, Clone, Copy)]
pub struct ColumnDirEntry {
    pub offset: u64,
    pub length: u32,
    pub codec: u8,
    pub flags: u8,
}

#[derive(Debug, Clone)]
pub struct Header {
    pub num_rows: usize,
    pub schema: SchemaRef,
    pub columns: Vec<ColumnDirEntry>,
}

/// Result of parsing a prefix of a `QDB4` file (for range reads in `partial.rs`).
pub enum HeadParse {
    Header(Header),
    NeedMore(u64),
}

/// Parse the header and column directory from `head` (which may be a prefix of the file).
pub fn parse_head(key: &str, head: &[u8]) -> Result<HeadParse> {
    if head.len() < HEADER_PREFIX_LEN {
        return Ok(HeadParse::NeedMore(HEADER_PREFIX_LEN as u64));
    }
    if &head[..4] != MAGIC {
        return Err(QdbError::corrupt(key, "invalid QDB4 magic"));
    }
    let num_rows = u32::from_le_bytes(head[4..8].try_into().unwrap()) as usize;
    let num_cols = u32::from_le_bytes(head[8..12].try_into().unwrap()) as usize;
    let schema_len = u32::from_le_bytes(head[12..16].try_into().unwrap()) as usize;
    let dir_bytes = num_cols
        .checked_mul(COL_ENTRY_LEN)
        .ok_or_else(|| QdbError::corrupt(key, "column directory overflow"))?;
    let total_head = HEADER_PREFIX_LEN
        .checked_add(schema_len)
        .and_then(|n| n.checked_add(dir_bytes))
        .ok_or_else(|| QdbError::corrupt(key, "header length overflow"))?;
    if head.len() < total_head {
        return Ok(HeadParse::NeedMore(total_head as u64));
    }
    let schema = codec::decode_schema(
        key,
        &head[HEADER_PREFIX_LEN..HEADER_PREFIX_LEN + schema_len],
    )?;
    if schema.fields().len() != num_cols {
        return Err(QdbError::corrupt(
            key,
            "QDB4 schema column count does not match directory",
        ));
    }
    let mut columns = Vec::with_capacity(num_cols);
    let mut pos = HEADER_PREFIX_LEN + schema_len;
    for _ in 0..num_cols {
        let offset = u64::from_le_bytes(head[pos..pos + 8].try_into().unwrap());
        let length = u32::from_le_bytes(head[pos + 8..pos + 12].try_into().unwrap());
        let codec = head[pos + 12];
        let flags = head[pos + 13];
        columns.push(ColumnDirEntry {
            offset,
            length,
            codec,
            flags,
        });
        pos += COL_ENTRY_LEN;
    }
    Ok(HeadParse::Header(Header {
        num_rows,
        schema,
        columns,
    }))
}

/// Parse and validate a complete `QDB4` header against `bytes`.
pub fn parse_header_full(key: &str, bytes: &[u8]) -> Result<Header> {
    match parse_head(key, bytes)? {
        HeadParse::Header(h) => {
            for col in &h.columns {
                let end = col
                    .offset
                    .checked_add(u64::from(col.length))
                    .ok_or_else(|| QdbError::corrupt(key, "column span overflow"))?;
                if end > bytes.len() as u64 {
                    return Err(QdbError::corrupt(key, "column payload outside segment"));
                }
            }
            Ok(h)
        }
        HeadParse::NeedMore(_) => Err(QdbError::corrupt(key, "truncated QDB4 header")),
    }
}

/// Narrow `window` (within `0..header.num_rows`) to rows whose index column (column 0) falls in
/// `[date_lo, date_hi]`. Uses O(1) arithmetic for `CODEC_LINEAR_I64` index columns.
pub fn find_date_window(
    key: &str,
    header: &Header,
    bytes: &[u8],
    window: (usize, usize),
    (date_lo, date_hi): (i64, i64),
) -> Result<(usize, usize)> {
    let (first, rows) = validate_window(key, header.num_rows, Some(window))?;
    if rows == 0 {
        return Ok((first, 0));
    }
    let entry = *header
        .columns
        .first()
        .ok_or_else(|| QdbError::corrupt(key, "missing index column"))?;
    let payload = &bytes[entry.offset as usize..entry.offset as usize + entry.length as usize];
    let field = header.schema.field(0);
    // O(1) fast path for non-null LinearI64 nanosecond timestamps (the common case).
    if (entry.flags & FLAG_HAS_NULLS) == 0
        && entry.codec == CODEC_LINEAR_I64
        && matches!(
            field.data_type(),
            DataType::Timestamp(arrow_schema::TimeUnit::Nanosecond, _)
        )
    {
        let mut c = Cursor::new(key, payload);
        let start = c.read_i64()?;
        let step = c.read_i64()?;
        if step > 0
            && let Ok(first_i64) = i64::try_from(first)
            && let Ok(last_i64) = i64::try_from(first + rows - 1)
            && let Some(win_start) = first_i64
                .checked_mul(step)
                .and_then(|d| start.checked_add(d))
            && let Some(win_end) = last_i64
                .checked_mul(step)
                .and_then(|d| start.checked_add(d))
        {
            if date_hi < win_start || date_lo > win_end {
                return Ok((first, 0));
            }
            let lo = if date_lo <= win_start {
                0usize
            } else {
                let diff = (date_lo as i128) - (win_start as i128);
                ((diff + (step as i128) - 1) / (step as i128)).min(rows as i128) as usize
            };
            let hi = if date_hi >= win_end {
                rows
            } else {
                let diff = (date_hi as i128) - (win_start as i128);
                ((diff / (step as i128)) + 1).clamp(0, rows as i128) as usize
            };
            return Ok((first + lo, hi.saturating_sub(lo)));
        }
    }
    // General fallback: decode only column 0 over `window` and binary-search.
    let col0 = decode_column_payload(
        key,
        entry,
        field,
        payload,
        header.num_rows,
        None,
        false,
        Some(window),
        None,
    )?;
    let ns = crate::frame::index_values(col0.as_ref())?;
    let a = ns.partition_point(|v| *v < date_lo);
    let b = ns.partition_point(|v| *v <= date_hi);
    Ok((first + a, b.saturating_sub(a)))
}

#[inline]
fn write_bytes_uninit(dst: &mut [MaybeUninit<u8>], src: &[u8]) {
    debug_assert_eq!(dst.len(), src.len());
    // SAFETY: `dst` and `src` have identical length and `MaybeUninit<u8>` has identical layout to `u8`.
    unsafe {
        std::ptr::copy_nonoverlapping(src.as_ptr(), dst.as_mut_ptr().cast::<u8>(), src.len());
    }
}

/// Decode a non-null fixed-width column directly into a caller-provided uninitialized byte slice
/// `dst` (length `rows * width`). Returns `Ok(true)` if decoded directly (initializing every byte
/// of `dst`), or `Ok(false)` if the column has nulls or uses an unsupported codec.
pub fn decode_fixed_column_into(
    key: &str,
    entry: ColumnDirEntry,
    field: &Field,
    payload: &[u8],
    num_rows: usize,
    window: (usize, usize),
    dst: &mut [MaybeUninit<u8>],
) -> Result<bool> {
    if (entry.flags & FLAG_HAS_NULLS) != 0 || entry.codec == CODEC_RAW {
        return Ok(false);
    }
    let dt = field.data_type();
    let Some(width) = dt.primitive_width() else {
        return Ok(false);
    };
    let (first, rows) = validate_window(key, num_rows, Some(window))?;
    let expected_bytes = rows
        .checked_mul(width)
        .ok_or_else(|| QdbError::corrupt(key, "direct decode size overflow"))?;
    if dst.len() != expected_bytes {
        return Err(QdbError::corrupt(
            key,
            "direct decode destination size mismatch",
        ));
    }
    if rows == 0 {
        return Ok(true);
    }
    match dt {
        DataType::Float64 => {
            #[cfg(target_endian = "little")]
            if entry.codec == CODEC_ALPRD64 && dst.as_ptr().align_offset(8) == 0 {
                // SAFETY: `dst` is 8-byte aligned, `dst.len() == rows * 8`, and `MaybeUninit<u64>`
                // imposes no initialization requirement on the backing bytes.
                let u64_dst = unsafe {
                    std::slice::from_raw_parts_mut(
                        dst.as_mut_ptr().cast::<MaybeUninit<u64>>(),
                        rows,
                    )
                };
                float::decode_alprd64_into(key, payload, num_rows, Some(window), u64_dst)?;
                return Ok(true);
            }
            if entry.codec == CODEC_CONSTANT {
                let v = Cursor::new(key, payload).read_u64()?.to_le_bytes();
                for ch in dst.as_chunks_mut::<8>().0 {
                    write_bytes_uninit(ch, &v);
                }
                return Ok(true);
            }
            if entry.codec == CODEC_PLAIN_FIXED && payload.first() == Some(&COMP_RAW) {
                let need = num_rows
                    .checked_mul(8)
                    .ok_or_else(|| QdbError::corrupt(key, "plain f64 length overflow"))?;
                if payload.len() != 1 + need {
                    return Err(QdbError::corrupt(key, "plain f64 length mismatch"));
                }
                write_bytes_uninit(dst, &payload[1 + first * 8..1 + (first + rows) * 8]);
                return Ok(true);
            }
            let vals =
                decode_u64_float_inner(key, entry.codec, payload, num_rows, Some(window), None)?;
            for (ch, &v) in dst.as_chunks_mut::<8>().0.iter_mut().zip(&vals) {
                write_bytes_uninit(ch, &v.to_le_bytes());
            }
            Ok(true)
        }
        dt if is_int64_like(dt) => {
            if entry.codec == CODEC_LINEAR_I64 {
                let mut c = Cursor::new(key, payload);
                let start = c.read_i64()?;
                let step = c.read_i64()?;
                let mut cur = start.wrapping_add((first as i64).wrapping_mul(step));
                #[cfg(target_endian = "little")]
                if dst.as_ptr().align_offset(8) == 0 {
                    // SAFETY: `dst` is 8-byte aligned and `dst.len() == rows * 8`.
                    let i64_dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            dst.as_mut_ptr().cast::<MaybeUninit<i64>>(),
                            rows,
                        )
                    };
                    for slot in i64_dst {
                        slot.write(cur);
                        cur = cur.wrapping_add(step);
                    }
                    return Ok(true);
                }
                for ch in dst.as_chunks_mut::<8>().0 {
                    write_bytes_uninit(ch, &cur.to_le_bytes());
                    cur = cur.wrapping_add(step);
                }
                return Ok(true);
            }
            if entry.codec == CODEC_CONSTANT {
                let v = Cursor::new(key, payload).read_i64()?.to_le_bytes();
                for ch in dst.as_chunks_mut::<8>().0 {
                    write_bytes_uninit(ch, &v);
                }
                return Ok(true);
            }
            if entry.codec == CODEC_PLAIN_FIXED && payload.first() == Some(&COMP_RAW) {
                let need = num_rows
                    .checked_mul(8)
                    .ok_or_else(|| QdbError::corrupt(key, "plain i64 length overflow"))?;
                if payload.len() != 1 + need {
                    return Err(QdbError::corrupt(key, "plain i64 length mismatch"));
                }
                write_bytes_uninit(dst, &payload[1 + first * 8..1 + (first + rows) * 8]);
                return Ok(true);
            }
            let vals = decode_i64_values(key, entry.codec, payload, num_rows, Some(window), None)?;
            for (ch, &v) in dst.as_chunks_mut::<8>().0.iter_mut().zip(&vals) {
                write_bytes_uninit(ch, &v.to_le_bytes());
            }
            Ok(true)
        }
        DataType::UInt64
        | DataType::Float32
        | DataType::Int32
        | DataType::UInt32
        | DataType::Date32
        | DataType::Time32(..)
        | DataType::Int16
        | DataType::UInt16
        | DataType::Int8
        | DataType::UInt8 => {
            let arr = decode_column_payload(
                key,
                entry,
                field,
                payload,
                num_rows,
                None,
                false,
                Some(window),
                None,
            )?;
            let data = arr.to_data();
            let raw = &data.buffers()[0].as_slice()
                [data.offset() * width..(data.offset() + rows) * width];
            write_bytes_uninit(dst, raw);
            Ok(true)
        }
        _ => Ok(false),
    }
}

// --------------------------------------------------------------------------- Null bitmap encoding

fn pack_null_bitmap(column: &ArrayRef, compression: Compression) -> Vec<u8> {
    let n = column.len();
    let null_count = column.null_count();
    let mut out = Vec::new();
    out.extend_from_slice(&(null_count as u32).to_le_bytes());
    if null_count == n {
        return out;
    }
    let bm_bytes = n.div_ceil(8);
    let mut raw = vec![0u8; bm_bytes];
    if let Some(nulls) = column.nulls() {
        for i in 0..n {
            if nulls.is_valid(i) {
                raw[i >> 3] |= 1 << (i & 7);
            }
        }
    }
    let (tag, stored) = compress_bitmap(&raw, compression);
    out.push(tag);
    out.extend_from_slice(&(stored.len() as u32).to_le_bytes());
    out.extend_from_slice(&stored);
    out
}

fn read_null_section<'a>(
    key: &str,
    payload: &'a [u8],
    num_rows: usize,
    flags: u8,
) -> Result<(usize, Option<NullBuffer>, &'a [u8])> {
    if (flags & FLAG_HAS_NULLS) == 0 {
        return Ok((num_rows, None, payload));
    }
    let mut c = Cursor::new(key, payload);
    let null_count = c.read_u32()? as usize;
    if null_count > num_rows {
        return Err(QdbError::corrupt(key, "null_count exceeds num_rows"));
    }
    if null_count == num_rows {
        return Ok((0, None, &payload[c.pos..]));
    }
    let tag = c.read_u8()?;
    let stored_len = c.read_u32()? as usize;
    let stored = c.read_slice(stored_len)?;
    let bm_len = num_rows.div_ceil(8);
    let raw = decompress_bytes(key, tag, bm_len, stored)?;
    let bb = BooleanBuffer::new(Buffer::from_vec(raw), 0, num_rows);
    let nb = NullBuffer::new(bb);
    if nb.null_count() != null_count {
        return Err(QdbError::corrupt(key, "null bitmap count mismatch"));
    }
    Ok((num_rows - null_count, Some(nb), &payload[c.pos..]))
}

// --------------------------------------------------------------------------- Integer helpers

pub(super) fn encode_i64_values(vals: &[i64], compression: Compression) -> (u8, Vec<u8>) {
    let n = vals.len();
    if n == 0 {
        return (CODEC_PLAIN_FIXED, vec![COMP_RAW]);
    }
    let first = vals[0];
    if vals.iter().all(|&v| v == first) {
        return (CODEC_CONSTANT, first.to_le_bytes().to_vec());
    }
    if n >= 3 {
        let step = vals[1].wrapping_sub(first);
        let mut linear = true;
        let mut expected = vals[1];
        for &v in &vals[2..] {
            expected = expected.wrapping_add(step);
            if v != expected {
                linear = false;
                break;
            }
        }
        if linear {
            let mut buf = Vec::with_capacity(16);
            buf.extend_from_slice(&first.to_le_bytes());
            buf.extend_from_slice(&step.to_le_bytes());
            return (CODEC_LINEAR_I64, buf);
        }
    }
    let raw_bytes = n * 8;
    let bp = bitpack::encode_i64(vals, 8, compression);
    // Try dictionary only if bitpack didn't already get <= 4 bits/val.
    let bp_len = bp.as_ref().map_or(raw_bytes, Vec::len);
    let dict = if bp_len > n / 2 + 32 {
        let u64s: Vec<u64> = vals.iter().map(|&v| v as u64).collect();
        string::encode_dict_u64(&u64s, compression, bp_len)
    } else {
        None
    };
    if let Some(d) = dict {
        return (CODEC_DICT, d);
    }
    if let Some(b) = bp {
        return (CODEC_BITPACK_INT, b);
    }
    // Fallback: raw or compressed fixed bytes.
    let mut raw = Vec::with_capacity(raw_bytes);
    for &v in vals {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    let (tag, stored) = compress_bytes(&raw, compression);
    let mut out = Vec::with_capacity(1 + stored.len());
    out.push(tag);
    out.extend_from_slice(&stored);
    (CODEC_PLAIN_FIXED, out)
}

pub(super) fn decode_i64_values(
    key: &str,
    codec: u8,
    payload: &[u8],
    count: usize,
    window: Option<(usize, usize)>,
    indices: Option<&[usize]>,
) -> Result<Vec<i64>> {
    match codec {
        CODEC_CONSTANT => {
            let mut c = Cursor::new(key, payload);
            let v = c.read_i64()?;
            let len = indices
                .map(<[usize]>::len)
                .unwrap_or_else(|| window.map_or(count, |(_, r)| r));
            check_alloc_bytes(key, len, 8)?;
            Ok(vec![v; len])
        }
        CODEC_LINEAR_I64 => {
            let mut c = Cursor::new(key, payload);
            let start = c.read_i64()?;
            let step = c.read_i64()?;
            if let Some(idxs) = indices {
                check_alloc_bytes(key, idxs.len(), 8)?;
                return Ok(idxs
                    .iter()
                    .map(|&i| start.wrapping_add((i as i64).wrapping_mul(step)))
                    .collect());
            }
            let (first, rows) = window.unwrap_or((0, count));
            check_alloc_bytes(key, rows, 8)?;
            let mut out = Vec::with_capacity(rows);
            let mut cur = start.wrapping_add((first as i64).wrapping_mul(step));
            for _ in 0..rows {
                out.push(cur);
                cur = cur.wrapping_add(step);
            }
            Ok(out)
        }
        CODEC_BITPACK_INT => bitpack::decode_i64(key, payload, count, window, indices),
        CODEC_DICT => {
            let u = string::decode_dict_u64(key, payload, count, window, indices)?;
            Ok(u.into_iter().map(|v| v as i64).collect())
        }
        CODEC_PLAIN_FIXED => {
            let u = decode_plain_u64(key, payload, count, window, indices)?;
            Ok(u.into_iter().map(|v| v as i64).collect())
        }
        _ => Err(QdbError::corrupt(key, "unexpected i64 codec")),
    }
}

// --------------------------------------------------------------------------- Float64 & SparseSentinel

fn encode_u64_float_into(
    vals: &[u64],
    compression: Compression,
    allow_sparse: bool,
    out: &mut Vec<u8>,
) -> u8 {
    let n = vals.len();
    if n == 0 {
        out.push(COMP_RAW);
        return CODEC_PLAIN_FIXED;
    }
    let first = vals[0];
    if vals.iter().all(|&v| v == first) {
        out.extend_from_slice(&first.to_le_bytes());
        return CODEC_CONSTANT;
    }
    let raw_bytes = n * 8;

    // 1. Check for a dominant sentinel value (>= 50% of sample, e.g. NaN or 0.0).
    if allow_sparse
        && n >= 64
        && let Some(sparse) = try_encode_sparse_f64(vals, compression, raw_bytes)
    {
        out.extend_from_slice(&sparse);
        return CODEC_SPARSE_SENTINEL;
    }

    // 2. Try ALP64 (exact decimal floats).
    if let Some(alp) = float::encode_alp64(vals, compression, raw_bytes) {
        if alp.len() <= n / 2 + 64 {
            out.extend_from_slice(&alp);
            return CODEC_ALP64;
        }
        if let Some(dict) = string::encode_dict_u64(vals, compression, alp.len()) {
            out.extend_from_slice(&dict);
            return CODEC_DICT;
        }
        out.extend_from_slice(&alp);
        return CODEC_ALP64;
    }

    // 3. Try low-cardinality Dict first (fast stack probe rejects high-cardinality floats in <1us),
    //    then ALPRD64 written directly into `out` (zero intermediate buffer copy!).
    if sample_low_cardinality_u64(vals)
        && let Some(dict) = string::encode_dict_u64(vals, compression, raw_bytes)
    {
        out.extend_from_slice(&dict);
        return CODEC_DICT;
    }
    if float::encode_alprd64_into(vals, raw_bytes, out) {
        return CODEC_ALPRD64;
    }

    // 4. Fallback: raw (or compressed if compressible).
    let (codec, body) = encode_plain_u64(vals, compression);
    out.extend_from_slice(&body);
    codec
}

fn encode_u64_float(vals: &[u64], compression: Compression, allow_sparse: bool) -> (u8, Vec<u8>) {
    let mut buf = Vec::new();
    let codec = encode_u64_float_into(vals, compression, allow_sparse, &mut buf);
    (codec, buf)
}

fn sample_low_cardinality_u64(vals: &[u64]) -> bool {
    let n = vals.len();
    if n < 16 {
        return false;
    }
    // Zero-allocation stack probe: 128-sample 2048-bit pigeonhole filter (256 bytes on stack).
    let sample_n = n.min(128);
    let step = (n / sample_n).max(1);
    let limit = sample_n / 3;
    let mut bits = [0u64; 32];
    let mut seen = 0usize;
    let mut i = 0;
    for _ in 0..sample_n {
        let v = vals[i];
        let h = ((v ^ (v >> 32)).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 53) as usize;
        let mask = 1u64 << (h & 63);
        let word = &mut bits[h >> 6];
        if (*word & mask) == 0 {
            *word |= mask;
            seen += 1;
            if seen > limit {
                return false;
            }
        }
        i += step;
    }
    true
}

fn try_encode_sparse_f64(
    vals: &[u64],
    compression: Compression,
    max_bytes: usize,
) -> Option<Vec<u8>> {
    let n = vals.len();
    let sample_n = n.min(256);
    let step = (n / sample_n).max(1);
    // Zero-allocation Boyer-Moore majority vote: guaranteed to find any value with >= 50% share.
    let mut candidate = 0u64;
    let mut votes = 0usize;
    let mut i = 0;
    for _ in 0..sample_n {
        let v = vals[i];
        if votes == 0 {
            candidate = v;
            votes = 1;
        } else if v == candidate {
            votes += 1;
        } else {
            votes -= 1;
        }
        i += step;
    }
    let mut hits = 0usize;
    i = 0;
    for _ in 0..sample_n {
        if vals[i] == candidate {
            hits += 1;
        }
        i += step;
    }
    if hits * 2 < sample_n {
        return None;
    }
    let sentinel = candidate;
    // Single pass: build 1-bit presence bitmap (1 = non-sentinel) and collect non-sentinel values.
    let bm_bytes = n.div_ceil(8);
    let mut bm = vec![0u8; bm_bytes];
    let mut non_sent = Vec::with_capacity(n - (n * hits / sample_n).min(n));
    for (idx, &v) in vals.iter().enumerate() {
        if v != sentinel {
            bm[idx >> 3] |= 1 << (idx & 7);
            non_sent.push(v);
        }
    }
    // Require at least 50% sentinel values overall.
    if non_sent.len() * 2 > n {
        return None;
    }
    let (bm_tag, bm_stored) = compress_bitmap(&bm, compression);
    let (inner_codec, inner_payload) = if non_sent.is_empty() {
        (CODEC_PLAIN_FIXED, vec![COMP_RAW])
    } else {
        encode_u64_float(&non_sent, compression, false)
    };
    let total = 8 + 1 + 4 + bm_stored.len() + 4 + 1 + inner_payload.len();
    if total >= max_bytes {
        return None;
    }
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&sentinel.to_le_bytes());
    out.push(bm_tag);
    out.extend_from_slice(&(bm_stored.len() as u32).to_le_bytes());
    out.extend_from_slice(&bm_stored);
    out.extend_from_slice(&(non_sent.len() as u32).to_le_bytes());
    out.push(inner_codec);
    out.extend_from_slice(&inner_payload);
    Some(out)
}

fn decode_sparse_f64(
    key: &str,
    payload: &[u8],
    count: usize,
    window: Option<(usize, usize)>,
    indices: Option<&[usize]>,
) -> Result<Vec<u64>> {
    check_alloc_bytes(key, count, 8)?;
    let mut c = Cursor::new(key, payload);
    let sentinel = c.read_u64()?;
    let bm_tag = c.read_u8()?;
    let bm_len = c.read_u32()? as usize;
    let bm_stored = c.read_slice(bm_len)?;
    let non_sent_count = c.read_u32()? as usize;
    if non_sent_count > count {
        return Err(QdbError::corrupt(key, "sparse count exceeds rows"));
    }
    let inner_codec = c.read_u8()?;
    if inner_codec == CODEC_SPARSE_SENTINEL {
        return Err(QdbError::corrupt(key, "nested sparse sentinel codec"));
    }
    let inner_payload = c.remaining();

    let bm_raw = decompress_bytes(key, bm_tag, count.div_ceil(8), bm_stored)?;
    let inner_vals: Vec<u64> = if non_sent_count == 0 {
        Vec::new()
    } else {
        decode_u64_float_inner(key, inner_codec, inner_payload, non_sent_count, None, None)?
    };

    let mut full = vec![sentinel; count];
    let mut d = 0usize;
    for (byte_idx, &byte) in bm_raw.iter().enumerate() {
        let mut bits = byte;
        while bits != 0 {
            let tz = bits.trailing_zeros() as usize;
            let row = byte_idx * 8 + tz;
            if row < count {
                if d >= inner_vals.len() {
                    return Err(QdbError::corrupt(key, "sparse bitmap popcount mismatch"));
                }
                full[row] = inner_vals[d];
                d += 1;
            }
            bits &= bits - 1;
        }
    }
    if d != non_sent_count {
        return Err(QdbError::corrupt(key, "sparse bitmap popcount mismatch"));
    }
    if let Some(idxs) = indices {
        return Ok(idxs.iter().map(|&i| full[i]).collect());
    }
    if let Some((first, rows)) = window {
        return Ok(full[first..first + rows].to_vec());
    }
    Ok(full)
}

fn decode_u64_float_inner(
    key: &str,
    codec: u8,
    payload: &[u8],
    count: usize,
    window: Option<(usize, usize)>,
    indices: Option<&[usize]>,
) -> Result<Vec<u64>> {
    match codec {
        CODEC_CONSTANT => {
            let mut c = Cursor::new(key, payload);
            let v = c.read_u64()?;
            let len = indices
                .map(<[usize]>::len)
                .unwrap_or_else(|| window.map_or(count, |(_, r)| r));
            check_alloc_bytes(key, len, 8)?;
            Ok(vec![v; len])
        }
        CODEC_ALP64 => float::decode_alp64(key, payload, count, window, indices),
        CODEC_ALPRD64 => float::decode_alprd64(key, payload, count, window, indices),
        CODEC_DICT => string::decode_dict_u64(key, payload, count, window, indices),
        CODEC_PLAIN_FIXED => decode_plain_u64(key, payload, count, window, indices),
        CODEC_SPARSE_SENTINEL => decode_sparse_f64(key, payload, count, window, indices),
        _ => Err(QdbError::corrupt(key, "unexpected float64 codec")),
    }
}

fn encode_plain_u64(vals: &[u64], compression: Compression) -> (u8, Vec<u8>) {
    let mut raw = Vec::with_capacity(vals.len() * 8);
    for &v in vals {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    let (tag, stored) = compress_bytes(&raw, compression);
    let mut out = Vec::with_capacity(1 + stored.len());
    out.push(tag);
    out.extend_from_slice(&stored);
    (CODEC_PLAIN_FIXED, out)
}

fn decode_plain_u64(
    key: &str,
    payload: &[u8],
    count: usize,
    window: Option<(usize, usize)>,
    indices: Option<&[usize]>,
) -> Result<Vec<u64>> {
    let mut c = Cursor::new(key, payload);
    let tag = c.read_u8()?;
    let stored = c.remaining();
    let raw_bytes = check_alloc_bytes(key, count, 8)?;
    if tag == COMP_RAW {
        if stored.len() != raw_bytes {
            return Err(QdbError::corrupt(key, "plain u64 length mismatch"));
        }
        if let Some(idxs) = indices {
            return Ok(idxs
                .iter()
                .map(|&i| u64::from_le_bytes(stored[i * 8..i * 8 + 8].try_into().unwrap()))
                .collect());
        }
        let (first, rows) = window.unwrap_or((0, count));
        return Ok(stored[first * 8..(first + rows) * 8]
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&ch| u64::from_le_bytes(ch))
            .collect());
    }
    let raw = decompress_bytes(key, tag, raw_bytes, stored)?;
    if let Some(idxs) = indices {
        return Ok(idxs
            .iter()
            .map(|&i| u64::from_le_bytes(raw[i * 8..i * 8 + 8].try_into().unwrap()))
            .collect());
    }
    let (first, rows) = window.unwrap_or((0, count));
    Ok(raw[first * 8..(first + rows) * 8]
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&ch| u64::from_le_bytes(ch))
        .collect())
}

// --------------------------------------------------------------------------- Raw IPC fallback

fn encode_raw_column(
    field: &FieldRef,
    col: &ArrayRef,
    compression: Compression,
) -> Result<Option<(u8, u8, Vec<u8>)>> {
    let schema = Arc::new(Schema::new(vec![field.clone()]));
    let batch = RecordBatch::try_new_with_options(
        schema.clone(),
        vec![col.clone()],
        &RecordBatchOptions::new().with_row_count(Some(col.len())),
    )?;
    let mut raw = Vec::new();
    let mut writer = StreamWriter::try_new(&mut raw, &schema)?;
    writer.write(&batch)?;
    writer.finish()?;
    drop(writer);
    if raw.len() > MAX_DECOMPRESSED_BYTES {
        return Ok(None);
    }
    let Ok(raw_len_u32) = u32::try_from(raw.len()) else {
        return Ok(None);
    };
    let (tag, stored) = compress_bytes(&raw, compression);
    let mut out = Vec::with_capacity(5 + stored.len());
    out.push(tag);
    out.extend_from_slice(&raw_len_u32.to_le_bytes());
    out.extend_from_slice(&stored);
    Ok(Some((CODEC_RAW, 0, out)))
}

fn decode_raw_column(key: &str, payload: &[u8]) -> Result<ArrayRef> {
    let mut c = Cursor::new(key, payload);
    let tag = c.read_u8()?;
    let raw_len = c.read_u32()? as usize;
    let raw = decompress_bytes(key, tag, raw_len, c.remaining())?;
    let mut reader =
        StreamReader::try_new(IoCursor::new(raw), None).map_err(|e| QdbError::corrupt(key, e))?;
    let batch = reader
        .next()
        .ok_or_else(|| QdbError::corrupt(key, "empty raw column IPC stream"))?
        .map_err(|e| QdbError::corrupt(key, e))?;
    if batch.num_columns() != 1 {
        return Err(QdbError::corrupt(key, "raw column IPC expected 1 column"));
    }
    Ok(batch.column(0).clone())
}

// --------------------------------------------------------------------------- Column dispatch

fn is_int64_like(dt: &DataType) -> bool {
    matches!(
        dt,
        DataType::Int64
            | DataType::Timestamp(..)
            | DataType::Date64
            | DataType::Time64(..)
            | DataType::Duration(..)
    )
}

fn is_int32_like(dt: &DataType) -> bool {
    matches!(
        dt,
        DataType::Int32 | DataType::Date32 | DataType::Time32(..)
    )
}

/// Encode one column directly into `out`, returning `Ok(Some((codec, flags)))`, or `Ok(None)`
/// if the column exceeds QDB4 per-column limits and the segment should fall back to Arrow IPC.
fn encode_column_into(
    field: &FieldRef,
    col: &ArrayRef,
    compression: Compression,
    out: &mut Vec<u8>,
) -> Result<Option<(u8, u8)>> {
    let n = col.len();
    let null_count = col.null_count();
    let has_nulls = null_count > 0;
    let dt = field.data_type();

    // Fast zero-copy direct-into-`out` path for non-null Float64 columns (eliminates all
    // per-column Vec allocations and intermediate copies on tall and wide float datasets!).
    if !has_nulls && matches!(dt, DataType::Float64) {
        if n.checked_mul(8).is_none_or(|b| b > MAX_DECOMPRESSED_BYTES) {
            return Ok(None);
        }
        let data = col.to_data();
        let raw = &data.buffers()[0].as_slice()[data.offset() * 8..(data.offset() + n) * 8];
        #[cfg(target_endian = "little")]
        let codec = if raw.as_ptr().align_offset(8) == 0 {
            // SAFETY: `raw` is 8-byte aligned and `raw.len() == n * 8`.
            let vals = unsafe { std::slice::from_raw_parts(raw.as_ptr().cast::<u64>(), n) };
            encode_u64_float_into(vals, compression, true, out)
        } else {
            let vals: Vec<u64> = raw
                .as_chunks::<8>()
                .0
                .iter()
                .map(|&c| u64::from_le_bytes(c))
                .collect();
            encode_u64_float_into(&vals, compression, true, out)
        };
        #[cfg(not(target_endian = "little"))]
        let codec = {
            let vals: Vec<u64> = raw
                .as_chunks::<8>()
                .0
                .iter()
                .map(|&c| u64::from_le_bytes(c))
                .collect();
            encode_u64_float_into(&vals, compression, true, out)
        };
        return Ok(Some((codec, 0)));
    }

    let Some((codec, flags, payload)) = encode_column(field, col, compression)? else {
        return Ok(None);
    };
    out.extend_from_slice(&payload);
    Ok(Some((codec, flags)))
}

fn encode_column(
    field: &FieldRef,
    col: &ArrayRef,
    compression: Compression,
) -> Result<Option<(u8, u8, Vec<u8>)>> {
    let n = col.len();
    let null_count = col.null_count();
    let has_nulls = null_count > 0;
    let dt = field.data_type();

    // All-null column of any flat type (including DataType::Null): 4-byte null_count section only.
    if has_nulls && null_count == n && !dt.is_nested() && !matches!(dt, DataType::Dictionary(..)) {
        return Ok(Some((
            CODEC_CONSTANT,
            FLAG_HAS_NULLS,
            pack_null_bitmap(col, compression),
        )));
    }

    let mut flags = if has_nulls { FLAG_HAS_NULLS } else { 0 };
    let null_prefix = if has_nulls {
        pack_null_bitmap(col, compression)
    } else {
        Vec::new()
    };

    match dt {
        DataType::Float64 => {
            let data = col.to_data();
            let raw = &data.buffers()[0].as_slice()[data.offset() * 8..(data.offset() + n) * 8];
            let (codec, body) = if !has_nulls {
                #[cfg(target_endian = "little")]
                if raw.as_ptr().align_offset(8) == 0 {
                    // SAFETY: `raw` is 8-byte aligned and `raw.len() == n * 8`.
                    let vals = unsafe { std::slice::from_raw_parts(raw.as_ptr().cast::<u64>(), n) };
                    encode_u64_float(vals, compression, true)
                } else {
                    let vals: Vec<u64> = raw
                        .as_chunks::<8>()
                        .0
                        .iter()
                        .map(|&c| u64::from_le_bytes(c))
                        .collect();
                    encode_u64_float(&vals, compression, true)
                }
                #[cfg(not(target_endian = "little"))]
                {
                    let vals: Vec<u64> = raw
                        .as_chunks::<8>()
                        .0
                        .iter()
                        .map(|&c| u64::from_le_bytes(c))
                        .collect();
                    encode_u64_float(&vals, compression, true)
                }
            } else {
                let vals: Vec<u64> = raw
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .enumerate()
                    .filter(|&(i, _)| col.is_valid(i))
                    .map(|(_, &c)| u64::from_le_bytes(c))
                    .collect();
                encode_u64_float(&vals, compression, true)
            };
            let mut out = null_prefix;
            out.extend_from_slice(&body);
            Ok(Some((codec, flags, out)))
        }
        DataType::Float32 => {
            let data = col.to_data();
            let raw = &data.buffers()[0].as_slice()[data.offset() * 4..(data.offset() + n) * 4];
            let vals: Vec<u32> = if !has_nulls {
                raw.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&c| u32::from_le_bytes(c))
                    .collect()
            } else {
                raw.as_chunks::<4>()
                    .0
                    .iter()
                    .enumerate()
                    .filter(|&(i, _)| col.is_valid(i))
                    .map(|(_, &c)| u32::from_le_bytes(c))
                    .collect()
            };
            let first = vals[0];
            let (codec, body) = if vals.iter().all(|&v| v == first) {
                (CODEC_CONSTANT, first.to_le_bytes().to_vec())
            } else if let Some(alprd) = float::encode_alprd32(&vals, vals.len() * 4) {
                (CODEC_ALPRD32, alprd)
            } else {
                let mut raw_v = Vec::with_capacity(vals.len() * 4);
                for &v in &vals {
                    raw_v.extend_from_slice(&v.to_le_bytes());
                }
                let (tag, stored) = compress_bytes(&raw_v, compression);
                let mut buf = Vec::with_capacity(1 + stored.len());
                buf.push(tag);
                buf.extend_from_slice(&stored);
                (CODEC_PLAIN_FIXED, buf)
            };
            let mut out = null_prefix;
            out.extend_from_slice(&body);
            Ok(Some((codec, flags, out)))
        }
        dt if is_int64_like(dt) => {
            let data = col.to_data();
            let raw = &data.buffers()[0].as_slice()[data.offset() * 8..(data.offset() + n) * 8];
            let (codec, body) = if !has_nulls {
                #[cfg(target_endian = "little")]
                if raw.as_ptr().align_offset(8) == 0 {
                    // SAFETY: `raw` is 8-byte aligned and `raw.len() == n * 8`.
                    let vals = unsafe { std::slice::from_raw_parts(raw.as_ptr().cast::<i64>(), n) };
                    encode_i64_values(vals, compression)
                } else {
                    let vals: Vec<i64> = raw
                        .as_chunks::<8>()
                        .0
                        .iter()
                        .map(|&c| i64::from_le_bytes(c))
                        .collect();
                    encode_i64_values(&vals, compression)
                }
                #[cfg(not(target_endian = "little"))]
                {
                    let vals: Vec<i64> = raw
                        .as_chunks::<8>()
                        .0
                        .iter()
                        .map(|&c| i64::from_le_bytes(c))
                        .collect();
                    encode_i64_values(&vals, compression)
                }
            } else {
                let vals: Vec<i64> = raw
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .enumerate()
                    .filter(|&(i, _)| col.is_valid(i))
                    .map(|(_, &c)| i64::from_le_bytes(c))
                    .collect();
                encode_i64_values(&vals, compression)
            };
            let mut out = null_prefix;
            out.extend_from_slice(&body);
            Ok(Some((codec, flags, out)))
        }
        DataType::UInt64 => {
            let data = col.to_data();
            let raw = &data.buffers()[0].as_slice()[data.offset() * 8..(data.offset() + n) * 8];
            let vals: Vec<u64> = if !has_nulls {
                raw.as_chunks::<8>()
                    .0
                    .iter()
                    .map(|&c| u64::from_le_bytes(c))
                    .collect()
            } else {
                raw.as_chunks::<8>()
                    .0
                    .iter()
                    .enumerate()
                    .filter(|&(i, _)| col.is_valid(i))
                    .map(|(_, &c)| u64::from_le_bytes(c))
                    .collect()
            };
            // Values fitting in signed i64 can use the full i64 encoder (linear/FOR/delta/dict).
            let (codec, body) = if vals.iter().all(|&v| v <= i64::MAX as u64) {
                let i64s: Vec<i64> = vals.iter().map(|&v| v as i64).collect();
                encode_i64_values(&i64s, compression)
            } else {
                let first = vals[0];
                if vals.iter().all(|&v| v == first) {
                    (CODEC_CONSTANT, first.to_le_bytes().to_vec())
                } else if let Some(d) = string::encode_dict_u64(&vals, compression, vals.len() * 8)
                {
                    (CODEC_DICT, d)
                } else {
                    encode_plain_u64(&vals, compression)
                }
            };
            let mut out = null_prefix;
            out.extend_from_slice(&body);
            Ok(Some((codec, flags, out)))
        }
        dt if is_int32_like(dt) || matches!(dt, DataType::UInt32) => {
            let data = col.to_data();
            let raw = &data.buffers()[0].as_slice()[data.offset() * 4..(data.offset() + n) * 4];
            let unsigned = matches!(dt, DataType::UInt32);
            let vals: Vec<i64> = if !has_nulls {
                raw.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&c| {
                        if unsigned {
                            i64::from(u32::from_le_bytes(c))
                        } else {
                            i64::from(i32::from_le_bytes(c))
                        }
                    })
                    .collect()
            } else {
                raw.as_chunks::<4>()
                    .0
                    .iter()
                    .enumerate()
                    .filter(|&(i, _)| col.is_valid(i))
                    .map(|(_, &c)| {
                        if unsigned {
                            i64::from(u32::from_le_bytes(c))
                        } else {
                            i64::from(i32::from_le_bytes(c))
                        }
                    })
                    .collect()
            };
            let first = vals[0];
            let (codec, body) = if vals.iter().all(|&v| v == first) {
                (CODEC_CONSTANT, (first as u32).to_le_bytes().to_vec())
            } else if let Some(bp) = bitpack::encode_i64(&vals, 4, compression) {
                (CODEC_BITPACK_INT, bp)
            } else {
                let mut raw_v = Vec::with_capacity(vals.len() * 4);
                for &v in &vals {
                    raw_v.extend_from_slice(&(v as u32).to_le_bytes());
                }
                let (tag, stored) = compress_bytes(&raw_v, compression);
                let mut buf = Vec::with_capacity(1 + stored.len());
                buf.push(tag);
                buf.extend_from_slice(&stored);
                (CODEC_PLAIN_FIXED, buf)
            };
            let mut out = null_prefix;
            out.extend_from_slice(&body);
            Ok(Some((codec, flags, out)))
        }
        DataType::Int16 | DataType::UInt16 | DataType::Int8 | DataType::UInt8 => {
            let w = dt.primitive_width().expect("1 or 2");
            let signed = matches!(dt, DataType::Int8 | DataType::Int16);
            let data = col.to_data();
            let raw = &data.buffers()[0].as_slice()[data.offset() * w..(data.offset() + n) * w];
            let vals: Vec<i64> = (0..n)
                .filter(|&i| !has_nulls || col.is_valid(i))
                .map(|i| match (w, signed) {
                    (1, true) => i64::from(raw[i] as i8),
                    (1, false) => i64::from(raw[i]),
                    (2, true) => i64::from(i16::from_le_bytes(
                        raw[i * 2..i * 2 + 2].try_into().unwrap(),
                    )),
                    (2, false) => i64::from(u16::from_le_bytes(
                        raw[i * 2..i * 2 + 2].try_into().unwrap(),
                    )),
                    _ => unreachable!(),
                })
                .collect();
            let first = vals[0];
            let (codec, body) = if vals.iter().all(|&v| v == first) {
                let b = if w == 1 {
                    vec![first as u8]
                } else {
                    (first as u16).to_le_bytes().to_vec()
                };
                (CODEC_CONSTANT, b)
            } else if let Some(bp) = bitpack::encode_i64(&vals, w, compression) {
                (CODEC_BITPACK_INT, bp)
            } else {
                let mut raw_v = Vec::with_capacity(vals.len() * w);
                for &v in &vals {
                    if w == 1 {
                        raw_v.push(v as u8);
                    } else {
                        raw_v.extend_from_slice(&(v as u16).to_le_bytes());
                    }
                }
                let (tag, stored) = compress_bytes(&raw_v, compression);
                let mut buf = Vec::with_capacity(1 + stored.len());
                buf.push(tag);
                buf.extend_from_slice(&stored);
                (CODEC_PLAIN_FIXED, buf)
            };
            let mut out = null_prefix;
            out.extend_from_slice(&body);
            Ok(Some((codec, flags, out)))
        }
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Binary | DataType::LargeBinary => {
            let slices = collect_byte_slices(col, has_nulls);
            let non_null = slices.len();
            let data_total: usize = slices.iter().map(|s| s.len()).sum();
            if data_total > MAX_DECOMPRESSED_BYTES {
                return Ok(None);
            }
            let first = slices[0];
            let (codec, body) = if slices.iter().all(|&s| s == first) {
                let Ok(fl) = u32::try_from(first.len()) else {
                    return Ok(None);
                };
                let mut buf = Vec::with_capacity(4 + first.len());
                buf.extend_from_slice(&fl.to_le_bytes());
                buf.extend_from_slice(first);
                (CODEC_CONSTANT, buf)
            } else {
                let raw_bytes = data_total.saturating_add((non_null + 1).saturating_mul(4));
                if let Some(dict) = string::encode_dict_bytes(
                    slices.iter().copied(),
                    non_null,
                    compression,
                    raw_bytes,
                ) {
                    if matches!(dt, DataType::Utf8 | DataType::LargeUtf8) {
                        flags |= FLAG_DICT_STRINGS;
                    }
                    (CODEC_DICT, dict)
                } else if let Some(pd) =
                    string::encode_prefix_delta_bytes(&slices, compression, raw_bytes)
                {
                    (CODEC_PREFIX_DELTA_BYTES, pd)
                } else if let Some(pl) = string::encode_plain_bytes(&slices, compression) {
                    (CODEC_PLAIN_BYTES, pl)
                } else {
                    return Ok(None);
                }
            };
            let mut out = null_prefix;
            out.extend_from_slice(&body);
            Ok(Some((codec, flags, out)))
        }
        _ => encode_raw_column(field, col, compression),
    }
}

fn collect_byte_slices(col: &ArrayRef, has_nulls: bool) -> Vec<&[u8]> {
    let n = col.len();
    let non_null = n - col.null_count();
    let mut out = Vec::with_capacity(non_null);
    match col.data_type() {
        DataType::Utf8 => {
            let a = col.as_string::<i32>();
            for i in 0..n {
                if !has_nulls || a.is_valid(i) {
                    out.push(a.value(i).as_bytes());
                }
            }
        }
        DataType::LargeUtf8 => {
            let a = col.as_string::<i64>();
            for i in 0..n {
                if !has_nulls || a.is_valid(i) {
                    out.push(a.value(i).as_bytes());
                }
            }
        }
        DataType::Binary => {
            let a = col.as_binary::<i32>();
            for i in 0..n {
                if !has_nulls || a.is_valid(i) {
                    out.push(a.value(i));
                }
            }
        }
        DataType::LargeBinary => {
            let a = col.as_binary::<i64>();
            for i in 0..n {
                if !has_nulls || a.is_valid(i) {
                    out.push(a.value(i));
                }
            }
        }
        _ => unreachable!(),
    }
    out
}

fn make_primitive_array(
    key: &str,
    dt: &DataType,
    values: Buffer,
    len: usize,
    nulls: Option<NullBuffer>,
) -> Result<ArrayRef> {
    ArrayData::builder(dt.clone())
        .len(len)
        .add_buffer(values)
        .nulls(nulls)
        .build()
        .map(make_array)
        .map_err(|e| QdbError::corrupt(key, e))
}

fn finish_u64_primitive(
    key: &str,
    dt: &DataType,
    dense: Vec<u64>,
    num_rows: usize,
    nulls: Option<NullBuffer>,
    window: Option<(usize, usize)>,
    indices: Option<&[usize]>,
) -> Result<ArrayRef> {
    if let Some(nb) = nulls {
        check_alloc_bytes(key, num_rows, 8)?;
        let mut full = vec![0u64; num_rows];
        let mut d = 0usize;
        for (i, slot) in full.iter_mut().enumerate() {
            if nb.is_valid(i) {
                *slot = dense[d];
                d += 1;
            }
        }
        if let Some(idxs) = indices {
            let vals: Vec<u64> = idxs.iter().map(|&i| full[i]).collect();
            let valid: Vec<bool> = idxs.iter().map(|&i| nb.is_valid(i)).collect();
            return make_primitive_array(
                key,
                dt,
                Buffer::from_vec(vals),
                idxs.len(),
                Some(NullBuffer::from(valid)),
            );
        }
        let arr = make_primitive_array(key, dt, Buffer::from_vec(full), num_rows, Some(nb))?;
        return Ok(match window {
            Some((first, rows)) => arr.slice(first, rows),
            None => arr,
        });
    }
    let len = dense.len();
    make_primitive_array(key, dt, Buffer::from_vec(dense), len, None)
}

fn finish_small_primitive<T: arrow_buffer::ArrowNativeType + Default + Copy>(
    key: &str,
    dt: &DataType,
    dense: Vec<T>,
    num_rows: usize,
    nulls: Option<NullBuffer>,
    window: Option<(usize, usize)>,
    indices: Option<&[usize]>,
) -> Result<ArrayRef> {
    if let Some(nb) = nulls {
        check_alloc_bytes(key, num_rows, std::mem::size_of::<T>())?;
        let mut full = vec![T::default(); num_rows];
        let mut d = 0usize;
        for (i, slot) in full.iter_mut().enumerate() {
            if nb.is_valid(i) {
                *slot = dense[d];
                d += 1;
            }
        }
        if let Some(idxs) = indices {
            let vals: Vec<T> = idxs.iter().map(|&i| full[i]).collect();
            let valid: Vec<bool> = idxs.iter().map(|&i| nb.is_valid(i)).collect();
            return make_primitive_array(
                key,
                dt,
                Buffer::from_vec(vals),
                idxs.len(),
                Some(NullBuffer::from(valid)),
            );
        }
        let arr = make_primitive_array(key, dt, Buffer::from_vec(full), num_rows, Some(nb))?;
        return Ok(match window {
            Some((first, rows)) => arr.slice(first, rows),
            None => arr,
        });
    }
    let len = dense.len();
    make_primitive_array(key, dt, Buffer::from_vec(dense), len, None)
}

/// Decode one column payload (given its directory entry and schema field).
#[allow(clippy::too_many_arguments)]
pub fn decode_column_payload(
    key: &str,
    entry: ColumnDirEntry,
    field: &Field,
    payload: &[u8],
    num_rows: usize,
    target_type: Option<&DataType>,
    want_dict: bool,
    window: Option<(usize, usize)>,
    indices: Option<&[usize]>,
) -> Result<ArrayRef> {
    let stored_dt = field.data_type();
    let eff_dt = match (stored_dt, target_type) {
        (DataType::Utf8, Some(DataType::LargeUtf8)) => &DataType::LargeUtf8,
        (DataType::LargeUtf8, Some(DataType::Utf8)) => &DataType::Utf8,
        (DataType::Binary, Some(DataType::LargeBinary)) => &DataType::LargeBinary,
        (DataType::LargeBinary, Some(DataType::Binary)) => &DataType::Binary,
        _ => stored_dt,
    };

    if entry.codec == CODEC_RAW {
        let arr = decode_raw_column(key, payload)?;
        if arr.len() != num_rows {
            return Err(QdbError::corrupt(key, "raw column length mismatch"));
        }
        if let Some(idxs) = indices {
            let idx_arr =
                arrow_array::UInt32Array::from_iter_values(idxs.iter().map(|&i| i as u32));
            return Ok(arrow_select::take::take(arr.as_ref(), &idx_arr, None)?);
        }
        return Ok(match window {
            Some((first, rows)) => arr.slice(first, rows),
            None => arr,
        });
    }

    let (non_null, nulls, body) = read_null_section(key, payload, num_rows, entry.flags)?;
    if non_null == 0 {
        let out_len = indices
            .map(<[usize]>::len)
            .unwrap_or_else(|| window.map_or(num_rows, |(_, r)| r));
        if !matches!(eff_dt, DataType::Null) {
            check_alloc_bytes(key, out_len, eff_dt.primitive_width().unwrap_or(8))?;
        }
        return Ok(new_null_array(eff_dt, out_len));
    }

    // When nulls exist, decode all `non_null` values first and slice/gather after scattering.
    let inner_win = if nulls.is_none() { window } else { None };
    let inner_idx = if nulls.is_none() { indices } else { None };

    match stored_dt {
        DataType::Float64 => {
            let vals =
                decode_u64_float_inner(key, entry.codec, body, non_null, inner_win, inner_idx)?;
            finish_u64_primitive(key, stored_dt, vals, num_rows, nulls, window, indices)
        }
        DataType::Float32 => {
            let vals: Vec<u32> = match entry.codec {
                CODEC_CONSTANT => {
                    let v = Cursor::new(key, body).read_u32()?;
                    let len = inner_idx
                        .map(<[usize]>::len)
                        .unwrap_or_else(|| inner_win.map_or(non_null, |(_, r)| r));
                    vec![v; len]
                }
                CODEC_ALPRD32 => float::decode_alprd32(key, body, non_null, inner_win, inner_idx)?,
                CODEC_PLAIN_FIXED => {
                    let mut c = Cursor::new(key, body);
                    let tag = c.read_u8()?;
                    let raw = decompress_bytes(key, tag, non_null * 4, c.remaining())?;
                    if let Some(idxs) = inner_idx {
                        idxs.iter()
                            .map(|&i| u32::from_le_bytes(raw[i * 4..i * 4 + 4].try_into().unwrap()))
                            .collect()
                    } else {
                        let (first, rows) = inner_win.unwrap_or((0, non_null));
                        raw[first * 4..(first + rows) * 4]
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .map(|&ch| u32::from_le_bytes(ch))
                            .collect()
                    }
                }
                _ => return Err(QdbError::corrupt(key, "unexpected float32 codec")),
            };
            finish_small_primitive(key, stored_dt, vals, num_rows, nulls, window, indices)
        }
        dt if is_int64_like(dt) => {
            let vals = decode_i64_values(key, entry.codec, body, non_null, inner_win, inner_idx)?;
            let uvals: Vec<u64> = vals.into_iter().map(|v| v as u64).collect();
            finish_u64_primitive(key, stored_dt, uvals, num_rows, nulls, window, indices)
        }
        DataType::UInt64 => {
            let vals: Vec<u64> = match entry.codec {
                CODEC_CONSTANT => {
                    let v = Cursor::new(key, body).read_u64()?;
                    let len = inner_idx
                        .map(<[usize]>::len)
                        .unwrap_or_else(|| inner_win.map_or(non_null, |(_, r)| r));
                    vec![v; len]
                }
                CODEC_LINEAR_I64 | CODEC_BITPACK_INT => {
                    decode_i64_values(key, entry.codec, body, non_null, inner_win, inner_idx)?
                        .into_iter()
                        .map(|v| v as u64)
                        .collect()
                }
                CODEC_DICT => string::decode_dict_u64(key, body, non_null, inner_win, inner_idx)?,
                CODEC_PLAIN_FIXED => decode_plain_u64(key, body, non_null, inner_win, inner_idx)?,
                _ => return Err(QdbError::corrupt(key, "unexpected uint64 codec")),
            };
            finish_u64_primitive(key, stored_dt, vals, num_rows, nulls, window, indices)
        }
        dt if is_int32_like(dt) || matches!(dt, DataType::UInt32) => {
            let vals: Vec<u32> = match entry.codec {
                CODEC_CONSTANT => {
                    let v = Cursor::new(key, body).read_u32()?;
                    let len = inner_idx
                        .map(<[usize]>::len)
                        .unwrap_or_else(|| inner_win.map_or(non_null, |(_, r)| r));
                    vec![v; len]
                }
                CODEC_BITPACK_INT => {
                    bitpack::decode_i64(key, body, non_null, inner_win, inner_idx)?
                        .into_iter()
                        .map(|v| v as u32)
                        .collect()
                }
                CODEC_PLAIN_FIXED => {
                    let mut c = Cursor::new(key, body);
                    let tag = c.read_u8()?;
                    let raw = decompress_bytes(key, tag, non_null * 4, c.remaining())?;
                    if let Some(idxs) = inner_idx {
                        idxs.iter()
                            .map(|&i| u32::from_le_bytes(raw[i * 4..i * 4 + 4].try_into().unwrap()))
                            .collect()
                    } else {
                        let (first, rows) = inner_win.unwrap_or((0, non_null));
                        raw[first * 4..(first + rows) * 4]
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .map(|&ch| u32::from_le_bytes(ch))
                            .collect()
                    }
                }
                _ => return Err(QdbError::corrupt(key, "unexpected int32 codec")),
            };
            finish_small_primitive(key, stored_dt, vals, num_rows, nulls, window, indices)
        }
        DataType::Int16 | DataType::UInt16 => {
            let vals: Vec<u16> = match entry.codec {
                CODEC_CONSTANT => {
                    let v = Cursor::new(key, body).read_u16()?;
                    let len = inner_idx
                        .map(<[usize]>::len)
                        .unwrap_or_else(|| inner_win.map_or(non_null, |(_, r)| r));
                    vec![v; len]
                }
                CODEC_BITPACK_INT => {
                    bitpack::decode_i64(key, body, non_null, inner_win, inner_idx)?
                        .into_iter()
                        .map(|v| v as u16)
                        .collect()
                }
                CODEC_PLAIN_FIXED => {
                    let mut c = Cursor::new(key, body);
                    let tag = c.read_u8()?;
                    let raw = decompress_bytes(key, tag, non_null * 2, c.remaining())?;
                    if let Some(idxs) = inner_idx {
                        idxs.iter()
                            .map(|&i| u16::from_le_bytes(raw[i * 2..i * 2 + 2].try_into().unwrap()))
                            .collect()
                    } else {
                        let (first, rows) = inner_win.unwrap_or((0, non_null));
                        raw[first * 2..(first + rows) * 2]
                            .as_chunks::<2>()
                            .0
                            .iter()
                            .map(|&ch| u16::from_le_bytes(ch))
                            .collect()
                    }
                }
                _ => return Err(QdbError::corrupt(key, "unexpected int16 codec")),
            };
            finish_small_primitive(key, stored_dt, vals, num_rows, nulls, window, indices)
        }
        DataType::Int8 | DataType::UInt8 => {
            let vals: Vec<u8> = match entry.codec {
                CODEC_CONSTANT => {
                    let v = Cursor::new(key, body).read_u8()?;
                    let len = inner_idx
                        .map(<[usize]>::len)
                        .unwrap_or_else(|| inner_win.map_or(non_null, |(_, r)| r));
                    vec![v; len]
                }
                CODEC_BITPACK_INT => {
                    bitpack::decode_i64(key, body, non_null, inner_win, inner_idx)?
                        .into_iter()
                        .map(|v| v as u8)
                        .collect()
                }
                CODEC_PLAIN_FIXED => {
                    let mut c = Cursor::new(key, body);
                    let tag = c.read_u8()?;
                    let raw = decompress_bytes(key, tag, non_null, c.remaining())?;
                    if let Some(idxs) = inner_idx {
                        idxs.iter().map(|&i| raw[i]).collect()
                    } else {
                        let (first, rows) = inner_win.unwrap_or((0, non_null));
                        raw[first..first + rows].to_vec()
                    }
                }
                _ => return Err(QdbError::corrupt(key, "unexpected int8 codec")),
            };
            finish_small_primitive(key, stored_dt, vals, num_rows, nulls, window, indices)
        }
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Binary | DataType::LargeBinary => {
            match entry.codec {
                CODEC_CONSTANT => {
                    let mut c = Cursor::new(key, body);
                    let slen = c.read_u32()? as usize;
                    let sbytes = c.read_slice(slen)?;
                    decode_constant_bytes(key, sbytes, num_rows, nulls, eff_dt, window, indices)
                }
                CODEC_DICT => {
                    let preserve = want_dict && (entry.flags & FLAG_DICT_STRINGS) != 0;
                    string::decode_dict_bytes(
                        key, body, num_rows, non_null, nulls, eff_dt, preserve, window, indices,
                    )
                }
                CODEC_PREFIX_DELTA_BYTES => {
                    let arr = string::decode_prefix_delta_bytes(
                        key, body, num_rows, non_null, nulls, eff_dt, window,
                    )?;
                    apply_indices_if_needed(arr, window, indices)
                }
                CODEC_PLAIN_BYTES => {
                    let arr = string::decode_plain_bytes(
                        key, body, num_rows, non_null, nulls, eff_dt, window,
                    )?;
                    apply_indices_if_needed(arr, window, indices)
                }
                _ => Err(QdbError::corrupt(key, "unexpected bytes codec")),
            }
        }
        _ => Err(QdbError::corrupt(key, "unsupported QDB4 column type")),
    }
}

fn apply_indices_if_needed(
    arr: ArrayRef,
    window: Option<(usize, usize)>,
    indices: Option<&[usize]>,
) -> Result<ArrayRef> {
    let Some(idxs) = indices else {
        return Ok(arr);
    };
    let base = window.map_or(0, |(f, _)| f);
    let rel = arrow_array::UInt32Array::from_iter_values(idxs.iter().map(|&i| (i - base) as u32));
    Ok(arrow_select::take::take(arr.as_ref(), &rel, None)?)
}

fn decode_constant_bytes(
    key: &str,
    val: &[u8],
    num_rows: usize,
    nulls: Option<NullBuffer>,
    target_type: &DataType,
    window: Option<(usize, usize)>,
    indices: Option<&[usize]>,
) -> Result<ArrayRef> {
    if matches!(target_type, DataType::Utf8 | DataType::LargeUtf8) {
        std::str::from_utf8(val).map_err(|e| QdbError::corrupt(key, e))?;
    }
    let out_nulls = match (nulls, indices, window) {
        (Some(nb), Some(idxs), _) => Some(NullBuffer::from(
            idxs.iter().map(|&i| nb.is_valid(i)).collect::<Vec<_>>(),
        )),
        (Some(nb), None, Some((first, rows))) => Some(nb.slice(first, rows)),
        (nb, _, _) => nb,
    };
    let rows = indices
        .map(<[usize]>::len)
        .unwrap_or_else(|| window.map_or(num_rows, |(_, r)| r));
    check_alloc_bytes(key, rows + 1, 8)?;
    let non_null = rows - out_nulls.as_ref().map_or(0, NullBuffer::null_count);
    let total_val_bytes = check_alloc_bytes(key, non_null, val.len())?;
    let mut buf = Vec::with_capacity(total_val_bytes);
    match target_type {
        DataType::Utf8 | DataType::Binary => {
            let mut offsets = Vec::with_capacity(rows + 1);
            offsets.push(0i32);
            for i in 0..rows {
                if out_nulls.as_ref().is_none_or(|nb| nb.is_valid(i)) {
                    buf.extend_from_slice(val);
                }
                offsets.push(
                    i32::try_from(buf.len())
                        .map_err(|_| QdbError::corrupt(key, "constant offsets > i32::MAX"))?,
                );
            }
            let ob = OffsetBuffer::new(ScalarBuffer::from(offsets));
            let b = Buffer::from_vec(buf);
            if matches!(target_type, DataType::Utf8) {
                Ok(Arc::new(
                    StringArray::try_new(ob, b, out_nulls)
                        .map_err(|e| QdbError::corrupt(key, e))?,
                ))
            } else {
                Ok(Arc::new(
                    BinaryArray::try_new(ob, b, out_nulls)
                        .map_err(|e| QdbError::corrupt(key, e))?,
                ))
            }
        }
        DataType::LargeUtf8 | DataType::LargeBinary => {
            let mut offsets = Vec::with_capacity(rows + 1);
            offsets.push(0i64);
            for i in 0..rows {
                if out_nulls.as_ref().is_none_or(|nb| nb.is_valid(i)) {
                    buf.extend_from_slice(val);
                }
                offsets.push(buf.len() as i64);
            }
            let ob = OffsetBuffer::new(ScalarBuffer::from(offsets));
            let b = Buffer::from_vec(buf);
            if matches!(target_type, DataType::LargeUtf8) {
                Ok(Arc::new(
                    LargeStringArray::try_new(ob, b, out_nulls)
                        .map_err(|e| QdbError::corrupt(key, e))?,
                ))
            } else {
                Ok(Arc::new(
                    LargeBinaryArray::try_new(ob, b, out_nulls)
                        .map_err(|e| QdbError::corrupt(key, e))?,
                ))
            }
        }
        _ => Err(QdbError::corrupt(
            key,
            "constant bytes target type mismatch",
        )),
    }
}

// --------------------------------------------------------------------------- Segment encode/decode

/// Encode `batch` into a `QDB4` columnar segment in a single pre-sized buffer (writing column
/// payloads directly into `out` and patching the column directory offsets at the end).
pub fn encode_segment(batch: &RecordBatch, compression: Compression) -> Result<Option<Bytes>> {
    let num_rows = batch.num_rows();
    if num_rows == 0 || num_rows > u32::MAX as usize || batch.num_columns() == 0 {
        return Ok(None);
    }
    let schema = batch.schema();
    // Bail out early if any column exceeds the per-column QDB4 decoded limit so valid large
    // writes always fall back to Arrow IPC rather than producing an unreadable QDB4 segment.
    for col in batch.columns() {
        if col.to_data().get_slice_memory_size().unwrap_or(0) > MAX_DECOMPRESSED_BYTES {
            return Ok(None);
        }
    }
    let bare_fields: Vec<FieldRef> = schema.fields().iter().cloned().collect();
    let bare = Schema::new(bare_fields);
    let schema_bytes = codec::encode_schema(&bare)?;
    let num_cols = schema.fields().len();

    let head_len = HEADER_PREFIX_LEN + schema_bytes.len() + num_cols * COL_ENTRY_LEN;
    // Estimate capacity generously for float-heavy segments so `out` never reallocates.
    let est_raw: usize = batch
        .columns()
        .iter()
        .map(|c| c.to_data().get_slice_memory_size().unwrap_or(0))
        .sum();
    let mut out = Vec::with_capacity(head_len + est_raw.min(16 << 20));
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&(num_rows as u32).to_le_bytes());
    out.extend_from_slice(&(num_cols as u32).to_le_bytes());
    out.extend_from_slice(&(schema_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&schema_bytes);
    let dir_pos = out.len();
    out.resize(head_len, 0);

    for (i, (field, col)) in schema.fields().iter().zip(batch.columns()).enumerate() {
        let start = out.len();
        let Some((codec, flags)) = encode_column_into(field, col, compression, &mut out)? else {
            return Ok(None);
        };
        let Ok(len) = u32::try_from(out.len() - start) else {
            return Ok(None);
        };
        let d = dir_pos + i * COL_ENTRY_LEN;
        out[d..d + 8].copy_from_slice(&(start as u64).to_le_bytes());
        out[d + 8..d + 12].copy_from_slice(&len.to_le_bytes());
        out[d + 12] = codec;
        out[d + 13] = flags;
    }
    Ok(Some(Bytes::from(out)))
}

fn validate_window(
    key: &str,
    total_rows: usize,
    window: Option<(usize, usize)>,
) -> Result<(usize, usize)> {
    match window {
        None => Ok((0, total_rows)),
        Some((first, rows)) => {
            if first.checked_add(rows).is_none_or(|end| end > total_rows) {
                return Err(QdbError::corrupt(key, "row window outside the segment"));
            }
            Ok((first, rows))
        }
    }
}

/// Decode a `QDB4` segment with optional column projection, decode hints, and row window.
pub fn decode_segment(
    key: &str,
    bytes: &[u8],
    projection: Option<&[usize]>,
    hints: &DecodeHints<'_>,
    window: Option<(usize, usize)>,
) -> Result<RecordBatch> {
    let header = parse_header_full(key, bytes)?;
    let (_, out_rows) = validate_window(key, header.num_rows, window)?;
    let all: Vec<usize>;
    let cols = match projection {
        Some(p) => p,
        None => {
            all = (0..header.columns.len()).collect();
            &all
        }
    };
    let mut fields = Vec::with_capacity(cols.len());
    let mut arrays = Vec::with_capacity(cols.len());
    for (pos, &c) in cols.iter().enumerate() {
        let entry = *header
            .columns
            .get(c)
            .ok_or_else(|| QdbError::corrupt(key, format!("column {c} outside the segment")))?;
        let field = header.schema.field(c);
        let payload = &bytes[entry.offset as usize..entry.offset as usize + entry.length as usize];
        let target = hints.target_types.and_then(|t| t.get(pos));
        let want_dict = hints.dict_positions.contains(&pos);
        let arr = decode_column_payload(
            key,
            entry,
            field,
            payload,
            header.num_rows,
            target,
            want_dict,
            window,
            None,
        )?;
        fields.push(Arc::new(
            field.clone().with_data_type(arr.data_type().clone()),
        ));
        arrays.push(arr);
    }
    Ok(RecordBatch::try_new_with_options(
        Arc::new(Schema::new(fields)),
        arrays,
        &RecordBatchOptions::new().with_row_count(Some(out_rows)),
    )?)
}

/// Two-phase filtered decode on a `QDB4` segment:
/// 1. Decode only `filter_cols` over `window`, evaluate `eval_mask`.
/// 2. Decode only `cols \ filter_cols`, using selective row gather when selectivity <= 25%.
#[allow(clippy::too_many_arguments)]
pub fn decode_segment_filtered(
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
    if cols.len() != target_types.len() || filter_cols.len() != filter_target_types.len() {
        return Err(QdbError::invalid(
            "decode_segment_filtered target_types length must match cols",
        ));
    }
    if cols.windows(2).any(|w| w[0] >= w[1]) || filter_cols.windows(2).any(|w| w[0] >= w[1]) {
        return Err(QdbError::invalid(
            "decode_segment_filtered requires strictly increasing column indices",
        ));
    }
    let header = parse_header_full(key, bytes)?;
    let (win_first, win_rows) = validate_window(key, header.num_rows, window)?;
    let n_fields = header.columns.len();
    for &c in cols.iter().chain(filter_cols.iter()) {
        if c >= n_fields {
            return Err(QdbError::corrupt(
                key,
                format!("column {c} outside the segment"),
            ));
        }
    }

    // Phase 1: decode only `filter_cols`.
    let p1_hints = DecodeHints {
        target_types: Some(filter_target_types),
        dict_positions: filter_dict_positions,
    };
    let mut p1_batch = decode_segment(key, bytes, Some(filter_cols), &p1_hints, window)?;
    // Cast schema-evolved columns (e.g. Null -> target) before evaluating filter.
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
    if mask.len() != win_rows {
        return Err(QdbError::invalid(
            "decode_segment_filtered mask length does not match window rows",
        ));
    }
    let mask = if Array::null_count(&mask) > 0 {
        arrow_select::filter::prep_null_mask_filter(&mask)
    } else {
        mask
    };
    let kept = mask.true_count();
    if kept == 0 {
        let fields: Vec<FieldRef> = cols
            .iter()
            .zip(target_types)
            .map(|(&c, dt)| Arc::new(Field::new(header.schema.field(c).name(), dt.clone(), true)))
            .collect();
        return Ok(RecordBatch::new_empty(Arc::new(Schema::new(fields))));
    }

    // Filter already-decoded columns needed in output.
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

    // Phase 2: use selective per-row gather when selectivity <= 25%; above 25%, decode the full
    // window (keeping ALPRD64's fused 16-float fast path) and filter the Arrow array.
    let selected_indices: Option<Vec<usize>> = if kept < win_rows && kept * 4 <= win_rows {
        let mut idxs = Vec::with_capacity(kept);
        for (rel, v) in mask.values().iter().enumerate() {
            if v {
                idxs.push(win_first + rel);
            }
        }
        Some(idxs)
    } else {
        None
    };

    let mut out_fields = Vec::with_capacity(cols.len());
    let mut out_cols = Vec::with_capacity(cols.len());
    for (out_pos, (&c, want)) in cols.iter().zip(target_types).enumerate() {
        let arr = if let Some(idx) = filter_cols.iter().position(|&fc| fc == c) {
            p1_filtered[idx].take().expect("filtered above")
        } else {
            let entry = header.columns[c];
            let field = header.schema.field(c);
            let payload =
                &bytes[entry.offset as usize..entry.offset as usize + entry.length as usize];
            let want_dict = output_dict_positions.contains(&out_pos);
            let mut arr = decode_column_payload(
                key,
                entry,
                field,
                payload,
                header.num_rows,
                Some(want),
                want_dict,
                window,
                selected_indices.as_deref(),
            )?;
            if selected_indices.is_none() && kept < win_rows {
                arr = arrow_select::filter::filter(arr.as_ref(), &mask)?;
            }
            let keep_dict = want_dict && matches!(arr.data_type(), DataType::Dictionary(..));
            if keep_dict || arr.data_type() == want {
                arr
            } else {
                arrow_cast::cast(&arr, want)?
            }
        };
        out_fields.push(Arc::new(Field::new(
            header.schema.field(c).name(),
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

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::builder::{Int32Builder, ListBuilder, StringBuilder, StructBuilder};
    use arrow_array::{
        Decimal128Array, FixedSizeBinaryArray, Float32Array, Float64Array, Int8Array, Int16Array,
        Int32Array, Int64Array, LargeBinaryArray, LargeStringArray, NullArray, StringArray,
        TimestampNanosecondArray, UInt8Array, UInt16Array, UInt32Array, UInt64Array,
    };
    use arrow_schema::Fields;

    fn make_batch(cols: Vec<(&str, ArrayRef)>) -> RecordBatch {
        let fields: Vec<FieldRef> = cols
            .iter()
            .map(|(n, a)| Arc::new(Field::new(*n, a.data_type().clone(), true)))
            .collect();
        let arrays: Vec<ArrayRef> = cols.into_iter().map(|(_, a)| a).collect();
        RecordBatch::try_new(Arc::new(Schema::new(fields)), arrays).unwrap()
    }

    #[test]
    fn all_codecs_round_trip_full_window_and_filtered() {
        let n = 40_000usize;
        // Deterministic PRNG (xorshift64*).
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        let mut next_u64 = || {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            s.wrapping_mul(0x2545_F491_4F6C_DD1D)
        };

        // 1. Linear timestamp (CODEC_LINEAR_I64)
        let ts_start = 1_704_067_200_000_000_000i64;
        let ts_step = 1_000_000_000i64;
        let ts = Arc::new(TimestampNanosecondArray::from_iter_values(
            (0..n as i64).map(|i| ts_start + i * ts_step),
        )) as ArrayRef;

        // 2. Constant int64 & constant float64 with -0.0 (CODEC_CONSTANT)
        let const_i64 = Arc::new(Int64Array::from(vec![42i64; n])) as ArrayRef;
        let const_neg_zero = Arc::new(Float64Array::from(vec![-0.0f64; n])) as ArrayRef;

        // 3. Scaled FOR bitpack + compressed periodic FOR + delta-block random walk
        let scaled_for = Arc::new(Int64Array::from_iter_values(
            (0..n).map(|_| 1000 + ((next_u64() % 500) as i64) * 10),
        )) as ArrayRef;
        let periodic_for = Arc::new(Int64Array::from_iter_values(
            (0..n).map(|i| (i * 7 % 5) as i64),
        )) as ArrayRef;
        let mut walk_v = 10_000i64;
        let delta_walk = Arc::new(Int64Array::from_iter_values((0..n).map(|_| {
            walk_v += (next_u64() % 21) as i64 - 10;
            walk_v
        }))) as ArrayRef;

        // 4. ALP64 exact decimals with -0.0, NaN, +Inf, -Inf exceptions
        let alp_vals: Vec<f64> = (0..n)
            .map(|i| match i {
                0 => -0.0,
                1 => f64::NAN,
                2 => f64::INFINITY,
                3 => f64::NEG_INFINITY,
                _ => ((10_000 + (i % 5000) as i64) as f64) / 100.0,
            })
            .collect();
        let alp = Arc::new(Float64Array::from(alp_vals)) as ArrayRef;

        // 5. ALPRD64 multi-chunk (>16,384 rows) normal floats + extreme exponent exceptions (>254 top-12)
        let mut alprd_vals = Vec::with_capacity(n);
        for i in 0..n {
            if i < 300 {
                // Inject >254 distinct top-12-bit sign+exponent patterns to force ALPRD exceptions.
                let top = ((i * 11) & 0x7FF) as u64;
                let mant = next_u64() & ((1u64 << 52) - 1);
                alprd_vals.push(f64::from_bits((top << 52) | mant));
            } else {
                // Normal-like double around [-4, 4] via Box-Muller-ish sum.
                let u = ((next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
                let v = ((next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
                alprd_vals.push((u + v - 1.0) * std::f64::consts::PI);
            }
        }
        let alprd = Arc::new(Float64Array::from(alprd_vals.clone())) as ArrayRef;

        // 6. ALPRD32 with partial nulls
        let alprd32 =
            Arc::new(Float32Array::from_iter((0..n).map(|i| {
                (i % 13 != 0).then(|| ((next_u64() >> 40) as f32) * 1e-6 - 8.0)
            }))) as ArrayRef;

        // 7. SparseSentinel (95% NaN + 90% 0.0)
        let sparse_nan = Arc::new(Float64Array::from_iter_values((0..n).map(|i| {
            if i % 20 == 0 {
                (i as f64) * 0.25
            } else {
                f64::NAN
            }
        }))) as ArrayRef;
        let sparse_zero = Arc::new(Float64Array::from_iter_values((0..n).map(|i| {
            if i % 10 == 0 {
                ((i % 97) as f64) + 0.5
            } else {
                0.0
            }
        }))) as ArrayRef;

        // 8. Dict strings, PrefixDelta strings, Plain high-entropy strings, Binary
        let tickers = ["AAPL", "MSFT", "GOOG", "AMZN", "NVDA", "META"];
        let dict_str = Arc::new(LargeStringArray::from_iter(
            (0..n).map(|i| (i % 17 != 0).then_some(tickers[i % tickers.len()])),
        )) as ArrayRef;
        let prefix_str =
            Arc::new(LargeStringArray::from_iter((0..n).map(|i| {
                (i % 29 != 0).then(|| format!("ORD-{:010}-SEG{}", i, i % 4))
            }))) as ArrayRef;
        let plain_str = Arc::new(StringArray::from_iter_values(
            (0..n).map(|_| format!("{:016x}", next_u64())),
        )) as ArrayRef;
        let dict_bin = Arc::new(LargeBinaryArray::from_iter_values(
            (0..n).map(|i| tickers[i % tickers.len()].as_bytes()),
        )) as ArrayRef;

        // 9. Small ints, unsigned ints, bools, all-null, and CODEC_RAW nested types
        let u64_col = Arc::new(UInt64Array::from_iter_values(
            (0..n).map(|i| u64::MAX - (i % 100) as u64),
        )) as ArrayRef;
        let i32_col = Arc::new(Int32Array::from_iter(
            (0..n).map(|i| (i % 9 != 0).then_some(i as i32)),
        )) as ArrayRef;
        let u32_col = Arc::new(UInt32Array::from_iter_values(
            (0..n).map(|i| (i % 700) as u32),
        )) as ArrayRef;
        let i16_col = Arc::new(Int16Array::from_iter_values(
            (0..n).map(|i| ((i % 200) as i16) - 100),
        )) as ArrayRef;
        let u16_col = Arc::new(UInt16Array::from_iter_values(
            (0..n).map(|i| (i % 500) as u16),
        )) as ArrayRef;
        let i8_col = Arc::new(Int8Array::from_iter_values(
            (0..n).map(|i| ((i % 20) as i8) - 10),
        )) as ArrayRef;
        let u8_col =
            Arc::new(UInt8Array::from_iter_values((0..n).map(|i| (i % 4) as u8))) as ArrayRef;
        let bool_col = Arc::new(BooleanArray::from_iter(
            (0..n).map(|i| (i % 11 != 0).then_some(i % 2 == 0)),
        )) as ArrayRef;
        let all_null_f64 = Arc::new(Float64Array::from(vec![None; n])) as ArrayRef;
        let null_type = Arc::new(NullArray::new(n)) as ArrayRef;

        // Nested Struct + List + FixedSizeBinary + Decimal128 (CODEC_RAW)
        let mut list = ListBuilder::new(Int32Builder::new());
        let mut structs = StructBuilder::from_fields(
            Fields::from(vec![
                Field::new("a", DataType::Int32, true),
                Field::new("b", DataType::Utf8, true),
            ]),
            n,
        );
        for i in 0..n {
            if i % 5 == 0 {
                list.values().append_value(i as i32);
            }
            list.append(i % 7 != 0);
            structs
                .field_builder::<Int32Builder>(0)
                .unwrap()
                .append_value(i as i32);
            structs
                .field_builder::<StringBuilder>(1)
                .unwrap()
                .append_option((i % 3 == 0).then_some("ok"));
            structs.append(i % 13 != 0);
        }
        let list_col = Arc::new(list.finish()) as ArrayRef;
        let struct_col = Arc::new(structs.finish()) as ArrayRef;
        let fixed_col = Arc::new(
            FixedSizeBinaryArray::try_from_iter((0..n as u32).map(|i| i.to_le_bytes())).unwrap(),
        ) as ArrayRef;
        let dec_col = Arc::new(
            Decimal128Array::from((0..n as i128).collect::<Vec<_>>())
                .with_precision_and_scale(18, 4)
                .unwrap(),
        ) as ArrayRef;

        let batch = make_batch(vec![
            ("ts", ts),
            ("const_i64", const_i64),
            ("const_neg_zero", const_neg_zero),
            ("scaled_for", scaled_for),
            ("periodic_for", periodic_for),
            ("delta_walk", delta_walk),
            ("alp", alp),
            ("alprd", alprd),
            ("alprd32", alprd32),
            ("sparse_nan", sparse_nan),
            ("sparse_zero", sparse_zero),
            ("dict_str", dict_str),
            ("prefix_str", prefix_str),
            ("plain_str", plain_str),
            ("dict_bin", dict_bin),
            ("u64_col", u64_col),
            ("i32_col", i32_col),
            ("u32_col", u32_col),
            ("i16_col", i16_col),
            ("u16_col", u16_col),
            ("i8_col", i8_col),
            ("u8_col", u8_col),
            ("bool_col", bool_col),
            ("all_null_f64", all_null_f64),
            ("null_type", null_type),
            ("list_col", list_col),
            ("struct_col", struct_col),
            ("fixed_col", fixed_col),
            ("dec_col", dec_col),
        ]);

        for compression in [Compression::Lz4, Compression::Zstd] {
            let bytes = encode_segment(&batch, compression).unwrap().unwrap();
            let header = parse_header_full("test", &bytes).unwrap();
            // Verify key codecs were actually selected.
            assert_eq!(header.columns[0].codec, CODEC_LINEAR_I64);
            assert_eq!(header.columns[1].codec, CODEC_CONSTANT);
            assert_eq!(header.columns[2].codec, CODEC_CONSTANT);
            assert_eq!(header.columns[3].codec, CODEC_BITPACK_INT);
            assert_eq!(header.columns[4].codec, CODEC_BITPACK_INT);
            assert_eq!(header.columns[5].codec, CODEC_BITPACK_INT);
            assert_eq!(header.columns[6].codec, CODEC_ALP64);
            assert_eq!(header.columns[7].codec, CODEC_ALPRD64);
            assert_eq!(header.columns[8].codec, CODEC_ALPRD32);
            assert_eq!(header.columns[9].codec, CODEC_SPARSE_SENTINEL);
            assert_eq!(header.columns[10].codec, CODEC_SPARSE_SENTINEL);
            assert_eq!(header.columns[11].codec, CODEC_DICT);
            assert_eq!(header.columns[12].codec, CODEC_PREFIX_DELTA_BYTES);
            assert_eq!(header.columns[13].codec, CODEC_PLAIN_BYTES);
            assert_eq!(header.columns[14].codec, CODEC_DICT);

            // Full decode round-trip (bitwise float equality including -0.0 and NaN).
            let decoded =
                decode_segment("test", &bytes, None, &DecodeHints::default(), None).unwrap();
            assert_eq!(decoded, batch, "{compression:?} full");
            let neg_z = decoded
                .column(2)
                .as_any()
                .downcast_ref::<Float64Array>()
                .unwrap();
            assert_eq!(neg_z.value(0).to_bits(), (-0.0f64).to_bits());
            let alp_out = decoded
                .column(6)
                .as_any()
                .downcast_ref::<Float64Array>()
                .unwrap();
            assert_eq!(alp_out.value(0).to_bits(), (-0.0f64).to_bits());

            // O(1) find_date_window on LinearI64 timestamp.
            let win = find_date_window(
                "test",
                &header,
                &bytes,
                (0, n),
                (ts_start + 15_000 * ts_step, ts_start + 25_000 * ts_step),
            )
            .unwrap();
            assert_eq!(win, (15_000, 10_001));

            // Windowed decode across ALPRD64 chunk boundaries (chunk = 16,384).
            let w = (16_300, 17_000);
            let win_dec =
                decode_segment("test", &bytes, None, &DecodeHints::default(), Some(w)).unwrap();
            assert_eq!(win_dec, batch.slice(w.0, w.1), "{compression:?} window");

            // Direct fixed-column decode into raw uninitialized buffer (used by DirectRead).
            let mut raw_alprd: Vec<MaybeUninit<u8>> = vec![MaybeUninit::uninit(); w.1 * 8];
            let alprd_entry = header.columns[7];
            let alprd_payload = &bytes[alprd_entry.offset as usize
                ..alprd_entry.offset as usize + alprd_entry.length as usize];
            let direct_ok = decode_fixed_column_into(
                "test",
                alprd_entry,
                header.schema.field(7),
                alprd_payload,
                header.num_rows,
                w,
                &mut raw_alprd,
            )
            .unwrap();
            assert!(direct_ok);
            // SAFETY: `decode_fixed_column_into` initialized every byte on `Ok(true)`.
            let raw_init: &[u8] = unsafe {
                std::slice::from_raw_parts(raw_alprd.as_ptr().cast::<u8>(), raw_alprd.len())
            };
            let got_f64: Vec<u64> = raw_init
                .as_chunks::<8>()
                .0
                .iter()
                .map(|&c| u64::from_le_bytes(c))
                .collect();
            let exp_f64: Vec<u64> = alprd_vals[w.0..w.0 + w.1]
                .iter()
                .map(|v| v.to_bits())
                .collect();
            assert_eq!(got_f64, exp_f64, "{compression:?} decode_fixed_column_into");

            // Selective two-phase filtered decode (dict preservation + sparse gather across chunks).
            let out_cols: Vec<usize> = (0..batch.num_columns()).collect();
            let target_types: Vec<DataType> = batch
                .schema()
                .fields()
                .iter()
                .map(|f| f.data_type().clone())
                .collect();
            let filtered = decode_segment_filtered(
                "test",
                &bytes,
                &out_cols,
                &target_types,
                &[],
                Some((100, 35_000)),
                &[0, 11],
                &[target_types[0].clone(), target_types[11].clone()],
                &[1],
                &|p1| {
                    // Verify dict_str stayed Dictionary in phase 1!
                    assert!(matches!(p1.column(1).data_type(), DataType::Dictionary(..)));
                    let ts_a = p1
                        .column(0)
                        .as_any()
                        .downcast_ref::<TimestampNanosecondArray>()
                        .unwrap();
                    Ok(BooleanArray::from_iter(
                        (0..p1.num_rows()).map(|i| Some(ts_a.value(i) % (50 * ts_step) == 0)),
                    ))
                },
            )
            .unwrap();
            let expected_slice = batch.slice(100, 35_000);
            let ts_exp = expected_slice
                .column(0)
                .as_any()
                .downcast_ref::<TimestampNanosecondArray>()
                .unwrap();
            let exp_mask = BooleanArray::from_iter(
                (0..expected_slice.num_rows()).map(|i| Some(ts_exp.value(i) % (50 * ts_step) == 0)),
            );
            let expected_filtered =
                arrow_select::filter::filter_record_batch(&expected_slice, &exp_mask).unwrap();
            assert_eq!(filtered, expected_filtered, "{compression:?} filtered");
        }
    }

    #[test]
    fn bitpack_handles_i64_extreme_range_without_overflow() {
        let vals = vec![i64::MIN, i64::MAX, 0, i64::MIN + 1, i64::MAX - 1];
        let batch = make_batch(vec![("x", Arc::new(Int64Array::from(vals)))]);
        let bytes = encode_segment(&batch, Compression::Lz4).unwrap().unwrap();
        let back = decode_segment("k", &bytes, None, &DecodeHints::default(), None).unwrap();
        assert_eq!(back, batch);
    }

    #[test]
    fn corrupt_and_truncated_qdb4_return_corrupt_error() {
        let batch = make_batch(vec![
            ("a", Arc::new(Int64Array::from(vec![1, 2, 3, 4]))),
            (
                "b",
                Arc::new(Float64Array::from(vec![1.25, 2.5, 3.75, 5.0])),
            ),
        ]);
        let valid = encode_segment(&batch, Compression::Lz4).unwrap().unwrap();

        // Bad magic
        let mut bad_magic = valid.to_vec();
        bad_magic[0..4].copy_from_slice(b"NOPE");
        assert!(matches!(
            decode_segment("k", &bad_magic, None, &DecodeHints::default(), None),
            Err(QdbError::Corrupt { .. })
        ));

        // Every strict prefix of the segment must return Corrupt, never panic.
        for cut in 0..valid.len() {
            let res = decode_segment("k", &valid[..cut], None, &DecodeHints::default(), None);
            assert!(
                matches!(res, Err(QdbError::Corrupt { .. })),
                "prefix {cut}/{} returned {res:?}",
                valid.len()
            );
        }

        // Out-of-bounds window and projection
        assert!(matches!(
            decode_segment("k", &valid, None, &DecodeHints::default(), Some((3, 5))),
            Err(QdbError::Corrupt { .. })
        ));
        assert!(matches!(
            decode_segment("k", &valid, Some(&[99]), &DecodeHints::default(), None),
            Err(QdbError::Corrupt { .. })
        ));

        // Unknown codec id in column directory
        let mut bad_codec = valid.to_vec();
        let schema_len = u32::from_le_bytes(bad_codec[12..16].try_into().unwrap()) as usize;
        bad_codec[HEADER_PREFIX_LEN + schema_len + 12] = 0xFE;
        assert!(matches!(
            decode_segment("k", &bad_codec, None, &DecodeHints::default(), None),
            Err(QdbError::Corrupt { .. })
        ));

        // Nested CODEC_SPARSE_SENTINEL must return Corrupt (no stack overflow).
        let mut nested_sparse = Vec::new();
        nested_sparse.extend_from_slice(&0u64.to_le_bytes()); // sentinel
        nested_sparse.push(COMP_RAW); // bm_tag
        nested_sparse.extend_from_slice(&1u32.to_le_bytes()); // bm_len
        nested_sparse.push(0x0F); // 4 non-sentinel bits
        nested_sparse.extend_from_slice(&4u32.to_le_bytes()); // non_sent_count
        nested_sparse.push(CODEC_SPARSE_SENTINEL); // nested!
        assert!(matches!(
            decode_sparse_f64("k", &nested_sparse, 4, None, None),
            Err(QdbError::Corrupt { .. })
        ));

        // Corrupt huge num_rows on CODEC_CONSTANT must return Corrupt (no OOM).
        let mut huge_rows = valid.to_vec();
        huge_rows[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(matches!(
            decode_segment("k", &huge_rows, None, &DecodeHints::default(), None),
            Err(QdbError::Corrupt { .. })
        ));

        // Corrupt LZ4 payload that decompresses to fewer bytes than `raw_len` returns Corrupt.
        let short_lz4 = lz4_flex::block::compress(&[1u8, 2, 3, 4]);
        assert!(matches!(
            decompress_bytes("k", COMP_LZ4, 16, &short_lz4),
            Err(QdbError::Corrupt { .. })
        ));

        // Corrupt unsorted exception indices in ALP64 return Corrupt (no underflow panic).
        let mut bad_alp = Vec::new();
        bad_alp.push(2u8); // exp = 2
        bad_alp.extend_from_slice(&2u32.to_le_bytes()); // exc_count = 2
        bad_alp.extend_from_slice(&3u32.to_le_bytes()); // idx 3
        bad_alp.extend_from_slice(&1u32.to_le_bytes()); // idx 1 (unsorted!)
        bad_alp.extend_from_slice(&0u64.to_le_bytes());
        bad_alp.extend_from_slice(&0u64.to_le_bytes());
        bad_alp.push(CODEC_CONSTANT);
        bad_alp.extend_from_slice(&8u32.to_le_bytes());
        bad_alp.extend_from_slice(&0i64.to_le_bytes());
        assert!(matches!(
            float::decode_alp64("k", &bad_alp, 10, Some((2, 5)), None),
            Err(QdbError::Corrupt { .. })
        ));

        // Corrupt ALPRD64 code outside `0..dict_len` (and != 255) returns Corrupt.
        let mut bad_alprd = Vec::new();
        bad_alprd.push(1u8); // dict_len = 1
        bad_alprd.extend_from_slice(&0x3FFu16.to_le_bytes()); // dict[0]
        bad_alprd.extend_from_slice(&[0u8; 15]); // right52 for 2 rows: (2/2)*13 + 0 + 2 = 15
        bad_alprd.push(0u8); // huff_syms = 0
        bad_alprd.extend_from_slice(&16_384u32.to_le_bytes()); // chunk_rows
        bad_alprd.extend_from_slice(&1u32.to_le_bytes()); // num_chunks = 1
        bad_alprd.push(2u8); // CODE_TAG_RAW_U8
        bad_alprd.extend_from_slice(&2u32.to_le_bytes()); // len = 2
        bad_alprd.extend_from_slice(&[0u8, 7u8]); // code 7 >= dict_len (1) and != 255!
        bad_alprd.extend_from_slice(&0u32.to_le_bytes()); // exc_count = 0
        assert!(matches!(
            float::decode_alprd64("k", &bad_alprd, 2, None, None),
            Err(QdbError::Corrupt { .. })
        ));

        // Duplicate / unsorted column indices in decode_segment_filtered return InvalidInput.
        let dup = decode_segment_filtered(
            "k",
            &valid,
            &[0, 0],
            &[DataType::Int64, DataType::Int64],
            &[],
            None,
            &[0],
            &[DataType::Int64],
            &[],
            &|b| Ok(BooleanArray::from(vec![true; b.num_rows()])),
        );
        assert!(matches!(dup, Err(QdbError::InvalidInput(_))));
    }

    #[test]
    fn bitpack_round_trips_every_width_small_counts_and_delta_tails() {
        // Every bit width 0..=64 across small counts 1..=70 (including < 8 packed bytes).
        for width in 0u8..=64 {
            let mask = if width == 64 {
                u64::MAX
            } else if width == 0 {
                0
            } else {
                (1u64 << width) - 1
            };
            for count in [1usize, 2, 3, 5, 7, 8, 9, 15, 16, 17, 31, 63, 70] {
                let vals: Vec<u64> = (0..count)
                    .map(|i| ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (i as u64)) & mask)
                    .collect();
                let mut packed = Vec::new();
                bitpack::pack_u64(&vals, width, &mut packed);
                let mut out_u64 = Vec::new();
                bitpack::unpack_range_u64(&packed, 0, count, width, &mut out_u64);
                assert_eq!(out_u64, vals, "u64 width={width} count={count}");

                if width <= 16 {
                    let mut out_i32 = Vec::new();
                    bitpack::unpack_range_i32(&packed, 0, count, width, &mut out_i32);
                    let exp_i32: Vec<i32> = vals.iter().map(|&v| v as i32).collect();
                    assert_eq!(out_i32, exp_i32, "i32 width={width} count={count}");
                }
            }
        }

        // Regression cases: tiny int/float columns and delta-block tail lengths 1024 + 1..=8.
        let tiny_batches = vec![
            make_batch(vec![("a", Arc::new(Int64Array::from(vec![0, 4095, 1])))]),
            make_batch(vec![(
                "b",
                Arc::new(Int32Array::from(vec![0, 100, 1, 2, 3, 4, 5])),
            )]),
            make_batch(vec![(
                "p",
                Arc::new(Float64Array::from_iter_values(
                    (0..16).map(|i| (1000 + i * 3) as f64 / 10.0),
                )),
            )]),
        ];
        for batch in tiny_batches {
            let bytes = encode_segment(&batch, Compression::Lz4).unwrap().unwrap();
            let back = decode_segment("k", &bytes, None, &DecodeHints::default(), None).unwrap();
            assert_eq!(back, batch);
        }

        for tail in 1..=8usize {
            let n = 1024 + tail;
            let mut acc = 1_704_067_200_000_000_000i64;
            let ts: Vec<i64> = (0..n)
                .map(|i| {
                    acc += 1_000_000_000 + ((i as i64 * 17) % 29);
                    acc
                })
                .collect();
            let batch = make_batch(vec![("ts", Arc::new(TimestampNanosecondArray::from(ts)))]);
            let bytes = encode_segment(&batch, Compression::Lz4).unwrap().unwrap();
            let back = decode_segment("k", &bytes, None, &DecodeHints::default(), None).unwrap();
            assert_eq!(back, batch, "delta tail {tail}");
        }
    }
}
