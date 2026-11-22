//! String, binary, and dictionary column codecs:
//!
//! - `Dict`: low-cardinality strings, binary, and 4/8-byte primitives with bit-packed codes
//!   (optionally Zstd/LZ4 compressed) and direct `Dictionary(Int32, Utf8)` decode when requested.
//! - `PrefixDeltaBytes`: blocked (4,096 rows) common-prefix compression + varint lengths +
//!   LZ4/Zstd for high-cardinality strings/binary sharing prefixes (IDs, URLs, paths, sorted keys).
//! - `PlainBytes`: blocked fallback with LZ4/Zstd compression for general variable-width data.

use std::sync::Arc;

use ahash::AHashMap;
use arrow_array::{
    ArrayRef, BinaryArray, DictionaryArray, Int32Array, LargeBinaryArray, LargeStringArray,
    StringArray,
};
use arrow_buffer::{Buffer, NullBuffer, OffsetBuffer, ScalarBuffer};
use arrow_schema::DataType;

use crate::error::{QdbError, Result};
use crate::model::Compression;

use super::bitpack;
use super::{
    COMP_RAW, Cursor, MAX_DECOMPRESSED_BYTES, check_alloc_bytes, compress_bytes, decompress_bytes,
    read_varint_u32, write_varint_u32,
};

const MAX_DICT_ENTRIES: usize = 65_535;
const PREFIX_BLOCK_SIZE: usize = 4_096;
const PLAIN_BLOCK_SIZE: usize = 8_192;

// --------------------------------------------------------------------------- Dict (strings/binary)

/// Try dictionary-encoding `values` (all non-null byte slices). Returns `None` if distinct values
/// exceed `min(values.len() / 4, 65_535)` or if the encoded size does not beat `max_bytes`.
pub fn encode_dict_bytes<'a>(
    values: impl Iterator<Item = &'a [u8]>,
    non_null: usize,
    compression: Compression,
    max_bytes: usize,
) -> Option<Vec<u8>> {
    let limit = (non_null / 4).min(MAX_DICT_ENTRIES);
    if limit == 0 {
        return None;
    }
    let mut map: AHashMap<&'a [u8], u32> = AHashMap::with_capacity(limit.min(1024));
    let mut dict_offsets: Vec<u32> = Vec::with_capacity(limit.min(1024) + 1);
    dict_offsets.push(0);
    let mut dict_bytes: Vec<u8> = Vec::new();
    let mut codes: Vec<u64> = Vec::with_capacity(non_null);

    for v in values {
        let code = if let Some(&id) = map.get(v) {
            id
        } else {
            if map.len() >= limit {
                return None;
            }
            let id = map.len() as u32;
            dict_bytes.extend_from_slice(v);
            let end = i32::try_from(dict_bytes.len()).ok()? as u32;
            dict_offsets.push(end);
            map.insert(v, id);
            id
        };
        codes.push(u64::from(code));
    }

    let dict_len = map.len();
    let bit_width = bitpack::bits_needed((dict_len.saturating_sub(1)) as u64);

    // Serialize dictionary buffer: `[u32; dict_len + 1]` offsets + `dict_bytes`.
    let dict_raw_len = (dict_len + 1)
        .checked_mul(4)?
        .checked_add(dict_bytes.len())?;
    if dict_raw_len > MAX_DECOMPRESSED_BYTES {
        return None;
    }
    let mut dict_raw = Vec::with_capacity(dict_raw_len);
    for &off in &dict_offsets {
        dict_raw.extend_from_slice(&off.to_le_bytes());
    }
    dict_raw.extend_from_slice(&dict_bytes);
    let (dict_comp, dict_stored) = if dict_raw.len() >= 128 {
        compress_bytes(&dict_raw, compression)
    } else {
        (COMP_RAW, dict_raw.clone())
    };

    // Pack codes at `bit_width` bits/value; compress packed codes only when it saves >= 10%
    // (keeps O(1) random access for uniform/high-entropy codes while shrinking skewed/sorted ones).
    let packed_len = bitpack::packed_bytes(non_null, bit_width);
    if packed_len > MAX_DECOMPRESSED_BYTES {
        return None;
    }
    let mut packed_codes = Vec::with_capacity(packed_len);
    bitpack::pack_u64(&codes, bit_width, &mut packed_codes);
    let (codes_comp, codes_stored) = if packed_codes.len() >= 256 {
        compress_bytes(&packed_codes, compression)
    } else {
        (COMP_RAW, packed_codes)
    };

    let total = 4 + 1 + 4 + 4 + dict_stored.len() + 1 + 1 + 4 + codes_stored.len();
    if total >= max_bytes {
        return None;
    }

    let dict_len_u32 = u32::try_from(dict_len).ok()?;
    let dict_raw_u32 = u32::try_from(dict_raw.len()).ok()?;
    let dict_stored_u32 = u32::try_from(dict_stored.len()).ok()?;
    let codes_stored_u32 = u32::try_from(codes_stored.len()).ok()?;

    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&dict_len_u32.to_le_bytes());
    out.push(dict_comp);
    out.extend_from_slice(&dict_raw_u32.to_le_bytes());
    out.extend_from_slice(&dict_stored_u32.to_le_bytes());
    out.extend_from_slice(&dict_stored);
    out.push(bit_width);
    out.push(codes_comp);
    out.extend_from_slice(&codes_stored_u32.to_le_bytes());
    out.extend_from_slice(&codes_stored);
    Some(out)
}

/// Decode a `CODEC_DICT` string/binary column.
///
/// When `want_dict` is true (only valid for `Utf8`/`LargeUtf8` target), returns
/// `Dictionary(Int32, Utf8)` directly without expanding strings.
#[allow(clippy::too_many_arguments)]
pub fn decode_dict_bytes(
    key: &str,
    payload: &[u8],
    num_rows: usize,
    non_null: usize,
    nulls: Option<NullBuffer>,
    target_type: &DataType,
    want_dict: bool,
    window: Option<(usize, usize)>,
    indices: Option<&[usize]>,
) -> Result<ArrayRef> {
    let mut c = Cursor::new(key, payload);
    let dict_len = c.read_u32()? as usize;
    if dict_len == 0 || dict_len > MAX_DICT_ENTRIES {
        return Err(QdbError::corrupt(key, "invalid dict_len"));
    }
    let dict_comp = c.read_u8()?;
    let dict_raw_len = c.read_u32()? as usize;
    let dict_stored_len = c.read_u32()? as usize;
    let dict_stored = c.read_slice(dict_stored_len)?;
    let dict_raw = decompress_bytes(key, dict_comp, dict_raw_len, dict_stored)?;

    let offsets_bytes = (dict_len + 1)
        .checked_mul(4)
        .ok_or_else(|| QdbError::corrupt(key, "dict offsets overflow"))?;
    if dict_raw.len() < offsets_bytes {
        return Err(QdbError::corrupt(key, "truncated dict offsets"));
    }
    let mut dict_offsets = Vec::with_capacity(dict_len + 1);
    let mut prev_off = 0u32;
    for &chunk in dict_raw[..offsets_bytes].as_chunks::<4>().0 {
        let off = u32::from_le_bytes(chunk);
        if off < prev_off || (off as usize) > dict_raw.len() - offsets_bytes {
            return Err(QdbError::corrupt(key, "invalid dict string offset"));
        }
        dict_offsets.push(off);
        prev_off = off;
    }
    let dict_data = &dict_raw[offsets_bytes..];

    let bit_width = c.read_u8()?;
    if bit_width > 16 {
        return Err(QdbError::corrupt(key, "invalid dict bit_width"));
    }
    let codes_comp = c.read_u8()?;
    let codes_stored_len = c.read_u32()? as usize;
    let codes_stored = c.read_slice(codes_stored_len)?;
    let raw_codes_len = bitpack::packed_bytes(non_null, bit_width);

    // Fast path: no nulls & raw bitpacked codes -> O(1) windowing / selective gather!
    let (keys_i32, out_nulls) = if let Some(nb) = nulls {
        check_alloc_bytes(key, num_rows, 4)?;
        let packed = decompress_bytes(key, codes_comp, raw_codes_len, codes_stored)?;
        let mut dense = Vec::with_capacity(non_null);
        bitpack::unpack_range_i32(&packed, 0, non_null, bit_width, &mut dense);
        if dense.iter().any(|&v| (v as usize) >= dict_len) {
            return Err(QdbError::corrupt(key, "dict code out of range"));
        }
        let mut full = vec![0i32; num_rows];
        let mut d = 0usize;
        for (i, slot) in full.iter_mut().enumerate() {
            if nb.is_valid(i) {
                *slot = dense[d];
                d += 1;
            }
        }
        if let Some(idxs) = indices {
            let mut k = Vec::with_capacity(idxs.len());
            let mut valid = Vec::with_capacity(idxs.len());
            for &i in idxs {
                k.push(full[i]);
                valid.push(nb.is_valid(i));
            }
            (k, Some(NullBuffer::from(valid)))
        } else if let Some((first, rows)) = window {
            (
                full[first..first + rows].to_vec(),
                Some(nb.slice(first, rows)),
            )
        } else {
            (full, Some(nb))
        }
    } else {
        let packed_owned;
        let packed: &[u8] = if codes_comp == COMP_RAW {
            if codes_stored.len() != raw_codes_len {
                return Err(QdbError::corrupt(key, "dict codes length mismatch"));
            }
            codes_stored
        } else {
            packed_owned = decompress_bytes(key, codes_comp, raw_codes_len, codes_stored)?;
            &packed_owned
        };
        if let Some(idxs) = indices {
            check_alloc_bytes(key, idxs.len(), 4)?;
            let mut k = Vec::with_capacity(idxs.len());
            for &i in idxs {
                if i >= non_null {
                    return Err(QdbError::corrupt(key, "dict gather index out of bounds"));
                }
                let v = bitpack::unpack_one_u64(packed, i, bit_width) as i32;
                if (v as usize) >= dict_len {
                    return Err(QdbError::corrupt(key, "dict code out of range"));
                }
                k.push(v);
            }
            (k, None)
        } else {
            let (first, rows) = window.unwrap_or((0, num_rows));
            check_alloc_bytes(key, rows, 4)?;
            let mut k = Vec::with_capacity(rows);
            bitpack::unpack_range_i32(packed, first, rows, bit_width, &mut k);
            if k.iter().any(|&v| (v as usize) >= dict_len) {
                return Err(QdbError::corrupt(key, "dict code out of range"));
            }
            (k, None)
        }
    };

    let is_utf8 = matches!(target_type, DataType::Utf8 | DataType::LargeUtf8);
    if want_dict && is_utf8 {
        let offsets_i32: Vec<i32> = dict_offsets
            .iter()
            .map(|&o| {
                i32::try_from(o).map_err(|_| QdbError::corrupt(key, "dict offset > i32::MAX"))
            })
            .collect::<Result<_>>()?;
        let dict_arr = StringArray::try_new(
            OffsetBuffer::new(ScalarBuffer::from(offsets_i32)),
            Buffer::from_slice_ref(dict_data),
            None,
        )
        .map_err(|e| QdbError::corrupt(key, e))?;
        let keys_arr = Int32Array::new(ScalarBuffer::from(keys_i32), out_nulls);
        let dict =
            DictionaryArray::<arrow_array::types::Int32Type>::try_new(keys_arr, Arc::new(dict_arr))
                .map_err(|e| QdbError::corrupt(key, e))?;
        return Ok(Arc::new(dict));
    }

    // Validate UTF-8 once on the compact dictionary instead of per expanded row.
    if is_utf8 {
        std::str::from_utf8(dict_data).map_err(|e| QdbError::corrupt(key, e))?;
    }

    // Compute exact total expanded byte length to avoid reallocations (and cap against OOM bombs).
    let mut total_bytes = 0usize;
    if let Some(ref nb) = out_nulls {
        for (i, &code) in keys_i32.iter().enumerate() {
            if nb.is_valid(i) {
                let u = code as usize;
                let add = (dict_offsets[u + 1] - dict_offsets[u]) as usize;
                total_bytes = total_bytes
                    .checked_add(add)
                    .filter(|&b| b <= MAX_DECOMPRESSED_BYTES)
                    .ok_or_else(|| QdbError::corrupt(key, "dict expansion exceeds limit"))?;
            }
        }
    } else {
        for &code in &keys_i32 {
            let u = code as usize;
            let add = (dict_offsets[u + 1] - dict_offsets[u]) as usize;
            total_bytes = total_bytes
                .checked_add(add)
                .filter(|&b| b <= MAX_DECOMPRESSED_BYTES)
                .ok_or_else(|| QdbError::corrupt(key, "dict expansion exceeds limit"))?;
        }
    }

    let mut values = Vec::with_capacity(total_bytes);
    match target_type {
        DataType::Utf8 | DataType::Binary => {
            let mut offsets = Vec::with_capacity(keys_i32.len() + 1);
            offsets.push(0i32);
            if let Some(ref nb) = out_nulls {
                for (i, &code) in keys_i32.iter().enumerate() {
                    if nb.is_valid(i) {
                        let u = code as usize;
                        values.extend_from_slice(
                            &dict_data[dict_offsets[u] as usize..dict_offsets[u + 1] as usize],
                        );
                    }
                    offsets.push(
                        i32::try_from(values.len())
                            .map_err(|_| QdbError::corrupt(key, "expanded offsets > i32::MAX"))?,
                    );
                }
            } else {
                for &code in &keys_i32 {
                    let u = code as usize;
                    values.extend_from_slice(
                        &dict_data[dict_offsets[u] as usize..dict_offsets[u + 1] as usize],
                    );
                    offsets.push(
                        i32::try_from(values.len())
                            .map_err(|_| QdbError::corrupt(key, "expanded offsets > i32::MAX"))?,
                    );
                }
            }
            let ob = OffsetBuffer::new(ScalarBuffer::from(offsets));
            let buf = Buffer::from_vec(values);
            if matches!(target_type, DataType::Utf8) {
                Ok(Arc::new(
                    StringArray::try_new(ob, buf, out_nulls)
                        .map_err(|e| QdbError::corrupt(key, e))?,
                ))
            } else {
                Ok(Arc::new(
                    BinaryArray::try_new(ob, buf, out_nulls)
                        .map_err(|e| QdbError::corrupt(key, e))?,
                ))
            }
        }
        DataType::LargeUtf8 | DataType::LargeBinary => {
            let mut offsets = Vec::with_capacity(keys_i32.len() + 1);
            offsets.push(0i64);
            if let Some(ref nb) = out_nulls {
                for (i, &code) in keys_i32.iter().enumerate() {
                    if nb.is_valid(i) {
                        let u = code as usize;
                        values.extend_from_slice(
                            &dict_data[dict_offsets[u] as usize..dict_offsets[u + 1] as usize],
                        );
                    }
                    offsets.push(values.len() as i64);
                }
            } else {
                for &code in &keys_i32 {
                    let u = code as usize;
                    values.extend_from_slice(
                        &dict_data[dict_offsets[u] as usize..dict_offsets[u + 1] as usize],
                    );
                    offsets.push(values.len() as i64);
                }
            }
            let ob = OffsetBuffer::new(ScalarBuffer::from(offsets));
            let buf = Buffer::from_vec(values);
            if matches!(target_type, DataType::LargeUtf8) {
                Ok(Arc::new(
                    LargeStringArray::try_new(ob, buf, out_nulls)
                        .map_err(|e| QdbError::corrupt(key, e))?,
                ))
            } else {
                Ok(Arc::new(
                    LargeBinaryArray::try_new(ob, buf, out_nulls)
                        .map_err(|e| QdbError::corrupt(key, e))?,
                ))
            }
        }
        _ => Err(QdbError::corrupt(key, "dict bytes target type mismatch")),
    }
}

// --------------------------------------------------------------------------- Dict (primitives)

/// Dictionary-encode 8-byte primitive bit patterns (`u64`) when `distinct <= non_null / 4`.
pub fn encode_dict_u64(
    vals: &[u64],
    compression: Compression,
    max_bytes: usize,
) -> Option<Vec<u8>> {
    let n = vals.len();
    let limit = (n / 4).min(MAX_DICT_ENTRIES);
    if limit == 0 {
        return None;
    }
    let mut map: AHashMap<u64, u32> = AHashMap::with_capacity(limit.min(1024));
    let mut dict: Vec<u64> = Vec::with_capacity(limit.min(1024));
    let mut codes: Vec<u64> = Vec::with_capacity(n);
    for &v in vals {
        let code = if let Some(&id) = map.get(&v) {
            id
        } else {
            if map.len() >= limit {
                return None;
            }
            let id = map.len() as u32;
            dict.push(v);
            map.insert(v, id);
            id
        };
        codes.push(u64::from(code));
    }
    let dict_len = dict.len();
    let bit_width = bitpack::bits_needed((dict_len.saturating_sub(1)) as u64);
    let mut packed_codes = Vec::with_capacity(bitpack::packed_bytes(n, bit_width));
    bitpack::pack_u64(&codes, bit_width, &mut packed_codes);
    let (codes_comp, codes_stored) = if packed_codes.len() >= 256 {
        compress_bytes(&packed_codes, compression)
    } else {
        (COMP_RAW, packed_codes)
    };
    let total = 4 + dict_len * 8 + 1 + 1 + 4 + codes_stored.len();
    if total >= max_bytes {
        return None;
    }
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&(dict_len as u32).to_le_bytes());
    for &v in &dict {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out.push(bit_width);
    out.push(codes_comp);
    out.extend_from_slice(&(codes_stored.len() as u32).to_le_bytes());
    out.extend_from_slice(&codes_stored);
    Some(out)
}

pub fn decode_dict_u64(
    key: &str,
    payload: &[u8],
    count: usize,
    window: Option<(usize, usize)>,
    indices: Option<&[usize]>,
) -> Result<Vec<u64>> {
    let mut c = Cursor::new(key, payload);
    let dict_len = c.read_u32()? as usize;
    if dict_len == 0 || dict_len > MAX_DICT_ENTRIES {
        return Err(QdbError::corrupt(key, "invalid primitive dict_len"));
    }
    let dict_bytes = c.read_slice(dict_len * 8)?;
    let mut dict = Vec::with_capacity(dict_len);
    for &chunk in dict_bytes.as_chunks::<8>().0 {
        dict.push(u64::from_le_bytes(chunk));
    }
    let bit_width = c.read_u8()?;
    if bit_width > 16 {
        return Err(QdbError::corrupt(key, "invalid primitive dict bit_width"));
    }
    let codes_comp = c.read_u8()?;
    let codes_stored_len = c.read_u32()? as usize;
    let codes_stored = c.read_slice(codes_stored_len)?;
    let raw_codes_len = bitpack::packed_bytes(count, bit_width);

    let packed_owned;
    let packed: &[u8] = if codes_comp == COMP_RAW {
        if codes_stored.len() != raw_codes_len {
            return Err(QdbError::corrupt(
                key,
                "primitive dict codes length mismatch",
            ));
        }
        codes_stored
    } else {
        packed_owned = decompress_bytes(key, codes_comp, raw_codes_len, codes_stored)?;
        &packed_owned
    };

    if let Some(idxs) = indices {
        let mut out = Vec::with_capacity(idxs.len());
        for &i in idxs {
            let code = bitpack::unpack_one_u64(packed, i, bit_width) as usize;
            let v = *dict
                .get(code)
                .ok_or_else(|| QdbError::corrupt(key, "primitive dict code out of range"))?;
            out.push(v);
        }
        return Ok(out);
    }

    let (first, rows) = window.unwrap_or((0, count));
    let mut codes = Vec::with_capacity(rows);
    bitpack::unpack_range_i32(packed, first, rows, bit_width, &mut codes);
    let mut out = Vec::with_capacity(rows);
    for code in codes {
        let v = *dict
            .get(code as usize)
            .ok_or_else(|| QdbError::corrupt(key, "primitive dict code out of range"))?;
        out.push(v);
    }
    Ok(out)
}

// --------------------------------------------------------------------------- PrefixDeltaBytes

#[inline]
fn common_prefix_len(a: &[u8], b: &[u8]) -> usize {
    let min_len = a.len().min(b.len());
    let mut i = 0;
    while i + 8 <= min_len {
        let wa = u64::from_ne_bytes(a[i..i + 8].try_into().unwrap());
        let wb = u64::from_ne_bytes(b[i..i + 8].try_into().unwrap());
        let diff = wa ^ wb;
        if diff != 0 {
            #[cfg(target_endian = "little")]
            return i + (diff.trailing_zeros() as usize / 8);
            #[cfg(target_endian = "big")]
            return i + (diff.leading_zeros() as usize / 8);
        }
        i += 8;
    }
    while i < min_len && a[i] == b[i] {
        i += 1;
    }
    i
}

/// Encode variable-width byte slices with blocked prefix-delta + LZ4/Zstd when consecutive
/// values share prefixes (checked via a fast sample).
pub fn encode_prefix_delta_bytes(
    values: &[&[u8]],
    compression: Compression,
    max_bytes: usize,
) -> Option<Vec<u8>> {
    let n = values.len();
    if n < 16 {
        return None;
    }
    // Sample consecutive pairs to verify prefix sharing pays.
    let sample_pairs = (n - 1).min(256);
    let step = ((n - 1) / sample_pairs).max(1);
    let mut shared = 0usize;
    let mut total_sample = 0usize;
    let mut i = 0usize;
    for _ in 0..sample_pairs {
        shared += common_prefix_len(values[i], values[i + 1]);
        total_sample += values[i + 1].len();
        i += step;
    }
    if shared < sample_pairs * 2 || shared * 5 < total_sample {
        return None;
    }

    let num_blocks = n.div_ceil(PREFIX_BLOCK_SIZE);
    let mut offsets = Vec::with_capacity(num_blocks);
    let mut body = Vec::new();
    let mut p_lens = Vec::new();
    let mut s_lens = Vec::new();
    let mut suffixes = Vec::new();
    let mut raw_block = Vec::new();

    for chunk in values.chunks(PREFIX_BLOCK_SIZE) {
        offsets.push(u32::try_from(body.len()).ok()?);
        p_lens.clear();
        s_lens.clear();
        suffixes.clear();
        let mut prev: &[u8] = b"";
        for &s in chunk {
            let p = common_prefix_len(prev, s);
            let suf = &s[p..];
            write_varint_u32(&mut p_lens, u32::try_from(p).ok()?);
            write_varint_u32(&mut s_lens, u32::try_from(suf.len()).ok()?);
            suffixes.extend_from_slice(suf);
            prev = s;
        }
        raw_block.clear();
        let p_len_u32 = u32::try_from(p_lens.len()).ok()?;
        let s_len_u32 = u32::try_from(s_lens.len()).ok()?;
        raw_block.extend_from_slice(&p_len_u32.to_le_bytes());
        raw_block.extend_from_slice(&s_len_u32.to_le_bytes());
        raw_block.extend_from_slice(&p_lens);
        raw_block.extend_from_slice(&s_lens);
        raw_block.extend_from_slice(&suffixes);
        if raw_block.len() > MAX_DECOMPRESSED_BYTES {
            return None;
        }

        let (tag, stored) = compress_bytes(&raw_block, compression);
        let raw_len_u32 = u32::try_from(raw_block.len()).ok()?;
        let stored_len_u32 = u32::try_from(stored.len()).ok()?;
        body.push(tag);
        body.extend_from_slice(&raw_len_u32.to_le_bytes());
        body.extend_from_slice(&stored_len_u32.to_le_bytes());
        body.extend_from_slice(&stored);
        if 4 + num_blocks * 4 + body.len() >= max_bytes {
            return None;
        }
    }

    let num_blocks_u32 = u32::try_from(num_blocks).ok()?;
    let mut out = Vec::with_capacity(4 + num_blocks * 4 + body.len());
    out.extend_from_slice(&num_blocks_u32.to_le_bytes());
    for off in offsets {
        out.extend_from_slice(&off.to_le_bytes());
    }
    out.extend_from_slice(&body);
    Some(out)
}

#[allow(clippy::too_many_arguments)]
pub fn decode_prefix_delta_bytes(
    key: &str,
    payload: &[u8],
    num_rows: usize,
    non_null: usize,
    nulls: Option<NullBuffer>,
    target_type: &DataType,
    window: Option<(usize, usize)>,
) -> Result<ArrayRef> {
    let mut c = Cursor::new(key, payload);
    let num_blocks = c.read_u32()? as usize;
    let expected = non_null.div_ceil(PREFIX_BLOCK_SIZE);
    if num_blocks != expected {
        return Err(QdbError::corrupt(key, "prefix-delta block count mismatch"));
    }
    let off_bytes = num_blocks
        .checked_mul(4)
        .ok_or_else(|| QdbError::corrupt(key, "prefix-delta offset table overflow"))?;
    let off_slice = c.read_slice(off_bytes)?;
    let offsets: Vec<usize> = off_slice
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&ch| u32::from_le_bytes(ch) as usize)
        .collect();
    let body = c.remaining();

    let (win_first, win_rows) = if nulls.is_none() {
        window.unwrap_or((0, non_null))
    } else {
        (0, non_null)
    };
    check_alloc_bytes(key, win_rows, 8)?;
    let win_end = win_first + win_rows;
    let b_start = if win_rows == 0 {
        0
    } else {
        win_first / PREFIX_BLOCK_SIZE
    };
    let b_end = if win_rows == 0 {
        0
    } else {
        (win_end - 1) / PREFIX_BLOCK_SIZE + 1
    };

    let mut out_values: Vec<u8> = Vec::with_capacity(win_rows.saturating_mul(16).min(1 << 20));
    let mut out_lens: Vec<usize> = Vec::with_capacity(win_rows);

    for b in b_start..b_end {
        let start = *offsets
            .get(b)
            .ok_or_else(|| QdbError::corrupt(key, "prefix-delta block out of range"))?;
        let end = offsets.get(b + 1).copied().unwrap_or(body.len());
        if start > end || end > body.len() {
            return Err(QdbError::corrupt(key, "invalid prefix-delta block offset"));
        }
        let mut bc = Cursor::new(key, &body[start..end]);
        let tag = bc.read_u8()?;
        let raw_len = bc.read_u32()? as usize;
        let stored_len = bc.read_u32()? as usize;
        let stored = bc.read_slice(stored_len)?;
        let raw = decompress_bytes(key, tag, raw_len, stored)?;

        let mut rc = Cursor::new(key, &raw);
        let p_len_bytes = rc.read_u32()? as usize;
        let s_len_bytes = rc.read_u32()? as usize;
        let p_slice = rc.read_slice(p_len_bytes)?;
        let s_slice = rc.read_slice(s_len_bytes)?;
        let suf_slice = rc.remaining();

        let base = b * PREFIX_BLOCK_SIZE;
        let m = (non_null - base).min(PREFIX_BLOCK_SIZE);
        let keep_lo = win_first.saturating_sub(base);
        let keep_hi = (win_end - base).min(m);

        let mut p_pos = 0usize;
        let mut s_pos = 0usize;
        let mut suf_pos = 0usize;
        let mut prev_buf: Vec<u8> = Vec::new();

        for i in 0..keep_hi {
            let p = read_varint_u32(p_slice, &mut p_pos)
                .ok_or_else(|| QdbError::corrupt(key, "truncated prefix len"))?
                as usize;
            let sl = read_varint_u32(s_slice, &mut s_pos)
                .ok_or_else(|| QdbError::corrupt(key, "truncated suffix len"))?
                as usize;
            if p > prev_buf.len() || suf_pos.checked_add(sl).is_none_or(|e| e > suf_slice.len()) {
                return Err(QdbError::corrupt(key, "prefix-delta out of bounds"));
            }
            prev_buf.truncate(p);
            prev_buf.extend_from_slice(&suf_slice[suf_pos..suf_pos + sl]);
            suf_pos += sl;
            if i >= keep_lo {
                if out_values
                    .len()
                    .checked_add(prev_buf.len())
                    .is_none_or(|n| n > MAX_DECOMPRESSED_BYTES)
                {
                    return Err(QdbError::corrupt(
                        key,
                        "prefix-delta expansion exceeds limit",
                    ));
                }
                out_values.extend_from_slice(&prev_buf);
                out_lens.push(prev_buf.len());
            }
        }
    }

    build_bytes_array(
        key,
        out_values,
        &out_lens,
        num_rows,
        nulls,
        target_type,
        window,
    )
}

// --------------------------------------------------------------------------- PlainBytes (fallback)

/// Blocked plain byte-array encoding with LZ4/Zstd compression.
/// Returns `None` if any block exceeds `u32::MAX` or `MAX_DECOMPRESSED_BYTES`.
pub fn encode_plain_bytes(values: &[&[u8]], compression: Compression) -> Option<Vec<u8>> {
    let n = values.len();
    let num_blocks = n.div_ceil(PLAIN_BLOCK_SIZE);
    let mut offsets = Vec::with_capacity(num_blocks);
    let mut body = Vec::new();
    let mut lens_buf = Vec::new();
    let mut raw_block = Vec::new();

    for chunk in values.chunks(PLAIN_BLOCK_SIZE) {
        offsets.push(u32::try_from(body.len()).ok()?);
        lens_buf.clear();
        let mut data_bytes = 0usize;
        for &s in chunk {
            let sl = u32::try_from(s.len()).ok()?;
            data_bytes = data_bytes.checked_add(s.len())?;
            write_varint_u32(&mut lens_buf, sl);
        }
        let raw_len = 4usize
            .checked_add(lens_buf.len())?
            .checked_add(data_bytes)?;
        if raw_len > MAX_DECOMPRESSED_BYTES {
            return None;
        }
        let lens_len_u32 = u32::try_from(lens_buf.len()).ok()?;
        raw_block.clear();
        raw_block.reserve(raw_len);
        raw_block.extend_from_slice(&lens_len_u32.to_le_bytes());
        raw_block.extend_from_slice(&lens_buf);
        for &s in chunk {
            raw_block.extend_from_slice(s);
        }
        let (tag, stored) = compress_bytes(&raw_block, compression);
        let raw_len_u32 = u32::try_from(raw_block.len()).ok()?;
        let stored_len_u32 = u32::try_from(stored.len()).ok()?;
        body.push(tag);
        body.extend_from_slice(&raw_len_u32.to_le_bytes());
        body.extend_from_slice(&stored_len_u32.to_le_bytes());
        body.extend_from_slice(&stored);
    }

    let num_blocks_u32 = u32::try_from(num_blocks).ok()?;
    let mut out = Vec::with_capacity(4 + num_blocks * 4 + body.len());
    out.extend_from_slice(&num_blocks_u32.to_le_bytes());
    for off in offsets {
        out.extend_from_slice(&off.to_le_bytes());
    }
    out.extend_from_slice(&body);
    Some(out)
}

#[allow(clippy::too_many_arguments)]
pub fn decode_plain_bytes(
    key: &str,
    payload: &[u8],
    num_rows: usize,
    non_null: usize,
    nulls: Option<NullBuffer>,
    target_type: &DataType,
    window: Option<(usize, usize)>,
) -> Result<ArrayRef> {
    let mut c = Cursor::new(key, payload);
    let num_blocks = c.read_u32()? as usize;
    let expected = non_null.div_ceil(PLAIN_BLOCK_SIZE);
    if num_blocks != expected {
        return Err(QdbError::corrupt(key, "plain-bytes block count mismatch"));
    }
    let off_bytes = num_blocks
        .checked_mul(4)
        .ok_or_else(|| QdbError::corrupt(key, "plain-bytes offset table overflow"))?;
    let off_slice = c.read_slice(off_bytes)?;
    let offsets: Vec<usize> = off_slice
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&ch| u32::from_le_bytes(ch) as usize)
        .collect();
    let body = c.remaining();

    let (win_first, win_rows) = if nulls.is_none() {
        window.unwrap_or((0, non_null))
    } else {
        (0, non_null)
    };
    check_alloc_bytes(key, win_rows, 8)?;
    let win_end = win_first + win_rows;
    let b_start = if win_rows == 0 {
        0
    } else {
        win_first / PLAIN_BLOCK_SIZE
    };
    let b_end = if win_rows == 0 {
        0
    } else {
        (win_end - 1) / PLAIN_BLOCK_SIZE + 1
    };

    let mut out_values: Vec<u8> = Vec::new();
    let mut out_lens: Vec<usize> = Vec::with_capacity(win_rows);

    for b in b_start..b_end {
        let start = *offsets
            .get(b)
            .ok_or_else(|| QdbError::corrupt(key, "plain-bytes block out of range"))?;
        let end = offsets.get(b + 1).copied().unwrap_or(body.len());
        if start > end || end > body.len() {
            return Err(QdbError::corrupt(key, "invalid plain-bytes block offset"));
        }
        let mut bc = Cursor::new(key, &body[start..end]);
        let tag = bc.read_u8()?;
        let raw_len = bc.read_u32()? as usize;
        let stored_len = bc.read_u32()? as usize;
        let stored = bc.read_slice(stored_len)?;
        let raw = decompress_bytes(key, tag, raw_len, stored)?;

        let mut rc = Cursor::new(key, &raw);
        let lens_bytes = rc.read_u32()? as usize;
        let lens_slice = rc.read_slice(lens_bytes)?;
        let data = rc.remaining();

        let base = b * PLAIN_BLOCK_SIZE;
        let m = (non_null - base).min(PLAIN_BLOCK_SIZE);
        let keep_lo = win_first.saturating_sub(base);
        let keep_hi = (win_end - base).min(m);

        let mut l_pos = 0usize;
        let mut d_pos = 0usize;
        for i in 0..keep_hi {
            let sl = read_varint_u32(lens_slice, &mut l_pos)
                .ok_or_else(|| QdbError::corrupt(key, "truncated plain-bytes len"))?
                as usize;
            if d_pos.checked_add(sl).is_none_or(|e| e > data.len()) {
                return Err(QdbError::corrupt(key, "plain-bytes out of bounds"));
            }
            if i >= keep_lo {
                if out_values
                    .len()
                    .checked_add(sl)
                    .is_none_or(|n| n > MAX_DECOMPRESSED_BYTES)
                {
                    return Err(QdbError::corrupt(
                        key,
                        "plain-bytes expansion exceeds limit",
                    ));
                }
                out_values.extend_from_slice(&data[d_pos..d_pos + sl]);
                out_lens.push(sl);
            }
            d_pos += sl;
        }
    }

    build_bytes_array(
        key,
        out_values,
        &out_lens,
        num_rows,
        nulls,
        target_type,
        window,
    )
}

fn build_bytes_array(
    key: &str,
    values: Vec<u8>,
    non_null_lens: &[usize],
    num_rows: usize,
    nulls: Option<NullBuffer>,
    target_type: &DataType,
    window: Option<(usize, usize)>,
) -> Result<ArrayRef> {
    let build =
        |out_nulls: Option<NullBuffer>, rows: usize| -> Result<ArrayRef> {
            let buf = Buffer::from_vec(values);
            match target_type {
                DataType::Utf8 | DataType::Binary => {
                    let mut offsets = Vec::with_capacity(rows + 1);
                    offsets.push(0i32);
                    let mut acc = 0usize;
                    if let Some(ref nb) = out_nulls {
                        let mut d = 0usize;
                        for i in 0..rows {
                            if nb.is_valid(i) {
                                acc += non_null_lens[d];
                                d += 1;
                            }
                            offsets.push(i32::try_from(acc).map_err(|_| {
                                QdbError::corrupt(key, "string offsets > i32::MAX")
                            })?);
                        }
                    } else {
                        for &l in non_null_lens {
                            acc += l;
                            offsets.push(i32::try_from(acc).map_err(|_| {
                                QdbError::corrupt(key, "string offsets > i32::MAX")
                            })?);
                        }
                    }
                    let ob = OffsetBuffer::new(ScalarBuffer::from(offsets));
                    if matches!(target_type, DataType::Utf8) {
                        Ok(Arc::new(
                            StringArray::try_new(ob, buf, out_nulls)
                                .map_err(|e| QdbError::corrupt(key, e))?,
                        ))
                    } else {
                        Ok(Arc::new(
                            BinaryArray::try_new(ob, buf, out_nulls)
                                .map_err(|e| QdbError::corrupt(key, e))?,
                        ))
                    }
                }
                DataType::LargeUtf8 | DataType::LargeBinary => {
                    let mut offsets = Vec::with_capacity(rows + 1);
                    offsets.push(0i64);
                    let mut acc = 0i64;
                    if let Some(ref nb) = out_nulls {
                        let mut d = 0usize;
                        for i in 0..rows {
                            if nb.is_valid(i) {
                                acc += non_null_lens[d] as i64;
                                d += 1;
                            }
                            offsets.push(acc);
                        }
                    } else {
                        for &l in non_null_lens {
                            acc += l as i64;
                            offsets.push(acc);
                        }
                    }
                    let ob = OffsetBuffer::new(ScalarBuffer::from(offsets));
                    if matches!(target_type, DataType::LargeUtf8) {
                        Ok(Arc::new(
                            LargeStringArray::try_new(ob, buf, out_nulls)
                                .map_err(|e| QdbError::corrupt(key, e))?,
                        ))
                    } else {
                        Ok(Arc::new(
                            LargeBinaryArray::try_new(ob, buf, out_nulls)
                                .map_err(|e| QdbError::corrupt(key, e))?,
                        ))
                    }
                }
                _ => Err(QdbError::corrupt(key, "unexpected byte-array target type")),
            }
        };

    if nulls.is_some() {
        let arr = build(nulls, num_rows)?;
        if let Some((first, rows)) = window {
            Ok(arr.slice(first, rows))
        } else {
            Ok(arr)
        }
    } else {
        let rows = window.map_or(num_rows, |(_, r)| r);
        build(None, rows)
    }
}
