//! Bit-packing, Frame-of-Reference (FOR) with optional scale, and blocked delta encoding for
//! integer columns (and integer payloads inside ALP).

use crate::error::{QdbError, Result};
use crate::model::Compression;

use super::{
    COMP_RAW, Cursor, MAX_DECOMPRESSED_BYTES, check_alloc_bytes, compress_bytes, decompress_bytes,
};

pub const MODE_FOR_SCALED: u8 = 0;
pub const MODE_DELTA_BLOCK: u8 = 1;
pub const MODE_FOR_SCALED_COMPRESSED: u8 = 2;

const DELTA_BLOCK_SIZE: usize = 1024;

/// Minimum bit width needed to represent `max_val` (0 when `max_val == 0`).
#[inline]
pub fn bits_needed(max_val: u64) -> u8 {
    if max_val == 0 {
        0
    } else {
        (64 - max_val.leading_zeros()) as u8
    }
}

/// Byte length of `count` values packed at `width` bits each.
#[inline]
pub fn packed_bytes(count: usize, width: u8) -> usize {
    if width == 0 || count == 0 {
        return 0;
    }
    count.saturating_mul(width as usize).div_ceil(8)
}

/// Pack `values` (each `< 1 << width`, or any `u64` when `width == 64`) LSB-first into `out`.
pub fn pack_u64(values: &[u64], width: u8, out: &mut Vec<u8>) {
    let n = values.len();
    if width == 0 || n == 0 {
        return;
    }
    if width == 64 {
        out.reserve(n * 8);
        for &v in values {
            out.extend_from_slice(&v.to_le_bytes());
        }
        return;
    }
    let w = width as u32;
    let bytes = packed_bytes(n, width);
    let start = out.len();
    out.resize(start + bytes, 0);
    let dst = &mut out[start..];

    let mut acc: u128 = 0;
    let mut bits: u32 = 0;
    let mut byte_pos: usize = 0;
    let mask = (1u64 << w) - 1;

    for &v in values {
        acc |= ((v & mask) as u128) << bits;
        bits += w;
        while bits >= 64 {
            let chunk = (acc as u64).to_le_bytes();
            let rem = dst.len() - byte_pos;
            if rem >= 8 {
                dst[byte_pos..byte_pos + 8].copy_from_slice(&chunk);
                byte_pos += 8;
            } else {
                dst[byte_pos..].copy_from_slice(&chunk[..rem]);
                byte_pos = dst.len();
            }
            acc >>= 64;
            bits -= 64;
        }
    }
    if bits > 0 {
        let tail_bytes = (bits as usize).div_ceil(8);
        let chunk = (acc as u64).to_le_bytes();
        let copy_len = tail_bytes.min(dst.len() - byte_pos);
        dst[byte_pos..byte_pos + copy_len].copy_from_slice(&chunk[..copy_len]);
    }
}

/// Read one `width`-bit value at index `idx` from `src`. Caller guarantees `src` has at least
/// `packed_bytes(idx + 1, width)` bytes and `width <= 64`.
#[inline]
pub fn unpack_one_u64(src: &[u8], idx: usize, width: u8) -> u64 {
    if width == 0 {
        return 0;
    }
    let w = width as usize;
    let bit_pos = idx * w;
    let byte_pos = bit_pos >> 3;
    let bit_off = bit_pos & 7;
    let word = read_le_u64_padded(src, byte_pos);
    if width == 64 {
        return word;
    }
    let mask = (1u64 << width) - 1;
    if bit_off + w <= 64 {
        (word >> bit_off) & mask
    } else {
        let low = word >> bit_off;
        let high_byte = src.get(byte_pos + 8).copied().unwrap_or(0) as u64;
        (low | (high_byte << (64 - bit_off))) & mask
    }
}

#[inline]
fn read_le_u64_padded(src: &[u8], byte_pos: usize) -> u64 {
    if byte_pos >= src.len() {
        return 0;
    }
    if byte_pos + 8 <= src.len() {
        u64::from_le_bytes(src[byte_pos..byte_pos + 8].try_into().unwrap())
    } else {
        let mut tmp = [0u8; 8];
        let avail = (src.len() - byte_pos).min(8);
        tmp[..avail].copy_from_slice(&src[byte_pos..byte_pos + avail]);
        u64::from_le_bytes(tmp)
    }
}

/// Unpack `count` values starting at index `first` from `src` into `dst`.
pub fn unpack_range_u64(src: &[u8], first: usize, count: usize, width: u8, dst: &mut Vec<u64>) {
    dst.reserve(count);
    if count == 0 {
        return;
    }
    match width {
        0 => {
            dst.resize(dst.len() + count, 0);
            return;
        }
        1 => {
            for i in first..first + count {
                dst.push(u64::from((src[i >> 3] >> (i & 7)) & 1));
            }
            return;
        }
        4 => {
            for i in first..first + count {
                let b = src[i >> 1];
                dst.push(u64::from(if (i & 1) == 0 { b & 0x0F } else { b >> 4 }));
            }
            return;
        }
        8 => {
            for &b in &src[first..first + count] {
                dst.push(u64::from(b));
            }
            return;
        }
        10 if first == 0 => {
            // Fast 10-bit unpack: 4 values = 40 bits = 5 bytes per iteration (one u64 load).
            let mut i = 0usize;
            let mut b = 0usize;
            while i + 4 <= count && b + 8 <= src.len() {
                let w = u64::from_le_bytes(src[b..b + 8].try_into().unwrap());
                dst.push(w & 0x3FF);
                dst.push((w >> 10) & 0x3FF);
                dst.push((w >> 20) & 0x3FF);
                dst.push((w >> 30) & 0x3FF);
                i += 4;
                b += 5;
            }
            for k in i..count {
                dst.push(unpack_one_u64(src, k, 10));
            }
            return;
        }
        16 => {
            let start = first * 2;
            for &chunk in src[start..start + count * 2].as_chunks::<2>().0 {
                dst.push(u64::from(u16::from_le_bytes(chunk)));
            }
            return;
        }
        64 => {
            let start = first * 8;
            for &chunk in src[start..start + count * 8].as_chunks::<8>().0 {
                dst.push(u64::from_le_bytes(chunk));
            }
            return;
        }
        _ => {}
    }

    // General fast loop: avoid per-element slice bounds branch while `byte_pos + 8 <= src.len()`.
    let w = width as u32;
    let mask = (1u64 << w) - 1;
    let start_bit = first * width as usize;
    let mut byte_pos = start_bit >> 3;
    let mut bit_off = (start_bit & 7) as u32;

    if w <= 56 {
        let mut rem = count;
        while rem > 0 && byte_pos + 8 <= src.len() {
            let word = u64::from_le_bytes(src[byte_pos..byte_pos + 8].try_into().unwrap());
            dst.push((word >> bit_off) & mask);
            bit_off += w;
            byte_pos += (bit_off >> 3) as usize;
            bit_off &= 7;
            rem -= 1;
        }
        for _ in 0..rem {
            let word = read_le_u64_padded(src, byte_pos);
            dst.push((word >> bit_off) & mask);
            bit_off += w;
            byte_pos += (bit_off >> 3) as usize;
            bit_off &= 7;
        }
    } else {
        for _ in 0..count {
            let word = read_le_u64_padded(src, byte_pos);
            let v = if bit_off + w <= 64 {
                (word >> bit_off) & mask
            } else {
                let high = src.get(byte_pos + 8).copied().unwrap_or(0) as u64;
                ((word >> bit_off) | (high << (64 - bit_off))) & mask
            };
            dst.push(v);
            bit_off += w;
            byte_pos += (bit_off >> 3) as usize;
            bit_off &= 7;
        }
    }
}

/// Unpack `count` values of width `<= 32` directly into `Vec<i32>` (for dictionary keys).
pub fn unpack_range_i32(src: &[u8], first: usize, count: usize, width: u8, dst: &mut Vec<i32>) {
    dst.reserve(count);
    if count == 0 {
        return;
    }
    match width {
        0 => dst.resize(dst.len() + count, 0),
        1 => {
            for i in first..first + count {
                dst.push(i32::from((src[i >> 3] >> (i & 7)) & 1));
            }
        }
        2 => {
            for i in first..first + count {
                dst.push(i32::from((src[i >> 2] >> ((i & 3) * 2)) & 3));
            }
        }
        4 => {
            let mut i = first;
            let end = first + count;
            if i < end && (i & 1) == 1 {
                dst.push(i32::from(src[i >> 1] >> 4));
                i += 1;
            }
            let pairs = (end - i) / 2;
            for &b in &src[i >> 1..(i >> 1) + pairs] {
                dst.push(i32::from(b & 0x0F));
                dst.push(i32::from(b >> 4));
            }
            i += pairs * 2;
            if i < end {
                dst.push(i32::from(src[i >> 1] & 0x0F));
            }
        }
        7 if first == 0 => {
            // Fast 7-bit unpack: 8 values = 56 bits = 7 bytes per iteration (one u64 load).
            let mut i = 0usize;
            let mut b = 0usize;
            while i + 8 <= count && b + 8 <= src.len() {
                let w = u64::from_le_bytes(src[b..b + 8].try_into().unwrap());
                dst.push((w & 0x7F) as i32);
                dst.push(((w >> 7) & 0x7F) as i32);
                dst.push(((w >> 14) & 0x7F) as i32);
                dst.push(((w >> 21) & 0x7F) as i32);
                dst.push(((w >> 28) & 0x7F) as i32);
                dst.push(((w >> 35) & 0x7F) as i32);
                dst.push(((w >> 42) & 0x7F) as i32);
                dst.push(((w >> 49) & 0x7F) as i32);
                i += 8;
                b += 7;
            }
            for k in i..count {
                dst.push(unpack_one_u64(src, k, 7) as i32);
            }
        }
        8 => {
            for &b in &src[first..first + count] {
                dst.push(i32::from(b));
            }
        }
        16 => {
            let start = first * 2;
            for &chunk in src[start..start + count * 2].as_chunks::<2>().0 {
                dst.push(i32::from(u16::from_le_bytes(chunk)));
            }
        }
        _ => {
            let w = width as u32;
            let mask = (1u64 << w) - 1;
            let start_bit = first * width as usize;
            let mut byte_pos = start_bit >> 3;
            let mut bit_off = (start_bit & 7) as u32;
            let mut rem = count;
            while rem > 0 && byte_pos + 8 <= src.len() {
                let word = u64::from_le_bytes(src[byte_pos..byte_pos + 8].try_into().unwrap());
                dst.push(((word >> bit_off) & mask) as i32);
                bit_off += w;
                byte_pos += (bit_off >> 3) as usize;
                bit_off &= 7;
                rem -= 1;
            }
            for _ in 0..rem {
                let word = read_le_u64_padded(src, byte_pos);
                dst.push(((word >> bit_off) & mask) as i32);
                bit_off += w;
                byte_pos += (bit_off >> 3) as usize;
                bit_off &= 7;
            }
        }
    }
}

fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// Encode `vals` using FOR (with optional GCD scale and optional LZ4/Zstd compression on
/// run-heavy/periodic bit-packed payloads) or blocked Delta-FOR, whichever is smaller.
/// Returns `None` if neither saves at least 1 byte over raw `vals.len() * raw_width_bytes`.
pub fn encode_i64(
    vals: &[i64],
    raw_width_bytes: usize,
    compression: Compression,
) -> Option<Vec<u8>> {
    let n = vals.len();
    if n == 0 {
        return None;
    }
    let raw_bytes = n * raw_width_bytes;

    // 1. Compute min, max, and candidate GCD scale on the whole slice in one linear pass.
    let mut min_v = vals[0];
    let mut max_v = vals[0];
    for &v in &vals[1..] {
        if v < min_v {
            min_v = v;
        }
        if v > max_v {
            max_v = v;
        }
    }
    let span = (max_v as i128) - (min_v as i128);
    let for_candidate = if span <= u64::MAX as i128 {
        let range = span as u64;
        let mut g = 0u64;
        for &v in vals {
            let d = v.wrapping_sub(min_v) as u64;
            if d != 0 {
                g = gcd_u64(g, d);
                if g == 1 {
                    break;
                }
            }
        }
        let scale = g.max(1);
        let scaled_max = range / scale;
        let width = bits_needed(scaled_max);
        let est_size = 1 + 8 + 8 + 1 + packed_bytes(n, width);
        (est_size < raw_bytes).then_some((min_v, scale, width, est_size))
    } else {
        None
    };

    // 2. Quick sample estimate of blocked delta bit-width on the first block (up to 1024 rows).
    let try_delta = if n >= 16 {
        let sample_n = n.min(DELTA_BLOCK_SIZE);
        let mut min_d = i128::MAX;
        let mut max_d = i128::MIN;
        for w in vals[..sample_n].windows(2) {
            let d = (w[1] as i128) - (w[0] as i128);
            if d < min_d {
                min_d = d;
            }
            if d > max_d {
                max_d = d;
            }
        }
        let d_span = max_d - min_d;
        if d_span <= u64::MAX as i128 {
            let d_width = bits_needed(d_span as u64);
            let num_blocks = n.div_ceil(DELTA_BLOCK_SIZE);
            let est_delta = 1 + 4 + num_blocks * (4 + 8 + 8 + 1) + packed_bytes(n, d_width);
            est_delta < raw_bytes && for_candidate.is_none_or(|(_, _, _, f_est)| est_delta < f_est)
        } else {
            false
        }
    } else {
        false
    };

    let delta_buf = if try_delta {
        encode_delta_blocks(vals, raw_bytes)
    } else {
        None
    };

    if let Some(delta) = delta_buf
        && for_candidate.is_none_or(|(_, _, _, f_est)| delta.len() < f_est)
    {
        return Some(delta);
    }

    let (min_v, scale, width, est_size) = for_candidate?;
    if width == 0 {
        let mut out = Vec::with_capacity(18);
        out.push(MODE_FOR_SCALED);
        out.extend_from_slice(&min_v.to_le_bytes());
        out.extend_from_slice(&scale.to_le_bytes());
        out.push(0);
        return Some(out);
    }
    let mut tmp = Vec::with_capacity(n);
    if scale == 1 {
        for &v in vals {
            tmp.push(v.wrapping_sub(min_v) as u64);
        }
    } else {
        for &v in vals {
            tmp.push((v.wrapping_sub(min_v) as u64) / scale);
        }
    }
    let mut packed = Vec::with_capacity(packed_bytes(n, width));
    pack_u64(&tmp, width, &mut packed);
    if packed.len() >= 128
        && packed.len() <= MAX_DECOMPRESSED_BYTES
        && compression != Compression::None
    {
        let (tag, stored) = compress_bytes(&packed, compression);
        if tag != COMP_RAW && stored.len() * 4 < packed.len() * 3 {
            let mut out = Vec::with_capacity(19 + stored.len());
            out.push(MODE_FOR_SCALED_COMPRESSED);
            out.extend_from_slice(&min_v.to_le_bytes());
            out.extend_from_slice(&scale.to_le_bytes());
            out.push(width);
            out.push(tag);
            out.extend_from_slice(&stored);
            return Some(out);
        }
    }
    let mut out = Vec::with_capacity(est_size);
    out.push(MODE_FOR_SCALED);
    out.extend_from_slice(&min_v.to_le_bytes());
    out.extend_from_slice(&scale.to_le_bytes());
    out.push(width);
    out.extend_from_slice(&packed);
    Some(out)
}

fn encode_delta_blocks(vals: &[i64], max_bytes: usize) -> Option<Vec<u8>> {
    let n = vals.len();
    let num_blocks = n.div_ceil(DELTA_BLOCK_SIZE);
    let mut offsets = Vec::with_capacity(num_blocks);
    let mut body = Vec::new();
    let mut deltas = Vec::with_capacity(DELTA_BLOCK_SIZE);

    for chunk in vals.chunks(DELTA_BLOCK_SIZE) {
        offsets.push(u32::try_from(body.len()).ok()?);
        let first = chunk[0];
        body.extend_from_slice(&first.to_le_bytes());
        if chunk.len() > 1 {
            let mut min_d = i128::MAX;
            let mut max_d = i128::MIN;
            for w in chunk.windows(2) {
                let d = (w[1] as i128) - (w[0] as i128);
                if d < min_d {
                    min_d = d;
                }
                if d > max_d {
                    max_d = d;
                }
            }
            let span = max_d - min_d;
            if span > u64::MAX as i128 || min_d < i64::MIN as i128 || min_d > i64::MAX as i128 {
                return None;
            }
            let min_d_i64 = min_d as i64;
            let width = bits_needed(span as u64);
            body.extend_from_slice(&min_d_i64.to_le_bytes());
            body.push(width);
            if width > 0 {
                deltas.clear();
                for w in chunk.windows(2) {
                    let d = (w[1] as i128) - (w[0] as i128);
                    deltas.push((d - min_d) as u64);
                }
                pack_u64(&deltas, width, &mut body);
            }
        }
        if 1 + 4 + num_blocks * 4 + body.len() >= max_bytes {
            return None;
        }
    }

    let mut out = Vec::with_capacity(1 + 4 + num_blocks * 4 + body.len());
    out.push(MODE_DELTA_BLOCK);
    out.extend_from_slice(&(num_blocks as u32).to_le_bytes());
    for off in offsets {
        out.extend_from_slice(&off.to_le_bytes());
    }
    out.extend_from_slice(&body);
    Some(out)
}

/// Decode a `CODEC_BITPACK_INT` payload into `i64` values, optionally restricted to `window` or
/// `indices` (indices are absolute within `0..count`).
pub fn decode_i64(
    key: &str,
    payload: &[u8],
    count: usize,
    window: Option<(usize, usize)>,
    indices: Option<&[usize]>,
) -> Result<Vec<i64>> {
    let mut c = Cursor::new(key, payload);
    let mode = c.read_u8()?;
    match mode {
        MODE_FOR_SCALED | MODE_FOR_SCALED_COMPRESSED => {
            let min_v = c.read_i64()?;
            let scale = c.read_u64()?;
            let width = c.read_u8()?;
            if width > 64 {
                return Err(QdbError::corrupt(key, "invalid bitpack width"));
            }
            let need = packed_bytes(count, width);
            let decompressed: Vec<u8>;
            let packed: &[u8] = if mode == MODE_FOR_SCALED {
                c.read_slice(need)?
            } else {
                let tag = c.read_u8()?;
                decompressed = decompress_bytes(key, tag, need, c.remaining())?;
                &decompressed
            };
            if let Some(idxs) = indices {
                check_alloc_bytes(key, idxs.len(), 8)?;
                let mut out = Vec::with_capacity(idxs.len());
                if scale == 1 {
                    for &i in idxs {
                        if i >= count {
                            return Err(QdbError::corrupt(
                                key,
                                "bitpack gather index out of bounds",
                            ));
                        }
                        let q = unpack_one_u64(packed, i, width);
                        out.push(min_v.wrapping_add(q as i64));
                    }
                } else {
                    for &i in idxs {
                        if i >= count {
                            return Err(QdbError::corrupt(
                                key,
                                "bitpack gather index out of bounds",
                            ));
                        }
                        let q = unpack_one_u64(packed, i, width);
                        out.push(min_v.wrapping_add(q.wrapping_mul(scale) as i64));
                    }
                }
                return Ok(out);
            }
            let (first, rows) = window.unwrap_or((0, count));
            check_alloc_bytes(key, rows, 8)?;
            let mut raw = Vec::with_capacity(rows);
            unpack_range_u64(packed, first, rows, width, &mut raw);
            let mut out = Vec::with_capacity(rows);
            if scale == 1 {
                for q in raw {
                    out.push(min_v.wrapping_add(q as i64));
                }
            } else {
                for q in raw {
                    out.push(min_v.wrapping_add(q.wrapping_mul(scale) as i64));
                }
            }
            Ok(out)
        }
        MODE_DELTA_BLOCK => {
            let num_blocks = c.read_u32()? as usize;
            let expected_blocks = count.div_ceil(DELTA_BLOCK_SIZE);
            if num_blocks != expected_blocks {
                return Err(QdbError::corrupt(key, "delta block count mismatch"));
            }
            let off_bytes = num_blocks
                .checked_mul(4)
                .ok_or_else(|| QdbError::corrupt(key, "delta block table overflow"))?;
            let off_slice = c.read_slice(off_bytes)?;
            let offsets: Vec<usize> = off_slice
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&ch| u32::from_le_bytes(ch) as usize)
                .collect();
            let body = c.remaining();
            let decode_block = |b: usize, dst: &mut Vec<i64>| -> Result<()> {
                let start = *offsets
                    .get(b)
                    .ok_or_else(|| QdbError::corrupt(key, "delta block out of range"))?;
                let end = offsets.get(b + 1).copied().unwrap_or(body.len());
                if start > end || end > body.len() {
                    return Err(QdbError::corrupt(key, "invalid delta block offset"));
                }
                let m = (count - b * DELTA_BLOCK_SIZE).min(DELTA_BLOCK_SIZE);
                let mut bc = Cursor::new(key, &body[start..end]);
                let mut cur = bc.read_i64()?;
                dst.push(cur);
                if m > 1 {
                    let min_d = bc.read_i64()?;
                    let width = bc.read_u8()?;
                    if width > 64 {
                        return Err(QdbError::corrupt(key, "invalid delta bitpack width"));
                    }
                    let need = packed_bytes(m - 1, width);
                    let packed = bc.read_slice(need)?;
                    let mut deltas = Vec::with_capacity(m - 1);
                    unpack_range_u64(packed, 0, m - 1, width, &mut deltas);
                    for q in deltas {
                        let d = min_d.wrapping_add(q as i64);
                        cur = cur.wrapping_add(d);
                        dst.push(cur);
                    }
                }
                Ok(())
            };

            if let Some(idxs) = indices {
                check_alloc_bytes(key, idxs.len(), 8)?;
                let mut out = Vec::with_capacity(idxs.len());
                let mut cached_block = usize::MAX;
                let mut block_vals = Vec::with_capacity(DELTA_BLOCK_SIZE);
                for &i in idxs {
                    if i >= count {
                        return Err(QdbError::corrupt(key, "delta gather index out of bounds"));
                    }
                    let b = i / DELTA_BLOCK_SIZE;
                    if b != cached_block {
                        block_vals.clear();
                        decode_block(b, &mut block_vals)?;
                        cached_block = b;
                    }
                    out.push(block_vals[i % DELTA_BLOCK_SIZE]);
                }
                return Ok(out);
            }

            let (first, rows) = window.unwrap_or((0, count));
            if rows == 0 {
                return Ok(Vec::new());
            }
            check_alloc_bytes(key, rows, 8)?;
            let b_start = first / DELTA_BLOCK_SIZE;
            let b_end = (first + rows - 1) / DELTA_BLOCK_SIZE;
            let mut out = Vec::with_capacity(rows);
            let mut block_vals = Vec::with_capacity(DELTA_BLOCK_SIZE);
            for b in b_start..=b_end {
                let base = b * DELTA_BLOCK_SIZE;
                let lo = first.saturating_sub(base);
                let hi = (first + rows - base)
                    .min(count - base)
                    .min(DELTA_BLOCK_SIZE);
                if lo == 0 && hi == (count - base).min(DELTA_BLOCK_SIZE) {
                    decode_block(b, &mut out)?;
                } else {
                    block_vals.clear();
                    decode_block(b, &mut block_vals)?;
                    out.extend_from_slice(&block_vals[lo..hi]);
                }
            }
            Ok(out)
        }
        _ => Err(QdbError::corrupt(key, "unknown bitpack mode")),
    }
}
