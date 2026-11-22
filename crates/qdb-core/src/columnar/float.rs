//! Lossless floating-point codecs:
//!
//! - `Alp64`: Adaptive Lossless Floating-Point for decimal `f64` columns (exact bitwise
//!   round-trip `(round(v * 10^e) as i64 as f64) / 10^e`, with integer delta/FOR encoding).
//! - `Alprd64`: Sign+exponent (top 12-bit) dictionary + 52-bit mantissa packed 2 values per
//!   13 bytes + column-level 4-way interleaved canonical Huffman codes with fused single-pass
//!   decode (LUT encodes `dict_shifted[sym] | code_len` directly).
//! - `Alprd32`: Top 8-bit Zstd-compressed sign+exponent + 24-bit right parts.

use std::cell::RefCell;
use std::mem::MaybeUninit;

use crate::error::{QdbError, Result};
use crate::model::Compression;

use super::{
    Cursor, MAX_DECOMPRESSED_BYTES, check_alloc_bytes, decode_i64_values, encode_i64_values,
};

const MASK52: u64 = 0x000F_FFFF_FFFF_FFFF;
const TOP12_MASK: u64 = !MASK52;
const ALPRD_CHUNK_ROWS: usize = 16_384;
const ALPRD_MAX_DICT: usize = 254;
const ALPRD_ESCAPE: u8 = 255;

const CODE_TAG_CONSTANT_ZERO: u8 = 0;
const CODE_TAG_BITPACK4: u8 = 1;
const CODE_TAG_RAW_U8: u8 = 2;
const CODE_TAG_ZSTD_U8: u8 = 3;
const CODE_TAG_HUFFMAN4_U8: u8 = 4;

const MAX_HUFF_BITS: usize = 10;
const HUFF_LUT_SIZE: usize = 1 << MAX_HUFF_BITS;
const HUFF_LUT_MASK: u64 = (HUFF_LUT_SIZE - 1) as u64;

/// Exact IEEE-754 powers of 10 (`10^0..=10^15`, all `< 2^53`).
const POW10: [f64; 16] = [
    1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15,
];

/// Max safe integer magnitude representable cleanly in `f64` (`2^52`).
const MAX_ALP_INT: f64 = 4_503_599_627_370_496.0;

struct FloatEncodeTls {
    compressor: Option<zstd::bulk::Compressor<'static>>,
    scratch: Vec<u8>,
    codes: Vec<u8>,
    streams: [Vec<u8>; 4],
}

struct FloatDecodeTls {
    decompressor: Option<zstd::bulk::Decompressor<'static>>,
    codes: Vec<u8>,
}

thread_local! {
    static FLOAT_ENC: RefCell<Option<FloatEncodeTls>> = const { RefCell::new(None) };
    static FLOAT_DEC: RefCell<Option<FloatDecodeTls>> = const { RefCell::new(None) };
}

const MAX_TLS_SCRATCH_CAP: usize = 4 << 20;

fn with_float_enc<R>(f: impl FnOnce(&mut FloatEncodeTls) -> R) -> R {
    FLOAT_ENC.with(|cell| {
        let mut slot = cell.borrow_mut();
        let tls = slot.get_or_insert_with(|| FloatEncodeTls {
            compressor: None,
            scratch: Vec::with_capacity(ALPRD_CHUNK_ROWS),
            codes: Vec::with_capacity(100_000),
            streams: [
                Vec::with_capacity(ALPRD_CHUNK_ROWS / 4),
                Vec::with_capacity(ALPRD_CHUNK_ROWS / 4),
                Vec::with_capacity(ALPRD_CHUNK_ROWS / 4),
                Vec::with_capacity(ALPRD_CHUNK_ROWS / 4),
            ],
        });
        let res = f(tls);
        if tls.codes.capacity() > MAX_TLS_SCRATCH_CAP {
            tls.codes = Vec::with_capacity(100_000);
        }
        if tls.scratch.capacity() > MAX_TLS_SCRATCH_CAP {
            tls.scratch = Vec::with_capacity(ALPRD_CHUNK_ROWS);
        }
        res
    })
}

fn with_float_dec<R>(f: impl FnOnce(&mut FloatDecodeTls) -> Result<R>) -> Result<R> {
    FLOAT_DEC.with(|cell| {
        let mut slot = cell.borrow_mut();
        let tls = slot.get_or_insert_with(|| FloatDecodeTls {
            decompressor: None,
            codes: Vec::with_capacity(ALPRD_CHUNK_ROWS),
        });
        let res = f(tls);
        if tls.codes.capacity() > MAX_TLS_SCRATCH_CAP {
            tls.codes = Vec::with_capacity(ALPRD_CHUNK_ROWS);
        }
        res
    })
}

// --------------------------------------------------------------------------- 4-Way Canonical Huffman

#[inline]
fn reverse_bits(mut v: u32, bits: u8) -> u16 {
    let mut r = 0u32;
    for _ in 0..bits {
        r = (r << 1) | (v & 1);
        v >>= 1;
    }
    r as u16
}

struct HuffEncTable {
    sym_lens: Vec<(u8, u8)>,
    enc_code: [u16; 256],
    enc_len: [u8; 256],
}

/// Build an exact (Kraft sum == `HUFF_LUT_SIZE`) length-limited (`<= MAX_HUFF_BITS`) canonical
/// Huffman table from symbol frequencies.
fn build_huff_enc_table(freq: &[u32; 256]) -> Option<HuffEncTable> {
    let mut active: Vec<(u8, u32)> = Vec::with_capacity(32);
    for (sym, &f) in freq.iter().enumerate() {
        if f > 0 {
            active.push((sym as u8, f));
        }
    }
    if active.len() <= 1 {
        return None;
    }

    struct Node {
        left: u16,
        right: u16,
        sym: u8,
    }
    let mut nodes: Vec<Node> = Vec::with_capacity(active.len() * 2);
    let mut heap = std::collections::BinaryHeap::with_capacity(active.len());
    for &(sym, f) in &active {
        let id = nodes.len() as u16;
        nodes.push(Node {
            left: u16::MAX,
            right: u16::MAX,
            sym,
        });
        heap.push(std::cmp::Reverse((f, id)));
    }
    while heap.len() > 1 {
        let std::cmp::Reverse((f0, i0)) = heap.pop().unwrap();
        let std::cmp::Reverse((f1, i1)) = heap.pop().unwrap();
        let id = nodes.len() as u16;
        nodes.push(Node {
            left: i0,
            right: i1,
            sym: 0,
        });
        heap.push(std::cmp::Reverse((f0.saturating_add(f1), id)));
    }
    let root = heap.pop().unwrap().0.1;

    let mut lengths = [0u8; 256];
    let mut stack = vec![(root, 0u8)];
    while let Some((id, depth)) = stack.pop() {
        let n = &nodes[id as usize];
        if n.left == u16::MAX {
            lengths[n.sym as usize] = depth.max(1);
        } else {
            stack.push((n.left, depth.saturating_add(1)));
            stack.push((n.right, depth.saturating_add(1)));
        }
    }

    let mut sym_lens: Vec<(u8, u8)> = active
        .iter()
        .map(|&(s, _)| (s, lengths[s as usize].min(MAX_HUFF_BITS as u8)))
        .collect();
    let mut kraft: u32 = sym_lens
        .iter()
        .map(|&(_, l)| 1u32 << (MAX_HUFF_BITS as u8 - l))
        .sum();
    if kraft > HUFF_LUT_SIZE as u32 {
        sym_lens.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        while kraft > HUFF_LUT_SIZE as u32 {
            let mut adjusted = false;
            for entry in &mut sym_lens {
                if entry.1 < MAX_HUFF_BITS as u8 {
                    let old_w = 1u32 << (MAX_HUFF_BITS as u8 - entry.1);
                    entry.1 += 1;
                    kraft -= old_w >> 1;
                    adjusted = true;
                    if kraft <= HUFF_LUT_SIZE as u32 {
                        break;
                    }
                }
            }
            if !adjusted {
                return None;
            }
        }
    }
    // Tighten any undershoot back to exact `HUFF_LUT_SIZE` so every LUT slot is valid.
    if kraft < HUFF_LUT_SIZE as u32 {
        sym_lens.sort_unstable_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        while kraft < HUFF_LUT_SIZE as u32 {
            let slack = HUFF_LUT_SIZE as u32 - kraft;
            let mut adjusted = false;
            for entry in &mut sym_lens {
                if entry.1 > 1 {
                    let gain = 1u32 << (MAX_HUFF_BITS as u8 - entry.1);
                    if gain <= slack {
                        entry.1 -= 1;
                        kraft += gain;
                        adjusted = true;
                        break;
                    }
                }
            }
            if !adjusted {
                return None;
            }
        }
    }

    sym_lens.sort_unstable_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
    let mut enc_code = [0u16; 256];
    let mut enc_len = [0u8; 256];
    let mut code = 0u32;
    let mut prev_len = sym_lens[0].1;
    for &(sym, l) in &sym_lens {
        if l > prev_len {
            code <<= l - prev_len;
            prev_len = l;
        }
        enc_code[sym as usize] = reverse_bits(code, l);
        enc_len[sym as usize] = l;
        code += 1;
    }
    Some(HuffEncTable {
        sym_lens,
        enc_code,
        enc_len,
    })
}

/// Encode `chunk` into 4 interleaved bitstreams `[len0: u16][len1: u16][len2: u16][s0..s3]`
/// using a column-level Huffman table (table itself is written once in the column header!).
fn encode_huffman4_body(
    chunk: &[u8],
    table: &HuffEncTable,
    streams: &mut [Vec<u8>; 4],
    out: &mut Vec<u8>,
) -> bool {
    out.clear();
    if chunk.len() < 32 {
        return false;
    }
    for s in streams.iter_mut() {
        s.clear();
    }
    let enc_code = &table.enc_code;
    let enc_len = &table.enc_len;

    let mut acc = [0u64; 4];
    let mut bits = [0u32; 4];
    let quads = chunk.len() / 4;
    for quad in chunk[..quads * 4].as_chunks::<4>().0 {
        let b0 = quad[0] as usize;
        let b1 = quad[1] as usize;
        let b2 = quad[2] as usize;
        let b3 = quad[3] as usize;
        acc[0] |= u64::from(enc_code[b0]) << bits[0];
        bits[0] += u32::from(enc_len[b0]);
        acc[1] |= u64::from(enc_code[b1]) << bits[1];
        bits[1] += u32::from(enc_len[b1]);
        acc[2] |= u64::from(enc_code[b2]) << bits[2];
        bits[2] += u32::from(enc_len[b2]);
        acc[3] |= u64::from(enc_code[b3]) << bits[3];
        bits[3] += u32::from(enc_len[b3]);
        for k in 0..4 {
            if bits[k] >= 32 {
                streams[k].extend_from_slice(&(acc[k] as u32).to_le_bytes());
                acc[k] >>= 32;
                bits[k] -= 32;
            }
        }
    }
    for (k, &byte) in chunk[quads * 4..].iter().enumerate() {
        let b = byte as usize;
        acc[k] |= u64::from(enc_code[b]) << bits[k];
        bits[k] += u32::from(enc_len[b]);
    }
    for k in 0..4 {
        while bits[k] > 0 {
            streams[k].push(acc[k] as u8);
            acc[k] >>= 8;
            bits[k] = bits[k].saturating_sub(8);
        }
    }

    let total = 6 + streams[0].len() + streams[1].len() + streams[2].len() + streams[3].len();
    if total >= chunk.len()
        || streams[0].len() > u16::MAX as usize
        || streams[1].len() > u16::MAX as usize
        || streams[2].len() > u16::MAX as usize
    {
        return false;
    }

    out.reserve(total);
    out.extend_from_slice(&(streams[0].len() as u16).to_le_bytes());
    out.extend_from_slice(&(streams[1].len() as u16).to_le_bytes());
    out.extend_from_slice(&(streams[2].len() as u16).to_le_bytes());
    for s in streams.iter() {
        out.extend_from_slice(s);
    }
    true
}

#[inline]
fn read_padded_u64(data: &[u8], byte_pos: usize) -> u64 {
    if byte_pos >= data.len() {
        return 0;
    }
    if byte_pos + 8 <= data.len() {
        u64::from_le_bytes(data[byte_pos..byte_pos + 8].try_into().unwrap())
    } else {
        let mut tmp = [0u8; 8];
        let avail = (data.len() - byte_pos).min(8);
        tmp[..avail].copy_from_slice(&data[byte_pos..byte_pos + avail]);
        u64::from_le_bytes(tmp)
    }
}

/// Parse a serialized Huffman table (`num_syms` `(sym, len)` pairs) and build BOTH:
/// - `lut_u64[slot] = dict_shifted[sym] | len` (8 KiB L1-resident table for fused f64 decode!),
/// - or `lut_u16[slot] = sym | (len << 8)` (2 KiB table for standalone u8 decode).
fn build_huff_lut_u64(
    key: &str,
    pairs: &[u8],
    dict_len: usize,
    dict_shifted: &[u64; 256],
) -> Result<[u64; HUFF_LUT_SIZE]> {
    let mut lut = [0u64; HUFF_LUT_SIZE];
    let mut kraft: u32 = 0;
    let mut code = 0u32;
    let mut prev_len = 0u8;
    for ch in pairs.as_chunks::<2>().0 {
        let sym = ch[0];
        let l = ch[1];
        if (sym as usize) >= dict_len && sym != ALPRD_ESCAPE {
            return Err(QdbError::corrupt(
                key,
                "Huffman symbol out of dictionary range",
            ));
        }
        if l == 0 || (l as usize) > MAX_HUFF_BITS || l < prev_len {
            return Err(QdbError::corrupt(key, "invalid Huffman table"));
        }
        kraft += 1u32 << (MAX_HUFF_BITS as u8 - l);
        if prev_len != 0 && l > prev_len {
            code <<= l - prev_len;
        }
        prev_len = l;
        let rev = reverse_bits(code, l) as usize;
        let step = 1usize << l;
        let entry = dict_shifted[sym as usize] | u64::from(l);
        let mut slot = rev;
        while slot < HUFF_LUT_SIZE {
            lut[slot] = entry;
            slot += step;
        }
        code += 1;
    }
    if kraft != HUFF_LUT_SIZE as u32 {
        return Err(QdbError::corrupt(key, "incomplete Huffman table"));
    }
    Ok(lut)
}

fn build_huff_lut_u16(key: &str, pairs: &[u8], dict_len: usize) -> Result<[u16; HUFF_LUT_SIZE]> {
    let mut lut = [0u16; HUFF_LUT_SIZE];
    let mut kraft: u32 = 0;
    let mut code = 0u32;
    let mut prev_len = 0u8;
    for ch in pairs.as_chunks::<2>().0 {
        let sym = ch[0];
        let l = ch[1];
        if (sym as usize) >= dict_len && sym != ALPRD_ESCAPE {
            return Err(QdbError::corrupt(
                key,
                "Huffman symbol out of dictionary range",
            ));
        }
        if l == 0 || (l as usize) > MAX_HUFF_BITS || l < prev_len {
            return Err(QdbError::corrupt(key, "invalid Huffman table"));
        }
        kraft += 1u32 << (MAX_HUFF_BITS as u8 - l);
        if prev_len != 0 && l > prev_len {
            code <<= l - prev_len;
        }
        prev_len = l;
        let rev = reverse_bits(code, l) as usize;
        let step = 1usize << l;
        let entry = u16::from(sym) | (u16::from(l) << 8);
        let mut slot = rev;
        while slot < HUFF_LUT_SIZE {
            lut[slot] = entry;
            slot += step;
        }
        code += 1;
    }
    if kraft != HUFF_LUT_SIZE as u32 {
        return Err(QdbError::corrupt(key, "incomplete Huffman table"));
    }
    Ok(lut)
}

/// Fused single-pass decode of a full `CODE_TAG_HUFFMAN4_U8` chunk + `right_52` directly into
/// `dst: &mut [u64]`!
///
/// Decodes 16 floats per outer iteration (4 interleaved Huffman streams × 4 symbols/load) with
/// ZERO intermediate `codes` buffer, ZERO second `dict_shifted` lookup, and ZERO per-symbol
/// branches (every slot in `lut` is validated `1..=10`).
fn decode_huffman4_fused_f64(
    key: &str,
    src: &[u8],
    lut: &[u64; HUFF_LUT_SIZE],
    right: &[u8],
    base_row: usize,
    ch_rows: usize,
    dst: &mut [MaybeUninit<u64>],
) -> Result<()> {
    let mut c = Cursor::new(key, src);
    let len0 = c.read_u16()? as usize;
    let len1 = c.read_u16()? as usize;
    let len2 = c.read_u16()? as usize;
    let s0 = c.read_slice(len0)?;
    let s1 = c.read_slice(len1)?;
    let s2 = c.read_slice(len2)?;
    let s3 = c.remaining();

    let mut p0 = 0usize;
    let mut p1 = 0usize;
    let mut p2 = 0usize;
    let mut p3 = 0usize;
    let mut i = 0usize;
    let mut b = (base_row >> 1) * 13;

    // Fast path: `base_row` is always even (multiple of ALPRD_CHUNK_ROWS = 16,384).
    // 4 streams × 4 symbols/load = 16 floats = 104 bytes of `right_52` per iteration!
    if (base_row & 1) == 0 && s0.len() >= 8 && s1.len() >= 8 && s2.len() >= 8 && s3.len() >= 8 {
        let lim0 = s0.len() - 8;
        let lim1 = s1.len() - 8;
        let lim2 = s2.len() - 8;
        let lim3 = s3.len() - 8;

        while i + 16 <= ch_rows
            && (p0 >> 3) <= lim0
            && (p1 >> 3) <= lim1
            && (p2 >> 3) <= lim2
            && (p3 >> 3) <= lim3
        {
            let mut a0 =
                u64::from_le_bytes(s0[p0 >> 3..(p0 >> 3) + 8].try_into().unwrap()) >> (p0 & 7);
            let mut a1 =
                u64::from_le_bytes(s1[p1 >> 3..(p1 >> 3) + 8].try_into().unwrap()) >> (p1 & 7);
            let mut a2 =
                u64::from_le_bytes(s2[p2 >> 3..(p2 >> 3) + 8].try_into().unwrap()) >> (p2 & 7);
            let mut a3 =
                u64::from_le_bytes(s3[p3 >> 3..(p3 >> 3) + 8].try_into().unwrap()) >> (p3 & 7);

            let out_block = &mut dst[i..i + 16];
            let r_block = &right[b..b + 105];

            let mut step_b = 0usize;
            for step in 0..4 {
                let e0 = lut[(a0 & HUFF_LUT_MASK) as usize];
                let e1 = lut[(a1 & HUFF_LUT_MASK) as usize];
                let e2 = lut[(a2 & HUFF_LUT_MASK) as usize];
                let e3 = lut[(a3 & HUFF_LUT_MASK) as usize];
                let l0 = (e0 & 15) as usize;
                let l1 = (e1 & 15) as usize;
                let l2 = (e2 & 15) as usize;
                let l3 = (e3 & 15) as usize;
                a0 >>= l0;
                a1 >>= l1;
                a2 >>= l2;
                a3 >>= l3;
                p0 += l0;
                p1 += l1;
                p2 += l2;
                p3 += l3;

                let w0 = u64::from_le_bytes(r_block[step_b..step_b + 8].try_into().unwrap());
                let w1 = u64::from_le_bytes(r_block[step_b + 6..step_b + 14].try_into().unwrap());
                let w2 = u64::from_le_bytes(r_block[step_b + 13..step_b + 21].try_into().unwrap());
                let w3 = u64::from_le_bytes(r_block[step_b + 19..step_b + 27].try_into().unwrap());

                let o = step * 4;
                out_block[o].write((w0 & MASK52) | (e0 & TOP12_MASK));
                out_block[o + 1].write(((w1 >> 4) & MASK52) | (e1 & TOP12_MASK));
                out_block[o + 2].write((w2 & MASK52) | (e2 & TOP12_MASK));
                out_block[o + 3].write(((w3 >> 4) & MASK52) | (e3 & TOP12_MASK));
                step_b += 26;
            }
            i += 16;
            b += 104;
        }
    }

    // Safe tail for the last few rows of the chunk.
    let streams = [s0, s1, s2, s3];
    let tot = [
        s0.len().saturating_mul(8),
        s1.len().saturating_mul(8),
        s2.len().saturating_mul(8),
        s3.len().saturating_mul(8),
    ];
    let mut pos = [p0, p1, p2, p3];
    while i < ch_rows {
        let k = i & 3;
        let p = pos[k];
        let a = read_padded_u64(streams[k], p >> 3) >> (p & 7);
        let e = lut[(a & HUFF_LUT_MASK) as usize];
        let l = (e & 15) as usize;
        if p + l > tot[k] {
            return Err(QdbError::corrupt(key, "truncated Huffman4 bitstream"));
        }
        pos[k] = p + l;
        let row = base_row + i;
        let rb = (row >> 1) * 13 + (row & 1) * 6;
        let shift = (row & 1) * 4;
        let w = u64::from_le_bytes(right[rb..rb + 8].try_into().unwrap());
        dst[i].write(((w >> shift) & MASK52) | (e & TOP12_MASK));
        i += 1;
    }
    Ok(())
}

/// Standalone 4-way Huffman decode into `dst: &mut Vec<u8>` (used for partial chunk windows,
/// selective filter gather, and `Alprd32`).
fn decode_huffman4_u8(
    key: &str,
    src: &[u8],
    lut: &[u16; HUFF_LUT_SIZE],
    rows: usize,
    dst: &mut Vec<u8>,
) -> Result<()> {
    let mut c = Cursor::new(key, src);
    let len0 = c.read_u16()? as usize;
    let len1 = c.read_u16()? as usize;
    let len2 = c.read_u16()? as usize;
    let s0 = c.read_slice(len0)?;
    let s1 = c.read_slice(len1)?;
    let s2 = c.read_slice(len2)?;
    let s3 = c.remaining();

    dst.resize(rows, 0);
    let mut p0 = 0usize;
    let mut p1 = 0usize;
    let mut p2 = 0usize;
    let mut p3 = 0usize;
    let mut i = 0usize;

    if s0.len() >= 8 && s1.len() >= 8 && s2.len() >= 8 && s3.len() >= 8 {
        let lim0 = s0.len() - 8;
        let lim1 = s1.len() - 8;
        let lim2 = s2.len() - 8;
        let lim3 = s3.len() - 8;
        while i + 16 <= rows
            && (p0 >> 3) <= lim0
            && (p1 >> 3) <= lim1
            && (p2 >> 3) <= lim2
            && (p3 >> 3) <= lim3
        {
            let mut a0 =
                u64::from_le_bytes(s0[p0 >> 3..(p0 >> 3) + 8].try_into().unwrap()) >> (p0 & 7);
            let mut a1 =
                u64::from_le_bytes(s1[p1 >> 3..(p1 >> 3) + 8].try_into().unwrap()) >> (p1 & 7);
            let mut a2 =
                u64::from_le_bytes(s2[p2 >> 3..(p2 >> 3) + 8].try_into().unwrap()) >> (p2 & 7);
            let mut a3 =
                u64::from_le_bytes(s3[p3 >> 3..(p3 >> 3) + 8].try_into().unwrap()) >> (p3 & 7);
            let out_block = &mut dst[i..i + 16];
            for step in 0..4 {
                let e0 = lut[(a0 & HUFF_LUT_MASK) as usize];
                let e1 = lut[(a1 & HUFF_LUT_MASK) as usize];
                let e2 = lut[(a2 & HUFF_LUT_MASK) as usize];
                let e3 = lut[(a3 & HUFF_LUT_MASK) as usize];
                let l0 = usize::from(e0 >> 8);
                let l1 = usize::from(e1 >> 8);
                let l2 = usize::from(e2 >> 8);
                let l3 = usize::from(e3 >> 8);
                a0 >>= l0;
                a1 >>= l1;
                a2 >>= l2;
                a3 >>= l3;
                p0 += l0;
                p1 += l1;
                p2 += l2;
                p3 += l3;
                let o = step * 4;
                out_block[o] = e0 as u8;
                out_block[o + 1] = e1 as u8;
                out_block[o + 2] = e2 as u8;
                out_block[o + 3] = e3 as u8;
            }
            i += 16;
        }
    }

    let streams = [s0, s1, s2, s3];
    let tot = [
        s0.len().saturating_mul(8),
        s1.len().saturating_mul(8),
        s2.len().saturating_mul(8),
        s3.len().saturating_mul(8),
    ];
    let mut pos = [p0, p1, p2, p3];
    while i < rows {
        let k = i & 3;
        let p = pos[k];
        let a = read_padded_u64(streams[k], p >> 3) >> (p & 7);
        let e = lut[(a & HUFF_LUT_MASK) as usize];
        let l = usize::from(e >> 8);
        if p + l > tot[k] {
            return Err(QdbError::corrupt(key, "truncated Huffman4 bitstream"));
        }
        dst[i] = e as u8;
        pos[k] = p + l;
        i += 1;
    }
    Ok(())
}

// --------------------------------------------------------------------------- ALP64 (decimal)

/// Try encoding `vals` (raw `f64` bit patterns) as decimal floats via `Alp64`.
pub fn encode_alp64(vals: &[u64], compression: Compression, max_bytes: usize) -> Option<Vec<u8>> {
    let n = vals.len();
    if n < 16 {
        return None;
    }
    let sample_count = n.min(256);
    let step = (n / sample_count).max(1);
    let mut best_exp: Option<u8> = None;
    let mut best_hits = 0usize;
    let min_hits = (sample_count * 9) / 10;
    let max_misses = sample_count - min_hits;

    for (exp, &scale) in POW10[..=10].iter().enumerate() {
        let mut hits = 0usize;
        let mut misses = 0usize;
        let mut i = 0;
        for _ in 0..sample_count {
            let bits = vals[i];
            let v = f64::from_bits(bits);
            let scaled = v * scale;
            if scaled.is_finite() && scaled.abs() <= MAX_ALP_INT {
                let q = scaled.round_ties_even() as i64;
                let back = (q as f64) / scale;
                if back.to_bits() == bits {
                    hits += 1;
                } else {
                    misses += 1;
                    if misses > max_misses {
                        break;
                    }
                }
            } else {
                misses += 1;
                if misses > max_misses {
                    break;
                }
            }
            i += step;
        }
        if hits >= min_hits && hits > best_hits {
            best_hits = hits;
            best_exp = Some(exp as u8);
            if hits == sample_count {
                break;
            }
        }
    }

    let exp = best_exp?;
    let scale = POW10[exp as usize];
    let mut ints = Vec::with_capacity(n);
    let mut exc_indices: Vec<u32> = Vec::new();
    let mut exc_bits: Vec<u64> = Vec::new();
    let max_exc = n / 10;
    let mut last_good = 0i64;

    for (i, &bits) in vals.iter().enumerate() {
        let v = f64::from_bits(bits);
        let scaled = v * scale;
        if scaled.is_finite() && scaled.abs() <= MAX_ALP_INT {
            let q = scaled.round_ties_even() as i64;
            let back = (q as f64) / scale;
            if back.to_bits() == bits {
                ints.push(q);
                last_good = q;
                continue;
            }
        }
        exc_indices.push(i as u32);
        exc_bits.push(bits);
        if exc_indices.len() > max_exc {
            return None;
        }
        ints.push(last_good);
    }

    let (ints_codec, ints_payload) = encode_i64_values(&ints, compression);
    let total = 1 + 4 + exc_indices.len() * 12 + 1 + 4 + ints_payload.len();
    if total >= max_bytes {
        return None;
    }

    let mut out = Vec::with_capacity(total);
    out.push(exp);
    out.extend_from_slice(&(exc_indices.len() as u32).to_le_bytes());
    for &idx in &exc_indices {
        out.extend_from_slice(&idx.to_le_bytes());
    }
    for &b in &exc_bits {
        out.extend_from_slice(&b.to_le_bytes());
    }
    out.push(ints_codec);
    out.extend_from_slice(&(ints_payload.len() as u32).to_le_bytes());
    out.extend_from_slice(&ints_payload);
    Some(out)
}

pub fn decode_alp64(
    key: &str,
    payload: &[u8],
    count: usize,
    window: Option<(usize, usize)>,
    indices: Option<&[usize]>,
) -> Result<Vec<u64>> {
    let mut c = Cursor::new(key, payload);
    let exp = c.read_u8()? as usize;
    if exp >= POW10.len() {
        return Err(QdbError::corrupt(key, "invalid ALP64 exponent"));
    }
    let scale = POW10[exp];
    let exc_count = c.read_u32()? as usize;
    if exc_count > count {
        return Err(QdbError::corrupt(key, "ALP64 exception count exceeds rows"));
    }
    let exc_idx_len = exc_count
        .checked_mul(4)
        .ok_or_else(|| QdbError::corrupt(key, "ALP64 exception index length overflow"))?;
    let exc_bit_len = exc_count
        .checked_mul(8)
        .ok_or_else(|| QdbError::corrupt(key, "ALP64 exception value length overflow"))?;
    let exc_idx_bytes = c.read_slice(exc_idx_len)?;
    let exc_bit_bytes = c.read_slice(exc_bit_len)?;
    // Validate exception indices are strictly increasing and `< count`.
    let mut prev_exc: Option<usize> = None;
    for &ch in exc_idx_bytes.as_chunks::<4>().0 {
        let idx = u32::from_le_bytes(ch) as usize;
        if idx >= count || prev_exc.is_some_and(|p| idx <= p) {
            return Err(QdbError::corrupt(key, "ALP64 exception indices invalid"));
        }
        prev_exc = Some(idx);
    }
    let ints_codec = c.read_u8()?;
    let ints_len = c.read_u32()? as usize;
    let ints_payload = c.read_slice(ints_len)?;

    let ints = decode_i64_values(key, ints_codec, ints_payload, count, window, indices)?;
    let mut out: Vec<u64> = ints
        .into_iter()
        .map(|q| ((q as f64) / scale).to_bits())
        .collect();

    if exc_count > 0 {
        let exc_idx = |k: usize| -> usize {
            u32::from_le_bytes(exc_idx_bytes[k * 4..k * 4 + 4].try_into().unwrap()) as usize
        };
        let exc_val = |k: usize| -> u64 {
            u64::from_le_bytes(exc_bit_bytes[k * 8..k * 8 + 8].try_into().unwrap())
        };
        if let Some(idxs) = indices {
            let mut e = 0usize;
            for (pos, &row) in idxs.iter().enumerate() {
                while e < exc_count && exc_idx(e) < row {
                    e += 1;
                }
                if e < exc_count && exc_idx(e) == row {
                    out[pos] = exc_val(e);
                    e += 1;
                }
            }
        } else {
            let (first, rows) = window.unwrap_or((0, count));
            let end = first + rows;
            let mut lo = 0usize;
            let mut hi = exc_count;
            while lo < hi {
                let mid = (lo + hi) / 2;
                if exc_idx(mid) < first {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            let mut e = lo;
            while e < exc_count {
                let row = exc_idx(e);
                if row >= end {
                    break;
                }
                out[row - first] = exc_val(e);
                e += 1;
            }
        }
    }
    Ok(out)
}

// --------------------------------------------------------------------------- ALPRD64 (top 12 + 52)

/// Byte length of `n` 52-bit right parts packed 2 per 13 bytes, plus 2 trailing zero slack bytes.
#[inline]
fn right52_bytes(n: usize) -> usize {
    (n / 2) * 13 + (n % 2) * 7 + 2
}

/// Encode `vals` (`f64` bit patterns) directly into `out`:
/// `[dict_len: u8][dict: u16*dict_len][right_52][huff_syms: u8][huff_pairs: 2*huff_syms]
///  [chunk_rows: u32][num_chunks: u32][chunk_meta: 5*num_chunks][chunk_data][exceptions]`.
pub fn encode_alprd64_into(vals: &[u64], max_bytes: usize, out: &mut Vec<u8>) -> bool {
    let n = vals.len();
    if n < 32 {
        return false;
    }

    let sample_n = n.min(1024);
    let step = (n / sample_n).max(1);
    let mut counts = [0u16; 4096];
    let mut present = Vec::with_capacity(64);
    let mut idx = 0usize;
    for _ in 0..sample_n {
        let left = (vals[idx] >> 52) as usize;
        if counts[left] == 0 {
            present.push(left as u16);
        }
        counts[left] = counts[left].saturating_add(1);
        idx += step;
    }

    present.sort_unstable_by(|&a, &b| counts[b as usize].cmp(&counts[a as usize]));
    if present.len() > ALPRD_MAX_DICT {
        present.truncate(ALPRD_MAX_DICT);
    }
    let covered: usize = present.iter().map(|&l| counts[l as usize] as usize).sum();
    if covered * 10 < sample_n * 9 {
        return false;
    }

    let r_len = right52_bytes(n);
    if r_len >= max_bytes {
        return false;
    }

    let dict = present;
    let dict_len = dict.len();
    let mut lut = [ALPRD_ESCAPE; 4096];
    for (code, &left) in dict.iter().enumerate() {
        lut[left as usize] = code as u8;
    }

    let start_pos = out.len();
    out.reserve(1 + dict_len * 2 + r_len + n / 2 + 128);
    out.push(dict_len as u8);
    for &l in &dict {
        out.extend_from_slice(&l.to_le_bytes());
    }
    let right_start = out.len();
    out.resize(right_start + r_len, 0);

    let ok = with_float_enc(|tls| {
        let codes = &mut tls.codes;
        codes.clear();
        codes.reserve(n);

        let right = &mut out[right_start..right_start + r_len];
        let mut exc_indices: Vec<u32> = Vec::new();
        let mut exc_lefts: Vec<u16> = Vec::new();
        let mut freq = [0u32; 256];
        let max_exc = n / 8;

        let pairs = n / 2;
        for k in 0..pairs {
            let i0 = k * 2;
            let v0 = vals[i0];
            let v1 = vals[i0 + 1];
            let l0 = (v0 >> 52) as usize;
            let l1 = (v1 >> 52) as usize;
            let c0 = lut[l0];
            let c1 = lut[l1];
            codes.push(c0);
            codes.push(c1);
            freq[c0 as usize] += 1;
            freq[c1 as usize] += 1;
            if c0 == ALPRD_ESCAPE {
                exc_indices.push(i0 as u32);
                exc_lefts.push(l0 as u16);
            }
            if c1 == ALPRD_ESCAPE {
                exc_indices.push((i0 + 1) as u32);
                exc_lefts.push(l1 as u16);
            }
            let r0 = v0 & MASK52;
            let r1 = v1 & MASK52;
            let b = k * 13;
            let lo = r0 | (r1 << 52);
            let hi = r1 >> 12;
            right[b..b + 8].copy_from_slice(&lo.to_le_bytes());
            right[b + 8..b + 13].copy_from_slice(&hi.to_le_bytes()[..5]);
        }
        if n % 2 == 1 {
            let i = n - 1;
            let v = vals[i];
            let l = (v >> 52) as usize;
            let c = lut[l];
            codes.push(c);
            freq[c as usize] += 1;
            if c == ALPRD_ESCAPE {
                exc_indices.push(i as u32);
                exc_lefts.push(l as u16);
            }
            let r = v & MASK52;
            let b = pairs * 13;
            right[b..b + 7].copy_from_slice(&r.to_le_bytes()[..7]);
        }
        if exc_indices.len() > max_exc {
            return false;
        }

        // Write column-level Huffman table ONCE (0 bytes if no table / single symbol).
        let huff_table = build_huff_enc_table(&freq);
        if let Some(ref table) = huff_table {
            out.push(table.sym_lens.len() as u8);
            for &(sym, l) in &table.sym_lens {
                out.push(sym);
                out.push(l);
            }
        } else {
            out.push(0);
        }

        let chunk_rows = ALPRD_CHUNK_ROWS.min(n);
        let num_chunks = n.div_ceil(chunk_rows);
        out.extend_from_slice(&(chunk_rows as u32).to_le_bytes());
        out.extend_from_slice(&(num_chunks as u32).to_le_bytes());
        let meta_pos = out.len();
        out.resize(meta_pos + num_chunks * 5, 0);

        for (ci, chunk) in codes.chunks(chunk_rows).enumerate() {
            let (tag, len) =
                if (dict_len == 1 && exc_indices.is_empty()) || chunk.iter().all(|&b| b == 0) {
                    (CODE_TAG_CONSTANT_ZERO, 0usize)
                } else {
                    let can_bitpack4 = chunk.iter().all(|&b| b < 16);
                    let bp4_len = if can_bitpack4 {
                        chunk.len().div_ceil(2)
                    } else {
                        usize::MAX
                    };
                    let huff_ok = huff_table.as_ref().is_some_and(|t| {
                        encode_huffman4_body(chunk, t, &mut tls.streams, &mut tls.scratch)
                    });
                    let huff_len = if huff_ok {
                        tls.scratch.len()
                    } else {
                        usize::MAX
                    };

                    if huff_len < bp4_len && huff_len < chunk.len() {
                        out.extend_from_slice(&tls.scratch[..huff_len]);
                        (CODE_TAG_HUFFMAN4_U8, huff_len)
                    } else if bp4_len < chunk.len() {
                        let s = out.len();
                        out.resize(s + bp4_len, 0);
                        let dst = &mut out[s..];
                        for (i, pair) in chunk.chunks(2).enumerate() {
                            dst[i] = pair[0] | (pair.get(1).copied().unwrap_or(0) << 4);
                        }
                        (CODE_TAG_BITPACK4, bp4_len)
                    } else {
                        out.extend_from_slice(chunk);
                        (CODE_TAG_RAW_U8, chunk.len())
                    }
                };
            let m = meta_pos + ci * 5;
            out[m] = tag;
            out[m + 1..m + 5].copy_from_slice(&(len as u32).to_le_bytes());
        }

        out.extend_from_slice(&(exc_indices.len() as u32).to_le_bytes());
        for &idx in &exc_indices {
            out.extend_from_slice(&idx.to_le_bytes());
        }
        for &left in &exc_lefts {
            out.extend_from_slice(&left.to_le_bytes());
        }
        out.len() - start_pos < max_bytes
    });

    if !ok {
        out.truncate(start_pos);
    }
    ok
}

fn decode_code_chunk_tls(
    key: &str,
    tag: u8,
    src: &[u8],
    rows: usize,
    huff_lut: Option<&[u16; HUFF_LUT_SIZE]>,
    valid_dict_len: Option<usize>,
    tls: &mut FloatDecodeTls,
) -> Result<()> {
    if rows > MAX_DECOMPRESSED_BYTES {
        return Err(QdbError::corrupt(key, "ALPRD code chunk exceeds limit"));
    }
    tls.codes.clear();
    match tag {
        CODE_TAG_CONSTANT_ZERO => {
            tls.codes.resize(rows, 0);
        }
        CODE_TAG_BITPACK4 => {
            if src.len() != rows.div_ceil(2) {
                return Err(QdbError::corrupt(key, "ALPRD bitpack4 length mismatch"));
            }
            tls.codes.reserve(rows);
            let pairs = rows / 2;
            for &b in &src[..pairs] {
                tls.codes.push(b & 0x0F);
                tls.codes.push(b >> 4);
            }
            if rows % 2 == 1 {
                tls.codes.push(src[pairs] & 0x0F);
            }
        }
        CODE_TAG_RAW_U8 => {
            if src.len() != rows {
                return Err(QdbError::corrupt(key, "ALPRD raw code length mismatch"));
            }
            tls.codes.extend_from_slice(src);
        }
        CODE_TAG_ZSTD_U8 => {
            tls.codes.resize(rows, 0);
            let dec = match tls.decompressor.as_mut() {
                Some(d) => d,
                None => {
                    let d =
                        zstd::bulk::Decompressor::new().map_err(|e| QdbError::corrupt(key, e))?;
                    tls.decompressor.insert(d)
                }
            };
            let n = dec
                .decompress_to_buffer(src, tls.codes.as_mut_slice())
                .map_err(|e| QdbError::corrupt(key, e))?;
            if n != rows {
                return Err(QdbError::corrupt(key, "ALPRD zstd code length mismatch"));
            }
        }
        CODE_TAG_HUFFMAN4_U8 => {
            let lut =
                huff_lut.ok_or_else(|| QdbError::corrupt(key, "missing column Huffman table"))?;
            decode_huffman4_u8(key, src, lut, rows, &mut tls.codes)?;
            return Ok(());
        }
        _ => return Err(QdbError::corrupt(key, "unknown ALPRD code tag")),
    }
    if let Some(dict_len) = valid_dict_len
        && tls
            .codes
            .iter()
            .any(|&c| (c as usize) >= dict_len && c != ALPRD_ESCAPE)
    {
        return Err(QdbError::corrupt(key, "ALPRD code out of dictionary range"));
    }
    Ok(())
}

struct ParsedAlprd64<'a> {
    dict_len: usize,
    dict_shifted: [u64; 256],
    right: &'a [u8],
    huff_pairs: &'a [u8],
    chunk_rows: usize,
    chunks: Vec<(u8, usize, usize)>,
    chunk_data: &'a [u8],
    exc_count: usize,
    exc_idx_bytes: &'a [u8],
    exc_left_bytes: &'a [u8],
}

fn parse_alprd64<'a>(key: &'a str, payload: &'a [u8], count: usize) -> Result<ParsedAlprd64<'a>> {
    let mut c = Cursor::new(key, payload);
    let dict_len = c.read_u8()? as usize;
    if dict_len == 0 || dict_len > ALPRD_MAX_DICT {
        return Err(QdbError::corrupt(key, "invalid ALPRD64 dict_len"));
    }
    let mut dict_shifted = [0u64; 256];
    for slot in &mut dict_shifted[..dict_len] {
        *slot = u64::from(c.read_u16()?) << 52;
    }
    let right_len = (count / 2)
        .checked_mul(13)
        .and_then(|v| v.checked_add((count % 2) * 7 + 2))
        .ok_or_else(|| QdbError::corrupt(key, "ALPRD64 right52 length overflow"))?;
    let right = c.read_slice(right_len)?;
    let huff_syms = c.read_u8()? as usize;
    let huff_pairs = c.read_slice(huff_syms * 2)?;
    let chunk_rows = c.read_u32()? as usize;
    let num_chunks = c.read_u32()? as usize;
    if chunk_rows == 0 || num_chunks != count.div_ceil(chunk_rows) {
        return Err(QdbError::corrupt(key, "invalid ALPRD64 chunk header"));
    }
    let chunk_meta_bytes = num_chunks
        .checked_mul(5)
        .ok_or_else(|| QdbError::corrupt(key, "ALPRD64 chunk meta overflow"))?;
    let chunk_meta = c.read_slice(chunk_meta_bytes)?;
    let mut chunks = Vec::with_capacity(num_chunks);
    let mut total_code_bytes = 0usize;
    for entry in chunk_meta.as_chunks::<5>().0 {
        let tag = entry[0];
        let len = u32::from_le_bytes(entry[1..5].try_into().unwrap()) as usize;
        let start = total_code_bytes;
        total_code_bytes = total_code_bytes
            .checked_add(len)
            .ok_or_else(|| QdbError::corrupt(key, "ALPRD64 code length overflow"))?;
        chunks.push((tag, start, total_code_bytes));
    }
    let chunk_data = c.read_slice(total_code_bytes)?;
    let exc_count = c.read_u32()? as usize;
    if exc_count > count {
        return Err(QdbError::corrupt(
            key,
            "ALPRD64 exception count exceeds rows",
        ));
    }
    let exc_idx_len = exc_count
        .checked_mul(4)
        .ok_or_else(|| QdbError::corrupt(key, "ALPRD64 exception index overflow"))?;
    let exc_left_len = exc_count
        .checked_mul(2)
        .ok_or_else(|| QdbError::corrupt(key, "ALPRD64 exception value overflow"))?;
    let exc_idx_bytes = c.read_slice(exc_idx_len)?;
    let exc_left_bytes = c.read_slice(exc_left_len)?;
    // Validate exception indices are strictly increasing and `< count`.
    let mut prev_exc: Option<usize> = None;
    for &ch in exc_idx_bytes.as_chunks::<4>().0 {
        let idx = u32::from_le_bytes(ch) as usize;
        if idx >= count || prev_exc.is_some_and(|p| idx <= p) {
            return Err(QdbError::corrupt(key, "ALPRD64 exception indices invalid"));
        }
        prev_exc = Some(idx);
    }
    Ok(ParsedAlprd64 {
        dict_len,
        dict_shifted,
        right,
        huff_pairs,
        chunk_rows,
        chunks,
        chunk_data,
        exc_count,
        exc_idx_bytes,
        exc_left_bytes,
    })
}

/// Decode `Alprd64` directly into a caller-provided slice `dst` of length `window.1` (or `count`).
/// Every slot in `dst` is initialized on `Ok(())`.
pub fn decode_alprd64_into(
    key: &str,
    payload: &[u8],
    count: usize,
    window: Option<(usize, usize)>,
    dst: &mut [MaybeUninit<u64>],
) -> Result<()> {
    let (first, rows) = window.unwrap_or((0, count));
    if first.checked_add(rows).is_none_or(|end| end > count) {
        return Err(QdbError::corrupt(key, "ALPRD64 window outside column"));
    }
    if dst.len() != rows {
        return Err(QdbError::corrupt(key, "ALPRD64 dst length mismatch"));
    }
    if rows == 0 {
        return Ok(());
    }
    let p = parse_alprd64(key, payload, count)?;
    let end = first + rows;
    let ch_start = first / p.chunk_rows;
    let ch_end = (end - 1) / p.chunk_rows;

    // Build column-level fused LUT ONCE if any touched chunk uses Huffman4.
    let need_huff = (ch_start..=ch_end).any(|ch| p.chunks[ch].0 == CODE_TAG_HUFFMAN4_U8);
    let mut fused_lut: Option<[u64; HUFF_LUT_SIZE]> = None;
    let mut u16_lut: Option<[u16; HUFF_LUT_SIZE]> = None;
    if need_huff {
        if p.huff_pairs.is_empty() {
            return Err(QdbError::corrupt(key, "missing ALPRD64 Huffman table"));
        }
        // Build fused u64 LUT if any full chunk is decoded; u16 LUT for partial edge chunks.
        let any_full = (ch_start..=ch_end).any(|ch| {
            let base = ch * p.chunk_rows;
            let ch_rows = (count - base).min(p.chunk_rows);
            p.chunks[ch].0 == CODE_TAG_HUFFMAN4_U8 && first <= base && end >= base + ch_rows
        });
        let any_partial = (ch_start..=ch_end).any(|ch| {
            let base = ch * p.chunk_rows;
            let ch_rows = (count - base).min(p.chunk_rows);
            p.chunks[ch].0 == CODE_TAG_HUFFMAN4_U8 && !(first <= base && end >= base + ch_rows)
        });
        if any_full {
            fused_lut = Some(build_huff_lut_u64(
                key,
                p.huff_pairs,
                p.dict_len,
                &p.dict_shifted,
            )?);
        }
        if any_partial {
            u16_lut = Some(build_huff_lut_u16(key, p.huff_pairs, p.dict_len)?);
        }
    }

    with_float_dec(|tls| {
        let mut out_pos = 0usize;
        for ch in ch_start..=ch_end {
            let base = ch * p.chunk_rows;
            let ch_rows = (count - base).min(p.chunk_rows);
            let (tag, s, e) = p.chunks[ch];
            let row_start = first.max(base);
            let row_stop = end.min(base + ch_rows);

            // Fused fast path: full Huffman4 chunk decoded straight into `dst` (zero `tls.codes`!).
            if tag == CODE_TAG_HUFFMAN4_U8 && row_start == base && row_stop == base + ch_rows {
                let lut = fused_lut.as_ref().expect("built above");
                decode_huffman4_fused_f64(
                    key,
                    &p.chunk_data[s..e],
                    lut,
                    p.right,
                    base,
                    ch_rows,
                    &mut dst[out_pos..out_pos + ch_rows],
                )?;
                out_pos += ch_rows;
                continue;
            }

            decode_code_chunk_tls(
                key,
                tag,
                &p.chunk_data[s..e],
                ch_rows,
                u16_lut.as_ref(),
                Some(p.dict_len),
                tls,
            )?;
            let code_buf = &tls.codes;
            let mut row = row_start;
            let stop = row_stop;

            if row < stop && (row & 1) == 1 {
                let b = (row >> 1) * 13 + 6;
                let w = u64::from_le_bytes(p.right[b..b + 8].try_into().unwrap());
                dst[out_pos]
                    .write(((w >> 4) & MASK52) | p.dict_shifted[code_buf[row - base] as usize]);
                out_pos += 1;
                row += 1;
            }
            let pairs = (stop - row) / 2;
            let mut b = (row >> 1) * 13;
            let mut ci = row - base;
            let pair_dst = &mut dst[out_pos..out_pos + pairs * 2];
            for out_pair in pair_dst.as_chunks_mut::<2>().0 {
                let w0 = u64::from_le_bytes(p.right[b..b + 8].try_into().unwrap());
                let w1 = u64::from_le_bytes(p.right[b + 6..b + 14].try_into().unwrap());
                out_pair[0].write((w0 & MASK52) | p.dict_shifted[code_buf[ci] as usize]);
                out_pair[1].write(((w1 >> 4) & MASK52) | p.dict_shifted[code_buf[ci + 1] as usize]);
                b += 13;
                ci += 2;
            }
            out_pos += pairs * 2;
            row += pairs * 2;
            if row < stop {
                let w = u64::from_le_bytes(p.right[b..b + 8].try_into().unwrap());
                dst[out_pos].write((w & MASK52) | p.dict_shifted[code_buf[ci] as usize]);
                out_pos += 1;
            }
        }
        Ok(())
    })?;

    if p.exc_count > 0 {
        let exc_idx = |k: usize| -> usize {
            u32::from_le_bytes(p.exc_idx_bytes[k * 4..k * 4 + 4].try_into().unwrap()) as usize
        };
        let exc_left = |k: usize| -> u64 {
            u64::from(u16::from_le_bytes(
                p.exc_left_bytes[k * 2..k * 2 + 2].try_into().unwrap(),
            )) << 52
        };
        let mut lo = 0usize;
        let mut hi = p.exc_count;
        while lo < hi {
            let mid = (lo + hi) / 2;
            if exc_idx(mid) < first {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        let mut e = lo;
        while e < p.exc_count {
            let row = exc_idx(e);
            if row >= end {
                break;
            }
            // SAFETY: every slot `0..rows` in `dst` was initialized by the chunk loop above.
            let slot = unsafe { dst[row - first].assume_init_mut() };
            *slot = (*slot & MASK52) | exc_left(e);
            e += 1;
        }
    }
    Ok(())
}

pub fn decode_alprd64(
    key: &str,
    payload: &[u8],
    count: usize,
    window: Option<(usize, usize)>,
    indices: Option<&[usize]>,
) -> Result<Vec<u64>> {
    if let Some(idxs) = indices {
        check_alloc_bytes(key, idxs.len(), 8)?;
        let p = parse_alprd64(key, payload, count)?;
        let u16_lut = if !p.huff_pairs.is_empty() {
            Some(build_huff_lut_u16(key, p.huff_pairs, p.dict_len)?)
        } else {
            None
        };
        let mut out = Vec::with_capacity(idxs.len());
        with_float_dec(|tls| {
            let mut loaded_chunk = usize::MAX;
            for &row in idxs {
                if row >= count {
                    return Err(QdbError::corrupt(key, "ALPRD64 gather index out of bounds"));
                }
                let ch = row / p.chunk_rows;
                if ch != loaded_chunk {
                    let (tag, s, e) = p.chunks[ch];
                    let ch_rows = (count - ch * p.chunk_rows).min(p.chunk_rows);
                    decode_code_chunk_tls(
                        key,
                        tag,
                        &p.chunk_data[s..e],
                        ch_rows,
                        u16_lut.as_ref(),
                        Some(p.dict_len),
                        tls,
                    )?;
                    loaded_chunk = ch;
                }
                let code = tls.codes[row - ch * p.chunk_rows];
                let b = (row >> 1) * 13 + (row & 1) * 6;
                let shift = (row & 1) * 4;
                let w = u64::from_le_bytes(p.right[b..b + 8].try_into().unwrap());
                out.push(((w >> shift) & MASK52) | p.dict_shifted[code as usize]);
            }
            Ok(())
        })?;
        if p.exc_count > 0 {
            let exc_idx = |k: usize| -> usize {
                u32::from_le_bytes(p.exc_idx_bytes[k * 4..k * 4 + 4].try_into().unwrap()) as usize
            };
            let exc_left = |k: usize| -> u64 {
                u64::from(u16::from_le_bytes(
                    p.exc_left_bytes[k * 2..k * 2 + 2].try_into().unwrap(),
                )) << 52
            };
            let mut e = 0usize;
            for (pos, &row) in idxs.iter().enumerate() {
                while e < p.exc_count && exc_idx(e) < row {
                    e += 1;
                }
                if e < p.exc_count && exc_idx(e) == row {
                    out[pos] = (out[pos] & MASK52) | exc_left(e);
                    e += 1;
                }
            }
        }
        return Ok(out);
    }

    let (_, rows) = window.unwrap_or((0, count));
    check_alloc_bytes(key, rows, 8)?;
    let mut out: Vec<u64> = Vec::with_capacity(rows);
    decode_alprd64_into(
        key,
        payload,
        count,
        window,
        &mut out.spare_capacity_mut()[..rows],
    )?;
    // SAFETY: `decode_alprd64_into` initialized every element in `0..rows`.
    unsafe { out.set_len(rows) };
    Ok(out)
}

// --------------------------------------------------------------------------- ALPRD32 (top 8 + 24)

/// Encode `Float32` bit patterns by splitting into top 8 bits (Zstd) and 24-bit right parts.
pub fn encode_alprd32(vals: &[u32], max_bytes: usize) -> Option<Vec<u8>> {
    let n = vals.len();
    if n < 64 {
        return None;
    }
    let r_len = n * 3 + 1;
    if r_len >= max_bytes {
        return None;
    }
    let mut right = vec![0u8; r_len];
    let top_stored = with_float_enc(|tls| {
        tls.codes.clear();
        tls.codes.reserve(n);
        for (i, &v) in vals.iter().enumerate() {
            tls.codes.push((v >> 24) as u8);
            let b = i * 3;
            let le = v.to_le_bytes();
            right[b] = le[0];
            right[b + 1] = le[1];
            right[b + 2] = le[2];
        }
        let comp = match tls.compressor.as_mut() {
            Some(c) => c,
            None => tls.compressor.insert(zstd::bulk::Compressor::new(1).ok()?),
        };
        let bound = zstd::zstd_safe::compress_bound(n);
        if tls.scratch.len() < bound {
            tls.scratch.resize(bound, 0);
        }
        let len = comp.compress_to_buffer(&tls.codes, &mut tls.scratch).ok()?;
        Some(tls.scratch[..len].to_vec())
    })?;

    if top_stored.len() + 5 + r_len >= max_bytes {
        return None;
    }
    let mut out = Vec::with_capacity(5 + top_stored.len() + r_len);
    out.push(CODE_TAG_ZSTD_U8);
    out.extend_from_slice(&(top_stored.len() as u32).to_le_bytes());
    out.extend_from_slice(&top_stored);
    out.extend_from_slice(&right);
    Some(out)
}

pub fn decode_alprd32(
    key: &str,
    payload: &[u8],
    count: usize,
    window: Option<(usize, usize)>,
    indices: Option<&[usize]>,
) -> Result<Vec<u32>> {
    let mut c = Cursor::new(key, payload);
    let tag = c.read_u8()?;
    let top_len = c.read_u32()? as usize;
    let top_src = c.read_slice(top_len)?;
    let right_len = count
        .checked_mul(3)
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| QdbError::corrupt(key, "ALPRD32 right length overflow"))?;
    let right = c.read_slice(right_len)?;
    with_float_dec(|tls| {
        decode_code_chunk_tls(key, tag, top_src, count, None, None, tls)?;
        let top = &tls.codes;
        let assemble = |i: usize| -> u32 {
            let b = i * 3;
            let w = u32::from_le_bytes(right[b..b + 4].try_into().unwrap()) & 0x00FF_FFFF;
            w | (u32::from(top[i]) << 24)
        };
        if let Some(idxs) = indices {
            check_alloc_bytes(key, idxs.len(), 4)?;
            let mut out = Vec::with_capacity(idxs.len());
            for &i in idxs {
                if i >= count {
                    return Err(QdbError::corrupt(key, "ALPRD32 gather index out of bounds"));
                }
                out.push(assemble(i));
            }
            return Ok(out);
        }
        let (first, rows) = window.unwrap_or((0, count));
        if first.checked_add(rows).is_none_or(|e| e > count) {
            return Err(QdbError::corrupt(key, "ALPRD32 window outside column"));
        }
        check_alloc_bytes(key, rows, 4)?;
        Ok((first..first + rows).map(assemble).collect())
    })
}
