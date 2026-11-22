//! Fast conversions between NumPy memory and Arrow arrays.

use arrow_schema::DataType;
use pyo3::buffer::PyUntypedBuffer;
use pyo3::prelude::*;

use crate::InvalidInput;

const TILE_ROWS: usize = 32;
const TILE_COLS: usize = 16;

fn arrow_type(dtype: &str) -> Option<(DataType, usize)> {
    Some(match dtype {
        "f8" => (DataType::Float64, 8),
        "f4" => (DataType::Float32, 4),
        "f2" => (DataType::Float16, 2),
        "i8" => (DataType::Int64, 8),
        "i4" => (DataType::Int32, 4),
        "i2" => (DataType::Int16, 2),
        "i1" => (DataType::Int8, 1),
        "u8" => (DataType::UInt64, 8),
        "u4" => (DataType::UInt32, 4),
        "u2" => (DataType::UInt16, 2),
        "u1" => (DataType::UInt8, 1),
        _ => return None,
    })
}

/// Copy columns of a row-major `rows x cols` matrix of `T` into `out[c]`, for rows in `range`.
/// Uses an L1-resident `TILE_ROWS x TILE_COLS` staging tile so both source reads and destination
/// writes are contiguous, avoiding strided cache/TLB thrashing on wide matrices.
///
/// # Safety
/// `src` must hold `rows * cols` values; each `out[c]` must hold `rows` values; no other thread
/// may write `range` of any `out[c]`.
unsafe fn transpose_range<T: Copy + Default>(
    src: *const T,
    cols: usize,
    out: &[usize],
    range: std::ops::Range<usize>,
) {
    let mut tile = [[T::default(); TILE_COLS]; TILE_ROWS];
    let elem_bytes = std::mem::size_of::<T>();
    let mut r0 = range.start;
    while r0 < range.end {
        let r1 = (r0 + TILE_ROWS).min(range.end);
        let nr = r1 - r0;
        let mut c0 = 0;
        while c0 < cols {
            let c1 = (c0 + TILE_COLS).min(cols);
            let nc = c1 - c0;
            let row_bytes = nc * elem_bytes;
            for (dr, tile_row) in tile.iter_mut().take(nr).enumerate() {
                // SAFETY: `(r0 + dr) * cols + c0 + nc <= rows * cols`; byte copy avoids alignment
                // requirements on `src`.
                unsafe {
                    let row_ptr = src.add((r0 + dr) * cols + c0) as *const u8;
                    std::ptr::copy_nonoverlapping(
                        row_ptr,
                        tile_row.as_mut_ptr() as *mut u8,
                        row_bytes,
                    );
                }
            }
            for dc in 0..nc {
                // SAFETY: `out[c0 + dc]` holds `rows` elements and `r0 + nr <= rows`;
                // `write_unaligned` avoids alignment requirements on caller-provided buffers.
                let dst = unsafe { (out[c0 + dc] as *mut T).add(r0) };
                for (dr, tile_row) in tile.iter().take(nr).enumerate() {
                    unsafe { dst.add(dr).write_unaligned(tile_row[dc]) };
                }
            }
            c0 = c1;
        }
        r0 = r1;
    }
}

fn transpose(src: usize, rows: usize, cols: usize, item: usize, out: &[usize]) {
    let threads = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(8)
        .min(rows.div_ceil(256).max(1));
    let per = rows.div_ceil(threads);
    std::thread::scope(|scope| {
        for t in 0..threads {
            let range = (t * per).min(rows)..((t + 1) * per).min(rows);
            scope.spawn(move || {
                // SAFETY: threads write disjoint row ranges; sizes checked by the caller.
                unsafe {
                    match item {
                        8 => transpose_range(src as *const u64, cols, out, range),
                        4 => transpose_range(src as *const u32, cols, out, range),
                        2 => transpose_range(src as *const u16, cols, out, range),
                        _ => transpose_range(src as *const u8, cols, out, range),
                    }
                }
            });
        }
    });
}

/// Whether a buffer-protocol format string describes native byte order (no prefix, `@`, `=`,
/// or the explicit marker of the platform's endianness).
fn native_byte_order(format: &[u8]) -> bool {
    match format.first() {
        Some(b'<') => cfg!(target_endian = "little"),
        Some(b'>') | Some(b'!') => cfg!(target_endian = "big"),
        _ => true,
    }
}

/// Transpose a C-contiguous 2-D NumPy array (rows x columns) of one numeric dtype into
/// `dest`, a mutable buffer (from pyarrow's memory pool) of `rows * columns * itemsize` bytes,
/// column after column.
///
/// pandas stores a DataFrame built from a 2-D array as one block whose columns are strided;
/// converting those column by column costs a slow strided copy each.
#[pyfunction]
pub fn split_columns_into(
    py: Python<'_>,
    array: &Bound<'_, PyAny>,
    dtype: &str,
    dest: &Bound<'_, PyAny>,
) -> PyResult<()> {
    let (_, item) = arrow_type(dtype)
        .ok_or_else(|| InvalidInput::new_err(format!("unsupported dtype '{dtype}'")))?;
    let buffer = PyUntypedBuffer::get(array)?;
    if buffer.dimensions() != 2 || !buffer.is_c_contiguous() || buffer.item_size() != item {
        return Err(InvalidInput::new_err(
            "split_columns_into needs a C-contiguous 2-D array of the given dtype",
        ));
    }
    // The bytes are copied as they are, so they must already be in native byte order.
    if !native_byte_order(buffer.format().to_bytes()) {
        return Err(InvalidInput::new_err(
            "split_columns_into needs an array in native byte order",
        ));
    }
    let (rows, cols) = (buffer.shape()[0], buffer.shape()[1]);
    let bytes = rows
        .checked_mul(item)
        .and_then(|b| b.checked_mul(cols))
        .ok_or_else(|| InvalidInput::new_err("array too large"))?;
    if !dest.getattr("is_mutable")?.extract::<bool>()? || dest.len()? < bytes {
        return Err(InvalidInput::new_err(
            "destination buffer is too small or not mutable",
        ));
    }
    let base: usize = dest.getattr("address")?.extract()?;
    if bytes == 0 {
        drop(buffer);
        return Ok(());
    }
    let src = buffer.buf_ptr() as usize;
    let src_end = src
        .checked_add(bytes)
        .ok_or_else(|| InvalidInput::new_err("source address overflow"))?;
    let base_end = base
        .checked_add(bytes)
        .ok_or_else(|| InvalidInput::new_err("destination address overflow"))?;
    if src < base_end && base < src_end {
        return Err(InvalidInput::new_err(
            "source and destination buffers must not overlap",
        ));
    }
    let column_bytes = rows * item;
    let out_ptrs: Vec<usize> = (0..cols).map(|c| base + c * column_bytes).collect();
    // `buffer` keeps the NumPy array alive and `dest` is held by the caller throughout.
    py.detach(|| transpose(src, rows, cols, item, &out_ptrs));
    drop(buffer);
    Ok(())
}

/// Convert a 1-D NumPy object array of Python `str` (with `None` or NaN for missing values)
/// to a `pyarrow.Array` of type `large_utf8`, backed by pyarrow's memory pool (avoiding system
/// `mmap` page faults and Arrow C Data Interface round-trips). Returns `None` if any element is
/// something else, so the caller can fall back to pyarrow's general conversion.
#[pyfunction]
pub fn strings_from_objects<'py>(
    py: Python<'py>,
    array: &Bound<'py, PyAny>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    use arrow_buffer::NullBufferBuilder;
    use pyo3::ffi;

    let buffer = PyUntypedBuffer::get(array)?;
    if buffer.dimensions() != 1
        || buffer.item_size() != std::mem::size_of::<*mut ffi::PyObject>()
        || !buffer.is_c_contiguous()
        || buffer.format().to_bytes() != b"O"
    {
        return Ok(None);
    }
    let n = buffer.shape()[0];
    if n == 0 {
        return Ok(None);
    }
    let items = buffer.buf_ptr() as *const *mut ffi::PyObject;
    let none = py.None();
    let none_ptr = none.as_ptr();
    // Sample up to 64 evenly-spaced slots to size the values pool buffer, dividing by total
    // sampled slots (including None/NULL) and capping initial allocation so a single huge string
    // cannot over-reserve gigabytes (overflow falls back to a geometrically growing Vec).
    const MAX_INITIAL_VALUES_BYTES: usize = 64 << 20;
    let mut sample_bytes = 0usize;
    let mut sample_total = 0usize;
    let step = (n / 64).max(1);
    let mut idx = 0;
    while idx < n {
        // SAFETY: `idx < n` and the buffer keeps the array alive under the GIL.
        let obj = unsafe { *items.add(idx) };
        sample_total += 1;
        if obj.is_null() || obj == none_ptr {
            // Missing value.
        } else if unsafe { ffi::PyUnicode_Check(obj) != 0 } {
            let mut size: ffi::Py_ssize_t = 0;
            let data = unsafe { ffi::PyUnicode_AsUTF8AndSize(obj, &mut size) };
            if data.is_null() {
                // Clear and surface e.g. UnicodeEncodeError on lone surrogates immediately.
                return Err(PyErr::fetch(py));
            }
            sample_bytes = sample_bytes.saturating_add(size as usize);
        } else if unsafe { ffi::PyFloat_Check(obj) != 0 && ffi::PyFloat_AsDouble(obj).is_nan() } {
            // NaN is treated as missing.
        } else {
            // Non-string object column (e.g. bytes/Decimal): bail out before allocating buffers.
            return Ok(None);
        }
        idx += step;
    }
    let est_bytes = if sample_bytes > 0 {
        let avg = sample_bytes.div_ceil(sample_total);
        n.saturating_mul(avg.saturating_add((avg >> 3).max(1)))
            .clamp(64, MAX_INITIAL_VALUES_BYTES)
    } else {
        n.saturating_mul(8).clamp(64, MAX_INITIAL_VALUES_BYTES)
    };

    let pa = py.import(pyo3::intern!(py, "pyarrow"))?;
    let offsets_bytes = n
        .checked_add(1)
        .and_then(|v| v.checked_mul(8))
        .ok_or_else(|| InvalidInput::new_err("string column too large"))?;
    let offsets_buf = pa.call_method1(pyo3::intern!(py, "allocate_buffer"), (offsets_bytes,))?;
    let offsets_ptr = offsets_buf
        .getattr(pyo3::intern!(py, "address"))?
        .extract::<usize>()? as *mut i64;
    let values_buf = pa.call_method1(pyo3::intern!(py, "allocate_buffer"), (est_bytes,))?;
    let values_ptr = values_buf
        .getattr(pyo3::intern!(py, "address"))?
        .extract::<usize>()? as *mut u8;

    // SAFETY: `offsets_buf` holds `(n + 1)` i64s.
    unsafe { *offsets_ptr = 0 };
    let mut pos: usize = 0;
    let mut overflow: Option<Vec<u8>> = None;
    let mut nulls: Option<NullBufferBuilder> = None;
    let mut saw_string = false;
    // Tiny L1-resident direct-mapped cache from `PyObject*` -> UTF-8 slice (valid for the loop
    // because the GIL is held and Python `str` objects are immutable).
    let mut cache: [(usize, *const u8, usize); 512] = [(0, std::ptr::null(), 0); 512];

    for i in 0..n {
        // SAFETY: the buffer holds `n` object pointer slots (possibly NULL from `np.empty`) and
        // keeps the array alive; the GIL is held throughout, so objects cannot change or be freed.
        let obj = unsafe { *items.add(i) };
        let slice_opt: Option<(*const u8, usize)> = if obj.is_null() || obj == none_ptr {
            None
        } else {
            let addr = obj as usize;
            let slot = ((addr >> 6) ^ (addr >> 14)) & 511;
            let hit = cache[slot];
            if hit.0 == addr && !hit.1.is_null() {
                Some((hit.1, hit.2))
            } else {
                unsafe {
                    if ffi::PyUnicode_Check(obj) != 0 {
                        let mut size: ffi::Py_ssize_t = 0;
                        let data = ffi::PyUnicode_AsUTF8AndSize(obj, &mut size);
                        if data.is_null() {
                            return Err(PyErr::fetch(py));
                        }
                        let ptr = data as *const u8;
                        let len = size as usize;
                        cache[slot] = (addr, ptr, len);
                        Some((ptr, len))
                    } else if ffi::PyFloat_Check(obj) != 0 && ffi::PyFloat_AsDouble(obj).is_nan() {
                        None
                    } else {
                        return Ok(None);
                    }
                }
            }
        };

        if let Some((ptr, len)) = slice_opt {
            let next_pos = pos
                .checked_add(len)
                .filter(|&p| p <= i64::MAX as usize)
                .ok_or_else(|| InvalidInput::new_err("string column exceeds 64-bit offsets"))?;
            if let Some(vec) = overflow.as_mut() {
                if len > 0 {
                    // SAFETY: `ptr` points to `len` valid UTF-8 bytes while GIL is held.
                    vec.extend_from_slice(unsafe { std::slice::from_raw_parts(ptr, len) });
                }
                pos = next_pos;
            } else if next_pos <= est_bytes {
                if len > 0 {
                    // SAFETY: `next_pos <= est_bytes` and `values_ptr` owns `est_bytes` bytes.
                    unsafe { std::ptr::copy_nonoverlapping(ptr, values_ptr.add(pos), len) };
                }
                pos = next_pos;
            } else {
                let mut vec = Vec::with_capacity(next_pos.max(est_bytes.saturating_mul(2)));
                if pos > 0 {
                    // SAFETY: `values_ptr[..pos]` was initialized by prior writes.
                    vec.extend_from_slice(unsafe { std::slice::from_raw_parts(values_ptr, pos) });
                }
                if len > 0 {
                    vec.extend_from_slice(unsafe { std::slice::from_raw_parts(ptr, len) });
                }
                pos = next_pos;
                overflow = Some(vec);
            }
            if let Some(nb) = nulls.as_mut() {
                nb.append_non_null();
            }
            saw_string = true;
        } else {
            let nb = nulls.get_or_insert_with(|| {
                let mut b = NullBufferBuilder::new(n);
                b.append_n_non_nulls(i);
                b
            });
            nb.append_null();
        }
        // SAFETY: `i + 1 <= n` and `offsets_ptr` holds `n + 1` i64s.
        unsafe { *offsets_ptr.add(i + 1) = pos as i64 };
    }
    drop(buffer);
    if !saw_string {
        // No strings at all: let pyarrow infer the type (all-missing becomes `null`, which
        // later appends can promote to any type).
        return Ok(None);
    }

    let final_values = if let Some(vec) = overflow {
        let buf = pa.call_method1(pyo3::intern!(py, "allocate_buffer"), (vec.len(),))?;
        if !vec.is_empty() {
            let dst = buf
                .getattr(pyo3::intern!(py, "address"))?
                .extract::<usize>()? as *mut u8;
            // SAFETY: `buf` has size `vec.len()`.
            unsafe { std::ptr::copy_nonoverlapping(vec.as_ptr(), dst, vec.len()) };
        }
        buf
    } else if pos < est_bytes {
        values_buf.call_method1(pyo3::intern!(py, "slice"), (0usize, pos))?
    } else {
        values_buf
    };

    let null_buf: Bound<'py, PyAny> = match nulls.and_then(|mut b| b.finish()) {
        Some(nb) => {
            let bytes = nb.buffer().as_slice();
            let buf = pa.call_method1(pyo3::intern!(py, "allocate_buffer"), (bytes.len(),))?;
            if !bytes.is_empty() {
                let dst = buf
                    .getattr(pyo3::intern!(py, "address"))?
                    .extract::<usize>()? as *mut u8;
                // SAFETY: `buf` has size `bytes.len()`.
                unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len()) };
            }
            buf
        }
        None => py.None().into_bound(py),
    };

    let large_str_type = pa.call_method0(pyo3::intern!(py, "large_string"))?;
    let array_cls = pa.getattr(pyo3::intern!(py, "Array"))?;
    let pa_array = array_cls.call_method1(
        pyo3::intern!(py, "from_buffers"),
        (large_str_type, n, (null_buf, offsets_buf, final_values)),
    )?;
    Ok(Some(pa_array))
}
