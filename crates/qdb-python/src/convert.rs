//! Fast conversions between NumPy memory and Arrow arrays.

use std::sync::Arc;

use arrow_schema::DataType;
use pyo3::buffer::PyUntypedBuffer;
use pyo3::prelude::*;

use crate::InvalidInput;

const ROW_BLOCK: usize = 2048;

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

/// Copy column `c` of a row-major `rows x cols` matrix of `T` into `out[c]`, for rows in
/// `range`. Rows are processed in blocks so the source block stays in cache across columns.
///
/// # Safety
/// `src` must hold `rows * cols` values; each `out[c]` must hold `rows` values; no other thread
/// may write `range` of any `out[c]`.
unsafe fn transpose_range<T: Copy>(
    src: *const T,
    cols: usize,
    out: &[usize],
    range: std::ops::Range<usize>,
) {
    let mut start = range.start;
    while start < range.end {
        let end = (start + ROW_BLOCK).min(range.end);
        for (c, &dst) in out.iter().enumerate() {
            let dst = dst as *mut T;
            for r in start..end {
                // SAFETY: indices are within the bounds stated above.
                unsafe { dst.add(r).write(src.add(r * cols + c).read_unaligned()) };
            }
        }
        start = end;
    }
}

fn transpose(src: usize, rows: usize, cols: usize, item: usize, out: &[usize]) {
    let threads = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(8)
        .min(rows.div_ceil(ROW_BLOCK).max(1));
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
    let column_bytes = rows * item;
    let out_ptrs: Vec<usize> = (0..cols).map(|c| base + c * column_bytes).collect();
    let src = buffer.buf_ptr() as usize;
    // `buffer` keeps the NumPy array alive and `dest` is held by the caller throughout.
    py.detach(|| transpose(src, rows, cols, item, &out_ptrs));
    drop(buffer);
    Ok(())
}

/// Convert a 1-D NumPy object array of Python `str` (with `None` or NaN for missing values)
/// to an Arrow `large_utf8` array. Returns `None` if any element is something else, so the
/// caller can fall back to pyarrow's general conversion.
#[pyfunction]
pub fn strings_from_objects(
    py: Python<'_>,
    array: &Bound<'_, PyAny>,
) -> PyResult<Option<pyo3_arrow::PyArray>> {
    use arrow_array::LargeStringArray;
    use arrow_buffer::{NullBufferBuilder, OffsetBuffer, ScalarBuffer};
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
    let items = buffer.buf_ptr() as *const *mut ffi::PyObject;
    let none = py.None();
    let none_ptr = none.as_ptr();
    let mut offsets: Vec<i64> = Vec::with_capacity(n + 1);
    offsets.push(0);
    let mut values: Vec<u8> = Vec::with_capacity(n * 8);
    let mut nulls = NullBufferBuilder::new(n);
    let mut saw_string = false;
    for i in 0..n {
        // SAFETY: the buffer holds `n` valid object pointers and keeps the array alive; the
        // GIL is held throughout, so the objects cannot change or be freed.
        let obj = unsafe { *items.add(i) };
        unsafe {
            if obj == none_ptr {
                nulls.append_null();
            } else if ffi::PyUnicode_Check(obj) != 0 {
                let mut size: ffi::Py_ssize_t = 0;
                let data = ffi::PyUnicode_AsUTF8AndSize(obj, &mut size);
                if data.is_null() {
                    return Err(PyErr::fetch(py));
                }
                values.extend_from_slice(std::slice::from_raw_parts(
                    data as *const u8,
                    size as usize,
                ));
                nulls.append_non_null();
                saw_string = true;
            } else if ffi::PyFloat_Check(obj) != 0 && ffi::PyFloat_AsDouble(obj).is_nan() {
                nulls.append_null();
            } else {
                return Ok(None);
            }
        }
        offsets.push(values.len() as i64);
    }
    drop(buffer);
    if !saw_string {
        // No strings at all: let pyarrow infer the type (all-missing becomes `null`, which
        // later appends can promote to any type).
        return Ok(None);
    }
    let array = LargeStringArray::try_new(
        OffsetBuffer::new(ScalarBuffer::from(offsets)),
        values.into(),
        nulls.finish(),
    )
    .map_err(|e| InvalidInput::new_err(e.to_string()))?;
    Ok(Some(pyo3_arrow::PyArray::from_array_ref(Arc::new(array))))
}

/// FxHash (as used by rustc): far faster than the default SipHash for short keys; the keys
/// here are column values, not attacker-chosen in a way that matters for a one-off read.
#[derive(Default, Clone, Copy)]
struct FxBuild;

struct FxHasher(u64);

impl std::hash::BuildHasher for FxBuild {
    type Hasher = FxHasher;
    fn build_hasher(&self) -> FxHasher {
        FxHasher(0)
    }
}

impl std::hash::Hasher for FxHasher {
    fn write(&mut self, bytes: &[u8]) {
        const SEED: u64 = 0x51_7c_c1_b7_27_22_0a_95;
        let (words, rest) = bytes.as_chunks::<8>();
        for word in words {
            let word = u64::from_le_bytes(*word);
            self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(SEED);
        }
        for &b in rest {
            self.0 = (self.0.rotate_left(5) ^ u64::from(b)).wrapping_mul(SEED);
        }
    }
    fn finish(&self) -> u64 {
        // MurmurHash3 fmix64: spread entropy into the low bits the table indexes by (plain
        // FxHash leaves them nearly constant for keys that differ only in their last bytes).
        let mut h = self.0;
        h ^= h >> 33;
        h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
        h ^= h >> 33;
        h = h.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
        h ^ (h >> 33)
    }
}

/// Fill `out`, a 1-D NumPy object array (as from `np.empty(n, dtype=object)`), with Python
/// `str` objects for an Arrow string column (`None` for nulls). With `dedup`, equal strings
/// share one object, which is faster and smaller for low-cardinality columns.
#[pyfunction]
pub fn strings_to_objects(
    py: Python<'_>,
    column: pyo3_arrow::PyChunkedArray,
    out: &Bound<'_, PyAny>,
    dedup: bool,
) -> PyResult<()> {
    use arrow_array::Array;
    use arrow_array::cast::AsArray;
    use pyo3::ffi;

    let (chunks, _field) = column.into_inner();
    let total: usize = chunks.iter().map(|c| c.len()).sum();
    let buffer = PyUntypedBuffer::get(out)?;
    if buffer.dimensions() != 1
        || buffer.shape()[0] != total
        || buffer.item_size() != std::mem::size_of::<*mut ffi::PyObject>()
        || buffer.format().to_bytes() != b"O"
        || buffer.readonly()
    {
        return Err(InvalidInput::new_err(
            "out must be a writable 1-D object array with one slot per value",
        ));
    }
    let slots = buffer.buf_ptr() as *mut *mut ffi::PyObject;
    let none = py.None();
    let mut cache: std::collections::HashMap<&[u8], *mut ffi::PyObject, FxBuild> =
        std::collections::HashMap::with_hasher(FxBuild);
    let put = |i: usize, obj: *mut ffi::PyObject| {
        // SAFETY: `i < total`; the slot holds an owned reference (None initially) which is
        // released after the new owned reference is stored. The GIL is held throughout.
        unsafe {
            let old = *slots.add(i);
            *slots.add(i) = obj;
            ffi::Py_XDECREF(old);
        }
    };
    let new_str = |s: &[u8]| -> PyResult<*mut ffi::PyObject> {
        // SAFETY: valid UTF-8 bytes (Arrow strings) and the GIL is held.
        let obj = unsafe {
            ffi::PyUnicode_FromStringAndSize(s.as_ptr() as *const _, s.len() as ffi::Py_ssize_t)
        };
        if obj.is_null() {
            Err(PyErr::fetch(py))
        } else {
            Ok(obj)
        }
    };
    let mut i = 0;
    let mut result = Ok(());
    'outer: for chunk in &chunks {
        let values: Box<dyn Iterator<Item = Option<&[u8]>>> = match chunk.data_type() {
            DataType::LargeUtf8 => Box::new(
                chunk
                    .as_string::<i64>()
                    .iter()
                    .map(|v| v.map(str::as_bytes)),
            ),
            DataType::Utf8 => Box::new(
                chunk
                    .as_string::<i32>()
                    .iter()
                    .map(|v| v.map(str::as_bytes)),
            ),
            DataType::Utf8View => {
                Box::new(chunk.as_string_view().iter().map(|v| v.map(str::as_bytes)))
            }
            other => {
                result = Err(InvalidInput::new_err(format!(
                    "not a string column: {other}"
                )));
                break 'outer;
            }
        };
        for value in values {
            let obj = match value {
                None => none.clone_ref(py).into_ptr(),
                Some(s) if dedup => match cache.get(s) {
                    // SAFETY: cached objects are alive (the cache owns a reference).
                    Some(&obj) => unsafe {
                        ffi::Py_INCREF(obj);
                        obj
                    },
                    None => match new_str(s) {
                        Ok(obj) => {
                            // SAFETY: one extra reference for the cache.
                            unsafe { ffi::Py_INCREF(obj) };
                            cache.insert(s, obj);
                            obj
                        }
                        Err(e) => {
                            result = Err(e);
                            break 'outer;
                        }
                    },
                },
                Some(s) => match new_str(s) {
                    Ok(obj) => obj,
                    Err(e) => {
                        result = Err(e);
                        break 'outer;
                    }
                },
            };
            put(i, obj);
            i += 1;
        }
    }
    for (_, obj) in cache.drain() {
        // SAFETY: release the cache's reference; the array keeps its own.
        unsafe { ffi::Py_DECREF(obj) };
    }
    drop(buffer);
    result
}
