//! Fast path for reads into pandas: copy the decoded data once, straight into the layout of a
//! pandas 2-D block, in a mutable pyarrow buffer (so the DataFrame stays writable).
//!
//! Used for the common case of a frame whose data columns all have one plain NumPy numeric
//! dtype and no nulls; everything else goes through the Arrow table and pyarrow.

use arrow_array::{Array, RecordBatch};
use arrow_schema::{DataType, TimeUnit};
use pyo3::prelude::*;
use qdb_core::ReadResult;

pub struct Layout {
    pub code: &'static str,
    item: usize,
    /// Schema positions of the data columns, in output order.
    data: Vec<usize>,
    pub names: Vec<String>,
    /// Unit and time zone of the timeseries index (always schema position 0).
    pub index: Option<(&'static str, Option<String>)>,
}

fn numpy_type(dt: &DataType) -> Option<(&'static str, &'static str, usize)> {
    Some(match dt {
        DataType::Float64 => ("f8", "float64", 8),
        DataType::Float32 => ("f4", "float32", 4),
        DataType::Int64 => ("i8", "int64", 8),
        DataType::Int32 => ("i4", "int32", 4),
        DataType::Int16 => ("i2", "int16", 2),
        DataType::Int8 => ("i1", "int8", 1),
        DataType::UInt64 => ("u8", "uint64", 8),
        DataType::UInt32 => ("u4", "uint32", 4),
        DataType::UInt16 => ("u2", "uint16", 2),
        DataType::UInt8 => ("u1", "uint8", 1),
        _ => return None,
    })
}

fn unit_code(unit: &TimeUnit) -> &'static str {
    match unit {
        TimeUnit::Second => "s",
        TimeUnit::Millisecond => "ms",
        TimeUnit::Microsecond => "us",
        TimeUnit::Nanosecond => "ns",
    }
}

/// Whether the stored normalization describes a frame whose pandas form is data columns over
/// an optional datetime or range index.
fn supports_normalization(normalization: Option<&str>) -> bool {
    let norm: serde_json::Value = normalization
        .and_then(|n| serde_json::from_str(n).ok())
        .unwrap_or(serde_json::Value::Null);
    match norm["kind"].as_str().unwrap_or("arrow") {
        "pandas_df" => matches!(
            norm["index"]["type"].as_str(),
            Some("datetime") | Some("range")
        ),
        "arrow" | "polars_df" => true,
        _ => false,
    }
}

/// Whether pyarrow's `pandas` schema metadata (if present) describes plain NumPy columns of
/// `numpy_name` with no extra index columns or MultiIndex column headers.
fn plain_numpy_metadata(
    schema: &arrow_schema::Schema,
    index_column: Option<&str>,
    names: &[String],
    numpy_name: &str,
) -> bool {
    let Some(raw) = schema.metadata().get("pandas") else {
        return true;
    };
    let Ok(meta) = serde_json::from_str::<serde_json::Value>(raw) else {
        return false;
    };
    let Some(index_columns) = meta["index_columns"].as_array() else {
        return false;
    };
    if index_columns
        .iter()
        .filter_map(|e| e.as_str())
        .any(|name| Some(name) != index_column)
    {
        return false;
    }
    if meta["column_indexes"]
        .as_array()
        .is_some_and(|c| c.len() > 1)
    {
        return false;
    }
    let Some(cols) = meta["columns"].as_array() else {
        return false;
    };
    let numpy_types: std::collections::HashMap<&str, &str> = cols
        .iter()
        .filter_map(|c| Some((c["field_name"].as_str()?, c["numpy_type"].as_str()?)))
        .collect();
    names
        .iter()
        .all(|name| numpy_types.get(name.as_str()) == Some(&numpy_name))
}

/// The block layout for `result`, or `None` if the fast path does not apply.
pub fn layout(result: &ReadResult) -> Option<Layout> {
    if !supports_normalization(result.version.normalization.as_deref()) {
        return None;
    }
    let schema = &result.schema;
    let index_column = result.version.index_column.as_deref();
    let has_index =
        index_column.is_some_and(|name| schema.fields().first().is_some_and(|f| f.name() == name));
    if index_column.is_some() && !has_index {
        return None;
    }
    let data: Vec<usize> = (usize::from(has_index)..schema.fields().len()).collect();
    let first = schema.field(*data.first()?);
    let (code, numpy_name, item) = numpy_type(first.data_type())?;
    if data
        .iter()
        .any(|&i| schema.field(i).data_type() != first.data_type())
    {
        return None;
    }
    let index = if has_index {
        match schema.field(0).data_type() {
            DataType::Timestamp(unit, tz) => {
                Some((unit_code(unit), tz.as_deref().map(String::from)))
            }
            _ => return None,
        }
    } else {
        None
    };
    let names: Vec<String> = data
        .iter()
        .map(|&i| schema.field(i).name().clone())
        .collect();
    if !plain_numpy_metadata(schema, index_column, &names, numpy_name) {
        return None;
    }
    let no_nulls = |pos: usize| {
        result
            .batches
            .iter()
            .all(|b| b.column(pos).null_count() == 0)
    };
    if !data.iter().all(|&i| no_nulls(i)) || (has_index && !no_nulls(0)) {
        return None;
    }
    Some(Layout {
        code,
        item,
        data,
        names,
        index,
    })
}

/// A mutable buffer of `len` bytes from pyarrow's memory pool, contents uninitialized.
///
/// The pool (jemalloc/mimalloc) reuses freed memory, so large results do not pay a page fault
/// per 4 KB on every read the way a fresh system allocation does. NumPy views of these buffers
/// are writable.
fn pool_buffer(py: Python<'_>, len: usize) -> PyResult<(Bound<'_, PyAny>, usize)> {
    let buffer = py
        .import(pyo3::intern!(py, "pyarrow"))?
        .call_method1(pyo3::intern!(py, "allocate_buffer"), (len,))?;
    let address: usize = buffer.getattr(pyo3::intern!(py, "address"))?.extract()?;
    Ok((buffer, address))
}

/// Copy `column` of `batch` into `dest`.
///
/// # Safety
/// `dest` must hold `batch.num_rows() * item` writable bytes not written concurrently.
unsafe fn copy_part(batch: &RecordBatch, column: usize, item: usize, dest: usize) {
    let data = batch.column(column).to_data();
    let len = data.len() * item;
    let start = data.offset() * item;
    let src = &data.buffers()[0].as_slice()[start..start + len];
    // SAFETY: guaranteed by the caller.
    unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), dest as *mut u8, len) };
}

/// Copy the data columns into one column-major block and the index into an int64 array.
pub fn fill<'py>(
    py: Python<'py>,
    result: ReadResult,
    layout: &Layout,
) -> PyResult<(Bound<'py, PyAny>, Option<Bound<'py, PyAny>>, usize)> {
    let rows = result.num_rows();
    let column_bytes = rows * layout.item;
    let (block, block_ptr) = pool_buffer(py, column_bytes * layout.data.len())?;
    let index = if layout.index.is_some() {
        Some(pool_buffer(py, rows * 8)?)
    } else {
        None
    };
    let index_ptr = index.as_ref().map(|(_, p)| *p);
    let batches = result.batches;
    let item = layout.item;
    let data = &layout.data;
    // One task per (column, batch): an even spread across threads, including page faults
    // on the fresh buffers.
    let mut offsets = Vec::with_capacity(batches.len());
    let mut row = 0;
    for b in &batches {
        offsets.push(row);
        row += b.num_rows();
    }
    let mut tasks: Vec<(usize, usize, usize, usize)> = Vec::new(); // (batch, column, item, dest)
    for (j, &pos) in data.iter().enumerate() {
        for (b, &off) in offsets.iter().enumerate() {
            tasks.push((b, pos, item, block_ptr + j * column_bytes + off * item));
        }
    }
    if let Some(ptr) = index_ptr {
        for (b, &off) in offsets.iter().enumerate() {
            tasks.push((b, 0, 8, ptr + off * 8));
        }
    }
    py.detach(|| {
        let threads = std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .min(tasks.len().max(1));
        std::thread::scope(|scope| {
            for t in 0..threads {
                let (batches, tasks) = (&batches, &tasks);
                scope.spawn(move || {
                    for &(b, column, item, dest) in tasks.iter().skip(t).step_by(threads) {
                        // SAFETY: tasks write disjoint ranges of buffers sized for all rows.
                        unsafe { copy_part(&batches[b], column, item, dest) };
                    }
                });
            }
        });
        // Views of storage memory (if any) are released here, before Python sees anything.
        drop(batches);
    });
    Ok((block, index.map(|(b, _)| b), rows))
}
