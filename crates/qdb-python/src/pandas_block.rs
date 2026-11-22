//! Fast paths for reads into Python (pandas and Arrow/Polars):
//!
//! 1. Uniform numeric pandas block ([`Layout`]): copies decoded data once, in parallel, straight
//!    into one column-major mutable pyarrow pool buffer (reused memory, zero page faults).
//! 2. Mixed numeric + object-string pandas columns ([`MixedLayout`], pandas < 3): copies numeric
//!    columns and index into pool buffers in parallel and converts `Utf8`/`LargeUtf8` and
//!    dictionary-encoded Parquet string columns directly into 1-D NumPy `object` arrays under the
//!    GIL (one Python `str` per unique dictionary entry).
//! 3. Pool-backed Arrow table ([`ArrowPoolLayout`]): when LMDB returned zero-copy views of
//!    non-null fixed-width columns, copies them in parallel into one pyarrow pool buffer to form a
//!    single-chunk `pa.Table` without per-batch system allocations or page faults.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

use arrow_array::cast::AsArray;
use arrow_array::types::Int32Type;
use arrow_array::{Array, DictionaryArray, LargeStringArray, RecordBatch, StringArray};
use arrow_schema::{DataType, Schema, TimeUnit};
use pyo3::buffer::PyUntypedBuffer;
use pyo3::ffi;
use pyo3::prelude::*;
use qdb_core::{DirectRead, ReadResult, StreamingDirectPlan};
use serde::Deserialize;

use crate::InvalidInput;

pub struct Layout {
    pub code: &'static str,
    item: usize,
    /// Schema positions of the data columns, in output order.
    data: Vec<usize>,
    /// Final pandas column labels (already resolved from `pandas` schema metadata).
    pub labels: Vec<String>,
    /// Name of the pandas column index (e.g. `df.columns.name`), if any.
    pub column_index_name: Option<String>,
    /// Resolved pandas index name (e.g. `df.index.name`), if any.
    pub index_label: Option<String>,
    /// Unit and time zone of the timeseries index (always schema position 0).
    pub index: Option<(&'static str, Option<String>)>,
}

pub enum MixedColKind {
    Numeric { code: &'static str, item: usize },
    ObjectString,
}

pub struct MixedCol {
    pos: usize,
    pub kind: MixedColKind,
}

pub struct MixedLayout {
    pub cols: Vec<MixedCol>,
    pub labels: Vec<String>,
    pub column_index_name: Option<String>,
    pub index_label: Option<String>,
    pub index: Option<(&'static str, Option<String>)>,
}

pub struct ArrowPoolLayout {
    /// `(byte_offset, byte_len, item_width)` per schema column in the combined pool buffer.
    spans: Vec<(usize, usize, usize)>,
    total_bytes: usize,
    pub rows: usize,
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

fn default_index_name(column: Option<&str>) -> Option<String> {
    match column {
        None => None,
        Some(c) if c.starts_with("__index_level_") => None,
        Some(c) => Some(c.to_string()),
    }
}

#[derive(Deserialize)]
struct NormIndex<'a> {
    #[serde(default, borrow, rename = "type")]
    kind: Option<Cow<'a, str>>,
}

#[derive(Deserialize)]
struct NormDoc<'a> {
    #[serde(default, borrow)]
    kind: Option<Cow<'a, str>>,
    #[serde(default, borrow)]
    index: Option<NormIndex<'a>>,
}

/// Whether the stored normalization describes a frame whose pandas form is data columns over
/// an optional datetime or range index.
fn supports_normalization(normalization: Option<&str>) -> bool {
    let Some(raw) = normalization else {
        return true;
    };
    let Ok(doc) = serde_json::from_str::<NormDoc<'_>>(raw) else {
        return true;
    };
    match doc.kind.as_deref().unwrap_or("arrow") {
        "pandas_df" => matches!(
            doc.index.as_ref().and_then(|i| i.kind.as_deref()),
            Some("datetime") | Some("range")
        ),
        "arrow" | "polars_df" => true,
        _ => false,
    }
}

#[derive(Deserialize)]
#[serde(untagged)]
enum IndexCol<'a> {
    Name(#[serde(borrow)] Cow<'a, str>),
    Other(serde::de::IgnoredAny),
}

#[derive(Deserialize)]
struct ColumnIndexMeta<'a> {
    #[serde(default, borrow)]
    name: Option<Cow<'a, str>>,
}

#[derive(Deserialize)]
struct ColumnMeta<'a> {
    #[serde(default, borrow)]
    name: Option<Cow<'a, str>>,
    #[serde(default, borrow)]
    field_name: Option<Cow<'a, str>>,
    #[serde(default, borrow)]
    numpy_type: Option<Cow<'a, str>>,
}

#[derive(Deserialize)]
struct PandasMeta<'a> {
    #[serde(default, borrow)]
    index_columns: Option<Vec<IndexCol<'a>>>,
    #[serde(default, borrow)]
    column_indexes: Option<Vec<ColumnIndexMeta<'a>>>,
    #[serde(default, borrow)]
    columns: Option<Vec<ColumnMeta<'a>>>,
}

struct ResolvedPandasMeta {
    labels: Vec<String>,
    column_index_name: Option<String>,
    index_label: Option<String>,
}

/// Parse pyarrow's `pandas` schema metadata once using borrowed zero-copy deserialization,
/// verifying that every requested column matches `expected_numpy_types[i]` and resolving output
/// column/index labels so Python does not need to call `json.loads`.
fn resolve_pandas_metadata(
    schema: &Schema,
    index_column: Option<&str>,
    field_names: &[&str],
    expected_numpy_types: &[&str],
) -> Option<ResolvedPandasMeta> {
    let Some(raw) = schema.metadata().get("pandas") else {
        return Some(ResolvedPandasMeta {
            labels: field_names.iter().map(|s| (*s).to_string()).collect(),
            column_index_name: None,
            index_label: default_index_name(index_column),
        });
    };
    let meta: PandasMeta<'_> = serde_json::from_str(raw).ok()?;
    let index_columns = meta.index_columns.as_ref()?;
    if index_columns.iter().any(|entry| match entry {
        IndexCol::Name(name) => Some(name.as_ref()) != index_column,
        IndexCol::Other(_) => false,
    }) {
        return None;
    }
    if meta.column_indexes.as_ref().is_some_and(|c| c.len() > 1) {
        return None;
    }
    let cols = meta.columns.as_ref()?;
    // Index only the entries needed (O(cols) scan with borrowed slices, zero String allocations).
    let needed: HashSet<&str> = field_names.iter().copied().chain(index_column).collect();
    let mut col_info: HashMap<&str, (Option<&str>, Option<&str>)> =
        HashMap::with_capacity(needed.len());
    for c in cols {
        if let Some(field) = c.field_name.as_deref()
            && needed.contains(field)
        {
            col_info.insert(field, (c.name.as_deref(), c.numpy_type.as_deref()));
        }
    }

    let mut labels = Vec::with_capacity(field_names.len());
    for (&field_name, &want_numpy) in field_names.iter().zip(expected_numpy_types) {
        let &(label, numpy_type) = col_info.get(field_name)?;
        if numpy_type != Some(want_numpy) {
            return None;
        }
        // Data columns in QDB always have string names; if metadata had a null label, fall back.
        labels.push(label?.to_string());
    }
    let index_label = match index_column {
        None => None,
        Some(idx_col) => match col_info.get(idx_col) {
            Some(&(label, _)) => label.map(str::to_string),
            None => Some(idx_col.to_string()),
        },
    };
    let column_index_name = meta
        .column_indexes
        .as_ref()
        .and_then(|v| v.first())
        .and_then(|c| c.name.as_deref())
        .map(str::to_string);

    Some(ResolvedPandasMeta {
        labels,
        column_index_name,
        index_label,
    })
}

fn has_extension_metadata(field: &arrow_schema::Field) -> bool {
    field.metadata().contains_key("ARROW:extension:name")
}

fn is_supported_object_string_array(dt: &DataType) -> bool {
    matches!(dt, DataType::Utf8 | DataType::LargeUtf8)
        || matches!(
            dt,
            DataType::Dictionary(k, v) if **k == DataType::Int32 && **v == DataType::Utf8
        )
}

/// Cheap pre-fetch check for whether `(version, schema)` can use [`layout_direct`] on pandas reads.
pub fn supports_direct_pandas_schema(
    version: &qdb_core::VersionRecord,
    schema: &arrow_schema::SchemaRef,
) -> bool {
    layout_direct_from(version, schema).is_some()
}

/// Cheap pre-fetch check for whether `schema` can use [`layout_arrow_pool_direct`].
pub fn supports_direct_arrow_schema(schema: &arrow_schema::SchemaRef) -> bool {
    !schema.fields().is_empty() && !schema.fields().iter().any(|f| has_extension_metadata(f))
}

/// Uniform numeric 2-D pandas block layout for a [`DirectRead`] (already validated non-null
/// fixed-width matching schema).
pub fn layout_direct(direct: &DirectRead) -> Option<Layout> {
    layout_direct_from(direct.version(), direct.schema())
}

/// Uniform numeric 2-D pandas block layout for a [`StreamingDirectPlan`].
pub fn layout_direct_streaming(plan: &StreamingDirectPlan) -> Option<Layout> {
    layout_direct_from(plan.version(), plan.schema())
}

fn layout_direct_from(
    version: &qdb_core::VersionRecord,
    schema: &arrow_schema::SchemaRef,
) -> Option<Layout> {
    if !supports_normalization(version.normalization.as_deref()) {
        return None;
    }
    let ncols = schema.fields().len();
    if schema.fields().iter().any(|f| has_extension_metadata(f)) {
        return None;
    }
    let index_column = version.index_column.as_deref();
    let has_index =
        index_column.is_some_and(|name| schema.fields().first().is_some_and(|f| f.name() == name));
    if index_column.is_some() && !has_index {
        return None;
    }
    let data: Vec<usize> = (usize::from(has_index)..ncols).collect();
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
    let field_names: Vec<&str> = data
        .iter()
        .map(|&i| schema.field(i).name().as_str())
        .collect();
    let expected = vec![numpy_name; field_names.len()];
    let resolved = resolve_pandas_metadata(schema, index_column, &field_names, &expected)?;
    Some(Layout {
        code,
        item,
        data,
        labels: resolved.labels,
        column_index_name: resolved.column_index_name,
        index_label: resolved.index_label,
        index,
    })
}

/// Decode a [`DirectRead`] straight into one column-major pyarrow pool block and optional index
/// buffer (zero intermediate column allocations, zero extra memcpy).
pub fn fill_direct<'py>(
    py: Python<'py>,
    direct: DirectRead,
    layout: &Layout,
) -> PyResult<(Bound<'py, PyAny>, Option<Bound<'py, PyAny>>, usize)> {
    let rows = direct.total_rows();
    let column_bytes = rows
        .checked_mul(layout.item)
        .ok_or_else(|| InvalidInput::new_err("result buffer too large"))?;
    let total_block_bytes = column_bytes
        .checked_mul(layout.data.len())
        .ok_or_else(|| InvalidInput::new_err("result buffer too large"))?;
    let (block, block_ptr) = pool_buffer(py, total_block_bytes)?;
    let index = if layout.index.is_some() {
        let index_bytes = rows
            .checked_mul(8)
            .ok_or_else(|| InvalidInput::new_err("result buffer too large"))?;
        Some(pool_buffer(py, index_bytes)?)
    } else {
        None
    };
    let index_ptr = index.as_ref().map(|(_, p)| *p);
    let mut dests = vec![(0usize, 0usize); direct.widths().len()];
    if let Some(ptr) = index_ptr {
        dests[0] = (ptr, rows * 8);
    }
    for (j, &pos) in layout.data.iter().enumerate() {
        dests[pos] = (block_ptr + j * column_bytes, column_bytes);
    }
    let res = py.detach(|| {
        let ptrs: Vec<(*mut u8, usize)> =
            dests.into_iter().map(|(p, l)| (p as *mut u8, l)).collect();
        // SAFETY: `ptrs` points to freshly allocated disjoint pyarrow pool buffers sized for `rows`.
        let r = unsafe { direct.decode_into(&ptrs) };
        drop(direct);
        r
    });
    res.map_err(crate::to_py)?;
    Ok((block, index.map(|(b, _)| b), rows))
}

/// Pool-backed Arrow table layout for a [`DirectRead`].
pub fn layout_arrow_pool_direct(direct: &DirectRead) -> Option<ArrowPoolLayout> {
    layout_arrow_pool_from_widths(direct.schema(), direct.widths(), direct.total_rows())
}

/// Pool-backed Arrow table layout for a [`StreamingDirectPlan`].
pub fn layout_arrow_pool_streaming(plan: &StreamingDirectPlan) -> Option<ArrowPoolLayout> {
    layout_arrow_pool_from_widths(plan.schema(), plan.widths(), plan.total_rows())
}

fn layout_arrow_pool_from_widths(
    schema: &Schema,
    widths: &[usize],
    rows: usize,
) -> Option<ArrowPoolLayout> {
    if rows == 0 {
        return None;
    }
    let ncols = schema.fields().len();
    if ncols == 0 || schema.fields().iter().any(|f| has_extension_metadata(f)) {
        return None;
    }
    let mut spans = Vec::with_capacity(ncols);
    let mut offset = 0usize;
    for &width in widths {
        offset = offset.checked_add(63)? & !63;
        let len = rows.checked_mul(width)?;
        spans.push((offset, len, width));
        offset = offset.checked_add(len)?;
    }
    Some(ArrowPoolLayout {
        spans,
        total_bytes: offset,
        rows,
    })
}

pub type BlockFill<'py> = (Bound<'py, PyAny>, Option<Bound<'py, PyAny>>, usize);

/// Fetch and decode a [`StreamingDirectPlan`] straight into one column-major pyarrow pool block
/// and optional index buffer. Returns `Ok(Ok((block, index, rows)))` on direct success, or
/// `Ok(Err(PreparedRead))` if any segment requires the general fallback path (preserving the plan
/// and any fetched whole-segment bytes).
pub fn fill_direct_streaming<'py>(
    py: Python<'py>,
    plan: StreamingDirectPlan,
    layout: &Layout,
    runtime: &tokio::runtime::Runtime,
) -> PyResult<Result<BlockFill<'py>, qdb_core::PreparedRead>> {
    let rows = plan.total_rows();
    let column_bytes = rows
        .checked_mul(layout.item)
        .ok_or_else(|| InvalidInput::new_err("result buffer too large"))?;
    let total_block_bytes = column_bytes
        .checked_mul(layout.data.len())
        .ok_or_else(|| InvalidInput::new_err("result buffer too large"))?;
    let (block, block_ptr) = pool_buffer(py, total_block_bytes)?;
    let index = if layout.index.is_some() {
        let index_bytes = rows
            .checked_mul(8)
            .ok_or_else(|| InvalidInput::new_err("result buffer too large"))?;
        Some(pool_buffer(py, index_bytes)?)
    } else {
        None
    };
    let index_ptr = index.as_ref().map(|(_, p)| *p);
    let mut dests = vec![(0usize, 0usize); plan.widths().len()];
    if let Some(ptr) = index_ptr {
        dests[0] = (ptr, rows * 8);
    }
    for (j, &pos) in layout.data.iter().enumerate() {
        dests[pos] = (block_ptr + j * column_bytes, column_bytes);
    }
    let fallback = py
        .detach(|| {
            let ptrs: Vec<(*mut u8, usize)> =
                dests.into_iter().map(|(p, l)| (p as *mut u8, l)).collect();
            // SAFETY: `ptrs` points to freshly allocated disjoint pyarrow pool buffers that stay
            // alive until `fetch_and_decode_into` (and its `DrainGuard`) completes.
            runtime.block_on(unsafe { plan.fetch_and_decode_into(&ptrs) })
        })
        .map_err(crate::to_py)?;
    if let Some(prepared) = fallback {
        return Ok(Err(prepared));
    }
    Ok(Ok((block, index.map(|(b, _)| b), rows)))
}

/// Fetch and decode a [`StreamingDirectPlan`] straight into one combined pyarrow memory-pool
/// buffer. Returns `Ok(Ok((buffer, spans)))` on direct success, or `Ok(Err(PreparedRead))` if
/// any segment requires the general fallback path.
pub fn fill_arrow_pool_streaming<'py>(
    py: Python<'py>,
    plan: StreamingDirectPlan,
    layout: &ArrowPoolLayout,
    runtime: &tokio::runtime::Runtime,
) -> PyResult<Result<ArrowPoolFill<'py>, qdb_core::PreparedRead>> {
    let (buffer, base_ptr) = pool_buffer(py, layout.total_bytes)?;
    let dests: Vec<(usize, usize)> = layout
        .spans
        .iter()
        .map(|&(off, len, _)| (base_ptr + off, len))
        .collect();
    let fallback = py
        .detach(|| {
            let ptrs: Vec<(*mut u8, usize)> =
                dests.into_iter().map(|(p, l)| (p as *mut u8, l)).collect();
            // SAFETY: `ptrs` points to disjoint 64-byte-aligned column spans inside `buffer`,
            // alive until `fetch_and_decode_into` (and its `DrainGuard`) completes.
            runtime.block_on(unsafe { plan.fetch_and_decode_into(&ptrs) })
        })
        .map_err(crate::to_py)?;
    if let Some(prepared) = fallback {
        return Ok(Err(prepared));
    }
    let col_spans = layout
        .spans
        .iter()
        .map(|&(off, len, _)| (off, len))
        .collect();
    Ok(Ok((buffer, col_spans)))
}

/// Decode a [`DirectRead`] straight into one combined pyarrow memory-pool buffer.
pub fn fill_arrow_pool_direct<'py>(
    py: Python<'py>,
    direct: DirectRead,
    layout: &ArrowPoolLayout,
) -> PyResult<ArrowPoolFill<'py>> {
    let (buffer, base_ptr) = pool_buffer(py, layout.total_bytes)?;
    let dests: Vec<(usize, usize)> = layout
        .spans
        .iter()
        .map(|&(off, len, _)| (base_ptr + off, len))
        .collect();
    let res = py.detach(|| {
        let ptrs: Vec<(*mut u8, usize)> =
            dests.into_iter().map(|(p, l)| (p as *mut u8, l)).collect();
        // SAFETY: `ptrs` points to disjoint 64-byte-aligned column spans inside `buffer`.
        let r = unsafe { direct.decode_into(&ptrs) };
        drop(direct);
        r
    });
    res.map_err(crate::to_py)?;
    let col_spans = layout
        .spans
        .iter()
        .map(|&(off, len, _)| (off, len))
        .collect();
    Ok((buffer, col_spans))
}

/// The uniform numeric 2-D block layout for `result`, or `None` if it does not apply.
pub fn layout(result: &ReadResult) -> Option<Layout> {
    if !supports_normalization(result.version.normalization.as_deref()) {
        return None;
    }
    let schema = &result.schema;
    let ncols = schema.fields().len();
    if result.batches.iter().any(|b| b.num_columns() != ncols)
        || schema.fields().iter().any(|f| has_extension_metadata(f))
    {
        return None;
    }
    let index_column = result.version.index_column.as_deref();
    let has_index =
        index_column.is_some_and(|name| schema.fields().first().is_some_and(|f| f.name() == name));
    if index_column.is_some() && !has_index {
        return None;
    }
    let data: Vec<usize> = (usize::from(has_index)..ncols).collect();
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
    let field_names: Vec<&str> = data
        .iter()
        .map(|&i| schema.field(i).name().as_str())
        .collect();
    let expected = vec![numpy_name; field_names.len()];
    let resolved = resolve_pandas_metadata(schema, index_column, &field_names, &expected)?;
    let matches_col = |pos: usize| {
        let want = schema.field(pos).data_type();
        result.batches.iter().all(|b| {
            let col = b.column(pos);
            col.data_type() == want && col.null_count() == 0
        })
    };
    if !data.iter().all(|&i| matches_col(i)) || (has_index && !matches_col(0)) {
        return None;
    }
    Some(Layout {
        code,
        item,
        data,
        labels: resolved.labels,
        column_index_name: resolved.column_index_name,
        index_label: resolved.index_label,
        index,
    })
}

/// Layout for mixed numeric (and, when `object_strings` is set on pandas < 3, plain object-string)
/// DataFrames.
pub fn layout_mixed(result: &ReadResult, object_strings: bool) -> Option<MixedLayout> {
    if result.num_rows() == 0 || !supports_normalization(result.version.normalization.as_deref()) {
        return None;
    }
    let schema = &result.schema;
    let ncols = schema.fields().len();
    if result.batches.iter().any(|b| b.num_columns() != ncols)
        || schema.fields().iter().any(|f| has_extension_metadata(f))
    {
        return None;
    }
    let index_column = result.version.index_column.as_deref();
    let has_index =
        index_column.is_some_and(|name| schema.fields().first().is_some_and(|f| f.name() == name));
    if index_column.is_some() && !has_index {
        return None;
    }
    let index = if has_index {
        let idx_dt = schema.field(0).data_type();
        if result.batches.iter().any(|b| {
            let col = b.column(0);
            col.data_type() != idx_dt || col.null_count() > 0
        }) {
            return None;
        }
        match idx_dt {
            DataType::Timestamp(unit, tz) => {
                Some((unit_code(unit), tz.as_deref().map(String::from)))
            }
            _ => return None,
        }
    } else {
        None
    };
    let start = usize::from(has_index);
    if start >= ncols {
        return None;
    }
    let mut cols = Vec::with_capacity(ncols - start);
    let mut field_names = Vec::with_capacity(ncols - start);
    let mut expected_numpy = Vec::with_capacity(ncols - start);

    for pos in start..ncols {
        let field = schema.field(pos);
        field_names.push(field.name().as_str());
        if let Some((code, numpy_name, item)) = numpy_type(field.data_type()) {
            if result.batches.iter().any(|b| {
                let col = b.column(pos);
                col.data_type() != field.data_type() || col.null_count() > 0
            }) {
                return None;
            }
            expected_numpy.push(numpy_name);
            cols.push(MixedCol {
                pos,
                kind: MixedColKind::Numeric { code, item },
            });
        } else if object_strings
            && matches!(field.data_type(), DataType::Utf8 | DataType::LargeUtf8)
        {
            // Every batch column must be Utf8, LargeUtf8, or Dictionary(Int32, Utf8).
            if !result
                .batches
                .iter()
                .all(|b| is_supported_object_string_array(b.column(pos).data_type()))
            {
                return None;
            }
            expected_numpy.push("object");
            cols.push(MixedCol {
                pos,
                kind: MixedColKind::ObjectString,
            });
        } else {
            return None;
        }
    }

    let resolved = resolve_pandas_metadata(schema, index_column, &field_names, &expected_numpy)?;
    // `pd.DataFrame(dict)` requires unique column labels.
    let mut unique = HashSet::with_capacity(resolved.labels.len());
    if !resolved.labels.iter().all(|l| unique.insert(l.as_str())) {
        return None;
    }
    Some(MixedLayout {
        cols,
        labels: resolved.labels,
        column_index_name: resolved.column_index_name,
        index_label: resolved.index_label,
        index,
    })
}

pub struct GroupByLayout {
    pub index_pos: usize,
    pub index_kind: GroupByIndexKind,
    pub index_label: Option<String>,
    pub cols: Vec<MixedCol>,
    pub labels: Vec<String>,
}

pub enum GroupByIndexKind {
    ObjectString,
    Numeric {
        code: &'static str,
        item: usize,
    },
    Timestamp {
        unit: &'static str,
        tz: Option<String>,
    },
}

/// Fast pandas layout for a `groupby` query result (one aggregated batch indexed by `index_col`).
pub fn layout_groupby(
    result: &ReadResult,
    index_col: &str,
    object_strings: bool,
) -> Option<GroupByLayout> {
    if result.num_rows() == 0 {
        return None;
    }
    let schema = &result.schema;
    let ncols = schema.fields().len();
    if result.batches.iter().any(|b| b.num_columns() != ncols)
        || schema.fields().iter().any(|f| has_extension_metadata(f))
    {
        return None;
    }
    let index_pos = schema.index_of(index_col).ok()?;
    let idx_dt = schema.field(index_pos).data_type();
    let index_kind = if matches!(idx_dt, DataType::Utf8 | DataType::LargeUtf8) {
        if !object_strings
            || !result
                .batches
                .iter()
                .all(|b| is_supported_object_string_array(b.column(index_pos).data_type()))
        {
            return None;
        }
        GroupByIndexKind::ObjectString
    } else if let Some((code, _, item)) = numpy_type(idx_dt) {
        if result.batches.iter().any(|b| {
            let col = b.column(index_pos);
            col.data_type() != idx_dt || col.null_count() > 0
        }) {
            return None;
        }
        GroupByIndexKind::Numeric { code, item }
    } else if let DataType::Timestamp(unit, tz) = idx_dt {
        if result.batches.iter().any(|b| {
            let col = b.column(index_pos);
            col.data_type() != idx_dt || col.null_count() > 0
        }) {
            return None;
        }
        GroupByIndexKind::Timestamp {
            unit: unit_code(unit),
            tz: tz.as_deref().map(String::from),
        }
    } else {
        return None;
    };

    let mut cols = Vec::with_capacity(ncols.saturating_sub(1));
    let mut labels = Vec::with_capacity(ncols.saturating_sub(1));
    for pos in 0..ncols {
        if pos == index_pos {
            continue;
        }
        let field = schema.field(pos);
        if let Some((code, _, item)) = numpy_type(field.data_type()) {
            if result.batches.iter().any(|b| {
                let col = b.column(pos);
                col.data_type() != field.data_type() || col.null_count() > 0
            }) {
                return None;
            }
            cols.push(MixedCol {
                pos,
                kind: MixedColKind::Numeric { code, item },
            });
            labels.push(field.name().clone());
        } else if object_strings
            && matches!(field.data_type(), DataType::Utf8 | DataType::LargeUtf8)
        {
            if !result
                .batches
                .iter()
                .all(|b| is_supported_object_string_array(b.column(pos).data_type()))
            {
                return None;
            }
            cols.push(MixedCol {
                pos,
                kind: MixedColKind::ObjectString,
            });
            labels.push(field.name().clone());
        } else {
            return None;
        }
    }
    let mut unique = HashSet::with_capacity(labels.len());
    if !labels.iter().all(|l| unique.insert(l.as_str())) {
        return None;
    }
    Some(GroupByLayout {
        index_pos,
        index_kind,
        index_label: default_index_name(Some(index_col)),
        cols,
        labels,
    })
}

/// Build per-column buffers/arrays and index for a `groupby` result.
pub fn fill_groupby<'py>(
    py: Python<'py>,
    result: ReadResult,
    layout: &GroupByLayout,
) -> PyResult<MixedFill<'py>> {
    let rows = result.num_rows();
    let batches = result.batches;
    let offsets = batch_row_offsets(&batches);

    let mut num_bufs: Vec<(usize, &'static str, Bound<'py, PyAny>)> = Vec::new();
    let mut tasks: Vec<(usize, usize, usize, usize)> = Vec::new();
    for (idx, col) in layout.cols.iter().enumerate() {
        if let MixedColKind::Numeric { code, item } = col.kind {
            let nbytes = rows
                .checked_mul(item)
                .ok_or_else(|| InvalidInput::new_err("result buffer too large"))?;
            let (buf, ptr) = pool_buffer(py, nbytes)?;
            for (b, &row_off) in offsets.iter().enumerate() {
                if batches[b].num_rows() > 0 {
                    tasks.push((b, col.pos, item, ptr + row_off * item));
                }
            }
            num_bufs.push((idx, code, buf));
        }
    }
    let num_index = match layout.index_kind {
        GroupByIndexKind::Numeric { item, .. } => {
            let nbytes = rows
                .checked_mul(item)
                .ok_or_else(|| InvalidInput::new_err("result buffer too large"))?;
            let (buf, ptr) = pool_buffer(py, nbytes)?;
            for (b, &row_off) in offsets.iter().enumerate() {
                if batches[b].num_rows() > 0 {
                    tasks.push((b, layout.index_pos, item, ptr + row_off * item));
                }
            }
            Some(buf)
        }
        GroupByIndexKind::Timestamp { .. } => {
            let nbytes = rows
                .checked_mul(8)
                .ok_or_else(|| InvalidInput::new_err("result buffer too large"))?;
            let (buf, ptr) = pool_buffer(py, nbytes)?;
            for (b, &row_off) in offsets.iter().enumerate() {
                if batches[b].num_rows() > 0 {
                    tasks.push((b, layout.index_pos, 8, ptr + row_off * 8));
                }
            }
            Some(buf)
        }
        GroupByIndexKind::ObjectString => None,
    };

    if !tasks.is_empty() {
        // Small groupby results run inline without spawning OS threads.
        if rows < 10_000 {
            for &(b, column, item, dest) in &tasks {
                // SAFETY: disjoint ranges of buffers sized for `rows`.
                unsafe { copy_part(&batches[b], column, item, dest) };
            }
        } else {
            py.detach(|| parallel_copy(&batches, &tasks));
        }
    }

    let index = match num_index {
        Some(buf) => Some(buf),
        None => Some(fill_object_string_column(
            py,
            &batches,
            layout.index_pos,
            rows,
        )?),
    };

    let mut out: Vec<Option<(Option<String>, Bound<'py, PyAny>)>> =
        (0..layout.cols.len()).map(|_| None).collect();
    for (idx, code, buf) in num_bufs {
        out[idx] = Some((Some(code.to_string()), buf));
    }
    for (idx, col) in layout.cols.iter().enumerate() {
        if matches!(col.kind, MixedColKind::ObjectString) {
            let arr = fill_object_string_column(py, &batches, col.pos, rows)?;
            out[idx] = Some((None, arr));
        }
    }
    let cols = out
        .into_iter()
        .map(|entry| entry.expect("every groupby column filled"))
        .collect();
    Ok((cols, index, rows))
}

/// Pool-backed Arrow table layout when storage returned zero-copy views (LMDB) of non-null
/// fixed-width primitive columns.
pub fn layout_arrow_pool(result: &ReadResult) -> Option<ArrowPoolLayout> {
    if result.view_ranges.is_empty() {
        return None;
    }
    let rows = result.num_rows();
    if rows == 0 {
        return None;
    }
    let schema = &result.schema;
    let ncols = schema.fields().len();
    if ncols == 0
        || result.batches.iter().any(|b| b.num_columns() != ncols)
        || schema.fields().iter().any(|f| has_extension_metadata(f))
    {
        return None;
    }
    let mut spans = Vec::with_capacity(ncols);
    let mut offset = 0usize;
    for pos in 0..ncols {
        let want = schema.field(pos).data_type();
        let width = want.primitive_width()?;
        if !result.batches.iter().all(|b| {
            let col = b.column(pos);
            col.data_type() == want && col.null_count() == 0 && col.to_data().buffers().len() == 1
        }) {
            return None;
        }
        // Align each column slice to 64 bytes for SIMD-friendly Arrow buffers.
        offset = offset.checked_add(63)? & !63;
        let len = rows.checked_mul(width)?;
        spans.push((offset, len, width));
        offset = offset.checked_add(len)?;
    }
    Some(ArrowPoolLayout {
        spans,
        total_bytes: offset,
        rows,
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
    if len == 0 {
        return;
    }
    let start = data.offset() * item;
    let src = &data.buffers()[0].as_slice()[start..start + len];
    // SAFETY: `len > 0` and guaranteed by the caller.
    unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), dest as *mut u8, len) };
}

fn parallel_copy(batches: &[RecordBatch], tasks: &[(usize, usize, usize, usize)]) {
    if tasks.is_empty() {
        return;
    }
    let threads = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(tasks.len());
    if threads <= 1 {
        for &(b, column, item, dest) in tasks {
            // SAFETY: tasks write disjoint ranges of buffers sized for all rows.
            unsafe { copy_part(&batches[b], column, item, dest) };
        }
        return;
    }
    std::thread::scope(|scope| {
        for t in 0..threads {
            scope.spawn(move || {
                for &(b, column, item, dest) in tasks.iter().skip(t).step_by(threads) {
                    // SAFETY: tasks write disjoint ranges of buffers sized for all rows.
                    unsafe { copy_part(&batches[b], column, item, dest) };
                }
            });
        }
    });
}

fn batch_row_offsets(batches: &[RecordBatch]) -> Vec<usize> {
    let mut offsets = Vec::with_capacity(batches.len());
    let mut row = 0;
    for b in batches {
        offsets.push(row);
        row += b.num_rows();
    }
    offsets
}

/// Copy the data columns into one column-major block and the index into an int64 array.
pub fn fill<'py>(
    py: Python<'py>,
    result: ReadResult,
    layout: &Layout,
) -> PyResult<(Bound<'py, PyAny>, Option<Bound<'py, PyAny>>, usize)> {
    let rows = result.num_rows();
    let column_bytes = rows
        .checked_mul(layout.item)
        .ok_or_else(|| InvalidInput::new_err("result buffer too large"))?;
    let total_block_bytes = column_bytes
        .checked_mul(layout.data.len())
        .ok_or_else(|| InvalidInput::new_err("result buffer too large"))?;
    let (block, block_ptr) = pool_buffer(py, total_block_bytes)?;
    let index = if layout.index.is_some() {
        let index_bytes = rows
            .checked_mul(8)
            .ok_or_else(|| InvalidInput::new_err("result buffer too large"))?;
        Some(pool_buffer(py, index_bytes)?)
    } else {
        None
    };
    let index_ptr = index.as_ref().map(|(_, p)| *p);
    let batches = result.batches;
    let item = layout.item;
    let offsets = batch_row_offsets(&batches);
    let mut tasks: Vec<(usize, usize, usize, usize)> =
        Vec::with_capacity(batches.len() * (layout.data.len() + usize::from(index_ptr.is_some())));
    for (j, &pos) in layout.data.iter().enumerate() {
        for (b, &off) in offsets.iter().enumerate() {
            if batches[b].num_rows() > 0 {
                tasks.push((b, pos, item, block_ptr + j * column_bytes + off * item));
            }
        }
    }
    if let Some(ptr) = index_ptr {
        for (b, &off) in offsets.iter().enumerate() {
            if batches[b].num_rows() > 0 {
                tasks.push((b, 0, 8, ptr + off * 8));
            }
        }
    }
    py.detach(|| {
        parallel_copy(&batches, &tasks);
        // Views of storage memory (if any) are released here, before Python sees anything.
        drop(batches);
    });
    Ok((block, index.map(|(b, _)| b), rows))
}

pub type ArrowPoolFill<'py> = (Bound<'py, PyAny>, Vec<(usize, usize)>);

/// Copy all fixed-width non-null columns into one combined pyarrow memory-pool buffer.
pub fn fill_arrow_pool<'py>(
    py: Python<'py>,
    result: ReadResult,
    layout: &ArrowPoolLayout,
) -> PyResult<ArrowPoolFill<'py>> {
    let (buffer, base_ptr) = pool_buffer(py, layout.total_bytes)?;
    let batches = result.batches;
    let offsets = batch_row_offsets(&batches);
    let mut tasks = Vec::with_capacity(batches.len() * layout.spans.len());
    for (col, &(col_off, _, width)) in layout.spans.iter().enumerate() {
        for (b, &row_off) in offsets.iter().enumerate() {
            if batches[b].num_rows() > 0 {
                tasks.push((b, col, width, base_ptr + col_off + row_off * width));
            }
        }
    }
    py.detach(|| {
        parallel_copy(&batches, &tasks);
        drop(batches);
    });
    let col_spans = layout
        .spans
        .iter()
        .map(|&(off, len, _)| (off, len))
        .collect();
    Ok((buffer, col_spans))
}

/// Replace an owned `PyObject*` slot in a 1-D NumPy object array (`np.empty(n, object)` holds
/// `NULL` or `Py_None` depending on NumPy/Python version; decref any non-null slot so Python 3.11
/// never leaks `None` references).
///
/// # Safety
/// The GIL must be held; `slot` must point to a valid slot of an owned NumPy object array; `obj`
/// must carry an owned reference transferred to `slot`.
#[inline]
unsafe fn write_object_slot(slot: *mut *mut ffi::PyObject, obj: *mut ffi::PyObject) {
    unsafe {
        let old = *slot;
        *slot = obj;
        if !old.is_null() {
            ffi::Py_DECREF(old);
        }
    }
}

/// Fill a preallocated 1-D NumPy `object` array directly from Arrow string or
/// `Dictionary(Int32, Utf8)` batches under the GIL.
///
/// Dictionary-encoded batches (and low-cardinality flat string columns) share one Python `str`
/// object per distinct value across all batches, matching `_normalization._shared_strings`.
fn fill_object_string_column<'py>(
    py: Python<'py>,
    batches: &[RecordBatch],
    col: usize,
    total_rows: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import(pyo3::intern!(py, "numpy"))?;
    let obj_type = py
        .import(pyo3::intern!(py, "builtins"))?
        .getattr(pyo3::intern!(py, "object"))?;
    let array = np.call_method1(pyo3::intern!(py, "empty"), (total_rows, obj_type))?;
    let buffer = PyUntypedBuffer::get(&array)?;
    if buffer.dimensions() != 1
        || buffer.item_size() != std::mem::size_of::<*mut ffi::PyObject>()
        || !buffer.is_c_contiguous()
    {
        return Err(InvalidInput::new_err(
            "expected contiguous 1-D NumPy object array",
        ));
    }
    let dst = buffer.buf_ptr() as *mut *mut ffi::PyObject;
    let none = py.None();
    let none_ptr = none.as_ptr();
    let mut out_row = 0usize;
    // Shared intern table across all batches for dictionary or low-cardinality columns;
    // decref'd on drop so refcounts match the NumPy array's exact ownership.
    struct InternGuard(HashMap<String, *mut ffi::PyObject>);
    impl Drop for InternGuard {
        fn drop(&mut self) {
            for (_, p) in self.0.drain() {
                // SAFETY: GIL is held for the entire function; every entry owns one reference.
                unsafe { ffi::Py_DECREF(p) };
            }
        }
    }
    let mut intern = InternGuard(HashMap::new());
    let get_or_intern = |intern: &mut InternGuard, s: &str| -> PyResult<*mut ffi::PyObject> {
        if let Some(&obj) = intern.0.get(s) {
            return Ok(obj);
        }
        // SAFETY: GIL held; returns a new reference or null on error.
        let obj = unsafe {
            ffi::PyUnicode_FromStringAndSize(s.as_ptr().cast(), s.len() as ffi::Py_ssize_t)
        };
        if obj.is_null() {
            return Err(PyErr::fetch(py));
        }
        intern.0.insert(s.to_string(), obj);
        Ok(obj)
    };

    // Cap flat-string interning so a low-cardinality head followed by a high-cardinality tail
    // cannot grow the intern map unboundedly under the GIL.
    const MAX_FLAT_INTERN: usize = 16_384;
    let write_flat_interned =
        |intern: &mut InternGuard, s: &str, slot: *mut *mut ffi::PyObject| -> PyResult<()> {
            if let Some(&obj) = intern.0.get(s) {
                // SAFETY: GIL held; `slot` is in bounds.
                unsafe {
                    ffi::Py_INCREF(obj);
                    write_object_slot(slot, obj);
                }
                return Ok(());
            }
            // SAFETY: GIL held; returns a new reference or null on error.
            let obj = unsafe {
                ffi::PyUnicode_FromStringAndSize(s.as_ptr().cast(), s.len() as ffi::Py_ssize_t)
            };
            if obj.is_null() {
                return Err(PyErr::fetch(py));
            }
            if intern.0.len() < MAX_FLAT_INTERN {
                intern.0.insert(s.to_string(), obj);
                unsafe {
                    ffi::Py_INCREF(obj);
                    write_object_slot(slot, obj);
                }
            } else {
                // Transfer the sole new reference directly to the NumPy array slot.
                unsafe { write_object_slot(slot, obj) };
            }
            Ok(())
        };

    // Check if flat string columns are low-cardinality on a sample across batches (matching
    // `_normalization._is_low_cardinality`).
    let mut flat_low_card: Option<bool> = None;

    for batch in batches {
        let arr = batch.column(col);
        let n = arr.len();
        match arr.data_type() {
            DataType::Dictionary(_, _) => {
                let dict = arr
                    .as_any()
                    .downcast_ref::<DictionaryArray<Int32Type>>()
                    .expect("Dictionary(Int32, Utf8) checked in layout");
                let dict_vals = dict.values().as_string::<i32>();
                let mut py_dict: Vec<*mut ffi::PyObject> = Vec::with_capacity(dict_vals.len());
                for i in 0..dict_vals.len() {
                    if dict_vals.is_valid(i) {
                        py_dict.push(get_or_intern(&mut intern, dict_vals.value(i))?);
                    } else {
                        py_dict.push(none_ptr);
                    }
                }
                let keys = dict.keys();
                let kvals = keys.values();
                if keys.null_count() == 0 {
                    for &k in kvals.iter() {
                        let obj = py_dict[k as usize];
                        // SAFETY: `out_row < total_rows`; GIL held; transfers one owned reference.
                        unsafe {
                            ffi::Py_INCREF(obj);
                            write_object_slot(dst.add(out_row), obj);
                        }
                        out_row += 1;
                    }
                } else {
                    for i in 0..n {
                        let obj = if keys.is_valid(i) {
                            py_dict[kvals[i] as usize]
                        } else {
                            none_ptr
                        };
                        unsafe {
                            ffi::Py_INCREF(obj);
                            write_object_slot(dst.add(out_row), obj);
                        }
                        out_row += 1;
                    }
                }
            }
            DataType::Utf8 => {
                let strs: &StringArray = arr.as_string::<i32>();
                let dedup = *flat_low_card
                    .get_or_insert_with(|| sample_low_cardinality(batches, col, total_rows));
                if dedup {
                    for i in 0..strs.len() {
                        let slot = unsafe { dst.add(out_row) };
                        if strs.is_valid(i) {
                            write_flat_interned(&mut intern, strs.value(i), slot)?;
                        } else {
                            unsafe {
                                ffi::Py_INCREF(none_ptr);
                                write_object_slot(slot, none_ptr);
                            }
                        }
                        out_row += 1;
                    }
                } else {
                    write_flat_strings(
                        py,
                        strs.len(),
                        strs.null_count(),
                        |i| strs.is_valid(i),
                        |i| strs.value(i),
                        dst,
                        &mut out_row,
                        none_ptr,
                    )?;
                }
            }
            DataType::LargeUtf8 => {
                let strs: &LargeStringArray = arr.as_string::<i64>();
                let dedup = *flat_low_card
                    .get_or_insert_with(|| sample_low_cardinality(batches, col, total_rows));
                if dedup {
                    for i in 0..strs.len() {
                        let slot = unsafe { dst.add(out_row) };
                        if strs.is_valid(i) {
                            write_flat_interned(&mut intern, strs.value(i), slot)?;
                        } else {
                            unsafe {
                                ffi::Py_INCREF(none_ptr);
                                write_object_slot(slot, none_ptr);
                            }
                        }
                        out_row += 1;
                    }
                } else {
                    write_flat_strings(
                        py,
                        strs.len(),
                        strs.null_count(),
                        |i| strs.is_valid(i),
                        |i| strs.value(i),
                        dst,
                        &mut out_row,
                        none_ptr,
                    )?;
                }
            }
            other => {
                return Err(InvalidInput::new_err(format!(
                    "unexpected string column type {other:?}"
                )));
            }
        }
    }
    drop(intern);
    drop(buffer);
    Ok(array)
}

fn sample_low_cardinality(batches: &[RecordBatch], col: usize, total_rows: usize) -> bool {
    let take = total_rows.min(10_000);
    if take == 0 {
        return false;
    }
    let limit = take / 4;
    let mut seen: HashSet<&str> = HashSet::with_capacity(64);
    let mut scanned = 0usize;
    for batch in batches {
        let arr = batch.column(col);
        let n = arr.len().min(take - scanned);
        match arr.data_type() {
            DataType::Utf8 => {
                let a = arr.as_string::<i32>();
                for i in 0..n {
                    if a.is_valid(i) {
                        seen.insert(a.value(i));
                        if seen.len() > limit {
                            return false;
                        }
                    }
                }
            }
            DataType::LargeUtf8 => {
                let a = arr.as_string::<i64>();
                for i in 0..n {
                    if a.is_valid(i) {
                        seen.insert(a.value(i));
                        if seen.len() > limit {
                            return false;
                        }
                    }
                }
            }
            DataType::Dictionary(_, _) => {
                let dict = arr
                    .as_any()
                    .downcast_ref::<DictionaryArray<Int32Type>>()
                    .expect("Dictionary(Int32, Utf8)");
                let vals = dict.values().as_string::<i32>();
                let keys = dict.keys();
                let kvals = keys.values();
                for i in 0..n {
                    if keys.is_valid(i) {
                        let k = kvals[i] as usize;
                        if vals.is_valid(k) {
                            seen.insert(vals.value(k));
                            if seen.len() > limit {
                                return false;
                            }
                        }
                    }
                }
            }
            _ => return false,
        }
        scanned += n;
        if scanned >= take {
            break;
        }
    }
    seen.len() <= limit
}

#[allow(clippy::too_many_arguments)]
fn write_flat_strings<'a>(
    py: Python<'_>,
    len: usize,
    null_count: usize,
    is_valid: impl Fn(usize) -> bool,
    value: impl Fn(usize) -> &'a str,
    dst: *mut *mut ffi::PyObject,
    out_row: &mut usize,
    none_ptr: *mut ffi::PyObject,
) -> PyResult<()> {
    if null_count == 0 {
        for i in 0..len {
            let s = value(i);
            // SAFETY: GIL held; `PyUnicode_FromStringAndSize` returns a new reference.
            let obj = unsafe {
                ffi::PyUnicode_FromStringAndSize(s.as_ptr().cast(), s.len() as ffi::Py_ssize_t)
            };
            if obj.is_null() {
                return Err(PyErr::fetch(py));
            }
            // SAFETY: `*out_row < total_rows`; GIL held; transfers new reference into slot.
            unsafe { write_object_slot(dst.add(*out_row), obj) };
            *out_row += 1;
        }
    } else {
        for i in 0..len {
            let obj = if is_valid(i) {
                let s = value(i);
                let o = unsafe {
                    ffi::PyUnicode_FromStringAndSize(s.as_ptr().cast(), s.len() as ffi::Py_ssize_t)
                };
                if o.is_null() {
                    return Err(PyErr::fetch(py));
                }
                o
            } else {
                unsafe { ffi::Py_INCREF(none_ptr) };
                none_ptr
            };
            unsafe { write_object_slot(dst.add(*out_row), obj) };
            *out_row += 1;
        }
    }
    Ok(())
}

/// Result of [`fill_mixed`]: per-column `(dtype_code_or_none, py_buffer_or_ndarray)`, optional
/// index buffer, and row count.
pub type MixedFill<'py> = (
    Vec<(Option<String>, Bound<'py, PyAny>)>,
    Option<Bound<'py, PyAny>>,
    usize,
);

/// Build per-column buffers/arrays for a mixed numeric + object-string DataFrame.
pub fn fill_mixed<'py>(
    py: Python<'py>,
    result: ReadResult,
    layout: &MixedLayout,
) -> PyResult<MixedFill<'py>> {
    let rows = result.num_rows();
    let batches = result.batches;
    let offsets = batch_row_offsets(&batches);

    // 1. Allocate pool buffers for all numeric columns and the index, and copy them in parallel.
    let mut num_bufs: Vec<(usize, &'static str, Bound<'py, PyAny>)> = Vec::new();
    let mut tasks: Vec<(usize, usize, usize, usize)> = Vec::new();
    for (idx, col) in layout.cols.iter().enumerate() {
        if let MixedColKind::Numeric { code, item } = col.kind {
            let nbytes = rows
                .checked_mul(item)
                .ok_or_else(|| InvalidInput::new_err("result buffer too large"))?;
            let (buf, ptr) = pool_buffer(py, nbytes)?;
            for (b, &row_off) in offsets.iter().enumerate() {
                if batches[b].num_rows() > 0 {
                    tasks.push((b, col.pos, item, ptr + row_off * item));
                }
            }
            num_bufs.push((idx, code, buf));
        }
    }
    let index = if layout.index.is_some() {
        let nbytes = rows
            .checked_mul(8)
            .ok_or_else(|| InvalidInput::new_err("result buffer too large"))?;
        let (buf, ptr) = pool_buffer(py, nbytes)?;
        for (b, &row_off) in offsets.iter().enumerate() {
            if batches[b].num_rows() > 0 {
                tasks.push((b, 0, 8, ptr + row_off * 8));
            }
        }
        Some(buf)
    } else {
        None
    };

    if !tasks.is_empty() {
        py.detach(|| parallel_copy(&batches, &tasks));
    }

    // 2. Convert string columns directly into 1-D NumPy object arrays under the GIL.
    let mut out: Vec<Option<(Option<String>, Bound<'py, PyAny>)>> =
        (0..layout.cols.len()).map(|_| None).collect();
    for (idx, code, buf) in num_bufs {
        out[idx] = Some((Some(code.to_string()), buf));
    }
    for (idx, col) in layout.cols.iter().enumerate() {
        if matches!(col.kind, MixedColKind::ObjectString) {
            let arr = fill_object_string_column(py, &batches, col.pos, rows)?;
            out[idx] = Some((None, arr));
        }
    }

    // Release storage views (if any) off-GIL before returning to Python.
    py.detach(|| drop(batches));

    let cols = out
        .into_iter()
        .map(|entry| entry.expect("every mixed column filled"))
        .collect();
    Ok((cols, index, rows))
}
