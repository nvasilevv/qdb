//! Low-level Python bindings (`qdb._qdb`). The public API lives in the `qdb` Python package.

mod convert;
mod credentials;
mod pandas_block;

use std::collections::HashMap;
use std::future::Future;
use std::sync::OnceLock;

use pyo3::create_exception;
use pyo3::exceptions::PyException;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use pyo3_arrow::{PyRecordBatch, PySchema, PyTable};
use qdb_core::storage::{OpenOptions, open_with};
use qdb_core::{
    Arctic, AsOf, Compression, Description, InputTable, Library, LibraryOptions, QdbError,
    ReadOptions, ReadResult, RowRange, Scan, SnapshotInfo, SnapshotOptions, UpdateOptions,
    VersionListing, VersionRecord, WriteOptions,
};
use tokio::runtime::Runtime;

create_exception!(
    _qdb,
    QdbException,
    PyException,
    "Base class for all QDB errors."
);
create_exception!(_qdb, LibraryNotFound, QdbException);
create_exception!(_qdb, LibraryExists, QdbException);
create_exception!(_qdb, SymbolNotFound, QdbException);
create_exception!(_qdb, VersionNotFound, QdbException);
create_exception!(_qdb, SnapshotNotFound, QdbException);
create_exception!(_qdb, SnapshotExists, QdbException);
create_exception!(_qdb, SchemaMismatch, QdbException);
create_exception!(_qdb, UnsortedIndex, QdbException);
create_exception!(_qdb, InvalidInput, QdbException);
create_exception!(_qdb, ConcurrentModification, QdbException);
create_exception!(_qdb, UnsupportedFormat, QdbException);
create_exception!(_qdb, CorruptData, QdbException);
create_exception!(_qdb, StorageException, QdbException);

fn to_py(err: QdbError) -> PyErr {
    let msg = err.to_string();
    match err {
        QdbError::LibraryNotFound(_) => LibraryNotFound::new_err(msg),
        QdbError::LibraryExists(_) => LibraryExists::new_err(msg),
        QdbError::SymbolNotFound(_) => SymbolNotFound::new_err(msg),
        QdbError::VersionNotFound { .. } => VersionNotFound::new_err(msg),
        QdbError::SnapshotNotFound(_) => SnapshotNotFound::new_err(msg),
        QdbError::SnapshotExists(_) => SnapshotExists::new_err(msg),
        QdbError::SchemaMismatch(_) => SchemaMismatch::new_err(msg),
        QdbError::UnsortedIndex(_) => UnsortedIndex::new_err(msg),
        QdbError::InvalidInput(_) | QdbError::Arrow(_) => InvalidInput::new_err(msg),
        QdbError::ConcurrentModification(_) => ConcurrentModification::new_err(msg),
        QdbError::UnsupportedFormat(_) => UnsupportedFormat::new_err(msg),
        QdbError::Corrupt { .. } => CorruptData::new_err(msg),
        QdbError::Storage(_) => StorageException::new_err(msg),
    }
}

fn runtime() -> &'static Runtime {
    static RUNTIME: OnceLock<Runtime> = OnceLock::new();
    RUNTIME.get_or_init(|| {
        tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .thread_name("qdb-io")
            .build()
            .expect("failed to start the QDB runtime")
    })
}

/// Run engine work without holding the GIL.
fn run<T, F>(py: Python<'_>, fut: F) -> PyResult<T>
where
    F: Future<Output = qdb_core::Result<T>> + Send,
    T: Send,
{
    py.detach(|| runtime().block_on(fut)).map_err(to_py)
}

fn parse_compression(name: &str) -> PyResult<Compression> {
    match name.to_ascii_lowercase().as_str() {
        "lz4" => Ok(Compression::Lz4),
        "zstd" => Ok(Compression::Zstd),
        "none" => Ok(Compression::None),
        other => Err(InvalidInput::new_err(format!(
            "unknown compression '{other}' (expected lz4, zstd or none)"
        ))),
    }
}

fn compression_name(c: Compression) -> &'static str {
    match c {
        Compression::Lz4 => "lz4",
        Compression::Zstd => "zstd",
        Compression::None => "none",
    }
}

fn as_of(
    version: Option<u64>,
    snapshot: Option<String>,
    timestamp_ns: Option<i64>,
) -> PyResult<AsOf> {
    match (version, snapshot, timestamp_ns) {
        (None, None, None) => Ok(AsOf::Latest),
        (Some(v), None, None) => Ok(AsOf::Version(v)),
        (None, Some(s), None) => Ok(AsOf::Snapshot(s)),
        (None, None, Some(t)) => Ok(AsOf::Timestamp(t)),
        _ => Err(InvalidInput::new_err(
            "pass at most one of version, snapshot, timestamp_ns",
        )),
    }
}

/// Engine read options from the Python keyword arguments (at most one row selection).
fn read_options(
    as_of: AsOf,
    columns: Option<Vec<String>>,
    date_range: Option<(i64, i64)>,
    row_range: Option<(Option<i64>, Option<i64>)>,
    head: Option<i64>,
    tail: Option<i64>,
    allow_views: bool,
) -> PyResult<ReadOptions> {
    let row_range = match (row_range, head, tail) {
        (None, None, None) => None,
        (Some((start, end)), None, None) => Some(RowRange::Range { start, end }),
        (None, Some(n), None) => Some(RowRange::Head(n)),
        (None, None, Some(n)) => Some(RowRange::Tail(n)),
        _ => {
            return Err(InvalidInput::new_err(
                "pass at most one of row_range, head, tail",
            ));
        }
    };
    Ok(ReadOptions {
        as_of,
        columns,
        date_range,
        row_range,
        allow_views,
    })
}

fn input(table: PyTable) -> InputTable {
    let (batches, schema) = table.into_inner();
    InputTable::new(schema, batches)
}

/// `(symbol, version, created_ns, snapshots)` as returned by `Library.list_versions`.
type VersionTuple = (String, u64, i64, Vec<String>);

/// One version of a symbol.
#[pyclass(module = "qdb._qdb", frozen, name = "VersionInfo")]
struct PyVersionInfo {
    inner: VersionRecord,
}

#[pymethods]
impl PyVersionInfo {
    #[getter]
    fn symbol(&self) -> &str {
        &self.inner.symbol
    }
    #[getter]
    fn version(&self) -> u64 {
        self.inner.version
    }
    #[getter]
    fn created_ns(&self) -> i64 {
        self.inner.created_ns
    }
    #[getter]
    fn num_rows(&self) -> u64 {
        self.inner.num_rows
    }
    #[getter]
    fn index_column(&self) -> Option<&str> {
        self.inner.index_column.as_deref()
    }
    #[getter]
    fn metadata<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyBytes>> {
        self.inner.metadata.as_deref().map(|m| PyBytes::new(py, m))
    }
    #[getter]
    fn normalization(&self) -> Option<&str> {
        self.inner.normalization.as_deref()
    }
    fn __repr__(&self) -> String {
        format!(
            "VersionInfo(symbol={:?}, version={}, num_rows={})",
            self.inner.symbol, self.inner.version, self.inner.num_rows
        )
    }
}

impl From<VersionRecord> for PyVersionInfo {
    fn from(inner: VersionRecord) -> Self {
        Self { inner }
    }
}

#[pyclass(module = "qdb._qdb", frozen, name = "Description")]
struct PyDescription {
    inner: Description,
}

#[pymethods]
impl PyDescription {
    #[getter]
    fn version(&self) -> PyVersionInfo {
        self.inner.version.clone().into()
    }
    #[getter]
    fn schema(&self) -> PySchema {
        PySchema::new(self.inner.schema.clone())
    }
    #[getter]
    fn num_rows(&self) -> u64 {
        self.inner.num_rows
    }
    #[getter]
    fn num_row_slices(&self) -> usize {
        self.inner.num_row_slices
    }
    #[getter]
    fn num_column_groups(&self) -> usize {
        self.inner.num_column_groups
    }
    #[getter]
    fn index_start_ns(&self) -> Option<i64> {
        self.inner.index_start
    }
    #[getter]
    fn index_end_ns(&self) -> Option<i64> {
        self.inner.index_end
    }
}

#[pyclass(module = "qdb._qdb", frozen, name = "SnapshotInfo")]
struct PySnapshotInfo {
    inner: SnapshotInfo,
}

#[pymethods]
impl PySnapshotInfo {
    #[getter]
    fn name(&self) -> &str {
        &self.inner.name
    }
    #[getter]
    fn created_ns(&self) -> i64 {
        self.inner.created_ns
    }
    #[getter]
    fn metadata<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyBytes>> {
        self.inner.metadata.as_deref().map(|m| PyBytes::new(py, m))
    }
    #[getter]
    fn symbols(&self) -> Vec<(String, u64)> {
        self.inner.symbols.clone()
    }
}

/// Mixed-column pandas fast path payload: per-column `(dtype_code_or_none, buffer_or_ndarray)`
/// plus optional int64 timestamp index buffer.
type MixedPayload = (Vec<(Option<String>, Py<PyAny>)>, Option<Py<PyAny>>);
/// Pool-backed Arrow table payload: `(buffer, schema, col_spans, rows)`.
type ArrowPoolPayload = (Py<PyAny>, PySchema, Vec<(usize, usize)>, usize);

/// Result of a read: an Arrow table plus the version it came from.
#[pyclass(module = "qdb._qdb", name = "ReadResult")]
struct PyReadResult {
    table: Option<PyTable>,
    #[pyo3(get)]
    version: Py<PyVersionInfo>,
    #[pyo3(get)]
    first_row: u64,
    /// Pandas fast path: data columns as one column-major block (see `pandas_block.rs`).
    block: Option<(Py<PyAny>, Option<Py<PyAny>>)>,
    /// Pandas mixed-column fast path (numeric pool buffers + object-string NumPy arrays).
    mixed: Option<MixedPayload>,
    /// Pool-backed single-chunk Arrow table (for `pyarrow` / `polars` reads from LMDB).
    arrow_pool: Option<ArrowPoolPayload>,
    #[pyo3(get)]
    block_dtype: Option<String>,
    #[pyo3(get)]
    block_columns: Vec<String>,
    #[pyo3(get)]
    block_column_index_name: Option<String>,
    #[pyo3(get)]
    block_index_name: Option<String>,
    #[pyo3(get)]
    block_rows: usize,
    #[pyo3(get)]
    index_unit: Option<String>,
    #[pyo3(get)]
    index_tz: Option<String>,
    /// Index dtype for non-datetime indexes in the mixed/groupby fast path (`"object"` for a
    /// prebuilt NumPy object array, or a NumPy scalar dtype code like `"i8"` for a raw buffer).
    #[pyo3(get)]
    index_dtype: Option<String>,
}

#[pymethods]
impl PyReadResult {
    /// Take the Arrow table (an object implementing `__arrow_c_stream__`). Can be called once.
    fn take_table(&mut self) -> PyResult<PyTable> {
        self.table
            .take()
            .ok_or_else(|| InvalidInput::new_err("no Arrow table (already taken or a block)"))
    }

    /// Whether the result came back as a uniform numeric pandas block.
    #[getter]
    fn has_block(&self) -> bool {
        self.block.is_some()
    }

    /// Whether the result came back as mixed numeric + object-string pandas columns.
    #[getter]
    fn has_mixed(&self) -> bool {
        self.mixed.is_some()
    }

    /// Whether the result came back as a pool-backed single-chunk Arrow buffer.
    #[getter]
    fn has_arrow_pool(&self) -> bool {
        self.arrow_pool.is_some()
    }

    /// Take `(data, index)`: `data` holds `len(block_columns)` columns of `block_rows` values
    /// of `block_dtype`, column after column; `index` holds int64 timestamps (or None).
    fn take_block(&mut self, py: Python<'_>) -> PyResult<(Py<PyAny>, Option<Py<PyAny>>)> {
        let _ = py;
        self.block
            .take()
            .ok_or_else(|| InvalidInput::new_err("no block (already taken or a table)"))
    }

    /// Take `(columns, index)` for the mixed-column pandas fast path.
    fn take_mixed(&mut self, py: Python<'_>) -> PyResult<MixedPayload> {
        let _ = py;
        self.mixed
            .take()
            .ok_or_else(|| InvalidInput::new_err("no mixed block (already taken or a table)"))
    }

    /// Take `(buffer, schema, col_spans, rows)` for the pool-backed Arrow fast path.
    fn take_arrow_pool(&mut self, py: Python<'_>) -> PyResult<ArrowPoolPayload> {
        let _ = py;
        self.arrow_pool
            .take()
            .ok_or_else(|| InvalidInput::new_err("no arrow pool (already taken or a table)"))
    }
}

/// Cast any dictionary-preserved columns in `result.batches` back to `result.schema` (and
/// reconcile schema metadata) before exposing them as a general Arrow table.
fn normalize_dict_batches(result: &mut ReadResult) -> qdb_core::Result<()> {
    let schema = result.schema.clone();
    for batch in &mut result.batches {
        if batch.schema() == schema {
            continue;
        }
        if batch.schema().fields() == schema.fields() {
            *batch = arrow_array::RecordBatch::try_new_with_options(
                schema.clone(),
                batch.columns().to_vec(),
                &arrow_array::RecordBatchOptions::new().with_row_count(Some(batch.num_rows())),
            )?;
            continue;
        }
        let mut cols = Vec::with_capacity(batch.num_columns());
        for (i, field) in schema.fields().iter().enumerate() {
            let col = batch.column(i);
            if col.data_type() == field.data_type() {
                cols.push(col.clone());
            } else {
                cols.push(arrow_cast::cast(col, field.data_type())?);
            }
        }
        *batch = arrow_array::RecordBatch::try_new_with_options(
            schema.clone(),
            cols,
            &arrow_array::RecordBatchOptions::new().with_row_count(Some(batch.num_rows())),
        )?;
    }
    Ok(())
}

/// Convert a read result for Python: a pandas block or mixed-column block when `pandas_block`
/// is set and the layout allows it, a pool-backed Arrow buffer for LMDB Arrow/Polars reads, or
/// otherwise an owned Arrow table.
fn read_result(
    py: Python<'_>,
    result: ReadResult,
    pandas_block: bool,
    object_strings: bool,
    groupby_index: Option<&str>,
) -> PyResult<PyReadResult> {
    let version = Py::new(py, PyVersionInfo::from(result.version.clone()))?;
    let first_row = result.first_row;
    if pandas_block {
        if let Some(layout) = pandas_block::layout(&result) {
            let (data, index, rows) = pandas_block::fill(py, result, &layout)?;
            return Ok(PyReadResult {
                table: None,
                version,
                first_row,
                block: Some((data.unbind(), index.map(Bound::unbind))),
                mixed: None,
                arrow_pool: None,
                block_dtype: Some(layout.code.to_string()),
                block_columns: layout.labels,
                block_column_index_name: layout.column_index_name,
                block_index_name: layout.index_label,
                block_rows: rows,
                index_unit: layout.index.as_ref().map(|(u, _)| u.to_string()),
                index_tz: layout.index.and_then(|(_, tz)| tz),
                index_dtype: None,
            });
        }
        if let Some(layout) = pandas_block::layout_mixed(&result, object_strings) {
            let (cols, index, rows) = pandas_block::fill_mixed(py, result, &layout)?;
            let cols = cols.into_iter().map(|(d, o)| (d, o.unbind())).collect();
            return Ok(PyReadResult {
                table: None,
                version,
                first_row,
                block: None,
                mixed: Some((cols, index.map(Bound::unbind))),
                arrow_pool: None,
                block_dtype: None,
                block_columns: layout.labels,
                block_column_index_name: layout.column_index_name,
                block_index_name: layout.index_label,
                block_rows: rows,
                index_unit: layout.index.as_ref().map(|(u, _)| u.to_string()),
                index_tz: layout.index.and_then(|(_, tz)| tz),
                index_dtype: None,
            });
        }
    } else if let Some(idx_col) = groupby_index
        && let Some(layout) = pandas_block::layout_groupby(&result, idx_col, object_strings)
    {
        let (cols, index, rows) = pandas_block::fill_groupby(py, result, &layout)?;
        let cols = cols.into_iter().map(|(d, o)| (d, o.unbind())).collect();
        let (index_unit, index_tz, index_dtype) = match layout.index_kind {
            pandas_block::GroupByIndexKind::ObjectString => {
                (None, None, Some("object".to_string()))
            }
            pandas_block::GroupByIndexKind::Numeric { code, .. } => {
                (None, None, Some(code.to_string()))
            }
            pandas_block::GroupByIndexKind::Timestamp { unit, tz } => {
                (Some(unit.to_string()), tz, None)
            }
        };
        return Ok(PyReadResult {
            table: None,
            version,
            first_row,
            block: None,
            mixed: Some((cols, index.map(Bound::unbind))),
            arrow_pool: None,
            block_dtype: None,
            block_columns: layout.labels,
            block_column_index_name: None,
            block_index_name: layout.index_label,
            block_rows: rows,
            index_unit,
            index_tz,
            index_dtype,
        });
    } else if groupby_index.is_none()
        && let Some(layout) = pandas_block::layout_arrow_pool(&result)
    {
        let schema = PySchema::new(result.schema.clone());
        let rows = layout.rows;
        let (buf, spans) = pandas_block::fill_arrow_pool(py, result, &layout)?;
        return Ok(PyReadResult {
            table: None,
            version,
            first_row,
            block: None,
            mixed: None,
            arrow_pool: Some((buf.unbind(), schema, spans, rows)),
            block_dtype: None,
            block_columns: Vec::new(),
            block_column_index_name: None,
            block_index_name: None,
            block_rows: 0,
            index_unit: None,
            index_tz: None,
            index_dtype: None,
        });
    }
    let result = py
        .detach(|| {
            let mut owned = result.into_owned()?;
            if object_strings {
                normalize_dict_batches(&mut owned)?;
            }
            Ok::<_, QdbError>(owned)
        })
        .map_err(to_py)?;
    Ok(PyReadResult {
        table: Some(PyTable::try_new(result.batches, result.schema)?),
        version,
        first_row,
        block: None,
        mixed: None,
        arrow_pool: None,
        block_dtype: None,
        block_columns: Vec::new(),
        block_column_index_name: None,
        block_index_name: None,
        block_rows: 0,
        index_unit: None,
        index_tz: None,
        index_dtype: None,
    })
}

/// Result of a query: the data (as a read result) and the column that indexes it.
#[pyclass(module = "qdb._qdb", name = "QueryResult")]
struct PyQueryResult {
    #[pyo3(get)]
    data: Py<PyReadResult>,
    #[pyo3(get)]
    index: Option<String>,
    #[pyo3(get)]
    preserves_schema: bool,
    /// Stored position of the first row when only positional clauses selected the rows.
    #[pyo3(get)]
    first_row: Option<u64>,
}

/// A streaming read: `next_batch()` returns one Arrow record batch per row slice.
#[pyclass(module = "qdb._qdb", name = "Scan")]
struct PyScan {
    inner: Scan,
}

#[pymethods]
impl PyScan {
    #[getter]
    fn version(&self) -> PyVersionInfo {
        self.inner.version().clone().into()
    }

    #[getter]
    fn schema(&self) -> PySchema {
        PySchema::new(self.inner.schema().clone())
    }

    /// The next record batch, or None when the scan is exhausted.
    fn next_batch(&mut self, py: Python<'_>) -> PyResult<Option<PyRecordBatch>> {
        let scan = &mut self.inner;
        Ok(run(py, scan.next_batch())?.map(PyRecordBatch::new))
    }
}

#[pyclass(module = "qdb._qdb", frozen, name = "Arctic")]
struct PyArctic {
    inner: Arctic,
    uri: String,
}

#[pymethods]
impl PyArctic {
    /// `credentials`: for `s3://`, a callable returning
    /// `(access_key, secret_key, session_token, expiry)`; see `credentials.rs`.
    #[new]
    #[pyo3(signature = (uri, credentials=None))]
    fn new(uri: &str, credentials: Option<Py<PyAny>>) -> PyResult<Self> {
        let options = OpenOptions {
            s3_credentials: credentials.map(credentials::source),
        };
        let storage = open_with(uri, options).map_err(|e| to_py(e.into()))?;
        Ok(Self {
            inner: Arctic::with_storage(storage),
            uri: uri.to_string(),
        })
    }

    #[getter]
    fn uri(&self) -> &str {
        &self.uri
    }

    #[pyo3(signature = (name, rows_per_segment=None, columns_per_segment=None, compression=None))]
    fn create_library(
        &self,
        py: Python<'_>,
        name: String,
        rows_per_segment: Option<usize>,
        columns_per_segment: Option<usize>,
        compression: Option<&str>,
    ) -> PyResult<PyLibrary> {
        let options = library_options(rows_per_segment, columns_per_segment, compression)?;
        let arctic = self.inner.clone();
        let inner = run(
            py,
            async move { arctic.create_library(&name, options).await },
        )?;
        Ok(PyLibrary { inner })
    }

    #[pyo3(signature = (name, rows_per_segment=None, columns_per_segment=None, compression=None))]
    fn get_or_create_library(
        &self,
        py: Python<'_>,
        name: String,
        rows_per_segment: Option<usize>,
        columns_per_segment: Option<usize>,
        compression: Option<&str>,
    ) -> PyResult<PyLibrary> {
        let options = library_options(rows_per_segment, columns_per_segment, compression)?;
        let arctic = self.inner.clone();
        let inner = run(py, async move {
            arctic.get_or_create_library(&name, options).await
        })?;
        Ok(PyLibrary { inner })
    }

    fn get_library(&self, py: Python<'_>, name: String) -> PyResult<PyLibrary> {
        let arctic = self.inner.clone();
        let inner = run(py, async move { arctic.get_library(&name).await })?;
        Ok(PyLibrary { inner })
    }

    fn has_library(&self, py: Python<'_>, name: String) -> PyResult<bool> {
        let arctic = self.inner.clone();
        run(py, async move { arctic.has_library(&name).await })
    }

    fn list_libraries(&self, py: Python<'_>) -> PyResult<Vec<String>> {
        let arctic = self.inner.clone();
        run(py, async move { arctic.list_libraries().await })
    }

    fn delete_library(&self, py: Python<'_>, name: String) -> PyResult<()> {
        let arctic = self.inner.clone();
        run(py, async move { arctic.delete_library(&name).await })
    }
}

fn library_options(
    rows_per_segment: Option<usize>,
    columns_per_segment: Option<usize>,
    compression: Option<&str>,
) -> PyResult<LibraryOptions> {
    let defaults = LibraryOptions::default();
    Ok(LibraryOptions {
        rows_per_segment: rows_per_segment.unwrap_or(defaults.rows_per_segment),
        columns_per_segment: columns_per_segment.unwrap_or(defaults.columns_per_segment),
        compression: compression
            .map(parse_compression)
            .transpose()?
            .unwrap_or(defaults.compression),
    })
}

#[pyclass(module = "qdb._qdb", frozen, name = "Library")]
struct PyLibrary {
    inner: Library,
}

#[pymethods]
impl PyLibrary {
    #[getter]
    fn name(&self) -> &str {
        self.inner.name()
    }
    #[getter]
    fn rows_per_segment(&self) -> usize {
        self.inner.options().rows_per_segment
    }
    #[getter]
    fn columns_per_segment(&self) -> usize {
        self.inner.options().columns_per_segment
    }
    #[getter]
    fn compression(&self) -> &'static str {
        compression_name(self.inner.options().compression)
    }

    #[pyo3(signature = (symbol, data, index_column=None, metadata=None, normalization=None, prune_previous_versions=false))]
    #[allow(clippy::too_many_arguments)]
    fn write(
        &self,
        py: Python<'_>,
        symbol: String,
        data: PyTable,
        index_column: Option<String>,
        metadata: Option<Vec<u8>>,
        normalization: Option<String>,
        prune_previous_versions: bool,
    ) -> PyResult<PyVersionInfo> {
        let lib = self.inner.clone();
        let options = WriteOptions {
            index_column,
            metadata,
            normalization,
            prune_previous_versions,
        };
        let data = input(data);
        run(py, async move { lib.write(&symbol, data, options).await }).map(Into::into)
    }

    #[pyo3(signature = (symbol, data, index_column=None, metadata=None, normalization=None, prune_previous_versions=false))]
    #[allow(clippy::too_many_arguments)]
    fn append(
        &self,
        py: Python<'_>,
        symbol: String,
        data: PyTable,
        index_column: Option<String>,
        metadata: Option<Vec<u8>>,
        normalization: Option<String>,
        prune_previous_versions: bool,
    ) -> PyResult<PyVersionInfo> {
        let lib = self.inner.clone();
        let options = WriteOptions {
            index_column,
            metadata,
            normalization,
            prune_previous_versions,
        };
        let data = input(data);
        run(py, async move { lib.append(&symbol, data, options).await }).map(Into::into)
    }

    #[pyo3(signature = (symbol, data, date_range=None, upsert=false, index_column=None, metadata=None, normalization=None, prune_previous_versions=false))]
    #[allow(clippy::too_many_arguments)]
    fn update(
        &self,
        py: Python<'_>,
        symbol: String,
        data: PyTable,
        date_range: Option<(i64, i64)>,
        upsert: bool,
        index_column: Option<String>,
        metadata: Option<Vec<u8>>,
        normalization: Option<String>,
        prune_previous_versions: bool,
    ) -> PyResult<PyVersionInfo> {
        let lib = self.inner.clone();
        let options = UpdateOptions {
            date_range,
            upsert,
            index_column,
            metadata,
            normalization,
            prune_previous_versions,
        };
        let data = input(data);
        run(py, async move { lib.update(&symbol, data, options).await }).map(Into::into)
    }

    #[pyo3(signature = (symbol, version=None, snapshot=None, timestamp_ns=None, columns=None, date_range=None, row_range=None, head=None, tail=None, pandas_block=false, object_strings=false))]
    #[allow(clippy::too_many_arguments)]
    fn read(
        &self,
        py: Python<'_>,
        symbol: String,
        version: Option<u64>,
        snapshot: Option<String>,
        timestamp_ns: Option<i64>,
        columns: Option<Vec<String>>,
        date_range: Option<(i64, i64)>,
        row_range: Option<(Option<i64>, Option<i64>)>,
        head: Option<i64>,
        tail: Option<i64>,
        pandas_block: bool,
        object_strings: bool,
    ) -> PyResult<PyReadResult> {
        let options = read_options(
            as_of(version, snapshot, timestamp_ns)?,
            columns,
            date_range,
            row_range,
            head,
            tail,
            // Views of storage memory never reach Python: the block, mixed, and arrow-pool
            // paths copy out of them in parallel into pyarrow pool buffers, and the fallback
            // table path calls `into_owned` first.
            true,
        )?;
        let lib = self.inner.clone();
        let preserve_dicts = pandas_block && object_strings;
        if lib.is_pinned_storage() || !lib.is_remote_storage() {
            // Fast path for non-null fixed-width QDB4 reads on LMDB: decode straight from the mmap
            // into one pyarrow pool buffer with zero intermediate column allocations or page faults.
            // Other local stores (`mem://`, `file://`) take the general read below.
            let lib_direct = lib.clone();
            let sym_direct = symbol.clone();
            let opts_direct = options.clone();
            if let Some(direct) = run(py, async move {
                lib_direct
                    .try_prepare_direct_read(&sym_direct, &opts_direct, |v, s| {
                        if pandas_block {
                            pandas_block::supports_direct_pandas_schema(v, s)
                        } else {
                            pandas_block::supports_direct_arrow_schema(s)
                        }
                    })
                    .await
            })? {
                let version = Py::new(py, PyVersionInfo::from(direct.version().clone()))?;
                let first_row = direct.first_row();
                if pandas_block && let Some(layout) = pandas_block::layout_direct(&direct) {
                    let (data, index, rows) = pandas_block::fill_direct(py, direct, &layout)?;
                    let (index_unit, index_tz) = match layout.index {
                        Some((u, tz)) => (Some(u.to_string()), tz),
                        None => (None, None),
                    };
                    return Ok(PyReadResult {
                        table: None,
                        version,
                        first_row,
                        block: Some((data.unbind(), index.map(Bound::unbind))),
                        mixed: None,
                        arrow_pool: None,
                        block_dtype: Some(layout.code.to_string()),
                        block_columns: layout.labels,
                        block_column_index_name: layout.column_index_name,
                        block_index_name: layout.index_label,
                        block_rows: rows,
                        index_unit,
                        index_tz,
                        index_dtype: None,
                    });
                }
                if !pandas_block
                    && let Some(layout) = pandas_block::layout_arrow_pool_direct(&direct)
                {
                    let schema = PySchema::new(direct.schema().clone());
                    let rows = layout.rows;
                    let (buf, spans) = pandas_block::fill_arrow_pool_direct(py, direct, &layout)?;
                    return Ok(PyReadResult {
                        table: None,
                        version,
                        first_row,
                        block: None,
                        mixed: None,
                        arrow_pool: Some((buf.unbind(), schema, spans, rows)),
                        block_dtype: None,
                        block_columns: Vec::new(),
                        block_column_index_name: None,
                        block_index_name: None,
                        block_rows: 0,
                        index_unit: None,
                        index_tz: None,
                        index_dtype: None,
                    });
                }
                // Drop pinned LMDB transaction off-GIL before falling back.
                py.detach(|| drop(direct));
            }
            let result = run(py, async move {
                if preserve_dicts {
                    lib.read_preserving_string_dicts(&symbol, options).await
                } else {
                    lib.read(&symbol, options).await
                }
            })?;
            return read_result(py, result, pandas_block, object_strings, None);
        }

        // Remote stores (S3, R2, GCS, Azure): plan once, attempting pipelined direct decode into a
        // pyarrow pool buffer when eligible, and reusing the plan (and any already-fetched segment
        // bytes) on fallback.
        let lib_stream = lib.clone();
        let sym_stream = symbol.clone();
        let opts_stream = options.clone();
        let prepared = match run(py, async move {
            lib_stream
                .prepare_streaming_direct_read(&sym_stream, &opts_stream, |v, s| {
                    if pandas_block {
                        pandas_block::supports_direct_pandas_schema(v, s)
                    } else {
                        pandas_block::supports_direct_arrow_schema(s)
                    }
                })
                .await
        })? {
            qdb_core::DirectPlanOrFallback::Direct(plan) => {
                let version = Py::new(py, PyVersionInfo::from(plan.version().clone()))?;
                let first_row = plan.first_row();
                if pandas_block && let Some(layout) = pandas_block::layout_direct_streaming(&plan) {
                    match pandas_block::fill_direct_streaming(py, plan, &layout, runtime())? {
                        Ok((data, index, rows)) => {
                            let (index_unit, index_tz) = match layout.index {
                                Some((u, tz)) => (Some(u.to_string()), tz),
                                None => (None, None),
                            };
                            return Ok(PyReadResult {
                                table: None,
                                version,
                                first_row,
                                block: Some((data.unbind(), index.map(Bound::unbind))),
                                mixed: None,
                                arrow_pool: None,
                                block_dtype: Some(layout.code.to_string()),
                                block_columns: layout.labels,
                                block_column_index_name: layout.column_index_name,
                                block_index_name: layout.index_label,
                                block_rows: rows,
                                index_unit,
                                index_tz,
                                index_dtype: None,
                            });
                        }
                        Err(fallback) => fallback,
                    }
                } else if !pandas_block
                    && let Some(layout) = pandas_block::layout_arrow_pool_streaming(&plan)
                {
                    let schema = PySchema::new(plan.schema().clone());
                    let rows = layout.rows;
                    match pandas_block::fill_arrow_pool_streaming(py, plan, &layout, runtime())? {
                        Ok((buf, spans)) => {
                            return Ok(PyReadResult {
                                table: None,
                                version,
                                first_row,
                                block: None,
                                mixed: None,
                                arrow_pool: Some((buf.unbind(), schema, spans, rows)),
                                block_dtype: None,
                                block_columns: Vec::new(),
                                block_column_index_name: None,
                                block_index_name: None,
                                block_rows: 0,
                                index_unit: None,
                                index_tz: None,
                                index_dtype: None,
                            });
                        }
                        Err(fallback) => fallback,
                    }
                } else {
                    plan.into_fallback()
                }
            }
            qdb_core::DirectPlanOrFallback::Fallback(fallback) => fallback,
        };
        let allow_views = options.allow_views;
        let result = run(py, async move {
            lib.read_prepared(prepared, allow_views, preserve_dicts)
                .await
        })?;
        read_result(py, result, pandas_block, object_strings, None)
    }

    /// Run a query plan (JSON from `qdb.QueryBuilder`) against one version of `symbol`.
    #[pyo3(signature = (symbol, plan, columns=None, version=None, snapshot=None, timestamp_ns=None, pandas_block=false, object_strings=false))]
    #[allow(clippy::too_many_arguments)]
    fn query(
        &self,
        py: Python<'_>,
        symbol: String,
        plan: String,
        columns: Option<Vec<String>>,
        version: Option<u64>,
        snapshot: Option<String>,
        timestamp_ns: Option<i64>,
        pandas_block: bool,
        object_strings: bool,
    ) -> PyResult<PyQueryResult> {
        let as_of = as_of(version, snapshot, timestamp_ns)?;
        let plan: serde_json::Value = serde_json::from_str(&plan)
            .map_err(|e| InvalidInput::new_err(format!("query plan is not valid JSON: {e}")))?;
        let lib = self.inner.clone();
        let preserve_dicts = pandas_block && object_strings;
        let result = run(py, async move {
            lib.query_with_options(
                &symbol,
                &as_of,
                &plan,
                columns.as_deref(),
                true,
                preserve_dicts,
            )
            .await
        })?;
        // The pandas block applies while the result is still data columns over the stored
        // index: rows selected without new columns (labelled like a read, from `first_row`),
        // or apply/resample over a timeseries index. Group-by results take the groupby fast path
        // when targeting pandas.
        let block = pandas_block
            && (result.preserves_schema
                || (result.index.is_some() && result.index == result.version.index_column));
        let groupby_index = if pandas_block && !block {
            result.index.clone()
        } else {
            None
        };
        let data = ReadResult {
            version: result.version,
            schema: result.schema,
            batches: result.batches,
            first_row: result.first_row.unwrap_or(0),
            view_ranges: result.view_ranges,
        };
        Ok(PyQueryResult {
            data: Py::new(
                py,
                read_result(py, data, block, object_strings, groupby_index.as_deref())?,
            )?,
            index: result.index,
            preserves_schema: result.preserves_schema,
            first_row: result.first_row,
        })
    }

    /// Start a streaming read; takes the same options as `read`.
    #[pyo3(signature = (symbol, version=None, snapshot=None, timestamp_ns=None, columns=None, date_range=None, row_range=None, head=None, tail=None))]
    #[allow(clippy::too_many_arguments)]
    fn scan(
        &self,
        py: Python<'_>,
        symbol: String,
        version: Option<u64>,
        snapshot: Option<String>,
        timestamp_ns: Option<i64>,
        columns: Option<Vec<String>>,
        date_range: Option<(i64, i64)>,
        row_range: Option<(Option<i64>, Option<i64>)>,
        head: Option<i64>,
        tail: Option<i64>,
    ) -> PyResult<PyScan> {
        let options = read_options(
            as_of(version, snapshot, timestamp_ns)?,
            columns,
            date_range,
            row_range,
            head,
            tail,
            false,
        )?;
        let lib = self.inner.clone();
        let inner = run(py, async move { lib.scan(&symbol, options).await })?;
        Ok(PyScan { inner })
    }

    #[pyo3(signature = (symbol, version=None, snapshot=None, timestamp_ns=None))]
    fn read_metadata(
        &self,
        py: Python<'_>,
        symbol: String,
        version: Option<u64>,
        snapshot: Option<String>,
        timestamp_ns: Option<i64>,
    ) -> PyResult<PyVersionInfo> {
        let as_of = as_of(version, snapshot, timestamp_ns)?;
        let lib = self.inner.clone();
        run(py, async move { lib.read_metadata(&symbol, &as_of).await }).map(Into::into)
    }

    #[pyo3(signature = (symbol, metadata=None))]
    fn write_metadata(
        &self,
        py: Python<'_>,
        symbol: String,
        metadata: Option<Vec<u8>>,
    ) -> PyResult<PyVersionInfo> {
        let lib = self.inner.clone();
        run(
            py,
            async move { lib.write_metadata(&symbol, metadata).await },
        )
        .map(Into::into)
    }

    #[pyo3(signature = (symbol, version=None, snapshot=None, timestamp_ns=None))]
    fn get_description(
        &self,
        py: Python<'_>,
        symbol: String,
        version: Option<u64>,
        snapshot: Option<String>,
        timestamp_ns: Option<i64>,
    ) -> PyResult<PyDescription> {
        let as_of = as_of(version, snapshot, timestamp_ns)?;
        let lib = self.inner.clone();
        let inner = run(
            py,
            async move { lib.get_description(&symbol, &as_of).await },
        )?;
        Ok(PyDescription { inner })
    }

    fn list_symbols(&self, py: Python<'_>) -> PyResult<Vec<String>> {
        let lib = self.inner.clone();
        run(py, async move { lib.list_symbols().await })
    }

    fn has_symbol(&self, py: Python<'_>, symbol: String) -> PyResult<bool> {
        let lib = self.inner.clone();
        run(py, async move { lib.has_symbol(&symbol).await })
    }

    /// Returns `(symbol, version, created_ns, snapshots)` tuples, newest first.
    #[pyo3(signature = (symbol=None))]
    fn list_versions(&self, py: Python<'_>, symbol: Option<String>) -> PyResult<Vec<VersionTuple>> {
        let lib = self.inner.clone();
        let listing = run(
            py,
            async move { lib.list_versions(symbol.as_deref()).await },
        )?;
        Ok(listing
            .into_iter()
            .map(
                |VersionListing {
                     symbol,
                     version,
                     created_ns,
                     snapshots,
                 }| { (symbol, version, created_ns, snapshots) },
            )
            .collect())
    }

    fn delete(&self, py: Python<'_>, symbol: String) -> PyResult<()> {
        let lib = self.inner.clone();
        run(py, async move { lib.delete(&symbol).await })
    }

    fn delete_versions(&self, py: Python<'_>, symbol: String, versions: Vec<u64>) -> PyResult<()> {
        let lib = self.inner.clone();
        run(
            py,
            async move { lib.delete_versions(&symbol, &versions).await },
        )
    }

    fn prune_previous_versions(&self, py: Python<'_>, symbol: String) -> PyResult<()> {
        let lib = self.inner.clone();
        run(
            py,
            async move { lib.prune_previous_versions(&symbol).await },
        )
    }

    #[pyo3(signature = (name, metadata=None, symbols=None, skip_symbols=None, versions=None))]
    fn snapshot(
        &self,
        py: Python<'_>,
        name: String,
        metadata: Option<Vec<u8>>,
        symbols: Option<Vec<String>>,
        skip_symbols: Option<Vec<String>>,
        versions: Option<HashMap<String, u64>>,
    ) -> PyResult<()> {
        let options = SnapshotOptions {
            metadata,
            symbols,
            skip_symbols: skip_symbols.unwrap_or_default(),
            versions: versions.unwrap_or_default(),
        };
        let lib = self.inner.clone();
        run(py, async move { lib.snapshot(&name, options).await })
    }

    fn list_snapshots(&self, py: Python<'_>) -> PyResult<Vec<PySnapshotInfo>> {
        let lib = self.inner.clone();
        let snapshots = run(py, async move { lib.list_snapshots().await })?;
        Ok(snapshots
            .into_iter()
            .map(|inner| PySnapshotInfo { inner })
            .collect())
    }

    fn delete_snapshot(&self, py: Python<'_>, name: String) -> PyResult<()> {
        let lib = self.inner.clone();
        run(py, async move { lib.delete_snapshot(&name).await })
    }
}

#[pymodule]
fn _qdb(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add("FORMAT_VERSION", qdb_core::FORMAT_VERSION)?;
    m.add_function(wrap_pyfunction!(convert::split_columns_into, m)?)?;
    m.add_function(wrap_pyfunction!(convert::strings_from_objects, m)?)?;
    m.add_class::<PyArctic>()?;
    m.add_class::<PyLibrary>()?;
    m.add_class::<PyVersionInfo>()?;
    m.add_class::<PyDescription>()?;
    m.add_class::<PySnapshotInfo>()?;
    m.add_class::<PyReadResult>()?;
    m.add_class::<PyQueryResult>()?;
    m.add_class::<PyScan>()?;
    m.add("QdbException", py.get_type::<QdbException>())?;
    m.add("LibraryNotFound", py.get_type::<LibraryNotFound>())?;
    m.add("LibraryExists", py.get_type::<LibraryExists>())?;
    m.add("SymbolNotFound", py.get_type::<SymbolNotFound>())?;
    m.add("VersionNotFound", py.get_type::<VersionNotFound>())?;
    m.add("SnapshotNotFound", py.get_type::<SnapshotNotFound>())?;
    m.add("SnapshotExists", py.get_type::<SnapshotExists>())?;
    m.add("SchemaMismatch", py.get_type::<SchemaMismatch>())?;
    m.add("UnsortedIndex", py.get_type::<UnsortedIndex>())?;
    m.add("InvalidInput", py.get_type::<InvalidInput>())?;
    m.add(
        "ConcurrentModification",
        py.get_type::<ConcurrentModification>(),
    )?;
    m.add("UnsupportedFormat", py.get_type::<UnsupportedFormat>())?;
    m.add("CorruptData", py.get_type::<CorruptData>())?;
    m.add("StorageException", py.get_type::<StorageException>())?;
    Ok(())
}
