mod gc;
mod read;
mod write;

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::RecordBatch;
use arrow_schema::SchemaRef;
use qdb_storage::{Storage, StorageError};

use crate::codec;
use crate::error::{QdbError, Result};
use crate::keys::{self, LibraryKeys};
use crate::model::{
    IndexRecord, LibraryOptions, SegmentEntry, SnapshotRecord, VersionRecord, check_format,
    from_json,
};

pub use read::{DirectRead, Scan};
pub(crate) use read::{MaskEval, ReadPlan, SliceFilter};

/// Which version of a symbol to read.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum AsOf {
    #[default]
    Latest,
    Version(u64),
    Snapshot(String),
    /// The latest version created at or before this time (ns since the Unix epoch).
    Timestamp(i64),
}

impl std::fmt::Display for AsOf {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AsOf::Latest => write!(f, "latest"),
            AsOf::Version(v) => write!(f, "version {v}"),
            AsOf::Snapshot(s) => write!(f, "snapshot '{s}'"),
            AsOf::Timestamp(t) => write!(f, "timestamp {t}ns"),
        }
    }
}

/// Rows to read. Negative positions count from the end, as in Python slicing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowRange {
    Range {
        start: Option<i64>,
        end: Option<i64>,
    },
    /// First `n` rows; negative `n` means all but the last `-n`.
    Head(i64),
    /// Last `n` rows; negative `n` means all but the first `-n`.
    Tail(i64),
}

impl RowRange {
    /// Absolute `[start, end)` rows for a symbol of `total` rows.
    pub(crate) fn resolve(self, total: u64) -> (u64, u64) {
        let total_i = i64::try_from(total).unwrap_or(i64::MAX);
        let clamp = |v: i64| -> u64 {
            let v = if v < 0 { total_i.saturating_add(v) } else { v };
            v.clamp(0, total_i) as u64
        };
        let (start, end) = match self {
            RowRange::Range { start, end } => (clamp(start.unwrap_or(0)), end.map_or(total, clamp)),
            RowRange::Head(n) => (0, clamp(n)),
            RowRange::Tail(n) if n >= 0 => (total.saturating_sub(n as u64), total),
            RowRange::Tail(n) => (clamp(n.saturating_neg()), total),
        };
        (start, end.max(start))
    }
}

#[derive(Debug, Clone, Default)]
pub struct WriteOptions {
    /// Name of a timestamp column to use as the sorted timeseries index.
    pub index_column: Option<String>,
    pub metadata: Option<Vec<u8>>,
    pub normalization: Option<String>,
    pub prune_previous_versions: bool,
}

#[derive(Debug, Clone, Default)]
pub struct UpdateOptions {
    /// Inclusive range (ns) to replace. Defaults to the span of the new data.
    pub date_range: Option<(i64, i64)>,
    /// Create the symbol if it does not exist.
    pub upsert: bool,
    /// Index column for data passed to update. Must match the stored one if given.
    pub index_column: Option<String>,
    pub metadata: Option<Vec<u8>>,
    pub normalization: Option<String>,
    pub prune_previous_versions: bool,
}

#[derive(Debug, Clone, Default)]
pub struct ReadOptions {
    pub as_of: AsOf,
    /// Columns to return, in order. The index column is always included.
    pub columns: Option<Vec<String>>,
    /// Inclusive range (ns) on the timeseries index.
    pub date_range: Option<(i64, i64)>,
    pub row_range: Option<RowRange>,
    /// Allow the result to view storage memory (LMDB) instead of copying it out. Such a
    /// result pins storage resources: copy what you keep and drop it promptly, or call
    /// [`ReadResult::into_owned`].
    pub allow_views: bool,
}

#[derive(Debug, Clone)]
pub struct ReadResult {
    pub version: VersionRecord,
    pub schema: SchemaRef,
    pub batches: Vec<RecordBatch>,
    /// Absolute position of the first returned row within the version.
    pub first_row: u64,
    /// Address ranges of storage memory the batches may view (only with
    /// [`ReadOptions::allow_views`] on stores whose values pin storage), sorted by start.
    pub view_ranges: Vec<std::ops::Range<usize>>,
}

impl ReadResult {
    pub fn num_rows(&self) -> usize {
        self.batches.iter().map(RecordBatch::num_rows).sum()
    }

    /// Copy out any columns that still view storage memory.
    pub fn into_owned(mut self) -> Result<Self> {
        if self.view_ranges.is_empty() {
            return Ok(self);
        }
        let ranges = std::mem::take(&mut self.view_ranges);
        self.batches = self
            .batches
            .into_iter()
            .map(|b| codec::copy_aliased_any(b, &ranges))
            .collect::<Result<_>>()?;
        Ok(self)
    }
}

#[derive(Debug, Clone)]
pub struct Description {
    pub version: VersionRecord,
    pub schema: SchemaRef,
    pub num_rows: u64,
    pub num_row_slices: usize,
    pub num_column_groups: usize,
    pub index_start: Option<i64>,
    pub index_end: Option<i64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VersionListing {
    pub symbol: String,
    pub version: u64,
    pub created_ns: i64,
    pub snapshots: Vec<String>,
}

#[derive(Debug, Clone, Default)]
pub struct SnapshotOptions {
    pub metadata: Option<Vec<u8>>,
    /// Symbols to include; defaults to every symbol.
    pub symbols: Option<Vec<String>>,
    pub skip_symbols: Vec<String>,
    /// Pin specific versions instead of the latest.
    pub versions: HashMap<String, u64>,
}

#[derive(Debug, Clone)]
pub struct SnapshotInfo {
    pub name: String,
    pub created_ns: i64,
    pub metadata: Option<Vec<u8>>,
    pub symbols: Vec<(String, u64)>,
}

/// A namespace of versioned symbols.
#[derive(Debug, Clone)]
pub struct Library {
    storage: Arc<dyn Storage>,
    name: String,
    keys: LibraryKeys,
    options: LibraryOptions,
}

pub(crate) fn now_ns() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| i64::try_from(d.as_nanos()).unwrap_or(i64::MAX))
        .unwrap_or(0)
}

/// Segments of one row slice, all groups.
fn row_slices(index: &IndexRecord) -> Vec<&[SegmentEntry]> {
    index
        .segments
        .chunk_by(|a, b| a.row_start == b.row_start)
        .collect()
}

/// Re-raise a panic from a spawned task; report a cancellation as an error.
pub(crate) fn join_error(e: tokio::task::JoinError) -> QdbError {
    match e.try_into_panic() {
        Ok(panic) => std::panic::resume_unwind(panic),
        Err(e) => QdbError::Storage(StorageError::Backend(e.to_string())),
    }
}

impl Library {
    pub(crate) fn new(storage: Arc<dyn Storage>, name: String, options: LibraryOptions) -> Self {
        let keys = LibraryKeys::new(&name);
        Self {
            storage,
            name,
            keys,
            options,
        }
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn options(&self) -> &LibraryOptions {
        &self.options
    }

    pub(crate) fn values_pin_storage(&self) -> bool {
        self.storage.values_pin_storage()
    }

    async fn get_json<T: for<'de> serde::Deserialize<'de>>(&self, key: &str) -> Result<Option<T>> {
        match self.storage.get(key).await? {
            Some(bytes) => Ok(Some(from_json(key, &bytes)?)),
            None => Ok(None),
        }
    }

    async fn version_numbers(&self, symbol: &str) -> Result<Vec<u64>> {
        let keys = self
            .storage
            .list(&self.keys.versions_prefix(symbol))
            .await?;
        let mut versions: Vec<u64> = keys
            .iter()
            .filter_map(|k| keys::version_from_key(k))
            .collect();
        versions.sort_unstable();
        Ok(versions)
    }

    async fn load_version(&self, symbol: &str, version: u64) -> Result<Option<VersionRecord>> {
        let key = self.keys.version(symbol, version);
        let record: Option<VersionRecord> = self.get_json(&key).await?;
        if let Some(r) = &record {
            check_format(&key, r.format_version)?;
        }
        Ok(record)
    }

    async fn load_versions(&self, symbol: &str, versions: &[u64]) -> Result<Vec<VersionRecord>> {
        let keys: Vec<String> = versions
            .iter()
            .map(|v| self.keys.version(symbol, *v))
            .collect();
        let values = self.storage.get_many(&keys).await?;
        let mut records = Vec::with_capacity(values.len());
        for (key, value) in keys.iter().zip(values) {
            if let Some(bytes) = value {
                let record: VersionRecord = from_json(key, &bytes)?;
                check_format(key, record.format_version)?;
                records.push(record);
            }
        }
        Ok(records)
    }

    async fn latest(&self, symbol: &str) -> Result<Option<VersionRecord>> {
        // Walk backwards in case the newest version was deleted after listing.
        for v in self.version_numbers(symbol).await?.into_iter().rev() {
            if let Some(record) = self.load_version(symbol, v).await? {
                return Ok(Some(record));
            }
        }
        Ok(None)
    }

    /// The version record `as_of` refers to.
    pub(crate) async fn resolve(&self, symbol: &str, as_of: &AsOf) -> Result<VersionRecord> {
        let not_found = || QdbError::VersionNotFound {
            symbol: symbol.to_string(),
            as_of: as_of.to_string(),
        };
        match as_of {
            AsOf::Latest => self
                .latest(symbol)
                .await?
                .ok_or_else(|| QdbError::SymbolNotFound(symbol.to_string())),
            AsOf::Version(v) => self.load_version(symbol, *v).await?.ok_or_else(not_found),
            AsOf::Snapshot(name) => {
                let snapshot = self.load_snapshot(name).await?;
                snapshot
                    .versions
                    .into_iter()
                    .find(|r| r.symbol == symbol)
                    .ok_or_else(not_found)
            }
            AsOf::Timestamp(ts) => {
                let versions = self.version_numbers(symbol).await?;
                let records = self.load_versions(symbol, &versions).await?;
                records
                    .into_iter()
                    .filter(|r| r.created_ns <= *ts)
                    .max_by_key(|r| r.version)
                    .ok_or_else(not_found)
            }
        }
    }

    /// A version's index object and its decoded schema.
    pub(crate) async fn load_index(&self, key: &str) -> Result<(IndexRecord, SchemaRef)> {
        let index: IndexRecord = self
            .get_json(key)
            .await?
            .ok_or_else(|| QdbError::corrupt(key, "index object is missing"))?;
        check_format(key, index.format_version)?;
        let schema = codec::decode_schema(key, &index.schema)?;
        Ok((index, schema))
    }

    async fn load_snapshot(&self, name: &str) -> Result<SnapshotRecord> {
        let key = self.keys.snapshot(name);
        let record: SnapshotRecord = self
            .get_json(&key)
            .await?
            .ok_or_else(|| QdbError::SnapshotNotFound(name.to_string()))?;
        check_format(&key, record.format_version)?;
        Ok(record)
    }

    async fn all_snapshots(&self) -> Result<Vec<SnapshotRecord>> {
        let keys = self.storage.list(&self.keys.snapshots_prefix()).await?;
        let values = self.storage.get_many(&keys).await?;
        let mut records = Vec::with_capacity(values.len());
        for (key, value) in keys.iter().zip(values) {
            if let Some(bytes) = value {
                let record: SnapshotRecord = from_json(key, &bytes)?;
                check_format(key, record.format_version)?;
                records.push(record);
            }
        }
        Ok(records)
    }
}
