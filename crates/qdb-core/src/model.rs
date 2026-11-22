//! Serialized metadata objects. All are JSON so they stay inspectable with standard tools.

use serde::{Deserialize, Serialize};

use crate::error::{QdbError, Result};

/// Newest format this build reads. Bumped on any change older readers cannot interpret.
pub const FORMAT_VERSION: u32 = 5;
/// Format written for objects that use no newer-version features, so older readers keep working.
pub(crate) const BASE_FORMAT_VERSION: u32 = 1;
/// Index objects with windowed segment references (`SegmentEntry::offset`).
pub(crate) const WINDOWED_INDEX_FORMAT_VERSION: u32 = 2;
/// Index objects referencing Parquet segments (`SegmentEntry::encoding`).
pub(crate) const PARQUET_INDEX_FORMAT_VERSION: u32 = 3;
/// Index objects referencing native columnar (`QDB4`) segments (`SegmentEntry::encoding`).
pub(crate) const COLUMNAR_INDEX_FORMAT_VERSION: u32 = 4;
/// Libraries on remote object stores that compact symbol markers into `{lib}/symbols/.m`.
pub(crate) const SYMBOL_MANIFEST_FORMAT_VERSION: u32 = 5;

pub const DEFAULT_ROWS_PER_SEGMENT: usize = 100_000;
pub const DEFAULT_COLUMNS_PER_SEGMENT: usize = 127;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum Compression {
    #[default]
    Lz4,
    Zstd,
    None,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LibraryOptions {
    pub rows_per_segment: usize,
    pub columns_per_segment: usize,
    pub compression: Compression,
}

impl Default for LibraryOptions {
    fn default() -> Self {
        Self {
            rows_per_segment: DEFAULT_ROWS_PER_SEGMENT,
            columns_per_segment: DEFAULT_COLUMNS_PER_SEGMENT,
            compression: Compression::default(),
        }
    }
}

impl LibraryOptions {
    pub fn validate(&self) -> Result<()> {
        if self.rows_per_segment == 0 || self.columns_per_segment == 0 {
            return Err(QdbError::invalid(
                "rows_per_segment and columns_per_segment must be positive",
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LibraryConfig {
    pub format_version: u32,
    pub name: String,
    pub options: LibraryOptions,
}

/// One immutable version of a symbol.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VersionRecord {
    pub format_version: u32,
    pub symbol: String,
    pub version: u64,
    /// Wall-clock creation time, nanoseconds since the Unix epoch.
    pub created_ns: i64,
    pub index_key: String,
    pub num_rows: u64,
    pub index_column: Option<String>,
    /// Opaque user metadata (the Python layer stores a pickle).
    #[serde(with = "b64_opt", default)]
    pub metadata: Option<Vec<u8>>,
    /// Opaque description of the original client-side object (e.g. pandas index layout).
    #[serde(default)]
    pub normalization: Option<String>,
}

/// One stored segment: a row slice of one column group.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SegmentEntry {
    pub key: String,
    pub row_start: u64,
    pub row_end: u64,
    pub group: usize,
    /// First/last index value in nanoseconds, for timeseries-indexed symbols.
    pub index_start: Option<i64>,
    pub index_end: Option<i64>,
    /// A window into the segment file: the entry covers `row_end - row_start` rows starting
    /// at this row of the file. Absent means the whole file. Windows (format version 2) let
    /// `update` keep the untouched rows of a segment without rewriting them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub offset: Option<u64>,
    /// Container of the segment file. Absent means Arrow IPC (format version 3 adds Parquet).
    #[serde(default, skip_serializing_if = "SegmentEncoding::is_ipc")]
    pub encoding: SegmentEncoding,
    /// Size of the segment file in bytes. Readers use it to budget memory for fetches and to
    /// decide whether to fetch only the byte ranges of the columns they need. Absent in index
    /// objects written before it was added; older readers ignore it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<u64>,
}

/// File format of a data segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum SegmentEncoding {
    #[default]
    Ipc,
    Parquet,
    Columnar,
}

impl SegmentEncoding {
    fn is_ipc(&self) -> bool {
        *self == SegmentEncoding::Ipc
    }
}

/// Describes the physical layout of one version. Shared by versions whose data is equal.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndexRecord {
    pub format_version: u32,
    /// Arrow IPC stream containing only the schema. The index column, if any, is field 0.
    #[serde(with = "b64")]
    pub schema: Vec<u8>,
    pub index_column: Option<String>,
    pub num_rows: u64,
    /// Schema field positions stored in each column group (excluding the index column,
    /// which every segment carries).
    pub column_groups: Vec<Vec<usize>>,
    /// Ordered by `row_start`, then `group`.
    pub segments: Vec<SegmentEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SnapshotRecord {
    pub format_version: u32,
    pub name: String,
    pub created_ns: i64,
    #[serde(with = "b64_opt", default)]
    pub metadata: Option<Vec<u8>>,
    pub versions: Vec<VersionRecord>,
}

/// Compacted sorted list of live symbols on remote object stores (format version 5).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SymbolListManifest {
    pub format_version: u32,
    /// Random nonce so every committed manifest produces a distinct backend ETag.
    pub nonce: String,
    pub symbols: Vec<String>,
}

pub(crate) fn check_format(key: &str, version: u32) -> Result<()> {
    if version > FORMAT_VERSION {
        return Err(QdbError::UnsupportedFormat(version));
    }
    if version == 0 {
        return Err(QdbError::corrupt(key, "missing format version"));
    }
    Ok(())
}

pub(crate) fn to_json<T: Serialize>(value: &T) -> bytes::Bytes {
    serde_json::to_vec(value)
        .expect("metadata records always serialize")
        .into()
}

pub(crate) fn from_json<T: for<'de> Deserialize<'de>>(key: &str, bytes: &[u8]) -> Result<T> {
    serde_json::from_slice(bytes).map_err(|e| QdbError::corrupt(key, e))
}

mod b64 {
    use base64::Engine;
    use base64::engine::general_purpose::STANDARD;
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(bytes: &[u8], s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&STANDARD.encode(bytes))
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<u8>, D::Error> {
        let s = String::deserialize(d)?;
        STANDARD.decode(s).map_err(serde::de::Error::custom)
    }
}

mod b64_opt {
    use base64::Engine;
    use base64::engine::general_purpose::STANDARD;
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(bytes: &Option<Vec<u8>>, s: S) -> Result<S::Ok, S::Error> {
        match bytes {
            Some(b) => s.serialize_some(&STANDARD.encode(b)),
            None => s.serialize_none(),
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Option<Vec<u8>>, D::Error> {
        Option::<String>::deserialize(d)?
            .map(|s| STANDARD.decode(s).map_err(serde::de::Error::custom))
            .transpose()
    }
}
