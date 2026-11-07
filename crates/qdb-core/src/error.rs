use qdb_storage::StorageError;
use thiserror::Error;

pub type Result<T, E = QdbError> = std::result::Result<T, E>;

#[derive(Debug, Error)]
pub enum QdbError {
    #[error(transparent)]
    Storage(#[from] StorageError),

    #[error("library '{0}' does not exist")]
    LibraryNotFound(String),

    #[error("library '{0}' already exists")]
    LibraryExists(String),

    #[error("symbol '{0}' does not exist")]
    SymbolNotFound(String),

    #[error("symbol '{symbol}' has no version matching {as_of}")]
    VersionNotFound { symbol: String, as_of: String },

    #[error("snapshot '{0}' does not exist")]
    SnapshotNotFound(String),

    #[error("snapshot '{0}' already exists")]
    SnapshotExists(String),

    #[error("schema mismatch: {0}")]
    SchemaMismatch(String),

    #[error("index is not sorted: {0}")]
    UnsortedIndex(String),

    #[error("invalid input: {0}")]
    InvalidInput(String),

    #[error("concurrent modification: {0}")]
    ConcurrentModification(String),

    #[error("data was written by a newer QDB (format version {0}); upgrade QDB to read it")]
    UnsupportedFormat(u32),

    #[error("corrupt or unreadable object '{key}': {reason}")]
    Corrupt { key: String, reason: String },

    #[error("arrow error: {0}")]
    Arrow(#[from] arrow_schema::ArrowError),
}

impl QdbError {
    pub(crate) fn invalid(msg: impl Into<String>) -> Self {
        Self::InvalidInput(msg.into())
    }

    pub(crate) fn corrupt(key: &str, reason: impl std::fmt::Display) -> Self {
        Self::Corrupt {
            key: key.to_string(),
            reason: reason.to_string(),
        }
    }
}
