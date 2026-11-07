//! Key-value storage backends for QDB.
//!
//! The engine only needs a flat key space with atomic single-object writes, an atomic
//! "create if absent" write and prefix listing. Every backend implements [`Storage`].

mod error;
#[cfg(feature = "lmdb")]
mod lmdb;
mod memory;
mod object;
mod uri;

use std::fmt::Debug;

use async_trait::async_trait;
use bytes::Bytes;

pub use error::{Result, StorageError};
#[cfg(feature = "lmdb")]
pub use lmdb::LmdbStorage;
pub use memory::MemoryStorage;
pub use object::ObjectStorage;
pub use uri::{ParsedUri, open, open_uri, parse_size};

/// How [`Storage::put`] treats an existing object at the same key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PutMode {
    /// Replace any existing object.
    Overwrite,
    /// Fail with [`StorageError::AlreadyExists`] if the key exists.
    CreateNew,
}

/// A flat, ordered key space.
///
/// Keys are `/`-separated UTF-8 strings made only of characters that are safe on every
/// supported backend and filesystem (the engine escapes user-supplied names).
#[async_trait]
pub trait Storage: Send + Sync + Debug {
    /// Fetch an object, or `None` if it does not exist.
    async fn get(&self, key: &str) -> Result<Option<Bytes>>;

    /// Write an object atomically.
    async fn put(&self, key: &str, value: Bytes, mode: PutMode) -> Result<()>;

    /// Delete an object. Deleting a missing key is not an error.
    async fn delete(&self, key: &str) -> Result<()>;

    /// List every key starting with `prefix`, sorted ascending.
    async fn list(&self, prefix: &str) -> Result<Vec<String>>;

    /// Delete several objects. Backends may override this with a batched implementation.
    async fn delete_many(&self, keys: &[String]) -> Result<()> {
        for key in keys {
            self.delete(key).await?;
        }
        Ok(())
    }

    /// Short human-readable description, e.g. `lmdb:///data/qdb`.
    fn describe(&self) -> String;
}
