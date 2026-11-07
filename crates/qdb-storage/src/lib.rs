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
use std::sync::Arc;

use async_trait::async_trait;
use bytes::Bytes;

pub use error::{Result, StorageError};
#[cfg(feature = "lmdb")]
pub use lmdb::LmdbStorage;
pub use memory::MemoryStorage;
pub use object::ObjectStorage;

pub use uri::{ParsedUri, open, open_uri, parse_size};

/// Serializes an object straight into its destination. It must write exactly the declared
/// number of bytes and be deterministic: it may run more than once (a retried transaction).
pub type WriteFn = Arc<dyn Fn(&mut dyn std::io::Write) -> std::io::Result<()> + Send + Sync>;

/// An object to store: ready bytes, or a writer that produces them on demand (LMDB writes it
/// directly into the reserved space of the transaction, saving a copy).
#[derive(Clone)]
pub enum Payload {
    Bytes(Bytes),
    Writer { len: usize, write: WriteFn },
}

impl Payload {
    pub fn len(&self) -> usize {
        match self {
            Payload::Bytes(b) => b.len(),
            Payload::Writer { len, .. } => *len,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The payload as bytes, running the writer if needed.
    pub fn into_bytes(self) -> Result<Bytes> {
        match self {
            Payload::Bytes(b) => Ok(b),
            Payload::Writer { len, write } => {
                let mut buf = Vec::with_capacity(len);
                write(&mut buf).map_err(StorageError::backend)?;
                if buf.len() != len {
                    return Err(StorageError::Backend(format!(
                        "payload writer produced {} bytes, expected {len}",
                        buf.len()
                    )));
                }
                Ok(buf.into())
            }
        }
    }
}

impl From<Bytes> for Payload {
    fn from(bytes: Bytes) -> Self {
        Payload::Bytes(bytes)
    }
}

impl Debug for Payload {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Payload::Bytes(b) => write!(f, "Payload::Bytes({} bytes)", b.len()),
            Payload::Writer { len, .. } => write!(f, "Payload::Writer({len} bytes)"),
        }
    }
}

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

    /// Fetch several objects, in the order given.
    async fn get_many(&self, keys: &[String]) -> Result<Vec<Option<Bytes>>> {
        use futures::{StreamExt, TryStreamExt};
        if keys.is_empty() {
            return Ok(Vec::new());
        }
        let fetches: Vec<_> = keys.iter().map(|k| self.get(k)).collect();
        futures::stream::iter(fetches)
            .buffered(16)
            .try_collect()
            .await
    }

    /// Write several objects, applied in order. Backends that can (LMDB, memory) apply the
    /// batch atomically; others stop at the first failure, leaving earlier writes in place.
    async fn put_many(&self, items: Vec<(String, Bytes, PutMode)>) -> Result<()> {
        for (key, value, mode) in items {
            self.put(&key, value, mode).await?;
        }
        Ok(())
    }

    /// Like [`Storage::put_many`] for payloads that may be produced by writers. Backends that
    /// can serialize straight into their destination override this; the default materializes
    /// the bytes first.
    async fn put_payloads(&self, items: Vec<(String, Payload, PutMode)>) -> Result<()> {
        let items = items
            .into_iter()
            .map(|(k, p, m)| Ok((k, p.into_bytes()?, m)))
            .collect::<Result<Vec<_>>>()?;
        self.put_many(items).await
    }

    /// True when returned values borrow backend resources (LMDB: an open read transaction
    /// over the memory map). Callers should copy out what they keep and drop values promptly.
    fn values_pin_storage(&self) -> bool {
        false
    }

    /// True when one `put_many` is much cheaper than many `put`s (local transactional
    /// stores). Object stores prefer concurrent individual puts.
    fn prefers_batched_writes(&self) -> bool {
        false
    }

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
