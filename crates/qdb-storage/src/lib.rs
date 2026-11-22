//! Key-value storage backends for QDB.
//!
//! The engine only needs a flat key space with atomic single-object writes, an atomic
//! "create if absent" write and prefix listing. Every backend implements [`Storage`].

#[cfg(feature = "s3")]
mod aws;
mod budget;
mod credentials;
mod error;
#[cfg(feature = "lmdb")]
mod lmdb;
mod memory;
mod object;
mod uri;

use std::fmt::Debug;
use std::io::Write;
use std::sync::Arc;

use async_trait::async_trait;
use bytes::Bytes;

pub use budget::{DEFAULT_READ_MEMORY, ReadBudget, ReadReservation};
pub use credentials::{BoxError, OpenOptions, S3CredentialSource, S3Credentials};
pub use error::{Result, StorageError};
#[cfg(feature = "lmdb")]
pub use lmdb::LmdbStorage;
pub use memory::MemoryStorage;
pub use object::ObjectStorage;
pub use uri::{ParsedUri, open, open_uri, open_with, parse_size};

/// Reads kept in flight by default: enough to keep a local disk busy.
pub(crate) const DEFAULT_READ_CONCURRENCY: usize = 16;

/// How [`Storage::put`] treats an existing object at the same key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PutMode {
    /// Replace any existing object.
    Overwrite,
    /// Fail with [`StorageError::AlreadyExists`] if the key exists.
    CreateNew,
    /// Like [`PutMode::CreateNew`], but succeed if the key already holds exactly these bytes.
    ///
    /// For payloads that no other writer can produce (they embed a random id or the like):
    /// an identical object can then only be an earlier attempt of this same write, so
    /// repeating the write is safe. Never use it for a payload two writers could both
    /// produce, where it would hide a real conflict.
    CreateIdempotent,
}

impl PutMode {
    /// Whether a write of `value` in this mode must fail, given the object now at the key.
    pub(crate) fn conflicts(self, existing: Option<&[u8]>, value: &[u8]) -> bool {
        match (self, existing) {
            (Self::Overwrite, _) | (_, None) => false,
            (Self::CreateNew, Some(_)) => true,
            (Self::CreateIdempotent, Some(existing)) => existing != value,
        }
    }
}

/// Repeatable writer used by [`WriteValue::Stream`] to write directly into reserved storage
/// space (e.g. LMDB `MDB_RESERVE`). Must write the exact byte count declared in `len` on every
/// invocation because transactional stores may retry after growing the map.
pub type WriteFn = Arc<dyn Fn(&mut dyn Write) -> std::io::Result<()> + Send + Sync>;

/// Payload for [`Storage::put_values`]: materialized bytes or a direct streaming writer.
#[derive(Clone)]
pub enum WriteValue {
    Bytes(Bytes),
    Stream { len: usize, write: WriteFn },
}

impl WriteValue {
    pub fn len(&self) -> usize {
        match self {
            Self::Bytes(b) => b.len(),
            Self::Stream { len, .. } => *len,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn to_bytes(&self) -> std::io::Result<Bytes> {
        match self {
            Self::Bytes(b) => Ok(b.clone()),
            Self::Stream { len, write } => {
                let mut buf = Vec::with_capacity(*len);
                write(&mut buf)?;
                if buf.len() != *len {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        format!(
                            "streaming writer produced {} bytes, expected {len}",
                            buf.len()
                        ),
                    ));
                }
                Ok(buf.into())
            }
        }
    }
}

/// One object returned by [`Storage::list_entries`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ListEntry {
    pub key: String,
    /// Backend content tag (e.g. S3/R2/Azure ETag) that changes whenever the object's contents
    /// change, or `None` on backends without reliable content tags.
    pub etag: Option<String>,
    /// Backend object version / generation identifier (e.g. GCS generation required by
    /// conditional `PutMode::Update`), or `None` when unused.
    pub version: Option<String>,
    pub size: u64,
}

/// A flat, ordered key space.
///
/// Keys are `/`-separated UTF-8 strings made only of characters that are safe on every
/// supported backend and filesystem (the engine escapes user-supplied names).
#[async_trait]
pub trait Storage: Send + Sync + Debug {
    /// Fetch an object, or `None` if it does not exist.
    async fn get(&self, key: &str) -> Result<Option<Bytes>>;

    /// Fetch an object along with its optional `(etag, version)` content tags for conditional
    /// updates (e.g. S3/R2/Azure ETag and GCS `x-goog-generation`, which GCS listings omit).
    async fn get_with_meta(
        &self,
        key: &str,
    ) -> Result<Option<(Bytes, Option<String>, Option<String>)>> {
        Ok(self.get(key).await?.map(|b| (b, None, None)))
    }

    /// Write an object atomically.
    async fn put(&self, key: &str, value: Bytes, mode: PutMode) -> Result<()>;

    /// Replace an existing object only if its current content tag / version matches.
    /// Returns `Ok(true)` if updated, `Ok(false)` if the precondition failed, the object was
    /// missing, or the backend does not support conditional updates.
    async fn put_if_match(
        &self,
        _key: &str,
        _value: Bytes,
        _etag: Option<&str>,
        _version: Option<&str>,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Delete an object. Deleting a missing key is not an error.
    async fn delete(&self, key: &str) -> Result<()>;

    /// List every key starting with `prefix`, sorted ascending.
    async fn list(&self, prefix: &str) -> Result<Vec<String>>;

    /// List every object starting with `prefix` along with its size and optional content tag,
    /// sorted ascending by key.
    async fn list_entries(&self, prefix: &str) -> Result<Vec<ListEntry>> {
        Ok(self
            .list(prefix)
            .await?
            .into_iter()
            .map(|key| ListEntry {
                key,
                etag: None,
                version: None,
                size: 0,
            })
            .collect())
    }

    /// List every object starting with `prefix` whose key is strictly greater than `after`,
    /// sorted ascending by key. On S3/R2/GCS/Azure this maps to `ListObjectsV2` `start-after`.
    async fn list_entries_after(&self, prefix: &str, after: &str) -> Result<Vec<ListEntry>> {
        let mut entries = self.list_entries(prefix).await?;
        entries.retain(|e| e.key.as_str() > after);
        Ok(entries)
    }

    /// Fetch several objects, returned in the order given.
    ///
    /// Up to [`Storage::read_concurrency`] fetches run at once and a slot is refilled as soon
    /// as any fetch completes, so one slow request does not hold up the others.
    async fn get_many(&self, keys: &[String]) -> Result<Vec<Option<Bytes>>> {
        use futures::{StreamExt, TryStreamExt};
        let mut values = vec![None; keys.len()];
        let fetches: Vec<_> = keys
            .iter()
            .enumerate()
            .map(|(i, k)| async move { Ok::<_, StorageError>((i, self.get(k).await?)) })
            .collect();
        let mut fetches = futures::stream::iter(fetches).buffer_unordered(self.read_concurrency());
        while let Some((i, value)) = fetches.try_next().await? {
            values[i] = value;
        }
        Ok(values)
    }

    /// Fetch byte ranges of an object, in the order given, or `None` if it does not exist.
    /// Ranges must lie within the object. The default fetches the whole object and slices it.
    async fn get_ranges(
        &self,
        key: &str,
        ranges: &[std::ops::Range<u64>],
    ) -> Result<Option<Vec<Bytes>>> {
        let Some(value) = self.get(key).await? else {
            return Ok(None);
        };
        ranges
            .iter()
            .map(|r| {
                let (start, end) = (r.start as usize, r.end as usize);
                if start > end || end > value.len() {
                    return Err(StorageError::Backend(format!(
                        "range {start}..{end} outside '{key}' ({} bytes)",
                        value.len()
                    )));
                }
                Ok(value.slice(start..end))
            })
            .collect::<Result<Vec<_>>>()
            .map(Some)
    }

    /// True when fetching byte ranges of an object costs less than fetching it whole (remote
    /// and file stores). Reads then fetch only the columns they need from large segments.
    fn prefers_range_reads(&self) -> bool {
        false
    }

    /// How many independent reads callers should keep in flight. Remote object stores raise
    /// this: their reads are bound by per-request latency, not by bandwidth or disk. Must be
    /// at least 1.
    fn read_concurrency(&self) -> usize {
        DEFAULT_READ_CONCURRENCY
    }

    /// The memory budget readers of this store share (see [`ReadBudget`]). Stores whose values
    /// are not fetched into fresh memory (LMDB maps them, memory shares them) have none, and
    /// streaming reads then size their chunks from [`DEFAULT_READ_MEMORY`].
    fn read_budget(&self) -> Option<&ReadBudget> {
        None
    }

    /// Write several objects, applied in order. Backends that can (LMDB, memory) apply the
    /// batch atomically; others stop at the first failure, leaving earlier writes in place.
    async fn put_many(&self, items: Vec<(String, Bytes, PutMode)>) -> Result<()> {
        for (key, value, mode) in items {
            self.put(&key, value, mode).await?;
        }
        Ok(())
    }

    /// Write several objects whose payloads may stream directly into reserved storage space
    /// (avoiding an intermediate buffer copy on backends that support it).
    async fn put_values(&self, items: Vec<(String, WriteValue, PutMode)>) -> Result<()> {
        let materialized = items
            .into_iter()
            .map(|(k, v, mode)| Ok((k, v.to_bytes().map_err(StorageError::backend)?, mode)))
            .collect::<Result<Vec<_>>>()?;
        self.put_many(materialized).await
    }

    /// True when [`Storage::put_values`] streams [`WriteValue::Stream`] directly into storage
    /// without materializing an intermediate buffer.
    fn supports_streaming_writes(&self) -> bool {
        false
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

    /// True when this store is a remote object store (S3, R2, Azure, GCS) where network round
    /// trips dominate small metadata operations and backend ETags identify immutable content.
    fn is_remote(&self) -> bool {
        false
    }

    /// Short human-readable description, e.g. `lmdb:///data/qdb`.
    fn describe(&self) -> String;
}
