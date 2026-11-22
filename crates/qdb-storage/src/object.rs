use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use bytes::Bytes;
use futures::{StreamExt, TryStreamExt};
use object_store::path::Path;
use object_store::{ObjectStore, ObjectStoreExt, PutOptions, PutPayload};

use crate::{
    DEFAULT_READ_CONCURRENCY, ListEntry, PutMode, ReadBudget, Result, Storage, StorageError,
};

const POOL_MIN_BYTES: usize = 64 << 10;
const POOL_MAX_BUF_BYTES: usize = 16 << 20;
const POOL_MAX_BUFS: usize = 16;
const POOL_MAX_TOTAL_BYTES: usize = 128 << 20;

#[derive(Debug, Default)]
struct PoolState {
    bufs: Vec<Vec<u8>>,
    total_bytes: usize,
}

/// Bounded pool of reusable download buffers for remote object stores. Reusing warm buffers
/// avoids per-segment `mmap`/`munmap` syscalls, minor page faults, and TLB shootdowns when
/// downloading multi-megabyte segments. Total retained memory is capped by both
/// `POOL_MAX_TOTAL_BYTES` and half of the store's download read budget.
#[derive(Debug)]
struct BufferPool {
    state: Mutex<PoolState>,
    max_total_bytes: usize,
}

impl BufferPool {
    fn new(download_budget: usize) -> Self {
        let cap = (download_budget / 2).min(POOL_MAX_TOTAL_BYTES);
        let max_total_bytes = if cap >= POOL_MIN_BYTES { cap } else { 0 };
        Self {
            state: Mutex::new(PoolState::default()),
            max_total_bytes,
        }
    }

    fn enabled(&self) -> bool {
        self.max_total_bytes >= POOL_MIN_BYTES
    }

    fn acquire(&self, capacity: usize) -> Vec<u8> {
        // Only reuse a buffer within [capacity, 2 * capacity] so a small object never pins a
        // huge pooled buffer (e.g. a 16 MiB buffer held by a 64 KiB zero-copy IPC view).
        let max_reuse = capacity.saturating_mul(2);
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let chosen = guard
            .bufs
            .iter()
            .enumerate()
            .filter(|(_, b)| b.capacity() >= capacity && b.capacity() <= max_reuse)
            .min_by_key(|(_, b)| b.capacity())
            .map(|(i, _)| i);
        let mut buf = match chosen {
            Some(i) => {
                let b = guard.bufs.swap_remove(i);
                guard.total_bytes = guard.total_bytes.saturating_sub(b.capacity());
                b
            }
            None => Vec::with_capacity(capacity),
        };
        drop(guard);
        buf.clear();
        if buf.capacity() < capacity {
            buf.reserve_exact(capacity);
        }
        buf
    }

    fn release(&self, mut buf: Vec<u8>) {
        let cap = buf.capacity();
        if self.max_total_bytes == 0 || !(POOL_MIN_BYTES..=POOL_MAX_BUF_BYTES).contains(&cap) {
            return;
        }
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if guard.bufs.len() < POOL_MAX_BUFS
            && guard.total_bytes.saturating_add(cap) <= self.max_total_bytes
        {
            buf.clear();
            guard.total_bytes += cap;
            guard.bufs.push(buf);
        }
    }
}

struct PooledBytes {
    buf: Vec<u8>,
    pool: Arc<BufferPool>,
}

impl AsRef<[u8]> for PooledBytes {
    fn as_ref(&self) -> &[u8] {
        &self.buf
    }
}

impl Drop for PooledBytes {
    fn drop(&mut self) {
        let buf = std::mem::take(&mut self.buf);
        self.pool.release(buf);
    }
}

/// Adapter over any [`object_store::ObjectStore`]: local filesystem, S3, Azure Blob, GCS.
#[derive(Debug, Clone)]
pub struct ObjectStorage {
    store: Arc<dyn ObjectStore>,
    description: String,
    read_concurrency: usize,
    read_budget: ReadBudget,
    remote: bool,
    pool: Arc<BufferPool>,
}

impl ObjectStorage {
    pub fn new(store: Arc<dyn ObjectStore>, description: impl Into<String>) -> Self {
        let read_budget = ReadBudget::default();
        let pool = Arc::new(BufferPool::new(read_budget.download_bytes()));
        Self {
            store,
            description: description.into(),
            read_concurrency: DEFAULT_READ_CONCURRENCY,
            read_budget,
            remote: false,
            pool,
        }
    }

    /// Mark whether this store is a remote object store (S3, R2, Azure, GCS).
    pub fn with_remote(mut self, remote: bool) -> Self {
        self.remote = remote;
        self
    }

    /// Set how many reads callers keep in flight (see [`Storage::read_concurrency`]).
    pub fn with_read_concurrency(mut self, n: usize) -> Self {
        self.read_concurrency = n.max(1);
        self
    }

    /// Set the memory budget of reads, in bytes (see [`ReadBudget`]).
    pub fn with_read_memory(mut self, bytes: usize) -> Self {
        self.read_budget = ReadBudget::new(bytes);
        self.pool = Arc::new(BufferPool::new(self.read_budget.download_bytes()));
        self
    }
}

fn path(key: &str) -> Result<Path> {
    Path::parse(key).map_err(StorageError::backend)
}

#[async_trait]
impl Storage for ObjectStorage {
    async fn get(&self, key: &str) -> Result<Option<Bytes>> {
        match self.store.get(&path(key)?).await {
            Ok(result) => {
                let len = (result.range.end - result.range.start) as usize;
                if self.remote
                    && (POOL_MIN_BYTES..=POOL_MAX_BUF_BYTES).contains(&len)
                    && self.pool.enabled()
                {
                    let mut buf = self.pool.acquire(len);
                    let mut stream = result.into_stream();
                    while let Some(chunk) =
                        stream.try_next().await.map_err(StorageError::backend)?
                    {
                        buf.extend_from_slice(&chunk);
                    }
                    return Ok(Some(Bytes::from_owner(PooledBytes {
                        buf,
                        pool: self.pool.clone(),
                    })));
                }
                Ok(Some(result.bytes().await.map_err(StorageError::backend)?))
            }
            Err(object_store::Error::NotFound { .. }) => Ok(None),
            Err(e) => Err(StorageError::backend(e)),
        }
    }

    async fn get_with_meta(
        &self,
        key: &str,
    ) -> Result<Option<(Bytes, Option<String>, Option<String>)>> {
        match self.store.get(&path(key)?).await {
            Ok(result) => {
                let etag = self.remote.then_some(result.meta.e_tag.clone()).flatten();
                let version = self.remote.then_some(result.meta.version.clone()).flatten();
                let bytes = result.bytes().await.map_err(StorageError::backend)?;
                Ok(Some((bytes, etag, version)))
            }
            Err(object_store::Error::NotFound { .. }) => Ok(None),
            Err(e) => Err(StorageError::backend(e)),
        }
    }

    async fn get_ranges(
        &self,
        key: &str,
        ranges: &[std::ops::Range<u64>],
    ) -> Result<Option<Vec<Bytes>>> {
        // Empty ranges are answered here: an HTTP range header cannot express one.
        let wanted: Vec<std::ops::Range<u64>> =
            ranges.iter().filter(|r| r.end > r.start).cloned().collect();
        let fetched = if wanted.is_empty() {
            Vec::new()
        } else {
            match self.store.get_ranges(&path(key)?, &wanted).await {
                Ok(values) => values,
                Err(object_store::Error::NotFound { .. }) => return Ok(None),
                Err(e) => return Err(StorageError::backend(e)),
            }
        };
        let mut fetched = fetched.into_iter();
        Ok(Some(
            ranges
                .iter()
                .map(|r| {
                    if r.end > r.start {
                        fetched.next().unwrap_or_default()
                    } else {
                        Bytes::new()
                    }
                })
                .collect(),
        ))
    }

    fn prefers_range_reads(&self) -> bool {
        true
    }

    async fn put(&self, key: &str, value: Bytes, mode: PutMode) -> Result<()> {
        let location = path(key)?;
        let opts = PutOptions {
            mode: match mode {
                PutMode::Overwrite => object_store::PutMode::Overwrite,
                PutMode::CreateNew | PutMode::CreateIdempotent => object_store::PutMode::Create,
            },
            ..Default::default()
        };
        let error = match self
            .store
            .put_opts(&location, PutPayload::from_bytes(value.clone()), opts)
            .await
        {
            Ok(_) => return Ok(()),
            // Stores without conditional writes: best-effort check-then-write.
            Err(object_store::Error::NotImplemented { .. }) if mode != PutMode::Overwrite => {
                if mode.conflicts(self.get(key).await?.as_deref(), &value) {
                    return Err(StorageError::AlreadyExists(key.to_string()));
                }
                return self
                    .store
                    .put(&location, PutPayload::from_bytes(value))
                    .await
                    .map(|_| ())
                    .map_err(StorageError::backend);
            }
            Err(e) => e,
        };
        // A failed create may still have created the object: the store applied the request
        // and the response was lost. The client then either reports the transport error, or
        // retries the request itself and is told the object exists. Either way the object
        // holds this payload, which no other writer can produce, so the write succeeded.
        if mode == PutMode::CreateIdempotent
            && matches!(self.get(key).await, Ok(Some(existing)) if existing == value)
        {
            return Ok(());
        }
        match error {
            object_store::Error::AlreadyExists { .. }
            | object_store::Error::Precondition { .. } => {
                Err(StorageError::AlreadyExists(key.to_string()))
            }
            e => Err(StorageError::backend(e)),
        }
    }

    async fn put_if_match(
        &self,
        key: &str,
        value: Bytes,
        etag: Option<&str>,
        version: Option<&str>,
    ) -> Result<bool> {
        if etag.is_none() && version.is_none() {
            return Ok(false);
        }
        let location = path(key)?;
        let opts = PutOptions {
            mode: object_store::PutMode::Update(object_store::UpdateVersion {
                e_tag: etag.map(str::to_string),
                version: version.map(str::to_string),
            }),
            ..Default::default()
        };
        match self
            .store
            .put_opts(&location, PutPayload::from_bytes(value), opts)
            .await
        {
            Ok(_) => Ok(true),
            Err(
                object_store::Error::Precondition { .. }
                | object_store::Error::NotFound { .. }
                | object_store::Error::NotImplemented { .. },
            ) => Ok(false),
            Err(e) => Err(StorageError::backend(e)),
        }
    }

    async fn delete(&self, key: &str) -> Result<()> {
        match self.store.delete(&path(key)?).await {
            Ok(()) | Err(object_store::Error::NotFound { .. }) => Ok(()),
            Err(e) => Err(StorageError::backend(e)),
        }
    }

    async fn list(&self, prefix: &str) -> Result<Vec<String>> {
        // object_store lists by path segment, so list the parent "directory" and filter.
        let dir = match prefix.rfind('/') {
            Some(i) => &prefix[..i],
            None => "",
        };
        let dir_path = if dir.is_empty() {
            None
        } else {
            Some(path(dir)?)
        };
        let mut keys: Vec<String> = self
            .store
            .list(dir_path.as_ref())
            .map_ok(|meta| meta.location.to_string())
            .try_filter(|k| futures::future::ready(k.starts_with(prefix)))
            .try_collect()
            .await
            .map_err(StorageError::backend)?;
        keys.sort();
        Ok(keys)
    }

    async fn list_entries(&self, prefix: &str) -> Result<Vec<ListEntry>> {
        let dir = match prefix.rfind('/') {
            Some(i) => &prefix[..i],
            None => "",
        };
        let dir_path = if dir.is_empty() {
            None
        } else {
            Some(path(dir)?)
        };
        let remote = self.remote;
        let mut entries: Vec<ListEntry> = self
            .store
            .list(dir_path.as_ref())
            .map_ok(|meta| ListEntry {
                key: meta.location.to_string(),
                etag: remote.then_some(meta.e_tag).flatten(),
                version: remote.then_some(meta.version).flatten(),
                size: meta.size,
            })
            .try_filter(|e| futures::future::ready(e.key.starts_with(prefix)))
            .try_collect()
            .await
            .map_err(StorageError::backend)?;
        entries.sort_by(|a, b| a.key.cmp(&b.key));
        Ok(entries)
    }

    async fn list_entries_after(&self, prefix: &str, after: &str) -> Result<Vec<ListEntry>> {
        let dir = match prefix.rfind('/') {
            Some(i) => &prefix[..i],
            None => "",
        };
        let dir_path = if dir.is_empty() {
            None
        } else {
            Some(path(dir)?)
        };
        let offset = path(after)?;
        let remote = self.remote;
        let mut entries: Vec<ListEntry> = self
            .store
            .list_with_offset(dir_path.as_ref(), &offset)
            .map_ok(|meta| ListEntry {
                key: meta.location.to_string(),
                etag: remote.then_some(meta.e_tag).flatten(),
                version: remote.then_some(meta.version).flatten(),
                size: meta.size,
            })
            .try_filter(|e| {
                futures::future::ready(e.key.starts_with(prefix) && e.key.as_str() > after)
            })
            .try_collect()
            .await
            .map_err(StorageError::backend)?;
        entries.sort_by(|a, b| a.key.cmp(&b.key));
        Ok(entries)
    }

    async fn delete_many(&self, keys: &[String]) -> Result<()> {
        let locations = keys.iter().map(|k| path(k)).collect::<Result<Vec<_>>>()?;
        let stream = futures::stream::iter(locations.into_iter().map(Ok)).boxed();
        let mut results = self.store.delete_stream(stream);
        while let Some(result) = results.next().await {
            match result {
                Ok(_) | Err(object_store::Error::NotFound { .. }) => {}
                Err(e) => return Err(StorageError::backend(e)),
            }
        }
        Ok(())
    }

    fn read_concurrency(&self) -> usize {
        self.read_concurrency
    }

    fn read_budget(&self) -> Option<&ReadBudget> {
        Some(&self.read_budget)
    }

    fn is_remote(&self) -> bool {
        self.remote
    }

    fn describe(&self) -> String {
        self.description.clone()
    }
}
