use std::sync::Arc;

use async_trait::async_trait;
use bytes::Bytes;
use futures::{StreamExt, TryStreamExt};
use object_store::path::Path;
use object_store::{ObjectStore, ObjectStoreExt, PutOptions, PutPayload};

use crate::{DEFAULT_READ_CONCURRENCY, PutMode, ReadBudget, Result, Storage, StorageError};

/// Adapter over any [`object_store::ObjectStore`]: local filesystem, S3, Azure Blob, GCS.
#[derive(Debug, Clone)]
pub struct ObjectStorage {
    store: Arc<dyn ObjectStore>,
    description: String,
    read_concurrency: usize,
    read_budget: ReadBudget,
}

impl ObjectStorage {
    pub fn new(store: Arc<dyn ObjectStore>, description: impl Into<String>) -> Self {
        Self {
            store,
            description: description.into(),
            read_concurrency: DEFAULT_READ_CONCURRENCY,
            read_budget: ReadBudget::default(),
        }
    }

    /// Set how many reads callers keep in flight (see [`Storage::read_concurrency`]).
    pub fn with_read_concurrency(mut self, n: usize) -> Self {
        self.read_concurrency = n.max(1);
        self
    }

    /// Set the memory budget of reads, in bytes (see [`ReadBudget`]).
    pub fn with_read_memory(mut self, bytes: usize) -> Self {
        self.read_budget = ReadBudget::new(bytes);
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
            Ok(result) => Ok(Some(result.bytes().await.map_err(StorageError::backend)?)),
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

    fn describe(&self) -> String {
        self.description.clone()
    }
}
