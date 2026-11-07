use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock, Weak};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use bytes::Bytes;
use heed::types::{Bytes as RawBytes, Str};
use heed::{CommitOrAbort, Database, Env, EnvOpenOptions, MdbError, RoTxn, WithoutTls};

use crate::{PutMode, Result, Storage, StorageError};

// Windows allocates the whole map on disk up front, so start small there; the map doubles
// automatically when full.
#[cfg(windows)]
pub const DEFAULT_MAP_SIZE: usize = 64 << 20;
#[cfg(not(windows))]
pub const DEFAULT_MAP_SIZE: usize = 64 << 30;

const MAX_READERS: u32 = 4096;
/// How long a map resize waits for outstanding zero-copy reads to be released.
const RESIZE_WAIT: Duration = Duration::from_secs(30);

struct LmdbInner {
    env: Env<WithoutTls>,
    db: Database<'static, Str, RawBytes>,
    // Writers and new readers take this shared; a map resize takes it exclusively.
    resize_lock: RwLock<()>,
    // Read transactions still pinned by returned values. A resize waits for zero.
    pinned_readers: AtomicUsize,
}

/// A read transaction kept open while values borrowed from it are alive.
struct PinnedTxn {
    txn: Option<RoTxn<'static, WithoutTls>>,
    inner: Arc<LmdbInner>,
}

// SAFETY: the transaction is only touched on creation and drop; LMDB read transactions
// opened without TLS may be used and closed from any thread.
unsafe impl Sync for PinnedTxn {}

impl Drop for PinnedTxn {
    fn drop(&mut self) {
        drop(self.txn.take());
        self.inner.pinned_readers.fetch_sub(1, Ordering::AcqRel);
    }
}

/// A value read without copying: points into the LMDB memory map.
struct PinnedValue {
    _txn: Arc<PinnedTxn>,
    ptr: *const u8,
    len: usize,
}

// SAFETY: `ptr` points into the memory map, which stays mapped and unchanged while the read
// transaction held by `_txn` is open (resizing waits for all pinned transactions).
unsafe impl Send for PinnedValue {}

impl AsRef<[u8]> for PinnedValue {
    fn as_ref(&self) -> &[u8] {
        // SAFETY: see `Send` above.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

/// LMDB-backed storage in a local directory.
///
/// LMDB allows one environment per path per process, so instances opened on the same
/// directory share it.
#[derive(Clone)]
pub struct LmdbStorage {
    inner: Arc<LmdbInner>,
    path: PathBuf,
}

impl std::fmt::Debug for LmdbStorage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LmdbStorage")
            .field("path", &self.path)
            .finish()
    }
}

fn registry() -> &'static Mutex<HashMap<PathBuf, Weak<LmdbInner>>> {
    static REGISTRY: OnceLock<Mutex<HashMap<PathBuf, Weak<LmdbInner>>>> = OnceLock::new();
    REGISTRY.get_or_init(Default::default)
}

impl LmdbStorage {
    pub fn open(path: impl AsRef<Path>, map_size: Option<usize>) -> Result<Self> {
        std::fs::create_dir_all(path.as_ref()).map_err(StorageError::backend)?;
        let path = std::fs::canonicalize(path.as_ref()).map_err(StorageError::backend)?;
        let mut registry = registry().lock().unwrap_or_else(|e| e.into_inner());
        if let Some(inner) = registry.get(&path).and_then(Weak::upgrade) {
            return Ok(Self { inner, path });
        }
        let mut options = EnvOpenOptions::new().read_txn_without_tls();
        options
            .map_size(map_size.unwrap_or(DEFAULT_MAP_SIZE))
            .max_dbs(1)
            .max_readers(MAX_READERS);
        // SAFETY: the registry guarantees a single environment per path within this process.
        let env = unsafe { options.open(&path) }.map_err(StorageError::backend)?;
        let wtxn = env.write_txn().map_err(StorageError::backend)?;
        let db = env
            .create_databases_and_commit(wtxn, |opener, wtxn| -> heed::Result<_> {
                let db = opener.create_database::<Str, RawBytes>(wtxn, None)?;
                Ok(CommitOrAbort::<_, ()>::Commit(db))
            })
            .map_err(StorageError::backend)?
            .unwrap_commit();
        let inner = Arc::new(LmdbInner {
            env,
            db,
            resize_lock: RwLock::new(()),
            pinned_readers: AtomicUsize::new(0),
        });
        registry.insert(path.clone(), Arc::downgrade(&inner));
        Ok(Self { inner, path })
    }

    fn write_with<F>(&self, op: F) -> Result<()>
    where
        F: Fn(&mut heed::RwTxn<'_>, &Database<'static, Str, RawBytes>) -> Result<(), TxnError>,
    {
        loop {
            let attempt = {
                let _guard = self
                    .inner
                    .resize_lock
                    .read()
                    .unwrap_or_else(|e| e.into_inner());
                let mut wtxn = self.inner.env.write_txn().map_err(StorageError::backend)?;
                op(&mut wtxn, &self.inner.db).and_then(|()| wtxn.commit().map_err(TxnError::from))
            };
            match attempt {
                Ok(()) => return Ok(()),
                Err(TxnError::MapFull) => self.grow()?,
                Err(TxnError::Other(e)) => return Err(e),
            }
        }
    }

    fn grow(&self) -> Result<()> {
        let _guard = self
            .inner
            .resize_lock
            .write()
            .unwrap_or_else(|e| e.into_inner());
        // Values returned by `get` pin read transactions; resizing needs none open.
        let start = Instant::now();
        while self.inner.pinned_readers.load(Ordering::Acquire) > 0 {
            if start.elapsed() > RESIZE_WAIT {
                return Err(StorageError::Backend(
                    "LMDB map is full and cannot grow while values read from it are still held"
                        .into(),
                ));
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        let new_size = self.inner.env.info().map_size.saturating_mul(2);
        // SAFETY: the exclusive lock blocks new transactions and no read is pinned.
        unsafe { self.inner.env.resize(new_size) }.map_err(StorageError::backend)
    }

    fn pin_txn(&self) -> Result<Arc<PinnedTxn>> {
        let _guard = self
            .inner
            .resize_lock
            .read()
            .unwrap_or_else(|e| e.into_inner());
        self.inner.pinned_readers.fetch_add(1, Ordering::AcqRel);
        // Constructed before opening so the counter is decremented even if opening fails.
        let mut pinned = PinnedTxn {
            txn: None,
            inner: self.inner.clone(),
        };
        pinned.txn = Some(
            self.inner
                .env
                .clone()
                .static_read_txn()
                .map_err(StorageError::backend)?,
        );
        Ok(Arc::new(pinned))
    }

    fn get_many_sync(&self, keys: &[String]) -> Result<Vec<Option<Bytes>>> {
        let pinned = self.pin_txn()?;
        let txn = pinned.txn.as_ref().expect("open transaction");
        keys.iter()
            .map(|key| {
                let value = self.inner.db.get(txn, key).map_err(StorageError::backend)?;
                Ok(value.map(|v| {
                    Bytes::from_owner(PinnedValue {
                        _txn: pinned.clone(),
                        ptr: v.as_ptr(),
                        len: v.len(),
                    })
                }))
            })
            .collect()
    }

    fn list_sync(&self, prefix: &str) -> Result<Vec<String>> {
        // Hold off map resizes while iterating over the memory map.
        let _guard = self
            .inner
            .resize_lock
            .read()
            .unwrap_or_else(|e| e.into_inner());
        let rtxn = self.inner.env.read_txn().map_err(StorageError::backend)?;
        let iter = self
            .inner
            .db
            .prefix_iter(&rtxn, prefix)
            .map_err(StorageError::backend)?;
        iter.map(|item| {
            item.map(|(k, _)| k.to_string())
                .map_err(StorageError::backend)
        })
        .collect()
    }
}

enum TxnError {
    MapFull,
    Other(StorageError),
}

impl From<heed::Error> for TxnError {
    fn from(err: heed::Error) -> Self {
        match err {
            heed::Error::Mdb(MdbError::MapFull) => Self::MapFull,
            other => Self::Other(StorageError::backend(other)),
        }
    }
}

impl From<StorageError> for TxnError {
    fn from(err: StorageError) -> Self {
        Self::Other(err)
    }
}

async fn blocking<T, F>(f: F) -> Result<T>
where
    F: FnOnce() -> Result<T> + Send + 'static,
    T: Send + 'static,
{
    tokio::task::spawn_blocking(f)
        .await
        .map_err(StorageError::backend)?
}

#[async_trait]
impl Storage for LmdbStorage {
    async fn get(&self, key: &str) -> Result<Option<Bytes>> {
        let this = self.clone();
        let keys = vec![key.to_string()];
        let mut values = blocking(move || this.get_many_sync(&keys)).await?;
        Ok(values.pop().flatten())
    }

    async fn get_many(&self, keys: &[String]) -> Result<Vec<Option<Bytes>>> {
        let this = self.clone();
        let keys = keys.to_vec();
        blocking(move || this.get_many_sync(&keys)).await
    }

    async fn put_many(&self, items: Vec<(String, Bytes, PutMode)>) -> Result<()> {
        let this = self.clone();
        blocking(move || {
            this.write_with(|wtxn, db| {
                for (key, value, mode) in &items {
                    if *mode == PutMode::CreateNew && db.get(wtxn, key)?.is_some() {
                        return Err(StorageError::AlreadyExists(key.clone()).into());
                    }
                    db.put(wtxn, key, value)?;
                }
                Ok(())
            })
        })
        .await
    }

    fn values_pin_storage(&self) -> bool {
        true
    }

    fn prefers_batched_writes(&self) -> bool {
        true
    }

    async fn put(&self, key: &str, value: Bytes, mode: PutMode) -> Result<()> {
        let this = self.clone();
        let key = key.to_string();
        blocking(move || {
            this.write_with(|wtxn, db| {
                if mode == PutMode::CreateNew && db.get(wtxn, &key)?.is_some() {
                    return Err(StorageError::AlreadyExists(key.clone()).into());
                }
                Ok(db.put(wtxn, &key, &value)?)
            })
        })
        .await
    }

    async fn delete(&self, key: &str) -> Result<()> {
        let keys = vec![key.to_string()];
        self.delete_many(&keys).await
    }

    async fn delete_many(&self, keys: &[String]) -> Result<()> {
        let this = self.clone();
        let keys = keys.to_vec();
        blocking(move || {
            this.write_with(|wtxn, db| {
                for key in &keys {
                    db.delete(wtxn, key)?;
                }
                Ok(())
            })
        })
        .await
    }

    async fn list(&self, prefix: &str) -> Result<Vec<String>> {
        let this = self.clone();
        let prefix = prefix.to_string();
        blocking(move || this.list_sync(&prefix)).await
    }

    fn describe(&self) -> String {
        format!("lmdb://{}", self.path.display())
    }
}
