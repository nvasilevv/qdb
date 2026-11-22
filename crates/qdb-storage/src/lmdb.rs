use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock, Weak};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use bytes::Bytes;
use heed::types::{Bytes as RawBytes, Str};
use heed::{CommitOrAbort, Database, Env, EnvOpenOptions, MdbError, RoTxn, WithoutTls};

use crate::{PutMode, Result, Storage, StorageError, WriteValue};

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

    /// Run a write transaction, growing the map when it is full. `bytes` is roughly how much
    /// the transaction writes, so the map can grow enough in one step.
    fn write_with<F>(&self, bytes: usize, op: F) -> Result<()>
    where
        F: Fn(&mut heed::RwTxn<'_>, &Database<'static, Str, RawBytes>) -> Result<(), TxnError>,
    {
        loop {
            let (observed_map_size, attempt) = {
                let _guard = self
                    .inner
                    .resize_lock
                    .read()
                    .unwrap_or_else(|e| e.into_inner());
                let observed = self.inner.env.info().map_size;
                let mut wtxn = self.inner.env.write_txn().map_err(StorageError::backend)?;
                let res = op(&mut wtxn, &self.inner.db)
                    .and_then(|()| wtxn.commit().map_err(TxnError::from));
                (observed, res)
            };
            match attempt {
                Ok(()) => return Ok(()),
                Err(TxnError::MapFull) => self.grow(observed_map_size, bytes)?,
                Err(TxnError::Other(e)) => return Err(e),
            }
        }
    }

    /// Grow the map to at least double its size and at least `2 * bytes` more, so one resize
    /// usually suffices (each resize needs a moment with no values held).
    fn grow(&self, observed_map_size: usize, bytes: usize) -> Result<()> {
        let _guard = self
            .inner
            .resize_lock
            .write()
            .unwrap_or_else(|e| e.into_inner());
        let old = self.inner.env.info().map_size;
        if old > observed_map_size {
            // Another writer already grew the map after our failed attempt; retry with it.
            return Ok(());
        }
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
        // LMDB requires a multiple of the page size; 1 MiB is a multiple of every page size.
        const ALIGN: usize = 1 << 20;
        let new_size = old
            .saturating_mul(2)
            .max(old.saturating_add(bytes.saturating_mul(2)))
            .div_ceil(ALIGN)
            .saturating_mul(ALIGN);
        // SAFETY: the exclusive lock blocks new transactions and no read is pinned.
        unsafe { self.inner.env.resize(new_size) }.map_err(StorageError::backend)
    }

    /// A shared hold on the resize lock. Without `wait`, returns `None` instead of blocking
    /// while a resize holds it (callers on async workers then retry on the blocking pool).
    fn read_guard(&self, wait: bool) -> Option<std::sync::RwLockReadGuard<'_, ()>> {
        if wait {
            return Some(
                self.inner
                    .resize_lock
                    .read()
                    .unwrap_or_else(|e| e.into_inner()),
            );
        }
        match self.inner.resize_lock.try_read() {
            Ok(guard) => Some(guard),
            Err(std::sync::TryLockError::Poisoned(e)) => Some(e.into_inner()),
            Err(std::sync::TryLockError::WouldBlock) => None,
        }
    }

    fn pin_txn(&self, wait: bool) -> Result<Option<Arc<PinnedTxn>>> {
        let Some(_guard) = self.read_guard(wait) else {
            return Ok(None);
        };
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
        Ok(Some(Arc::new(pinned)))
    }

    fn get_many_sync(&self, keys: &[String], wait: bool) -> Result<Option<Vec<Option<Bytes>>>> {
        let Some(pinned) = self.pin_txn(wait)? else {
            return Ok(None);
        };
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
            .collect::<Result<Vec<_>>>()
            .map(Some)
    }

    fn list_sync(&self, prefix: &str, wait: bool) -> Result<Option<Vec<String>>> {
        // Hold off map resizes while iterating over the memory map.
        let Some(_guard) = self.read_guard(wait) else {
            return Ok(None);
        };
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
        .collect::<Result<Vec<_>>>()
        .map(Some)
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
    // Reads run inline: they are lookups in the memory map (no copying, since values are
    // returned zero-copy), far cheaper than a hop to the blocking pool. Writes, which sync to
    // disk, go through the blocking pool.
    async fn get(&self, key: &str) -> Result<Option<Bytes>> {
        let mut values = self.get_many(&[key.to_string()]).await?;
        Ok(values.pop().flatten())
    }

    async fn get_many(&self, keys: &[String]) -> Result<Vec<Option<Bytes>>> {
        if keys.is_empty() {
            return Ok(Vec::new());
        }
        if let Some(values) = self.get_many_sync(keys, false)? {
            return Ok(values);
        }
        // A map resize is in progress: wait for it off the async worker.
        let this = self.clone();
        let keys = keys.to_vec();
        blocking(move || {
            Ok(this
                .get_many_sync(&keys, true)?
                .expect("waited for the lock"))
        })
        .await
    }

    async fn put_many(&self, items: Vec<(String, Bytes, PutMode)>) -> Result<()> {
        let this = self.clone();
        let bytes = items.iter().map(|(k, v, _)| k.len() + v.len()).sum();
        blocking(move || {
            this.write_with(bytes, |wtxn, db| {
                for (key, value, mode) in &items {
                    if *mode != PutMode::Overwrite && mode.conflicts(db.get(wtxn, key)?, value) {
                        return Err(StorageError::AlreadyExists(key.clone()).into());
                    }
                    db.put(wtxn, key, value)?;
                }
                Ok(())
            })
        })
        .await
    }

    async fn put_values(&self, items: Vec<(String, WriteValue, PutMode)>) -> Result<()> {
        let this = self.clone();
        let bytes = items.iter().map(|(k, v, _)| k.len() + v.len()).sum();
        blocking(move || {
            this.write_with(bytes, |wtxn, db| {
                for (key, value, mode) in &items {
                    match value {
                        WriteValue::Bytes(bytes) => {
                            if *mode != PutMode::Overwrite
                                && mode.conflicts(db.get(wtxn, key)?, bytes)
                            {
                                return Err(StorageError::AlreadyExists(key.clone()).into());
                            }
                            db.put(wtxn, key, bytes)?;
                        }
                        WriteValue::Stream { len, write } => {
                            if *mode != PutMode::Overwrite {
                                let bytes = value.to_bytes().map_err(StorageError::backend)?;
                                if mode.conflicts(db.get(wtxn, key)?, &bytes) {
                                    return Err(StorageError::AlreadyExists(key.clone()).into());
                                }
                                db.put(wtxn, key, &bytes)?;
                            } else {
                                let expected = *len;
                                db.put_reserved(wtxn, key, expected, |reserved| {
                                    struct Counting<'a, W: ?Sized> {
                                        inner: &'a mut W,
                                        written: usize,
                                    }
                                    impl<W: std::io::Write + ?Sized> std::io::Write for Counting<'_, W> {
                                        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                                            let n = self.inner.write(buf)?;
                                            self.written += n;
                                            Ok(n)
                                        }
                                        fn flush(&mut self) -> std::io::Result<()> {
                                            self.inner.flush()
                                        }
                                    }
                                    let mut cw = Counting {
                                        inner: reserved,
                                        written: 0,
                                    };
                                    write(&mut cw)?;
                                    if cw.written != expected {
                                        return Err(std::io::Error::new(
                                            std::io::ErrorKind::InvalidData,
                                            format!(
                                                "streaming writer produced {} bytes, expected {expected}",
                                                cw.written
                                            ),
                                        ));
                                    }
                                    Ok(())
                                })?;
                            }
                        }
                    }
                }
                Ok(())
            })
        })
        .await
    }

    fn supports_streaming_writes(&self) -> bool {
        true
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
        let bytes = key.len() + value.len();
        blocking(move || {
            this.write_with(bytes, |wtxn, db| {
                if mode != PutMode::Overwrite && mode.conflicts(db.get(wtxn, &key)?, &value) {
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
            this.write_with(0, |wtxn, db| {
                for key in &keys {
                    db.delete(wtxn, key)?;
                }
                Ok(())
            })
        })
        .await
    }

    async fn list(&self, prefix: &str) -> Result<Vec<String>> {
        if let Some(keys) = self.list_sync(prefix, false)? {
            return Ok(keys);
        }
        let this = self.clone();
        let prefix = prefix.to_string();
        blocking(move || Ok(this.list_sync(&prefix, true)?.expect("waited for the lock"))).await
    }

    fn describe(&self) -> String {
        format!("lmdb://{}", self.path.display())
    }
}
