use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, RwLock, Weak};

use async_trait::async_trait;
use bytes::Bytes;
use heed::types::{Bytes as RawBytes, Str};
use heed::{CommitOrAbort, Database, Env, EnvOpenOptions, MdbError, WithoutTls};

use crate::{PutMode, Result, Storage, StorageError};

// Windows allocates the whole map on disk up front, so start small there; the map doubles
// automatically when full.
#[cfg(windows)]
pub const DEFAULT_MAP_SIZE: usize = 64 << 20;
#[cfg(not(windows))]
pub const DEFAULT_MAP_SIZE: usize = 64 << 30;

struct LmdbInner {
    env: Env<WithoutTls>,
    db: Database<'static, Str, RawBytes>,
    // Writers take this shared; a map resize takes it exclusively (no open transactions allowed).
    resize_lock: RwLock<()>,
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
            .max_dbs(1);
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
        let new_size = self.inner.env.info().map_size.saturating_mul(2);
        // SAFETY: the exclusive lock ensures no write transaction is open in this process.
        unsafe { self.inner.env.resize(new_size) }.map_err(StorageError::backend)
    }

    fn get_sync(&self, key: &str) -> Result<Option<Bytes>> {
        let rtxn = self.inner.env.read_txn().map_err(StorageError::backend)?;
        let value = self
            .inner
            .db
            .get(&rtxn, key)
            .map_err(StorageError::backend)?;
        Ok(value.map(Bytes::copy_from_slice))
    }

    fn list_sync(&self, prefix: &str) -> Result<Vec<String>> {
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
        let key = key.to_string();
        blocking(move || this.get_sync(&key)).await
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
