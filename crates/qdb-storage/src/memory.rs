use std::collections::BTreeMap;
use std::sync::{Arc, RwLock};

use async_trait::async_trait;
use bytes::Bytes;

use crate::{PutMode, Result, Storage, StorageError};

/// Process-local storage. Cloning shares the same underlying map.
#[derive(Debug, Clone, Default)]
pub struct MemoryStorage {
    objects: Arc<RwLock<BTreeMap<String, Bytes>>>,
}

impl MemoryStorage {
    pub fn new() -> Self {
        Self::default()
    }

    fn read(&self) -> std::sync::RwLockReadGuard<'_, BTreeMap<String, Bytes>> {
        self.objects.read().unwrap_or_else(|e| e.into_inner())
    }

    fn write(&self) -> std::sync::RwLockWriteGuard<'_, BTreeMap<String, Bytes>> {
        self.objects.write().unwrap_or_else(|e| e.into_inner())
    }
}

#[async_trait]
impl Storage for MemoryStorage {
    async fn get(&self, key: &str) -> Result<Option<Bytes>> {
        Ok(self.read().get(key).cloned())
    }

    async fn put(&self, key: &str, value: Bytes, mode: PutMode) -> Result<()> {
        let mut objects = self.write();
        if mode.conflicts(objects.get(key).map(|v| &v[..]), &value) {
            return Err(StorageError::AlreadyExists(key.to_string()));
        }
        objects.insert(key.to_string(), value);
        Ok(())
    }

    async fn put_many(&self, items: Vec<(String, Bytes, PutMode)>) -> Result<()> {
        let mut objects = self.write();
        for (key, value, mode) in &items {
            if mode.conflicts(objects.get(key).map(|v| &v[..]), value) {
                return Err(StorageError::AlreadyExists(key.clone()));
            }
        }
        for (key, value, _) in items {
            objects.insert(key, value);
        }
        Ok(())
    }

    fn prefers_batched_writes(&self) -> bool {
        true
    }

    async fn delete(&self, key: &str) -> Result<()> {
        self.write().remove(key);
        Ok(())
    }

    async fn list(&self, prefix: &str) -> Result<Vec<String>> {
        Ok(self
            .read()
            .range(prefix.to_string()..)
            .take_while(|(k, _)| k.starts_with(prefix))
            .map(|(k, _)| k.clone())
            .collect())
    }

    fn describe(&self) -> String {
        "mem://".to_string()
    }
}
