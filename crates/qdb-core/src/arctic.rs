use std::sync::Arc;

use qdb_storage::{PutMode, Storage, StorageError};

use crate::error::{QdbError, Result};
use crate::keys::{self, LibraryKeys, REGISTRY_PREFIX};
use crate::library::{Library, MetaCache};
use crate::model::{
    BASE_FORMAT_VERSION, LibraryConfig, LibraryOptions, SYMBOL_MANIFEST_FORMAT_VERSION,
    check_format, from_json, to_json,
};

/// Entry point: a storage location holding any number of libraries.
#[derive(Debug, Clone)]
pub struct Arctic {
    storage: Arc<dyn Storage>,
    meta_cache: Arc<MetaCache>,
}

impl Arctic {
    /// Connect using a storage URI such as `lmdb:///data/qdb` or `s3://bucket/prefix`.
    pub fn open(uri: &str) -> Result<Self> {
        Ok(Self::with_storage(qdb_storage::open(uri)?))
    }

    pub fn with_storage(storage: Arc<dyn Storage>) -> Self {
        Self {
            storage,
            meta_cache: Arc::new(MetaCache::default()),
        }
    }

    pub fn storage(&self) -> &Arc<dyn Storage> {
        &self.storage
    }

    fn validate_library_name(name: &str) -> Result<()> {
        keys::validate_name("library", name)?;
        if name == "_qdb" {
            return Err(QdbError::invalid("library name '_qdb' is reserved"));
        }
        Ok(())
    }

    pub async fn create_library(&self, name: &str, options: LibraryOptions) -> Result<Library> {
        Self::validate_library_name(name)?;
        options.validate()?;
        let format_version = if self.storage.is_remote() {
            SYMBOL_MANIFEST_FORMAT_VERSION
        } else {
            BASE_FORMAT_VERSION
        };
        let config = LibraryConfig {
            format_version,
            name: name.to_string(),
            options: options.clone(),
        };
        match self
            .storage
            .put(
                &LibraryKeys::config_key(name),
                to_json(&config),
                PutMode::CreateNew,
            )
            .await
        {
            Ok(()) => Ok(Library::new(
                self.storage.clone(),
                name.to_string(),
                options,
                format_version,
                self.meta_cache.clone(),
            )),
            Err(StorageError::AlreadyExists(_)) => Err(QdbError::LibraryExists(name.to_string())),
            Err(e) => Err(e.into()),
        }
    }

    pub async fn get_library(&self, name: &str) -> Result<Library> {
        let key = LibraryKeys::config_key(name);
        let bytes = self
            .storage
            .get(&key)
            .await?
            .ok_or_else(|| QdbError::LibraryNotFound(name.to_string()))?;
        let config: LibraryConfig = from_json(&key, &bytes)?;
        check_format(&key, config.format_version)?;
        Ok(Library::new(
            self.storage.clone(),
            config.name,
            config.options,
            config.format_version,
            self.meta_cache.clone(),
        ))
    }

    /// Get a library, creating it with `options` if it does not exist.
    pub async fn get_or_create_library(
        &self,
        name: &str,
        options: LibraryOptions,
    ) -> Result<Library> {
        match self.get_library(name).await {
            Err(QdbError::LibraryNotFound(_)) => match self.create_library(name, options).await {
                Err(QdbError::LibraryExists(_)) => self.get_library(name).await,
                other => other,
            },
            other => other,
        }
    }

    pub async fn has_library(&self, name: &str) -> Result<bool> {
        Ok(self
            .storage
            .get(&LibraryKeys::config_key(name))
            .await?
            .is_some())
    }

    pub async fn list_libraries(&self) -> Result<Vec<String>> {
        let keys = self.storage.list(REGISTRY_PREFIX).await?;
        let mut names: Vec<String> = keys.iter().filter_map(|k| keys::name_from_key(k)).collect();
        names.sort();
        Ok(names)
    }

    /// Delete a library and all of its data. Deleting a missing library is a no-op.
    pub async fn delete_library(&self, name: &str) -> Result<()> {
        Self::validate_library_name(name)?;
        // Unregister first so a half-deleted library is never visible.
        self.storage.delete(&LibraryKeys::config_key(name)).await?;
        let keys = self
            .storage
            .list(&LibraryKeys::new(name).root_prefix())
            .await?;
        self.storage.delete_many(&keys).await?;
        Ok(())
    }
}
