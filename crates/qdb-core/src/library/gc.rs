use std::collections::HashSet;

use qdb_storage::{PutMode, StorageError};

use crate::error::{QdbError, Result};
use crate::keys;
use crate::model::{BASE_FORMAT_VERSION, SnapshotRecord, VersionRecord, to_json};

use super::{AsOf, Library, SnapshotInfo, SnapshotOptions, VersionListing, now_ns};

impl Library {
    // ---------------------------------------------------------------- listing

    pub async fn list_symbols(&self) -> Result<Vec<String>> {
        let keys = self.storage.list(&self.keys.symbols_prefix()).await?;
        let mut symbols: Vec<String> = keys.iter().filter_map(|k| keys::name_from_key(k)).collect();
        symbols.sort();
        Ok(symbols)
    }

    pub async fn has_symbol(&self, symbol: &str) -> Result<bool> {
        Ok(!self.version_numbers(symbol).await?.is_empty())
    }

    /// Live versions, newest first, for one symbol or all of them.
    pub async fn list_versions(&self, symbol: Option<&str>) -> Result<Vec<VersionListing>> {
        let symbols = match symbol {
            Some(s) => vec![s.to_string()],
            None => self.list_symbols().await?,
        };
        let snapshots = self.all_snapshots().await?;
        let mut out = Vec::new();
        for symbol in symbols {
            let numbers = self.version_numbers(&symbol).await?;
            for record in self
                .load_versions(&symbol, &numbers)
                .await?
                .into_iter()
                .rev()
            {
                let in_snapshots = snapshots
                    .iter()
                    .filter(|s| {
                        s.versions
                            .iter()
                            .any(|v| v.symbol == symbol && v.version == record.version)
                    })
                    .map(|s| s.name.clone())
                    .collect();
                out.push(VersionListing {
                    symbol: symbol.clone(),
                    version: record.version,
                    created_ns: record.created_ns,
                    snapshots: in_snapshots,
                });
            }
        }
        Ok(out)
    }

    // ---------------------------------------------------------------- deletion

    /// Every object key reachable from these versions.
    async fn reachable(&self, records: &[VersionRecord]) -> Result<HashSet<String>> {
        let index_keys: HashSet<&str> = records.iter().map(|r| r.index_key.as_str()).collect();
        let mut out = HashSet::new();
        for key in index_keys {
            match self.load_index(key).await {
                Ok((index, _)) => {
                    out.insert(key.to_string());
                    out.extend(index.segments.into_iter().map(|s| s.key));
                }
                Err(QdbError::Corrupt { .. }) => {
                    out.insert(key.to_string());
                }
                Err(e) => return Err(e),
            }
        }
        Ok(out)
    }

    /// Delete version records and any data no longer reachable from live versions or snapshots.
    async fn remove_versions(&self, symbol: &str, removed: Vec<VersionRecord>) -> Result<()> {
        if removed.is_empty() {
            return Ok(());
        }
        let removed_numbers: HashSet<u64> = removed.iter().map(|r| r.version).collect();
        let remaining_numbers: Vec<u64> = self
            .version_numbers(symbol)
            .await?
            .into_iter()
            .filter(|v| !removed_numbers.contains(v))
            .collect();
        let mut retained = self.load_versions(symbol, &remaining_numbers).await?;
        for snapshot in self.all_snapshots().await? {
            retained.extend(snapshot.versions.into_iter().filter(|v| v.symbol == symbol));
        }
        // Work out the garbage before deleting anything: if a retained index cannot be read
        // (for example one written by a newer QDB), nothing is removed.
        let garbage = self.unreachable(&removed, &retained).await?;
        let version_keys: Vec<String> = removed
            .iter()
            .map(|r| self.keys.version(symbol, r.version))
            .collect();
        self.storage.delete_many(&version_keys).await?;
        if self.version_numbers(symbol).await?.is_empty() {
            self.storage.delete(&self.keys.symbol(symbol)).await?;
        }
        self.storage.delete_many(&garbage).await?;
        Ok(())
    }

    /// Keys reachable from `removed` but not from `retained`, sorted.
    async fn unreachable(
        &self,
        removed: &[VersionRecord],
        retained: &[VersionRecord],
    ) -> Result<Vec<String>> {
        let keep = self.reachable(retained).await?;
        let mut garbage: Vec<String> = self
            .reachable(removed)
            .await?
            .into_iter()
            .filter(|k| !keep.contains(k))
            .collect();
        garbage.sort();
        Ok(garbage)
    }

    /// Delete a symbol (all live versions). Versions captured in snapshots stay readable
    /// through those snapshots.
    pub async fn delete(&self, symbol: &str) -> Result<()> {
        let numbers = self.version_numbers(symbol).await?;
        if numbers.is_empty() {
            return Err(QdbError::SymbolNotFound(symbol.to_string()));
        }
        self.storage.delete(&self.keys.symbol(symbol)).await?;
        let records = self.load_versions(symbol, &numbers).await?;
        self.remove_versions(symbol, records).await
    }

    pub async fn delete_versions(&self, symbol: &str, versions: &[u64]) -> Result<()> {
        let mut records = Vec::with_capacity(versions.len());
        for &v in versions {
            records.push(self.load_version(symbol, v).await?.ok_or_else(|| {
                QdbError::VersionNotFound {
                    symbol: symbol.to_string(),
                    as_of: AsOf::Version(v).to_string(),
                }
            })?);
        }
        self.remove_versions(symbol, records).await
    }

    /// Delete every version except the latest.
    pub async fn prune_previous_versions(&self, symbol: &str) -> Result<()> {
        let numbers = self.version_numbers(symbol).await?;
        let Some((_, older)) = numbers.split_last() else {
            return Err(QdbError::SymbolNotFound(symbol.to_string()));
        };
        let records = self.load_versions(symbol, older).await?;
        self.remove_versions(symbol, records).await
    }

    // ---------------------------------------------------------------- snapshots

    pub async fn snapshot(&self, name: &str, options: SnapshotOptions) -> Result<()> {
        keys::validate_name("snapshot", name)?;
        let mut symbols = match options.symbols {
            Some(s) => s,
            None => self.list_symbols().await?,
        };
        symbols.retain(|s| !options.skip_symbols.contains(s));
        let mut versions = Vec::with_capacity(symbols.len());
        for symbol in &symbols {
            let record = match options.versions.get(symbol) {
                Some(&v) => Some(self.resolve(symbol, &AsOf::Version(v)).await?),
                None => self.latest(symbol).await?,
            };
            match record {
                Some(r) => versions.push(r),
                None if options.versions.contains_key(symbol) => {
                    return Err(QdbError::SymbolNotFound(symbol.clone()));
                }
                None => {}
            }
        }
        let record = SnapshotRecord {
            format_version: BASE_FORMAT_VERSION,
            name: name.to_string(),
            created_ns: now_ns(),
            metadata: options.metadata,
            versions,
        };
        match self
            .storage
            .put(
                &self.keys.snapshot(name),
                to_json(&record),
                // The record carries its creation time, so identical bytes in place are
                // this write's own earlier attempt.
                PutMode::CreateIdempotent,
            )
            .await
        {
            Ok(()) => Ok(()),
            Err(StorageError::AlreadyExists(_)) => Err(QdbError::SnapshotExists(name.to_string())),
            Err(e) => Err(e.into()),
        }
    }

    pub async fn list_snapshots(&self) -> Result<Vec<SnapshotInfo>> {
        let mut out: Vec<SnapshotInfo> = self
            .all_snapshots()
            .await?
            .into_iter()
            .map(|s| SnapshotInfo {
                symbols: s
                    .versions
                    .iter()
                    .map(|v| (v.symbol.clone(), v.version))
                    .collect(),
                name: s.name,
                created_ns: s.created_ns,
                metadata: s.metadata,
            })
            .collect();
        out.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(out)
    }

    pub async fn delete_snapshot(&self, name: &str) -> Result<()> {
        let snapshot = self.load_snapshot(name).await?;
        let others: Vec<SnapshotRecord> = self
            .all_snapshots()
            .await?
            .into_iter()
            .filter(|s| s.name != name)
            .collect();
        let symbols: HashSet<&str> = snapshot
            .versions
            .iter()
            .map(|v| v.symbol.as_str())
            .collect();
        // Work out the garbage first so a failure leaves the snapshot in place.
        let mut garbage = Vec::new();
        for symbol in symbols {
            let removed: Vec<VersionRecord> = snapshot
                .versions
                .iter()
                .filter(|v| v.symbol == symbol)
                .cloned()
                .collect();
            let numbers = self.version_numbers(symbol).await?;
            let mut retained = self.load_versions(symbol, &numbers).await?;
            for other in &others {
                retained.extend(
                    other
                        .versions
                        .iter()
                        .filter(|v| v.symbol == symbol)
                        .cloned(),
                );
            }
            garbage.extend(self.unreachable(&removed, &retained).await?);
        }
        self.storage.delete(&self.keys.snapshot(name)).await?;
        self.storage.delete_many(&garbage).await?;
        Ok(())
    }
}
