use std::collections::HashSet;
use std::sync::Arc;

use futures::{StreamExt, TryStreamExt};
use qdb_storage::{ListEntry, PutMode, StorageError};

use crate::error::{QdbError, Result};
use crate::keys::{self, SymbolKeyKind};
use crate::model::{
    BASE_FORMAT_VERSION, SYMBOL_MANIFEST_FORMAT_VERSION, SnapshotRecord, SymbolListManifest,
    VersionRecord, check_format, to_json,
};

use super::{
    AsOf, CachedSymbolManifest, Library, SnapshotInfo, SnapshotOptions, VersionListing, now_ns,
};

/// Compact uncompacted symbol delta objects into `{lib}/symbols/.m` once at least this many
/// accumulate on a remote object store.
const SYMBOL_COMPACT_THRESHOLD: usize = 32;
/// Age after which an orphaned `~p/{ts}_{uuid}` pending-delete marker (left by a crashed deleter)
/// is safe to reap on a subsequent delete after `~d` is bumped.
const STALE_PENDING_DELETE_SECS: u64 = 300;

impl Library {
    // ---------------------------------------------------------------- listing

    async fn load_symbol_manifest(
        &self,
        entry: &ListEntry,
    ) -> Result<Option<Arc<CachedSymbolManifest>>> {
        if self.storage.is_remote()
            && let Some(cached) = self.meta_cache.get_symbol_manifest(entry)
        {
            return Ok(Some(cached));
        }
        let Some((bytes, get_etag, get_version)) = self.storage.get_with_meta(&entry.key).await?
        else {
            return Ok(None);
        };
        let manifest: SymbolListManifest = crate::model::from_json(&entry.key, &bytes)?;
        check_format(&entry.key, manifest.format_version)?;
        let cached = Arc::new(CachedSymbolManifest {
            symbols: Arc::new(manifest.symbols),
            cas_etag: get_etag.or_else(|| entry.etag.clone()),
            cas_version: get_version.or_else(|| entry.version.clone()),
        });
        if self.storage.is_remote() {
            self.meta_cache.put_symbol_manifest(entry, cached.clone());
        }
        Ok(Some(cached))
    }

    pub async fn list_symbols(&self) -> Result<Vec<String>> {
        if !self.uses_v5_layout() {
            let keys = self.storage.list(&self.keys.symbols_prefix()).await?;
            let mut symbols: Vec<String> =
                keys.iter().filter_map(|k| keys::name_from_key(k)).collect();
            symbols.sort();
            return Ok(symbols);
        }

        let prefix = self.keys.symbols_prefix();
        let entries = self.storage.list_entries(&prefix).await?;
        let mut manifest_entry: Option<ListEntry> = None;
        let mut add_syms: Vec<String> = Vec::new();
        let mut legacy_syms: HashSet<String> = HashSet::new();
        let mut tombstone_syms: HashSet<String> = HashSet::new();
        let mut add_delta_keys: Vec<String> = Vec::new();
        let mut tombstone_delta_keys: Vec<String> = Vec::new();

        for entry in entries {
            match keys::parse_symbol_entry(&prefix, &entry.key) {
                SymbolKeyKind::Manifest => manifest_entry = Some(entry),
                SymbolKeyKind::Add(sym) => {
                    add_syms.push(sym);
                    add_delta_keys.push(entry.key);
                }
                SymbolKeyKind::Tombstone(sym) => {
                    tombstone_syms.insert(sym);
                    tombstone_delta_keys.push(entry.key);
                }
                SymbolKeyKind::Symbol(sym) => {
                    legacy_syms.insert(sym.clone());
                    add_syms.push(sym);
                    add_delta_keys.push(entry.key);
                }
                SymbolKeyKind::Other => {}
            }
        }

        let manifest_data = match manifest_entry.as_ref() {
            Some(entry) => self.load_symbol_manifest(entry).await?,
            None => None,
        };
        let total_deltas = add_delta_keys.len() + tombstone_delta_keys.len();

        // Fast path: already compacted with no pending deltas.
        if total_deltas == 0 {
            return Ok(manifest_data.map_or_else(Vec::new, |m| (*m.symbols).clone()));
        }

        let manifest_set: HashSet<&str> = manifest_data
            .as_ref()
            .map(|m| m.symbols.iter().map(String::as_str).collect())
            .unwrap_or_default();

        let mut live: HashSet<String> = HashSet::with_capacity(manifest_set.len() + add_syms.len());
        if let Some(m) = &manifest_data {
            live.extend(m.symbols.iter().cloned());
        }
        let unique_new_adds: Vec<String> = {
            let mut seen = HashSet::new();
            add_syms
                .iter()
                .filter(|s| {
                    !manifest_set.contains(s.as_str())
                        && !tombstone_syms.contains(*s)
                        && seen.insert((*s).clone())
                })
                .cloned()
                .collect()
        };
        live.extend(add_syms);

        // Ground-truth check every tombstoned symbol against `{lib}/versions/{sym}/`: if live
        // versions exist (e.g. deleted then re-created), keep/include it; otherwise drop it.
        let mut dropped_legacy: Vec<String> = Vec::new();
        if !tombstone_syms.is_empty() {
            let checks = tombstone_syms.into_iter().map(|sym| async move {
                let exists = self.has_symbol(&sym).await?;
                Ok::<_, QdbError>((sym, exists))
            });
            let mut stream =
                futures::stream::iter(checks).buffer_unordered(self.storage.read_concurrency());
            while let Some((sym, exists)) = stream.try_next().await? {
                if exists {
                    live.insert(sym);
                } else {
                    if legacy_syms.contains(&sym) {
                        dropped_legacy.push(sym.clone());
                    }
                    live.remove(&sym);
                }
            }
        }

        let has_tombstones = !tombstone_delta_keys.is_empty();
        // Best-effort lazy compaction on remote stores: never fail a read-only caller or surface
        // transient write errors once `symbols` has been computed.
        let should_compact = self.storage.is_remote()
            && self.meta_cache.can_compact(&self.name)
            && (total_deltas >= SYMBOL_COMPACT_THRESHOLD
                || (manifest_entry.is_some() && has_tombstones));

        // Before writing a compacted manifest, verify newly added symbols (not yet in the
        // manifest) against `{lib}/versions/{sym}/` so a stale `.a/` marker observed across
        // concurrent compaction pages can never resurrect a deleted symbol into `.m`.
        if should_compact && !unique_new_adds.is_empty() {
            let checks = unique_new_adds.into_iter().map(|sym| async move {
                let exists = self.has_symbol(&sym).await?;
                Ok::<_, QdbError>((sym, exists))
            });
            let mut stream =
                futures::stream::iter(checks).buffer_unordered(self.storage.read_concurrency());
            while let Some((sym, exists)) = stream.try_next().await? {
                if !exists {
                    if legacy_syms.contains(&sym) {
                        dropped_legacy.push(sym.clone());
                    }
                    live.remove(&sym);
                }
            }
        }

        let mut symbols: Vec<String> = live.into_iter().collect();
        symbols.sort();

        if should_compact {
            let manifest = SymbolListManifest {
                format_version: SYMBOL_MANIFEST_FORMAT_VERSION,
                nonce: uuid::Uuid::new_v4().simple().to_string(),
                symbols: symbols.clone(),
            };
            let manifest_key = self.keys.symbol_manifest();
            let payload = to_json(&manifest);
            let committed = match manifest_entry.as_ref() {
                None => match self
                    .storage
                    .put(&manifest_key, payload, PutMode::CreateNew)
                    .await
                {
                    Ok(()) => true,
                    Err(StorageError::AlreadyExists(_)) => false,
                    Err(_) => {
                        self.meta_cache.record_compact_failure(&self.name);
                        false
                    }
                },
                Some(entry) => {
                    let cas_etag = manifest_data
                        .as_ref()
                        .and_then(|m| m.cas_etag.as_deref())
                        .or(entry.etag.as_deref());
                    let cas_version = manifest_data
                        .as_ref()
                        .and_then(|m| m.cas_version.as_deref())
                        .or(entry.version.as_deref());
                    if cas_etag.is_some() || cas_version.is_some() {
                        match self
                            .storage
                            .put_if_match(&manifest_key, payload, cas_etag, cas_version)
                            .await
                        {
                            Ok(ok) => ok,
                            Err(_) => {
                                self.meta_cache.record_compact_failure(&self.name);
                                false
                            }
                        }
                    } else {
                        false
                    }
                }
            };
            if committed {
                // Delete add markers BEFORE tombstones and skip deleting tombstones if deleting
                // add markers fails, so a partial delete never leaves a stale `.a/` marker
                // without its `.d/` tombstone.
                let adds_ok = if add_delta_keys.is_empty() {
                    true
                } else {
                    match self.storage.delete_many(&add_delta_keys).await {
                        Ok(()) => true,
                        Err(_) => {
                            self.meta_cache.record_compact_failure(&self.name);
                            false
                        }
                    }
                };
                if adds_ok
                    && !tombstone_delta_keys.is_empty()
                    && self
                        .storage
                        .delete_many(&tombstone_delta_keys)
                        .await
                        .is_err()
                {
                    self.meta_cache.record_compact_failure(&self.name);
                }
                // Re-verify any dropped symbol whose legacy fixed-name marker (`symbols/{sym}`)
                // was deleted; unique v5 `.a/{sym}/{uuid}` markers cannot collide with newer
                // writes.
                for sym in dropped_legacy {
                    if matches!(self.has_symbol(&sym).await, Ok(true)) {
                        let _ = self
                            .storage
                            .put(
                                &self.keys.symbol_add(&sym),
                                bytes::Bytes::new(),
                                PutMode::Overwrite,
                            )
                            .await;
                    }
                }
            }
        }

        Ok(symbols)
    }

    pub async fn has_symbol(&self, symbol: &str) -> Result<bool> {
        Ok(!self.version_numbers(symbol).await?.is_empty())
    }

    /// Live versions, newest first, for one symbol or all of them.
    pub async fn list_versions(&self, symbol: Option<&str>) -> Result<Vec<VersionListing>> {
        if let Some(s) = symbol {
            let (snapshots, entries) =
                tokio::try_join!(self.all_snapshots_arc(), self.version_entries(s))?;
            let records = self.load_versions_from_entries_arc(&entries).await?;
            return Ok(version_listings(s, records, &snapshots));
        }
        let (snapshots, symbols) = tokio::try_join!(self.all_snapshots_arc(), self.list_symbols())?;
        // Parallelize per-symbol version listings up to `read_concurrency`, then load all cache
        // misses in one flat `get_many` so total in-flight GETs stay capped at `read_concurrency`.
        let empty = Arc::new(Vec::new());
        let mut entry_slots: Vec<Arc<Vec<(u64, ListEntry)>>> = vec![empty; symbols.len()];
        let list_fetches = symbols
            .clone()
            .into_iter()
            .enumerate()
            .map(|(idx, sym)| async move {
                let entries = self.version_entries(&sym).await?;
                Ok::<_, QdbError>((idx, entries))
            });
        let mut stream =
            futures::stream::iter(list_fetches).buffer_unordered(self.storage.read_concurrency());
        while let Some((idx, entries)) = stream.try_next().await? {
            entry_slots[idx] = entries;
        }
        let per_symbol_records = self.load_versions_batch_flat(&entry_slots).await?;
        let mut out = Vec::new();
        for (sym, records) in symbols.iter().zip(per_symbol_records) {
            out.extend(version_listings(sym, records, &snapshots));
        }
        Ok(out)
    }

    // ---------------------------------------------------------------- deletion

    /// Every object key reachable from these versions.
    async fn reachable(&self, records: &[VersionRecord]) -> Result<HashSet<String>> {
        let index_keys: HashSet<&str> = records.iter().map(|r| r.index_key.as_str()).collect();
        let mut out = HashSet::new();
        for key in index_keys {
            match self.load_index_arc(key).await {
                Ok((index, _)) => {
                    out.insert(key.to_string());
                    out.extend(index.segments.iter().map(|s| s.key.clone()));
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
        let v5_layout = self.uses_v5_layout();
        let now_secs = (now_ns().max(0) as u64) / 1_000_000_000;
        let pending_prefix = v5_layout.then(|| self.keys.version_delete_pending_prefix(symbol));
        let stale_pending: Vec<String> = if let Some(prefix) = &pending_prefix {
            self.storage
                .list(prefix)
                .await
                .unwrap_or_default()
                .into_iter()
                .filter(|k| {
                    keys::pending_delete_age_secs(prefix, k, now_secs)
                        .is_some_and(|age| age >= STALE_PENDING_DELETE_SECS)
                })
                .collect()
        } else {
            Vec::new()
        };
        let pending_key = if v5_layout {
            // Write a pre-emptive tombstone BEFORE deleting versions to shrink the crash window;
            // we also always write a post-delete tombstone below so a concurrent compaction
            // cannot clear this pre-emptive tombstone before `delete_many` finishes.
            if remaining_numbers.is_empty() {
                self.storage
                    .put(
                        &self.keys.symbol_tombstone(symbol),
                        bytes::Bytes::new(),
                        PutMode::Overwrite,
                    )
                    .await?;
            }
            // Write a timestamped pending-delete marker BEFORE deleting version records. Readers
            // seeing any key under `~p/` refuse to cache version lists, preventing phantom cached
            // versions even if this process crashes before bumping `~d`.
            let key = self.keys.version_delete_pending(symbol, now_secs);
            self.storage
                .put(&key, bytes::Bytes::new(), PutMode::Overwrite)
                .await?;
            Some(key)
        } else {
            None
        };
        self.storage.delete_many(&version_keys).await?;

        // Once the version records are deleted, finish metadata updates and always attempt to
        // reclaim unreachable data objects so a transient metadata error does not orphan data.
        let mut post_err: Option<QdbError> = None;
        if let Some(pending) = pending_key {
            let epoch_key = self.keys.version_delete_epoch(symbol);
            match self
                .storage
                .put(
                    &epoch_key,
                    bytes::Bytes::from(uuid::Uuid::new_v4().simple().to_string()),
                    PutMode::Overwrite,
                )
                .await
            {
                Ok(()) => {
                    if stale_pending.is_empty() {
                        let _ = self.storage.delete(&pending).await;
                    } else {
                        let mut to_del = stale_pending;
                        to_del.push(pending);
                        let _ = self.storage.delete_many(&to_del).await;
                    }
                }
                Err(e) => post_err = Some(e.into()),
            }
            self.meta_cache
                .invalidate_version_list(&self.keys.versions_prefix(symbol));
        }
        match self.version_numbers(symbol).await {
            Ok(nums) if nums.is_empty() => {
                if !v5_layout
                    && let Err(e) = self.storage.delete(&self.keys.symbol(symbol)).await
                    && post_err.is_none()
                {
                    post_err = Some(e.into());
                }
                if v5_layout
                    && let Err(e) = self
                        .storage
                        .put(
                            &self.keys.symbol_tombstone(symbol),
                            bytes::Bytes::new(),
                            PutMode::Overwrite,
                        )
                        .await
                    && post_err.is_none()
                {
                    post_err = Some(e.into());
                }
            }
            Ok(_) => {}
            Err(e) => {
                if post_err.is_none() {
                    post_err = Some(e);
                }
            }
        }
        let gc_res = self.storage.delete_many(&garbage).await;
        if let Err(e) = gc_res {
            return Err(e.into());
        }
        if let Some(e) = post_err {
            return Err(e);
        }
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
        if !self.uses_v5_layout() {
            self.storage.delete(&self.keys.symbol(symbol)).await?;
        }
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

fn version_listings(
    symbol: &str,
    records: Vec<Arc<VersionRecord>>,
    snapshots: &[Arc<SnapshotRecord>],
) -> Vec<VersionListing> {
    records
        .into_iter()
        .rev()
        .map(|record| {
            let in_snapshots = if snapshots.is_empty() {
                Vec::new()
            } else {
                snapshots
                    .iter()
                    .filter(|s| {
                        s.versions
                            .iter()
                            .any(|v| v.symbol == symbol && v.version == record.version)
                    })
                    .map(|s| s.name.clone())
                    .collect()
            };
            VersionListing {
                symbol: symbol.to_string(),
                version: record.version,
                created_ns: record.created_ns,
                snapshots: in_snapshots,
            }
        })
        .collect()
}
