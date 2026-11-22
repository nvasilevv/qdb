mod gc;
mod read;
mod write;

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};

use arrow_array::RecordBatch;
use arrow_schema::SchemaRef;
use qdb_storage::{ListEntry, Storage, StorageError};

use crate::codec;
use crate::error::{QdbError, Result};
use crate::keys::{self, LibraryKeys};
use crate::model::{
    IndexRecord, LibraryOptions, SYMBOL_MANIFEST_FORMAT_VERSION, SegmentEntry, SnapshotRecord,
    VersionRecord, check_format, from_json,
};

pub use read::{DirectPlanOrFallback, DirectRead, PreparedRead, Scan, StreamingDirectPlan};
pub(crate) use read::{MaskEval, ReadPlan, SliceFilter};

/// Which version of a symbol to read.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum AsOf {
    #[default]
    Latest,
    Version(u64),
    Snapshot(String),
    /// The latest version created at or before this time (ns since the Unix epoch).
    Timestamp(i64),
}

impl std::fmt::Display for AsOf {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AsOf::Latest => write!(f, "latest"),
            AsOf::Version(v) => write!(f, "version {v}"),
            AsOf::Snapshot(s) => write!(f, "snapshot '{s}'"),
            AsOf::Timestamp(t) => write!(f, "timestamp {t}ns"),
        }
    }
}

/// Rows to read. Negative positions count from the end, as in Python slicing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowRange {
    Range {
        start: Option<i64>,
        end: Option<i64>,
    },
    /// First `n` rows; negative `n` means all but the last `-n`.
    Head(i64),
    /// Last `n` rows; negative `n` means all but the first `-n`.
    Tail(i64),
}

impl RowRange {
    /// Absolute `[start, end)` rows for a symbol of `total` rows.
    pub(crate) fn resolve(self, total: u64) -> (u64, u64) {
        let total_i = i64::try_from(total).unwrap_or(i64::MAX);
        let clamp = |v: i64| -> u64 {
            let v = if v < 0 { total_i.saturating_add(v) } else { v };
            v.clamp(0, total_i) as u64
        };
        let (start, end) = match self {
            RowRange::Range { start, end } => (clamp(start.unwrap_or(0)), end.map_or(total, clamp)),
            RowRange::Head(n) => (0, clamp(n)),
            RowRange::Tail(n) if n >= 0 => (total.saturating_sub(n as u64), total),
            RowRange::Tail(n) => (clamp(n.saturating_neg()), total),
        };
        (start, end.max(start))
    }
}

#[derive(Debug, Clone, Default)]
pub struct WriteOptions {
    /// Name of a timestamp column to use as the sorted timeseries index.
    pub index_column: Option<String>,
    pub metadata: Option<Vec<u8>>,
    pub normalization: Option<String>,
    pub prune_previous_versions: bool,
}

#[derive(Debug, Clone, Default)]
pub struct UpdateOptions {
    /// Inclusive range (ns) to replace. Defaults to the span of the new data.
    pub date_range: Option<(i64, i64)>,
    /// Create the symbol if it does not exist.
    pub upsert: bool,
    /// Index column for data passed to update. Must match the stored one if given.
    pub index_column: Option<String>,
    pub metadata: Option<Vec<u8>>,
    pub normalization: Option<String>,
    pub prune_previous_versions: bool,
}

#[derive(Debug, Clone, Default)]
pub struct ReadOptions {
    pub as_of: AsOf,
    /// Columns to return, in order. The index column is always included.
    pub columns: Option<Vec<String>>,
    /// Inclusive range (ns) on the timeseries index.
    pub date_range: Option<(i64, i64)>,
    pub row_range: Option<RowRange>,
    /// Allow the result to view storage memory (LMDB) instead of copying it out. Such a
    /// result pins storage resources: copy what you keep and drop it promptly, or call
    /// [`ReadResult::into_owned`].
    pub allow_views: bool,
}

#[derive(Debug, Clone)]
pub struct ReadResult {
    pub version: VersionRecord,
    pub schema: SchemaRef,
    pub batches: Vec<RecordBatch>,
    /// Absolute position of the first returned row within the version.
    pub first_row: u64,
    /// Address ranges of storage memory the batches may view (only with
    /// [`ReadOptions::allow_views`] on stores whose values pin storage), sorted by start.
    pub view_ranges: Vec<std::ops::Range<usize>>,
}

impl ReadResult {
    pub fn num_rows(&self) -> usize {
        self.batches.iter().map(RecordBatch::num_rows).sum()
    }

    /// Copy out any columns that still view storage memory.
    pub fn into_owned(mut self) -> Result<Self> {
        if self.view_ranges.is_empty() {
            return Ok(self);
        }
        let ranges = std::mem::take(&mut self.view_ranges);
        self.batches = self
            .batches
            .into_iter()
            .map(|b| codec::copy_aliased_any(b, &ranges))
            .collect::<Result<_>>()?;
        Ok(self)
    }
}

#[derive(Debug, Clone)]
pub struct Description {
    pub version: VersionRecord,
    pub schema: SchemaRef,
    pub num_rows: u64,
    pub num_row_slices: usize,
    pub num_column_groups: usize,
    pub index_start: Option<i64>,
    pub index_end: Option<i64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VersionListing {
    pub symbol: String,
    pub version: u64,
    pub created_ns: i64,
    pub snapshots: Vec<String>,
}

#[derive(Debug, Clone, Default)]
pub struct SnapshotOptions {
    pub metadata: Option<Vec<u8>>,
    /// Symbols to include; defaults to every symbol.
    pub symbols: Option<Vec<String>>,
    pub skip_symbols: Vec<String>,
    /// Pin specific versions instead of the latest.
    pub versions: HashMap<String, u64>,
}

#[derive(Debug, Clone)]
pub struct SnapshotInfo {
    pub name: String,
    pub created_ns: i64,
    pub metadata: Option<Vec<u8>>,
    pub symbols: Vec<(String, u64)>,
}

const MAX_CACHED_VERSIONS: usize = 4096;
const MAX_CACHED_VERSION_BYTES: usize = 16 << 20;
const MAX_CACHED_VERSION_LISTS: usize = 512;
const MAX_CACHED_VERSION_LIST_BYTES: usize = 8 << 20;
const MAX_CACHED_SNAPSHOTS: usize = 256;
const MAX_CACHED_SNAPSHOT_BYTES: usize = 16 << 20;
const MAX_CACHED_INDEXES: usize = 256;
const MAX_CACHED_INDEX_BYTES: usize = 32 << 20;
const MAX_CACHED_SYMBOL_MANIFESTS: usize = 64;
const MAX_CACHED_SYMBOL_MANIFEST_BYTES: usize = 4 << 20;
const MAX_NON_DIRECT_INDEXES: usize = 1024;
const MAX_NON_DIRECT_INDEX_BYTES: usize = 256 << 10;
const COMPACT_BACKOFF_NS: u64 = 60_000_000_000;
const WRITE_COMPACT_INTERVAL: u64 = 64;
const MAX_TRACKED_LIBRARIES: usize = 512;

/// Cached symbol manifest alongside the `(etag, version)` observed on `GET` so backends whose
/// listings omit generation numbers (such as GCS `x-goog-generation`) still have the CAS token
/// needed by `put_if_match`.
#[derive(Debug, Clone)]
pub(crate) struct CachedSymbolManifest {
    pub(crate) symbols: Arc<Vec<String>>,
    pub(crate) cas_etag: Option<String>,
    pub(crate) cas_version: Option<String>,
}

fn non_direct_key(index_key: &str, fields: &[usize]) -> String {
    let mut key = String::with_capacity(index_key.len() + 1 + fields.len() * 4);
    key.push_str(index_key);
    for &f in fields {
        key.push(':');
        key.push_str(&f.to_string());
    }
    key
}

/// Backend content validator from `ListEntry`: `(etag, version, size)`.
type ContentTag = (Option<String>, Option<String>, u64);

pub(crate) fn content_tag(entry: &ListEntry) -> Option<ContentTag> {
    if entry.etag.is_none() && entry.version.is_none() {
        return None;
    }
    Some((entry.etag.clone(), entry.version.clone(), entry.size))
}

type TaggedEntry<T> = (ContentTag, Arc<T>);

#[derive(Debug, Clone)]
struct CachedVersionList {
    entries: Arc<Vec<(u64, ListEntry)>>,
    delete_epoch: Option<ContentTag>,
}

/// Two-phase state for per-symbol version-list caching so a non-atomic / multi-page full listing
/// can never cache torn pre-delete versions under a post-delete `~e` epoch while keeping every
/// `version_entries` call to a single `ListObjectsV2` request.
#[derive(Debug, Clone)]
enum CachedVersionState {
    /// First clean full listing with `>= 2` versions observed this `~e` epoch; the next clean
    /// full listing with the same epoch promotes to `Ready`.
    ObservedEpoch(Option<ContentTag>),
    /// Confirmed consistent full listing safe to validate incrementally via `start-after`.
    Ready(CachedVersionList),
}

/// Compact byte- and count-bounded LRU cache using lazy-deletion sequence numbers.
#[derive(Debug)]
struct ByteLru<V> {
    max_entries: usize,
    max_bytes: usize,
    total_bytes: usize,
    seq: u64,
    map: HashMap<String, (usize, u64, V)>,
    order: VecDeque<(String, u64)>,
}

impl<V> ByteLru<V> {
    fn new(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            max_entries,
            max_bytes,
            total_bytes: 0,
            seq: 0,
            map: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    fn get(&mut self, key: &str) -> Option<&V> {
        let next_seq = self.seq.wrapping_add(1);
        let entry = self.map.get_mut(key)?;
        self.seq = next_seq;
        entry.1 = next_seq;
        self.order.push_back((key.to_string(), next_seq));
        if self.order.len() > self.map.len().saturating_mul(4).saturating_add(64) {
            self.compact_order();
        }
        self.map.get(key).map(|(_, _, v)| v)
    }

    fn insert(&mut self, key: String, bytes: usize, val: V) {
        let weight = bytes.max(64);
        if weight > self.max_bytes / 2 {
            // Never evict the entire cache for a single oversized metadata object.
            self.remove(&key);
            return;
        }
        self.remove(&key);
        while (self.map.len() >= self.max_entries || self.total_bytes + weight > self.max_bytes)
            && let Some((old_key, old_seq)) = self.order.pop_front()
        {
            if self
                .map
                .get(&old_key)
                .is_some_and(|(_, s, _)| *s == old_seq)
                && let Some((old_bytes, _, _)) = self.map.remove(&old_key)
            {
                self.total_bytes = self.total_bytes.saturating_sub(old_bytes);
            }
        }
        self.seq = self.seq.wrapping_add(1);
        let s = self.seq;
        self.total_bytes += weight;
        self.order.push_back((key.clone(), s));
        self.map.insert(key, (weight, s, val));
    }

    fn remove(&mut self, key: &str) {
        if let Some((old_bytes, _, _)) = self.map.remove(key) {
            self.total_bytes = self.total_bytes.saturating_sub(old_bytes);
        }
    }

    fn compact_order(&mut self) {
        let map = &self.map;
        self.order
            .retain(|(k, s)| map.get(k).is_some_and(|(_, cur, _)| cur == s));
    }
}

/// Bounded, content-validated metadata cache shared by libraries on an `Arctic` instance.
///
/// Mutable or reusable keys (version records, snapshots, symbol manifests) are validated on every
/// lookup against the live `(etag, version, size)` returned by `ListObjectsV2`, so concurrent
/// writers and delete-then-recreate cycles never observe stale data. Per-symbol version lists are
/// validated via `ListObjectsV2` `start-after` against the latest cached version's tag, the
/// `{lib}/versions/{sym}/~e` deletion epoch marker, and the absence of `{lib}/versions/{sym}/~d/`
/// pending-delete markers. Index objects carry fresh UUIDv4 keys and are strictly immutable.
#[derive(Debug)]
pub(crate) struct MetaCache {
    versions: Mutex<ByteLru<TaggedEntry<VersionRecord>>>,
    version_lists: Mutex<ByteLru<CachedVersionState>>,
    snapshots: Mutex<ByteLru<TaggedEntry<SnapshotRecord>>>,
    indexes: Mutex<ByteLru<(Arc<IndexRecord>, SchemaRef)>>,
    symbol_manifests: Mutex<ByteLru<TaggedEntry<CachedSymbolManifest>>>,
    non_direct_indexes: Mutex<ByteLru<()>>,
    compact_backoff: Mutex<HashMap<String, u64>>,
    v5_commits: Mutex<HashMap<String, u64>>,
}

impl Default for MetaCache {
    fn default() -> Self {
        Self {
            versions: Mutex::new(ByteLru::new(MAX_CACHED_VERSIONS, MAX_CACHED_VERSION_BYTES)),
            version_lists: Mutex::new(ByteLru::new(
                MAX_CACHED_VERSION_LISTS,
                MAX_CACHED_VERSION_LIST_BYTES,
            )),
            snapshots: Mutex::new(ByteLru::new(
                MAX_CACHED_SNAPSHOTS,
                MAX_CACHED_SNAPSHOT_BYTES,
            )),
            indexes: Mutex::new(ByteLru::new(MAX_CACHED_INDEXES, MAX_CACHED_INDEX_BYTES)),
            symbol_manifests: Mutex::new(ByteLru::new(
                MAX_CACHED_SYMBOL_MANIFESTS,
                MAX_CACHED_SYMBOL_MANIFEST_BYTES,
            )),
            non_direct_indexes: Mutex::new(ByteLru::new(
                MAX_NON_DIRECT_INDEXES,
                MAX_NON_DIRECT_INDEX_BYTES,
            )),
            compact_backoff: Mutex::new(HashMap::new()),
            v5_commits: Mutex::new(HashMap::new()),
        }
    }
}

impl MetaCache {
    fn get_tagged<T>(cache: &Mutex<ByteLru<TaggedEntry<T>>>, entry: &ListEntry) -> Option<Arc<T>> {
        let tag = content_tag(entry)?;
        let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .get(&entry.key)
            .filter(|(t, _)| *t == tag)
            .map(|(_, v)| v.clone())
    }

    fn get_tagged_batch<T>(
        cache: &Mutex<ByteLru<TaggedEntry<T>>>,
        entries: &[ListEntry],
    ) -> Vec<Option<Arc<T>>> {
        let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
        entries
            .iter()
            .map(|entry| {
                let tag = content_tag(entry)?;
                guard
                    .get(&entry.key)
                    .filter(|(t, _)| *t == tag)
                    .map(|(_, v)| v.clone())
            })
            .collect()
    }

    fn put_tagged<T>(cache: &Mutex<ByteLru<TaggedEntry<T>>>, entry: &ListEntry, val: Arc<T>) {
        let Some(tag) = content_tag(entry) else {
            return;
        };
        let weight = usize::try_from(entry.size).unwrap_or(usize::MAX);
        let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
        guard.insert(entry.key.clone(), weight, (tag, val));
    }

    pub(crate) fn get_version(&self, entry: &ListEntry) -> Option<Arc<VersionRecord>> {
        Self::get_tagged(&self.versions, entry)
    }

    fn get_versions_batch(&self, entries: &[(u64, ListEntry)]) -> Vec<Option<Arc<VersionRecord>>> {
        let mut guard = self.versions.lock().unwrap_or_else(|e| e.into_inner());
        entries
            .iter()
            .map(|(_, entry)| {
                let tag = content_tag(entry)?;
                guard
                    .get(&entry.key)
                    .filter(|(t, _)| *t == tag)
                    .map(|(_, v)| v.clone())
            })
            .collect()
    }

    pub(crate) fn put_version(&self, entry: &ListEntry, val: Arc<VersionRecord>) {
        Self::put_tagged(&self.versions, entry, val);
    }

    pub(crate) fn get_snapshots_batch(
        &self,
        entries: &[ListEntry],
    ) -> Vec<Option<Arc<SnapshotRecord>>> {
        Self::get_tagged_batch(&self.snapshots, entries)
    }

    pub(crate) fn put_snapshot(&self, entry: &ListEntry, val: Arc<SnapshotRecord>) {
        Self::put_tagged(&self.snapshots, entry, val);
    }

    pub(crate) fn get_index(&self, key: &str) -> Option<(Arc<IndexRecord>, SchemaRef)> {
        let mut guard = self.indexes.lock().unwrap_or_else(|e| e.into_inner());
        guard.get(key).cloned()
    }

    pub(crate) fn put_index(
        &self,
        key: String,
        bytes: usize,
        index: Arc<IndexRecord>,
        schema: SchemaRef,
    ) {
        let mut guard = self.indexes.lock().unwrap_or_else(|e| e.into_inner());
        guard.insert(key, bytes, (index, schema));
    }

    pub(crate) fn get_symbol_manifest(
        &self,
        entry: &ListEntry,
    ) -> Option<Arc<CachedSymbolManifest>> {
        Self::get_tagged(&self.symbol_manifests, entry)
    }

    pub(crate) fn put_symbol_manifest(&self, entry: &ListEntry, val: Arc<CachedSymbolManifest>) {
        Self::put_tagged(&self.symbol_manifests, entry, val);
    }

    fn get_version_list(&self, prefix: &str) -> Option<CachedVersionState> {
        let mut guard = self.version_lists.lock().unwrap_or_else(|e| e.into_inner());
        guard.get(prefix).cloned()
    }

    fn put_version_list(&self, prefix: String, state: CachedVersionState) {
        let weight = match &state {
            CachedVersionState::ObservedEpoch(_) => 128,
            CachedVersionState::Ready(list) => list.entries.len().saturating_mul(256).max(256),
        };
        let mut guard = self.version_lists.lock().unwrap_or_else(|e| e.into_inner());
        guard.insert(prefix, weight, state);
    }

    pub(crate) fn invalidate_version_list(&self, prefix: &str) {
        let mut guard = self.version_lists.lock().unwrap_or_else(|e| e.into_inner());
        guard.remove(prefix);
    }

    pub(crate) fn is_non_direct_index(&self, index_key: &str, fields: &[usize]) -> bool {
        let key = non_direct_key(index_key, fields);
        let mut guard = self
            .non_direct_indexes
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        guard.get(&key).is_some()
    }

    pub(crate) fn mark_non_direct_index(&self, index_key: &str, fields: &[usize]) {
        let key = non_direct_key(index_key, fields);
        let weight = key.len().max(64);
        let mut guard = self
            .non_direct_indexes
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        guard.insert(key, weight, ());
    }

    pub(crate) fn can_compact(&self, library: &str) -> bool {
        let guard = self
            .compact_backoff
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        match guard.get(library) {
            None | Some(&0) => true,
            Some(&until) => (now_ns().max(0) as u64) >= until,
        }
    }

    pub(crate) fn record_compact_failure(&self, library: &str) {
        let until = (now_ns().max(0) as u64).saturating_add(COMPACT_BACKOFF_NS);
        let mut guard = self
            .compact_backoff
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if guard.len() >= MAX_TRACKED_LIBRARIES && !guard.contains_key(library) {
            guard.clear();
        }
        guard.insert(library.to_string(), until);
    }

    pub(crate) fn should_compact_after_commit(&self, library: &str) -> bool {
        let mut guard = self.v5_commits.lock().unwrap_or_else(|e| e.into_inner());
        if guard.len() >= MAX_TRACKED_LIBRARIES && !guard.contains_key(library) {
            guard.clear();
        }
        let count = guard.entry(library.to_string()).or_insert(0);
        *count = count.wrapping_add(1);
        (*count).is_multiple_of(WRITE_COMPACT_INTERVAL)
    }
}

/// A namespace of versioned symbols.
#[derive(Debug, Clone)]
pub struct Library {
    storage: Arc<dyn Storage>,
    name: String,
    keys: LibraryKeys,
    options: LibraryOptions,
    format_version: u32,
    meta_cache: Arc<MetaCache>,
}

pub(crate) fn now_ns() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| i64::try_from(d.as_nanos()).unwrap_or(i64::MAX))
        .unwrap_or(0)
}

/// Segments of one row slice, all groups.
fn row_slices(index: &IndexRecord) -> Vec<&[SegmentEntry]> {
    index
        .segments
        .chunk_by(|a, b| a.row_start == b.row_start)
        .collect()
}

/// Re-raise a panic from a spawned task; report a cancellation as an error.
pub(crate) fn join_error(e: tokio::task::JoinError) -> QdbError {
    match e.try_into_panic() {
        Ok(panic) => std::panic::resume_unwind(panic),
        Err(e) => QdbError::Storage(StorageError::Backend(e.to_string())),
    }
}

impl Library {
    pub(crate) fn new(
        storage: Arc<dyn Storage>,
        name: String,
        options: LibraryOptions,
        format_version: u32,
        meta_cache: Arc<MetaCache>,
    ) -> Self {
        let keys = LibraryKeys::new(&name);
        Self {
            storage,
            name,
            keys,
            options,
            format_version,
            meta_cache,
        }
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn options(&self) -> &LibraryOptions {
        &self.options
    }

    pub(crate) fn values_pin_storage(&self) -> bool {
        self.storage.values_pin_storage()
    }

    /// Whether this library uses the format v5 on-disk layout (`{lib}/symbols/.m`, `.a/`, `.d/`,
    /// and `{lib}/versions/{sym}/~d/`, `~e`). Driven strictly by the stored `format_version`,
    /// independent of whether the current `Storage` wrapper reports `is_remote()`.
    pub(crate) fn uses_v5_layout(&self) -> bool {
        self.format_version >= SYMBOL_MANIFEST_FORMAT_VERSION
    }

    async fn get_json<T: for<'de> serde::Deserialize<'de>>(&self, key: &str) -> Result<Option<T>> {
        match self.storage.get(key).await? {
            Some(bytes) => Ok(Some(from_json(key, &bytes)?)),
            None => Ok(None),
        }
    }

    async fn version_numbers(&self, symbol: &str) -> Result<Vec<u64>> {
        if self.storage.is_remote() && self.uses_v5_layout() {
            let entries = self.version_entries(symbol).await?;
            return Ok(entries.iter().map(|(v, _)| *v).collect());
        }
        let keys = self
            .storage
            .list(&self.keys.versions_prefix(symbol))
            .await?;
        let mut versions: Vec<u64> = keys
            .iter()
            .filter_map(|k| keys::version_from_key(k))
            .collect();
        versions.sort_unstable();
        Ok(versions)
    }

    async fn version_entries(&self, symbol: &str) -> Result<Arc<Vec<(u64, ListEntry)>>> {
        let prefix = self.keys.versions_prefix(symbol);
        if !(self.storage.is_remote() && self.uses_v5_layout()) {
            let entries = self.storage.list_entries(&prefix).await?;
            let mut versions: Vec<(u64, ListEntry)> = entries
                .into_iter()
                .filter_map(|e| keys::version_from_key(&e.key).map(|v| (v, e)))
                .collect();
            versions.sort_unstable_by_key(|(v, _)| *v);
            return Ok(Arc::new(versions));
        }

        let delete_epoch_key = self.keys.version_delete_epoch(symbol);
        let delete_pending_prefix = self.keys.version_delete_pending_prefix(symbol);
        // Split a listing into sorted versions, the `~e` deletion epoch, and whether the markers
        // allow caching (no `~d/` pending delete, and a `~e` that carries a content tag). Both
        // markers sort after every decimal version key, and `~d/` before `~e`: a deleter writes
        // `~d/` before deleting versions and removes it only after bumping `~e`, so a listing that
        // reads `~d/` no later than `~e` sees either the marker or the new epoch.
        let split = |entries: Vec<ListEntry>| {
            let mut versions: Vec<(u64, ListEntry)> = Vec::new();
            let mut epoch: Option<ContentTag> = None;
            let mut clean = true;
            for entry in entries {
                if entry.key.starts_with(&delete_pending_prefix) {
                    clean = false;
                } else if entry.key == delete_epoch_key {
                    match content_tag(&entry) {
                        Some(tag) => epoch = Some(tag),
                        None => clean = false,
                    }
                } else if let Some(v) = keys::version_from_key(&entry.key) {
                    versions.push((v, entry));
                }
            }
            versions.sort_unstable_by_key(|(v, _)| *v);
            (versions, epoch, clean)
        };
        let all_tagged =
            |versions: &[(u64, ListEntry)]| versions.iter().all(|(_, e)| content_tag(e).is_some());

        // Read the cache state before listing: promoting a full listing below relies on the
        // observation it holds having completed before this call's listing started.
        let state = self.meta_cache.get_version_list(&prefix);

        // Fast path: list only from `last_v - 1` onward via `start-after`. Any active or crashed
        // version deletion leaves a `~d/` marker and any completed one changes `~e`, while a
        // symbol delete/recreate changes `last_v`'s presence or tag; each falls through to a full
        // listing.
        if let Some(CachedVersionState::Ready(cached)) = &state
            && cached.entries.len() >= 2
            && let Some((last_v, last_entry)) = cached.entries.last()
            && *last_v >= 1
        {
            let after = self.keys.version(symbol, *last_v - 1);
            let tail = self.storage.list_entries_after(&prefix, &after).await?;
            let (tail_versions, epoch, clean) = split(tail);
            let anchor_matches = tail_versions
                .first()
                .is_some_and(|(v, e)| *v == *last_v && content_tag(e) == content_tag(last_entry));
            if clean && anchor_matches && epoch == cached.delete_epoch {
                if tail_versions.len() == 1 {
                    return Ok(cached.entries.clone());
                }
                let mut combined = (*cached.entries).clone();
                combined.extend(tail_versions.into_iter().skip(1));
                let arc = Arc::new(combined);
                if all_tagged(&arc) {
                    self.meta_cache.put_version_list(
                        prefix,
                        CachedVersionState::Ready(CachedVersionList {
                            entries: arc.clone(),
                            delete_epoch: epoch,
                        }),
                    );
                } else {
                    self.meta_cache.invalidate_version_list(&prefix);
                }
                return Ok(arc);
            }
        }

        // Full listing. A multi-page listing is not atomic: a version delete that starts and
        // finishes while it runs can leave deleted versions on early pages next to the new `~e`
        // on the last page. So a full listing is cached only when an earlier full listing, which
        // completed before this one started, saw the same epoch with no pending delete.
        let entries = self.storage.list_entries(&prefix).await?;
        let (versions, epoch, clean) = split(entries);
        let arc = Arc::new(versions);
        if clean && arc.len() >= 2 && all_tagged(&arc) {
            let next = match &state {
                Some(CachedVersionState::ObservedEpoch(seen)) if *seen == epoch => {
                    CachedVersionState::Ready(CachedVersionList {
                        entries: arc.clone(),
                        delete_epoch: epoch,
                    })
                }
                _ => CachedVersionState::ObservedEpoch(epoch),
            };
            self.meta_cache.put_version_list(prefix, next);
        } else {
            self.meta_cache.invalidate_version_list(&prefix);
        }
        Ok(arc)
    }

    async fn load_version(&self, symbol: &str, version: u64) -> Result<Option<VersionRecord>> {
        let key = self.keys.version(symbol, version);
        let record: Option<VersionRecord> = self.get_json(&key).await?;
        if let Some(r) = &record {
            check_format(&key, r.format_version)?;
        }
        Ok(record)
    }

    async fn load_version_entry(&self, entry: &ListEntry) -> Result<Option<VersionRecord>> {
        if self.storage.is_remote()
            && let Some(cached) = self.meta_cache.get_version(entry)
        {
            return Ok(Some((*cached).clone()));
        }
        let record: Option<VersionRecord> = self.get_json(&entry.key).await?;
        if let Some(r) = &record {
            check_format(&entry.key, r.format_version)?;
            if self.storage.is_remote() {
                self.meta_cache.put_version(entry, Arc::new(r.clone()));
            }
        }
        Ok(record)
    }

    async fn load_versions(&self, symbol: &str, versions: &[u64]) -> Result<Vec<VersionRecord>> {
        let keys: Vec<String> = versions
            .iter()
            .map(|v| self.keys.version(symbol, *v))
            .collect();
        let values = self.storage.get_many(&keys).await?;
        let mut records = Vec::with_capacity(values.len());
        for (key, value) in keys.iter().zip(values) {
            if let Some(bytes) = value {
                let record: VersionRecord = from_json(key, &bytes)?;
                check_format(key, record.format_version)?;
                records.push(record);
            }
        }
        Ok(records)
    }

    async fn load_versions_from_entries_arc(
        &self,
        entries: &[(u64, ListEntry)],
    ) -> Result<Vec<Arc<VersionRecord>>> {
        if entries.is_empty() {
            return Ok(Vec::new());
        }
        let remote = self.storage.is_remote();
        let mut slots: Vec<Option<Arc<VersionRecord>>> = if remote {
            self.meta_cache.get_versions_batch(entries)
        } else {
            vec![None; entries.len()]
        };
        let mut miss_indices: Vec<usize> = Vec::new();
        let mut miss_keys: Vec<String> = Vec::new();
        for (i, slot) in slots.iter().enumerate() {
            if slot.is_none() {
                miss_indices.push(i);
                miss_keys.push(entries[i].1.key.clone());
            }
        }
        if !miss_keys.is_empty() {
            let values = self.storage.get_many(&miss_keys).await?;
            for (idx, value) in miss_indices.into_iter().zip(values) {
                let entry = &entries[idx].1;
                if let Some(bytes) = value {
                    let record: VersionRecord = from_json(&entry.key, &bytes)?;
                    check_format(&entry.key, record.format_version)?;
                    let arc = Arc::new(record);
                    if remote {
                        self.meta_cache.put_version(entry, arc.clone());
                    }
                    slots[idx] = Some(arc);
                }
            }
        }
        Ok(slots.into_iter().flatten().collect())
    }

    async fn load_versions_from_entries(
        &self,
        entries: &[(u64, ListEntry)],
    ) -> Result<Vec<VersionRecord>> {
        let arcs = self.load_versions_from_entries_arc(entries).await?;
        Ok(arcs.into_iter().map(Arc::unwrap_or_clone).collect())
    }

    /// Load version records across many symbols using a single flat `get_many` for all cache
    /// misses, keeping total in-flight GETs bounded by `Storage::read_concurrency()` rather than
    /// `read_concurrency²`.
    async fn load_versions_batch_flat(
        &self,
        per_symbol: &[Arc<Vec<(u64, ListEntry)>>],
    ) -> Result<Vec<Vec<Arc<VersionRecord>>>> {
        let remote = self.storage.is_remote();
        let mut all_slots: Vec<Vec<Option<Arc<VersionRecord>>>> =
            Vec::with_capacity(per_symbol.len());
        let mut miss_locs: Vec<(usize, usize)> = Vec::new();
        let mut miss_keys: Vec<String> = Vec::new();
        for (sym_idx, entries) in per_symbol.iter().enumerate() {
            let slots: Vec<Option<Arc<VersionRecord>>> = if remote && !entries.is_empty() {
                self.meta_cache.get_versions_batch(entries)
            } else {
                vec![None; entries.len()]
            };
            for (entry_idx, slot) in slots.iter().enumerate() {
                if slot.is_none() {
                    miss_locs.push((sym_idx, entry_idx));
                    miss_keys.push(entries[entry_idx].1.key.clone());
                }
            }
            all_slots.push(slots);
        }
        if !miss_keys.is_empty() {
            let values = self.storage.get_many(&miss_keys).await?;
            for ((sym_idx, entry_idx), value) in miss_locs.into_iter().zip(values) {
                let entry = &per_symbol[sym_idx][entry_idx].1;
                if let Some(bytes) = value {
                    let record: VersionRecord = from_json(&entry.key, &bytes)?;
                    check_format(&entry.key, record.format_version)?;
                    let arc = Arc::new(record);
                    if remote {
                        self.meta_cache.put_version(entry, arc.clone());
                    }
                    all_slots[sym_idx][entry_idx] = Some(arc);
                }
            }
        }
        Ok(all_slots
            .into_iter()
            .map(|slots| slots.into_iter().flatten().collect())
            .collect())
    }

    async fn latest(&self, symbol: &str) -> Result<Option<VersionRecord>> {
        if self.storage.is_remote() {
            let entries = self.version_entries(symbol).await?;
            for (_, entry) in entries.iter().rev() {
                if let Some(record) = self.load_version_entry(entry).await? {
                    return Ok(Some(record));
                }
            }
            return Ok(None);
        }
        // Walk backwards in case the newest version was deleted after listing.
        for v in self.version_numbers(symbol).await?.into_iter().rev() {
            if let Some(record) = self.load_version(symbol, v).await? {
                return Ok(Some(record));
            }
        }
        Ok(None)
    }

    /// The version record `as_of` refers to.
    pub(crate) async fn resolve(&self, symbol: &str, as_of: &AsOf) -> Result<VersionRecord> {
        let not_found = || QdbError::VersionNotFound {
            symbol: symbol.to_string(),
            as_of: as_of.to_string(),
        };
        match as_of {
            AsOf::Latest => self
                .latest(symbol)
                .await?
                .ok_or_else(|| QdbError::SymbolNotFound(symbol.to_string())),
            AsOf::Version(v) => self.load_version(symbol, *v).await?.ok_or_else(not_found),
            AsOf::Snapshot(name) => {
                let snapshot = self.load_snapshot(name).await?;
                snapshot
                    .versions
                    .into_iter()
                    .find(|r| r.symbol == symbol)
                    .ok_or_else(not_found)
            }
            AsOf::Timestamp(ts) => {
                let records = if self.storage.is_remote() {
                    let entries = self.version_entries(symbol).await?;
                    self.load_versions_from_entries(&entries).await?
                } else {
                    let versions = self.version_numbers(symbol).await?;
                    self.load_versions(symbol, &versions).await?
                };
                records
                    .into_iter()
                    .filter(|r| r.created_ns <= *ts)
                    .max_by_key(|r| r.version)
                    .ok_or_else(not_found)
            }
        }
    }

    /// A version's index object and its decoded schema (shared reference when cached).
    pub(crate) async fn load_index_arc(&self, key: &str) -> Result<(Arc<IndexRecord>, SchemaRef)> {
        if self.storage.is_remote()
            && let Some(cached) = self.meta_cache.get_index(key)
        {
            return Ok(cached);
        }
        let bytes = self
            .storage
            .get(key)
            .await?
            .ok_or_else(|| QdbError::corrupt(key, "index object is missing"))?;
        let index: IndexRecord = from_json(key, &bytes)?;
        check_format(key, index.format_version)?;
        let schema = codec::decode_schema(key, &index.schema)?;
        let arc = Arc::new(index);
        if self.storage.is_remote() {
            self.meta_cache
                .put_index(key.to_string(), bytes.len(), arc.clone(), schema.clone());
        }
        Ok((arc, schema))
    }

    /// A version's index object and its decoded schema.
    pub(crate) async fn load_index(&self, key: &str) -> Result<(IndexRecord, SchemaRef)> {
        let (index, schema) = self.load_index_arc(key).await?;
        Ok((Arc::unwrap_or_clone(index), schema))
    }

    async fn load_snapshot(&self, name: &str) -> Result<SnapshotRecord> {
        let key = self.keys.snapshot(name);
        let record: SnapshotRecord = self
            .get_json(&key)
            .await?
            .ok_or_else(|| QdbError::SnapshotNotFound(name.to_string()))?;
        check_format(&key, record.format_version)?;
        Ok(record)
    }

    async fn all_snapshots_arc(&self) -> Result<Vec<Arc<SnapshotRecord>>> {
        if self.storage.is_remote() {
            let entries = self
                .storage
                .list_entries(&self.keys.snapshots_prefix())
                .await?;
            if entries.is_empty() {
                return Ok(Vec::new());
            }
            let mut slots = self.meta_cache.get_snapshots_batch(&entries);
            let mut miss_indices: Vec<usize> = Vec::new();
            let mut miss_keys: Vec<String> = Vec::new();
            for (i, slot) in slots.iter().enumerate() {
                if slot.is_none() {
                    miss_indices.push(i);
                    miss_keys.push(entries[i].key.clone());
                }
            }
            if !miss_keys.is_empty() {
                let values = self.storage.get_many(&miss_keys).await?;
                for (idx, value) in miss_indices.into_iter().zip(values) {
                    let entry = &entries[idx];
                    if let Some(bytes) = value {
                        let record: SnapshotRecord = from_json(&entry.key, &bytes)?;
                        check_format(&entry.key, record.format_version)?;
                        let arc = Arc::new(record);
                        self.meta_cache.put_snapshot(entry, arc.clone());
                        slots[idx] = Some(arc);
                    }
                }
            }
            return Ok(slots.into_iter().flatten().collect());
        }
        let keys = self.storage.list(&self.keys.snapshots_prefix()).await?;
        let values = self.storage.get_many(&keys).await?;
        let mut records = Vec::with_capacity(values.len());
        for (key, value) in keys.iter().zip(values) {
            if let Some(bytes) = value {
                let record: SnapshotRecord = from_json(key, &bytes)?;
                check_format(key, record.format_version)?;
                records.push(Arc::new(record));
            }
        }
        Ok(records)
    }

    async fn all_snapshots(&self) -> Result<Vec<SnapshotRecord>> {
        let arcs = self.all_snapshots_arc().await?;
        Ok(arcs.into_iter().map(Arc::unwrap_or_clone).collect())
    }
}
