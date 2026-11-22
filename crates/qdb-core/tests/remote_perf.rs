//! Remote-store optimizations: ETag-validated `MetaCache`, format v5 symbol-list compaction
//! (`{lib}/symbols/.m` + tombstones), and `StreamingDirectPlan` direct QDB4 decoding.

use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use arrow_array::{
    Array, ArrayRef, Float64Array, Int64Array, RecordBatch, TimestampNanosecondArray,
};
use arrow_schema::{DataType, Field, Schema, TimeUnit};
use async_trait::async_trait;
use bytes::Bytes;
use object_store::memory::InMemory;
use qdb_core::storage::{
    ListEntry, MemoryStorage, ObjectStorage, PutMode, ReadBudget, Storage, StorageError,
};
use qdb_core::{
    Arctic, AsOf, Compression, DirectPlanOrFallback, InputTable, Library, LibraryOptions, QdbError,
    ReadOptions, RowRange, SnapshotOptions, UpdateOptions, WriteOptions,
};

const DAY: i64 = 86_400_000_000_000;

/// Counting wrapper over an in-memory remote `ObjectStorage` (real ETags, `put_if_match`,
/// `list_entries`, range reads, and download `BufferPool`).
#[derive(Debug)]
struct CountingRemote {
    inner: ObjectStorage,
    gets: AtomicUsize,
    lists: AtomicUsize,
    lists_after: AtomicUsize,
}

impl CountingRemote {
    fn new() -> Self {
        Self {
            inner: ObjectStorage::new(Arc::new(InMemory::new()), "mock-remote").with_remote(true),
            gets: AtomicUsize::new(0),
            lists: AtomicUsize::new(0),
            lists_after: AtomicUsize::new(0),
        }
    }

    fn reset_counts(&self) -> (usize, usize) {
        self.lists_after.store(0, Ordering::SeqCst);
        (
            self.gets.swap(0, Ordering::SeqCst),
            self.lists.swap(0, Ordering::SeqCst),
        )
    }
}

#[async_trait]
impl Storage for CountingRemote {
    async fn get(&self, key: &str) -> qdb_core::storage::Result<Option<Bytes>> {
        self.gets.fetch_add(1, Ordering::SeqCst);
        self.inner.get(key).await
    }
    async fn get_with_meta(
        &self,
        key: &str,
    ) -> qdb_core::storage::Result<Option<(Bytes, Option<String>, Option<String>)>> {
        self.gets.fetch_add(1, Ordering::SeqCst);
        self.inner.get_with_meta(key).await
    }
    async fn get_ranges(
        &self,
        key: &str,
        ranges: &[Range<u64>],
    ) -> qdb_core::storage::Result<Option<Vec<Bytes>>> {
        self.inner.get_ranges(key, ranges).await
    }
    fn prefers_range_reads(&self) -> bool {
        self.inner.prefers_range_reads()
    }
    async fn put(&self, key: &str, value: Bytes, mode: PutMode) -> qdb_core::storage::Result<()> {
        self.inner.put(key, value, mode).await
    }
    async fn put_if_match(
        &self,
        key: &str,
        value: Bytes,
        etag: Option<&str>,
        version: Option<&str>,
    ) -> qdb_core::storage::Result<bool> {
        self.inner.put_if_match(key, value, etag, version).await
    }
    async fn delete(&self, key: &str) -> qdb_core::storage::Result<()> {
        self.inner.delete(key).await
    }
    async fn list(&self, prefix: &str) -> qdb_core::storage::Result<Vec<String>> {
        self.lists.fetch_add(1, Ordering::SeqCst);
        self.inner.list(prefix).await
    }
    async fn list_entries(&self, prefix: &str) -> qdb_core::storage::Result<Vec<ListEntry>> {
        self.lists.fetch_add(1, Ordering::SeqCst);
        self.inner.list_entries(prefix).await
    }
    async fn list_entries_after(
        &self,
        prefix: &str,
        after: &str,
    ) -> qdb_core::storage::Result<Vec<ListEntry>> {
        self.lists.fetch_add(1, Ordering::SeqCst);
        self.lists_after.fetch_add(1, Ordering::SeqCst);
        self.inner.list_entries_after(prefix, after).await
    }
    async fn delete_many(&self, keys: &[String]) -> qdb_core::storage::Result<()> {
        self.inner.delete_many(keys).await
    }
    fn read_concurrency(&self) -> usize {
        self.inner.read_concurrency()
    }
    fn read_budget(&self) -> Option<&ReadBudget> {
        self.inner.read_budget()
    }
    fn is_remote(&self) -> bool {
        true
    }
    fn describe(&self) -> String {
        "counting-remote".into()
    }
}

fn small_frame(start: i64, n: usize, offset: f64) -> InputTable {
    let schema = Arc::new(Schema::new(vec![
        Field::new("ts", DataType::Timestamp(TimeUnit::Nanosecond, None), false),
        Field::new("a", DataType::Float64, true),
        Field::new("b", DataType::Int64, true),
    ]));
    let ts: Vec<i64> = (0..n as i64).map(|i| (start + i) * DAY).collect();
    let a: Vec<f64> = (0..n).map(|i| offset + i as f64 * 0.25).collect();
    let b: Vec<i64> = (0..n as i64).map(|i| start + i * 7).collect();
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(TimestampNanosecondArray::from(ts)),
            Arc::new(Float64Array::from(a)),
            Arc::new(Int64Array::from(b)),
        ],
    )
    .unwrap();
    InputTable::new(schema, vec![batch])
}

fn wide_noise_frame(start: i64, n: usize, ncols: usize, seed: u64) -> InputTable {
    let mut fields = vec![Field::new(
        "ts",
        DataType::Timestamp(TimeUnit::Nanosecond, None),
        false,
    )];
    fields.extend((0..ncols).map(|i| Field::new(format!("c{i}"), DataType::Float64, true)));
    let schema = Arc::new(Schema::new(fields));
    let ts: Vec<i64> = (0..n as i64).map(|i| (start + i) * DAY).collect();
    let mut cols: Vec<ArrayRef> = vec![Arc::new(TimestampNanosecondArray::from(ts))];
    for c in 0..ncols {
        let mut x = (seed * 100 + c as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let vals: Vec<f64> = (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                (x >> 11) as f64
            })
            .collect();
        cols.push(Arc::new(Float64Array::from(vals)));
    }
    InputTable::new(
        schema.clone(),
        vec![RecordBatch::try_new(schema, cols).unwrap()],
    )
}

#[tokio::test]
async fn meta_cache_hits_and_invalidates_on_etag_change() {
    let storage = Arc::new(CountingRemote::new());
    let arctic = Arctic::with_storage(storage.clone());
    let lib = arctic
        .create_library("lib", LibraryOptions::default())
        .await
        .unwrap();

    let opts = |meta: &[u8]| WriteOptions {
        index_column: Some("ts".into()),
        metadata: Some(meta.to_vec()),
        ..Default::default()
    };
    lib.write("sym", small_frame(0, 10, 1.0), opts(b"v0"))
        .await
        .unwrap();
    lib.write("sym", small_frame(0, 10, 2.0), opts(b"v1"))
        .await
        .unwrap();
    lib.snapshot("snap1", SnapshotOptions::default())
        .await
        .unwrap();

    // Warm the cache for versions, snapshots, and index.
    let listed = lib.list_versions(Some("sym")).await.unwrap();
    assert_eq!(listed.len(), 2);
    assert_eq!(listed[0].snapshots, vec!["snap1"]);
    let _ = lib.read_metadata("sym", &AsOf::Latest).await.unwrap();

    // Repeat calls must hit MetaCache: zero object GETs, only LISTs.
    storage.reset_counts();
    let listed2 = lib.list_versions(Some("sym")).await.unwrap();
    assert_eq!(listed2, listed);
    let meta = lib.read_metadata("sym", &AsOf::Latest).await.unwrap();
    assert_eq!(meta.metadata.as_deref(), Some(&b"v1"[..]));
    let (gets, lists) = storage.reset_counts();
    assert_eq!(gets, 0, "cached version & snapshot records must not GET");
    assert!(lists >= 3);

    // Delete and recreate `sym` at version 0 with different metadata: same version key, new ETag.
    lib.delete("sym").await.unwrap();
    lib.write("sym", small_frame(0, 5, 99.0), opts(b"recreated"))
        .await
        .unwrap();
    let fresh = lib.read_metadata("sym", &AsOf::Latest).await.unwrap();
    assert_eq!(fresh.version, 0);
    assert_eq!(fresh.metadata.as_deref(), Some(&b"recreated"[..]));
    assert_eq!(fresh.num_rows, 5);

    // Delete and recreate `snap1` pointing at the recreated version 0: same snapshot key, new ETag.
    lib.delete_snapshot("snap1").await.unwrap();
    lib.snapshot(
        "snap1",
        SnapshotOptions {
            metadata: Some(b"new-snap".to_vec()),
            ..Default::default()
        },
    )
    .await
    .unwrap();
    let snaps = lib.list_snapshots().await.unwrap();
    assert_eq!(snaps.len(), 1);
    assert_eq!(snaps[0].metadata.as_deref(), Some(&b"new-snap"[..]));
    assert_eq!(snaps[0].symbols, vec![("sym".to_string(), 0)]);
}

#[tokio::test]
async fn symbol_manifest_compaction_tombstones_and_recreate() {
    // Local libraries must remain format_version 1 and never create `.m`.
    let local_store = Arc::new(MemoryStorage::new());
    let local_lib = Arctic::with_storage(local_store.clone())
        .create_library("local", LibraryOptions::default())
        .await
        .unwrap();
    let cfg_bytes = local_store
        .get("_qdb/libraries/local")
        .await
        .unwrap()
        .unwrap();
    let cfg_json: serde_json::Value = serde_json::from_slice(&cfg_bytes).unwrap();
    assert_eq!(cfg_json["format_version"], 1);
    for i in 0..35 {
        local_lib
            .write(
                &format!("s{i:02}"),
                small_frame(0, 2, 0.0),
                Default::default(),
            )
            .await
            .unwrap();
    }
    assert_eq!(local_lib.list_symbols().await.unwrap().len(), 35);
    assert!(local_store.get("local/symbols/.m").await.unwrap().is_none());

    // Remote libraries write format_version 5 and lazily compact once >= 32 deltas accumulate.
    let remote = Arc::new(CountingRemote::new());
    let lib = Arctic::with_storage(remote.clone())
        .create_library("rem", LibraryOptions::default())
        .await
        .unwrap();
    let cfg_bytes = remote.get("_qdb/libraries/rem").await.unwrap().unwrap();
    let cfg_json: serde_json::Value = serde_json::from_slice(&cfg_bytes).unwrap();
    assert_eq!(cfg_json["format_version"], 5);

    let mut expected: Vec<String> = (0..40).map(|i| format!("sym_{i:02}")).collect();
    for s in &expected {
        lib.write(s, small_frame(0, 2, 0.0), Default::default())
            .await
            .unwrap();
    }
    assert_eq!(lib.list_symbols().await.unwrap(), expected);

    // Compaction wrote `rem/symbols/.m` and removed the 40 delta markers.
    let sym_keys = remote.list("rem/symbols/").await.unwrap();
    assert_eq!(sym_keys, vec!["rem/symbols/.m"]);

    // Second `list_symbols` fetches `.m` once to warm MetaCache; subsequent calls do 0 GETs, 1 LIST.
    assert_eq!(lib.list_symbols().await.unwrap(), expected);
    remote.reset_counts();
    assert_eq!(lib.list_symbols().await.unwrap(), expected);
    let (gets, lists) = remote.reset_counts();
    assert_eq!(gets, 0);
    assert_eq!(lists, 1);

    // Deleting a compacted symbol writes a tombstone and never resurrects it.
    lib.delete("sym_05").await.unwrap();
    expected.retain(|s| s != "sym_05");
    assert_eq!(lib.list_symbols().await.unwrap(), expected);
    // Compaction cleaned up the tombstone and updated `.m`.
    assert_eq!(
        remote.list("rem/symbols/").await.unwrap(),
        vec!["rem/symbols/.m"]
    );

    // Deleting the last version via `delete_versions` also tombstones the symbol.
    lib.delete_versions("sym_06", &[0]).await.unwrap();
    expected.retain(|s| s != "sym_06");
    assert_eq!(lib.list_symbols().await.unwrap(), expected);
    assert_eq!(
        remote.list("rem/symbols/").await.unwrap(),
        vec!["rem/symbols/.m"]
    );

    // Delete-then-recreate before `list_symbols` runs: both a tombstone and a live symbol exist;
    // `list_symbols` must check ground truth (`has_symbol`) and keep the recreated symbol.
    lib.delete("sym_10").await.unwrap();
    lib.write("sym_10", small_frame(0, 3, 5.0), Default::default())
        .await
        .unwrap();
    assert_eq!(lib.list_symbols().await.unwrap(), expected);
    assert_eq!(
        remote.list("rem/symbols/").await.unwrap(),
        vec!["rem/symbols/.m"]
    );
    assert!(lib.has_symbol("sym_10").await.unwrap());
}

#[tokio::test]
async fn legacy_v4_remote_library_does_not_compact() {
    let remote = Arc::new(CountingRemote::new());
    let arctic = Arctic::with_storage(remote.clone());
    let _ = arctic
        .create_library("legacy", LibraryOptions::default())
        .await
        .unwrap();

    // Downgrade persisted LibraryConfig to format_version 4 (pre-manifest remote library).
    let cfg_bytes = remote.get("_qdb/libraries/legacy").await.unwrap().unwrap();
    let mut cfg: serde_json::Value = serde_json::from_slice(&cfg_bytes).unwrap();
    cfg["format_version"] = serde_json::json!(4);
    remote
        .put(
            "_qdb/libraries/legacy",
            Bytes::from(serde_json::to_vec(&cfg).unwrap()),
            PutMode::Overwrite,
        )
        .await
        .unwrap();

    let lib = arctic.get_library("legacy").await.unwrap();
    for i in 0..35 {
        lib.write(
            &format!("s{i:02}"),
            small_frame(0, 2, 0.0),
            Default::default(),
        )
        .await
        .unwrap();
    }
    assert_eq!(lib.list_symbols().await.unwrap().len(), 35);
    assert!(remote.get("legacy/symbols/.m").await.unwrap().is_none());
    lib.delete("s00").await.unwrap();
    let keys = remote.list("legacy/symbols/").await.unwrap();
    assert!(
        !keys
            .iter()
            .any(|k| k.contains("/.d/") || k.ends_with("/.m"))
    );
}

/// Wrapper that forces `put_if_match` to fail (simulating a concurrent compactor winning CAS).
#[derive(Debug)]
struct FailingCasRemote {
    inner: CountingRemote,
}

#[async_trait]
impl Storage for FailingCasRemote {
    async fn get(&self, key: &str) -> qdb_core::storage::Result<Option<Bytes>> {
        self.inner.get(key).await
    }
    async fn get_ranges(
        &self,
        key: &str,
        ranges: &[Range<u64>],
    ) -> qdb_core::storage::Result<Option<Vec<Bytes>>> {
        self.inner.get_ranges(key, ranges).await
    }
    fn prefers_range_reads(&self) -> bool {
        self.inner.prefers_range_reads()
    }
    async fn put(&self, key: &str, value: Bytes, mode: PutMode) -> qdb_core::storage::Result<()> {
        self.inner.put(key, value, mode).await
    }
    async fn put_if_match(
        &self,
        _key: &str,
        _value: Bytes,
        _etag: Option<&str>,
        _version: Option<&str>,
    ) -> qdb_core::storage::Result<bool> {
        Ok(false)
    }
    async fn delete(&self, key: &str) -> qdb_core::storage::Result<()> {
        self.inner.delete(key).await
    }
    async fn list(&self, prefix: &str) -> qdb_core::storage::Result<Vec<String>> {
        self.inner.list(prefix).await
    }
    async fn list_entries(&self, prefix: &str) -> qdb_core::storage::Result<Vec<ListEntry>> {
        self.inner.list_entries(prefix).await
    }
    async fn delete_many(&self, keys: &[String]) -> qdb_core::storage::Result<()> {
        self.inner.delete_many(keys).await
    }
    fn read_concurrency(&self) -> usize {
        self.inner.read_concurrency()
    }
    fn read_budget(&self) -> Option<&ReadBudget> {
        self.inner.read_budget()
    }
    fn is_remote(&self) -> bool {
        true
    }
    fn describe(&self) -> String {
        "failing-cas-remote".into()
    }
}

#[tokio::test]
async fn symbol_manifest_cas_conflict_preserves_deltas() {
    let remote = Arc::new(FailingCasRemote {
        inner: CountingRemote::new(),
    });
    let lib = Arctic::with_storage(remote.clone())
        .create_library("cas", LibraryOptions::default())
        .await
        .unwrap();

    // First compaction uses PutMode::CreateNew and succeeds.
    for i in 0..35 {
        lib.write(
            &format!("a{i:02}"),
            small_frame(0, 2, 0.0),
            Default::default(),
        )
        .await
        .unwrap();
    }
    assert_eq!(lib.list_symbols().await.unwrap().len(), 35);
    assert_eq!(
        remote.list("cas/symbols/").await.unwrap(),
        vec!["cas/symbols/.m"]
    );

    // Subsequent compaction uses put_if_match, which fails here (simulating CAS loss).
    // Deltas MUST NOT be deleted when CAS fails, and `list_symbols` still returns exact live set.
    lib.delete("a00").await.unwrap();
    lib.write("z99", small_frame(0, 2, 0.0), Default::default())
        .await
        .unwrap();
    let syms = lib.list_symbols().await.unwrap();
    assert_eq!(syms.len(), 35);
    assert!(!syms.contains(&"a00".to_string()));
    assert!(syms.contains(&"z99".to_string()));

    let remaining_keys = remote.list("cas/symbols/").await.unwrap();
    assert!(
        remaining_keys.iter().any(|k| k.contains("/.a/z99/")),
        "CAS loser must not delete add marker: {remaining_keys:?}"
    );
    assert!(
        remaining_keys.iter().any(|k| k.contains("/.d/a00/")),
        "CAS loser must not delete tombstone: {remaining_keys:?}"
    );
}

async fn run_streaming_direct(
    lib: &Library,
    symbol: &str,
    opts: ReadOptions,
) -> (bool, Vec<Vec<u8>>) {
    let DirectPlanOrFallback::Direct(plan) = lib
        .prepare_streaming_direct_read(symbol, &opts, |_, _| true)
        .await
        .unwrap()
    else {
        return (false, Vec::new());
    };
    let rows = plan.total_rows();
    let mut bufs: Vec<Vec<u8>> = plan.widths().iter().map(|&w| vec![0u8; rows * w]).collect();
    let dests: Vec<(*mut u8, usize)> = bufs.iter_mut().map(|b| (b.as_mut_ptr(), b.len())).collect();
    let fallback = unsafe { plan.fetch_and_decode_into(&dests).await.unwrap() };
    (fallback.is_none(), bufs)
}

fn concat_col_bytes(batches: &[RecordBatch], col: usize) -> Vec<u8> {
    let mut out = Vec::new();
    for b in batches {
        let arr = b.column(col);
        let data = arr.to_data();
        let width = match arr.data_type() {
            DataType::Float64 | DataType::Int64 | DataType::Timestamp(_, _) => 8,
            dt => panic!("unexpected type {dt:?}"),
        };
        let buf = data.buffers()[0].as_slice();
        let start = data.offset() * width;
        let len = data.len() * width;
        out.extend_from_slice(&buf[start..start + len]);
    }
    out
}

#[tokio::test]
async fn streaming_direct_plan_whole_ranged_windowed_empty_fallback_and_corrupt() {
    let remote = Arc::new(CountingRemote::new());
    let lib = Arctic::with_storage(remote.clone())
        .create_library(
            "direct",
            LibraryOptions {
                rows_per_segment: 20_000,
                columns_per_segment: 127,
                compression: Compression::Lz4,
            },
        )
        .await
        .unwrap();

    let ts_opts = WriteOptions {
        index_column: Some("ts".into()),
        ..Default::default()
    };
    // 2 full segments (~3.5 MB total), then an update in the middle creating windowed segments.
    lib.write("num", wide_noise_frame(0, 40_000, 10, 1), ts_opts.clone())
        .await
        .unwrap();
    lib.update(
        "num",
        wide_noise_frame(19_900, 50, 10, 2),
        UpdateOptions::default(),
    )
    .await
    .unwrap();

    // 1. Whole-object + windowed direct decode must match `Library::read` bit-for-bit.
    for opts in [
        ReadOptions::default(),
        // 2. Ranged projection (<= 50% of >= 1 MB segments): uses `fetch_ranges` + direct decode.
        ReadOptions {
            columns: Some(vec!["c3".into(), "c7".into()]),
            ..Default::default()
        },
        // 3. Row-range slice crossing the windowed boundary.
        ReadOptions {
            row_range: Some(RowRange::Range {
                start: Some(19_850),
                end: Some(20_100),
            }),
            ..Default::default()
        },
        // 4. Empty read (`head(0)`).
        ReadOptions {
            row_range: Some(RowRange::Head(0)),
            ..Default::default()
        },
    ] {
        let want = lib.read("num", opts.clone()).await.unwrap();
        let (ok, bufs) = run_streaming_direct(&lib, "num", opts.clone()).await;
        assert!(ok, "expected direct decode for {opts:?}");
        assert_eq!(bufs.len(), want.schema.fields().len());
        for (c, buf) in bufs.iter().enumerate() {
            assert_eq!(
                buf,
                &concat_col_bytes(&want.batches, c),
                "col {c} mismatch for {opts:?}"
            );
        }
    }

    // 5. Nullable column must cleanly return `Ok(false)` (fallback), not an error.
    let null_schema = Arc::new(Schema::new(vec![
        Field::new("ts", DataType::Timestamp(TimeUnit::Nanosecond, None), false),
        Field::new("x", DataType::Float64, true),
    ]));
    let ts_arr: Vec<i64> = (0..100).map(|i| i * DAY).collect();
    let x_arr: Vec<Option<f64>> = (0..100).map(|i| (i != 42).then_some(i as f64)).collect();
    let null_batch = RecordBatch::try_new(
        null_schema.clone(),
        vec![
            Arc::new(TimestampNanosecondArray::from(ts_arr)),
            Arc::new(Float64Array::from(x_arr)),
        ],
    )
    .unwrap();
    lib.write(
        "with_nulls",
        InputTable::new(null_schema, vec![null_batch]),
        ts_opts.clone(),
    )
    .await
    .unwrap();
    let (ok, _) = run_streaming_direct(&lib, "with_nulls", ReadOptions::default()).await;
    assert!(!ok, "nullable QDB4 column must trigger fallback");

    // 6. Missing segment must propagate `QdbError::Corrupt`, never mask as `Ok(false)`.
    lib.write("corrupt", small_frame(0, 100, 1.0), ts_opts)
        .await
        .unwrap();
    let data_keys = remote.list("direct/data/corrupt/").await.unwrap();
    assert!(!data_keys.is_empty());
    remote.delete(&data_keys[0]).await.unwrap();
    let DirectPlanOrFallback::Direct(plan) = lib
        .prepare_streaming_direct_read("corrupt", &ReadOptions::default(), |_, _| true)
        .await
        .unwrap()
    else {
        panic!("plan should still be constructed from index");
    };
    let rows = plan.total_rows();
    let mut bufs: Vec<Vec<u8>> = plan.widths().iter().map(|&w| vec![0u8; rows * w]).collect();
    let dests: Vec<(*mut u8, usize)> = bufs.iter_mut().map(|b| (b.as_mut_ptr(), b.len())).collect();
    let err = unsafe { plan.fetch_and_decode_into(&dests).await.unwrap_err() };
    assert!(matches!(err, QdbError::Corrupt { .. }), "got {err:?}");
}

#[tokio::test]
async fn version_list_start_after_tail_and_delete_epoch_invalidation() {
    let storage = Arc::new(CountingRemote::new());
    // Two independent Arctic clients sharing the same remote store, with separate MetaCaches.
    let reader_arctic = Arctic::with_storage(storage.clone());
    let writer_arctic = Arctic::with_storage(storage.clone());
    let writer = writer_arctic
        .create_library("vlib", LibraryOptions::default())
        .await
        .unwrap();
    let reader = reader_arctic.get_library("vlib").await.unwrap();

    for i in 0..5 {
        writer
            .write("s", small_frame(0, 5, i as f64), Default::default())
            .await
            .unwrap();
    }

    // Warm reader's CachedVersionList (5 versions: call 1 observes epoch, call 2 promotes to Ready).
    let v0: Vec<u64> = reader
        .list_versions(Some("s"))
        .await
        .unwrap()
        .into_iter()
        .map(|v| v.version)
        .collect();
    assert_eq!(v0, vec![4, 3, 2, 1, 0]);
    let _ = reader.list_versions(Some("s")).await.unwrap();

    // Repeat call uses `list_entries_after` (`start-after`) and does 0 object GETs.
    storage.reset_counts();
    let v1: Vec<u64> = reader
        .list_versions(Some("s"))
        .await
        .unwrap()
        .into_iter()
        .map(|v| v.version)
        .collect();
    assert_eq!(v1, vec![4, 3, 2, 1, 0]);
    assert_eq!(storage.gets.load(Ordering::SeqCst), 0);
    assert_eq!(storage.lists_after.load(Ordering::SeqCst), 1);

    // Another client writes version 5: `start-after` discovers v5 incrementally without full list.
    writer
        .write("s", small_frame(0, 5, 5.0), Default::default())
        .await
        .unwrap();
    storage.reset_counts();
    let v2: Vec<u64> = reader
        .list_versions(Some("s"))
        .await
        .unwrap()
        .into_iter()
        .map(|v| v.version)
        .collect();
    assert_eq!(v2, vec![5, 4, 3, 2, 1, 0]);
    assert_eq!(storage.lists_after.load(Ordering::SeqCst), 1);

    // Another client deletes an OLDER version (v2): `~e` deletion epoch forces cache invalidation.
    writer.delete_versions("s", &[2]).await.unwrap();
    let v3: Vec<u64> = reader
        .list_versions(Some("s"))
        .await
        .unwrap()
        .into_iter()
        .map(|v| v.version)
        .collect();
    assert_eq!(v3, vec![5, 4, 3, 1, 0]);

    // Next call promotes the new epoch to Ready, and the following call uses `start-after` again.
    let _ = reader.list_versions(Some("s")).await.unwrap();
    storage.reset_counts();
    let v4: Vec<u64> = reader
        .list_versions(Some("s"))
        .await
        .unwrap()
        .into_iter()
        .map(|v| v.version)
        .collect();
    assert_eq!(v4, vec![5, 4, 3, 1, 0]);
    assert_eq!(storage.gets.load(Ordering::SeqCst), 0);
    assert_eq!(storage.lists_after.load(Ordering::SeqCst), 1);

    // Another client prunes all older versions: reader immediately sees only v5.
    writer.prune_previous_versions("s").await.unwrap();
    let v5: Vec<u64> = reader
        .list_versions(Some("s"))
        .await
        .unwrap()
        .into_iter()
        .map(|v| v.version)
        .collect();
    assert_eq!(v5, vec![5]);

    // Another client deletes the entire symbol and recreates 2 fresh versions: reader sees new v0, v1.
    writer.delete("s").await.unwrap();
    assert!(reader.list_versions(Some("s")).await.unwrap().is_empty());
    writer
        .write(
            "s",
            small_frame(0, 3, 10.0),
            WriteOptions {
                metadata: Some(b"fresh0".to_vec()),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    writer
        .write(
            "s",
            small_frame(0, 3, 11.0),
            WriteOptions {
                metadata: Some(b"fresh1".to_vec()),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    let v6: Vec<u64> = reader
        .list_versions(Some("s"))
        .await
        .unwrap()
        .into_iter()
        .map(|v| v.version)
        .collect();
    assert_eq!(v6, vec![1, 0]);
    assert_eq!(
        reader
            .read_metadata("s", &AsOf::Latest)
            .await
            .unwrap()
            .metadata
            .as_deref(),
        Some(&b"fresh1"[..])
    );
}

/// Read-only wrapper that rejects every write with 403 AccessDenied.
#[derive(Debug)]
struct ReadOnlyRemote {
    inner: Arc<CountingRemote>,
    write_attempts: AtomicUsize,
}

#[async_trait]
impl Storage for ReadOnlyRemote {
    async fn get(&self, key: &str) -> qdb_core::storage::Result<Option<Bytes>> {
        self.inner.get(key).await
    }
    async fn put(
        &self,
        _key: &str,
        _value: Bytes,
        _mode: PutMode,
    ) -> qdb_core::storage::Result<()> {
        self.write_attempts.fetch_add(1, Ordering::SeqCst);
        Err(StorageError::Backend("403 AccessDenied".into()))
    }
    async fn put_if_match(
        &self,
        _key: &str,
        _value: Bytes,
        _etag: Option<&str>,
        _version: Option<&str>,
    ) -> qdb_core::storage::Result<bool> {
        self.write_attempts.fetch_add(1, Ordering::SeqCst);
        Err(StorageError::Backend("403 AccessDenied".into()))
    }
    async fn delete(&self, _key: &str) -> qdb_core::storage::Result<()> {
        Err(StorageError::Backend("403 AccessDenied".into()))
    }
    async fn list(&self, prefix: &str) -> qdb_core::storage::Result<Vec<String>> {
        self.inner.list(prefix).await
    }
    async fn list_entries(&self, prefix: &str) -> qdb_core::storage::Result<Vec<ListEntry>> {
        self.inner.list_entries(prefix).await
    }
    async fn list_entries_after(
        &self,
        prefix: &str,
        after: &str,
    ) -> qdb_core::storage::Result<Vec<ListEntry>> {
        self.inner.list_entries_after(prefix, after).await
    }
    fn is_remote(&self) -> bool {
        true
    }
    fn describe(&self) -> String {
        "read-only-remote".into()
    }
}

#[tokio::test]
async fn read_only_client_list_symbols_succeeds_and_backs_off() {
    let backing = Arc::new(CountingRemote::new());
    let writer = Arctic::with_storage(backing.clone())
        .create_library("ro", LibraryOptions::default())
        .await
        .unwrap();
    for i in 0..35 {
        writer
            .write(
                &format!("s{i:02}"),
                small_frame(0, 2, 0.0),
                Default::default(),
            )
            .await
            .unwrap();
    }

    let ro_storage = Arc::new(ReadOnlyRemote {
        inner: backing,
        write_attempts: AtomicUsize::new(0),
    });
    let ro_lib = Arctic::with_storage(ro_storage.clone())
        .get_library("ro")
        .await
        .unwrap();

    // First call triggers compaction, gets 403, records backoff, and still returns all 35 symbols.
    let syms = ro_lib.list_symbols().await.unwrap();
    assert_eq!(syms.len(), 35);
    assert_eq!(ro_storage.write_attempts.load(Ordering::SeqCst), 1);

    // Second call respects backoff: 0 additional write attempts.
    let syms2 = ro_lib.list_symbols().await.unwrap();
    assert_eq!(syms2, syms);
    assert_eq!(ro_storage.write_attempts.load(Ordering::SeqCst), 1);
}

/// Remote store whose conditional updates never apply (no `If-Match` support, or always losing
/// the race); every other operation passes through.
#[derive(Debug)]
struct NoConditionalUpdateRemote {
    inner: Arc<CountingRemote>,
    cas_attempts: AtomicUsize,
}

#[async_trait]
impl Storage for NoConditionalUpdateRemote {
    async fn get(&self, key: &str) -> qdb_core::storage::Result<Option<Bytes>> {
        self.inner.get(key).await
    }
    async fn put(&self, key: &str, value: Bytes, mode: PutMode) -> qdb_core::storage::Result<()> {
        self.inner.put(key, value, mode).await
    }
    async fn put_if_match(
        &self,
        _key: &str,
        _value: Bytes,
        _etag: Option<&str>,
        _version: Option<&str>,
    ) -> qdb_core::storage::Result<bool> {
        self.cas_attempts.fetch_add(1, Ordering::SeqCst);
        Ok(false)
    }
    async fn delete(&self, key: &str) -> qdb_core::storage::Result<()> {
        self.inner.delete(key).await
    }
    async fn delete_many(&self, keys: &[String]) -> qdb_core::storage::Result<()> {
        self.inner.delete_many(keys).await
    }
    async fn list(&self, prefix: &str) -> qdb_core::storage::Result<Vec<String>> {
        self.inner.list(prefix).await
    }
    async fn list_entries(&self, prefix: &str) -> qdb_core::storage::Result<Vec<ListEntry>> {
        self.inner.list_entries(prefix).await
    }
    async fn list_entries_after(
        &self,
        prefix: &str,
        after: &str,
    ) -> qdb_core::storage::Result<Vec<ListEntry>> {
        self.inner.list_entries_after(prefix, after).await
    }
    fn is_remote(&self) -> bool {
        true
    }
    fn describe(&self) -> String {
        "no-cas-remote".into()
    }
}

#[tokio::test]
async fn uncommitted_manifest_update_backs_off() {
    let backing = Arc::new(CountingRemote::new());
    let writer = Arctic::with_storage(backing.clone())
        .create_library("nocas", LibraryOptions::default())
        .await
        .unwrap();
    for i in 0..35 {
        writer
            .write(
                &format!("s{i:02}"),
                small_frame(0, 2, 0.0),
                Default::default(),
            )
            .await
            .unwrap();
    }
    // Writer creates `.m`, then leaves one tombstone behind it.
    assert_eq!(writer.list_symbols().await.unwrap().len(), 35);
    writer.delete("s00").await.unwrap();

    let storage = Arc::new(NoConditionalUpdateRemote {
        inner: backing,
        cas_attempts: AtomicUsize::new(0),
    });
    let lib = Arctic::with_storage(storage.clone())
        .get_library("nocas")
        .await
        .unwrap();

    // The tombstone next to `.m` triggers one conditional update, which does not apply.
    let syms = lib.list_symbols().await.unwrap();
    assert_eq!(syms.len(), 34);
    assert!(!syms.contains(&"s00".to_string()));
    assert_eq!(storage.cas_attempts.load(Ordering::SeqCst), 1);

    // The next call backs off instead of retrying the update.
    assert_eq!(lib.list_symbols().await.unwrap(), syms);
    assert_eq!(storage.cas_attempts.load(Ordering::SeqCst), 1);
}

/// Simulates real GCS semantics under `object_store` 0.14.2: `list_entries` / `list_entries_after`
/// return `version: None` (matching XML `ListContents`), ONLY `get_with_meta` returns the
/// `x-goog-generation` in `version`, and `put_if_match` requires `version` (rejecting with
/// `MissingVersion` otherwise).
#[derive(Debug)]
struct GcsLikeRemote {
    inner: Arc<CountingRemote>,
    generations: std::sync::Mutex<std::collections::HashMap<String, u64>>,
    next_gen: AtomicUsize,
}

impl GcsLikeRemote {
    fn new() -> Self {
        Self {
            inner: Arc::new(CountingRemote::new()),
            generations: std::sync::Mutex::new(std::collections::HashMap::new()),
            next_gen: AtomicUsize::new(1),
        }
    }

    fn bump_gen(&self, key: &str) {
        let g = self.next_gen.fetch_add(1, Ordering::SeqCst) as u64;
        self.generations.lock().unwrap().insert(key.to_string(), g);
    }
}

#[async_trait]
impl Storage for GcsLikeRemote {
    async fn get(&self, key: &str) -> qdb_core::storage::Result<Option<Bytes>> {
        self.inner.get(key).await
    }
    async fn get_with_meta(
        &self,
        key: &str,
    ) -> qdb_core::storage::Result<Option<(Bytes, Option<String>, Option<String>)>> {
        let Some((bytes, etag, _)) = self.inner.get_with_meta(key).await? else {
            return Ok(None);
        };
        let version = self
            .generations
            .lock()
            .unwrap()
            .get(key)
            .map(|g| g.to_string());
        Ok(Some((bytes, etag, version)))
    }
    async fn put(&self, key: &str, value: Bytes, mode: PutMode) -> qdb_core::storage::Result<()> {
        self.inner.put(key, value, mode).await?;
        self.bump_gen(key);
        Ok(())
    }
    async fn put_if_match(
        &self,
        key: &str,
        value: Bytes,
        _etag: Option<&str>,
        version: Option<&str>,
    ) -> qdb_core::storage::Result<bool> {
        // Mirror GCS `object_store` requirement: `version` MUST be passed.
        let want: u64 = version
            .ok_or_else(|| StorageError::Backend("MissingVersion".into()))?
            .parse()
            .map_err(|_| StorageError::Backend("bad generation".into()))?;
        let current = self.generations.lock().unwrap().get(key).copied();
        if current != Some(want) {
            return Ok(false);
        }
        self.inner.put(key, value, PutMode::Overwrite).await?;
        self.bump_gen(key);
        Ok(true)
    }
    async fn delete(&self, key: &str) -> qdb_core::storage::Result<()> {
        self.inner.delete(key).await?;
        self.generations.lock().unwrap().remove(key);
        Ok(())
    }
    async fn delete_many(&self, keys: &[String]) -> qdb_core::storage::Result<()> {
        self.inner.delete_many(keys).await?;
        let mut guard = self.generations.lock().unwrap();
        for k in keys {
            guard.remove(k);
        }
        Ok(())
    }
    async fn list(&self, prefix: &str) -> qdb_core::storage::Result<Vec<String>> {
        self.inner.list(prefix).await
    }
    async fn list_entries(&self, prefix: &str) -> qdb_core::storage::Result<Vec<ListEntry>> {
        // Real `object_store` GCS listings omit `version` (`ListContents` leaves `version: None`).
        let mut entries = self.inner.list_entries(prefix).await?;
        for e in &mut entries {
            e.version = None;
        }
        Ok(entries)
    }
    async fn list_entries_after(
        &self,
        prefix: &str,
        after: &str,
    ) -> qdb_core::storage::Result<Vec<ListEntry>> {
        let mut entries = self.inner.list_entries_after(prefix, after).await?;
        for e in &mut entries {
            e.version = None;
        }
        Ok(entries)
    }
    fn is_remote(&self) -> bool {
        true
    }
    fn describe(&self) -> String {
        "gcs-like-remote".into()
    }
}

#[tokio::test]
async fn gcs_generation_conditional_update_compacts_cleanly() {
    let store = Arc::new(GcsLikeRemote::new());
    let lib = Arctic::with_storage(store.clone())
        .create_library("gcs", LibraryOptions::default())
        .await
        .unwrap();
    for i in 0..35 {
        lib.write(
            &format!("s{i:02}"),
            small_frame(0, 2, 0.0),
            Default::default(),
        )
        .await
        .unwrap();
    }
    // First compaction creates `.m` via CreateNew.
    assert_eq!(lib.list_symbols().await.unwrap().len(), 35);
    assert_eq!(
        store.list("gcs/symbols/").await.unwrap(),
        vec!["gcs/symbols/.m"]
    );

    // Second compaction uses `put_if_match` with GCS `version` generation!
    lib.delete("s00").await.unwrap();
    assert_eq!(lib.list_symbols().await.unwrap().len(), 34);
    assert_eq!(
        store.list("gcs/symbols/").await.unwrap(),
        vec!["gcs/symbols/.m"],
        "GCS generation-based CAS update must compact tombstone away"
    );
}

#[tokio::test]
async fn delete_recreate_during_compaction_never_hides_symbol() {
    let remote = Arc::new(CountingRemote::new());
    let lib = Arctic::with_storage(remote.clone())
        .create_library("race", LibraryOptions::default())
        .await
        .unwrap();
    for i in 0..35 {
        lib.write(
            &format!("s{i:02}"),
            small_frame(0, 2, 0.0),
            Default::default(),
        )
        .await
        .unwrap();
    }
    // Snapshot the delta keys that a compactor would have observed before a delete+recreate.
    let observed_deltas: Vec<String> = remote
        .list("race/symbols/")
        .await
        .unwrap()
        .into_iter()
        .filter(|k| k.contains("/.a/s05/"))
        .collect();
    assert_eq!(observed_deltas.len(), 1);

    // Delete `s05` and immediately re-create it: new write creates a distinct `.a/s05/{uuid2}`.
    lib.delete("s05").await.unwrap();
    lib.write("s05", small_frame(0, 3, 9.0), Default::default())
        .await
        .unwrap();

    // Simulate a slow compactor that had observed `s05` absent, committed `.m` without `s05`,
    // and deleted the exact delta keys it had observed earlier (`observed_deltas`).
    let mut others: Vec<String> = (0..35)
        .filter(|&i| i != 5)
        .map(|i| format!("s{i:02}"))
        .collect();
    others.sort();
    let manifest = serde_json::json!({
        "format_version": 5,
        "nonce": "stale-compactor",
        "symbols": others,
    });
    remote
        .put(
            "race/symbols/.m",
            Bytes::from(serde_json::to_vec(&manifest).unwrap()),
            PutMode::Overwrite,
        )
        .await
        .unwrap();
    remote.delete_many(&observed_deltas).await.unwrap();

    // Because v5 add markers have unique UUIDs, the recreated `.a/s05/{uuid2}` survived and
    // `list_symbols` MUST still include `s05`!
    let listed = lib.list_symbols().await.unwrap();
    assert!(listed.contains(&"s05".to_string()));
    assert_eq!(listed.len(), 35);
}

#[tokio::test]
async fn pending_delete_marker_disables_version_list_cache_on_crash() {
    let storage = Arc::new(CountingRemote::new());
    let writer = Arctic::with_storage(storage.clone())
        .create_library("crash", LibraryOptions::default())
        .await
        .unwrap();
    let reader = Arctic::with_storage(storage.clone())
        .get_library("crash")
        .await
        .unwrap();
    for i in 0..4 {
        writer
            .write("s", small_frame(0, 5, i as f64), Default::default())
            .await
            .unwrap();
    }
    // Warm reader cache (v0..=v3).
    assert_eq!(reader.list_versions(Some("s")).await.unwrap().len(), 4);

    // Simulate a deleter that wrote `~d/{uuid}` and deleted v1, then crashed BEFORE bumping `~e`.
    storage
        .put(
            "crash/versions/s/~d/crashed-deleter",
            Bytes::new(),
            PutMode::Overwrite,
        )
        .await
        .unwrap();
    storage
        .delete("crash/versions/s/00000000000000000001")
        .await
        .unwrap();

    // Reader must see `~d/` in `start-after`, invalidate cache, and return [3, 2, 0] (NO phantom v1).
    let live: Vec<u64> = reader
        .list_versions(Some("s"))
        .await
        .unwrap()
        .into_iter()
        .map(|v| v.version)
        .collect();
    assert_eq!(live, vec![3, 2, 0]);
}

/// Non-remote view over an existing backing store (simulates syncing a v5 S3 bucket to `file://`).
#[derive(Debug)]
struct NonRemoteView(Arc<CountingRemote>);

#[async_trait]
impl Storage for NonRemoteView {
    async fn get(&self, key: &str) -> qdb_core::storage::Result<Option<Bytes>> {
        self.0.get(key).await
    }
    async fn put(&self, key: &str, value: Bytes, mode: PutMode) -> qdb_core::storage::Result<()> {
        self.0.put(key, value, mode).await
    }
    async fn delete(&self, key: &str) -> qdb_core::storage::Result<()> {
        self.0.delete(key).await
    }
    async fn delete_many(&self, keys: &[String]) -> qdb_core::storage::Result<()> {
        self.0.delete_many(keys).await
    }
    async fn list(&self, prefix: &str) -> qdb_core::storage::Result<Vec<String>> {
        self.0.list(prefix).await
    }
    fn is_remote(&self) -> bool {
        false
    }
    fn describe(&self) -> String {
        "non-remote-view".into()
    }
}

#[tokio::test]
async fn v5_library_opened_via_non_remote_storage_reads_manifest_and_writes_tombstones() {
    let remote = Arc::new(CountingRemote::new());
    let remote_lib = Arctic::with_storage(remote.clone())
        .create_library("synced", LibraryOptions::default())
        .await
        .unwrap();
    for i in 0..35 {
        remote_lib
            .write(
                &format!("s{i:02}"),
                small_frame(0, 2, 0.0),
                Default::default(),
            )
            .await
            .unwrap();
    }
    // Compact on remote store into `.m`.
    assert_eq!(remote_lib.list_symbols().await.unwrap().len(), 35);
    assert_eq!(
        remote.list("synced/symbols/").await.unwrap(),
        vec!["synced/symbols/.m"]
    );

    // Open the exact same v5 library through a non-remote Storage wrapper (`is_remote() == false`).
    let local_lib = Arctic::with_storage(Arc::new(NonRemoteView(remote.clone())))
        .get_library("synced")
        .await
        .unwrap();
    let syms = local_lib.list_symbols().await.unwrap();
    assert_eq!(syms.len(), 35);
    assert!(!syms.iter().any(|s| s.starts_with('.')));

    // Deleting through the non-remote wrapper must still write a v5 tombstone and `~e` so remote
    // readers never see stale state.
    local_lib.delete("s03").await.unwrap();
    assert_eq!(local_lib.list_symbols().await.unwrap().len(), 34);
    assert_eq!(remote_lib.list_symbols().await.unwrap().len(), 34);
}

#[tokio::test]
async fn nullable_segments_avoid_double_download_and_double_plan() {
    let remote = Arc::new(CountingRemote::new());
    let lib = Arctic::with_storage(remote.clone())
        .create_library(
            "nulls",
            LibraryOptions {
                rows_per_segment: 100,
                columns_per_segment: 127,
                compression: Compression::Lz4,
            },
        )
        .await
        .unwrap();

    // 8 segments (800 rows); segment 0 has a null so fallback reuses its prefetched bytes and
    // cancels remaining downloads; also test a table where only the last segment has a null.
    let schema = Arc::new(Schema::new(vec![
        Field::new("ts", DataType::Timestamp(TimeUnit::Nanosecond, None), false),
        Field::new("x", DataType::Float64, true),
    ]));
    let ts_arr: Vec<i64> = (0..800).map(|i| i * DAY).collect();
    let x_arr: Vec<Option<f64>> = (0..800).map(|i| (i != 5).then_some(i as f64)).collect();
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(TimestampNanosecondArray::from(ts_arr.clone())),
            Arc::new(Float64Array::from(x_arr)),
        ],
    )
    .unwrap();
    lib.write(
        "s",
        InputTable::new(schema.clone(), vec![batch]),
        WriteOptions {
            index_column: Some("ts".into()),
            ..Default::default()
        },
    )
    .await
    .unwrap();

    // Warm metadata (version + index) so we strictly measure data-segment GETs and LISTs.
    let _ = lib.read_metadata("s", &AsOf::Latest).await.unwrap();
    let _ = lib.get_description("s", &AsOf::Latest).await.unwrap();

    // Cold read #1: `prepare_streaming_direct_read` -> `fetch_and_decode_into` falls back and
    // hands already-downloaded segments to `read_prepared` -> only 1 LIST (zero double planning)
    // and `read_prepared` returns all 800 rows accurately.
    remote.reset_counts();
    let DirectPlanOrFallback::Direct(plan) = lib
        .prepare_streaming_direct_read("s", &ReadOptions::default(), |_, _| true)
        .await
        .unwrap()
    else {
        panic!("expected Direct on first read");
    };
    let rows = plan.total_rows();
    let mut bufs: Vec<Vec<u8>> = plan.widths().iter().map(|&w| vec![0u8; rows * w]).collect();
    let dests: Vec<(*mut u8, usize)> = bufs.iter_mut().map(|b| (b.as_mut_ptr(), b.len())).collect();
    let fallback = unsafe { plan.fetch_and_decode_into(&dests).await.unwrap() }
        .expect("nullable segment must trigger fallback");
    let got = lib.read_prepared(fallback, true, false).await.unwrap();
    let (gets1, lists1) = remote.reset_counts();
    assert_eq!(got.num_rows(), 800);
    assert_eq!(lists1, 1, "must plan only once");
    assert!(
        gets1 < 16,
        "fallback must reuse prefetched segments instead of double-downloading all 8 (got {gets1} GETs)"
    );

    // Warm read #2: `non_direct_indexes` skips `StreamingDirectPlan` altogether -> direct Fallback,
    // strictly 1 LIST and strictly 8 GETs!
    remote.reset_counts();
    let DirectPlanOrFallback::Fallback(prepared) = lib
        .prepare_streaming_direct_read("s", &ReadOptions::default(), |_, _| true)
        .await
        .unwrap()
    else {
        panic!("expected cached non_direct_indexes to skip direct plan on second read");
    };
    let got2 = lib.read_prepared(prepared, true, false).await.unwrap();
    let (gets2, lists2) = remote.reset_counts();
    assert_eq!(got2.num_rows(), 800);
    assert_eq!(lists2, 1);
    assert_eq!(gets2, 8);
}

#[tokio::test]
async fn streaming_direct_plan_drop_drains_blocking_tasks_before_freeing_buffers() {
    let remote = Arc::new(CountingRemote::new());
    let lib = Arctic::with_storage(remote.clone())
        .create_library(
            "drain",
            LibraryOptions {
                rows_per_segment: 5_000,
                columns_per_segment: 127,
                compression: Compression::Lz4,
            },
        )
        .await
        .unwrap();
    lib.write(
        "num",
        wide_noise_frame(0, 20_000, 10, 7),
        WriteOptions {
            index_column: Some("ts".into()),
            ..Default::default()
        },
    )
    .await
    .unwrap();

    // Poll `fetch_and_decode_into` briefly and drop it mid-flight; `DrainGuard` must wait for
    // any spawned blocking workers before `bufs` are dropped right after.
    let DirectPlanOrFallback::Direct(plan) = lib
        .prepare_streaming_direct_read("num", &ReadOptions::default(), |_, _| true)
        .await
        .unwrap()
    else {
        panic!("expected Direct plan");
    };
    let rows = plan.total_rows();
    let mut bufs: Vec<Vec<u8>> = plan.widths().iter().map(|&w| vec![0u8; rows * w]).collect();
    let dests: Vec<(*mut u8, usize)> = bufs.iter_mut().map(|b| (b.as_mut_ptr(), b.len())).collect();
    {
        let fut = unsafe { plan.fetch_and_decode_into(&dests) };
        tokio::pin!(fut);
        // Poll once to kick off downloads/decodes, then cancel by dropping `fut`.
        tokio::select! {
            biased;
            _ = &mut fut => {},
            _ = tokio::task::yield_now() => {},
        };
    }
    // `DrainGuard` already ran on drop of `fut`, so freeing `bufs` here is sound.
    drop(bufs);
}

/// Wrapper that invokes a hook right before `delete_many` deletes version keys, reproducing a
/// concurrent `list_symbols` compaction landing between the pre-emptive tombstone and version
/// deletion (Council R2 Opus #1 / Fable H1).
#[derive(Debug)]
struct HookOnVersionDelete {
    inner: Arc<CountingRemote>,
    fired: std::sync::atomic::AtomicBool,
    observer: std::sync::Mutex<Option<Library>>,
    /// Fail the first version listing after the hooked `delete_many`.
    fail_next_version_list: std::sync::atomic::AtomicBool,
}

#[async_trait]
impl Storage for HookOnVersionDelete {
    async fn get(&self, key: &str) -> qdb_core::storage::Result<Option<Bytes>> {
        self.inner.get(key).await
    }
    async fn get_with_meta(
        &self,
        key: &str,
    ) -> qdb_core::storage::Result<Option<(Bytes, Option<String>, Option<String>)>> {
        self.inner.get_with_meta(key).await
    }
    async fn put(&self, key: &str, value: Bytes, mode: PutMode) -> qdb_core::storage::Result<()> {
        self.inner.put(key, value, mode).await
    }
    async fn put_if_match(
        &self,
        key: &str,
        value: Bytes,
        etag: Option<&str>,
        version: Option<&str>,
    ) -> qdb_core::storage::Result<bool> {
        self.inner.put_if_match(key, value, etag, version).await
    }
    async fn delete(&self, key: &str) -> qdb_core::storage::Result<()> {
        self.inner.delete(key).await
    }
    async fn delete_many(&self, keys: &[String]) -> qdb_core::storage::Result<()> {
        if keys.iter().any(|k| k.contains("/versions/")) && !self.fired.swap(true, Ordering::SeqCst)
        {
            let obs = self.observer.lock().unwrap().clone();
            if let Some(obs) = obs {
                // Concurrent reader lists & compacts the pre-emptive tombstone while versions still exist!
                let _ = obs.list_symbols().await;
            }
        }
        self.inner.delete_many(keys).await
    }
    async fn list(&self, prefix: &str) -> qdb_core::storage::Result<Vec<String>> {
        self.inner.list(prefix).await
    }
    async fn list_entries(&self, prefix: &str) -> qdb_core::storage::Result<Vec<ListEntry>> {
        if prefix.contains("/versions/")
            && self.fired.load(Ordering::SeqCst)
            && self.fail_next_version_list.swap(false, Ordering::SeqCst)
        {
            return Err(StorageError::Backend("503 SlowDown".into()));
        }
        self.inner.list_entries(prefix).await
    }
    async fn list_entries_after(
        &self,
        prefix: &str,
        after: &str,
    ) -> qdb_core::storage::Result<Vec<ListEntry>> {
        self.inner.list_entries_after(prefix, after).await
    }
    fn is_remote(&self) -> bool {
        true
    }
    fn describe(&self) -> String {
        "hook-on-version-delete".into()
    }
}

#[tokio::test]
async fn preemptive_tombstone_compacted_during_delete_never_strands_symbol() {
    let backing = Arc::new(CountingRemote::new());
    let observer = Arctic::with_storage(backing.clone())
        .create_library("strand", LibraryOptions::default())
        .await
        .unwrap();
    for i in 0..35 {
        observer
            .write(
                &format!("s{i:02}"),
                small_frame(0, 2, 0.0),
                Default::default(),
            )
            .await
            .unwrap();
    }
    // Compact into `.m`.
    assert_eq!(observer.list_symbols().await.unwrap().len(), 35);

    let hooked = Arc::new(HookOnVersionDelete {
        inner: backing.clone(),
        fired: std::sync::atomic::AtomicBool::new(false),
        observer: std::sync::Mutex::new(Some(observer.clone())),
        fail_next_version_list: std::sync::atomic::AtomicBool::new(false),
    });
    let deleter = Arctic::with_storage(hooked)
        .get_library("strand")
        .await
        .unwrap();
    deleter.delete("s05").await.unwrap();

    // Post-delete tombstone must ensure `s05` is NOT stranded in `.m`.
    assert!(!observer.has_symbol("s05").await.unwrap());
    let syms = observer.list_symbols().await.unwrap();
    assert!(!syms.contains(&"s05".to_string()), "s05 stranded: {syms:?}");
    assert_eq!(syms.len(), 34);
}

#[tokio::test]
async fn failed_listing_after_delete_never_strands_symbol() {
    let backing = Arc::new(CountingRemote::new());
    let observer = Arctic::with_storage(backing.clone())
        .create_library("strand2", LibraryOptions::default())
        .await
        .unwrap();
    for i in 0..35 {
        observer
            .write(
                &format!("s{i:02}"),
                small_frame(0, 2, 0.0),
                Default::default(),
            )
            .await
            .unwrap();
    }
    assert_eq!(observer.list_symbols().await.unwrap().len(), 35);

    // A concurrent compaction removes the pre-emptive tombstone while the versions still exist,
    // then the deleter's post-delete version listing fails.
    let hooked = Arc::new(HookOnVersionDelete {
        inner: backing.clone(),
        fired: std::sync::atomic::AtomicBool::new(false),
        observer: std::sync::Mutex::new(Some(observer.clone())),
        fail_next_version_list: std::sync::atomic::AtomicBool::new(true),
    });
    let deleter = Arctic::with_storage(hooked)
        .get_library("strand2")
        .await
        .unwrap();
    assert!(deleter.delete("s05").await.is_err());

    assert!(!observer.has_symbol("s05").await.unwrap());
    let syms = observer.list_symbols().await.unwrap();
    assert!(!syms.contains(&"s05".to_string()), "s05 stranded: {syms:?}");
    assert_eq!(syms.len(), 34);
}

/// Simulates a non-atomic multi-page full listing where a delete starts and completes mid-list,
/// so page 1 returns a soon-deleted version while the end of the listing sees the post-delete `~e`
/// epoch (Council R2 Opus #2 / Fable L1).
#[derive(Debug)]
struct NonAtomicFullListStorage {
    inner: Arc<CountingRemote>,
    inject_once: std::sync::atomic::AtomicBool,
    deleter: std::sync::Mutex<Option<Library>>,
    /// Reader (sharing the outer reader's cache) that runs a complete listing while the torn
    /// listing is still in flight.
    overlapping: std::sync::Mutex<Option<Library>>,
}

#[async_trait]
impl Storage for NonAtomicFullListStorage {
    async fn get(&self, key: &str) -> qdb_core::storage::Result<Option<Bytes>> {
        self.inner.get(key).await
    }
    async fn put(&self, key: &str, value: Bytes, mode: PutMode) -> qdb_core::storage::Result<()> {
        self.inner.put(key, value, mode).await
    }
    async fn delete(&self, key: &str) -> qdb_core::storage::Result<()> {
        self.inner.delete(key).await
    }
    async fn delete_many(&self, keys: &[String]) -> qdb_core::storage::Result<()> {
        self.inner.delete_many(keys).await
    }
    async fn list(&self, prefix: &str) -> qdb_core::storage::Result<Vec<String>> {
        self.inner.list(prefix).await
    }
    async fn list_entries(&self, prefix: &str) -> qdb_core::storage::Result<Vec<ListEntry>> {
        let mut entries = self.inner.list_entries(prefix).await?;
        if prefix.contains("/versions/s/") && self.inject_once.swap(false, Ordering::SeqCst) {
            let del = self.deleter.lock().unwrap().clone();
            if let Some(del) = del {
                // Delete v1 AFTER page 1 captured v1, then append the new `~e` as page 2 would see it.
                del.delete_versions("s", &[1]).await.unwrap();
                let post = self.inner.list_entries(prefix).await?;
                entries.retain(|e| !e.key.ends_with("/~e") && !e.key.contains("/~d/"));
                for e in post {
                    if e.key.ends_with("/~e") || e.key.contains("/~d/") {
                        entries.push(e);
                    }
                }
                entries.sort_by(|a, b| a.key.cmp(&b.key));
                let overlapping = self.overlapping.lock().unwrap().clone();
                if let Some(reader) = overlapping {
                    reader.list_versions(Some("s")).await.unwrap();
                }
            }
        }
        Ok(entries)
    }
    async fn list_entries_after(
        &self,
        prefix: &str,
        after: &str,
    ) -> qdb_core::storage::Result<Vec<ListEntry>> {
        self.inner.list_entries_after(prefix, after).await
    }
    fn is_remote(&self) -> bool {
        true
    }
    fn describe(&self) -> String {
        "non-atomic-full-list".into()
    }
}

#[tokio::test]
async fn non_atomic_full_listing_never_caches_phantom_deleted_version() {
    let backing = Arc::new(CountingRemote::new());
    let writer = Arctic::with_storage(backing.clone())
        .create_library("paged", LibraryOptions::default())
        .await
        .unwrap();
    for i in 0..4 {
        writer
            .write("s", small_frame(0, 3, i as f64), Default::default())
            .await
            .unwrap();
    }
    let storage = Arc::new(NonAtomicFullListStorage {
        inner: backing,
        inject_once: std::sync::atomic::AtomicBool::new(false),
        deleter: std::sync::Mutex::new(Some(writer)),
        overlapping: std::sync::Mutex::new(None),
    });
    let reader = Arctic::with_storage(storage.clone())
        .get_library("paged")
        .await
        .unwrap();
    // Warm the reader's version-record cache, so a phantom entry in a cached version list would
    // resolve to the cached (deleted) record instead of a 404.
    assert_eq!(reader.list_versions(Some("s")).await.unwrap().len(), 4);

    // This call experiences the torn multi-page listing: the stale list must not be cached
    // under the new epoch.
    storage.inject_once.store(true, Ordering::SeqCst);
    let _ = reader.list_versions(Some("s")).await.unwrap();

    // Steady-state next call must NOT return phantom deleted version 1.
    let live: Vec<u64> = reader
        .list_versions(Some("s"))
        .await
        .unwrap()
        .into_iter()
        .map(|v| v.version)
        .collect();
    assert_eq!(live, vec![3, 2, 0]);
}

#[tokio::test]
async fn overlapping_full_listings_never_promote_a_torn_listing() {
    let backing = Arc::new(CountingRemote::new());
    let writer = Arctic::with_storage(backing.clone())
        .create_library("paged2", LibraryOptions::default())
        .await
        .unwrap();
    for i in 0..4 {
        writer
            .write("s", small_frame(0, 3, i as f64), Default::default())
            .await
            .unwrap();
    }
    let storage = Arc::new(NonAtomicFullListStorage {
        inner: backing,
        inject_once: std::sync::atomic::AtomicBool::new(false),
        deleter: std::sync::Mutex::new(Some(writer)),
        overlapping: std::sync::Mutex::new(None),
    });
    let reader = Arctic::with_storage(storage.clone())
        .get_library("paged2")
        .await
        .unwrap();
    // Warm the version-record cache (see the test above).
    assert_eq!(reader.list_versions(Some("s")).await.unwrap().len(), 4);

    // While the torn listing is in flight, a second call completes a clean listing and records
    // the post-delete epoch. The torn listing started before that observation, so it must not
    // be promoted to the `start-after` cache.
    *storage.overlapping.lock().unwrap() = Some(reader.clone());
    storage.inject_once.store(true, Ordering::SeqCst);
    let _ = reader.list_versions(Some("s")).await.unwrap();

    for _ in 0..3 {
        let live: Vec<u64> = reader
            .list_versions(Some("s"))
            .await
            .unwrap()
            .into_iter()
            .map(|v| v.version)
            .collect();
        assert_eq!(live, vec![3, 2, 0]);
    }
}

#[tokio::test]
async fn stale_add_marker_not_resurrected_during_compaction() {
    let remote = Arc::new(CountingRemote::new());
    let lib = Arctic::with_storage(remote.clone())
        .create_library("staleadd", LibraryOptions::default())
        .await
        .unwrap();
    for i in 0..35 {
        lib.write(
            &format!("s{i:02}"),
            small_frame(0, 2, 0.0),
            Default::default(),
        )
        .await
        .unwrap();
    }
    assert_eq!(lib.list_symbols().await.unwrap().len(), 35);

    // Inject an orphaned `.a/ghost/{uuid}` add marker whose versions do NOT exist (simulating a
    // stale add marker from concurrent compaction or partial delete) plus a tombstone to trigger
    // compaction.
    remote
        .put(
            "staleadd/symbols/.a/ghost/staleuuid",
            Bytes::new(),
            PutMode::Overwrite,
        )
        .await
        .unwrap();
    remote
        .put(
            "staleadd/symbols/.d/s00/trigger",
            Bytes::new(),
            PutMode::Overwrite,
        )
        .await
        .unwrap();

    // Compaction must check `has_symbol("ghost")`, find false, omit it from `.m`, and clean up.
    let syms = lib.list_symbols().await.unwrap();
    assert!(!syms.contains(&"ghost".to_string()));
    assert_eq!(syms.len(), 35);
    assert_eq!(
        remote.list("staleadd/symbols/").await.unwrap(),
        vec!["staleadd/symbols/.m"]
    );
}

#[tokio::test]
async fn writer_opportunistic_compaction_bounds_add_markers() {
    let remote = Arc::new(CountingRemote::new());
    let lib = Arctic::with_storage(remote.clone())
        .create_library("appendheavy", LibraryOptions::default())
        .await
        .unwrap();
    // 150 commits to one symbol with ZERO `list_symbols()` calls.
    for i in 0..150 {
        lib.write("hot", small_frame(0, 2, i as f64), Default::default())
            .await
            .unwrap();
    }
    // Opportunistic compaction at commits 64 and 128 must keep `.a/` markers bounded (< 64).
    let keys = remote.list("appendheavy/symbols/").await.unwrap();
    assert!(
        keys.len() <= 30,
        "expected bounded symbol markers after 150 commits, found {}",
        keys.len()
    );
    assert!(keys.iter().any(|k| k.ends_with("/.m")));
    assert_eq!(lib.list_symbols().await.unwrap(), vec!["hot"]);
}

/// Tracks peak concurrent `get` calls to verify `list_versions(None)` never fans out to
/// `read_concurrency²` (Council R2 Fable M2).
#[derive(Debug)]
struct ConcurrencyTrackingRemote {
    inner: Arc<CountingRemote>,
    concurrency: usize,
    in_flight: AtomicUsize,
    peak: AtomicUsize,
}

#[async_trait]
impl Storage for ConcurrencyTrackingRemote {
    async fn get(&self, key: &str) -> qdb_core::storage::Result<Option<Bytes>> {
        let cur = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
        self.peak.fetch_max(cur, Ordering::SeqCst);
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        let res = self.inner.get(key).await;
        self.in_flight.fetch_sub(1, Ordering::SeqCst);
        res
    }
    async fn get_with_meta(
        &self,
        key: &str,
    ) -> qdb_core::storage::Result<Option<(Bytes, Option<String>, Option<String>)>> {
        self.inner.get_with_meta(key).await
    }
    async fn put(&self, key: &str, value: Bytes, mode: PutMode) -> qdb_core::storage::Result<()> {
        self.inner.put(key, value, mode).await
    }
    async fn put_if_match(
        &self,
        key: &str,
        value: Bytes,
        etag: Option<&str>,
        version: Option<&str>,
    ) -> qdb_core::storage::Result<bool> {
        self.inner.put_if_match(key, value, etag, version).await
    }
    async fn delete(&self, key: &str) -> qdb_core::storage::Result<()> {
        self.inner.delete(key).await
    }
    async fn delete_many(&self, keys: &[String]) -> qdb_core::storage::Result<()> {
        self.inner.delete_many(keys).await
    }
    async fn list(&self, prefix: &str) -> qdb_core::storage::Result<Vec<String>> {
        self.inner.list(prefix).await
    }
    async fn list_entries(&self, prefix: &str) -> qdb_core::storage::Result<Vec<ListEntry>> {
        self.inner.list_entries(prefix).await
    }
    async fn list_entries_after(
        &self,
        prefix: &str,
        after: &str,
    ) -> qdb_core::storage::Result<Vec<ListEntry>> {
        self.inner.list_entries_after(prefix, after).await
    }
    fn read_concurrency(&self) -> usize {
        self.concurrency
    }
    fn is_remote(&self) -> bool {
        true
    }
    fn describe(&self) -> String {
        "concurrency-tracking".into()
    }
}

#[tokio::test]
async fn list_versions_all_symbols_bounds_concurrent_gets() {
    let backing = Arc::new(CountingRemote::new());
    let writer = Arctic::with_storage(backing.clone())
        .create_library("fanout", LibraryOptions::default())
        .await
        .unwrap();
    for s in 0..8 {
        for v in 0..4 {
            writer
                .write(
                    &format!("sym{s}"),
                    small_frame(0, 2, v as f64),
                    Default::default(),
                )
                .await
                .unwrap();
        }
    }
    let tracked = Arc::new(ConcurrencyTrackingRemote {
        inner: backing,
        concurrency: 4,
        in_flight: AtomicUsize::new(0),
        peak: AtomicUsize::new(0),
    });
    let reader = Arctic::with_storage(tracked.clone())
        .get_library("fanout")
        .await
        .unwrap();
    let all = reader.list_versions(None).await.unwrap();
    assert_eq!(all.len(), 32);
    let peak = tracked.peak.load(Ordering::SeqCst);
    assert!(
        peak <= 4,
        "list_versions(None) must cap concurrent GETs at read_concurrency (4), observed peak {peak}"
    );
}

#[tokio::test]
async fn expired_pending_delete_marker_reaped_on_next_delete() {
    let storage = Arc::new(CountingRemote::new());
    let lib = Arctic::with_storage(storage.clone())
        .create_library("reap", LibraryOptions::default())
        .await
        .unwrap();
    for i in 0..4 {
        lib.write("s", small_frame(0, 3, i as f64), Default::default())
            .await
            .unwrap();
    }
    // Inject an expired timestamped `~d/` marker (timestamp = 1s since epoch) and a fresh one.
    let now_secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs();
    let expired_key = "reap/versions/s/~d/000000000001_expired";
    let fresh_key = format!("reap/versions/s/~d/{now_secs:012}_fresh");
    storage
        .put(expired_key, Bytes::new(), PutMode::Overwrite)
        .await
        .unwrap();
    storage
        .put(&fresh_key, Bytes::new(), PutMode::Overwrite)
        .await
        .unwrap();

    lib.delete_versions("s", &[0]).await.unwrap();

    // Expired marker must be reaped; fresh concurrent marker must be preserved.
    let remaining = storage.list("reap/versions/s/~d/").await.unwrap();
    assert!(!remaining.contains(&expired_key.to_string()));
    assert!(remaining.contains(&fresh_key));
}

#[tokio::test]
async fn non_direct_index_cache_scoped_to_requested_columns() {
    let remote = Arc::new(CountingRemote::new());
    let lib = Arctic::with_storage(remote.clone())
        .create_library("colscope", LibraryOptions::default())
        .await
        .unwrap();
    let schema = Arc::new(Schema::new(vec![
        Field::new("ts", DataType::Timestamp(TimeUnit::Nanosecond, None), false),
        Field::new("x_null", DataType::Float64, true),
        Field::new("y_clean", DataType::Float64, true),
    ]));
    let ts: Vec<i64> = (0..100).map(|i| i * DAY).collect();
    let x_null: Vec<Option<f64>> = (0..100).map(|i| (i != 10).then_some(i as f64)).collect();
    let y_clean: Vec<f64> = (0..100).map(|i| i as f64 * 2.0).collect();
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(TimestampNanosecondArray::from(ts)),
            Arc::new(Float64Array::from(x_null)),
            Arc::new(Float64Array::from(y_clean)),
        ],
    )
    .unwrap();
    lib.write(
        "s",
        InputTable::new(schema, vec![batch]),
        WriteOptions {
            index_column: Some("ts".into()),
            ..Default::default()
        },
    )
    .await
    .unwrap();

    // Reading `x_null` falls back and records `(index_key, [0, 1])` as non-direct.
    let (ok_null, _) = run_streaming_direct(
        &lib,
        "s",
        ReadOptions {
            columns: Some(vec!["x_null".into()]),
            ..Default::default()
        },
    )
    .await;
    assert!(!ok_null);

    // Reading ONLY `y_clean` of the SAME version must still take the StreamingDirectPlan fast path!
    let (ok_clean, _) = run_streaming_direct(
        &lib,
        "s",
        ReadOptions {
            columns: Some(vec!["y_clean".into()]),
            ..Default::default()
        },
    )
    .await;
    assert!(
        ok_clean,
        "non-null column subset must still decode directly even after nullable column fell back"
    );
}

/// Version-list marker names under `{lib}/versions/{sym}/`: pending deletions and the epoch.
const PENDING_MARKER_DIR: &str = "~d/";
const EPOCH_MARKER: &str = "~e";

/// Splits one listing of `versions/s/` into two pages right after the first marker key, and lets
/// an in-flight delete finish (bump the epoch, remove its pending marker) between the two pages.
#[derive(Debug)]
struct MarkerBoundaryPaged {
    inner: Arc<CountingRemote>,
    armed: std::sync::atomic::AtomicBool,
}

impl MarkerBoundaryPaged {
    async fn paged(
        &self,
        prefix: &str,
        entries: Vec<ListEntry>,
    ) -> qdb_core::storage::Result<Vec<ListEntry>> {
        if !(prefix.ends_with("/versions/s/") && self.armed.swap(false, Ordering::SeqCst)) {
            return Ok(entries);
        }
        let markers = format!("{prefix}~");
        let cut = entries
            .iter()
            .position(|e| e.key.starts_with(&markers))
            .map_or(entries.len(), |i| i + 1);
        let mut page = entries[..cut].to_vec();
        let last = page.last().map(|e| e.key.clone()).unwrap_or_default();
        // The deleter finishes between the two page requests.
        let pending = self
            .inner
            .list(&format!("{prefix}{PENDING_MARKER_DIR}"))
            .await?;
        self.inner
            .put(
                &format!("{prefix}{EPOCH_MARKER}"),
                Bytes::from_static(b"new-epoch"),
                PutMode::Overwrite,
            )
            .await?;
        self.inner.delete_many(&pending).await?;
        page.extend(self.inner.list_entries_after(prefix, &last).await?);
        Ok(page)
    }
}

#[async_trait]
impl Storage for MarkerBoundaryPaged {
    async fn get(&self, key: &str) -> qdb_core::storage::Result<Option<Bytes>> {
        self.inner.get(key).await
    }
    async fn put(&self, key: &str, value: Bytes, mode: PutMode) -> qdb_core::storage::Result<()> {
        self.inner.put(key, value, mode).await
    }
    async fn delete(&self, key: &str) -> qdb_core::storage::Result<()> {
        self.inner.delete(key).await
    }
    async fn delete_many(&self, keys: &[String]) -> qdb_core::storage::Result<()> {
        self.inner.delete_many(keys).await
    }
    async fn list(&self, prefix: &str) -> qdb_core::storage::Result<Vec<String>> {
        self.inner.list(prefix).await
    }
    async fn list_entries(&self, prefix: &str) -> qdb_core::storage::Result<Vec<ListEntry>> {
        let entries = self.inner.list_entries(prefix).await?;
        self.paged(prefix, entries).await
    }
    async fn list_entries_after(
        &self,
        prefix: &str,
        after: &str,
    ) -> qdb_core::storage::Result<Vec<ListEntry>> {
        let entries = self.inner.list_entries_after(prefix, after).await?;
        self.paged(prefix, entries).await
    }
    fn is_remote(&self) -> bool {
        true
    }
    fn describe(&self) -> String {
        "marker-boundary-paged".into()
    }
}

#[tokio::test]
async fn page_boundary_between_version_markers_never_validates_stale_list() {
    let backing = Arc::new(CountingRemote::new());
    let writer = Arctic::with_storage(backing.clone())
        .create_library("pb", LibraryOptions::default())
        .await
        .unwrap();
    for i in 0..5 {
        writer
            .write("s", small_frame(0, 3, i as f64), Default::default())
            .await
            .unwrap();
    }
    // An earlier delete leaves an epoch marker, so the reader caches a list under that epoch.
    writer.delete_versions("s", &[0]).await.unwrap();
    let storage = Arc::new(MarkerBoundaryPaged {
        inner: backing.clone(),
        armed: std::sync::atomic::AtomicBool::new(false),
    });
    let reader = Arctic::with_storage(storage.clone())
        .get_library("pb")
        .await
        .unwrap();
    // Promote the version list to the `start-after` cache and cache the records.
    for _ in 0..3 {
        assert_eq!(reader.list_versions(Some("s")).await.unwrap().len(), 4);
    }

    // A deleter has written its pending marker and deleted v1 before the reader's next call,
    // but has not bumped the epoch yet.
    backing
        .put(
            &format!("pb/versions/s/{PENDING_MARKER_DIR}000000000001_x"),
            Bytes::new(),
            PutMode::Overwrite,
        )
        .await
        .unwrap();
    backing
        .delete("pb/versions/s/00000000000000000001")
        .await
        .unwrap();

    // The reader's listing splits between the two markers while the delete finishes.
    storage.armed.store(true, Ordering::SeqCst);
    let live: Vec<u64> = reader
        .list_versions(Some("s"))
        .await
        .unwrap()
        .into_iter()
        .map(|v| v.version)
        .collect();
    assert_eq!(live, vec![4, 3, 2]);
}
