//! How much memory reads hold: fetched segment objects freed once decoded, segment sizes in
//! the index, the store's read memory budget and byte-sized scan chunks.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use arrow_array::cast::AsArray;
use arrow_array::types::Float64Type;
use arrow_array::{ArrayRef, Float64Array, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use async_trait::async_trait;
use bytes::Bytes;
use qdb_core::storage::{MemoryStorage, PutMode, ReadBudget, Storage};
use qdb_core::{Arctic, AsOf, Compression, InputTable, Library, LibraryOptions, ReadOptions};

const COLUMNS: usize = 10;
const ROWS_PER_SEGMENT: usize = 1000;
const SLICES: usize = 4;

/// Owner of a fetched object's bytes; counts the objects still alive.
struct Tracked {
    data: Vec<u8>,
    live: Arc<AtomicUsize>,
}

impl AsRef<[u8]> for Tracked {
    fn as_ref(&self) -> &[u8] {
        &self.data
    }
}

impl Drop for Tracked {
    fn drop(&mut self) {
        self.live.fetch_sub(1, Ordering::SeqCst);
    }
}

/// In-memory storage that hands out a fresh copy of every data segment, as a remote store
/// does, and counts how many of those copies are still alive.
#[derive(Debug, Default)]
struct Fresh {
    inner: MemoryStorage,
    live: Arc<AtomicUsize>,
}

#[async_trait]
impl Storage for Fresh {
    async fn get(&self, key: &str) -> qdb_core::storage::Result<Option<Bytes>> {
        let value = self.inner.get(key).await?;
        if !key.contains("/data/") {
            return Ok(value);
        }
        Ok(value.map(|v| {
            self.live.fetch_add(1, Ordering::SeqCst);
            Bytes::from_owner(Tracked {
                data: v.to_vec(),
                live: self.live.clone(),
            })
        }))
    }
    async fn put(&self, key: &str, value: Bytes, mode: PutMode) -> qdb_core::storage::Result<()> {
        self.inner.put(key, value, mode).await
    }
    async fn delete(&self, key: &str) -> qdb_core::storage::Result<()> {
        self.inner.delete(key).await
    }
    async fn list(&self, prefix: &str) -> qdb_core::storage::Result<Vec<String>> {
        self.inner.list(prefix).await
    }
    fn describe(&self) -> String {
        "fresh memory".into()
    }
}

/// Truly incompressible float bit patterns (uniform random exponents and mantissas, never NaN),
/// so segments stay uncompressed IPC whose decoded columns view the fetched bytes.
fn noise(seed: u64, n: usize) -> Vec<f64> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            // Clear the top exponent bit so values stay finite across 1024 distinct exponents.
            f64::from_bits(x & !(1u64 << 62))
        })
        .collect()
}

/// `COLUMNS` float columns `c0..`: noise that does not compress, or zeros that do.
fn wide_frame(rows: usize, compressible: bool) -> InputTable {
    let fields: Vec<Field> = (0..COLUMNS)
        .map(|i| Field::new(format!("c{i}"), DataType::Float64, false))
        .collect();
    let schema = Arc::new(Schema::new(fields));
    let columns: Vec<ArrayRef> = (0..COLUMNS)
        .map(|i| {
            let values = if compressible {
                vec![0.0; rows]
            } else {
                noise(i as u64 + 1, rows)
            };
            Arc::new(Float64Array::from(values)) as ArrayRef
        })
        .collect();
    let batch = RecordBatch::try_new(schema.clone(), columns).unwrap();
    InputTable::new(schema, vec![batch])
}

async fn wide_library(storage: Arc<dyn Storage>) -> Library {
    wide_library_of(storage, SLICES, false).await
}

/// A library with symbol "sym": `slices` row slices of `wide_frame`, one segment each.
async fn wide_library_of(storage: Arc<dyn Storage>, slices: usize, compressible: bool) -> Library {
    let lib = Arctic::with_storage(storage)
        .create_library(
            "lib",
            LibraryOptions {
                rows_per_segment: ROWS_PER_SEGMENT,
                columns_per_segment: 127,
                compression: Compression::Lz4,
            },
        )
        .await
        .unwrap();
    lib.write(
        "sym",
        wide_frame(ROWS_PER_SEGMENT * slices, compressible),
        Default::default(),
    )
    .await
    .unwrap();
    lib
}

fn column(batches: &[RecordBatch], i: usize) -> Vec<f64> {
    batches
        .iter()
        .flat_map(|b| b.column(i).as_primitive::<Float64Type>().values().to_vec())
        .collect()
}

/// Reading one of ten columns must not keep the other nine alive: the decoded column would
/// otherwise view the whole fetched object.
#[tokio::test]
async fn a_projected_read_frees_the_fetched_objects() {
    let storage = Arc::new(Fresh::default());
    let lib = wide_library(storage.clone()).await;
    let options = ReadOptions {
        columns: Some(vec!["c3".into()]),
        ..Default::default()
    };
    let result = lib.read("sym", options).await.unwrap();
    assert_eq!(storage.live.load(Ordering::SeqCst), 0);
    assert_eq!(
        column(&result.batches, 0),
        noise(4, ROWS_PER_SEGMENT * SLICES)
    );
}

/// Reading every column keeps viewing the fetched objects: copying them would only cost time.
#[tokio::test]
async fn a_full_read_views_the_fetched_objects() {
    let storage = Arc::new(Fresh::default());
    let lib = wide_library(storage.clone()).await;
    let result = lib.read("sym", ReadOptions::default()).await.unwrap();
    assert_eq!(storage.live.load(Ordering::SeqCst), SLICES);
    assert_eq!(
        column(&result.batches, 9),
        noise(10, ROWS_PER_SEGMENT * SLICES)
    );
    drop(result);
    assert_eq!(storage.live.load(Ordering::SeqCst), 0);
}

/// The index object of the latest version of "sym", as JSON, and its key.
async fn index_json(storage: &dyn Storage) -> (String, serde_json::Value) {
    let keys = storage.list("lib/index/").await.unwrap();
    assert_eq!(keys.len(), 1);
    let bytes = storage.get(&keys[0]).await.unwrap().unwrap();
    (keys[0].clone(), serde_json::from_slice(&bytes).unwrap())
}

/// Writers record each segment file's size, so readers can budget memory before fetching.
#[tokio::test]
async fn the_index_records_segment_sizes() {
    let storage = Arc::new(MemoryStorage::new());
    wide_library(storage.clone()).await;
    let (_, index) = index_json(storage.as_ref()).await;
    let segments = index["segments"].as_array().unwrap();
    assert_eq!(segments.len(), SLICES);
    for segment in segments {
        let key = segment["key"].as_str().unwrap();
        let stored = storage.get(key).await.unwrap().unwrap();
        assert_eq!(segment["size"].as_u64(), Some(stored.len() as u64));
    }
}

/// Index objects written before sizes were recorded still read.
#[tokio::test]
async fn an_index_without_sizes_reads() {
    let storage = Arc::new(MemoryStorage::new());
    let lib = wide_library(storage.clone()).await;
    let (key, mut index) = index_json(storage.as_ref()).await;
    for segment in index["segments"].as_array_mut().unwrap() {
        segment.as_object_mut().unwrap().remove("size");
    }
    let bytes = Bytes::from(serde_json::to_vec(&index).unwrap());
    storage.put(&key, bytes, PutMode::Overwrite).await.unwrap();
    let options = ReadOptions {
        columns: Some(vec!["c3".into()]),
        ..Default::default()
    };
    let result = lib.read("sym", options).await.unwrap();
    assert_eq!(
        column(&result.batches, 0),
        noise(4, ROWS_PER_SEGMENT * SLICES)
    );
}

/// In-memory storage with a read budget, standing in for a remote store: segment fetches take
/// a moment, and the bytes and fetches in flight are tracked.
#[derive(Debug)]
struct Metered {
    inner: MemoryStorage,
    budget: ReadBudget,
    bytes: AtomicUsize,
    peak_bytes: AtomicUsize,
    fetches: AtomicUsize,
    peak_fetches: AtomicUsize,
}

impl Metered {
    fn new(read_memory: usize) -> Arc<Self> {
        Arc::new(Self {
            inner: MemoryStorage::new(),
            budget: ReadBudget::new(read_memory),
            bytes: AtomicUsize::new(0),
            peak_bytes: AtomicUsize::new(0),
            fetches: AtomicUsize::new(0),
            peak_fetches: AtomicUsize::new(0),
        })
    }

    fn reset(&self) {
        self.peak_bytes.store(0, Ordering::SeqCst);
        self.peak_fetches.store(0, Ordering::SeqCst);
    }
}

#[async_trait]
impl Storage for Metered {
    async fn get(&self, key: &str) -> qdb_core::storage::Result<Option<Bytes>> {
        let value = self.inner.get(key).await?;
        let Some(v) = value.clone().filter(|_| key.contains("/data/")) else {
            return Ok(value);
        };
        let bytes = self.bytes.fetch_add(v.len(), Ordering::SeqCst) + v.len();
        self.peak_bytes.fetch_max(bytes, Ordering::SeqCst);
        let fetches = self.fetches.fetch_add(1, Ordering::SeqCst) + 1;
        self.peak_fetches.fetch_max(fetches, Ordering::SeqCst);
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        self.fetches.fetch_sub(1, Ordering::SeqCst);
        self.bytes.fetch_sub(v.len(), Ordering::SeqCst);
        Ok(Some(v))
    }
    async fn put(&self, key: &str, value: Bytes, mode: PutMode) -> qdb_core::storage::Result<()> {
        self.inner.put(key, value, mode).await
    }
    async fn delete(&self, key: &str) -> qdb_core::storage::Result<()> {
        self.inner.delete(key).await
    }
    async fn list(&self, prefix: &str) -> qdb_core::storage::Result<Vec<String>> {
        self.inner.list(prefix).await
    }
    fn read_concurrency(&self) -> usize {
        64
    }
    fn read_budget(&self) -> Option<&ReadBudget> {
        Some(&self.budget)
    }
    fn describe(&self) -> String {
        "metered memory".into()
    }
}

/// Size of one stored segment of a `wide_library_of` with incompressible values.
async fn segment_size() -> usize {
    let storage = Arc::new(MemoryStorage::new());
    wide_library_of(storage.clone(), 1, false).await;
    let key = storage.list("lib/data/").await.unwrap().remove(0);
    storage.get(&key).await.unwrap().unwrap().len()
}

/// Downloads in flight never hold more than the download half of the read budget, however
/// many reads the store asks to keep in flight.
#[tokio::test(flavor = "multi_thread")]
async fn downloads_stay_within_the_read_budget() {
    let size = segment_size().await;
    let storage = Metered::new(8 * size);
    let lib = wide_library_of(storage.clone(), 16, false).await;
    storage.reset();
    let result = lib.read("sym", ReadOptions::default()).await.unwrap();
    assert_eq!(result.num_rows(), 16 * ROWS_PER_SEGMENT);
    let peak = storage.peak_bytes.load(Ordering::SeqCst);
    assert!(
        peak <= storage.budget.download_bytes(),
        "{peak} bytes in flight"
    );
    assert!(storage.peak_fetches.load(Ordering::SeqCst) >= 2);
}

/// A segment larger than the whole download share is still fetched (alone).
#[tokio::test(flavor = "multi_thread")]
async fn a_segment_larger_than_the_read_budget_still_reads() {
    let size = segment_size().await;
    let storage = Metered::new(size / 2);
    let lib = wide_library_of(storage.clone(), 4, false).await;
    storage.reset();
    let result = lib.read("sym", ReadOptions::default()).await.unwrap();
    assert_eq!(column(&result.batches, 0), noise(1, 4 * ROWS_PER_SEGMENT));
    assert_eq!(storage.peak_fetches.load(Ordering::SeqCst), 1);
}

/// Bytes of one decoded row slice of `wide_frame`.
const SLICE_BYTES: usize = ROWS_PER_SEGMENT * COLUMNS * 8;

/// Segments that compress well are small to fetch but large once decoded. A streaming read
/// sizes its chunks by decoded bytes: with a budget whose chunk share fits one slice, it
/// holds one slice being consumed and fetches one more, not dozens.
#[tokio::test(flavor = "multi_thread")]
async fn scan_chunks_fit_the_read_budget() {
    let storage = Metered::new(5 * SLICE_BYTES);
    let lib = wide_library_of(storage.clone(), 16, true).await;
    storage.reset();
    let mut scan = lib.scan("sym", ReadOptions::default()).await.unwrap();
    let mut rows = 0;
    while let Some(batch) = scan.next_batch().await.unwrap() {
        rows += batch.num_rows();
    }
    assert_eq!(rows, 16 * ROWS_PER_SEGMENT);
    let peak = storage.peak_fetches.load(Ordering::SeqCst);
    assert!(peak <= 2, "{peak} slices fetched at once");
}

/// Queries stream through the same chunks.
#[tokio::test(flavor = "multi_thread")]
async fn query_chunks_fit_the_read_budget() {
    let storage = Metered::new(5 * SLICE_BYTES);
    let lib = wide_library_of(storage.clone(), 16, true).await;
    storage.reset();
    let plan = serde_json::json!({"clauses": [
        {"type": "filter", "expr": {"op": "lt", "args": [{"col": "c0"}, {"value": 1.0}]}}
    ]});
    let result = lib.query("sym", &AsOf::Latest, &plan, None).await.unwrap();
    let rows: usize = result.batches.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(rows, 16 * ROWS_PER_SEGMENT);
    let peak = storage.peak_fetches.load(Ordering::SeqCst);
    assert!(peak <= 2, "{peak} slices fetched at once");
}
