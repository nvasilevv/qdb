//! Segment fetches against a store with per-request latency: how many reads stay in flight,
//! and that one slow request does not hold up the rest.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use arrow_array::cast::AsArray;
use arrow_array::types::Int64Type;
use arrow_array::{ArrayRef, Int64Array, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use async_trait::async_trait;
use bytes::Bytes;
use qdb_core::storage::{MemoryStorage, PutMode, Storage};
use qdb_core::{Arctic, Compression, InputTable, Library, LibraryOptions, ReadOptions};
use tokio::sync::Notify;

/// One segment per row.
const ROWS: i64 = 64;
/// A test that stalls fails after this instead of hanging.
const DEADLINE: Duration = Duration::from_secs(20);

#[derive(Debug, Clone, Copy)]
enum Gate {
    Open,
    /// The first segment fetch waits until this many others have completed.
    HoldFirstUntil(usize),
    /// Every segment fetch waits until this many have been in flight at once.
    AwaitInFlight(usize),
}

/// In-memory storage whose segment fetches can be held back, standing in for a remote store.
#[derive(Debug)]
struct Gated {
    inner: MemoryStorage,
    read_concurrency: usize,
    gate: Mutex<Gate>,
    first_taken: AtomicBool,
    completed: AtomicUsize,
    in_flight: AtomicUsize,
    peak_reached: AtomicBool,
    changed: Notify,
}

impl Gated {
    fn new(read_concurrency: usize) -> Arc<Self> {
        Arc::new(Self {
            inner: MemoryStorage::new(),
            read_concurrency,
            gate: Mutex::new(Gate::Open),
            first_taken: AtomicBool::new(false),
            completed: AtomicUsize::new(0),
            in_flight: AtomicUsize::new(0),
            peak_reached: AtomicBool::new(false),
            changed: Notify::new(),
        })
    }

    fn set_gate(&self, gate: Gate) {
        *self.gate.lock().unwrap() = gate;
    }

    async fn wait_until(&self, done: impl Fn() -> bool) {
        loop {
            let changed = self.changed.notified();
            tokio::pin!(changed);
            changed.as_mut().enable();
            if done() {
                return;
            }
            changed.await;
        }
    }
}

#[async_trait]
impl Storage for Gated {
    async fn get(&self, key: &str) -> qdb_core::storage::Result<Option<Bytes>> {
        if !key.contains("/data/") {
            return self.inner.get(key).await;
        }
        let gate = *self.gate.lock().unwrap();
        match gate {
            Gate::Open => {}
            Gate::HoldFirstUntil(n) => {
                if !self.first_taken.swap(true, Ordering::SeqCst) {
                    self.wait_until(|| self.completed.load(Ordering::SeqCst) >= n)
                        .await;
                }
            }
            Gate::AwaitInFlight(n) => {
                if self.in_flight.fetch_add(1, Ordering::SeqCst) + 1 >= n {
                    self.peak_reached.store(true, Ordering::SeqCst);
                    self.changed.notify_waiters();
                }
                self.wait_until(|| self.peak_reached.load(Ordering::SeqCst))
                    .await;
                self.in_flight.fetch_sub(1, Ordering::SeqCst);
            }
        }
        let value = self.inner.get(key).await;
        self.completed.fetch_add(1, Ordering::SeqCst);
        self.changed.notify_waiters();
        value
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
        self.read_concurrency
    }
    fn describe(&self) -> String {
        "gated memory".into()
    }
}

/// A library holding symbol "sym" of `ROWS` rows, one segment each.
async fn library(storage: &Arc<Gated>) -> Library {
    let lib = Arctic::with_storage(storage.clone())
        .create_library(
            "lib",
            LibraryOptions {
                rows_per_segment: 1,
                columns_per_segment: 127,
                compression: Compression::None,
            },
        )
        .await
        .unwrap();
    let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int64, false)]));
    let a: ArrayRef = Arc::new(Int64Array::from((0..ROWS).collect::<Vec<_>>()));
    let batch = RecordBatch::try_new(schema.clone(), vec![a]).unwrap();
    lib.write(
        "sym",
        InputTable::new(schema, vec![batch]),
        Default::default(),
    )
    .await
    .unwrap();
    lib
}

fn values(batches: &[RecordBatch]) -> Vec<i64> {
    batches
        .iter()
        .flat_map(|b| b.column(0).as_primitive::<Int64Type>().values().to_vec())
        .collect()
}

async fn read(lib: &Library) -> Vec<i64> {
    let result = tokio::time::timeout(DEADLINE, lib.read("sym", ReadOptions::default()))
        .await
        .expect("read stalled")
        .unwrap();
    values(&result.batches)
}

/// A slow request must hold only its own slot. With results taken in order, the other slots
/// fill with finished fetches that cannot be handed on, and no new fetch starts until the
/// slow one returns.
#[tokio::test(flavor = "multi_thread")]
async fn a_slow_segment_fetch_does_not_stall_the_others() {
    let storage = Gated::new(16);
    let lib = library(&storage).await;
    storage.set_gate(Gate::HoldFirstUntil(32));
    assert_eq!(read(&lib).await, (0..ROWS).collect::<Vec<_>>());
}

#[tokio::test(flavor = "multi_thread")]
async fn a_slow_object_does_not_stall_get_many() {
    let storage = Gated::new(16);
    let keys: Vec<String> = (0..ROWS).map(|i| format!("lib/data/sym/{i:03}")).collect();
    for (i, key) in keys.iter().enumerate() {
        let value = Bytes::from(i.to_string());
        storage.put(key, value, PutMode::Overwrite).await.unwrap();
    }
    storage.set_gate(Gate::HoldFirstUntil(32));
    let values = tokio::time::timeout(DEADLINE, storage.get_many(&keys))
        .await
        .expect("get_many stalled")
        .unwrap();
    let values: Vec<String> = values
        .into_iter()
        .map(|v| String::from_utf8(v.unwrap().to_vec()).unwrap())
        .collect();
    let expected: Vec<String> = (0..ROWS).map(|i| i.to_string()).collect();
    assert_eq!(values, expected);
}

/// Remote stores ask for more reads in flight than the local default.
#[tokio::test(flavor = "multi_thread")]
async fn reads_keep_the_stores_read_concurrency_in_flight() {
    let storage = Gated::new(48);
    let lib = library(&storage).await;
    storage.set_gate(Gate::AwaitInFlight(48));
    assert_eq!(read(&lib).await, (0..ROWS).collect::<Vec<_>>());
}

/// A streaming scan fetches enough row slices per chunk (with the next chunk prefetched) to
/// keep many reads in flight on a remote store, not just a handful.
#[tokio::test(flavor = "multi_thread")]
async fn scans_keep_many_reads_in_flight() {
    let storage = Gated::new(64);
    let lib = library(&storage).await;
    storage.set_gate(Gate::AwaitInFlight(32));
    let scanned = tokio::time::timeout(DEADLINE, async {
        let mut scan = lib.scan("sym", ReadOptions::default()).await.unwrap();
        let mut batches = Vec::new();
        while let Some(batch) = scan.next_batch().await.unwrap() {
            batches.push(batch);
        }
        batches
    })
    .await
    .expect("scan stalled");
    assert_eq!(values(&scanned), (0..ROWS).collect::<Vec<_>>());
}
