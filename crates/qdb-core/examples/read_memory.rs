//! How much memory and time reads of large segments take (no Python).
//!
//!     cargo run --release -p qdb-core --example read_memory -- <tmpdir>
//!
//! 1. Peak heap of a group-by over 2 of 10 columns, on a local `file://` store, for segments
//!    of 100k and 1M rows (the shape that was OOM-killed on S3 with 3M-row segments).
//! 2. Read times through a store that sleeps per request and per byte, standing in for S3:
//!    a full scan, and a read of one of ten columns.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use arrow_array::{ArrayRef, Float64Array, Int64Array, RecordBatch};
use object_store::memory::InMemory;
use object_store::throttle::{ThrottleConfig, ThrottledStore};
use qdb_core::storage::{ObjectStorage, Storage};
use qdb_core::{Arctic, AsOf, Compression, InputTable, Library, LibraryOptions, ReadOptions};

/// Counts heap bytes in use and the peak since the last reset.
struct Counting;

static CURRENT: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            let now = CURRENT.fetch_add(layout.size(), Ordering::Relaxed) + layout.size();
            PEAK.fetch_max(now, Ordering::Relaxed);
        }
        p
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) };
        CURRENT.fetch_sub(layout.size(), Ordering::Relaxed);
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let p = unsafe { System.realloc(ptr, layout, new_size) };
        if !p.is_null() {
            if new_size > layout.size() {
                let grown = new_size - layout.size();
                let now = CURRENT.fetch_add(grown, Ordering::Relaxed) + grown;
                PEAK.fetch_max(now, Ordering::Relaxed);
            } else {
                CURRENT.fetch_sub(layout.size() - new_size, Ordering::Relaxed);
            }
        }
        p
    }
}

#[global_allocator]
static ALLOC: Counting = Counting;

fn mb(bytes: usize) -> String {
    format!("{:.0} MB", bytes as f64 / 1e6)
}

/// `rows` rows: `key` (100 distinct values) and nine incompressible float columns.
fn frame(rows: usize) -> InputTable {
    let mut state = 0x2545_F491_4F6C_DD1Du64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64
    };
    let mut cols: Vec<(String, ArrayRef)> = vec![(
        "key".into(),
        Arc::new(Int64Array::from(
            (0..rows as i64).map(|i| i % 100).collect::<Vec<_>>(),
        )),
    )];
    for c in 1..10 {
        let v: Vec<f64> = (0..rows).map(|_| next()).collect();
        cols.push((format!("c{c}"), Arc::new(Float64Array::from(v))));
    }
    InputTable::from_batch(RecordBatch::try_from_iter(cols).unwrap())
}

async fn library(arctic: &Arctic, name: &str, rows_per_segment: usize) -> Library {
    arctic
        .create_library(
            name,
            LibraryOptions {
                rows_per_segment,
                columns_per_segment: 127,
                compression: Compression::None,
            },
        )
        .await
        .unwrap()
}

async fn write_in_parts(lib: &Library, rows: usize, part: usize) {
    for i in 0..rows.div_ceil(part) {
        let n = part.min(rows - i * part);
        if i == 0 {
            lib.write("sym", frame(n), Default::default())
                .await
                .unwrap();
        } else {
            lib.append("sym", frame(n), Default::default())
                .await
                .unwrap();
        }
    }
}

async fn group_by_peak(dir: &std::path::Path) {
    const ROWS: usize = 8_000_000;
    println!("group-by of key, mean(c1) over {ROWS} rows x 10 columns (file://):");
    let arctic = Arctic::open(&format!("file://{}", dir.join("files").display())).unwrap();
    let plan = serde_json::json!({"clauses": [
        {"type": "groupby", "column": "key", "aggs": [["m", "c1", "mean"]]}
    ]});
    for rows_per_segment in [100_000, 1_000_000] {
        let lib = library(&arctic, &format!("seg{rows_per_segment}"), rows_per_segment).await;
        write_in_parts(&lib, ROWS, 2_000_000).await;
        let base = CURRENT.load(Ordering::SeqCst);
        PEAK.store(base, Ordering::SeqCst);
        let t = Instant::now();
        let r = lib.query("sym", &AsOf::Latest, &plan, None).await.unwrap();
        let elapsed = t.elapsed();
        let groups: usize = r.batches.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(groups, 100);
        println!(
            "  rows_per_segment={rows_per_segment:>9}: peak heap {:>8} in {:.2?}",
            mb(PEAK.load(Ordering::SeqCst) - base),
            elapsed
        );
    }
}

/// A store that waits `latency` per request and `per_mb` per MB returned.
fn throttled(latency: Duration, per_mb: Duration, read_concurrency: usize) -> Arc<dyn Storage> {
    let config = ThrottleConfig {
        wait_get_per_call: latency,
        wait_get_per_byte: per_mb / 1_000_000,
        ..Default::default()
    };
    let store = ThrottledStore::new(InMemory::new(), config);
    Arc::new(
        ObjectStorage::new(Arc::new(store), "throttled").with_read_concurrency(read_concurrency),
    )
}

async fn latency_bound_reads() {
    const ROWS: usize = 4_000_000;
    let (latency, per_mb) = (Duration::from_millis(30), Duration::from_millis(10));
    println!(
        "\nreads through a store waiting {latency:?} per request and {per_mb:?} per MB, {ROWS} rows:"
    );
    for rows_per_segment in [100_000, 1_000_000] {
        for read_concurrency in [16, 64] {
            let storage = throttled(Duration::ZERO, Duration::ZERO, read_concurrency);
            let arctic = Arctic::with_storage(storage);
            let lib = library(&arctic, "lib", rows_per_segment).await;
            write_in_parts(&lib, ROWS, 2_000_000).await;
            // Re-open the same objects through the throttled store.
            drop(lib);
            let slow = throttled(latency, per_mb, read_concurrency);
            let keys = arctic.storage().list("").await.unwrap();
            for key in keys {
                let v = arctic.storage().get(&key).await.unwrap().unwrap();
                slow.put(&key, v, qdb_core::storage::PutMode::Overwrite)
                    .await
                    .unwrap();
            }
            let lib = Arctic::with_storage(slow).get_library("lib").await.unwrap();

            let t = Instant::now();
            let mut scan = lib.scan("sym", ReadOptions::default()).await.unwrap();
            let mut rows = 0;
            while let Some(b) = scan.next_batch().await.unwrap() {
                rows += b.num_rows();
            }
            assert_eq!(rows, ROWS);
            let scan_time = t.elapsed();

            let t = Instant::now();
            let one = ReadOptions {
                columns: Some(vec!["c3".into()]),
                ..Default::default()
            };
            let r = lib.read("sym", one).await.unwrap();
            assert_eq!(r.num_rows(), ROWS);
            let one_time = t.elapsed();
            println!(
                "  rows_per_segment={rows_per_segment:>9} read_concurrency={read_concurrency:>2}: \
                 full scan {scan_time:>8.2?}, read of 1 column {one_time:>8.2?}"
            );
        }
    }
}

#[tokio::main]
async fn main() {
    let dir = std::env::args()
        .nth(1)
        .expect("usage: read_memory <tmpdir>");
    let dir = std::path::PathBuf::from(dir);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    group_by_peak(&dir).await;
    latency_bound_reads().await;
    let _ = std::fs::remove_dir_all(&dir);
}
