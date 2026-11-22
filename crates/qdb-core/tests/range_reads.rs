//! Reads of a few columns of large segments fetch only those columns' byte ranges on stores
//! that prefer range reads, and return exactly what whole-object reads return.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use arrow_array::{ArrayRef, Float64Array, RecordBatch, TimestampNanosecondArray};
use arrow_schema::{DataType, Field, Schema, TimeUnit};
use async_trait::async_trait;
use bytes::Bytes;
use qdb_core::storage::{MemoryStorage, PutMode, Storage};
use qdb_core::{
    Arctic, Compression, InputTable, Library, LibraryOptions, ReadOptions, RowRange, UpdateOptions,
    WriteOptions,
};

const COLUMNS: usize = 10;
/// Rows per segment: 10 float columns and the index make segments of about 1.8 MB, above the
/// size from which range reads pay.
const ROWS: usize = 20_000;
const DAY: i64 = 86_400_000_000_000;

/// In-memory storage that serves byte ranges and counts the bytes fetched each way.
#[derive(Debug, Default)]
struct Ranged {
    inner: MemoryStorage,
    whole: AtomicUsize,
    ranged: AtomicUsize,
    range_calls: AtomicUsize,
    range_spans: AtomicUsize,
}

impl Ranged {
    fn reset(&self) -> (usize, usize) {
        self.range_calls.store(0, Ordering::SeqCst);
        self.range_spans.store(0, Ordering::SeqCst);
        (
            self.whole.swap(0, Ordering::SeqCst),
            self.ranged.swap(0, Ordering::SeqCst),
        )
    }
}

#[async_trait]
impl Storage for Ranged {
    async fn get(&self, key: &str) -> qdb_core::storage::Result<Option<Bytes>> {
        let value = self.inner.get(key).await?;
        if key.contains("/data/")
            && let Some(v) = &value
        {
            self.whole.fetch_add(v.len(), Ordering::SeqCst);
        }
        Ok(value)
    }
    async fn get_ranges(
        &self,
        key: &str,
        ranges: &[std::ops::Range<u64>],
    ) -> qdb_core::storage::Result<Option<Vec<Bytes>>> {
        let Some(value) = self.inner.get(key).await? else {
            return Ok(None);
        };
        let pieces: Vec<Bytes> = ranges
            .iter()
            .map(|r| value.slice(r.start as usize..r.end as usize))
            .collect();
        let bytes: usize = pieces.iter().map(Bytes::len).sum();
        self.ranged.fetch_add(bytes, Ordering::SeqCst);
        self.range_calls.fetch_add(1, Ordering::SeqCst);
        self.range_spans.fetch_add(ranges.len(), Ordering::SeqCst);
        Ok(Some(pieces))
    }
    fn prefers_range_reads(&self) -> bool {
        true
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
        "ranged memory".into()
    }
}

fn noise(seed: u64, n: usize) -> Vec<f64> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 11) as f64
        })
        .collect()
}

/// `n` daily rows from `start_day`: the `ts` index and incompressible float columns `c0..`.
fn frame(start_day: i64, n: usize, seed: u64) -> InputTable {
    let mut fields = vec![Field::new(
        "ts",
        DataType::Timestamp(TimeUnit::Nanosecond, None),
        false,
    )];
    fields.extend((0..COLUMNS).map(|i| Field::new(format!("c{i}"), DataType::Float64, true)));
    let schema = Arc::new(Schema::new(fields));
    let ts: Vec<i64> = (0..n as i64).map(|i| (start_day + i) * DAY).collect();
    let mut columns: Vec<ArrayRef> = vec![Arc::new(TimestampNanosecondArray::from(ts))];
    columns.extend(
        (0..COLUMNS)
            .map(|i| Arc::new(Float64Array::from(noise(seed * 100 + i as u64, n))) as ArrayRef),
    );
    InputTable::new(
        schema.clone(),
        vec![RecordBatch::try_new(schema, columns).unwrap()],
    )
}

async fn library(storage: Arc<dyn Storage>) -> Library {
    Arctic::with_storage(storage)
        .create_library(
            "lib",
            LibraryOptions {
                rows_per_segment: ROWS,
                columns_per_segment: 127,
                compression: Compression::Lz4,
            },
        )
        .await
        .unwrap()
}

/// Apply the same writes to a library: three row slices, an append, and an update in the
/// middle that leaves windows into the first and second segments.
async fn populate(lib: &Library) {
    let ts = WriteOptions {
        index_column: Some("ts".into()),
        ..Default::default()
    };
    lib.write("sym", frame(0, 3 * ROWS, 1), ts).await.unwrap();
    lib.append(
        "sym",
        frame(3 * ROWS as i64, ROWS / 2, 2),
        Default::default(),
    )
    .await
    .unwrap();
    let mid = ROWS as i64 - 100;
    lib.update("sym", frame(mid, 50, 3), UpdateOptions::default())
        .await
        .unwrap();
}

fn columns(names: &[&str]) -> Option<Vec<String>> {
    Some(names.iter().map(|s| s.to_string()).collect())
}

#[tokio::test]
async fn range_reads_return_what_whole_reads_return() {
    let ranged = Arc::new(Ranged::default());
    let lib = library(ranged.clone()).await;
    let reference = library(Arc::new(MemoryStorage::new())).await;
    populate(&lib).await;
    populate(&reference).await;

    let reads = [
        ReadOptions {
            columns: columns(&["c3"]),
            ..Default::default()
        },
        ReadOptions {
            columns: columns(&["c9", "c0"]),
            ..Default::default()
        },
        ReadOptions {
            columns: columns(&["c5"]),
            date_range: Some(((ROWS as i64 - 150) * DAY, (2 * ROWS as i64 + 7) * DAY)),
            ..Default::default()
        },
        ReadOptions {
            columns: columns(&["c1", "c2"]),
            row_range: Some(RowRange::Tail(ROWS as i64 + 3)),
            ..Default::default()
        },
        ReadOptions::default(),
    ];
    let mut any_ranged = false;
    for options in reads {
        ranged.reset();
        let got = lib.read("sym", options.clone()).await.unwrap();
        let (_, fetched) = ranged.reset();
        any_ranged |= fetched > 0;
        let want = reference.read("sym", options.clone()).await.unwrap();
        assert_eq!(got.batches, want.batches, "{options:?}");
        assert_eq!(got.first_row, want.first_row);
    }
    assert!(any_ranged);
}

#[tokio::test]
async fn a_read_of_one_column_fetches_about_that_column() {
    let storage = Arc::new(Ranged::default());
    let lib = library(storage.clone()).await;
    let ts = WriteOptions {
        index_column: Some("ts".into()),
        ..Default::default()
    };
    lib.write("sym", frame(0, 3 * ROWS, 1), ts).await.unwrap();
    storage.reset();
    let options = ReadOptions {
        columns: columns(&["c3"]),
        ..Default::default()
    };
    lib.read("sym", options).await.unwrap();
    let (whole, ranged) = storage.reset();
    assert_eq!(whole, 0);
    // Per segment: the index and c3 (8 bytes a row each) and the head of the file.
    let expected = 3 * (ROWS * 16 + 64 * 1024);
    assert!(
        ranged <= expected,
        "fetched {ranged} bytes, expected at most {expected}"
    );
}

#[tokio::test]
async fn reads_of_most_columns_or_small_segments_fetch_whole_objects() {
    let storage = Arc::new(Ranged::default());
    let lib = library(storage.clone()).await;
    let ts = WriteOptions {
        index_column: Some("ts".into()),
        ..Default::default()
    };
    lib.write("sym", frame(0, 2 * ROWS, 1), ts.clone())
        .await
        .unwrap();
    lib.write("small", frame(0, 100, 1), ts).await.unwrap();
    storage.reset();
    let most = ReadOptions {
        columns: columns(&["c0", "c1", "c2", "c3", "c4", "c5"]),
        ..Default::default()
    };
    lib.read("sym", most).await.unwrap();
    let one = ReadOptions {
        columns: columns(&["c0"]),
        ..Default::default()
    };
    lib.read("small", one).await.unwrap();
    let (whole, ranged) = storage.reset();
    assert!(whole > 0);
    assert_eq!(ranged, 0);
}

#[tokio::test]
async fn range_read_reuses_columns_inside_head() {
    let storage = Arc::new(Ranged::default());
    let lib = library(storage.clone()).await;
    let ts = WriteOptions {
        index_column: Some("ts".into()),
        ..Default::default()
    };
    // Single large QDB4 segment: `ts` uses CODEC_LINEAR_I64 (16 bytes) right after the header,
    // well inside the initial 64 KiB head read.
    lib.write("sym", frame(0, ROWS, 1), ts).await.unwrap();

    // Reading only `c3` needs `ts` + `c3`. `ts` lies inside the 64 KiB head, so the follow-up
    // `get_ranges` must request only 1 span (`c3`), making 2 calls / 2 spans total per segment.
    storage.reset();
    lib.read(
        "sym",
        ReadOptions {
            columns: columns(&["c3"]),
            ..Default::default()
        },
    )
    .await
    .unwrap();
    let calls = storage.range_calls.load(Ordering::SeqCst);
    let spans = storage.range_spans.load(Ordering::SeqCst);
    assert_eq!(calls, 2, "expected 1 head + 1 follow-up get_ranges call");
    assert_eq!(
        spans, 2,
        "expected head span + 1 column span (`ts` reused from head)"
    );

    // Reading only `ts` needs zero follow-up `get_ranges` calls because `ts` fits inside the head.
    storage.reset();
    lib.read(
        "sym",
        ReadOptions {
            columns: columns(&["ts"]),
            ..Default::default()
        },
    )
    .await
    .unwrap();
    assert_eq!(
        storage.range_calls.load(Ordering::SeqCst),
        1,
        "reading only `ts` should need only the head range call"
    );
}
