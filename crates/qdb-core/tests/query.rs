//! Query engine: which segments a query fetches, and results across many fetch chunks.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use arrow_array::cast::AsArray;
use arrow_array::types::{Int64Type, UInt64Type};
use arrow_array::{ArrayRef, Int64Array, RecordBatch, StringArray, TimestampNanosecondArray};
use arrow_schema::{DataType, Field, Schema, TimeUnit};
use async_trait::async_trait;
use bytes::Bytes;
use qdb_core::storage::{MemoryStorage, PutMode, Storage};
use qdb_core::{Arctic, AsOf, Compression, InputTable, Library, LibraryOptions, QueryResult};
use serde_json::{Value, json};

const DAY: i64 = 86_400_000_000_000;
/// 100 row slices of 10 rows: several fetch chunks.
const ROWS: i64 = 1000;
const SLICES: usize = 100;

#[derive(Debug, Default)]
struct Counting {
    inner: MemoryStorage,
    segment_gets: AtomicUsize,
}

impl Counting {
    fn count(&self, keys: &[String]) {
        let n = keys.iter().filter(|k| k.contains("/data/")).count();
        self.segment_gets.fetch_add(n, Ordering::SeqCst);
    }
    fn take(&self) -> usize {
        self.segment_gets.swap(0, Ordering::SeqCst)
    }
}

#[async_trait]
impl Storage for Counting {
    async fn get(&self, key: &str) -> qdb_core::storage::Result<Option<Bytes>> {
        self.count(&[key.to_string()]);
        self.inner.get(key).await
    }
    async fn get_many(&self, keys: &[String]) -> qdb_core::storage::Result<Vec<Option<Bytes>>> {
        self.count(keys);
        self.inner.get_many(keys).await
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
        "counting memory".into()
    }
}

/// ts (daily), a = row, b = -row, c = row % 7, g cycling x/y/z/w. One column per segment.
async fn setup() -> (Arc<Counting>, Library) {
    let storage = Arc::new(Counting::default());
    let lib = Arctic::with_storage(storage.clone())
        .create_library(
            "lib",
            LibraryOptions {
                rows_per_segment: 10,
                columns_per_segment: 1,
                compression: Compression::Lz4,
            },
        )
        .await
        .unwrap();
    let schema = Arc::new(Schema::new(vec![
        Field::new("ts", DataType::Timestamp(TimeUnit::Nanosecond, None), false),
        Field::new("a", DataType::Int64, false),
        Field::new("b", DataType::Int64, false),
        Field::new("c", DataType::Int64, false),
        Field::new("g", DataType::Utf8, false),
    ]));
    let columns: Vec<ArrayRef> = vec![
        Arc::new(TimestampNanosecondArray::from_iter_values(
            (0..ROWS).map(|i| i * DAY),
        )),
        Arc::new(Int64Array::from_iter_values(0..ROWS)),
        Arc::new(Int64Array::from_iter_values((0..ROWS).map(|i| -i))),
        Arc::new(Int64Array::from_iter_values((0..ROWS).map(|i| i % 7))),
        Arc::new(StringArray::from_iter_values(
            (0..ROWS).map(|i| ["x", "y", "z", "w"][(i % 4) as usize]),
        )),
    ];
    let batch = RecordBatch::try_new(schema.clone(), columns).unwrap();
    let options = qdb_core::WriteOptions {
        index_column: Some("ts".into()),
        ..Default::default()
    };
    lib.write("s", InputTable::new(schema, vec![batch]), options)
        .await
        .unwrap();
    storage.take();
    (storage, lib)
}

async fn query(lib: &Library, clauses: Value) -> QueryResult {
    lib.query("s", &AsOf::Latest, &json!({ "clauses": clauses }), None)
        .await
        .unwrap()
}

fn column<T: arrow_array::types::ArrowPrimitiveType>(
    r: &QueryResult,
    name: &str,
) -> Vec<T::Native> {
    let i = r.schema.index_of(name).unwrap();
    r.batches
        .iter()
        .flat_map(|b| b.column(i).as_primitive::<T>().values().to_vec())
        .collect()
}

fn strings(r: &QueryResult, name: &str) -> Vec<String> {
    let i = r.schema.index_of(name).unwrap();
    r.batches
        .iter()
        .flat_map(|b| {
            let utf8 = arrow_cast::cast(b.column(i), &DataType::Utf8).unwrap();
            utf8.as_string::<i32>()
                .iter()
                .map(|s| s.unwrap().to_string())
                .collect::<Vec<_>>()
        })
        .collect()
}

fn ge_day(day: i64) -> Value {
    json!({"op": "ge", "args": [{"col": "ts"}, {"ts": day * DAY}]})
}

#[tokio::test]
async fn aggregation_reads_only_the_window_and_the_columns_it_uses() {
    let (storage, lib) = setup().await;
    let r = query(
        &lib,
        json!([
            {"type": "filter", "expr": ge_day(900)},
            {"type": "groupby", "column": "g", "aggs": [["total", "a", "sum"], ["n", "a", "count"]]}
        ]),
    )
    .await;
    // Rows 900..999: 10 row slices, columns g and a only (b and c are never fetched).
    assert_eq!(storage.take(), 10 * 2);
    assert_eq!(r.index.as_deref(), Some("g"));
    assert_eq!(strings(&r, "g"), ["w", "x", "y", "z"]);
    let want: Vec<i64> = [3, 0, 1, 2]
        .iter()
        .map(|k| (900..ROWS).filter(|i| i % 4 == *k).sum())
        .collect();
    assert_eq!(column::<Int64Type>(&r, "total"), want);
    assert_eq!(column::<UInt64Type>(&r, "n"), [25, 25, 25, 25]);
}

#[tokio::test]
async fn aggregation_streams_across_many_chunks() {
    let (storage, lib) = setup().await;
    let r = query(
        &lib,
        json!([
            {"type": "filter", "expr": {"op": "ne", "args": [{"col": "c"}, {"value": 0}]}},
            {"type": "resample", "rule_ns": 100 * DAY, "offset_ns": 0, "origin": "epoch",
             "closed": "left", "label": "left",
             "aggs": [["first", "a", "first"], ["last", "a", "last"], ["min_b", "b", "min"]]}
        ]),
    )
    .await;
    // Every slice, but only c (filter), a and b (aggregations): ts and g are never fetched
    // on their own (the index travels inside every segment).
    assert_eq!(storage.take(), SLICES * 3);
    let first: Vec<i64> = (0..10)
        .map(|k| (k * 100..).find(|i| i % 7 != 0).unwrap())
        .collect();
    let last: Vec<i64> = (0..10)
        .map(|k| (k * 100..k * 100 + 100).rev().find(|i| i % 7 != 0).unwrap())
        .collect();
    assert_eq!(column::<Int64Type>(&r, "first"), first);
    assert_eq!(column::<Int64Type>(&r, "last"), last);
    let min_b: Vec<i64> = last.iter().map(|l| -l).collect();
    assert_eq!(column::<Int64Type>(&r, "min_b"), min_b);
}

#[tokio::test]
async fn head_after_a_filter_stops_reading_early() {
    let (storage, lib) = setup().await;
    let r = query(
        &lib,
        json!([
            {"type": "filter", "expr": {"op": "eq", "args": [{"col": "c"}, {"value": 3}]}},
            {"type": "head", "n": 3}
        ]),
    )
    .await;
    assert_eq!(column::<Int64Type>(&r, "a"), [3, 10, 17]);
    // The first chunk (32 slices, the engine's CHUNK_SLICES) satisfies the head; at most one
    // more chunk was prefetched. All four columns are read, so a full scan would be 400.
    const CHUNK_SLICES: usize = 32;
    let fetched = storage.take();
    assert!(
        fetched <= 2 * CHUNK_SLICES * 4,
        "fetched {fetched} segments, expected an early stop"
    );

    // A leading head is a plain row-range read: just the first slice.
    let r = query(&lib, json!([{"type": "head", "n": 3}])).await;
    assert_eq!(column::<Int64Type>(&r, "a"), [0, 1, 2]);
    assert_eq!(storage.take(), 4);
}
