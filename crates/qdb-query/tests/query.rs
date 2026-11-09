use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use arrow_array::cast::AsArray;
use arrow_array::types::{Float64Type, Int64Type, TimestampNanosecondType};
use arrow_array::{
    ArrayRef, Float64Array, Int64Array, RecordBatch, StringArray, TimestampNanosecondArray,
};
use arrow_schema::{DataType, Field, Schema, TimeUnit};
use async_trait::async_trait;
use bytes::Bytes;
use qdb_core::storage::{MemoryStorage, PutMode, Storage};
use qdb_core::{
    Arctic, AsOf, Compression, InputTable, Library, LibraryOptions, QdbError, WriteOptions,
};
use qdb_query::{QueryResult, query};
use serde_json::{Value, json};

const DAY: i64 = 86_400_000_000_000;
const ROWS: i64 = 100;

/// Memory storage that counts segment (data object) fetches.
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

fn options() -> LibraryOptions {
    LibraryOptions {
        rows_per_segment: 10,
        columns_per_segment: 2,
        compression: Compression::Lz4,
    }
}

/// ts (daily), a = row number, b = a / 2, c cycles x/y/z.
fn frame(rows: i64) -> InputTable {
    let schema = Arc::new(Schema::new(vec![
        Field::new("ts", DataType::Timestamp(TimeUnit::Nanosecond, None), false),
        Field::new("a", DataType::Int64, false),
        Field::new("b", DataType::Float64, false),
        Field::new("c", DataType::Utf8, false),
    ]));
    let columns: Vec<ArrayRef> = vec![
        Arc::new(TimestampNanosecondArray::from_iter_values(
            (0..rows).map(|i| i * DAY),
        )),
        Arc::new(Int64Array::from_iter_values(0..rows)),
        Arc::new(Float64Array::from_iter_values(
            (0..rows).map(|i| i as f64 / 2.0),
        )),
        Arc::new(StringArray::from_iter_values(
            (0..rows).map(|i| ["x", "y", "z"][(i % 3) as usize]),
        )),
    ];
    let batch = RecordBatch::try_new(schema.clone(), columns).unwrap();
    InputTable::new(schema, vec![batch])
}

async fn setup(storage: Arc<dyn Storage>) -> Library {
    let lib = Arctic::with_storage(storage)
        .create_library("lib", options())
        .await
        .unwrap();
    let ts = WriteOptions {
        index_column: Some("ts".into()),
        ..Default::default()
    };
    lib.write("ts", frame(ROWS), ts).await.unwrap();
    lib.write("plain", frame(ROWS), WriteOptions::default())
        .await
        .unwrap();
    lib
}

fn ints(result: &QueryResult, name: &str) -> Vec<i64> {
    let pos = result.schema.index_of(name).unwrap();
    result
        .batches
        .iter()
        .flat_map(|b| b.column(pos).as_primitive::<Int64Type>().values().to_vec())
        .collect()
}

fn names(result: &QueryResult) -> Vec<String> {
    result
        .schema
        .fields()
        .iter()
        .map(|f| f.name().clone())
        .collect()
}

fn ts(day: i64) -> Value {
    json!({"ts": day * DAY})
}

fn cmp(op: &str, l: Value, r: Value) -> Value {
    json!({"op": op, "args": [l, r]})
}

#[tokio::test]
async fn filter_and_projection_match_a_manual_filter() {
    let lib = setup(Arc::new(MemoryStorage::new())).await;
    let filter = json!({"op": "and", "args": [
        cmp("gt", json!({"col": "a"}), json!({"lit": 50})),
        {"op": "isin", "args": [{"col": "c"}], "values": ["x", "z"]}
    ]});
    let expected: Vec<i64> = (51..ROWS).filter(|i| i % 3 != 1).collect();

    let cols = ["b".to_string()];
    let r = query(&lib, "ts", &AsOf::Latest, Some(&filter), Some(&cols))
        .await
        .unwrap();
    assert_eq!(names(&r), ["ts", "b"], "index first, then the projection");
    let mut got: Vec<(i64, f64)> = r
        .batches
        .iter()
        .flat_map(|b| {
            let t = b
                .column(0)
                .as_primitive::<TimestampNanosecondType>()
                .values()
                .to_vec();
            let v = b.column(1).as_primitive::<Float64Type>().values().to_vec();
            t.into_iter().zip(v)
        })
        .collect();
    got.sort_by_key(|(t, _)| *t);
    let want: Vec<(i64, f64)> = expected
        .iter()
        .map(|&i| (i * DAY, i as f64 / 2.0))
        .collect();
    assert_eq!(got, want);

    // Same filter on a symbol without an index: nothing to prune, same rows.
    let r = query(&lib, "plain", &AsOf::Latest, Some(&filter), None)
        .await
        .unwrap();
    assert_eq!(names(&r), ["ts", "a", "b", "c"]);
    let mut got = ints(&r, "a");
    got.sort_unstable();
    assert_eq!(got, expected);
}

#[tokio::test]
async fn index_conditions_skip_row_slices() {
    let storage = Arc::new(Counting::default());
    let lib = setup(storage.clone()).await;
    let cols = ["a".to_string()];
    storage.take();

    let full = query(&lib, "ts", &AsOf::Latest, None, Some(&cols))
        .await
        .unwrap();
    assert_eq!(
        full.batches
            .iter()
            .map(RecordBatch::num_rows)
            .sum::<usize>(),
        100
    );
    let full_gets = storage.take();
    assert_eq!(full_gets, 10, "one segment per row slice for one column");

    // The last two row slices only (days 80..=99).
    let filter = cmp("ge", json!({"col": "ts"}), ts(80));
    let r = query(&lib, "ts", &AsOf::Latest, Some(&filter), Some(&cols))
        .await
        .unwrap();
    assert_eq!(ints(&r, "a"), (80..ROWS).collect::<Vec<_>>());
    assert_eq!(storage.take(), 2);

    // A non-index condition AND an index window: the window still prunes.
    let filter = json!({"op": "and", "args": [
        cmp("lt", json!({"col": "ts"}), ts(20)),
        cmp("ne", json!({"col": "c"}), json!({"lit": "y"}))
    ]});
    let r = query(&lib, "ts", &AsOf::Latest, Some(&filter), Some(&cols))
        .await
        .unwrap();
    assert_eq!(
        ints(&r, "a"),
        (0..20).filter(|i| i % 3 != 1).collect::<Vec<_>>()
    );
    assert_eq!(storage.take(), 4, "two slices x (a, c) column groups");

    // An OR across the index cannot be turned into one window: read everything, stay correct.
    let filter = json!({"op": "or", "args": [
        cmp("lt", json!({"col": "ts"}), ts(5)),
        cmp("gt", json!({"col": "ts"}), ts(95))
    ]});
    let r = query(&lib, "ts", &AsOf::Latest, Some(&filter), Some(&cols))
        .await
        .unwrap();
    assert_eq!(ints(&r, "a"), [0, 1, 2, 3, 4, 96, 97, 98, 99]);
    assert_eq!(storage.take(), 10);
}

#[tokio::test]
async fn index_bounds_respect_strictness_and_operand_order() {
    let lib = setup(Arc::new(MemoryStorage::new())).await;
    let col = || json!({"col": "ts"});
    let cases = [
        (cmp("gt", col(), ts(97)), vec![98, 99]),
        (cmp("ge", col(), ts(97)), vec![97, 98, 99]),
        (cmp("lt", col(), ts(2)), vec![0, 1]),
        (cmp("le", col(), ts(2)), vec![0, 1, 2]),
        (cmp("eq", col(), ts(42)), vec![42]),
        // Literal on the left: 97 < ts means ts > 97.
        (cmp("lt", ts(97), col()), vec![98, 99]),
        (cmp("ge", ts(1), col()), vec![0, 1]),
        // A window that ends between two rows, and one that is empty.
        (
            json!({"op": "and", "args": [
                cmp("gt", col(), json!({"ts": 9 * DAY + 1})),
                cmp("lt", col(), json!({"ts": 12 * DAY - 1}))
            ]}),
            vec![10, 11],
        ),
        (
            json!({"op": "and", "args": [cmp("gt", col(), ts(50)), cmp("lt", col(), ts(40))]}),
            vec![],
        ),
    ];
    for (filter, want) in cases {
        let r = query(&lib, "ts", &AsOf::Latest, Some(&filter), None)
            .await
            .unwrap();
        assert_eq!(ints(&r, "a"), want, "filter {filter}");
    }
}

#[tokio::test]
async fn queries_run_against_the_requested_version() {
    let lib = setup(Arc::new(MemoryStorage::new())).await;
    let more = {
        let t = frame(ROWS + 5);
        let (schema, batches) = (t.schema.clone(), t.batches);
        InputTable::new(schema, vec![batches[0].slice(ROWS as usize, 5)])
    };
    lib.append("ts", more, Default::default()).await.unwrap();

    let filter = cmp("ge", json!({"col": "a"}), json!({"lit": 98}));
    let latest = query(&lib, "ts", &AsOf::Latest, Some(&filter), None)
        .await
        .unwrap();
    assert_eq!(latest.version.version, 1);
    assert_eq!(ints(&latest, "a"), [98, 99, 100, 101, 102, 103, 104]);

    let v0 = query(&lib, "ts", &AsOf::Version(0), Some(&filter), None)
        .await
        .unwrap();
    assert_eq!(v0.version.version, 0);
    assert_eq!(ints(&v0, "a"), [98, 99]);
}

#[tokio::test]
async fn errors_surface_as_qdb_errors() {
    let lib = setup(Arc::new(MemoryStorage::new())).await;
    let err = |r: qdb_core::Result<QueryResult>| r.unwrap_err();

    assert!(matches!(
        err(query(&lib, "missing", &AsOf::Latest, None, None).await),
        QdbError::SymbolNotFound(_)
    ));
    assert!(matches!(
        err(query(&lib, "ts", &AsOf::Version(7), None, None).await),
        QdbError::VersionNotFound { .. }
    ));
    let cols = ["nope".to_string()];
    assert!(matches!(
        err(query(&lib, "ts", &AsOf::Latest, None, Some(&cols)).await),
        QdbError::InvalidInput(_)
    ));
    let filter = cmp("gt", json!({"col": "nope"}), json!({"lit": 1}));
    assert!(matches!(
        err(query(&lib, "ts", &AsOf::Latest, Some(&filter), None).await),
        QdbError::InvalidInput(_)
    ));
}

#[cfg(feature = "sql")]
#[tokio::test]
async fn sql_group_by_over_a_pruned_window() {
    let storage = Arc::new(Counting::default());
    let lib = setup(storage.clone()).await;
    storage.take();
    let r = qdb_query::sql(
        &lib,
        "ts",
        &AsOf::Latest,
        "SELECT c, sum(a) AS total FROM ts \
         WHERE ts >= TIMESTAMP '1970-03-22' GROUP BY c ORDER BY c",
    )
    .await
    .unwrap();
    // 1970-03-22 is day 80.
    let want: Vec<i64> = (0..3)
        .map(|k| (80..ROWS).filter(|i| i % 3 == k).sum())
        .collect();
    assert_eq!(ints(&r, "total"), want);
    assert_eq!(storage.take(), 4, "two slices x (a, c) column groups");
}

#[tokio::test]
async fn rows_come_back_in_stored_order() {
    let lib = setup(Arc::new(MemoryStorage::new())).await;
    let filter = cmp("ne", json!({"col": "c"}), json!({"lit": "y"}));
    let want: Vec<i64> = (0..ROWS).filter(|i| i % 3 != 1).collect();
    // Ten row slices spread over several partitions; repeat to catch nondeterministic merges.
    for _ in 0..20 {
        for symbol in ["ts", "plain"] {
            let r = query(&lib, symbol, &AsOf::Latest, Some(&filter), None)
                .await
                .unwrap();
            assert_eq!(ints(&r, "a"), want, "{symbol}");
        }
    }
}

/// The scan contract the ordering above relies on: timeseries scans are split into sorted
/// partitions (so DataFusion merges them in index order), symbols without an index stay in
/// one partition (so stored order survives).
#[tokio::test]
async fn scan_declares_index_order() {
    use datafusion::catalog::TableProvider;
    use datafusion::physical_plan::ExecutionPlanProperties;
    use datafusion::prelude::{SessionConfig, SessionContext};
    use qdb_query::SymbolTable;

    let lib = setup(Arc::new(MemoryStorage::new())).await;
    let ctx = SessionContext::new_with_config(SessionConfig::new().with_target_partitions(4));
    let state = ctx.state();

    let ts = SymbolTable::open(&lib, "ts", &AsOf::Latest).await.unwrap();
    let plan = ts.scan(&state, None, &[], None).await.unwrap();
    assert_eq!(plan.output_partitioning().partition_count(), 4);
    let ordering = plan.output_ordering().expect("sorted on the index");
    assert_eq!(ordering.to_string(), "ts@0 ASC");

    let plain = SymbolTable::open(&lib, "plain", &AsOf::Latest)
        .await
        .unwrap();
    let plan = plain.scan(&state, None, &[], None).await.unwrap();
    assert_eq!(plan.output_partitioning().partition_count(), 1);
    assert!(plan.output_ordering().is_none());
}
