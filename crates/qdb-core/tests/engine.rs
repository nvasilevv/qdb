use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{Float64Type, Int64Type, TimestampNanosecondType};
use arrow_array::{
    ArrayRef, Float64Array, Int64Array, LargeStringArray, RecordBatch, StringArray,
    TimestampNanosecondArray,
};
use arrow_schema::{DataType, Field, Schema, SchemaRef, TimeUnit};
use qdb_core::{
    Arctic, AsOf, Compression, InputTable, Library, LibraryOptions, QdbError, ReadOptions,
    RowRange, SnapshotOptions, UpdateOptions, WriteOptions,
};

const DAY: i64 = 86_400_000_000_000;

struct Backend {
    arctic: Arctic,
    _dir: Option<tempfile::TempDir>,
}

fn backends() -> Vec<(&'static str, Backend)> {
    let file_dir = tempfile::tempdir().unwrap();
    let lmdb_dir = tempfile::tempdir().unwrap();
    vec![
        (
            "mem",
            Backend {
                arctic: Arctic::open("mem://").unwrap(),
                _dir: None,
            },
        ),
        (
            "file",
            Backend {
                arctic: Arctic::open(&format!("file://{}", file_dir.path().display())).unwrap(),
                _dir: Some(file_dir),
            },
        ),
        (
            "lmdb",
            Backend {
                arctic: Arctic::open(&format!("lmdb://{}", lmdb_dir.path().display())).unwrap(),
                _dir: Some(lmdb_dir),
            },
        ),
    ]
}

fn small_options() -> LibraryOptions {
    LibraryOptions {
        rows_per_segment: 3,
        columns_per_segment: 2,
        compression: Compression::Zstd,
    }
}

async fn library(arctic: &Arctic, options: LibraryOptions) -> Library {
    arctic.create_library("lib", options).await.unwrap()
}

/// Timeseries frame: ts (daily from `start_day`), a: i64, b: f64, s: utf8, c: i64.
fn ts_frame(start_day: i64, n: usize, base: i64) -> InputTable {
    let ts: Vec<i64> = (0..n as i64).map(|i| (start_day + i) * DAY).collect();
    let a: Vec<i64> = (0..n as i64).map(|i| base + i).collect();
    let b: Vec<f64> = a.iter().map(|v| *v as f64 * 0.5).collect();
    let s: Vec<String> = a.iter().map(|v| format!("s{v}")).collect();
    let c: Vec<i64> = a.iter().map(|v| v * 10).collect();
    let schema = Arc::new(Schema::new(vec![
        Field::new("ts", DataType::Timestamp(TimeUnit::Nanosecond, None), false),
        Field::new("a", DataType::Int64, false),
        Field::new("b", DataType::Float64, true),
        Field::new("s", DataType::Utf8, true),
        Field::new("c", DataType::Int64, true),
    ]));
    let cols: Vec<ArrayRef> = vec![
        Arc::new(TimestampNanosecondArray::from(ts)),
        Arc::new(Int64Array::from(a)),
        Arc::new(Float64Array::from(b)),
        Arc::new(StringArray::from(s)),
        Arc::new(Int64Array::from(c)),
    ];
    InputTable::from_batch(RecordBatch::try_new(schema, cols).unwrap())
}

fn ts_options() -> WriteOptions {
    WriteOptions {
        index_column: Some("ts".into()),
        ..Default::default()
    }
}

fn column_i64(batches: &[RecordBatch], name: &str) -> Vec<i64> {
    batches
        .iter()
        .flat_map(|b| {
            let col = b.column_by_name(name).unwrap();
            col.as_primitive::<Int64Type>().values().to_vec()
        })
        .collect()
}

fn column_ts(batches: &[RecordBatch]) -> Vec<i64> {
    batches
        .iter()
        .flat_map(|b| {
            b.column(0)
                .as_primitive::<TimestampNanosecondType>()
                .values()
                .to_vec()
        })
        .collect()
}

fn column_names(schema: &SchemaRef) -> Vec<&str> {
    schema.fields().iter().map(|f| f.name().as_str()).collect()
}

async fn read_all(lib: &Library, symbol: &str) -> qdb_core::ReadResult {
    lib.read(symbol, ReadOptions::default()).await.unwrap()
}

async fn object_count(arctic: &Arctic, prefix: &str) -> usize {
    arctic.storage().list(prefix).await.unwrap().len()
}

#[tokio::test(flavor = "multi_thread")]
async fn round_trip_all_backends() {
    for (name, backend) in backends() {
        let lib = library(&backend.arctic, small_options()).await;
        let version = lib
            .write("sym", ts_frame(0, 10, 0), ts_options())
            .await
            .unwrap();
        assert_eq!(version.version, 0, "{name}");
        assert_eq!(version.num_rows, 10);

        let result = read_all(&lib, "sym").await;
        assert_eq!(result.num_rows(), 10, "{name}");
        assert_eq!(column_names(&result.schema), ["ts", "a", "b", "s", "c"]);
        assert_eq!(
            column_i64(&result.batches, "a"),
            (0..10).collect::<Vec<_>>()
        );
        assert_eq!(
            column_i64(&result.batches, "c"),
            (0..10).map(|v| v * 10).collect::<Vec<_>>()
        );
        assert_eq!(result.schema.field(3).data_type(), &DataType::LargeUtf8);
        let strings: Vec<String> = result
            .batches
            .iter()
            .flat_map(|b| {
                b.column(3)
                    .as_string::<i64>()
                    .iter()
                    .map(|v| v.unwrap().to_string())
                    .collect::<Vec<_>>()
            })
            .collect();
        assert_eq!(strings[7], "s7");
        let floats: Vec<f64> = result
            .batches
            .iter()
            .flat_map(|b| b.column(2).as_primitive::<Float64Type>().values().to_vec())
            .collect();
        assert_eq!(floats[4], 2.0);

        let desc = lib.get_description("sym", &AsOf::Latest).await.unwrap();
        assert_eq!(desc.num_row_slices, 4, "10 rows / 3 per slice");
        assert_eq!(desc.num_column_groups, 2, "4 data columns / 2 per group");
        assert_eq!((desc.index_start, desc.index_end), (Some(0), Some(9 * DAY)));
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn column_and_row_selection() {
    let arctic = Arctic::open("mem://").unwrap();
    let lib = library(&arctic, small_options()).await;
    lib.write("sym", ts_frame(0, 10, 0), ts_options())
        .await
        .unwrap();

    let result = lib
        .read(
            "sym",
            ReadOptions {
                columns: Some(vec!["c".into(), "a".into()]),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(column_names(&result.schema), ["ts", "c", "a"]);
    assert_eq!(column_i64(&result.batches, "c")[9], 90);

    let result = lib
        .read(
            "sym",
            ReadOptions {
                columns: Some(vec![]),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(column_names(&result.schema), ["ts"]);
    assert_eq!(result.num_rows(), 10);

    let read_rows = |range: RowRange| {
        let lib = lib.clone();
        async move {
            let r = lib
                .read(
                    "sym",
                    ReadOptions {
                        row_range: Some(range),
                        ..Default::default()
                    },
                )
                .await
                .unwrap();
            (column_i64(&r.batches, "a"), r.first_row)
        }
    };
    assert_eq!(
        read_rows(RowRange::Range {
            start: Some(2),
            end: Some(7)
        })
        .await,
        (vec![2, 3, 4, 5, 6], 2)
    );
    assert_eq!(read_rows(RowRange::Head(4)).await, (vec![0, 1, 2, 3], 0));
    assert_eq!(read_rows(RowRange::Head(-8)).await, (vec![0, 1], 0));
    assert_eq!(read_rows(RowRange::Tail(3)).await, (vec![7, 8, 9], 7));
    assert_eq!(read_rows(RowRange::Tail(-8)).await, (vec![8, 9], 8));
    assert_eq!(read_rows(RowRange::Tail(0)).await.0, Vec::<i64>::new());
    assert_eq!(
        read_rows(RowRange::Range {
            start: Some(-3),
            end: None
        })
        .await
        .0,
        vec![7, 8, 9]
    );
    assert_eq!(
        read_rows(RowRange::Range {
            start: Some(5),
            end: Some(100)
        })
        .await
        .0,
        vec![5, 6, 7, 8, 9]
    );

    let r = lib
        .read(
            "sym",
            ReadOptions {
                date_range: Some((2 * DAY, 5 * DAY)),
                columns: Some(vec!["a".into()]),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(column_i64(&r.batches, "a"), vec![2, 3, 4, 5]);
    assert_eq!(
        column_ts(&r.batches),
        vec![2 * DAY, 3 * DAY, 4 * DAY, 5 * DAY]
    );
    assert_eq!(r.first_row, 2);

    let r = lib
        .read(
            "sym",
            ReadOptions {
                date_range: Some((2 * DAY + 1, 100 * DAY)),
                row_range: Some(RowRange::Head(6)),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(column_i64(&r.batches, "a"), vec![3, 4, 5]);

    let err = lib
        .read(
            "sym",
            ReadOptions {
                columns: Some(vec!["nope".into()]),
                ..Default::default()
            },
        )
        .await
        .unwrap_err();
    assert!(matches!(err, QdbError::InvalidInput(_)), "{err}");
}

#[tokio::test(flavor = "multi_thread")]
async fn append_extends_and_validates() {
    let arctic = Arctic::open("mem://").unwrap();
    let lib = library(&arctic, small_options()).await;

    let v0 = lib
        .append("sym", ts_frame(0, 4, 0), ts_options())
        .await
        .unwrap();
    assert_eq!(v0.version, 0, "append creates a missing symbol");
    lib.append("sym", ts_frame(4, 5, 4), WriteOptions::default())
        .await
        .unwrap();
    let v2 = lib
        .append("sym", ts_frame(9, 2, 9), ts_options())
        .await
        .unwrap();
    assert_eq!(v2.version, 2);
    assert_eq!(v2.num_rows, 11);
    assert_eq!(
        column_i64(&read_all(&lib, "sym").await.batches, "a"),
        (0..11).collect::<Vec<_>>()
    );

    let old = lib
        .read(
            "sym",
            ReadOptions {
                as_of: AsOf::Version(0),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(column_i64(&old.batches, "a"), vec![0, 1, 2, 3]);

    let err = lib
        .append("sym", ts_frame(3, 2, 0), ts_options())
        .await
        .unwrap_err();
    assert!(matches!(err, QdbError::UnsortedIndex(_)), "{err}");

    // Same timestamp as the last stored row is allowed.
    lib.append("sym", ts_frame(10, 1, 11), ts_options())
        .await
        .unwrap();

    let other = InputTable::from_batch(
        RecordBatch::try_from_iter(vec![(
            "ts",
            Arc::new(TimestampNanosecondArray::from(vec![20 * DAY])) as ArrayRef,
        )])
        .unwrap(),
    );
    let err = lib.append("sym", other, ts_options()).await.unwrap_err();
    assert!(matches!(err, QdbError::SchemaMismatch(_)), "{err}");
}

#[tokio::test(flavor = "multi_thread")]
async fn string_types_from_different_producers_append() {
    let arctic = Arctic::open("mem://").unwrap();
    let lib = library(&arctic, LibraryOptions::default()).await;
    let utf8 = RecordBatch::try_from_iter(vec![(
        "s",
        Arc::new(StringArray::from(vec!["a", "b"])) as ArrayRef,
    )])
    .unwrap();
    let large = RecordBatch::try_from_iter(vec![(
        "s",
        Arc::new(LargeStringArray::from(vec!["c"])) as ArrayRef,
    )])
    .unwrap();
    lib.write("s", InputTable::from_batch(utf8), WriteOptions::default())
        .await
        .unwrap();
    lib.append("s", InputTable::from_batch(large), WriteOptions::default())
        .await
        .unwrap();
    let result = read_all(&lib, "s").await;
    let values: Vec<&str> = result
        .batches
        .iter()
        .flat_map(|b| {
            b.column(0)
                .as_string::<i64>()
                .iter()
                .map(Option::unwrap)
                .collect::<Vec<_>>()
        })
        .collect();
    assert_eq!(values, ["a", "b", "c"]);
}

#[tokio::test(flavor = "multi_thread")]
async fn update_replaces_ranges() {
    let arctic = Arctic::open("mem://").unwrap();
    let lib = library(&arctic, small_options()).await;
    lib.write("sym", ts_frame(0, 10, 0), ts_options())
        .await
        .unwrap();

    // Replace days 4..=5 with two rows at days 4 and 5 (values 100, 101).
    lib.update("sym", ts_frame(4, 2, 100), UpdateOptions::default())
        .await
        .unwrap();
    let r = read_all(&lib, "sym").await;
    assert_eq!(
        column_i64(&r.batches, "a"),
        vec![0, 1, 2, 3, 100, 101, 6, 7, 8, 9]
    );
    assert_eq!(
        column_ts(&r.batches),
        (0..10).map(|d| d * DAY).collect::<Vec<_>>()
    );

    // Wider date range than the data: days 1..=8 replaced by a single row at day 3.
    lib.update(
        "sym",
        ts_frame(3, 1, 500),
        UpdateOptions {
            date_range: Some((DAY, 8 * DAY)),
            ..Default::default()
        },
    )
    .await
    .unwrap();
    let r = read_all(&lib, "sym").await;
    assert_eq!(column_i64(&r.batches, "a"), vec![0, 500, 9]);
    assert_eq!(column_ts(&r.batches), vec![0, 3 * DAY, 9 * DAY]);

    // Extending past the end and before the start.
    lib.update("sym", ts_frame(9, 3, 900), UpdateOptions::default())
        .await
        .unwrap();
    lib.update("sym", ts_frame(-2, 2, -20), UpdateOptions::default())
        .await
        .unwrap();
    let r = read_all(&lib, "sym").await;
    assert_eq!(
        column_i64(&r.batches, "a"),
        vec![-20, -19, 0, 500, 900, 901, 902]
    );
    assert_eq!(r.version.num_rows, 7);
    let desc = lib.get_description("sym", &AsOf::Latest).await.unwrap();
    assert_eq!(desc.num_rows, 7);
    assert_eq!(desc.index_start, Some(-2 * DAY));

    // Row positions stay consistent for row_range reads after updates.
    let tail = lib
        .read(
            "sym",
            ReadOptions {
                row_range: Some(RowRange::Tail(2)),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(column_i64(&tail.batches, "a"), vec![901, 902]);

    // Empty data with a date range deletes rows.
    let empty = ts_frame(0, 0, 0);
    lib.update(
        "sym",
        empty,
        UpdateOptions {
            date_range: Some((0, 9 * DAY)),
            ..Default::default()
        },
    )
    .await
    .unwrap();
    assert_eq!(
        column_i64(&read_all(&lib, "sym").await.batches, "a"),
        vec![-20, -19, 901, 902]
    );

    let err = lib
        .update(
            "sym",
            ts_frame(0, 3, 0),
            UpdateOptions {
                date_range: Some((DAY, DAY)),
                ..Default::default()
            },
        )
        .await
        .unwrap_err();
    assert!(matches!(err, QdbError::InvalidInput(_)), "{err}");

    let err = lib
        .update("missing", ts_frame(0, 1, 0), UpdateOptions::default())
        .await
        .unwrap_err();
    assert!(matches!(err, QdbError::SymbolNotFound(_)));
    lib.update(
        "missing",
        ts_frame(0, 1, 0),
        UpdateOptions {
            upsert: true,
            index_column: Some("ts".into()),
            ..Default::default()
        },
    )
    .await
    .unwrap();
    assert!(lib.has_symbol("missing").await.unwrap());

    lib.write("plain", ts_frame(0, 2, 0), WriteOptions::default())
        .await
        .unwrap();
    let err = lib
        .update("plain", ts_frame(0, 1, 0), UpdateOptions::default())
        .await
        .unwrap_err();
    assert!(matches!(err, QdbError::InvalidInput(_)), "{err}");
}

#[tokio::test(flavor = "multi_thread")]
async fn versions_metadata_and_time_travel() {
    let arctic = Arctic::open("mem://").unwrap();
    let lib = library(&arctic, LibraryOptions::default()).await;
    let v0 = lib
        .write(
            "sym",
            ts_frame(0, 3, 0),
            WriteOptions {
                metadata: Some(b"first".to_vec()),
                normalization: Some("{\"kind\":\"test\"}".into()),
                ..ts_options()
            },
        )
        .await
        .unwrap();
    std::thread::sleep(std::time::Duration::from_millis(5));
    let v1 = lib
        .write("sym", ts_frame(0, 5, 10), ts_options())
        .await
        .unwrap();
    assert_eq!(v1.version, 1);
    assert_eq!(v1.metadata, None);

    let meta = lib.read_metadata("sym", &AsOf::Version(0)).await.unwrap();
    assert_eq!(meta.metadata.as_deref(), Some(&b"first"[..]));
    assert_eq!(meta.normalization.as_deref(), Some("{\"kind\":\"test\"}"));

    let v2 = lib
        .write_metadata("sym", Some(b"meta2".to_vec()))
        .await
        .unwrap();
    assert_eq!(v2.version, 2);
    assert_eq!(
        v2.index_key, v1.index_key,
        "metadata-only version shares data"
    );
    assert_eq!(
        column_i64(&read_all(&lib, "sym").await.batches, "a"),
        (10..15).collect::<Vec<_>>()
    );

    let at_v0 = lib
        .read(
            "sym",
            ReadOptions {
                as_of: AsOf::Timestamp(v0.created_ns),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(at_v0.version.version, 0);
    let err = lib
        .read(
            "sym",
            ReadOptions {
                as_of: AsOf::Timestamp(v0.created_ns - 1),
                ..Default::default()
            },
        )
        .await
        .unwrap_err();
    assert!(matches!(err, QdbError::VersionNotFound { .. }));

    let versions: Vec<u64> = lib
        .list_versions(Some("sym"))
        .await
        .unwrap()
        .iter()
        .map(|v| v.version)
        .collect();
    assert_eq!(versions, vec![2, 1, 0]);

    let err = lib.read("nope", ReadOptions::default()).await.unwrap_err();
    assert!(matches!(err, QdbError::SymbolNotFound(_)));
    let err = lib
        .read(
            "sym",
            ReadOptions {
                as_of: AsOf::Version(7),
                ..Default::default()
            },
        )
        .await
        .unwrap_err();
    assert!(matches!(err, QdbError::VersionNotFound { .. }));
}

#[tokio::test(flavor = "multi_thread")]
async fn deletion_collects_unreferenced_data() {
    let arctic = Arctic::open("mem://").unwrap();
    let lib = library(&arctic, small_options()).await;
    lib.write("sym", ts_frame(0, 6, 0), ts_options())
        .await
        .unwrap();
    lib.append("sym", ts_frame(6, 3, 6), ts_options())
        .await
        .unwrap();
    lib.write("other", ts_frame(0, 3, 0), ts_options())
        .await
        .unwrap();
    let data_prefix = "lib/data/sym/";
    // v0: 2 slices x 2 groups; v1 adds 1 slice x 2 groups.
    assert_eq!(object_count(&arctic, data_prefix).await, 6);

    // Deleting v0 keeps the segments v1 still shares.
    lib.delete_versions("sym", &[0]).await.unwrap();
    assert_eq!(object_count(&arctic, data_prefix).await, 6);
    assert_eq!(
        column_i64(&read_all(&lib, "sym").await.batches, "a"),
        (0..9).collect::<Vec<_>>()
    );

    lib.write("sym", ts_frame(0, 1, 0), ts_options())
        .await
        .unwrap();
    lib.prune_previous_versions("sym").await.unwrap();
    assert_eq!(object_count(&arctic, data_prefix).await, 2);
    assert_eq!(object_count(&arctic, "lib/index/sym/").await, 1);
    let versions: Vec<u64> = lib
        .list_versions(Some("sym"))
        .await
        .unwrap()
        .iter()
        .map(|v| v.version)
        .collect();
    assert_eq!(versions, vec![2]);

    lib.write(
        "sym",
        ts_frame(0, 2, 0),
        WriteOptions {
            prune_previous_versions: true,
            ..ts_options()
        },
    )
    .await
    .unwrap();
    assert_eq!(object_count(&arctic, "lib/versions/sym/").await, 1);

    lib.delete("sym").await.unwrap();
    assert!(!lib.has_symbol("sym").await.unwrap());
    assert_eq!(lib.list_symbols().await.unwrap(), vec!["other"]);
    assert_eq!(object_count(&arctic, data_prefix).await, 0);
    assert_eq!(object_count(&arctic, "lib/index/sym/").await, 0);
    assert!(matches!(
        lib.delete("sym").await.unwrap_err(),
        QdbError::SymbolNotFound(_)
    ));

    let v = lib
        .write("sym", ts_frame(0, 1, 0), ts_options())
        .await
        .unwrap();
    assert_eq!(v.version, 0, "numbering restarts after a full delete");
}

#[tokio::test(flavor = "multi_thread")]
async fn snapshots_pin_versions() {
    let arctic = Arctic::open("mem://").unwrap();
    let lib = library(&arctic, small_options()).await;
    lib.write("a", ts_frame(0, 4, 0), ts_options())
        .await
        .unwrap();
    lib.write("b", ts_frame(0, 2, 50), ts_options())
        .await
        .unwrap();
    lib.snapshot(
        "snap1",
        SnapshotOptions {
            metadata: Some(b"m".to_vec()),
            ..Default::default()
        },
    )
    .await
    .unwrap();
    assert!(matches!(
        lib.snapshot("snap1", SnapshotOptions::default())
            .await
            .unwrap_err(),
        QdbError::SnapshotExists(_)
    ));

    lib.write("a", ts_frame(0, 1, 100), ts_options())
        .await
        .unwrap();
    lib.delete("b").await.unwrap();

    let from_snap = |symbol: &'static str| {
        let lib = lib.clone();
        async move {
            lib.read(
                symbol,
                ReadOptions {
                    as_of: AsOf::Snapshot("snap1".into()),
                    ..Default::default()
                },
            )
            .await
        }
    };
    assert_eq!(
        column_i64(&from_snap("a").await.unwrap().batches, "a"),
        vec![0, 1, 2, 3]
    );
    assert_eq!(
        column_i64(&from_snap("b").await.unwrap().batches, "a"),
        vec![50, 51]
    );
    assert_eq!(
        column_i64(&read_all(&lib, "a").await.batches, "a"),
        vec![100]
    );

    let snaps = lib.list_snapshots().await.unwrap();
    assert_eq!(snaps.len(), 1);
    assert_eq!(snaps[0].metadata.as_deref(), Some(&b"m"[..]));
    let mut symbols = snaps[0].symbols.clone();
    symbols.sort();
    assert_eq!(symbols, vec![("a".to_string(), 0), ("b".to_string(), 0)]);
    let listing = lib.list_versions(Some("a")).await.unwrap();
    assert_eq!(listing[1].snapshots, vec!["snap1".to_string()]);

    // Pruning keeps data still referenced by the snapshot.
    lib.prune_previous_versions("a").await.unwrap();
    assert_eq!(
        column_i64(&from_snap("a").await.unwrap().batches, "a"),
        vec![0, 1, 2, 3]
    );

    let mut pinned = HashMap::new();
    pinned.insert("a".to_string(), 1);
    lib.snapshot(
        "snap2",
        SnapshotOptions {
            symbols: Some(vec!["a".into()]),
            versions: pinned,
            ..Default::default()
        },
    )
    .await
    .unwrap();

    lib.delete_snapshot("snap1").await.unwrap();
    assert!(matches!(
        from_snap("a").await.unwrap_err(),
        QdbError::SnapshotNotFound(_)
    ));
    assert_eq!(object_count(&arctic, "lib/data/b/").await, 0);
    // Only the current version of 'a' (1 slice x 2 groups) remains.
    assert_eq!(object_count(&arctic, "lib/data/a/").await, 2);
    assert!(matches!(
        lib.delete_snapshot("snap1").await.unwrap_err(),
        QdbError::SnapshotNotFound(_)
    ));
}

#[tokio::test(flavor = "multi_thread")]
async fn concurrent_writes_get_distinct_versions() {
    let dir = tempfile::tempdir().unwrap();
    let arctic = Arctic::open(&format!("lmdb://{}", dir.path().display())).unwrap();
    let lib = library(&arctic, LibraryOptions::default()).await;
    let tasks: Vec<_> = (0..8)
        .map(|i| {
            let lib = lib.clone();
            tokio::spawn(async move { lib.write("sym", ts_frame(0, 2, i), ts_options()).await })
        })
        .collect();
    let mut versions = Vec::new();
    for t in tasks {
        versions.push(t.await.unwrap().unwrap().version);
    }
    versions.sort_unstable();
    assert_eq!(versions, (0..8).collect::<Vec<_>>());
}

#[tokio::test(flavor = "multi_thread")]
async fn concurrent_appends_never_lose_data() {
    let arctic = Arctic::open("mem://").unwrap();
    let lib = library(&arctic, LibraryOptions::default()).await;
    lib.write("sym", ts_frame(0, 2, 0), WriteOptions::default())
        .await
        .unwrap();
    let tasks: Vec<_> = (0..8)
        .map(|i| {
            let lib = lib.clone();
            tokio::spawn(async move {
                lib.append(
                    "sym",
                    ts_frame(0, 2, 100 * (i + 1)),
                    WriteOptions::default(),
                )
                .await
            })
        })
        .collect();
    let mut committed = 0;
    for t in tasks {
        match t.await.unwrap() {
            Ok(_) => committed += 1,
            Err(QdbError::ConcurrentModification(_)) => {}
            Err(e) => panic!("unexpected error {e}"),
        }
    }
    assert!(committed >= 1);
    let latest = read_all(&lib, "sym").await;
    assert_eq!(latest.version.version, committed);
    assert_eq!(latest.num_rows(), 2 + 2 * committed as usize);
}

#[tokio::test(flavor = "multi_thread")]
async fn libraries_lifecycle() {
    let arctic = Arctic::open("mem://").unwrap();
    assert!(arctic.list_libraries().await.unwrap().is_empty());
    let lib = arctic
        .create_library("Research/Equities v2", LibraryOptions::default())
        .await
        .unwrap();
    assert_eq!(lib.name(), "Research/Equities v2");
    lib.write("AAPL", ts_frame(0, 1, 0), ts_options())
        .await
        .unwrap();
    lib.write("aapl", ts_frame(0, 1, 5), ts_options())
        .await
        .unwrap();
    assert_eq!(lib.list_symbols().await.unwrap(), vec!["AAPL", "aapl"]);

    assert!(matches!(
        arctic
            .create_library("Research/Equities v2", LibraryOptions::default())
            .await
            .unwrap_err(),
        QdbError::LibraryExists(_)
    ));
    assert!(matches!(
        arctic.get_library("nope").await.unwrap_err(),
        QdbError::LibraryNotFound(_)
    ));
    arctic
        .get_or_create_library("second", small_options())
        .await
        .unwrap();
    let again = arctic
        .get_or_create_library("second", LibraryOptions::default())
        .await
        .unwrap();
    assert_eq!(again.options(), &small_options(), "existing options win");
    assert_eq!(
        arctic.list_libraries().await.unwrap(),
        vec!["Research/Equities v2", "second"]
    );

    arctic.delete_library("Research/Equities v2").await.unwrap();
    assert_eq!(arctic.list_libraries().await.unwrap(), vec!["second"]);
    assert!(arctic.storage().list("Research").await.unwrap().is_empty());
    assert!(arctic.storage().list("R").await.unwrap().is_empty());
    arctic.delete_library("never-existed").await.unwrap();
    assert!(
        arctic
            .create_library("_qdb", LibraryOptions::default())
            .await
            .is_err()
    );
    assert!(
        arctic
            .create_library("", LibraryOptions::default())
            .await
            .is_err()
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn empty_and_index_only_frames() {
    let arctic = Arctic::open("mem://").unwrap();
    let lib = library(&arctic, small_options()).await;
    lib.write("empty", ts_frame(0, 0, 0), ts_options())
        .await
        .unwrap();
    let r = read_all(&lib, "empty").await;
    assert_eq!(r.num_rows(), 0);
    assert_eq!(column_names(&r.schema), ["ts", "a", "b", "s", "c"]);
    lib.append("empty", ts_frame(0, 2, 0), ts_options())
        .await
        .unwrap();
    assert_eq!(read_all(&lib, "empty").await.num_rows(), 2);

    let index_only = InputTable::from_batch(
        RecordBatch::try_from_iter(vec![(
            "ts",
            Arc::new(TimestampNanosecondArray::from(vec![
                0,
                DAY,
                2 * DAY,
                3 * DAY,
            ])) as ArrayRef,
        )])
        .unwrap(),
    );
    lib.write("idx", index_only, ts_options()).await.unwrap();
    let r = read_all(&lib, "idx").await;
    assert_eq!(column_ts(&r.batches), vec![0, DAY, 2 * DAY, 3 * DAY]);

    let unsorted = InputTable::from_batch(
        RecordBatch::try_from_iter(vec![(
            "ts",
            Arc::new(TimestampNanosecondArray::from(vec![DAY, 0])) as ArrayRef,
        )])
        .unwrap(),
    );
    assert!(matches!(
        lib.write("bad", unsorted, ts_options()).await.unwrap_err(),
        QdbError::UnsortedIndex(_)
    ));
    let not_ts = InputTable::from_batch(
        RecordBatch::try_from_iter(vec![(
            "ts",
            Arc::new(Int64Array::from(vec![1])) as ArrayRef,
        )])
        .unwrap(),
    );
    assert!(matches!(
        lib.write("bad", not_ts, ts_options()).await.unwrap_err(),
        QdbError::InvalidInput(_)
    ));
    assert!(!lib.has_symbol("bad").await.unwrap());
}

#[tokio::test(flavor = "multi_thread")]
async fn large_frame_across_many_segments() {
    let arctic = Arctic::open("mem://").unwrap();
    let lib = library(
        &arctic,
        LibraryOptions {
            rows_per_segment: 1_000,
            columns_per_segment: 3,
            compression: Compression::Lz4,
        },
    )
    .await;
    let n = 25_500;
    lib.write("big", ts_frame(0, n, 0), ts_options())
        .await
        .unwrap();
    let r = read_all(&lib, "big").await;
    assert_eq!(r.num_rows(), n);
    assert_eq!(
        column_i64(&r.batches, "a"),
        (0..n as i64).collect::<Vec<_>>()
    );
    let desc = lib.get_description("big", &AsOf::Latest).await.unwrap();
    assert_eq!(desc.num_row_slices, 26);
    assert_eq!(desc.num_column_groups, 2);
}

#[tokio::test(flavor = "multi_thread")]
async fn null_typed_columns_adopt_the_first_real_type() {
    use arrow_array::NullArray;
    let arctic = Arctic::open("mem://").unwrap();
    let lib = library(&arctic, small_options()).await;
    let nulls = RecordBatch::try_from_iter(vec![
        ("x", Arc::new(Int64Array::from(vec![1, 2])) as ArrayRef),
        ("s", Arc::new(NullArray::new(2)) as ArrayRef),
    ])
    .unwrap();
    let strings = RecordBatch::try_from_iter(vec![
        ("x", Arc::new(Int64Array::from(vec![3])) as ArrayRef),
        ("s", Arc::new(StringArray::from(vec!["a"])) as ArrayRef),
    ])
    .unwrap();
    lib.write(
        "sym",
        InputTable::from_batch(nulls.clone()),
        WriteOptions::default(),
    )
    .await
    .unwrap();
    lib.append(
        "sym",
        InputTable::from_batch(strings),
        WriteOptions::default(),
    )
    .await
    .unwrap();
    // Null-typed data can also be appended to a typed column.
    lib.append(
        "sym",
        InputTable::from_batch(nulls),
        WriteOptions::default(),
    )
    .await
    .unwrap();
    let r = read_all(&lib, "sym").await;
    assert_eq!(r.schema.field(1).data_type(), &DataType::LargeUtf8);
    let s: Vec<Option<String>> = r
        .batches
        .iter()
        .flat_map(|b| {
            b.column(1)
                .as_string::<i64>()
                .iter()
                .map(|v| v.map(str::to_string))
                .collect::<Vec<_>>()
        })
        .collect();
    assert_eq!(s, vec![None, None, Some("a".into()), None, None]);
    let first = lib
        .read(
            "sym",
            ReadOptions {
                as_of: AsOf::Version(0),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(first.schema.field(1).data_type(), &DataType::Null);
}

#[tokio::test(flavor = "multi_thread")]
async fn timestamp_units_are_reconciled_losslessly() {
    use arrow_array::{TimestampMicrosecondArray, TimestampSecondArray};
    let arctic = Arctic::open("mem://").unwrap();
    let lib = library(&arctic, small_options()).await;
    let ns = RecordBatch::try_from_iter(vec![(
        "ts",
        Arc::new(TimestampNanosecondArray::from(vec![0, DAY])) as ArrayRef,
    )])
    .unwrap();
    let us = RecordBatch::try_from_iter(vec![(
        "ts",
        Arc::new(TimestampMicrosecondArray::from(vec![
            2 * DAY / 1000,
            3 * DAY / 1000,
        ])) as ArrayRef,
    )])
    .unwrap();
    lib.write("sym", InputTable::from_batch(ns), ts_options())
        .await
        .unwrap();
    lib.append("sym", InputTable::from_batch(us.clone()), ts_options())
        .await
        .unwrap();
    let r = read_all(&lib, "sym").await;
    assert_eq!(column_ts(&r.batches), vec![0, DAY, 2 * DAY, 3 * DAY]);

    // Coarser stored unit: values that fit are accepted, sub-second ones are refused.
    let secs = RecordBatch::try_from_iter(vec![(
        "ts",
        Arc::new(TimestampSecondArray::from(vec![0])) as ArrayRef,
    )])
    .unwrap();
    lib.write("coarse", InputTable::from_batch(secs), ts_options())
        .await
        .unwrap();
    lib.append("coarse", InputTable::from_batch(us), ts_options())
        .await
        .unwrap();
    let fine = RecordBatch::try_from_iter(vec![(
        "ts",
        Arc::new(TimestampNanosecondArray::from(vec![5 * DAY + 1])) as ArrayRef,
    )])
    .unwrap();
    let err = lib
        .append("coarse", InputTable::from_batch(fine), ts_options())
        .await
        .unwrap_err();
    assert!(matches!(err, QdbError::SchemaMismatch(_)), "{err}");
}

#[tokio::test(flavor = "multi_thread")]
async fn lmdb_reads_do_not_pin_the_database() {
    // Uncompressed segments decode as views of the stored bytes; with zero-copy LMDB reads
    // the engine must copy them out, or holding a result would block map growth.
    let dir = tempfile::tempdir().unwrap();
    let arctic = Arctic::open(&format!("lmdb://{}?map_size=1MB", dir.path().display())).unwrap();
    let lib = arctic
        .create_library(
            "lib",
            LibraryOptions {
                compression: Compression::None,
                ..LibraryOptions::default()
            },
        )
        .await
        .unwrap();
    // Large enough for LMDB overflow pages, whose data is aligned well enough for Arrow to
    // decode in place (small values in leaf pages are realigned, i.e. copied, by Arrow).
    lib.write("small", ts_frame(0, 5_000, 0), ts_options())
        .await
        .unwrap();
    let held = read_all(&lib, "small").await;
    let start = std::time::Instant::now();
    lib.write("big", ts_frame(0, 100_000, 0), ts_options())
        .await
        .unwrap();
    assert!(
        start.elapsed() < std::time::Duration::from_secs(10),
        "map growth waited for a pinned read"
    );
    assert_eq!(
        column_i64(&held.batches, "a"),
        (0..5_000).collect::<Vec<_>>()
    );
    assert_eq!(read_all(&lib, "big").await.num_rows(), 100_000);
}

/// Model-based test: random updates, appends and version deletions on tiny segments must
/// always read back exactly like a plain sorted map from timestamp to value.
#[tokio::test(flavor = "multi_thread")]
async fn random_updates_match_a_reference_model() {
    use std::collections::BTreeMap;
    let arctic = Arctic::open("mem://").unwrap();
    let lib = library(
        &arctic,
        LibraryOptions {
            rows_per_segment: 7,
            columns_per_segment: 2,
            compression: Compression::None,
        },
    )
    .await;
    let mut seed: u64 = 0x5eed;
    let mut rand = |n: u64| {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (seed >> 33) % n
    };
    // Reference: day -> value of column "a" (other columns derive from it, see ts_frame).
    let mut model: BTreeMap<i64, i64> = (0..60).map(|d| (d, d)).collect();
    lib.write("sym", ts_frame(0, 60, 0), ts_options())
        .await
        .unwrap();
    let mut next_value = 1_000;
    for step in 0..150 {
        match rand(10) {
            0..=5 => {
                let first = rand(80) as i64 - 10;
                let len = rand(12) as usize;
                let span = rand(5) as i64;
                let (lo, hi) = (first, first + len.max(1) as i64 - 1 + span);
                lib.update(
                    "sym",
                    ts_frame(first, len, next_value),
                    UpdateOptions {
                        date_range: Some((lo * DAY, hi * DAY)),
                        ..Default::default()
                    },
                )
                .await
                .unwrap();
                model.retain(|d, _| *d < lo || *d > hi);
                for i in 0..len as i64 {
                    model.insert(first + i, next_value + i);
                }
                next_value += 1_000;
            }
            6 | 7 => {
                let start = model.keys().next_back().map_or(0, |d| d + 1);
                let len = rand(9) as usize + 1;
                lib.append("sym", ts_frame(start, len, next_value), ts_options())
                    .await
                    .unwrap();
                for i in 0..len as i64 {
                    model.insert(start + i, next_value + i);
                }
                next_value += 1_000;
            }
            8 => {
                let versions = lib.list_versions(Some("sym")).await.unwrap();
                if versions.len() > 2 {
                    let victim = versions[1 + rand(versions.len() as u64 - 1) as usize].version;
                    lib.delete_versions("sym", &[victim]).await.unwrap();
                }
            }
            _ => lib.prune_previous_versions("sym").await.unwrap(),
        }

        let r = read_all(&lib, "sym").await;
        let expected_a: Vec<i64> = model.values().copied().collect();
        let expected_ts: Vec<i64> = model.keys().map(|d| d * DAY).collect();
        assert_eq!(column_i64(&r.batches, "a"), expected_a, "step {step}");
        assert_eq!(column_ts(&r.batches), expected_ts, "step {step}");
        assert_eq!(
            column_i64(&r.batches, "c"),
            expected_a.iter().map(|v| v * 10).collect::<Vec<_>>(),
            "step {step}"
        );
        assert_eq!(r.version.num_rows as usize, model.len(), "step {step}");

        let n = model.len() as i64;
        let (a, b) = (rand(n as u64 + 1) as i64, rand(n as u64 + 1) as i64);
        let (a, b) = (a.min(b), a.max(b));
        let part = lib
            .read(
                "sym",
                ReadOptions {
                    row_range: Some(RowRange::Range {
                        start: Some(a),
                        end: Some(b),
                    }),
                    columns: Some(vec!["c".into()]),
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(
            column_i64(&part.batches, "c"),
            expected_a[a as usize..b as usize]
                .iter()
                .map(|v| v * 10)
                .collect::<Vec<_>>(),
            "step {step} rows {a}..{b}"
        );
        let (d0, d1) = (rand(90) as i64 - 15, rand(90) as i64 - 15);
        let (d0, d1) = (d0.min(d1), d0.max(d1));
        let ranged = lib
            .read(
                "sym",
                ReadOptions {
                    date_range: Some((d0 * DAY, d1 * DAY)),
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        let expected: Vec<i64> = model.range(d0..=d1).map(|(_, v)| *v).collect();
        assert_eq!(
            column_i64(&ranged.batches, "a"),
            expected,
            "step {step} days {d0}..={d1}"
        );
    }
    // Every stored object is still referenced (no leaks) and every reference resolves.
    lib.prune_previous_versions("sym").await.unwrap();
    let desc = lib.get_description("sym", &AsOf::Latest).await.unwrap();
    assert_eq!(desc.num_rows as usize, model.len());
    lib.delete("sym").await.unwrap();
    assert!(arctic.storage().list("lib/data/").await.unwrap().is_empty());
    assert!(
        arctic
            .storage()
            .list("lib/index/")
            .await
            .unwrap()
            .is_empty()
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn windowed_indexes_use_format_version_two_only() {
    let arctic = Arctic::open("mem://").unwrap();
    // Uncompressed: Parquet segments (format version 3) are only written with compression.
    let options = LibraryOptions {
        compression: Compression::None,
        ..small_options()
    };
    let lib = library(&arctic, options).await;
    lib.write("sym", ts_frame(0, 10, 0), ts_options())
        .await
        .unwrap();
    let index_versions = |arctic: Arctic| async move {
        let mut out = Vec::new();
        for key in arctic.storage().list("lib/index/").await.unwrap() {
            let bytes = arctic.storage().get(&key).await.unwrap().unwrap();
            let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
            out.push(v["format_version"].as_u64().unwrap());
        }
        out
    };
    assert_eq!(index_versions(arctic.clone()).await, vec![1]);
    lib.update("sym", ts_frame(4, 1, 100), UpdateOptions::default())
        .await
        .unwrap();
    let mut versions = index_versions(arctic.clone()).await;
    versions.sort_unstable();
    assert_eq!(versions, vec![1, 2]);
    let r = read_all(&lib, "sym").await;
    assert_eq!(
        column_i64(&r.batches, "a"),
        vec![0, 1, 2, 3, 100, 5, 6, 7, 8, 9]
    );
}

/// Bindings run engine futures on a multi-threaded runtime, so they must be `Send`.
#[test]
fn engine_futures_are_send() {
    fn assert_send<T: Send>(_: T) {}
    let rt = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    let arctic = Arctic::open("mem://").unwrap();
    let lib = rt
        .block_on(arctic.create_library("lib", LibraryOptions::default()))
        .unwrap();
    assert_send(lib.write("s", ts_frame(0, 1, 0), ts_options()));
    assert_send(lib.append("s", ts_frame(0, 1, 0), ts_options()));
    assert_send(lib.update("s", ts_frame(0, 1, 0), UpdateOptions::default()));
    assert_send(lib.read("s", ReadOptions::default()));
    assert_send(lib.read_metadata("s", &AsOf::Latest));
    assert_send(lib.get_description("s", &AsOf::Latest));
    assert_send(lib.write_metadata("s", None));
    assert_send(lib.list_versions(None));
    assert_send(lib.delete("s"));
    assert_send(lib.delete_versions("s", &[0]));
    assert_send(lib.prune_previous_versions("s"));
    assert_send(lib.snapshot("x", SnapshotOptions::default()));
    assert_send(lib.delete_snapshot("x"));
    assert_send(arctic.delete_library("lib"));
}

/// Many small updates must not fragment a symbol without bound or make reads decode the same
/// file once per window.
#[tokio::test(flavor = "multi_thread")]
async fn repeated_small_updates_keep_fragmentation_bounded() {
    let arctic = Arctic::open("mem://").unwrap();
    let lib = library(
        &arctic,
        LibraryOptions {
            rows_per_segment: 1_000,
            columns_per_segment: 127,
            compression: Compression::Lz4,
        },
    )
    .await;
    lib.write("sym", ts_frame(0, 1_000, 0), ts_options())
        .await
        .unwrap();
    let mut seed: u64 = 7;
    for i in 0..200 {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let day = ((seed >> 33) % 1_000) as i64;
        lib.update(
            "sym",
            ts_frame(day, 1, 10_000 + i),
            UpdateOptions {
                prune_previous_versions: true,
                ..Default::default()
            },
        )
        .await
        .unwrap();
    }
    let desc = lib.get_description("sym", &AsOf::Latest).await.unwrap();
    assert_eq!(desc.num_rows, 1_000);
    // Every kept window is at least an eighth of a segment; new rows join small neighbours.
    assert!(
        desc.num_row_slices <= 1_000 / 125 * 2 + 200 / 2,
        "{} slices",
        desc.num_row_slices
    );
    let r = read_all(&lib, "sym").await;
    assert_eq!(
        column_ts(&r.batches),
        (0..1_000).map(|d| d * DAY).collect::<Vec<_>>()
    );
}

/// Garbage collection must not delete anything when a retained index cannot be read (for
/// example one written by a newer QDB): data would otherwise be orphaned.
#[tokio::test(flavor = "multi_thread")]
async fn gc_aborts_cleanly_on_unreadable_retained_index() {
    let arctic = Arctic::open("mem://").unwrap();
    let lib = library(&arctic, LibraryOptions::default()).await;
    lib.write("sym", ts_frame(0, 3, 0), ts_options())
        .await
        .unwrap();
    let v1 = lib
        .write("sym", ts_frame(0, 3, 10), ts_options())
        .await
        .unwrap();
    let storage = arctic.storage();
    let raw = storage.get(&v1.index_key).await.unwrap().unwrap();
    let mut json: serde_json::Value = serde_json::from_slice(&raw).unwrap();
    json["format_version"] = 99.into();
    storage
        .put(
            &v1.index_key,
            bytes::Bytes::from(serde_json::to_vec(&json).unwrap()),
            qdb_core::storage::PutMode::Overwrite,
        )
        .await
        .unwrap();
    let before = storage.list("lib/").await.unwrap();
    let err = lib.delete_versions("sym", &[0]).await.unwrap_err();
    assert!(matches!(err, QdbError::UnsupportedFormat(99)), "{err}");
    assert_eq!(
        storage.list("lib/").await.unwrap(),
        before,
        "nothing may be deleted"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn view_reads_report_their_ranges_and_into_owned_releases_storage() {
    let dir = tempfile::tempdir().unwrap();
    let arctic = Arctic::open(&format!("lmdb://{}?map_size=1MB", dir.path().display())).unwrap();
    let lib = arctic
        .create_library(
            "lib",
            LibraryOptions {
                compression: Compression::None,
                ..LibraryOptions::default()
            },
        )
        .await
        .unwrap();
    lib.write("small", ts_frame(0, 5_000, 0), ts_options())
        .await
        .unwrap();
    let viewed = lib
        .read(
            "small",
            ReadOptions {
                allow_views: true,
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert!(!viewed.view_ranges.is_empty());
    let owned = viewed.into_owned().unwrap();
    assert!(owned.view_ranges.is_empty());
    let start = std::time::Instant::now();
    lib.write("big", ts_frame(0, 100_000, 0), ts_options())
        .await
        .unwrap();
    assert!(start.elapsed() < std::time::Duration::from_secs(10));
    assert_eq!(
        column_i64(&owned.batches, "a"),
        (0..5_000).collect::<Vec<_>>()
    );
}

/// Storage wrapper counting `get_many` calls (each is one LMDB read transaction).
#[derive(Debug)]
struct CountingStorage {
    inner: Arc<dyn qdb_core::storage::Storage>,
    get_many_calls: std::sync::atomic::AtomicUsize,
}

#[async_trait::async_trait]
impl qdb_core::storage::Storage for CountingStorage {
    async fn get(&self, key: &str) -> qdb_core::storage::Result<Option<bytes::Bytes>> {
        self.inner.get(key).await
    }
    async fn get_many(
        &self,
        keys: &[String],
    ) -> qdb_core::storage::Result<Vec<Option<bytes::Bytes>>> {
        self.get_many_calls
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        self.inner.get_many(keys).await
    }
    async fn put(
        &self,
        key: &str,
        value: bytes::Bytes,
        mode: qdb_core::storage::PutMode,
    ) -> qdb_core::storage::Result<()> {
        self.inner.put(key, value, mode).await
    }
    async fn put_many(
        &self,
        items: Vec<(String, bytes::Bytes, qdb_core::storage::PutMode)>,
    ) -> qdb_core::storage::Result<()> {
        self.inner.put_many(items).await
    }
    async fn delete(&self, key: &str) -> qdb_core::storage::Result<()> {
        self.inner.delete(key).await
    }
    async fn list(&self, prefix: &str) -> qdb_core::storage::Result<Vec<String>> {
        self.inner.list(prefix).await
    }
    fn values_pin_storage(&self) -> bool {
        self.inner.values_pin_storage()
    }
    fn prefers_batched_writes(&self) -> bool {
        self.inner.prefers_batched_writes()
    }
    fn describe(&self) -> String {
        self.inner.describe()
    }
}

/// A view-mode read keeps every fetched value pinned until it returns. Pinning values in a
/// second transaction while the first is held can deadlock against a map resize (which waits
/// for the first transaction, while the second waits for the resize), so view-mode reads
/// must fetch everything in one transaction, however many files they touch.
#[tokio::test(flavor = "multi_thread")]
async fn view_reads_use_a_single_transaction() {
    let dir = tempfile::tempdir().unwrap();
    let storage = Arc::new(CountingStorage {
        inner: qdb_core::storage::open(&format!("lmdb://{}", dir.path().display())).unwrap(),
        get_many_calls: Default::default(),
    });
    let arctic = Arctic::with_storage(storage.clone());
    let lib = arctic
        .create_library(
            "lib",
            LibraryOptions {
                rows_per_segment: 10,
                columns_per_segment: 127,
                compression: Compression::None,
            },
        )
        .await
        .unwrap();
    lib.write("sym", ts_frame(0, 1_000, 0), ts_options())
        .await
        .unwrap(); // 100 segment files
    let reads = |allow_views: bool| {
        let lib = lib.clone();
        let storage = storage.clone();
        async move {
            let before = storage
                .get_many_calls
                .load(std::sync::atomic::Ordering::SeqCst);
            let result = lib
                .read(
                    "sym",
                    ReadOptions {
                        allow_views,
                        ..Default::default()
                    },
                )
                .await
                .unwrap();
            assert_eq!(result.num_rows(), 1_000);
            storage
                .get_many_calls
                .load(std::sync::atomic::Ordering::SeqCst)
                - before
        }
    };
    // Version and index lookups use plain `get`; segment fetches use `get_many`.
    assert_eq!(
        reads(true).await,
        1,
        "view-mode reads must pin a single transaction"
    );
    assert!(
        reads(false).await >= 2,
        "copying reads may batch (and release) as they go"
    );
}

/// View-keeping queries over wide symbols whose estimated decoded size exceeds one `Scan` chunk
/// (256 MiB) must still fetch everything in a single LMDB transaction so they can never deadlock
/// against a concurrent map resize.
#[tokio::test(flavor = "multi_thread")]
async fn view_queries_use_a_single_transaction() {
    let dir = tempfile::tempdir().unwrap();
    let storage = Arc::new(CountingStorage {
        inner: qdb_core::storage::open(&format!("lmdb://{}", dir.path().display())).unwrap(),
        get_many_calls: Default::default(),
    });
    let arctic = Arctic::with_storage(storage.clone());
    let lib = arctic
        .create_library(
            "lib",
            LibraryOptions {
                rows_per_segment: 50_000,
                columns_per_segment: 127,
                compression: Compression::Lz4,
            },
        )
        .await
        .unwrap();
    // 100 string columns * 32 assumed bytes/col * 100_000 rows = 320 MB > 256 MiB chunk_bytes,
    // across 2 slices (<= 64). Constant strings compress to kilobytes in Parquet.
    let n = 100_000usize;
    let mut fields = vec![Field::new("id", DataType::Int64, false)];
    let mut cols: Vec<ArrayRef> = vec![Arc::new(Int64Array::from_iter_values(0..n as i64))];
    let s_col: ArrayRef = Arc::new(StringArray::from(vec!["x"; n]));
    for i in 0..100 {
        fields.push(Field::new(format!("s{i}"), DataType::Utf8, false));
        cols.push(s_col.clone());
    }
    let schema = Arc::new(Schema::new(fields));
    let batch = RecordBatch::try_new(schema.clone(), cols).unwrap();
    lib.write(
        "wide_str",
        InputTable {
            schema,
            batches: vec![batch],
        },
        WriteOptions::default(),
    )
    .await
    .unwrap();

    let plan = serde_json::json!({"clauses": [{"type": "filter", "expr": {
        "op": "gt", "args": [{"col": "id"}, {"value": 99_990}]
    }}]});
    let before = storage
        .get_many_calls
        .load(std::sync::atomic::Ordering::SeqCst);
    let res = lib
        .query_with_options("wide_str", &AsOf::Latest, &plan, None, true, false)
        .await
        .unwrap();
    let calls = storage
        .get_many_calls
        .load(std::sync::atomic::Ordering::SeqCst)
        - before;
    assert_eq!(
        res.batches.iter().map(RecordBatch::num_rows).sum::<usize>(),
        9
    );
    assert_eq!(
        calls, 1,
        "view-mode queries must fetch all slices in a single LMDB transaction"
    );

    // An unpushed filter (multi-column-group symbol) must NOT bypass Scan chunking when
    // estimated decoded size exceeds one chunk, even with `allow_views = true`.
    let lib_mg = arctic
        .create_library(
            "lib_mg",
            LibraryOptions {
                rows_per_segment: 50_000,
                columns_per_segment: 50,
                compression: Compression::Lz4,
            },
        )
        .await
        .unwrap();
    let mut fields2 = vec![Field::new("id", DataType::Int64, false)];
    let mut cols2: Vec<ArrayRef> = vec![Arc::new(Int64Array::from_iter_values(0..n as i64))];
    for i in 0..100 {
        fields2.push(Field::new(format!("s{i}"), DataType::Utf8, false));
        cols2.push(s_col.clone());
    }
    let schema2 = Arc::new(Schema::new(fields2));
    let batch2 = RecordBatch::try_new(schema2.clone(), cols2).unwrap();
    lib_mg
        .write(
            "wide_mg",
            InputTable {
                schema: schema2,
                batches: vec![batch2],
            },
            WriteOptions::default(),
        )
        .await
        .unwrap();
    let before_mg = storage
        .get_many_calls
        .load(std::sync::atomic::Ordering::SeqCst);
    let res_mg = lib_mg
        .query_with_options("wide_mg", &AsOf::Latest, &plan, None, true, false)
        .await
        .unwrap();
    let calls_mg = storage
        .get_many_calls
        .load(std::sync::atomic::Ordering::SeqCst)
        - before_mg;
    assert_eq!(
        res_mg
            .batches
            .iter()
            .map(RecordBatch::num_rows)
            .sum::<usize>(),
        9
    );
    assert!(
        calls_mg >= 2,
        "unpushed filters must stream in bounded Scan chunks, got {calls_mg} get_many calls"
    );
}

/// A failing upload on a non-batched store must stop spawning unstarted segment jobs and clean up
/// any segments already uploaded, rather than uploading every remaining segment.
#[tokio::test(flavor = "multi_thread")]
async fn write_segments_cancels_remaining_uploads_and_cleans_up_on_error() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Debug)]
    struct FailingPutStorage {
        inner: Arc<dyn qdb_core::storage::Storage>,
        puts: AtomicUsize,
        fail_at: usize,
    }

    #[async_trait::async_trait]
    impl qdb_core::storage::Storage for FailingPutStorage {
        async fn get(&self, key: &str) -> qdb_core::storage::Result<Option<bytes::Bytes>> {
            self.inner.get(key).await
        }
        async fn put(
            &self,
            key: &str,
            value: bytes::Bytes,
            mode: qdb_core::storage::PutMode,
        ) -> qdb_core::storage::Result<()> {
            if key.contains("/data/") {
                let n = self.puts.fetch_add(1, Ordering::SeqCst);
                if n >= self.fail_at {
                    return Err(qdb_core::storage::StorageError::Backend(
                        "injected upload failure".into(),
                    ));
                }
            }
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
        fn prefers_batched_writes(&self) -> bool {
            false
        }
        fn describe(&self) -> String {
            "failing-put".into()
        }
    }

    let inner = qdb_core::storage::open("mem://").unwrap();
    let storage = Arc::new(FailingPutStorage {
        inner: inner.clone(),
        puts: AtomicUsize::new(0),
        fail_at: 2,
    });
    let arctic = Arctic::with_storage(storage.clone());
    let lib = arctic
        .create_library(
            "lib",
            LibraryOptions {
                rows_per_segment: 10,
                columns_per_segment: 127,
                compression: Compression::None,
            },
        )
        .await
        .unwrap();
    // 60 segments (> IO_CONCURRENCY = 16); failure at the 3rd data PUT must stop early and clean up.
    let err = lib
        .write("sym", ts_frame(0, 600, 0), ts_options())
        .await
        .unwrap_err();
    assert!(matches!(err, QdbError::Storage(_)));
    let put_attempts = storage.puts.load(Ordering::SeqCst);
    assert!(
        put_attempts <= 20,
        "expected bounded PUT attempts after early failure, got {put_attempts} of 60"
    );
    let remaining_data = inner.list("lib/data/").await.unwrap();
    assert!(
        remaining_data.is_empty(),
        "expected failed write to clean up uploaded segments, found {remaining_data:?}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn scan_streams_the_same_rows_as_read() {
    for (name, backend) in backends() {
        let lib = library(&backend.arctic, small_options()).await;
        lib.write("sym", ts_frame(0, 20, 0), ts_options())
            .await
            .unwrap();
        // Windows into existing segments, and a rewritten span.
        lib.update("sym", ts_frame(7, 2, 100), UpdateOptions::default())
            .await
            .unwrap();
        for options in [
            ReadOptions::default(),
            ReadOptions {
                columns: Some(vec!["c".into()]),
                date_range: Some((2 * DAY + 1, 14 * DAY)),
                row_range: Some(RowRange::Head(12)),
                ..Default::default()
            },
            // Selects slices but no rows: the scan skips the empty batches.
            ReadOptions {
                date_range: Some((DAY + 1, DAY + 2)),
                ..Default::default()
            },
        ] {
            let read = lib.read("sym", options.clone()).await.unwrap();
            let mut scan = lib.scan("sym", options).await.unwrap();
            assert_eq!(scan.version().version, read.version.version);
            assert_eq!(scan.schema(), &read.schema, "{name}");
            let mut batches = Vec::new();
            while let Some(batch) = scan.next_batch().await.unwrap() {
                assert!(batch.num_rows() > 0 && batch.num_rows() <= 3, "{name}");
                assert_eq!(batch.schema(), read.schema, "{name}");
                batches.push(batch);
            }
            assert_eq!(column_ts(&batches), column_ts(&read.batches), "{name}");
            let last = read.schema.fields().last().unwrap().name();
            assert_eq!(column_i64(&batches, last), column_i64(&read.batches, last));
        }
        // Dropping a scan midway aborts its prefetches.
        let mut scan = lib.scan("sym", ReadOptions::default()).await.unwrap();
        assert!(scan.next_batch().await.unwrap().is_some());
        drop(scan);
    }
}

/// Pseudo-random in `0..5` (no short period for byte-level compression to find).
fn scramble(day: i64) -> i64 {
    ((day as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 59) as i64 % 5
}

/// Timeseries frame of low-cardinality columns, which segments store as Parquet: ts, k (i64
/// in 0..5), s (one of five strings, every third null).
fn low_cardinality_frame(start_day: i64, n: usize) -> InputTable {
    let schema = Arc::new(Schema::new(vec![
        Field::new("ts", DataType::Timestamp(TimeUnit::Nanosecond, None), false),
        Field::new("k", DataType::Int64, true),
        Field::new("s", DataType::Utf8, true),
    ]));
    let cols: Vec<ArrayRef> = vec![
        Arc::new(TimestampNanosecondArray::from_iter_values(
            (0..n as i64).map(|i| (start_day + i) * DAY),
        )),
        Arc::new(Int64Array::from_iter_values(
            (0..n as i64).map(|i| scramble(start_day + i)),
        )),
        Arc::new(StringArray::from_iter((0..n as i64).map(|i| {
            let day = start_day + i;
            (day % 3 != 0).then_some(words(scramble(day + 1)))
        }))),
    ];
    InputTable::from_batch(RecordBatch::try_new(schema, cols).unwrap())
}

fn words(i: i64) -> &'static str {
    ["alpha", "beta", "gamma", "delta", "epsilon"][i as usize]
}

async fn index_records(arctic: &Arctic) -> Vec<serde_json::Value> {
    let mut out = Vec::new();
    for key in arctic.storage().list("lib/index/").await.unwrap() {
        let bytes = arctic.storage().get(&key).await.unwrap().unwrap();
        out.push(serde_json::from_slice(&bytes).unwrap());
    }
    out
}

#[tokio::test(flavor = "multi_thread")]
async fn repetitive_data_is_stored_as_columnar_segments() {
    for (name, backend) in backends() {
        let arctic = backend.arctic.clone();
        let options = LibraryOptions {
            rows_per_segment: 2_000,
            columns_per_segment: 1,
            compression: Compression::Lz4,
        };
        let lib = library(&arctic, options).await;
        lib.write("sym", low_cardinality_frame(0, 5_000), ts_options())
            .await
            .unwrap();
        let records = index_records(&arctic).await;
        assert_eq!(records.len(), 1);
        assert_eq!(records[0]["format_version"], 4, "{name}");
        let segments = records[0]["segments"].as_array().unwrap();
        assert!(
            segments.iter().all(|s| s["encoding"] == "columnar"),
            "{name}: {segments:?}"
        );

        // Windows into columnar segments (update), appends and projections read correctly.
        lib.update(
            "sym",
            low_cardinality_frame(2_500, 10),
            UpdateOptions::default(),
        )
        .await
        .unwrap();
        lib.append("sym", low_cardinality_frame(5_000, 1_000), ts_options())
            .await
            .unwrap();
        let expected = low_cardinality_frame(0, 6_000);
        let r = read_all(&lib, "sym").await;
        let got = arrow_select::concat::concat_batches(&r.schema, &r.batches).unwrap();
        let want = &expected.batches[0];
        assert_eq!(
            column_ts(&r.batches),
            column_ts(&expected.batches),
            "{name}"
        );
        assert_eq!(got.column(1), want.column(1), "{name}");
        assert_eq!(
            arrow_cast::cast(got.column(2), &DataType::Utf8)
                .unwrap()
                .as_ref(),
            want.column(2).as_ref(),
            "{name}"
        );
        let r = lib
            .read(
                "sym",
                ReadOptions {
                    columns: Some(vec!["s".into()]),
                    date_range: Some((1_999 * DAY, 2_002 * DAY)),
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(column_names(&r.schema), vec!["ts", "s"], "{name}");
        let s: Vec<Option<&str>> = r
            .batches
            .iter()
            .flat_map(|b| b.column(1).as_string::<i64>().iter())
            .collect();
        let want: Vec<Option<&str>> = (1_999..=2_002)
            .map(|day| (day % 3 != 0).then_some(words(scramble(day + 1))))
            .collect();
        assert_eq!(s, want, "{name}");
        let mut versions: Vec<u64> = index_records(&arctic)
            .await
            .iter()
            .map(|r| r["format_version"].as_u64().unwrap())
            .collect();
        versions.sort_unstable();
        assert_eq!(versions, vec![4, 4, 4], "{name}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn incompressible_data_stays_ipc() {
    let arctic = Arctic::open("mem://").unwrap();
    let lib = library(&arctic, LibraryOptions::default()).await;
    let mut state = 1u64;
    let noise = Float64Array::from_iter_values((0..5_000).map(|_| {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        f64::from_bits(state >> 2)
    }));
    let batch = RecordBatch::try_from_iter(vec![("x", Arc::new(noise) as ArrayRef)]).unwrap();
    lib.write(
        "sym",
        InputTable::from_batch(batch),
        WriteOptions::default(),
    )
    .await
    .unwrap();
    let records = index_records(&arctic).await;
    assert_eq!(records[0]["format_version"], 1);
    assert!(records[0]["segments"][0].get("encoding").is_none());
}
