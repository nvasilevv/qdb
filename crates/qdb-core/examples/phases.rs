//! Engine-only timings (no Python): where does write/read time go?
//!
//!     cargo run --release -p qdb-core --example phases -- <tmpdir>

use std::sync::Arc;
use std::time::Instant;

use arrow_array::{ArrayRef, Float64Array, RecordBatch, TimestampNanosecondArray};
use bytes::Bytes;
use qdb_core::storage::PutMode;
use qdb_core::{
    Arctic, Compression, InputTable, LibraryOptions, ReadOptions, UpdateOptions, WriteOptions,
};

const ROWS: usize = 5_000_000;
const COLS: usize = 10;

fn frame(rows: usize, start: i64, seed: u64) -> InputTable {
    let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    let mut next = move || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut cols: Vec<(String, ArrayRef)> = vec![(
        "ts".into(),
        Arc::new(TimestampNanosecondArray::from(
            (0..rows as i64)
                .map(|i| (start + i) * 1_000_000_000)
                .collect::<Vec<_>>(),
        )),
    )];
    for c in 0..COLS {
        let v: Vec<f64> = (0..rows).map(|_| next()).collect();
        cols.push((format!("c{c}"), Arc::new(Float64Array::from(v))));
    }
    InputTable::from_batch(RecordBatch::try_from_iter(cols).unwrap())
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.0
}

async fn median<F, Fut>(reps: usize, mut f: F) -> f64
where
    F: FnMut() -> Fut,
    Fut: std::future::Future<Output = ()>,
{
    f().await;
    let mut xs = Vec::new();
    for _ in 0..reps {
        let t = Instant::now();
        f().await;
        xs.push(ms(t));
    }
    xs.sort_by(f64::total_cmp);
    xs[xs.len() / 2]
}

#[tokio::main]
async fn main() {
    let dir = std::env::args().nth(1).expect("tmpdir");
    let data = frame(ROWS, 0, 1);
    let patch = frame(10_000, ROWS as i64 / 3, 2);
    let opts = || WriteOptions {
        index_column: Some("ts".into()),
        prune_previous_versions: true,
        ..Default::default()
    };

    for (label, uri, compression) in [
        (
            "lmdb lz4 ",
            format!("lmdb://{dir}/a?map_size=16GB"),
            Compression::Lz4,
        ),
        (
            "lmdb none",
            format!("lmdb://{dir}/b?map_size=16GB"),
            Compression::None,
        ),
        (
            "lmdb zstd",
            format!("lmdb://{dir}/c?map_size=16GB"),
            Compression::Zstd,
        ),
    ] {
        let lib = Arctic::open(&uri)
            .unwrap()
            .create_library(
                "x",
                LibraryOptions {
                    compression,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        let write = median(3, || async {
            lib.write("s", data.clone(), opts()).await.unwrap();
        })
        .await;
        let read = median(5, || async {
            lib.read("s", ReadOptions::default()).await.unwrap();
        })
        .await;
        let cols = median(5, || async {
            lib.read(
                "s",
                ReadOptions {
                    columns: Some(vec!["c3".into(), "c7".into()]),
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        })
        .await;
        let update = median(5, || async {
            lib.update(
                "s",
                patch.clone(),
                UpdateOptions {
                    prune_previous_versions: true,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        })
        .await;
        println!(
            "{label}  write {write:7.1}  read {read:6.1}  read 2 cols {cols:6.1}  update {update:6.1}  (ms, engine only)"
        );
    }

    // Raw storage: 50 x 8.8 MB objects, the size of this frame's segments.
    let storage = qdb_core::storage::open(&format!("lmdb://{dir}/raw?map_size=16GB")).unwrap();
    let blob = Bytes::from(vec![7u8; 8_800_000]);
    let t = Instant::now();
    for i in 0..50 {
        storage
            .put(&format!("k/{i}"), blob.clone(), PutMode::CreateNew)
            .await
            .unwrap();
    }
    let put = ms(t);
    let t = Instant::now();
    for i in 0..50 {
        storage.get(&format!("k/{i}")).await.unwrap().unwrap();
    }
    println!(
        "raw lmdb: 50 x 8.8MB put {put:.1} ms (sequential), get {:.1} ms (sequential)",
        ms(t)
    );
}
