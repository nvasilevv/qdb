//! Where does LMDB write time go? cargo run --release -p qdb-storage --example lmdb_write -- <dir>
use std::time::Instant;

use heed::types::{Bytes, Str};
use heed::{CommitOrAbort, EnvFlags, EnvOpenOptions, PutFlags};

fn run(dir: &std::path::Path, label: &str, flags: EnvFlags, one_txn: bool, reserve: bool) {
    let path = dir.join(label.replace(' ', "_"));
    std::fs::create_dir_all(&path).unwrap();
    let mut opts = EnvOpenOptions::new().read_txn_without_tls();
    opts.map_size(16 << 30).max_dbs(1);
    unsafe { opts.flags(flags) };
    let env = unsafe { opts.open(&path) }.unwrap();
    let wtxn = env.write_txn().unwrap();
    let db = env
        .create_databases_and_commit(wtxn, |o, w| -> heed::Result<_> {
            Ok(CommitOrAbort::<_, ()>::Commit(
                o.create_database::<Str, Bytes>(w, None)?,
            ))
        })
        .unwrap()
        .unwrap_commit();
    let blob = vec![7u8; 8_800_000];
    let t = Instant::now();
    let mut txn = env.write_txn().unwrap();
    for i in 0..50 {
        let key = format!("k/{i}");
        if reserve {
            db.put_reserved(&mut txn, &key, blob.len(), |r| r.write_all(&blob))
                .unwrap();
        } else {
            db.put_with_flags(&mut txn, PutFlags::empty(), &key, &blob)
                .unwrap();
        }
        if !one_txn {
            txn.commit().unwrap();
            txn = env.write_txn().unwrap();
        }
    }
    txn.commit().unwrap();
    println!(
        "{label:32} {:7.1} ms for 440 MB",
        t.elapsed().as_secs_f64() * 1000.0
    );
}

use std::io::Write;

fn main() {
    let dir = std::path::PathBuf::from(std::env::args().nth(1).expect("dir"));
    run(&dir, "txn per put", EnvFlags::empty(), false, false);
    run(&dir, "single txn", EnvFlags::empty(), true, false);
    run(
        &dir,
        "txn per put + reserve",
        EnvFlags::empty(),
        false,
        true,
    );
    run(
        &dir,
        "txn per put, NOSYNC (diag)",
        EnvFlags::NO_SYNC,
        false,
        false,
    );
    run(
        &dir,
        "txn per put, WRITEMAP",
        EnvFlags::WRITE_MAP,
        false,
        false,
    );
    run(
        &dir,
        "single txn, WRITEMAP",
        EnvFlags::WRITE_MAP,
        true,
        false,
    );
}
