//! Behaviour every backend must share.

use std::sync::Arc;

use bytes::Bytes;
use qdb_storage::{PutMode, Storage, StorageError};

async fn check_backend(storage: Arc<dyn Storage>) {
    assert_eq!(storage.get("a/missing").await.unwrap(), None);

    storage
        .put("lib/x/1", Bytes::from_static(b"one"), PutMode::Overwrite)
        .await
        .unwrap();
    storage
        .put("lib/x/2", Bytes::from_static(b"two"), PutMode::CreateNew)
        .await
        .unwrap();
    storage
        .put("lib/y/1", Bytes::from_static(b"why"), PutMode::Overwrite)
        .await
        .unwrap();
    storage
        .put("lib2/x/1", Bytes::from_static(b"other"), PutMode::Overwrite)
        .await
        .unwrap();

    assert_eq!(
        storage.get("lib/x/1").await.unwrap().as_deref(),
        Some(&b"one"[..])
    );

    let err = storage
        .put("lib/x/2", Bytes::from_static(b"again"), PutMode::CreateNew)
        .await
        .unwrap_err();
    assert!(matches!(err, StorageError::AlreadyExists(_)), "{err:?}");
    assert_eq!(
        storage.get("lib/x/2").await.unwrap().as_deref(),
        Some(&b"two"[..])
    );

    storage
        .put("lib/x/2", Bytes::from_static(b"over"), PutMode::Overwrite)
        .await
        .unwrap();
    assert_eq!(
        storage.get("lib/x/2").await.unwrap().as_deref(),
        Some(&b"over"[..])
    );

    assert_eq!(
        storage.list("lib/x/").await.unwrap(),
        vec!["lib/x/1", "lib/x/2"]
    );
    let entries = storage.list_entries("lib/x/").await.unwrap();
    let entry_keys: Vec<&str> = entries.iter().map(|e| e.key.as_str()).collect();
    assert_eq!(entry_keys, vec!["lib/x/1", "lib/x/2"]);
    let after = storage
        .list_entries_after("lib/x/", "lib/x/1")
        .await
        .unwrap();
    let after_keys: Vec<&str> = after.iter().map(|e| e.key.as_str()).collect();
    assert_eq!(after_keys, vec!["lib/x/2"]);
    assert!(
        storage
            .list_entries_after("lib/x/", "lib/x/2")
            .await
            .unwrap()
            .is_empty()
    );
    if storage.is_remote() {
        assert_eq!(entries[0].size, 3);
        assert_eq!(entries[1].size, 4);
        let etag = entries[0].etag.as_deref();
        let version = entries[0].version.as_deref();
        assert!(
            etag.is_some() || version.is_some(),
            "remote list_entries must include etag or version"
        );
        assert!(
            storage
                .put_if_match("lib/x/1", Bytes::from_static(b"one-cas"), etag, version)
                .await
                .unwrap(),
            "put_if_match with current tag should succeed"
        );
        assert!(
            !storage
                .put_if_match("lib/x/1", Bytes::from_static(b"stale"), etag, version)
                .await
                .unwrap(),
            "put_if_match with stale tag should return false"
        );
        assert_eq!(
            storage.get("lib/x/1").await.unwrap().as_deref(),
            Some(&b"one-cas"[..])
        );
        // Restore original payload for the rest of the conformance check.
        storage
            .put("lib/x/1", Bytes::from_static(b"one"), PutMode::Overwrite)
            .await
            .unwrap();
    }
    assert_eq!(
        storage.list("lib/").await.unwrap(),
        vec!["lib/x/1", "lib/x/2", "lib/y/1"]
    );
    assert_eq!(storage.list("lib/x/1").await.unwrap(), vec!["lib/x/1"]);
    assert!(storage.list("nothing/").await.unwrap().is_empty());

    storage.delete("lib/x/1").await.unwrap();
    storage.delete("lib/x/1").await.unwrap();
    assert_eq!(storage.get("lib/x/1").await.unwrap(), None);

    storage
        .delete_many(&[
            "lib/x/2".to_string(),
            "lib/y/1".to_string(),
            "lib/none".to_string(),
        ])
        .await
        .unwrap();
    assert!(storage.list("lib/").await.unwrap().is_empty());
    assert_eq!(storage.list("lib2/").await.unwrap(), vec!["lib2/x/1"]);

    storage
        .put_many(vec![
            (
                "batch/a".into(),
                Bytes::from_static(b"A"),
                PutMode::CreateNew,
            ),
            (
                "batch/b".into(),
                Bytes::from_static(b"B"),
                PutMode::Overwrite,
            ),
        ])
        .await
        .unwrap();
    let got = storage
        .get_many(&["batch/b".into(), "batch/none".into(), "batch/a".into()])
        .await
        .unwrap();
    assert_eq!(got[0].as_deref(), Some(&b"B"[..]));
    assert_eq!(got[1], None);
    assert_eq!(got[2].as_deref(), Some(&b"A"[..]));
    // LMDB values pin a read transaction; release them before writes that may grow the map.
    drop(got);
    let err = storage
        .put_many(vec![
            (
                "batch/c".into(),
                Bytes::from_static(b"C"),
                PutMode::CreateNew,
            ),
            (
                "batch/a".into(),
                Bytes::from_static(b"A2"),
                PutMode::CreateNew,
            ),
        ])
        .await
        .unwrap_err();
    assert!(matches!(err, StorageError::AlreadyExists(_)), "{err:?}");
    assert_eq!(
        storage.get("batch/a").await.unwrap().as_deref(),
        Some(&b"A"[..])
    );
    if storage.prefers_batched_writes() {
        // Transactional backends apply the whole batch or none of it.
        assert_eq!(storage.get("batch/c").await.unwrap(), None);
    }
    storage
        .delete_many(&["batch/a".into(), "batch/b".into(), "batch/c".into()])
        .await
        .unwrap();

    // CreateIdempotent creates like CreateNew, and may be repeated with the same bytes.
    for _ in 0..2 {
        storage
            .put(
                "idem/a",
                Bytes::from_static(b"A"),
                PutMode::CreateIdempotent,
            )
            .await
            .unwrap();
        storage
            .put_many(vec![(
                "idem/b".into(),
                Bytes::from_static(b"B"),
                PutMode::CreateIdempotent,
            )])
            .await
            .unwrap();
    }
    let err = storage
        .put(
            "idem/a",
            Bytes::from_static(b"A2"),
            PutMode::CreateIdempotent,
        )
        .await
        .unwrap_err();
    assert!(matches!(err, StorageError::AlreadyExists(_)), "{err:?}");
    let err = storage
        .put_many(vec![(
            "idem/b".into(),
            Bytes::from_static(b"B2"),
            PutMode::CreateIdempotent,
        )])
        .await
        .unwrap_err();
    assert!(matches!(err, StorageError::AlreadyExists(_)), "{err:?}");
    // CreateNew stays strict: identical bytes are still a conflict.
    let err = storage
        .put("idem/a", Bytes::from_static(b"A"), PutMode::CreateNew)
        .await
        .unwrap_err();
    assert!(matches!(err, StorageError::AlreadyExists(_)), "{err:?}");
    assert_eq!(
        storage.get("idem/a").await.unwrap().as_deref(),
        Some(&b"A"[..])
    );
    assert_eq!(
        storage.get("idem/b").await.unwrap().as_deref(),
        Some(&b"B"[..])
    );
    storage
        .delete_many(&["idem/a".into(), "idem/b".into()])
        .await
        .unwrap();

    let big = Bytes::from(vec![7u8; 3 << 20]);
    storage
        .put("big/obj", big.clone(), PutMode::Overwrite)
        .await
        .unwrap();
    assert_eq!(storage.get("big/obj").await.unwrap(), Some(big.clone()));

    // Byte ranges, in the order asked, including empty and overlapping ones.
    let numbered = Bytes::from(
        (0..(2u32 << 20))
            .map(|i| (i % 251) as u8)
            .collect::<Vec<_>>(),
    );
    storage
        .put("ranges/obj", numbered.clone(), PutMode::Overwrite)
        .await
        .unwrap();
    let ranges = [
        5..9,
        0..1,
        1_500_000..2_000_000,
        7..7,
        3..20,
        0..numbered.len() as u64,
    ];
    let got = storage
        .get_ranges("ranges/obj", &ranges)
        .await
        .unwrap()
        .unwrap();
    for (range, value) in ranges.iter().zip(&got) {
        assert_eq!(
            value,
            &numbered.slice(range.start as usize..range.end as usize)
        );
    }
    drop(got);
    assert_eq!(
        storage
            .get_ranges("ranges/missing", std::slice::from_ref(&(0..1)))
            .await
            .unwrap(),
        None
    );
}

#[tokio::test]
async fn memory_backend() {
    check_backend(qdb_storage::open("mem://").unwrap()).await;
}

#[tokio::test]
async fn remote_object_storage_pool_entries_and_cas() {
    use object_store::memory::InMemory;
    use qdb_storage::ObjectStorage;

    let store =
        Arc::new(ObjectStorage::new(Arc::new(InMemory::new()), "mock-remote").with_remote(true));
    assert!(store.is_remote());
    check_backend(store.clone()).await;

    // Exercise the download BufferPool (>= 64 KiB and <= 16 MiB on a remote store).
    let payload = Bytes::from(
        (0..(256 << 10))
            .map(|i| (i % 251) as u8)
            .collect::<Vec<_>>(),
    );
    store
        .put("pooled/a", payload.clone(), PutMode::Overwrite)
        .await
        .unwrap();
    for _ in 0..4 {
        let got = store.get("pooled/a").await.unwrap().unwrap();
        assert_eq!(got, payload);
        drop(got); // returns buffer to pool
    }
    let payload2 = Bytes::from(vec![0x5Au8; 128 << 10]);
    store
        .put("pooled/b", payload2.clone(), PutMode::Overwrite)
        .await
        .unwrap();
    // Reusing a larger pooled buffer must expose only the exact payload length.
    let got2 = store.get("pooled/b").await.unwrap().unwrap();
    assert_eq!(got2.len(), payload2.len());
    assert_eq!(got2, payload2);
}

#[tokio::test]
async fn file_backend() {
    let dir = tempfile::tempdir().unwrap();
    let uri = format!("file://{}", dir.path().display());
    check_backend(qdb_storage::open(&uri).unwrap()).await;
}

#[cfg(feature = "lmdb")]
#[tokio::test]
async fn lmdb_backend() {
    let dir = tempfile::tempdir().unwrap();
    let uri = format!("lmdb://{}?map_size=1MB", dir.path().display());
    // A 1 MB map forces the automatic resize path for the 3 MB object.
    check_backend(qdb_storage::open(&uri).unwrap()).await;
}

#[cfg(feature = "lmdb")]
#[tokio::test(flavor = "multi_thread")]
async fn lmdb_growth_waits_for_held_values() {
    let dir = tempfile::tempdir().unwrap();
    let uri = format!("lmdb://{}?map_size=1MB", dir.path().display());
    let storage = qdb_storage::open(&uri).unwrap();
    assert!(storage.values_pin_storage());
    storage
        .put("small", Bytes::from(vec![1u8; 1000]), PutMode::CreateNew)
        .await
        .unwrap();
    let held = storage.get("small").await.unwrap().unwrap();
    let writer = {
        let storage = storage.clone();
        tokio::spawn(async move {
            // Needs the map to grow, which must wait until `held` is dropped.
            storage
                .put("big", Bytes::from(vec![2u8; 4 << 20]), PutMode::CreateNew)
                .await
        })
    };
    tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    assert!(
        !writer.is_finished(),
        "growth must wait for the pinned read"
    );
    assert!(held.iter().all(|b| *b == 1));
    drop(held);
    writer.await.unwrap().unwrap();
    assert_eq!(storage.get("big").await.unwrap().unwrap().len(), 4 << 20);
}

#[cfg(feature = "lmdb")]
#[tokio::test]
async fn lmdb_same_path_shares_environment() {
    let dir = tempfile::tempdir().unwrap();
    let uri = format!("lmdb://{}", dir.path().display());
    let a = qdb_storage::open(&uri).unwrap();
    let b = qdb_storage::open(&uri).unwrap();
    a.put("k", Bytes::from_static(b"v"), PutMode::CreateNew)
        .await
        .unwrap();
    assert_eq!(b.get("k").await.unwrap().as_deref(), Some(&b"v"[..]));
}

#[cfg(feature = "lmdb")]
#[tokio::test]
async fn lmdb_streaming_writes_retry_across_map_growth() {
    use qdb_storage::WriteValue;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    let dir = tempfile::tempdir().unwrap();
    let uri = format!("lmdb://{}?map_size=1MB", dir.path().display());
    let storage = qdb_storage::open(&uri).unwrap();
    assert!(storage.supports_streaming_writes());

    // Put a small streamed item first so it executes and increments `calls` before the 3 MiB
    // item triggers `MapFull`, forcing the transaction to abort, grow, and re-invoke `write`.
    let head_payload: Vec<u8> = (0..(16 << 10))
        .map(|i: usize| (i.wrapping_mul(17)) as u8)
        .collect();
    let head_expected = head_payload.clone();
    let big_payload = vec![0xABu8; 3 << 20];
    let big_expected = big_payload.clone();
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_cl = calls.clone();
    storage
        .put_values(vec![
            (
                "head-stream".into(),
                WriteValue::Stream {
                    len: head_payload.len(),
                    write: Arc::new(move |w| {
                        calls_cl.fetch_add(1, Ordering::SeqCst);
                        w.write_all(&head_payload)
                    }),
                },
                PutMode::Overwrite,
            ),
            (
                "streamed".into(),
                WriteValue::Stream {
                    len: big_payload.len(),
                    write: Arc::new(move |w| w.write_all(&big_payload)),
                },
                PutMode::Overwrite,
            ),
            (
                "meta".into(),
                WriteValue::Bytes(Bytes::from_static(b"ok")),
                PutMode::CreateNew,
            ),
        ])
        .await
        .unwrap();
    assert_eq!(
        storage.get("head-stream").await.unwrap().as_deref(),
        Some(&head_expected[..])
    );
    assert_eq!(
        storage.get("streamed").await.unwrap().as_deref(),
        Some(&big_expected[..])
    );
    assert_eq!(
        storage.get("meta").await.unwrap().as_deref(),
        Some(&b"ok"[..])
    );
    assert_eq!(calls.load(Ordering::SeqCst), 2);

    // Streaming writes must also honor CreateNew / CreateIdempotent conflict checks.
    let stream_val = |data: &'static [u8]| WriteValue::Stream {
        len: data.len(),
        write: Arc::new(move |w| w.write_all(data)),
    };
    storage
        .put_values(vec![(
            "unique".into(),
            stream_val(b"v1"),
            PutMode::CreateNew,
        )])
        .await
        .unwrap();
    assert!(matches!(
        storage
            .put_values(vec![(
                "unique".into(),
                stream_val(b"v1"),
                PutMode::CreateNew
            )])
            .await,
        Err(StorageError::AlreadyExists(_))
    ));
    storage
        .put_values(vec![(
            "unique".into(),
            stream_val(b"v1"),
            PutMode::CreateIdempotent,
        )])
        .await
        .unwrap();
    assert!(matches!(
        storage
            .put_values(vec![(
                "unique".into(),
                stream_val(b"v2"),
                PutMode::CreateIdempotent,
            )])
            .await,
        Err(StorageError::AlreadyExists(_))
    ));

    // A streaming writer producing fewer bytes than declared must fail both `to_bytes` and LMDB.
    let short_stream = WriteValue::Stream {
        len: 10,
        write: Arc::new(|w| w.write_all(b"short")),
    };
    assert!(short_stream.to_bytes().is_err());
    assert!(
        storage
            .put_values(vec![("short".into(), short_stream, PutMode::Overwrite)])
            .await
            .is_err()
    );
    assert!(storage.get("short").await.unwrap().is_none());
}

/// Runs against a real S3-compatible endpoint when `QDB_TEST_S3_URI` is set,
/// e.g. `s3://qdb-test/run1?endpoint=http://localhost:9000&allow_http=true&region=us-east-1`.
#[cfg(feature = "s3")]
#[tokio::test]
async fn s3_backend() {
    let Ok(uri) = std::env::var("QDB_TEST_S3_URI") else {
        eprintln!("QDB_TEST_S3_URI not set; skipping");
        return;
    };
    let unique = format!(
        "{}/conformance-{}",
        uri.split('?').next().unwrap(),
        std::process::id()
    );
    let query = uri
        .split_once('?')
        .map(|(_, q)| format!("?{q}"))
        .unwrap_or_default();
    check_backend(qdb_storage::open(&format!("{unique}{query}")).unwrap()).await;
}

/// Reads run inline on async workers; while a map resize waits for a held value, a new read
/// must not block the worker (on a single-threaded runtime that would deadlock).
#[cfg(feature = "lmdb")]
#[tokio::test(flavor = "current_thread")]
async fn lmdb_reads_during_growth_do_not_block_the_runtime() {
    let dir = tempfile::tempdir().unwrap();
    let uri = format!("lmdb://{}?map_size=1MB", dir.path().display());
    let storage = qdb_storage::open(&uri).unwrap();
    storage
        .put("small", Bytes::from(vec![1u8; 1000]), PutMode::CreateNew)
        .await
        .unwrap();
    let held = storage.get("small").await.unwrap().unwrap();
    let writer = {
        let storage = storage.clone();
        tokio::spawn(async move {
            storage
                .put("big", Bytes::from(vec![2u8; 4 << 20]), PutMode::CreateNew)
                .await
        })
    };
    // Let the writer reach the resize, which now waits for `held`.
    tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    let reader = {
        let storage = storage.clone();
        tokio::spawn(async move { storage.get("small").await })
    };
    tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    drop(held);
    let start = std::time::Instant::now();
    // The reader's value is released before awaiting the writer, in case it needs to resize
    // again.
    assert_eq!(reader.await.unwrap().unwrap().unwrap().len(), 1000);
    writer.await.unwrap().unwrap();
    assert!(start.elapsed() < std::time::Duration::from_secs(10));
}

/// Runs against Cloudflare R2 (or an S3-compatible emulator through `endpoint=`) when
/// `QDB_TEST_R2_URI` is set, e.g.
/// `r2://qdb-test/run1?account_id=<id>&access_key_id=..&secret_access_key=..` or
/// `r2://qdb-test/run1?endpoint=http://127.0.0.1:5000&allow_http=true&access_key_id=test&secret_access_key=test`.
#[cfg(feature = "s3")]
#[tokio::test]
async fn r2_backend() {
    let Ok(uri) = std::env::var("QDB_TEST_R2_URI") else {
        eprintln!("QDB_TEST_R2_URI not set; skipping");
        return;
    };
    let (location, query) = uri.split_once('?').unwrap_or((&uri, ""));
    let unique = format!(
        "{}/conformance-{}-{}",
        location.trim_end_matches('/'),
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    );
    let query = if query.is_empty() {
        String::new()
    } else {
        format!("?{query}")
    };
    check_backend(qdb_storage::open(&format!("{unique}{query}")).unwrap()).await;
}
