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

    let big = Bytes::from(vec![7u8; 3 << 20]);
    storage
        .put("big/obj", big.clone(), PutMode::Overwrite)
        .await
        .unwrap();
    assert_eq!(storage.get("big/obj").await.unwrap(), Some(big));
}

#[tokio::test]
async fn memory_backend() {
    check_backend(qdb_storage::open("mem://").unwrap()).await;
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
