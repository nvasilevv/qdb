//! Writes against an object store that applies a request and then loses the response, as S3
//! does now and then under load. The client either retries the request itself (and a retried
//! create finds its own object in place) or reports the transport error. Neither may fail a
//! write that went through, commit it twice, or delete the data of a committed version.

use std::sync::{Arc, Mutex};

use arrow_array::cast::AsArray;
use arrow_array::types::Int64Type;
use arrow_array::{ArrayRef, Int64Array, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use async_trait::async_trait;
use futures::stream::BoxStream;
use object_store::memory::InMemory;
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    PutMultipartOptions, PutOptions, PutPayload, PutResult,
};
use qdb_core::storage::{ObjectStorage, Storage};
use qdb_core::{
    Arctic, Compression, InputTable, Library, LibraryOptions, QdbError, ReadOptions,
    SnapshotOptions,
};

#[derive(Debug, Clone, Copy)]
enum Fault {
    /// The store applies the write and the response is lost. The client retries the
    /// request, as `object_store` does after a 5xx answer, and reports what the retry gets:
    /// for a create that is "already exists" (S3 answers `If-None-Match: *` with 412).
    RetriedAfterLostResponse,
    /// The store applies the write, the response is lost and the client reports the
    /// transport error: `object_store` does not retry a create after a timeout.
    LostResponse,
    /// The request fails before it reaches the store.
    NotSent,
    /// Another writer creates the object just before this write arrives.
    LostRace,
}

/// An in-memory object store. While a fault is set, it strikes every write to a path
/// containing the given fragment.
#[derive(Debug)]
struct Lossy {
    inner: InMemory,
    fault: Mutex<Option<(&'static str, Fault)>>,
}

impl Lossy {
    fn set(&self, fragment: &'static str, fault: Fault) {
        *self.fault.lock().unwrap() = Some((fragment, fault));
    }

    fn clear(&self) {
        *self.fault.lock().unwrap() = None;
    }
}

impl std::fmt::Display for Lossy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Lossy")
    }
}

#[async_trait]
impl ObjectStore for Lossy {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> object_store::Result<PutResult> {
        let fault = self
            .fault
            .lock()
            .unwrap()
            .filter(|(fragment, _)| location.as_ref().contains(fragment))
            .map(|(_, fault)| fault);
        let failure = |message: &str| object_store::Error::Generic {
            store: "Lossy",
            source: message.into(),
        };
        match fault {
            None => self.inner.put_opts(location, payload, opts).await,
            Some(Fault::RetriedAfterLostResponse) => {
                self.inner
                    .put_opts(location, payload.clone(), opts.clone())
                    .await?;
                self.inner.put_opts(location, payload, opts).await
            }
            Some(Fault::LostResponse) => {
                self.inner.put_opts(location, payload, opts).await?;
                Err(failure("operation timed out"))
            }
            Some(Fault::NotSent) => Err(failure("connection refused")),
            Some(Fault::LostRace) => {
                let theirs = PutPayload::from_static(b"another writer's object");
                self.inner
                    .put_opts(location, theirs, PutOptions::default())
                    .await?;
                self.inner.put_opts(location, payload, opts).await
            }
        }
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        opts: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(
        &self,
        location: &Path,
        options: GetOptions,
    ) -> object_store::Result<GetResult> {
        self.inner.get_opts(location, options).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.inner.list(prefix)
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> object_store::Result<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &Path,
        to: &Path,
        options: CopyOptions,
    ) -> object_store::Result<()> {
        self.inner.copy_opts(from, to, options).await
    }
}

struct Fixture {
    store: Arc<Lossy>,
    storage: Arc<dyn Storage>,
    arctic: Arctic,
    lib: Library,
}

fn options() -> LibraryOptions {
    LibraryOptions {
        rows_per_segment: 2,
        columns_per_segment: 127,
        compression: Compression::None,
    }
}

async fn fixture() -> Fixture {
    let store = Arc::new(Lossy {
        inner: InMemory::new(),
        fault: Mutex::new(None),
    });
    let storage: Arc<dyn Storage> = Arc::new(ObjectStorage::new(store.clone(), "lossy://"));
    let arctic = Arctic::with_storage(storage.clone());
    let lib = arctic.create_library("lib", options()).await.unwrap();
    Fixture {
        store,
        storage,
        arctic,
        lib,
    }
}

fn rows(range: std::ops::Range<i64>) -> InputTable {
    let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int64, false)]));
    let a: ArrayRef = Arc::new(Int64Array::from(range.collect::<Vec<_>>()));
    let batch = RecordBatch::try_new(schema.clone(), vec![a]).unwrap();
    InputTable::new(schema, vec![batch])
}

async fn read(lib: &Library) -> Vec<i64> {
    let result = lib.read("sym", ReadOptions::default()).await.unwrap();
    result
        .batches
        .iter()
        .flat_map(|b| b.column(0).as_primitive::<Int64Type>().values().to_vec())
        .collect()
}

async fn versions(lib: &Library) -> Vec<u64> {
    let mut versions: Vec<u64> = lib
        .list_versions(Some("sym"))
        .await
        .unwrap()
        .iter()
        .map(|v| v.version)
        .collect();
    versions.sort();
    versions
}

/// Every data and index object under the library.
async fn objects(storage: &Arc<dyn Storage>) -> Vec<String> {
    let mut keys = storage.list("lib/data/").await.unwrap();
    keys.extend(storage.list("lib/index/").await.unwrap());
    keys
}

const LOST: [Fault; 2] = [Fault::RetriedAfterLostResponse, Fault::LostResponse];

/// Segment and index keys are fresh random names, so a retried write of one is not a
/// conflict (the bug: `object already exists: lib/data/sym/<uuid>` failed the append).
#[tokio::test]
async fn retried_segment_and_index_writes_succeed() {
    for fragment in ["/data/", "/index/"] {
        let f = fixture().await;
        f.store.set(fragment, Fault::RetriedAfterLostResponse);
        f.lib
            .write("sym", rows(0..4), Default::default())
            .await
            .unwrap();
        f.lib
            .append("sym", rows(4..8), Default::default())
            .await
            .unwrap();
        f.store.clear();
        assert_eq!(read(&f.lib).await, (0..8).collect::<Vec<_>>());
    }
}

/// `append` derives from a specific version. Its own version record found in place is a
/// success, not another writer: reporting a conflict would delete the segments of a version
/// that exists.
#[tokio::test]
async fn an_append_survives_a_lost_response_to_its_version_record() {
    for fault in LOST {
        let f = fixture().await;
        f.lib
            .write("sym", rows(0..4), Default::default())
            .await
            .unwrap();
        f.store.set("/versions/", fault);
        let record = f
            .lib
            .append("sym", rows(4..8), Default::default())
            .await
            .unwrap();
        f.store.clear();
        assert_eq!(record.version, 1, "{fault:?}");
        assert_eq!(versions(&f.lib).await, vec![0, 1], "{fault:?}");
        assert_eq!(read(&f.lib).await, (0..8).collect::<Vec<_>>(), "{fault:?}");
    }
}

/// `write` moves to the next version number on a conflict. Its own version record found in
/// place must not send it there: the data would be committed a second time.
#[tokio::test]
async fn a_write_whose_version_record_response_was_lost_commits_once() {
    for fault in LOST {
        let f = fixture().await;
        f.store.set("/versions/", fault);
        let record = f
            .lib
            .write("sym", rows(0..4), Default::default())
            .await
            .unwrap();
        f.store.clear();
        assert_eq!(record.version, 0, "{fault:?}");
        assert_eq!(versions(&f.lib).await, vec![0], "{fault:?}");
        assert_eq!(read(&f.lib).await, (0..4).collect::<Vec<_>>(), "{fault:?}");
    }
}

/// Another writer's version record in place is still a conflict, and the objects uploaded
/// for the losing version are removed.
#[tokio::test]
async fn a_real_conflict_is_still_reported() {
    let f = fixture().await;
    f.lib
        .write("sym", rows(0..4), Default::default())
        .await
        .unwrap();
    let before = objects(&f.storage).await;
    f.store.set("/versions/", Fault::LostRace);
    let err = f
        .lib
        .append("sym", rows(4..8), Default::default())
        .await
        .unwrap_err();
    assert!(
        matches!(err, QdbError::ConcurrentModification(_)),
        "{err:?}"
    );
    assert_eq!(objects(&f.storage).await, before);
}

#[tokio::test]
async fn a_snapshot_survives_a_lost_response() {
    for fault in LOST {
        let f = fixture().await;
        f.lib
            .write("sym", rows(0..4), Default::default())
            .await
            .unwrap();
        f.store.set("/snapshots/", fault);
        f.lib
            .snapshot("snap", SnapshotOptions::default())
            .await
            .unwrap();
        f.store.clear();
        // A second snapshot of that name is a real conflict.
        let err = f
            .lib
            .snapshot("snap", SnapshotOptions::default())
            .await
            .unwrap_err();
        assert!(matches!(err, QdbError::SnapshotExists(_)), "{err:?}");
    }
}

/// A library's configuration is the same bytes for every caller, so creating one that
/// exists is a conflict even when the stored bytes match.
#[tokio::test]
async fn creating_an_existing_library_with_the_same_options_fails() {
    let f = fixture().await;
    let err = f.arctic.create_library("lib", options()).await.unwrap_err();
    assert!(matches!(err, QdbError::LibraryExists(_)), "{err:?}");
}

/// Once the version record is written the version exists, whatever fails afterwards: its
/// segments must stay.
#[tokio::test]
async fn a_failure_after_the_version_record_keeps_the_versions_data() {
    let f = fixture().await;
    f.lib
        .write("sym", rows(0..4), Default::default())
        .await
        .unwrap();
    f.store.set("/symbols/", Fault::NotSent);
    let err = f
        .lib
        .append("sym", rows(4..8), Default::default())
        .await
        .unwrap_err();
    assert!(matches!(err, QdbError::Storage(_)), "{err:?}");
    f.store.clear();
    assert_eq!(versions(&f.lib).await, vec![0, 1]);
    assert_eq!(read(&f.lib).await, (0..8).collect::<Vec<_>>());
}

/// A version record that was never written leaves no version, and the objects uploaded for
/// it are removed.
#[tokio::test]
async fn a_version_record_that_was_never_written_is_cleaned_up() {
    let f = fixture().await;
    f.lib
        .write("sym", rows(0..4), Default::default())
        .await
        .unwrap();
    let before = objects(&f.storage).await;
    f.store.set("/versions/", Fault::NotSent);
    let err = f
        .lib
        .append("sym", rows(4..8), Default::default())
        .await
        .unwrap_err();
    assert!(matches!(err, QdbError::Storage(_)), "{err:?}");
    f.store.clear();
    assert_eq!(objects(&f.storage).await, before);
    assert_eq!(versions(&f.lib).await, vec![0]);
    assert_eq!(read(&f.lib).await, (0..4).collect::<Vec<_>>());
}
