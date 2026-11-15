//! Create-only writes against an object store that applies a request and then loses the
//! response, as S3 does now and then under load.

use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use bytes::Bytes;
use futures::stream::BoxStream;
use object_store::memory::InMemory;
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    PutMultipartOptions, PutOptions, PutPayload, PutResult,
};
use qdb_storage::{ObjectStorage, PutMode, Storage, StorageError};

/// What goes wrong with the next write.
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
}

const TOKEN: &str = "IQoJb3JpZ2luX2VjEJr//////////wEaCXVzLWVhc3QtMSJHMEUCIQDf";

/// An in-memory object store whose next write can be made to fail.
#[derive(Debug)]
struct Lossy {
    inner: InMemory,
    next: Mutex<Option<Fault>>,
}

impl std::fmt::Display for Lossy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Lossy")
    }
}

fn failure(message: String) -> object_store::Error {
    object_store::Error::Generic {
        store: "Lossy",
        source: message.into(),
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
        let fault = self.next.lock().unwrap().take();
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
                Err(failure("operation timed out".into()))
            }
            Some(Fault::NotSent) => Err(failure(format!(
                "Server returned non-2xx status code: 400 Bad Request: <Error>\
                 <Code>ExpiredToken</Code><Token-0>{TOKEN}</Token-0></Error>"
            ))),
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
    storage: ObjectStorage,
}

impl Fixture {
    fn new() -> Self {
        let store = Arc::new(Lossy {
            inner: InMemory::new(),
            next: Mutex::new(None),
        });
        let storage = ObjectStorage::new(store.clone(), "lossy://");
        Self { store, storage }
    }

    /// Write `value` to `k`, with `fault` striking that write.
    async fn put(
        &self,
        value: &'static [u8],
        mode: PutMode,
        fault: Fault,
    ) -> Result<(), StorageError> {
        *self.store.next.lock().unwrap() = Some(fault);
        self.storage.put("k", Bytes::from_static(value), mode).await
    }

    async fn stored(&self) -> Option<Bytes> {
        self.storage.get("k").await.unwrap()
    }
}

#[tokio::test]
async fn an_idempotent_create_survives_its_own_retry() {
    let f = Fixture::new();
    f.put(
        b"mine",
        PutMode::CreateIdempotent,
        Fault::RetriedAfterLostResponse,
    )
    .await
    .unwrap();
    assert_eq!(f.stored().await.as_deref(), Some(&b"mine"[..]));
}

#[tokio::test]
async fn an_idempotent_create_survives_a_lost_response() {
    let f = Fixture::new();
    f.put(b"mine", PutMode::CreateIdempotent, Fault::LostResponse)
        .await
        .unwrap();
    assert_eq!(f.stored().await.as_deref(), Some(&b"mine"[..]));
}

#[tokio::test]
async fn an_idempotent_create_still_loses_to_another_writer() {
    let f = Fixture::new();
    f.storage
        .put("k", Bytes::from_static(b"theirs"), PutMode::CreateNew)
        .await
        .unwrap();
    for fault in [Fault::RetriedAfterLostResponse, Fault::LostResponse] {
        // The fault's own write fails on the existing object, so nothing is applied.
        let err = f
            .put(b"mine", PutMode::CreateIdempotent, fault)
            .await
            .unwrap_err();
        assert!(matches!(err, StorageError::AlreadyExists(_)), "{err:?}");
        assert_eq!(f.stored().await.as_deref(), Some(&b"theirs"[..]));
    }
}

#[tokio::test]
async fn a_strict_create_reports_its_own_retry_as_a_conflict() {
    // CreateNew cannot tell its own earlier attempt from another writer with the same
    // payload (two callers creating the same library), so it must not guess.
    let f = Fixture::new();
    let err = f
        .put(b"mine", PutMode::CreateNew, Fault::RetriedAfterLostResponse)
        .await
        .unwrap_err();
    assert!(matches!(err, StorageError::AlreadyExists(_)), "{err:?}");
    let err = f
        .storage
        .put("k", Bytes::from_static(b"mine"), PutMode::CreateNew)
        .await
        .unwrap_err();
    assert!(matches!(err, StorageError::AlreadyExists(_)), "{err:?}");
}

#[tokio::test]
async fn an_overwrite_survives_its_own_retry() {
    let f = Fixture::new();
    f.put(b"mine", PutMode::Overwrite, Fault::RetriedAfterLostResponse)
        .await
        .unwrap();
    assert_eq!(f.stored().await.as_deref(), Some(&b"mine"[..]));
}

#[tokio::test]
async fn a_write_that_never_happened_fails_without_leaking_credentials() {
    for mode in [
        PutMode::CreateIdempotent,
        PutMode::CreateNew,
        PutMode::Overwrite,
    ] {
        let f = Fixture::new();
        let err = f.put(b"mine", mode, Fault::NotSent).await.unwrap_err();
        assert!(matches!(err, StorageError::Backend(_)), "{err:?}");
        let message = err.to_string();
        assert!(message.contains("ExpiredToken"), "{message}");
        assert!(!message.contains(TOKEN), "{message}");
        assert_eq!(f.stored().await, None);
    }
}
