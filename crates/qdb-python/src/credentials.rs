//! S3 credentials supplied by Python (`qdb.Arctic(uri, credentials=...)`).

use std::fmt;
use std::sync::Arc;
use std::time::{Duration, SystemTime};

use async_trait::async_trait;
use pyo3::prelude::*;
use qdb_core::storage::{BoxError, S3CredentialSource, S3Credentials};

/// What the Python callable returns: access key, secret key, session token, and the expiry
/// in seconds since the Unix epoch. `python/qdb/_credentials.py` adapts what users pass.
type Fetched = (String, String, Option<String>, Option<f64>);

/// A Python callable as an S3 credential source. The storage keeps what it returns and
/// calls it again shortly before the expiry (see `S3CredentialSource`).
struct PythonCredentials {
    fetch: Arc<Py<PyAny>>,
}

pub(crate) fn source(fetch: Py<PyAny>) -> Arc<dyn S3CredentialSource> {
    Arc::new(PythonCredentials {
        fetch: Arc::new(fetch),
    })
}

impl fmt::Debug for PythonCredentials {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("PythonCredentials")
    }
}

#[async_trait]
impl S3CredentialSource for PythonCredentials {
    async fn fetch(&self) -> Result<S3Credentials, BoxError> {
        let fetch = self.fetch.clone();
        // The callable needs the GIL and may block on the network (an STS call), so it runs
        // on the blocking pool, never on an async worker. The GIL is free to take: every
        // Python thread inside the engine has released it (`run` in `lib.rs`).
        let fetched = tokio::task::spawn_blocking(move || {
            Python::attach(|py| {
                fetch
                    .call0(py)
                    .and_then(|value| value.extract::<Fetched>(py))
                    // Formatted here: a Python exception is only readable with the GIL held.
                    .map_err(|e| format!("the credentials callable failed: {e}"))
            })
        })
        .await
        .map_err(|e| format!("the credentials callable did not finish: {e}"))??;
        let (access_key_id, secret_access_key, session_token, expiry) = fetched;
        let expires_at = expiry
            .map(|seconds| {
                Duration::try_from_secs_f64(seconds)
                    .ok()
                    .and_then(|since_epoch| SystemTime::UNIX_EPOCH.checked_add(since_epoch))
                    .ok_or_else(|| format!("invalid credential expiry: {seconds}"))
            })
            .transpose()?;
        Ok(S3Credentials {
            access_key_id,
            secret_access_key,
            session_token,
            expires_at,
        })
    }
}
