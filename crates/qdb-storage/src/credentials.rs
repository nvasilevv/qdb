//! Credentials that are renewed while a storage is open.

use std::fmt;
use std::sync::Arc;
use std::time::SystemTime;

use async_trait::async_trait;

pub type BoxError = Box<dyn std::error::Error + Send + Sync>;

/// One set of S3 credentials, as handed over by an [`S3CredentialSource`].
#[derive(Clone, PartialEq, Eq)]
pub struct S3Credentials {
    pub access_key_id: String,
    pub secret_access_key: String,
    pub session_token: Option<String>,
    /// When the credentials stop working. `None` when the source does not know: it is then
    /// asked again before every request.
    pub expires_at: Option<SystemTime>,
}

impl fmt::Debug for S3Credentials {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("S3Credentials")
            .field("access_key_id", &"***")
            .field("secret_access_key", &"***")
            .field("session_token", &self.session_token.as_ref().map(|_| "***"))
            .field("expires_at", &self.expires_at)
            .finish()
    }
}

/// Supplies S3 credentials on demand, for example from the AWS SDK of the host language.
///
/// The storage keeps what `fetch` returns and calls it again five minutes before those
/// credentials expire, so a long job never signs a request with an expired session token.
/// Concurrent requests wait for one `fetch`; it is never called twice at the same time.
#[async_trait]
pub trait S3CredentialSource: fmt::Debug + Send + Sync + 'static {
    async fn fetch(&self) -> Result<S3Credentials, BoxError>;
}

/// What [`crate::open_with`] needs beyond the URI.
#[derive(Debug, Clone, Default)]
pub struct OpenOptions {
    /// Where an `s3://` storage gets its credentials. It replaces every other source: keys
    /// in the environment are ignored, and keys in the URI are an error.
    pub s3_credentials: Option<Arc<dyn S3CredentialSource>>,
}
