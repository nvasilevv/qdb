use std::sync::LazyLock;

use regex::Regex;
use thiserror::Error;

pub type Result<T, E = StorageError> = std::result::Result<T, E>;

#[derive(Debug, Error)]
pub enum StorageError {
    #[error("object already exists: {0}")]
    AlreadyExists(String),

    #[error("invalid storage URI '{uri}': {reason}")]
    InvalidUri { uri: String, reason: String },

    #[error("unsupported storage scheme '{0}' (is the backend feature enabled?)")]
    UnsupportedScheme(String),

    #[error("storage backend error: {0}")]
    Backend(String),
}

impl StorageError {
    /// A backend failure. The message is kept as text, so credentials in it are redacted
    /// here: it ends up in exceptions, logs and bug reports.
    pub(crate) fn backend(err: impl std::fmt::Display) -> Self {
        Self::Backend(redact(&err.to_string()))
    }

    pub(crate) fn invalid_uri(uri: &str, reason: impl Into<String>) -> Self {
        Self::InvalidUri {
            uri: redact(uri),
            reason: reason.into(),
        }
    }
}

const REDACTED: &str = "***";

/// Elements of an S3 error document that repeat request credentials. `ExpiredToken` and
/// `InvalidToken` echo the session token in `<Token-0>`; `SignatureDoesNotMatch` echoes the
/// key id, the signature and the canonical request, whose headers include the session token
/// (also hex-encoded in `CanonicalRequestBytes`).
static SECRET_ELEMENTS: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)(<(?:Token-[0-9]+|AWSAccessKeyId|SignatureProvided|CanonicalRequest|CanonicalRequestBytes)>)[^<]*",
    )
    .expect("valid pattern")
});

/// Credentials in a query string (`X-Amz-Security-Token=`, `X-Amz-Credential=`,
/// `X-Amz-Signature=`, `AWSAccessKeyId=`, `Signature=`), in an `Authorization` header
/// (`Credential=`, `Signature=`) or in a storage URI (`access_key_id=`,
/// `secret_access_key=`, `session_token=`, `access_key=`).
static SECRET_PARAMS: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r#"(?i)((?:Security-Token|Credential|AWSAccessKeyId|Signature|access_key(?:_id)?|session_token)=)[^&\s"'<>,;]+"#,
    )
    .expect("valid pattern")
});

/// AWS access key ids: `AKIA` (long-lived) and `ASIA` (temporary) followed by 16 characters.
static ACCESS_KEY_IDS: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b").expect("valid pattern"));

/// Replace the AWS credentials in an error message with `***`.
pub(crate) fn redact(message: &str) -> String {
    let message = SECRET_ELEMENTS.replace_all(message, format!("${{1}}{REDACTED}"));
    let message = SECRET_PARAMS.replace_all(&message, format!("${{1}}{REDACTED}"));
    ACCESS_KEY_IDS.replace_all(&message, REDACTED).into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOKEN: &str =
        "IQoJb3JpZ2luX2VjEJr//////////wEaCXVzLWVhc3QtMSJHMEUCIQDf+Xk3/9aQ7mB2pZlE0yq8=";

    /// The body S3 sends for an expired session token, as `object_store` reports it.
    fn expired_token_error() -> String {
        format!(
            "Generic S3 error: Error performing PUT https://bucket.s3.us-east-1.amazonaws.com/\
             lib/data/sym/d86f68137a5d475ab67fd9a3da156172 in 1.2s - Server returned non-2xx \
             status code: 400 Bad Request: <?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
             <Error><Code>ExpiredToken</Code><Message>The provided token has expired.</Message>\
             <Token-0>{TOKEN}</Token-0><RequestId>7R2M0KQ1Y0ZJ4E6A</RequestId>\
             <HostId>kB1rZt2Yq0mFJx8n3s=</HostId></Error>"
        )
    }

    #[test]
    fn backend_errors_do_not_carry_the_session_token() {
        let message = StorageError::backend(expired_token_error()).to_string();
        assert!(!message.contains(TOKEN), "{message}");
        assert!(message.contains("<Token-0>***</Token-0>"), "{message}");
        // Everything needed to diagnose the failure is still there.
        for kept in [
            "ExpiredToken",
            "The provided token has expired.",
            "<RequestId>7R2M0KQ1Y0ZJ4E6A</RequestId>",
            "lib/data/sym/d86f68137a5d475ab67fd9a3da156172",
        ] {
            assert!(message.contains(kept), "{kept} missing from {message}");
        }
    }

    #[test]
    fn invalid_uri_errors_do_not_carry_the_keys_in_the_uri() {
        let uri =
            format!("s3://b?access_key_id=KEY&secret_access_key=SECRET&session_token={TOKEN}");
        assert_eq!(
            StorageError::invalid_uri(&uri, "nope").to_string(),
            "invalid storage URI 's3://b?access_key_id=***&secret_access_key=***\
             &session_token=***': nope"
        );
    }

    #[test]
    fn redacts_signature_mismatch_documents() {
        let body = format!(
            "<Error><Code>SignatureDoesNotMatch</Code>\
             <AWSAccessKeyId>ASIAIOSFODNN7EXAMPLE</AWSAccessKeyId>\
             <StringToSign>AWS4-HMAC-SHA256\n20260101T000000Z</StringToSign>\
             <SignatureProvided>5d672d79c15b13162d9279b0855cfba6</SignatureProvided>\
             <CanonicalRequest>PUT\n/key\n\nhost:bucket\nx-amz-security-token:{TOKEN}\n\
             </CanonicalRequest><CanonicalRequestBytes>50 55 54 0a</CanonicalRequestBytes>\
             <RequestId>R1</RequestId></Error>"
        );
        let redacted = redact(&body);
        for secret in [
            TOKEN,
            "ASIAIOSFODNN7EXAMPLE",
            "5d672d79c15b13162d9279b0855cfba6",
            "50 55 54 0a",
        ] {
            assert!(!redacted.contains(secret), "{secret} left in {redacted}");
        }
        assert!(redacted.contains("<Code>SignatureDoesNotMatch</Code>"));
        assert!(redacted.contains("<StringToSign>AWS4-HMAC-SHA256"));
        assert!(redacted.contains("<RequestId>R1</RequestId>"));
    }

    #[test]
    fn redacts_query_parameters_and_headers() {
        let url = format!(
            "GET https://b.s3.amazonaws.com/k?X-Amz-Algorithm=AWS4-HMAC-SHA256\
             &X-Amz-Credential=AKIAIOSFODNN7EXAMPLE%2F20260101%2Fus-east-1%2Fs3%2Faws4_request\
             &X-Amz-Security-Token={TOKEN}&X-Amz-Signature=abcdef0123&X-Amz-Expires=60"
        );
        assert_eq!(
            redact(&url),
            "GET https://b.s3.amazonaws.com/k?X-Amz-Algorithm=AWS4-HMAC-SHA256\
             &X-Amz-Credential=***&X-Amz-Security-Token=***&X-Amz-Signature=***&X-Amz-Expires=60"
        );
        assert_eq!(
            redact("k?AWSAccessKeyId=AKIAIOSFODNN7EXAMPLE&Signature=vjbyPxybd%3D&Expires=1"),
            "k?AWSAccessKeyId=***&Signature=***&Expires=1"
        );
        assert_eq!(
            redact(
                "Authorization: AWS4-HMAC-SHA256 Credential=AKIAIOSFODNN7EXAMPLE/20260101/\
                 us-east-1/s3/aws4_request, SignedHeaders=host, Signature=fe5f80f77d5fa3be"
            ),
            "Authorization: AWS4-HMAC-SHA256 Credential=***, SignedHeaders=host, Signature=***"
        );
    }

    #[test]
    fn redacts_access_key_ids_anywhere() {
        assert_eq!(
            redact("key AKIAIOSFODNN7EXAMPLE and ASIAY34FZKBOKMUTVV7A are unknown"),
            "key *** and *** are unknown"
        );
    }

    #[test]
    fn leaves_ordinary_messages_alone() {
        for message in [
            "Object at location lib/data/sym/0af3 not found: No such file or directory",
            "Generic S3 error: connection refused (signature of the failure: timeout)",
            "<Error><Code>NoSuchBucket</Code><BucketName>b</BucketName></Error>",
            "Object at location lib/data/ASIAPACIFICEQUITYINDEX/0af3 not found",
        ] {
            assert_eq!(redact(message), message);
        }
    }
}
