//! Storage URIs.
//!
//! | URI | Backend |
//! |-----|---------|
//! | `mem://` | process-local, per instance |
//! | `lmdb://<path>[?map_size=10GB]` | LMDB environment in a local directory |
//! | `file://<path>` | one file per object in a local directory |
//! | `s3://<bucket>[/<prefix>][?region=..&endpoint=..&allow_http=true]` | Amazon S3 or compatible |
//! | `r2://<bucket>[/<prefix>][?account_id=..&jurisdiction=eu]` | Cloudflare R2 |
//! | `azure://<container>[/<prefix>][?account=..]` | Azure Blob Storage |
//! | `gs://<bucket>[/<prefix>][?service_account=<path>]` | Google Cloud Storage |
//!
//! Cloud URIs also take `read_concurrency=N`.
//!
//! # Credentials
//!
//! Keep credentials out of the URI: it is logged, shown in `repr`s and pasted into bug
//! reports. Cloud backends read the standard environment variables of each provider
//! (`AWS_*`, `AZURE_*`, `GOOGLE_*`). R2 reads `R2_ACCOUNT_ID` (or `CLOUDFLARE_ACCOUNT_ID`),
//! `R2_ACCESS_KEY_ID` / `R2_SECRET_ACCESS_KEY` (falling back to `AWS_ACCESS_KEY_ID` /
//! `AWS_SECRET_ACCESS_KEY`), `R2_JURISDICTION` and `R2_ENDPOINT`. The URI parameters
//! `access_key_id`, `secret_access_key`, `session_token` (S3, R2) and `access_key` (Azure)
//! still work, for existing callers.
//!
//! S3 credentials are looked up in this order; the first source that applies is used:
//!
//! 1. [`OpenOptions::s3_credentials`], through [`open_with`]: a caller-supplied
//!    [`S3CredentialSource`](crate::S3CredentialSource), asked again five minutes before
//!    the credentials it returned expire. Use it for anything the list below lacks: shared
//!    profiles in `~/.aws`, SSO, `credential_process`, assumed roles.
//! 2. Static keys: `access_key_id` / `secret_access_key` / `session_token` in the URI, or
//!    `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` / `AWS_SESSION_TOKEN`. **These are read
//!    once and never renewed**: with a session token, every request fails with
//!    `ExpiredToken` once the token expires, even if the variables are updated.
//! 3. Web identity: `AWS_WEB_IDENTITY_TOKEN_FILE` with `AWS_ROLE_ARN` (renewed).
//! 4. Container credentials (renewed): `AWS_CONTAINER_CREDENTIALS_RELATIVE_URI` (ECS), or
//!    `AWS_CONTAINER_CREDENTIALS_FULL_URI` with `AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE`
//!    (EKS Pod Identity), with `AWS_CONTAINER_AUTHORIZATION_TOKEN` (AWS CloudShell) or
//!    with no token.
//! 5. The EC2 instance metadata service (renewed).
//!
//! `~/.aws/config` and `~/.aws/credentials` are not read.

use std::collections::HashMap;
use std::sync::Arc;

#[cfg(any(feature = "s3", feature = "azure", feature = "gcp"))]
use object_store::ObjectStore;
use object_store::local::LocalFileSystem;

use crate::{MemoryStorage, ObjectStorage, OpenOptions, Result, Storage, StorageError};

/// Open the storage described by `uri`.
pub fn open(uri: &str) -> Result<Arc<dyn Storage>> {
    open_with(uri, OpenOptions::default())
}

/// Open the storage described by `uri`, with what a URI cannot carry (see [`OpenOptions`]).
pub fn open_with(uri: &str, options: OpenOptions) -> Result<Arc<dyn Storage>> {
    open_parsed(&ParsedUri::parse(uri)?, &options)
}

#[derive(Debug, Clone)]
pub struct ParsedUri {
    raw: String,
    scheme: String,
    location: String,
    params: HashMap<String, String>,
}

impl ParsedUri {
    pub fn parse(uri: &str) -> Result<Self> {
        let (scheme, rest) = uri
            .split_once("://")
            .ok_or_else(|| StorageError::invalid_uri(uri, "expected '<scheme>://...'"))?;
        let (location, query) = rest.split_once('?').unwrap_or((rest, ""));
        let mut params = HashMap::new();
        for pair in query.split('&').filter(|p| !p.is_empty()) {
            let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
            let decode = |s: &str| {
                percent_encoding::percent_decode_str(s)
                    .decode_utf8()
                    .map(|c| c.into_owned())
                    .map_err(|e| StorageError::invalid_uri(uri, e.to_string()))
            };
            params.insert(decode(k)?.to_ascii_lowercase(), decode(v)?);
        }
        Ok(Self {
            raw: uri.to_string(),
            scheme: scheme.to_ascii_lowercase(),
            location: location.to_string(),
            params,
        })
    }

    fn param(&self, key: &str) -> Option<&str> {
        self.params.get(key).map(String::as_str)
    }

    #[cfg_attr(
        not(any(feature = "s3", feature = "azure", feature = "gcp")),
        allow(dead_code)
    )]
    fn bool_param(&self, key: &str) -> Result<Option<bool>> {
        self.param(key)
            .map(|v| match v.to_ascii_lowercase().as_str() {
                "1" | "true" | "yes" => Ok(true),
                "0" | "false" | "no" => Ok(false),
                other => Err(StorageError::invalid_uri(
                    &self.raw,
                    format!("'{key}' must be true or false, got '{other}'"),
                )),
            })
            .transpose()
    }

    #[cfg_attr(
        not(any(feature = "s3", feature = "azure", feature = "gcp")),
        allow(dead_code)
    )]
    /// Split `bucket/prefix/parts` into `("bucket", Some("prefix/parts"))`.
    fn bucket_and_prefix(&self) -> Result<(String, Option<String>)> {
        let trimmed = self.location.trim_matches('/');
        let (bucket, prefix) = trimmed.split_once('/').unwrap_or((trimmed, ""));
        if bucket.is_empty() {
            return Err(StorageError::invalid_uri(
                &self.raw,
                "missing bucket/container",
            ));
        }
        let prefix = prefix.trim_matches('/');
        Ok((
            bucket.to_string(),
            (!prefix.is_empty()).then(|| prefix.to_string()),
        ))
    }

    fn local_path(&self) -> Result<std::path::PathBuf> {
        if self.location.is_empty() {
            return Err(StorageError::invalid_uri(&self.raw, "missing path"));
        }
        // `lmdb:///C:/data` on Windows arrives as "/C:/data".
        let loc = self.location.as_str();
        let loc = if cfg!(windows) && loc.starts_with('/') && loc.as_bytes().get(2) == Some(&b':') {
            &loc[1..]
        } else {
            loc
        };
        Ok(std::path::PathBuf::from(loc))
    }
}

pub fn parse_size(raw: &str) -> Option<usize> {
    let s = raw.trim().to_ascii_uppercase();
    let split = s.find(|c: char| !c.is_ascii_digit()).unwrap_or(s.len());
    let (num, unit) = s.split_at(split);
    let num: usize = num.parse().ok()?;
    let mult: usize = match unit.trim().trim_end_matches("IB").trim_end_matches('B') {
        "" => 1,
        "K" => 1 << 10,
        "M" => 1 << 20,
        "G" => 1 << 30,
        "T" => 1 << 40,
        _ => return None,
    };
    num.checked_mul(mult)
}

/// Open an already parsed URI.
pub fn open_uri(uri: &ParsedUri) -> Result<Arc<dyn Storage>> {
    open_parsed(uri, &OpenOptions::default())
}

fn open_parsed(uri: &ParsedUri, options: &OpenOptions) -> Result<Arc<dyn Storage>> {
    if options.s3_credentials.is_some() && uri.scheme != "s3" {
        return Err(StorageError::invalid_uri(
            &uri.raw,
            "a credential source is only supported for s3:// storage",
        ));
    }
    match uri.scheme.as_str() {
        "mem" | "memory" => Ok(Arc::new(MemoryStorage::new())),
        "file" => {
            let path = uri.local_path()?;
            std::fs::create_dir_all(&path).map_err(StorageError::backend)?;
            let store = LocalFileSystem::new_with_prefix(&path)
                .map_err(StorageError::backend)?
                .with_automatic_cleanup(true);
            Ok(Arc::new(ObjectStorage::new(
                Arc::new(store),
                format!("file://{}", path.display()),
            )))
        }
        #[cfg(feature = "lmdb")]
        "lmdb" => {
            let map_size = uri
                .param("map_size")
                .map(|v| {
                    parse_size(v).ok_or_else(|| {
                        StorageError::invalid_uri(&uri.raw, format!("invalid map_size '{v}'"))
                    })
                })
                .transpose()?;
            Ok(Arc::new(crate::LmdbStorage::open(
                uri.local_path()?,
                map_size,
            )?))
        }
        #[cfg(feature = "s3")]
        "s3" => {
            use object_store::aws::AmazonS3Builder;
            let (bucket, prefix) = uri.bucket_and_prefix()?;
            let mut builder = AmazonS3Builder::from_env().with_bucket_name(&bucket);
            if let Some(v) = uri.param("region") {
                builder = builder.with_region(v);
            }
            if let Some(v) = uri.param("endpoint") {
                builder = builder.with_endpoint(v);
            }
            if let Some(v) = uri.param("access_key_id") {
                builder = builder.with_access_key_id(v);
            }
            if let Some(v) = uri.param("secret_access_key") {
                builder = builder.with_secret_access_key(v);
            }
            if let Some(v) = uri.param("session_token") {
                builder = builder.with_token(v);
            }
            if let Some(v) = uri.bool_param("allow_http")? {
                builder = builder.with_allow_http(v);
            }
            if let Some(v) = uri.bool_param("virtual_hosted_style")? {
                builder = builder.with_virtual_hosted_style_request(v);
            }
            let keys_in_uri = ["access_key_id", "secret_access_key", "session_token"]
                .iter()
                .any(|key| uri.param(key).is_some());
            if let Some(source) = &options.s3_credentials {
                if keys_in_uri {
                    return Err(StorageError::invalid_uri(
                        &uri.raw,
                        "credentials are given both in the URI and by a credential source",
                    ));
                }
                builder = builder.with_credentials(crate::aws::refreshing(source.clone()));
            } else if !keys_in_uri {
                let env = |key: &str| std::env::var(key).ok().filter(|v| !v.is_empty());
                let container = crate::aws::ContainerCredentials::from_env(&env)
                    .map_err(StorageError::backend)?;
                if let Some(container) = container {
                    builder = builder.with_credentials(crate::aws::refreshing(Arc::new(container)));
                }
            }
            let store = builder.build().map_err(StorageError::backend)?;
            cloud(store, prefix, format!("s3://{bucket}"), uri)
        }
        #[cfg(feature = "s3")]
        "r2" => {
            let (bucket, prefix) = uri.bucket_and_prefix()?;
            let env = |key: &str| std::env::var(key).ok().filter(|v| !v.is_empty());
            let settings = R2Settings::resolve(uri, &env)?;
            let store = settings
                .builder(&bucket)
                .build()
                .map_err(StorageError::backend)?;
            cloud(store, prefix, format!("r2://{bucket}"), uri)
        }
        #[cfg(feature = "azure")]
        "azure" | "az" => {
            use object_store::azure::MicrosoftAzureBuilder;
            let (container, prefix) = uri.bucket_and_prefix()?;
            let mut builder = MicrosoftAzureBuilder::from_env().with_container_name(&container);
            if let Some(v) = uri.param("account") {
                builder = builder.with_account(v);
            }
            if let Some(v) = uri.param("access_key") {
                builder = builder.with_access_key(v);
            }
            if let Some(v) = uri.bool_param("use_emulator")? {
                builder = builder.with_use_emulator(v);
            }
            let store = builder.build().map_err(StorageError::backend)?;
            cloud(store, prefix, format!("azure://{container}"), uri)
        }
        #[cfg(feature = "gcp")]
        "gs" | "gcs" => {
            use object_store::gcp::GoogleCloudStorageBuilder;
            let (bucket, prefix) = uri.bucket_and_prefix()?;
            let mut builder = GoogleCloudStorageBuilder::from_env().with_bucket_name(&bucket);
            if let Some(v) = uri.param("service_account") {
                builder = builder.with_service_account_path(v);
            }
            let store = builder.build().map_err(StorageError::backend)?;
            cloud(store, prefix, format!("gs://{bucket}"), uri)
        }
        other => Err(StorageError::UnsupportedScheme(other.to_string())),
    }
}

/// The S3-compatible endpoint of a Cloudflare account's R2 storage, optionally in a
/// jurisdiction (`eu`, `fedramp`).
#[cfg(feature = "s3")]
pub(crate) fn r2_endpoint(account_id: &str, jurisdiction: Option<&str>) -> Result<String, String> {
    let account = account_id.trim().to_ascii_lowercase();
    if account.len() != 32 || !account.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!(
            "'{account_id}' is not a Cloudflare account id (32 hexadecimal characters)"
        ));
    }
    match jurisdiction.map(str::to_ascii_lowercase).as_deref() {
        None | Some("") | Some("default") => {
            Ok(format!("https://{account}.r2.cloudflarestorage.com"))
        }
        Some(j @ ("eu" | "fedramp")) => {
            Ok(format!("https://{account}.{j}.r2.cloudflarestorage.com"))
        }
        Some(other) => Err(format!(
            "unknown R2 jurisdiction '{other}' (expected default, eu or fedramp)"
        )),
    }
}

/// Connection settings for Cloudflare R2, from the URI first and the environment second.
#[cfg(feature = "s3")]
#[derive(Debug)]
pub(crate) struct R2Settings {
    pub endpoint: String,
    pub access_key_id: String,
    pub secret_access_key: String,
    pub session_token: Option<String>,
    pub allow_http: bool,
}

#[cfg(feature = "s3")]
impl R2Settings {
    pub(crate) fn resolve(uri: &ParsedUri, env: &dyn Fn(&str) -> Option<String>) -> Result<Self> {
        let invalid = |reason: String| StorageError::invalid_uri(&uri.raw, reason);
        let param = |key: &str| uri.param(key).map(str::to_string);
        let first =
            |key: &str, vars: &[&str]| param(key).or_else(|| vars.iter().find_map(|v| env(v)));
        let endpoint = match first("endpoint", &["R2_ENDPOINT"]) {
            Some(endpoint) => endpoint,
            None => {
                let account = first("account_id", &["R2_ACCOUNT_ID", "CLOUDFLARE_ACCOUNT_ID"])
                    .ok_or_else(|| {
                        invalid(
                            "R2 needs the Cloudflare account id: add ?account_id=... or set \
                             R2_ACCOUNT_ID"
                                .into(),
                        )
                    })?;
                let jurisdiction = first("jurisdiction", &["R2_JURISDICTION"]);
                r2_endpoint(&account, jurisdiction.as_deref()).map_err(invalid)?
            }
        };
        let access_key_id = first("access_key_id", &["R2_ACCESS_KEY_ID", "AWS_ACCESS_KEY_ID"]);
        let secret_access_key = first(
            "secret_access_key",
            &["R2_SECRET_ACCESS_KEY", "AWS_SECRET_ACCESS_KEY"],
        );
        let (Some(access_key_id), Some(secret_access_key)) = (access_key_id, secret_access_key)
        else {
            return Err(invalid(
                "R2 needs an API token's access key: add ?access_key_id=...&secret_access_key=... \
                 or set R2_ACCESS_KEY_ID and R2_SECRET_ACCESS_KEY"
                    .into(),
            ));
        };
        Ok(Self {
            endpoint,
            access_key_id,
            secret_access_key,
            session_token: first("session_token", &["R2_SESSION_TOKEN"]),
            allow_http: uri.bool_param("allow_http")?.unwrap_or(false),
        })
    }

    /// An S3 client configured for R2. Starts from an empty builder on purpose: AWS region or
    /// endpoint settings meant for S3 must not leak into R2.
    pub(crate) fn builder(&self, bucket: &str) -> object_store::aws::AmazonS3Builder {
        let mut builder = object_store::aws::AmazonS3Builder::new()
            .with_bucket_name(bucket)
            .with_region("auto")
            .with_endpoint(&self.endpoint)
            .with_virtual_hosted_style_request(false)
            .with_access_key_id(&self.access_key_id)
            .with_secret_access_key(&self.secret_access_key)
            .with_allow_http(self.allow_http);
        if let Some(token) = &self.session_token {
            builder = builder.with_token(token);
        }
        builder
    }
}

/// Reads kept in flight on remote object stores, where each request costs a network round
/// trip and throughput comes from many requests in flight rather than from each one.
#[cfg(any(feature = "s3", feature = "azure", feature = "gcp"))]
const REMOTE_READ_CONCURRENCY: usize = 64;

#[cfg(any(feature = "s3", feature = "azure", feature = "gcp"))]
fn cloud<S: ObjectStore>(
    store: S,
    prefix: Option<String>,
    base: String,
    uri: &ParsedUri,
) -> Result<Arc<dyn Storage>> {
    let read_concurrency = match uri.param("read_concurrency") {
        None => REMOTE_READ_CONCURRENCY,
        Some(v) => v.parse().ok().filter(|n| *n > 0).ok_or_else(|| {
            StorageError::invalid_uri(
                &uri.raw,
                format!("'read_concurrency' must be a positive integer, got '{v}'"),
            )
        })?,
    };
    let storage = match prefix {
        Some(prefix) => {
            let description = format!("{base}/{prefix}");
            let store = object_store::prefix::PrefixStore::new(store, prefix.as_str());
            ObjectStorage::new(Arc::new(store), description)
        }
        None => ObjectStorage::new(Arc::new(store), base),
    };
    Ok(Arc::new(storage.with_read_concurrency(read_concurrency)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_sizes() {
        assert_eq!(parse_size("1024"), Some(1024));
        assert_eq!(parse_size("10GB"), Some(10 << 30));
        assert_eq!(parse_size("512mib"), Some(512 << 20));
        assert_eq!(parse_size("7x"), None);
    }

    #[test]
    fn parses_uri_parts() {
        let uri =
            ParsedUri::parse("s3://bucket/some/prefix/?region=eu-west-1&allow_http=true").unwrap();
        assert_eq!(uri.scheme, "s3");
        assert_eq!(
            uri.bucket_and_prefix().unwrap(),
            ("bucket".to_string(), Some("some/prefix".to_string()))
        );
        assert_eq!(uri.param("region"), Some("eu-west-1"));
        assert_eq!(uri.bool_param("allow_http").unwrap(), Some(true));
    }

    #[test]
    fn rejects_bad_uris() {
        assert!(ParsedUri::parse("no-scheme").is_err());
        assert!(matches!(
            open("nope://x"),
            Err(StorageError::UnsupportedScheme(_))
        ));
        assert!(open("s3://?region=x").is_err());
    }

    #[cfg(feature = "s3")]
    mod s3_credentials {
        use super::super::*;
        use crate::http_stub::serve;
        use crate::{BoxError, S3CredentialSource, S3Credentials};

        #[derive(Debug)]
        struct Fixed;

        #[async_trait::async_trait]
        impl S3CredentialSource for Fixed {
            async fn fetch(&self) -> Result<S3Credentials, BoxError> {
                Ok(S3Credentials {
                    access_key_id: "KEYFROMSOURCE".into(),
                    secret_access_key: "secret".into(),
                    session_token: Some("token-from-source".into()),
                    expires_at: None,
                })
            }
        }

        fn options() -> OpenOptions {
            OpenOptions {
                s3_credentials: Some(Arc::new(Fixed)),
            }
        }

        #[tokio::test]
        async fn requests_are_signed_with_the_sources_credentials() {
            let stub = serve("404 Not Found", "<Error><Code>NoSuchKey</Code></Error>").await;
            let uri = format!(
                "s3://bucket/prefix?region=us-east-1&endpoint={}&allow_http=true",
                stub.url
            );
            let storage = open_with(&uri, options()).unwrap();
            assert_eq!(storage.get("k").await.unwrap(), None);
            let requests = stub.requests();
            let request = requests[0].to_ascii_lowercase();
            assert!(
                request.starts_with("get /bucket/prefix/k http/1.1\r\n"),
                "{request}"
            );
            assert!(
                request.contains("\r\nx-amz-security-token: token-from-source\r\n"),
                "{request}"
            );
            assert!(request.contains("credential=keyfromsource/"), "{request}");
        }

        #[test]
        fn a_credential_source_is_for_s3_without_keys_in_the_uri() {
            let account = "0123456789abcdef0123456789abcdef";
            for uri in [
                "mem://".to_string(),
                "file:///tmp/qdb-never-created".to_string(),
                format!("r2://b?account_id={account}&access_key_id=a&secret_access_key=s"),
            ] {
                let err = open_with(&uri, options()).unwrap_err().to_string();
                assert!(err.contains("only supported for s3://"), "{err}");
            }
            for keys in ["access_key_id=a&secret_access_key=s", "session_token=t"] {
                let err = open_with(&format!("s3://b?region=r&{keys}"), options())
                    .unwrap_err()
                    .to_string();
                assert!(
                    err.contains("both in the URI and by a credential source"),
                    "{err}"
                );
            }
            assert!(open_with("s3://b?region=r", options()).is_ok());
        }
    }

    #[cfg(feature = "s3")]
    mod r2 {
        use super::super::*;

        const ACCOUNT: &str = "0123456789abcdef0123456789abcdef";

        fn no_env(_: &str) -> Option<String> {
            None
        }

        #[test]
        fn endpoint_for_each_jurisdiction() {
            assert_eq!(
                r2_endpoint(ACCOUNT, None).unwrap(),
                format!("https://{ACCOUNT}.r2.cloudflarestorage.com")
            );
            assert_eq!(
                r2_endpoint(&ACCOUNT.to_uppercase(), Some("eu")).unwrap(),
                format!("https://{ACCOUNT}.eu.r2.cloudflarestorage.com")
            );
            assert_eq!(
                r2_endpoint(ACCOUNT, Some("fedramp")).unwrap(),
                format!("https://{ACCOUNT}.fedramp.r2.cloudflarestorage.com")
            );
            assert_eq!(
                r2_endpoint(ACCOUNT, Some("default")).unwrap(),
                format!("https://{ACCOUNT}.r2.cloudflarestorage.com")
            );
            assert!(r2_endpoint(ACCOUNT, Some("mars")).is_err());
            assert!(r2_endpoint("not-an-account", None).is_err());
            assert!(r2_endpoint(&ACCOUNT[..31], None).is_err());
        }

        #[test]
        fn settings_come_from_the_uri_then_the_environment() {
            let uri = ParsedUri::parse(&format!(
                "r2://bucket/pre?account_id={ACCOUNT}&access_key_id=AK&secret_access_key=SK&jurisdiction=eu"
            ))
            .unwrap();
            let r2 = R2Settings::resolve(&uri, &no_env).unwrap();
            assert_eq!(
                r2.endpoint,
                format!("https://{ACCOUNT}.eu.r2.cloudflarestorage.com")
            );
            assert_eq!(
                (r2.access_key_id.as_str(), r2.secret_access_key.as_str()),
                ("AK", "SK")
            );

            let env = |k: &str| match k {
                "R2_ACCOUNT_ID" => Some(ACCOUNT.to_string()),
                "R2_ACCESS_KEY_ID" => Some("EAK".to_string()),
                "R2_SECRET_ACCESS_KEY" => Some("ESK".to_string()),
                _ => None,
            };
            let r2 = R2Settings::resolve(&ParsedUri::parse("r2://bucket").unwrap(), &env).unwrap();
            assert_eq!(
                r2.endpoint,
                format!("https://{ACCOUNT}.r2.cloudflarestorage.com")
            );
            assert_eq!(r2.access_key_id, "EAK");

            // Cloudflare's own variable name and the AWS credential names also work.
            let env = |k: &str| match k {
                "CLOUDFLARE_ACCOUNT_ID" => Some(ACCOUNT.to_string()),
                "AWS_ACCESS_KEY_ID" => Some("A".to_string()),
                "AWS_SECRET_ACCESS_KEY" => Some("S".to_string()),
                _ => None,
            };
            let r2 = R2Settings::resolve(&ParsedUri::parse("r2://bucket").unwrap(), &env).unwrap();
            assert_eq!(r2.access_key_id, "A");

            // An explicit endpoint (an emulator, a custom domain) needs no account id.
            let uri = ParsedUri::parse(
                "r2://b?endpoint=http://127.0.0.1:9000&allow_http=true&access_key_id=a&secret_access_key=s",
            )
            .unwrap();
            let r2 = R2Settings::resolve(&uri, &no_env).unwrap();
            assert_eq!(r2.endpoint, "http://127.0.0.1:9000");
            assert!(r2.allow_http);
        }

        #[test]
        fn missing_account_or_credentials_are_clear_errors() {
            let err = R2Settings::resolve(
                &ParsedUri::parse("r2://b?access_key_id=a&secret_access_key=s").unwrap(),
                &no_env,
            )
            .unwrap_err();
            assert!(err.to_string().contains("R2_ACCOUNT_ID"), "{err}");
            let err = R2Settings::resolve(
                &ParsedUri::parse(&format!("r2://b?account_id={ACCOUNT}")).unwrap(),
                &no_env,
            )
            .unwrap_err();
            assert!(err.to_string().contains("R2_ACCESS_KEY_ID"), "{err}");
            assert!(open("r2://?account_id=x").is_err());
        }

        #[test]
        fn opens_without_network_access() {
            let storage = open(&format!(
                "r2://bucket/some/prefix?account_id={ACCOUNT}&access_key_id=a&secret_access_key=s"
            ))
            .unwrap();
            assert_eq!(storage.describe(), "r2://bucket/some/prefix");
        }

        #[test]
        fn remote_stores_keep_more_reads_in_flight() {
            let base = format!("r2://b?account_id={ACCOUNT}&access_key_id=a&secret_access_key=s");
            let storage = open(&base).unwrap();
            assert_eq!(storage.read_concurrency(), REMOTE_READ_CONCURRENCY);
            let storage = open(&format!("{base}&read_concurrency=200")).unwrap();
            assert_eq!(storage.read_concurrency(), 200);
            for bad in ["0", "-1", "many"] {
                assert!(open(&format!("{base}&read_concurrency={bad}")).is_err());
            }
            let local = open("mem://").unwrap();
            assert_eq!(local.read_concurrency(), crate::DEFAULT_READ_CONCURRENCY);
        }
    }
}
