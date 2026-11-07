//! Storage URIs.
//!
//! | URI | Backend |
//! |-----|---------|
//! | `mem://` | process-local, per instance |
//! | `lmdb://<path>[?map_size=10GB]` | LMDB environment in a local directory |
//! | `file://<path>` | one file per object in a local directory |
//! | `s3://<bucket>[/<prefix>][?region=..&endpoint=..&access_key_id=..&secret_access_key=..&allow_http=true]` | Amazon S3 or compatible |
//! | `azure://<container>[/<prefix>][?account=..&access_key=..]` | Azure Blob Storage |
//! | `gs://<bucket>[/<prefix>][?service_account=<path>]` | Google Cloud Storage |
//!
//! Cloud backends also read the standard environment variables of each provider
//! (`AWS_*`, `AZURE_*`, `GOOGLE_*`), so credentials can stay out of the URI.

use std::collections::HashMap;
use std::sync::Arc;

#[cfg(any(feature = "s3", feature = "azure", feature = "gcp"))]
use object_store::ObjectStore;
use object_store::local::LocalFileSystem;

use crate::{MemoryStorage, ObjectStorage, Result, Storage, StorageError};

/// Open the storage described by `uri`.
pub fn open(uri: &str) -> Result<Arc<dyn Storage>> {
    open_uri(&ParsedUri::parse(uri)?)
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
            let store = builder.build().map_err(StorageError::backend)?;
            Ok(cloud(store, prefix, format!("s3://{bucket}")))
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
            Ok(cloud(store, prefix, format!("azure://{container}")))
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
            Ok(cloud(store, prefix, format!("gs://{bucket}")))
        }
        other => Err(StorageError::UnsupportedScheme(other.to_string())),
    }
}

#[cfg(any(feature = "s3", feature = "azure", feature = "gcp"))]
fn cloud<S: ObjectStore>(store: S, prefix: Option<String>, base: String) -> Arc<dyn Storage> {
    match prefix {
        Some(prefix) => {
            let description = format!("{base}/{prefix}");
            let store = object_store::prefix::PrefixStore::new(store, prefix.as_str());
            Arc::new(ObjectStorage::new(Arc::new(store), description))
        }
        None => Arc::new(ObjectStorage::new(Arc::new(store), base)),
    }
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
}
