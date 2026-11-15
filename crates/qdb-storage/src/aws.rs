//! AWS credential providers that `object_store` does not have.

use std::fmt;
use std::net::IpAddr;
use std::sync::Arc;
use std::time::{Duration, SystemTime};

use async_trait::async_trait;
use object_store::CredentialProvider;
use object_store::aws::{AwsCredential, AwsCredentialProvider};
use object_store::client::{
    ClientOptions, HttpClient, HttpConnector, HttpRequestBody, ReqwestConnector,
};
use serde::Deserialize;

use crate::credentials::{BoxError, S3CredentialSource, S3Credentials};

/// Credentials are renewed this long before they expire: long enough for a slow upload
/// signed just before the renewal to finish, short enough to be inside the window in which
/// every AWS credential source hands out new ones.
const REFRESH_BEFORE_EXPIRY: Duration = Duration::from_secs(300);

/// Wrap `source` as the credential provider of an S3 client.
pub(crate) fn refreshing(source: Arc<dyn S3CredentialSource>) -> AwsCredentialProvider {
    Arc::new(Refreshing {
        source,
        current: tokio::sync::Mutex::new(None),
    })
}

/// Keeps the credentials of an [`S3CredentialSource`] and renews them before they expire.
#[derive(Debug)]
struct Refreshing {
    source: Arc<dyn S3CredentialSource>,
    /// Held across a fetch, so concurrent requests share one.
    current: tokio::sync::Mutex<Option<Current>>,
}

#[derive(Debug)]
struct Current {
    credential: Arc<AwsCredential>,
    expires_at: Option<SystemTime>,
}

impl Current {
    /// Whether the credentials still work `margin` from now. Unknown expiry: never.
    fn outlasts(&self, margin: Duration) -> bool {
        self.expires_at
            .is_some_and(|expiry| expiry > SystemTime::now() + margin)
    }
}

#[async_trait]
impl CredentialProvider for Refreshing {
    type Credential = AwsCredential;

    async fn get_credential(&self) -> object_store::Result<Arc<AwsCredential>> {
        let mut current = self.current.lock().await;
        if let Some(current) = current
            .as_ref()
            .filter(|c| c.outlasts(REFRESH_BEFORE_EXPIRY))
        {
            return Ok(current.credential.clone());
        }
        match self.source.fetch().await {
            Ok(fetched) => {
                let credential = Arc::new(AwsCredential {
                    key_id: fetched.access_key_id,
                    secret_key: fetched.secret_access_key,
                    token: fetched.session_token,
                });
                *current = Some(Current {
                    credential: credential.clone(),
                    expires_at: fetched.expires_at,
                });
                Ok(credential)
            }
            // A failed renewal is not fatal while the old credentials still work; the next
            // request tries again.
            Err(error) => match current.as_ref().filter(|c| c.outlasts(Duration::ZERO)) {
                Some(current) => Ok(current.credential.clone()),
                None => Err(object_store::Error::Generic {
                    store: "S3",
                    source: format!("could not get credentials: {error}").into(),
                }),
            },
        }
    }
}

/// The container credential provider of the AWS SDKs, for the case `object_store` leaves
/// out: `AWS_CONTAINER_CREDENTIALS_FULL_URI` with the authorization token in
/// `AWS_CONTAINER_AUTHORIZATION_TOKEN` itself (AWS CloudShell) or with no token at all.
/// `object_store` handles the token-file form (EKS Pod Identity) and the relative URI (ECS).
///
/// <https://docs.aws.amazon.com/sdkref/latest/guide/feature-container-credentials.html>
pub(crate) struct ContainerCredentials {
    url: String,
    token: Option<String>,
    client: HttpClient,
}

impl fmt::Debug for ContainerCredentials {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ContainerCredentials")
            .field("url", &self.url)
            .field("token", &self.token.as_ref().map(|_| "***"))
            .finish()
    }
}

impl ContainerCredentials {
    /// The provider the environment asks for, or `None` when `object_store`'s own chain
    /// applies: static keys, web identity and the relative URI all come before the full
    /// URI, as in the AWS SDKs.
    pub(crate) fn from_env(env: &dyn Fn(&str) -> Option<String>) -> Result<Option<Self>, String> {
        let earlier_in_chain = env("AWS_ACCESS_KEY_ID").is_some()
            || env("AWS_SECRET_ACCESS_KEY").is_some()
            || (env("AWS_WEB_IDENTITY_TOKEN_FILE").is_some() && env("AWS_ROLE_ARN").is_some())
            || env("AWS_CONTAINER_CREDENTIALS_RELATIVE_URI").is_some();
        let Some(url) = env("AWS_CONTAINER_CREDENTIALS_FULL_URI") else {
            return Ok(None);
        };
        if earlier_in_chain || env("AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE").is_some() {
            return Ok(None);
        }
        check_endpoint(&url)?;
        let options = ClientOptions::new().with_allow_http(true);
        let client = ReqwestConnector::default()
            .connect(&options)
            .map_err(|e| e.to_string())?;
        Ok(Some(Self {
            url,
            token: env("AWS_CONTAINER_AUTHORIZATION_TOKEN"),
            client,
        }))
    }
}

/// The SDKs only send the authorization token over HTTPS, to this machine, or to the ECS
/// and EKS credential agents.
fn check_endpoint(raw: &str) -> Result<(), String> {
    const VAR: &str = "AWS_CONTAINER_CREDENTIALS_FULL_URI";
    let url = url::Url::parse(raw).map_err(|e| format!("{VAR} is not a URL: {e}"))?;
    let agents: [IpAddr; 3] = [
        "169.254.170.2".parse().expect("valid address"),
        "169.254.170.23".parse().expect("valid address"),
        "fd00:ec2::23".parse().expect("valid address"),
    ];
    let trusted = match (url.scheme(), url.host()) {
        ("https", _) => true,
        ("http", Some(url::Host::Domain(name))) => name.eq_ignore_ascii_case("localhost"),
        ("http", Some(url::Host::Ipv4(ip))) => ip.is_loopback() || agents.contains(&IpAddr::V4(ip)),
        ("http", Some(url::Host::Ipv6(ip))) => ip.is_loopback() || agents.contains(&IpAddr::V6(ip)),
        _ => false,
    };
    match trusted {
        true => Ok(()),
        false => Err(format!(
            "{VAR} must use https, or point at this machine or at the ECS or EKS \
             credential agent"
        )),
    }
}

/// The response of a container credential endpoint.
#[derive(Deserialize)]
#[serde(rename_all = "PascalCase")]
struct ContainerResponse {
    access_key_id: String,
    secret_access_key: String,
    token: Option<String>,
    expiration: Option<String>,
}

#[async_trait]
impl S3CredentialSource for ContainerCredentials {
    async fn fetch(&self) -> Result<S3Credentials, BoxError> {
        let mut request = http::Request::get(&self.url);
        if let Some(token) = &self.token {
            request = request.header(http::header::AUTHORIZATION, token);
        }
        let response = self
            .client
            .execute(request.body(HttpRequestBody::empty())?)
            .await?;
        let status = response.status();
        let body = response.into_body().bytes().await?;
        if !status.is_success() {
            return Err(format!("the container credential endpoint answered {status}").into());
        }
        // The body holds the secret key: report where parsing failed, never the text.
        let parsed: ContainerResponse = serde_json::from_slice(&body).map_err(|e| {
            format!(
                "the container credential endpoint sent an unexpected document \
                 (line {}, column {})",
                e.line(),
                e.column()
            )
        })?;
        let expires_at = parsed
            .expiration
            .map(|at| chrono::DateTime::parse_from_rfc3339(&at).map(SystemTime::from))
            .transpose()
            .map_err(|e| format!("the container credentials have an invalid expiry: {e}"))?;
        Ok(S3Credentials {
            access_key_id: parsed.access_key_id,
            secret_access_key: parsed.secret_access_key,
            session_token: parsed.token,
            expires_at,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;
    use crate::http_stub::serve;

    /// Hands out credentials numbered by fetch, valid for `lifetime`; fails from fetch
    /// number `fail_from` on.
    #[derive(Debug)]
    struct Numbered {
        fetches: AtomicUsize,
        lifetime: Option<Duration>,
        fail_from: usize,
        delay: Duration,
    }

    impl Numbered {
        fn new(lifetime: Option<Duration>) -> Arc<Self> {
            Arc::new(Self {
                fetches: AtomicUsize::new(0),
                lifetime,
                fail_from: usize::MAX,
                delay: Duration::ZERO,
            })
        }

        fn fetches(&self) -> usize {
            self.fetches.load(Ordering::SeqCst)
        }
    }

    #[async_trait]
    impl S3CredentialSource for Numbered {
        async fn fetch(&self) -> Result<S3Credentials, BoxError> {
            let n = self.fetches.fetch_add(1, Ordering::SeqCst) + 1;
            tokio::time::sleep(self.delay).await;
            if n >= self.fail_from {
                return Err("the session has ended".into());
            }
            Ok(S3Credentials {
                access_key_id: format!("key{n}"),
                secret_access_key: "secret".into(),
                session_token: Some(format!("token{n}")),
                expires_at: self.lifetime.map(|l| SystemTime::now() + l),
            })
        }
    }

    const MINUTE: Duration = Duration::from_secs(60);

    async fn key_id(provider: &AwsCredentialProvider) -> String {
        provider.get_credential().await.unwrap().key_id.clone()
    }

    #[tokio::test]
    async fn credentials_far_from_expiry_are_reused() {
        let source = Numbered::new(Some(60 * MINUTE));
        let provider = refreshing(source.clone());
        for _ in 0..5 {
            assert_eq!(key_id(&provider).await, "key1");
        }
        assert_eq!(source.fetches(), 1);
    }

    #[tokio::test]
    async fn credentials_close_to_expiry_are_renewed() {
        let source = Numbered::new(Some(4 * MINUTE));
        let provider = refreshing(source.clone());
        assert_eq!(key_id(&provider).await, "key1");
        assert_eq!(key_id(&provider).await, "key2");
        let credential = provider.get_credential().await.unwrap();
        assert_eq!(credential.key_id, "key3");
        assert_eq!(credential.token.as_deref(), Some("token3"));
    }

    #[tokio::test]
    async fn credentials_without_a_known_expiry_are_fetched_for_every_request() {
        let source = Numbered::new(None);
        let provider = refreshing(source.clone());
        assert_eq!(key_id(&provider).await, "key1");
        assert_eq!(key_id(&provider).await, "key2");
    }

    #[tokio::test]
    async fn a_failed_renewal_keeps_credentials_that_still_work() {
        let source = Arc::new(Numbered {
            fail_from: 2,
            ..Arc::into_inner(Numbered::new(Some(2 * MINUTE))).unwrap()
        });
        let provider = refreshing(source.clone());
        assert_eq!(key_id(&provider).await, "key1");
        // Inside the renewal window, and the source is down: the old ones are still good.
        assert_eq!(key_id(&provider).await, "key1");
        assert_eq!(source.fetches(), 2);
    }

    #[tokio::test]
    async fn a_failed_fetch_with_nothing_usable_is_an_error() {
        for lifetime in [None, Some(Duration::ZERO)] {
            let source = Arc::new(Numbered {
                fail_from: 2,
                ..Arc::into_inner(Numbered::new(lifetime)).unwrap()
            });
            let provider = refreshing(source);
            assert_eq!(key_id(&provider).await, "key1");
            let err = provider.get_credential().await.unwrap_err().to_string();
            assert!(err.contains("could not get credentials"), "{err}");
            assert!(err.contains("the session has ended"), "{err}");
        }
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn concurrent_requests_share_one_fetch() {
        let source = Arc::new(Numbered {
            delay: Duration::from_millis(50),
            ..Arc::into_inner(Numbered::new(Some(60 * MINUTE))).unwrap()
        });
        let provider = refreshing(source.clone());
        let requests: Vec<_> = (0..16)
            .map(|_| {
                let provider = provider.clone();
                tokio::spawn(async move { key_id(&provider).await })
            })
            .collect();
        for request in requests {
            assert_eq!(request.await.unwrap(), "key1");
        }
        assert_eq!(source.fetches(), 1);
    }

    fn env_of(vars: &'static [(&'static str, &'static str)]) -> impl Fn(&str) -> Option<String> {
        move |key| {
            vars.iter()
                .find(|(k, _)| *k == key)
                .map(|(_, v)| v.to_string())
        }
    }

    const CLOUDSHELL_URI: (&str, &str) = (
        "AWS_CONTAINER_CREDENTIALS_FULL_URI",
        "http://localhost:1338/latest/meta-data/container/security-credentials",
    );
    const CLOUDSHELL_TOKEN: (&str, &str) =
        ("AWS_CONTAINER_AUTHORIZATION_TOKEN", "cloudshell-token");

    #[test]
    fn cloudshell_environment_selects_the_container_provider() {
        let provider = ContainerCredentials::from_env(&env_of(&[CLOUDSHELL_URI, CLOUDSHELL_TOKEN]))
            .unwrap()
            .unwrap();
        assert_eq!(provider.url, CLOUDSHELL_URI.1);
        assert_eq!(provider.token.as_deref(), Some("cloudshell-token"));
        assert!(!format!("{provider:?}").contains("cloudshell-token"));

        let no_token = ContainerCredentials::from_env(&env_of(&[CLOUDSHELL_URI]))
            .unwrap()
            .unwrap();
        assert_eq!(no_token.token, None);
    }

    #[test]
    fn sources_earlier_in_the_chain_win_over_the_container_provider() {
        let earlier: [&'static [(&str, &str)]; 6] = [
            &[],
            &[CLOUDSHELL_TOKEN],
            &[CLOUDSHELL_URI, ("AWS_ACCESS_KEY_ID", "k")],
            &[
                CLOUDSHELL_URI,
                ("AWS_WEB_IDENTITY_TOKEN_FILE", "/t"),
                ("AWS_ROLE_ARN", "arn"),
            ],
            &[
                CLOUDSHELL_URI,
                ("AWS_CONTAINER_CREDENTIALS_RELATIVE_URI", "/v2/x"),
            ],
            // The token-file form is `object_store`'s own EKS Pod Identity provider.
            &[
                CLOUDSHELL_URI,
                ("AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE", "/t"),
            ],
        ];
        for vars in earlier {
            assert!(
                ContainerCredentials::from_env(&env_of(vars))
                    .unwrap()
                    .is_none(),
                "{vars:?}"
            );
        }
    }

    #[test]
    fn the_token_is_only_sent_to_trusted_endpoints() {
        for trusted in [
            "http://localhost:1338/creds",
            "http://127.0.0.1:1338/creds",
            "http://[::1]:1338/creds",
            "http://169.254.170.2/v2/credentials",
            "http://169.254.170.23/v1/credentials",
            "http://[fd00:ec2::23]/v1/credentials",
            "https://credentials.example.com/",
        ] {
            assert_eq!(check_endpoint(trusted), Ok(()), "{trusted}");
        }
        for untrusted in [
            "http://credentials.example.com/",
            "http://10.0.0.7/creds",
            "http://169.254.169.254/latest",
            "file:///etc/passwd",
            "not a url",
        ] {
            assert!(check_endpoint(untrusted).is_err(), "{untrusted}");
        }
    }

    async fn container(url: String) -> ContainerCredentials {
        let leaked: &'static str = Box::leak(url.into_boxed_str());
        let vars: &'static [(&str, &str)] = Box::leak(Box::new([
            ("AWS_CONTAINER_CREDENTIALS_FULL_URI", leaked),
            CLOUDSHELL_TOKEN,
        ]));
        ContainerCredentials::from_env(&env_of(vars))
            .unwrap()
            .unwrap()
    }

    #[tokio::test]
    async fn container_credentials_are_fetched_with_the_authorization_token() {
        let stub = serve(
            "200 OK",
            r#"{"AccessKeyId":"ASIAEXAMPLE","SecretAccessKey":"s3cr3t","Token":"session",
                "Expiration":"2030-01-02T03:04:05Z","RoleArn":"ignored"}"#,
        )
        .await;
        let provider = container(format!("{}/creds", stub.url)).await;
        let credentials = provider.fetch().await.unwrap();
        assert_eq!(credentials.access_key_id, "ASIAEXAMPLE");
        assert_eq!(credentials.secret_access_key, "s3cr3t");
        assert_eq!(credentials.session_token.as_deref(), Some("session"));
        let expiry = chrono::DateTime::<chrono::Utc>::from(credentials.expires_at.unwrap());
        assert_eq!(expiry.to_rfc3339(), "2030-01-02T03:04:05+00:00");

        let requests = stub.requests();
        assert_eq!(requests.len(), 1);
        let request = requests[0].to_ascii_lowercase();
        assert!(request.starts_with("get /creds http/1.1\r\n"), "{request}");
        assert!(
            request.contains("\r\nauthorization: cloudshell-token\r\n"),
            "{request}"
        );
    }

    #[tokio::test]
    async fn container_endpoint_failures_do_not_repeat_the_response() {
        let refused = serve("403 Forbidden", r#"{"message":"s3cr3t"}"#).await;
        let err = container(refused.url.clone())
            .await
            .fetch()
            .await
            .unwrap_err();
        assert!(err.to_string().contains("403"), "{err}");
        assert!(!err.to_string().contains("s3cr3t"), "{err}");

        let garbled = serve("200 OK", r#"{"AccessKeyId":"k","SecretAccessKey":"s3cr3t""#).await;
        let err = container(garbled.url.clone())
            .await
            .fetch()
            .await
            .unwrap_err();
        assert!(err.to_string().contains("unexpected document"), "{err}");
        assert!(!err.to_string().contains("s3cr3t"), "{err}");
    }
}
