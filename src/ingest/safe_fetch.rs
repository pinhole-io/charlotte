//! SSRF-safe bounded HTTP fetching with per-hop URL policy checks and DNS pinning.

use std::net::IpAddr;
use std::time::Duration;

use url::Url;

use crate::browser::url_policy::{UrlPolicy, strip_ipv6_brackets};
use crate::error::CharlotteError;

pub(crate) const MAX_URL_BYTES: usize = 8 * 1024;
const MAX_REDIRECTS: usize = 5;
const MAX_CONTENT_TYPE_BYTES: usize = 256;
pub(crate) const REQUEST_TIMEOUT: Duration = Duration::from_secs(15);
pub(crate) const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);

#[derive(Debug, Clone)]
pub(crate) struct SafeFetchResponse {
    pub(crate) status: u16,
    pub(crate) final_url: String,
    pub(crate) content_type: Option<String>,
    pub(crate) body: Vec<u8>,
}

#[derive(Debug)]
pub(crate) struct SafeFetchError {
    pub(crate) message: String,
}

impl SafeFetchError {
    fn policy(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }

    fn redirect_refused(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }

    fn too_large() -> Self {
        Self {
            message: "response too large".to_string(),
        }
    }

    fn request_failed(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl From<SafeFetchError> for CharlotteError {
    fn from(err: SafeFetchError) -> Self {
        CharlotteError::msg(err.message)
    }
}

pub(crate) fn validate_http_url(raw: &str) -> Result<Url, &'static str> {
    if raw.is_empty() || raw.len() > MAX_URL_BYTES || raw.chars().any(char::is_control) {
        return Err("invalid URL");
    }
    let url = Url::parse(raw).map_err(|_| "invalid URL")?;
    if !matches!(url.scheme(), "http" | "https") {
        return Err("URL must use http or https");
    }
    if !url.username().is_empty() || url.password().is_some() {
        return Err("URL credentials are not allowed");
    }
    Ok(url)
}

pub(crate) async fn fetch_bounded(
    raw_url: &str,
    policy: &UrlPolicy,
    user_agent: &str,
    max_body_bytes: usize,
) -> Result<SafeFetchResponse, SafeFetchError> {
    let mut current = validate_http_url(raw_url).map_err(SafeFetchError::policy)?;
    let mut redirects = 0usize;

    let mut resp = loop {
        let pinned = policy
            .resolve_checked(current.as_str())
            .await
            .map_err(|err| SafeFetchError::policy(err.to_string()))?;

        let mut builder = reqwest::Client::builder()
            .connect_timeout(CONNECT_TIMEOUT)
            .timeout(REQUEST_TIMEOUT)
            .user_agent(user_agent)
            .redirect(reqwest::redirect::Policy::none());

        if !pinned.is_empty()
            && let Some(host) = current.host_str()
        {
            let normalized = strip_ipv6_brackets(host);
            if normalized.parse::<IpAddr>().is_err() {
                builder = builder.resolve_to_addrs(normalized, &pinned);
            }
        }

        let client = builder
            .build()
            .map_err(|_| SafeFetchError::request_failed("request failed"))?;

        let response = client
            .get(current.as_str())
            .send()
            .await
            .map_err(|_| SafeFetchError::request_failed("request failed"))?;

        if !response.status().is_redirection() {
            break response;
        }
        if redirects >= MAX_REDIRECTS {
            return Err(SafeFetchError::redirect_refused("redirect limit exceeded"));
        }
        let location = response
            .headers()
            .get(reqwest::header::LOCATION)
            .and_then(|value| value.to_str().ok())
            .ok_or_else(|| SafeFetchError::redirect_refused("redirect refused"))?;
        let next = current
            .join(location)
            .map_err(|_| SafeFetchError::redirect_refused("redirect refused"))?;
        if validate_http_url(next.as_str()).is_err() {
            return Err(SafeFetchError::redirect_refused("redirect refused"));
        }
        if policy.resolve_checked(next.as_str()).await.is_err() {
            return Err(SafeFetchError::redirect_refused("redirect refused"));
        }
        current = next;
        redirects += 1;
    };

    let status = resp.status().as_u16();
    let final_url = resp.url().to_string();
    let content_type = resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .map(|value| value.chars().take(MAX_CONTENT_TYPE_BYTES).collect());

    if resp
        .content_length()
        .is_some_and(|length| length > max_body_bytes as u64)
    {
        return Err(SafeFetchError::too_large());
    }

    let mut body = Vec::new();
    while let Some(chunk) = resp
        .chunk()
        .await
        .map_err(|_| SafeFetchError::request_failed("response read failed"))?
    {
        if body.len().saturating_add(chunk.len()) > max_body_bytes {
            return Err(SafeFetchError::too_large());
        }
        body.extend_from_slice(&chunk);
    }

    Ok(SafeFetchResponse {
        status,
        final_url,
        content_type,
        body,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    #[tokio::test]
    async fn redirect_to_disallowed_or_private_target_is_refused() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/start"))
            .respond_with(
                ResponseTemplate::new(302).insert_header("location", "http://[::1]/secret"),
            )
            .mount(&server)
            .await;

        let policy = UrlPolicy {
            allow_host_suffixes: vec!["127.0.0.1".to_string()],
            block_private_ips: false,
        };
        let err = fetch_bounded(
            &format!("{}/start", server.uri()),
            &policy,
            "charlotte-test",
            1024 * 1024,
        )
        .await
        .expect_err("redirect to non-allowlisted [::1] must fail");
        assert!(err.message.contains("redirect refused"));
    }

    #[tokio::test]
    async fn oversized_response_is_rejected() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/big"))
            .respond_with(ResponseTemplate::new(200).set_body_bytes(vec![b'a'; 2048]))
            .mount(&server)
            .await;

        let err = fetch_bounded(
            &format!("{}/big", server.uri()),
            &UrlPolicy::permissive(),
            "charlotte-test",
            512,
        )
        .await
        .expect_err("response exceeding max_body_bytes must fail");
        assert_eq!(err.message, "response too large");
    }
}
