use super::*;
use async_trait::async_trait;
use axum::body::Body;
use axum::http::Request;
use http_body_util::BodyExt;
use tower::ServiceExt;

use crate::crawl::capacity::CrawlPage;
use crate::error::OverloadReason;

#[derive(Clone, Copy)]
enum Script {
    Page,
    Overloaded,
    Deadline,
}

struct FakeCrawl {
    ready: usize,
    script: Script,
}

#[async_trait]
impl CrawlExecutor for FakeCrawl {
    fn ready_browser_count(&self) -> usize {
        self.ready
    }

    fn browser_pool_size(&self) -> usize {
        2
    }

    fn server_deadline(&self) -> Duration {
        Duration::from_secs(80)
    }

    fn cancel_margin(&self) -> Duration {
        Duration::from_secs(5)
    }

    async fn scrape(&self, url: &str, _deadline: Duration) -> Result<CrawlPage, CharlotteError> {
        match self.script {
            Script::Page => Ok(CrawlPage {
                url: url.to_string(),
                markdown: Some("# Example".to_string()),
                success: true,
                status_code: Some(200),
                error_message: None,
            }),
            Script::Overloaded => Err(CharlotteError::Overloaded {
                reason: OverloadReason::Admission,
                retry_after: Duration::from_secs(15),
            }),
            Script::Deadline => Err(CharlotteError::DeadlineExceeded {
                deadline: Duration::from_secs(80),
            }),
        }
    }
}

fn app(script: Script, ready: usize) -> Router {
    router(Arc::new(FakeCrawl { ready, script }), None)
}

async fn send(app: Router, request: Request<Body>) -> (StatusCode, Value, HeaderMap) {
    let response = app.oneshot(request).await.expect("router response");
    let status = response.status();
    let headers = response.headers().clone();
    let bytes = response
        .into_body()
        .collect()
        .await
        .expect("body")
        .to_bytes();
    let json = serde_json::from_slice(&bytes).unwrap_or_else(|_| json!({}));
    (status, json, headers)
}

fn post_json(body: &str) -> Request<Body> {
    Request::builder()
        .method("POST")
        .uri("/crawl")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body.to_string()))
        .expect("request")
}

#[test]
fn public_bind_requires_a_token() {
    let public_addr: SocketAddr = "0.0.0.0:11236".parse().expect("address");
    assert!(ensure_public_bind_has_token(public_addr, &None).is_err());
    let loopback: SocketAddr = "127.0.0.1:11236".parse().expect("address");
    assert!(ensure_public_bind_has_token(loopback, &None).is_ok());
}

#[tokio::test]
async fn health_reports_readiness() {
    let (down, _, _) = send(
        app(Script::Page, 0),
        Request::builder()
            .uri("/health")
            .body(Body::empty())
            .expect("request"),
    )
    .await;
    assert_eq!(down, StatusCode::SERVICE_UNAVAILABLE);

    let (up, body, _) = send(
        app(Script::Page, 1),
        Request::builder()
            .uri("/health")
            .body(Body::empty())
            .expect("request"),
    )
    .await;
    assert_eq!(up, StatusCode::OK);
    assert_eq!(body["ready_browsers"], 1);
}

#[tokio::test]
async fn crawl_maps_success_overload_deadline_and_bad_requests() {
    let (ok, body, _) = send(
        app(Script::Page, 1),
        post_json(r#"{"urls":["https://example.com"]}"#),
    )
    .await;
    assert_eq!(ok, StatusCode::OK);
    assert_eq!(body["results"][0]["markdown"], "# Example");
    assert_eq!(body["results"][0]["success"], true);

    let (overloaded, body, headers) = send(
        app(Script::Overloaded, 1),
        post_json(r#"{"urls":["https://example.com"]}"#),
    )
    .await;
    assert_eq!(overloaded, StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(body["reason"], "admission");
    assert_eq!(headers[header::RETRY_AFTER], "15");

    let (deadline, _, _) = send(
        app(Script::Deadline, 1),
        post_json(r#"{"urls":["https://example.com"]}"#),
    )
    .await;
    assert_eq!(deadline, StatusCode::GATEWAY_TIMEOUT);

    let (two_urls, _, _) = send(
        app(Script::Page, 1),
        post_json(r#"{"urls":["https://example.com","https://example.com/b"]}"#),
    )
    .await;
    assert_eq!(two_urls, StatusCode::BAD_REQUEST);

    let (ftp, _, _) = send(
        app(Script::Page, 1),
        post_json(r#"{"urls":["ftp://example.com/file"]}"#),
    )
    .await;
    assert_eq!(ftp, StatusCode::BAD_REQUEST);

    let (private_ip, _, _) = send(
        app(Script::Page, 1),
        post_json(r#"{"urls":["http://127.0.0.1/"]}"#),
    )
    .await;
    assert_eq!(private_ip, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn token_is_required_when_configured() {
    let app = router(
        Arc::new(FakeCrawl {
            ready: 1,
            script: Script::Page,
        }),
        Some(SecretString::from("crawl-token".to_string())),
    );
    let (missing, _, _) = send(
        app.clone(),
        post_json(r#"{"urls":["https://example.com"]}"#),
    )
    .await;
    assert_eq!(missing, StatusCode::UNAUTHORIZED);

    let authed = Request::builder()
        .method("POST")
        .uri("/crawl")
        .header(header::CONTENT_TYPE, "application/json")
        .header(header::AUTHORIZATION, "Bearer crawl-token")
        .body(Body::from(
            r#"{"urls":["https://example.com"]}"#.to_string(),
        ))
        .expect("request");
    let (ok, _, _) = send(app, authed).await;
    assert_eq!(ok, StatusCode::OK);
}

#[test]
fn tls_parts_require_both_cert_and_key() {
    assert_eq!(tls_from_parts(None, None).unwrap(), None);
    assert!(tls_from_parts(Some(PathBuf::from("cert.pem")), None).is_err());
    assert!(tls_from_parts(None, Some(PathBuf::from("key.pem"))).is_err());
    let paired = tls_from_parts(
        Some(PathBuf::from("cert.pem")),
        Some(PathBuf::from("key.pem")),
    )
    .unwrap()
    .unwrap();
    assert_eq!(paired.cert_path, PathBuf::from("cert.pem"));
    assert_eq!(paired.key_path, PathBuf::from("key.pem"));
}

#[test]
fn tls_config_rejects_missing_or_empty_pem() {
    let missing = TlsConfig {
        cert_path: PathBuf::from("/nonexistent-charlotte-cert.pem"),
        key_path: PathBuf::from("/nonexistent-charlotte-key.pem"),
    };
    assert!(build_tls_server_config(&missing).is_err());
}
