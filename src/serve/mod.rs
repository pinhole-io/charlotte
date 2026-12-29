//! HTTP crawl service.
//!
//! `GET /health` and `POST /crawl` sit on [`crate::CrawlRuntime`]. The default
//! bind is `127.0.0.1:11236`. A non-loopback bind requires `CHARLOTTE_CRAWL_TOKEN`.

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::Json;
use axum::extract::{Json as JsonBody, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Router, extract::rejection::JsonRejection};
use rustls_pki_types::pem::PemObject;
use rustls_pki_types::{CertificateDer, PrivateKeyDer};
use secrecy::{ExposeSecret, SecretString};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::mpsc;
use tokio_rustls::TlsAcceptor;
use tokio_rustls::server::TlsStream;

use crate::browser::BrowserConfig;
use crate::browser::url_policy::UrlPolicy;
use crate::config::apply_browser_config_from_env;
use crate::crawl::capacity::{
    CrawlCapacityConfig, CrawlExecutor, CrawlRuntime, effective_deadline, is_url_rejection,
};
use crate::error::CharlotteError;

const DEFAULT_BIND: &str = "127.0.0.1:11236";
const MAX_URL_BYTES: usize = 8 * 1024;

struct AppState {
    crawl: Arc<dyn CrawlExecutor>,
    token: Option<SecretString>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct CrawlRequest {
    urls: Vec<String>,
    #[serde(default)]
    client_timeout_s: Option<f64>,
}

/// Build the crawl router. `token` is required on every route when it is set.
pub(crate) fn router(crawl: Arc<dyn CrawlExecutor>, token: Option<SecretString>) -> Router {
    let state = Arc::new(AppState { crawl, token });
    Router::new()
        .route("/health", get(health))
        .route("/crawl", post(crawl_route))
        .with_state(state)
}

/// Start the crawl service and run until shutdown.
pub async fn run() -> Result<(), CharlotteError> {
    let addr = bind_from_env()?;
    let token = token_from_env();
    ensure_public_bind_has_token(addr, &token)?;
    let tls = tls_from_env()?;
    let tls_config = tls.as_ref().map(build_tls_server_config).transpose()?;
    let capacity = CrawlCapacityConfig::server().apply_env()?;
    let mut browser = apply_browser_config_from_env(BrowserConfig::default());
    browser.headless = true;
    browser.url_policy.block_private_ips = true;
    let runtime = Arc::new(CrawlRuntime::start(capacity, browser).await?);
    let crawl: Arc<dyn CrawlExecutor> = runtime.clone();
    let app = router(crawl, token);
    let listener = TcpListener::bind(addr).await.map_err(|error| {
        CharlotteError::msg(format!("crawl service failed to bind {addr}: {error}"))
    })?;
    let shutdown = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    let result = if let Some(server_config) = tls_config {
        let tls_listener = TlsListener::new(listener, TlsAcceptor::from(server_config));
        tracing::info!(%addr, "crawl TLS service listening");
        axum::serve(tls_listener, app)
            .with_graceful_shutdown(shutdown)
            .await
    } else {
        if !addr.ip().is_loopback() {
            tracing::warn!(
                %addr,
                "crawl service listening on non-loopback address without TLS; set CHARLOTTE_TLS_CERT and CHARLOTTE_TLS_KEY"
            );
        }
        tracing::info!(%addr, "crawl service listening");
        axum::serve(listener, app)
            .with_graceful_shutdown(shutdown)
            .await
    };
    let close_result = runtime.close().await;
    if let Err(error) = result {
        return Err(CharlotteError::msg(format!(
            "crawl service stopped: {error}"
        )));
    }
    close_result
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TlsConfig {
    cert_path: PathBuf,
    key_path: PathBuf,
}

pub(crate) fn tls_from_env() -> Result<Option<TlsConfig>, CharlotteError> {
    let cert = std::env::var("CHARLOTTE_TLS_CERT")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    let key = std::env::var("CHARLOTTE_TLS_KEY")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    tls_from_parts(cert, key)
}

pub(crate) fn tls_from_parts(
    cert_path: Option<PathBuf>,
    key_path: Option<PathBuf>,
) -> Result<Option<TlsConfig>, CharlotteError> {
    match (cert_path, key_path) {
        (Some(cert_path), Some(key_path)) => Ok(Some(TlsConfig {
            cert_path,
            key_path,
        })),
        (None, None) => Ok(None),
        _ => Err(CharlotteError::msg(
            "CHARLOTTE_TLS_CERT and CHARLOTTE_TLS_KEY must both be set when TLS is enabled",
        )),
    }
}

pub(crate) fn build_tls_server_config(
    tls: &TlsConfig,
) -> Result<Arc<rustls::ServerConfig>, CharlotteError> {
    let certs: Vec<CertificateDer<'static>> = CertificateDer::pem_file_iter(&tls.cert_path)
        .map_err(|e| {
            CharlotteError::msg(format!(
                "failed to open CHARLOTTE_TLS_CERT {}: {e}",
                tls.cert_path.display()
            ))
        })?
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| {
            CharlotteError::msg(format!(
                "failed to parse CHARLOTTE_TLS_CERT {}: {e}",
                tls.cert_path.display()
            ))
        })?;
    if certs.is_empty() {
        return Err(CharlotteError::msg(format!(
            "no certificates found in {}",
            tls.cert_path.display()
        )));
    }
    let key = PrivateKeyDer::from_pem_file(&tls.key_path).map_err(|e| {
        CharlotteError::msg(format!(
            "failed to load CHARLOTTE_TLS_KEY {}: {e}",
            tls.key_path.display()
        ))
    })?;
    let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
    let mut config = rustls::ServerConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .map_err(|e| CharlotteError::msg(format!("TLS protocol config failed: {e}")))?
        .with_no_client_auth()
        .with_single_cert(certs, key)
        .map_err(|e| CharlotteError::msg(format!("TLS cert/key pair invalid: {e}")))?;
    config.alpn_protocols = vec![b"h2".to_vec(), b"http/1.1".to_vec()];
    Ok(Arc::new(config))
}

const TLS_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);
const TLS_ACCEPT_QUEUE: usize = 64;

struct TlsListener {
    local_addr: SocketAddr,
    rx: mpsc::Receiver<(TlsStream<TcpStream>, SocketAddr)>,
}

impl TlsListener {
    fn new(tcp: TcpListener, acceptor: TlsAcceptor) -> Self {
        let local_addr = tcp
            .local_addr()
            .unwrap_or_else(|_| SocketAddr::from(([0, 0, 0, 0], 0)));
        let (tx, rx) = mpsc::channel(TLS_ACCEPT_QUEUE);
        tokio::spawn(async move {
            loop {
                match tcp.accept().await {
                    Ok((stream, peer_addr)) => {
                        let acceptor = acceptor.clone();
                        let tx = tx.clone();
                        tokio::spawn(async move {
                            match tokio::time::timeout(
                                TLS_HANDSHAKE_TIMEOUT,
                                acceptor.accept(stream),
                            )
                            .await
                            {
                                Ok(Ok(tls_stream)) => {
                                    let _ = tx.send((tls_stream, peer_addr)).await;
                                }
                                Ok(Err(err)) => {
                                    tracing::debug!(%peer_addr, %err, "crawl TLS handshake failed");
                                }
                                Err(_) => {
                                    tracing::debug!(%peer_addr, "crawl TLS handshake timed out");
                                }
                            }
                        });
                    }
                    Err(err) => {
                        tracing::warn!(%err, "crawl TCP accept error");
                        tokio::time::sleep(Duration::from_secs(1)).await;
                    }
                }
            }
        });
        Self { local_addr, rx }
    }
}

impl axum::serve::Listener for TlsListener {
    type Io = TlsStream<TcpStream>;
    type Addr = SocketAddr;

    async fn accept(&mut self) -> (Self::Io, Self::Addr) {
        match self.rx.recv().await {
            Some(conn) => conn,
            None => std::future::pending().await,
        }
    }

    fn local_addr(&self) -> std::io::Result<Self::Addr> {
        Ok(self.local_addr)
    }
}

pub(crate) fn bind_from_env() -> Result<SocketAddr, CharlotteError> {
    let raw = std::env::var("CHARLOTTE_CRAWL_BIND").unwrap_or_else(|_| DEFAULT_BIND.to_string());
    raw.trim()
        .parse()
        .map_err(|_| CharlotteError::msg("CHARLOTTE_CRAWL_BIND is not a socket address"))
}

pub(crate) fn token_from_env() -> Option<SecretString> {
    let Ok(raw) = std::env::var("CHARLOTTE_CRAWL_TOKEN") else {
        return None;
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(SecretString::from(trimmed.to_string()))
    }
}

pub(crate) fn ensure_public_bind_has_token(
    addr: SocketAddr,
    token: &Option<SecretString>,
) -> Result<(), CharlotteError> {
    if addr.ip().is_loopback() || token.is_some() {
        Ok(())
    } else {
        Err(CharlotteError::msg(
            "CHARLOTTE_CRAWL_TOKEN is required when the crawl service is not bound to a loopback address",
        ))
    }
}

async fn health(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if let Some(response) = reject_unauthorized(&state, &headers) {
        return response;
    }
    if state.crawl.ready_browser_count() == 0 {
        return json_status(
            StatusCode::SERVICE_UNAVAILABLE,
            json!({"detail": "browser is not connected"}),
        );
    }
    json_status(
        StatusCode::OK,
        json!({
            "status": "ok",
            "ready_browsers": state.crawl.ready_browser_count(),
            "browser_pool_size": state.crawl.browser_pool_size(),
        }),
    )
}

async fn crawl_route(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Result<JsonBody<CrawlRequest>, JsonRejection>,
) -> Response {
    if let Some(response) = reject_unauthorized(&state, &headers) {
        return response;
    }
    let request = match body {
        Ok(JsonBody(request)) => request,
        Err(_) => return bad_request("request body must be one JSON object"),
    };
    let Some(url) = single_http_url(&request.urls) else {
        return bad_request("expected one http or https URL");
    };
    if let Err(error) = public_url(&url) {
        return bad_request(error);
    }
    if let Some(secs) = request.client_timeout_s
        && (!secs.is_finite() || secs <= 0.0)
    {
        return bad_request("client_timeout_s must be greater than zero");
    }
    let deadline = effective_deadline(
        state.crawl.server_deadline(),
        request.client_timeout_s,
        state.crawl.cancel_margin(),
    );
    let started = Instant::now();
    tracing::info!(
        url = %url,
        deadline_s = deadline.as_secs_f64(),
        "crawl request started"
    );
    match state.crawl.scrape(&url, deadline).await {
        Ok(page) => {
            let elapsed_s = started.elapsed().as_secs_f64();
            tracing::info!(
                url = %page.url,
                elapsed_s,
                success = page.success,
                status_code = page.status_code,
                "crawl request completed"
            );
            json_status(
                StatusCode::OK,
                json!({
                    "results": [{
                        "url": page.url,
                        "markdown": page.markdown,
                        "success": page.success,
                        "status_code": page.status_code,
                        "error_message": page.error_message,
                    }],
                    "server_processing_time_s": elapsed_s,
                }),
            )
        }
        Err(error) => crawl_error_response(&url, started.elapsed(), error),
    }
}

fn crawl_error_response(url: &str, elapsed: Duration, error: CharlotteError) -> Response {
    tracing::warn!(
        url,
        elapsed_s = elapsed.as_secs_f64(),
        %error,
        "crawl request failed"
    );
    match &error {
        CharlotteError::Overloaded {
            reason,
            retry_after,
        } => overload_response(reason.as_str(), *retry_after),
        CharlotteError::DeadlineExceeded { deadline } => json_status(
            StatusCode::GATEWAY_TIMEOUT,
            json!({
                "detail": "crawl exceeded the server deadline",
                "deadline_s": deadline.as_secs_f64(),
            }),
        ),
        _ if is_url_rejection(&error) => bad_request("URL is not allowed"),
        _ => json_status(
            StatusCode::INTERNAL_SERVER_ERROR,
            json!({"detail": "crawl failed"}),
        ),
    }
}

fn overload_response(reason: &str, retry_after: Duration) -> Response {
    let mut response = json_status(
        StatusCode::TOO_MANY_REQUESTS,
        json!({
            "detail": "crawl overloaded",
            "reason": reason,
        }),
    );
    let secs = retry_after.as_secs().max(1).to_string();
    if let Ok(value) = HeaderValue::from_str(&secs) {
        response.headers_mut().insert(header::RETRY_AFTER, value);
    }
    response
}

fn reject_unauthorized(state: &AppState, headers: &HeaderMap) -> Option<Response> {
    let expected = state.token.as_ref()?;
    let presented = headers
        .get(header::AUTHORIZATION)
        .and_then(|value| value.to_str().ok());
    if bearer_matches(expected, presented) {
        None
    } else {
        Some(json_status(
            StatusCode::UNAUTHORIZED,
            json!({"detail": "unauthorized"}),
        ))
    }
}

fn bearer_matches(expected: &SecretString, header: Option<&str>) -> bool {
    let Some(header) = header else {
        return false;
    };
    let Some(presented) = header.strip_prefix("Bearer ") else {
        return false;
    };
    let expected = expected.expose_secret().as_bytes();
    let presented = presented.as_bytes();
    if expected.len() != presented.len() {
        return false;
    }
    let mut diff = 0u8;
    for (left, right) in expected.iter().zip(presented.iter()) {
        diff |= left ^ right;
    }
    diff == 0
}

fn single_http_url(urls: &[String]) -> Option<String> {
    let [url] = urls else {
        return None;
    };
    let url = url.trim();
    if url.is_empty() || url.len() > MAX_URL_BYTES {
        return None;
    }
    Some(url.to_string())
}

fn public_url(url: &str) -> Result<(), &'static str> {
    let policy = UrlPolicy {
        block_private_ips: true,
        ..UrlPolicy::default()
    };
    match policy.check(url) {
        Ok(()) => Ok(()),
        Err(error) => match error.to_string().as_str() {
            "invalid URL" | "URL scheme is not allowed" => Err("expected one http or https URL"),
            _ => Err("URL is not allowed"),
        },
    }
}

fn bad_request(detail: &str) -> Response {
    json_status(StatusCode::BAD_REQUEST, json!({"detail": detail}))
}

fn json_status(status: StatusCode, body: Value) -> Response {
    (status, Json(body)).into_response()
}

#[cfg(test)]
mod tests;
