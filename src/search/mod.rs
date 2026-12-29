//! Web search backends for Charlotte (`web_search` tool).

use std::sync::Arc;
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use superglue::http::HttpClient;
use tokio::sync::{Mutex, Semaphore};
use tokio::time::sleep;

use crate::browser::BrowserHandle;
use crate::error::CharlotteError;

pub const DEFAULT_SEARXNG_URL: &str = "http://127.0.0.1:18088";
const DEFAULT_WEB_SEARCH_COOLDOWN: Duration = Duration::from_secs(20);
/// Wait for one SearXNG HTTP response. Override with `CHARLOTTE_SEARXNG_REQUEST_TIMEOUT_SECS`.
pub const DEFAULT_SEARXNG_REQUEST_TIMEOUT: Duration = Duration::from_secs(120);

/// Seconds to wait for SearXNG. An unset or blank variable uses [`DEFAULT_SEARXNG_REQUEST_TIMEOUT`].
///
/// A value of `0` or a non-integer is an error. The variable is `CHARLOTTE_SEARXNG_REQUEST_TIMEOUT_SECS`.
pub fn searxng_request_timeout_from_env() -> Result<Duration, CharlotteError> {
    searxng_request_timeout_from_value(
        std::env::var("CHARLOTTE_SEARXNG_REQUEST_TIMEOUT_SECS")
            .ok()
            .as_deref(),
    )
}

pub(crate) fn searxng_request_timeout_from_value(
    raw: Option<&str>,
) -> Result<Duration, CharlotteError> {
    let Some(raw) = raw else {
        return Ok(DEFAULT_SEARXNG_REQUEST_TIMEOUT);
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(DEFAULT_SEARXNG_REQUEST_TIMEOUT);
    }
    let secs: u64 = trimmed.parse().map_err(|_| {
        CharlotteError::msg(format!(
            "invalid CHARLOTTE_SEARXNG_REQUEST_TIMEOUT_SECS value: {trimmed} (expected a positive number of seconds)"
        ))
    })?;
    if secs == 0 {
        return Err(CharlotteError::msg(
            "invalid CHARLOTTE_SEARXNG_REQUEST_TIMEOUT_SECS value: 0 (expected a positive number of seconds)",
        ));
    }
    Ok(Duration::from_secs(secs))
}

const SEARXNG_CIRCUIT_OPEN: Duration = Duration::from_secs(300);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SearchBackendKind {
    #[default]
    Searxng,
    Browser,
}

impl SearchBackendKind {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "searxng" | "searx" => Some(Self::Searxng),
            "browser" | "playwright" | "html" => Some(Self::Browser),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Searxng => "searxng",
            Self::Browser => "browser",
        }
    }
}

#[derive(Debug, Default)]
struct ThrottleState {
    last_completed: Option<Instant>,
    circuit_open_until: Option<Instant>,
}

#[derive(Debug)]
struct WebSearchThrottle {
    gate: Semaphore,
    state: Mutex<ThrottleState>,
}

impl WebSearchThrottle {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            gate: Semaphore::new(1),
            state: Mutex::new(ThrottleState::default()),
        })
    }
}

#[derive(Debug, Clone)]
pub struct SearchConfig {
    pub backend: SearchBackendKind,
    pub searxng_base_url: String,
    /// Minimum gap between completed `web_search` calls on the SearXNG path.
    pub web_search_cooldown: Duration,
    /// How long one SearXNG HTTP call may run. The default is 120 seconds.
    pub searxng_request_timeout: Duration,
    throttle: Arc<WebSearchThrottle>,
}

impl SearchConfig {
    #[must_use]
    pub fn new(
        backend: SearchBackendKind,
        searxng_base_url: impl Into<String>,
        web_search_cooldown: Duration,
    ) -> Self {
        Self {
            backend,
            searxng_base_url: searxng_base_url.into(),
            web_search_cooldown,
            searxng_request_timeout: DEFAULT_SEARXNG_REQUEST_TIMEOUT,
            throttle: WebSearchThrottle::new(),
        }
    }

    #[must_use]
    pub fn with_searxng_request_timeout(mut self, timeout: Duration) -> Self {
        self.searxng_request_timeout = timeout;
        self
    }
}

impl Default for SearchConfig {
    fn default() -> Self {
        Self::new(
            SearchBackendKind::Searxng,
            DEFAULT_SEARXNG_URL,
            DEFAULT_WEB_SEARCH_COOLDOWN,
        )
    }
}

/// Dispatch `web_search` to SearXNG JSON API or the browser HTML scraper.
///
/// SearXNG ignores `browser`. The browser backend requires it.
pub async fn web_search(
    http: &HttpClient,
    browser: Option<&BrowserHandle>,
    config: &SearchConfig,
    query: &str,
    max_results: usize,
) -> Result<Value, CharlotteError> {
    match config.backend {
        SearchBackendKind::Searxng => searxng_web_search(http, config, query, max_results).await,
        SearchBackendKind::Browser => {
            let Some(browser) = browser else {
                return Err(CharlotteError::msg(
                    "browser search requires a browser handle",
                ));
            };
            browser.web_search(query, max_results).await
        }
    }
}

#[cfg_attr(not(feature = "papers"), allow(dead_code))]
pub(crate) async fn searxng_search_engines(
    http: &HttpClient,
    config: &SearchConfig,
    query: &str,
    engines: &[&str],
    max_results: usize,
) -> Result<Value, CharlotteError> {
    searxng_query(http, config, query, engines, max_results).await
}

async fn searxng_web_search(
    http: &HttpClient,
    config: &SearchConfig,
    query: &str,
    max_results: usize,
) -> Result<Value, CharlotteError> {
    searxng_query(http, config, query, &[], max_results).await
}

async fn searxng_query(
    http: &HttpClient,
    config: &SearchConfig,
    query: &str,
    engines: &[&str],
    max_results: usize,
) -> Result<Value, CharlotteError> {
    let max_results = max_results.clamp(1, 20);

    let _permit = config
        .throttle
        .gate
        .acquire()
        .await
        .map_err(|_| CharlotteError::msg("web_search throttle closed"))?;

    if let Some(retry_after) = circuit_open_remaining(&config.throttle).await {
        return Ok(json!({
            "ok": false,
            "error": "searxng_circuit_open",
            "backend": "searxng",
            "retry_after_secs": retry_after.as_secs(),
            "message": "SearXNG upstream engines are rate-limited or blocked; wait before retrying web_search.",
            "hint": "Use navigate/page_markdown/list_links on known URLs, or set CHARLOTTE_SEARCH_BACKEND=browser.",
        }));
    }

    await_web_search_cooldown(&config.throttle, config.web_search_cooldown).await;

    let search_url =
        build_searxng_search_url_with_engines(&config.searxng_base_url, query, engines);
    let fetch = tokio::time::timeout(config.searxng_request_timeout, http.get(&search_url)).await;
    let bytes = match fetch {
        Ok(Ok(b)) => b,
        Ok(Err(e)) => {
            mark_web_search_completed(&config.throttle).await;
            return Ok(json!({
                "ok": false,
                "error": "searxng_unreachable",
                "search_url": search_url,
                "message": e.to_string(),
                "hint": "Start SearXNG via `make infra-up` or set CHARLOTTE_SEARCH_BACKEND=browser",
            }));
        }
        Err(_) => {
            mark_web_search_completed(&config.throttle).await;
            return Ok(json!({
                "ok": false,
                "error": "searxng_unreachable",
                "search_url": search_url,
                "message": format!(
                    "SearXNG request timed out after {}ms",
                    config.searxng_request_timeout.as_millis()
                ),
                "hint": "Start SearXNG via `make infra-up` or set CHARLOTTE_SEARCH_BACKEND=browser",
            }));
        }
    };

    let (rows, unresponsive) = parse_searxng_response(&bytes, max_results)?;
    let empty = rows.is_empty();
    let has_unresponsive = !unresponsive.is_empty();
    if should_open_circuit(&rows, &unresponsive) {
        open_circuit(&config.throttle).await;
    }
    mark_web_search_completed(&config.throttle).await;

    let mut out = json!({
        "search_url": search_url,
        "results": rows,
        "backend": "searxng",
    });
    if has_unresponsive {
        out["unresponsive_engines"] = Value::Array(unresponsive);
    }
    if empty && has_unresponsive {
        out["warning"] = json!(
            "No web results; one or more SearXNG upstream engines are suspended or blocked. \
             Prefer browser tools (navigate, page_markdown, list_links) until search recovers."
        );
    }
    Ok(out)
}

async fn circuit_open_remaining(throttle: &WebSearchThrottle) -> Option<Duration> {
    let state = throttle.state.lock().await;
    let until = state.circuit_open_until?;
    let now = Instant::now();
    if now < until {
        Some(until.saturating_duration_since(now))
    } else {
        None
    }
}

async fn await_web_search_cooldown(throttle: &WebSearchThrottle, cooldown: Duration) {
    if cooldown.is_zero() {
        return;
    }
    let wait = {
        let state = throttle.state.lock().await;
        state
            .last_completed
            .map(|last| cooldown.saturating_sub(last.elapsed()))
            .unwrap_or(Duration::ZERO)
    };
    if !wait.is_zero() {
        tracing::info!(
            wait_ms = wait.as_millis(),
            backend = "searxng",
            "web_search cooldown"
        );
        sleep(wait).await;
    }
}

async fn mark_web_search_completed(throttle: &WebSearchThrottle) {
    let mut state = throttle.state.lock().await;
    state.last_completed = Some(Instant::now());
}

async fn open_circuit(throttle: &WebSearchThrottle) {
    let mut state = throttle.state.lock().await;
    state.circuit_open_until = Some(Instant::now() + SEARXNG_CIRCUIT_OPEN);
    tracing::warn!(
        open_secs = SEARXNG_CIRCUIT_OPEN.as_secs(),
        "SearXNG circuit opened after upstream engine suspensions"
    );
}

fn should_open_circuit(rows: &[Value], unresponsive: &[Value]) -> bool {
    rows_empty(rows) && unresponsive.len() >= 3
}

fn rows_empty(rows: &[Value]) -> bool {
    rows.is_empty()
}

fn build_searxng_search_url_with_engines(base: &str, query: &str, engines: &[&str]) -> String {
    let base = base.trim().trim_end_matches('/');
    let encoded = urlencoding::encode(query);
    if engines.is_empty() {
        format!("{base}/search?q={encoded}&format=json")
    } else {
        let joined = engines.join(",");
        let encoded_engines = urlencoding::encode(&joined);
        format!("{base}/search?q={encoded}&format=json&engines={encoded_engines}")
    }
}

fn parse_searxng_response(
    body: &[u8],
    max: usize,
) -> Result<(Vec<Value>, Vec<Value>), CharlotteError> {
    let payload: Value = serde_json::from_slice(body)
        .map_err(|e| CharlotteError::msg(format!("invalid SearXNG JSON: {e}")))?;
    let unresponsive = payload
        .get("unresponsive_engines")
        .and_then(|r| r.as_array())
        .cloned()
        .unwrap_or_default();
    let results = payload
        .get("results")
        .and_then(|r| r.as_array())
        .cloned()
        .unwrap_or_default();
    let rows = results
        .into_iter()
        .filter_map(map_searxng_row)
        .take(max)
        .collect();
    Ok((rows, unresponsive))
}

fn map_searxng_row(row: Value) -> Option<Value> {
    let title = row
        .get("title")
        .and_then(|v| v.as_str())
        .unwrap_or_default()
        .trim();
    let url = row
        .get("url")
        .and_then(|v| v.as_str())
        .unwrap_or_default()
        .trim();
    let snippet = row
        .get("content")
        .and_then(|v| v.as_str())
        .unwrap_or_default()
        .trim();
    if url.is_empty() && title.is_empty() {
        return None;
    }
    let mut mapped = json!({
        "title": title,
        "url": url,
        "snippet": snippet,
    });
    if let Some(engine) = row
        .get("engine")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        mapped["engine"] = json!(engine);
    }
    Some(mapped)
}

#[cfg(test)]
mod tests;
