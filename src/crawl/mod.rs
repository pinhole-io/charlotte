//! Crawl orchestration: bounded deep crawl, optional shared caching, and hooks.
//!
//! “Undetected” Chromium patches (as in some Python stacks) are not bundled; use
//! [`crate::browser::AutomationProfile::Stealth`] for best-effort mitigation.

pub mod agentic;
pub mod capacity;
pub(crate) mod loopguard;
pub(crate) mod robots;
pub mod scrape_many;

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use tokio::sync::{Mutex, Notify};
use tokio::task::JoinSet;
use tokio::time::sleep;
use tracing::instrument;

use crate::browser::pool::BrowserPool;
use crate::browser::{BrowserHandle, NavigateOptions, resolve_href};
use crate::crawl::robots::RobotsFetcher;
use crate::error::CharlotteError;
use crate::ingest::chunk::Chunker;
use crate::ingest::markdown::document_html_to_markdown;

mod parallel;

use parallel::{crawl_url_once, enqueue_from_hrefs};
pub use parallel::{deep_crawl_parallel, site_crawl_with_chunks};

/// Limits and timing for a [`deep_crawl`].
#[derive(Clone)]
pub struct CrawlRunConfig {
    /// Maximum link hops from the seed URL (0 = only the seed page).
    pub max_depth: usize,
    /// Stop after this many successfully loaded pages.
    pub max_pages: usize,
    /// Passed through to [`BrowserHandle::list_links`] (filters by current page origin).
    pub same_origin_only: bool,
    /// Pause between processing each queued URL (rate limiting).
    pub delay_between_pages: Duration,
    /// When set with [`Self::page_cache`], skip `goto` if a fresh cached payload exists.
    pub cache_ttl: Option<Duration>,
    /// Shared JSON cache (see [`SharedCrawlCache`]); requires [`Self::cache_ttl`].
    pub page_cache: Option<Arc<SharedCrawlCache>>,
    /// Navigation behavior for every page in the crawl.
    pub navigate: NavigateOptions,
    /// Max anchors collected per page for queue expansion.
    pub link_limit_per_page: usize,
    /// After navigation, fetch full HTML and convert to Markdown ([`htmd`]) for each page JSON `"markdown"` field.
    pub include_page_markdown: bool,
    /// Truncate raw HTML to this many bytes (UTF-8 safe) before conversion.
    pub max_html_bytes: usize,
    /// Truncate Markdown to this many Unicode scalar values after conversion.
    pub max_markdown_chars: usize,
    /// When true (default), strip `#fragments` when deduplicating URLs. Set **false** for SPAs that
    /// encode client routes in the fragment (otherwise every `#/…` route collapses to one page).
    pub strip_url_fragments: bool,
    /// After `goto` succeeds, wait this long before collecting links and HTML (helps JS-heavy docs).
    pub after_navigation_delay: Duration,
    /// When true, fetch `robots.txt` per origin and skip URLs disallowed for `User-agent: *`.
    /// Default false (local research / controlled targets).
    pub respect_robots: bool,
}

impl std::fmt::Debug for CrawlRunConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CrawlRunConfig")
            .field("max_depth", &self.max_depth)
            .field("max_pages", &self.max_pages)
            .field("same_origin_only", &self.same_origin_only)
            .field("delay_between_pages", &self.delay_between_pages)
            .field("cache_ttl", &self.cache_ttl)
            .field("page_cache", &self.page_cache.is_some())
            .field("navigate", &self.navigate)
            .field("link_limit_per_page", &self.link_limit_per_page)
            .field("include_page_markdown", &self.include_page_markdown)
            .field("max_html_bytes", &self.max_html_bytes)
            .field("max_markdown_chars", &self.max_markdown_chars)
            .field("strip_url_fragments", &self.strip_url_fragments)
            .field("after_navigation_delay", &self.after_navigation_delay)
            .field("respect_robots", &self.respect_robots)
            .finish()
    }
}

impl Default for CrawlRunConfig {
    fn default() -> Self {
        Self {
            max_depth: 2,
            max_pages: 25,
            same_origin_only: true,
            delay_between_pages: Duration::ZERO,
            cache_ttl: None,
            page_cache: None,
            navigate: NavigateOptions::default(),
            link_limit_per_page: 80,
            include_page_markdown: false,
            max_html_bytes: 2_000_000,
            max_markdown_chars: 500_000,
            strip_url_fragments: true,
            after_navigation_delay: Duration::ZERO,
            respect_robots: false,
        }
    }
}

type BeforeNavigateHook = Arc<dyn Fn(&str, usize) + Send + Sync>;
type AfterPageHook = Arc<dyn Fn(&str, usize, &Value) + Send + Sync>;

/// Optional synchronous hooks for observability (metrics, tracing, custom filtering).
#[derive(Clone, Default)]
pub struct CrawlHooks {
    pub before_navigate: Option<BeforeNavigateHook>,
    pub after_page: Option<AfterPageHook>,
}

/// Share crawl payloads across [`deep_crawl`] runs or with other tasks (`nav` + `links` JSON).
#[derive(Clone, Default)]
pub struct SharedCrawlCache {
    inner: Arc<Mutex<HashMap<String, (Instant, Value)>>>,
}

impl SharedCrawlCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// Insert a cached page value (typically `{ "nav": …, "links": … }` as produced by a crawl step).
    pub async fn insert(&self, key: String, value: Value) {
        let mut g = self.inner.lock().await;
        g.insert(key, (Instant::now(), value));
    }

    /// Return cached JSON if present and younger than `ttl`.
    pub async fn get_if_fresh(&self, key: &str, ttl: Duration) -> Option<Value> {
        let g = self.inner.lock().await;
        let (t, v) = g.get(key)?;
        if t.elapsed() > ttl {
            return None;
        }
        Some(v.clone())
    }
}

/// Normalize for crawl deduplication. By default strips `#fragment` (see [`normalize_crawl_url_ex`]).
pub fn normalize_crawl_url(url: &str) -> Result<String, CharlotteError> {
    normalize_crawl_url_ex(url, true)
}

/// Normalize for crawl queue keys and visited-set deduplication.
///
/// - `strip_fragment: true` — same as historical behavior: remove `#…` (good for classic sites).
/// - `strip_fragment: false` — keep the fragment so `…/doc#/a` and `…/doc#/b` stay distinct (SPAs).
pub fn normalize_crawl_url_ex(url: &str, strip_fragment: bool) -> Result<String, CharlotteError> {
    let mut u =
        url::Url::parse(url).map_err(|e| CharlotteError::msg(format!("invalid URL: {e}")))?;
    if strip_fragment {
        u.set_fragment(None);
    }
    Ok(u.to_string())
}

/// Breadth-first crawl from `seed_url` using the shared browser tab.
///
/// Returns JSON: `{ "pages": [ { "url", "depth", "nav", "links", "from_cache", "markdown" } ], "stopped_reason" }`.
/// When [`CrawlRunConfig::include_page_markdown`] is true, `"markdown"` is a string (possibly empty); otherwise `null`.
#[instrument(skip_all, fields(seed_url = %seed_url, respect_robots = run.respect_robots))]
pub async fn deep_crawl(
    handle: &BrowserHandle,
    seed_url: &str,
    run: &CrawlRunConfig,
    hooks: &CrawlHooks,
) -> Result<Value, CharlotteError> {
    handle.enforce_url_policy(seed_url).await?;
    let robots = if run.respect_robots {
        Some(Arc::new(RobotsFetcher::new()?))
    } else {
        None
    };
    let seed_norm = normalize_crawl_url_ex(seed_url, run.strip_url_fragments)?;
    let mut queue: VecDeque<(String, usize)> = VecDeque::new();
    queue.push_back((seed_norm.clone(), 0));
    let mut visited: HashSet<String> = HashSet::new();
    let mut pages_out: Vec<Value> = Vec::new();

    let mut stopped_reason = "complete";

    while let Some((url, depth)) = queue.pop_front() {
        if pages_out.len() >= run.max_pages {
            stopped_reason = "max_pages";
            break;
        }
        if !visited.insert(url.clone()) {
            continue;
        }

        let (page, outlink_norms) =
            crawl_url_once(handle, run, hooks, url, depth, robots.as_ref()).await?;
        pages_out.push(page);
        if depth < run.max_depth {
            enqueue_from_hrefs(&mut queue, &visited, &outlink_norms, depth + 1);
        }

        if !run.delay_between_pages.is_zero() {
            sleep(run.delay_between_pages).await;
        }
    }

    Ok(json!({
        "pages": pages_out,
        "stopped_reason": stopped_reason,
        "visited_count": visited.len(),
    }))
}

/// Discover URLs reachable from `seed_url` using bounded same-origin BFS without returning page content.
///
/// Returns `{ "urls": [...], "count", "stopped_reason", "visited_count" }`.
pub async fn site_map(
    handle: &BrowserHandle,
    seed_url: &str,
    mut run: CrawlRunConfig,
    hooks: &CrawlHooks,
) -> Result<Value, CharlotteError> {
    run.include_page_markdown = false;
    let crawled = deep_crawl(handle, seed_url, &run, hooks).await?;
    let urls = map_urls_from_pages(crawled.get("pages"));
    Ok(json!({
        "urls": urls,
        "count": urls.len(),
        "stopped_reason": crawled.get("stopped_reason").cloned().unwrap_or(Value::Null),
        "visited_count": crawled.get("visited_count").cloned().unwrap_or(Value::Null),
    }))
}

fn map_urls_from_pages(pages: Option<&Value>) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for u in pages
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|p| p.get("url").and_then(Value::as_str))
    {
        if seen.insert(u.to_string()) {
            out.push(u.to_string());
        }
    }
    out
}

/// Caps how much chunk data is returned to callers (e.g. LLM tool messages). Similar in spirit to
/// Crawl4AI’s `chunk_token_threshold` for keeping each downstream payload bounded.
///
/// - `max_chunks == 0` — no chunk-count limit.
/// - `max_total_text_chars == 0` — no total character limit.
#[derive(Debug, Clone, Default)]
pub struct SiteCrawlOutputLimits {
    pub max_chunks: usize,
    pub max_total_text_chars: usize,
}

impl SiteCrawlOutputLimits {
    /// Defaults suitable for agent tool calls: avoids multi-hundred-thousand-token tool payloads.
    pub fn agent_tool_default() -> Self {
        Self {
            max_chunks: 120,
            max_total_text_chars: 100_000,
        }
    }
}

/// Apply [`SiteCrawlOutputLimits`] to full chunk rows. May truncate the last included chunk’s `text`
/// to stay within `max_total_text_chars`.
pub fn apply_site_crawl_output_limits(
    mut chunks: Vec<Value>,
    limits: &SiteCrawlOutputLimits,
) -> (Vec<Value>, Value) {
    let chunks_total = chunks.len();
    if limits.max_chunks == 0 && limits.max_total_text_chars == 0 {
        let chars: usize = chunks
            .iter()
            .filter_map(|c| c.get("text").and_then(|t| t.as_str()))
            .map(|s| s.chars().count())
            .sum();
        let stats = json!({
            "chunks_total": chunks_total,
            "chunks_returned": chunks_total,
            "chars_returned": chars,
            "truncated": false,
        });
        return (chunks, stats);
    }

    let mut out: Vec<Value> = Vec::new();
    let mut chars_used = 0usize;
    let mut truncated = false;

    for mut chunk in chunks.drain(..) {
        if limits.max_chunks > 0 && out.len() >= limits.max_chunks {
            truncated = true;
            break;
        }
        let text = chunk
            .get("text")
            .and_then(|t| t.as_str())
            .unwrap_or("")
            .to_string();
        let n = text.chars().count();

        if limits.max_total_text_chars > 0 && chars_used + n > limits.max_total_text_chars {
            let remaining = limits.max_total_text_chars.saturating_sub(chars_used);
            if remaining == 0 {
                truncated = true;
                break;
            }
            let shortened: String = text.chars().take(remaining).collect();
            chars_used += shortened.chars().count();
            if let Some(obj) = chunk.as_object_mut() {
                obj.insert("text".to_string(), json!(shortened));
                obj.insert("text_truncated".to_string(), json!(true));
            }
            out.push(chunk);
            truncated = true;
            break;
        }

        chars_used += n;
        out.push(chunk);

        if limits.max_chunks > 0 && out.len() >= limits.max_chunks {
            truncated = truncated || chunks_total > out.len();
            break;
        }
    }

    if !truncated && chunks_total > out.len() {
        truncated = true;
    }

    let stats = json!({
        "chunks_total": chunks_total,
        "chunks_returned": out.len(),
        "chars_returned": chars_used,
        "truncated": truncated,
    });
    (out, stats)
}

#[cfg(test)]
mod tests;
