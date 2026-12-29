//! Process-local gates for crawl load.
//!
//! Admission fails at once when every slot is busy. A deadline stops the caller
//! from waiting, and the slot stays held until the crawl task ends. Memory and
//! task soft limits refuse new work. Each host has its own concurrency cap.

use std::collections::HashMap;
use std::future::Future;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use serde_json::Value;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};
use url::Url;

use crate::browser::resilient_pool::ResilientBrowserPool;
use crate::browser::url_policy::UrlPolicy;
use crate::browser::{BrowserConfig, NavigateOptions};
use crate::error::{CharlotteError, OverloadReason};

mod admission;

#[cfg(any(test, feature = "serve"))]
pub(crate) use admission::effective_deadline;
#[cfg(feature = "serve")]
pub(crate) use admission::is_url_rejection;
pub(crate) use admission::{
    AdmissionController, CgroupProbe, ResourceProbe, ensure_headroom, run_admitted,
};
use admission::{DomainLimiter, env_u64, env_usize};
#[cfg(test)]
pub(crate) use admission::{ResourceSample, read_cgroup_counter};

/// Default concurrent browser pages in one process.
pub const DEFAULT_MAX_PAGES: usize = 8;
/// Default Chromium processes for an agent tool pool.
pub const AGENT_BROWSER_POOL_SIZE: usize = 1;
/// Default Chromium processes for the crawl service.
pub const SERVER_BROWSER_POOL_SIZE: usize = 2;
/// Default in-flight crawls for one host.
pub const DEFAULT_PER_DOMAIN_MAX_ACTIVE: usize = 2;
/// Default time a caller waits for one crawl.
pub const DEFAULT_CRAWL_DEADLINE: Duration = Duration::from_secs(80);
/// Subtract this from a client timeout before waiting.
pub const DEFAULT_CANCEL_MARGIN: Duration = Duration::from_secs(5);
/// Soft memory limit before new crawls are refused.
pub const DEFAULT_MEMORY_SOFT_LIMIT_BYTES: u64 = 8 * 1024 * 1024 * 1024;
/// Soft cgroup task count before new crawls are refused.
pub const DEFAULT_TASK_SOFT_LIMIT: u64 = 2_500;
/// Suggested delay on an overload response.
pub const DEFAULT_RETRY_AFTER: Duration = Duration::from_secs(15);
const MAX_TRACKED_DOMAINS: usize = 1_024;

/// Limits for [`CrawlRuntime`].
#[derive(Debug, Clone)]
pub struct CrawlCapacityConfig {
    /// Chromium processes in the pool.
    pub browser_pool_size: usize,
    /// Browser pages open at once, across the pool.
    pub max_pages: usize,
    /// Crawls that may hold a slot at once.
    pub admission_max_active: usize,
    /// Crawls that may run at once for one host.
    pub per_domain_max_active: usize,
    /// How long a caller waits.
    pub crawl_deadline: Duration,
    /// Time reserved so a client can observe a timeout.
    pub cancel_margin: Duration,
    /// Refuse new crawls at or above this memory use.
    pub memory_soft_limit: u64,
    /// Refuse new crawls at or above this cgroup task count.
    pub task_soft_limit: u64,
    /// Suggested wait after a refusal.
    pub retry_after: Duration,
}

impl CrawlCapacityConfig {
    /// Agent tool defaults. The pool size is one browser.
    #[must_use]
    pub fn agent() -> Self {
        Self::with_pool_size(AGENT_BROWSER_POOL_SIZE)
    }

    /// Crawl service defaults. The pool size is two browsers.
    #[must_use]
    pub fn server() -> Self {
        Self::with_pool_size(SERVER_BROWSER_POOL_SIZE)
    }

    fn with_pool_size(browser_pool_size: usize) -> Self {
        Self {
            browser_pool_size,
            max_pages: DEFAULT_MAX_PAGES,
            admission_max_active: DEFAULT_MAX_PAGES,
            per_domain_max_active: DEFAULT_PER_DOMAIN_MAX_ACTIVE,
            crawl_deadline: DEFAULT_CRAWL_DEADLINE,
            cancel_margin: DEFAULT_CANCEL_MARGIN,
            memory_soft_limit: DEFAULT_MEMORY_SOFT_LIMIT_BYTES,
            task_soft_limit: DEFAULT_TASK_SOFT_LIMIT,
            retry_after: DEFAULT_RETRY_AFTER,
        }
    }

    /// Replace set limits with `CHARLOTTE_*` environment variables.
    pub fn apply_env(mut self) -> Result<Self, CharlotteError> {
        if let Some(value) = env_usize("CHARLOTTE_BROWSER_POOL_SIZE")? {
            self.browser_pool_size = value;
        }
        let max_pages = env_usize("CHARLOTTE_MAX_PAGES")?;
        if let Some(value) = max_pages {
            self.max_pages = value;
        }
        match env_usize("CHARLOTTE_ADMISSION_MAX_ACTIVE")? {
            Some(value) => self.admission_max_active = value,
            None if max_pages.is_some() => self.admission_max_active = self.max_pages,
            None => {}
        }
        if let Some(value) = env_usize("CHARLOTTE_PER_DOMAIN_MAX_ACTIVE")? {
            self.per_domain_max_active = value;
        }
        if let Some(secs) = env_u64("CHARLOTTE_CRAWL_DEADLINE_SECS")? {
            self.crawl_deadline = Duration::from_secs(secs);
        }
        if let Some(secs) = env_u64("CHARLOTTE_CRAWL_CANCEL_MARGIN_SECS")? {
            self.cancel_margin = Duration::from_secs(secs);
        }
        if let Some(gib) = env_u64("CHARLOTTE_MEMORY_SOFT_LIMIT_GIB")? {
            self.memory_soft_limit = gib.saturating_mul(1024 * 1024 * 1024);
        }
        if let Some(value) = env_u64("CHARLOTTE_TASK_SOFT_LIMIT")? {
            self.task_soft_limit = value;
        }
        self.validate()?;
        Ok(self)
    }

    /// Reject a pool larger than the page cap, or a zero limit.
    pub fn validate(&self) -> Result<(), CharlotteError> {
        if self.browser_pool_size == 0
            || self.max_pages == 0
            || self.admission_max_active == 0
            || self.per_domain_max_active == 0
            || self.task_soft_limit == 0
            || self.memory_soft_limit == 0
        {
            return Err(CharlotteError::msg(
                "crawl capacity limits must be greater than zero",
            ));
        }
        if self.browser_pool_size > self.max_pages {
            return Err(CharlotteError::msg(
                "browser pool size cannot exceed the page limit",
            ));
        }
        if self.crawl_deadline.is_zero() {
            return Err(CharlotteError::msg(
                "crawl deadline must be greater than zero",
            ));
        }
        Ok(())
    }
}

/// One fetched page for the crawl service.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(not(feature = "serve"), allow(dead_code))]
pub(crate) struct CrawlPage {
    /// URL after redirects when the browser reports one.
    pub url: String,
    /// Page body as Markdown.
    pub markdown: Option<String>,
    /// The navigation finished with a usable body.
    pub success: bool,
    /// HTTP status from the navigation, when the browser reported one.
    pub status_code: Option<u16>,
    /// Why the page was not usable.
    pub error_message: Option<String>,
}

#[cfg_attr(not(feature = "serve"), allow(dead_code))]
impl CrawlPage {
    fn from_value(requested_url: &str, value: &Value) -> Self {
        let success = value.get("ok").and_then(Value::as_bool).unwrap_or(false);
        let url = value
            .get("final_url")
            .and_then(Value::as_str)
            .unwrap_or(requested_url)
            .to_string();
        let markdown = value
            .get("markdown")
            .and_then(Value::as_str)
            .map(str::to_string);
        let status_code = value
            .get("status")
            .and_then(Value::as_u64)
            .and_then(|code| u16::try_from(code).ok());
        let error_message = if success {
            None
        } else {
            Some(
                value
                    .get("message")
                    .or_else(|| value.get("error"))
                    .and_then(Value::as_str)
                    .unwrap_or("scrape failed")
                    .to_string(),
            )
        };
        Self {
            url,
            markdown,
            success,
            status_code,
            error_message,
        }
    }
}

/// Options for one browser scrape through [`CrawlRuntime`].
#[derive(Debug, Clone)]
pub(crate) struct CrawlScrapeOptions {
    /// Optional section focus passed to Markdown conversion.
    pub focus: Option<String>,
    /// HTML byte budget before conversion.
    pub max_html_bytes: usize,
    /// Markdown character budget.
    pub max_markdown_chars: usize,
    /// Navigation timeouts.
    pub navigate: NavigateOptions,
}

impl CrawlScrapeOptions {
    /// Scrape options taken from a browser config.
    #[must_use]
    #[cfg_attr(not(feature = "serve"), allow(dead_code))]
    pub fn from_browser(config: &BrowserConfig) -> Self {
        Self {
            focus: None,
            max_html_bytes: config.max_html_bytes,
            max_markdown_chars: config.max_markdown_chars,
            navigate: NavigateOptions::for_scrape(),
        }
    }
}

/// What a caller uses to run one admitted crawl.
#[async_trait]
#[cfg_attr(not(feature = "serve"), allow(dead_code))]
pub(crate) trait CrawlExecutor: Send + Sync {
    /// Browsers that can accept a page.
    fn ready_browser_count(&self) -> usize;
    /// Configured Chromium process count.
    fn browser_pool_size(&self) -> usize;
    /// Caller wait limit before a client timeout is applied.
    fn server_deadline(&self) -> Duration;
    /// Reserved time subtracted from a client timeout.
    fn cancel_margin(&self) -> Duration;
    /// Fetch one URL and return Markdown.
    async fn scrape(&self, url: &str, deadline: Duration) -> Result<CrawlPage, CharlotteError>;
}

/// Admission, resource limits, a per-host cap, and a restartable browser pool.
pub struct CrawlRuntime {
    config: CrawlCapacityConfig,
    admission: AdmissionController,
    domains: DomainLimiter,
    probe: Arc<dyn ResourceProbe>,
    policy: UrlPolicy,
    pool: ResilientBrowserPool,
    #[cfg_attr(not(feature = "serve"), allow(dead_code))]
    browser: BrowserConfig,
}

impl CrawlRuntime {
    /// Launch the browser pool and the load gates.
    pub async fn start(
        config: CrawlCapacityConfig,
        browser: BrowserConfig,
    ) -> Result<Self, CharlotteError> {
        config.validate()?;
        let pool = ResilientBrowserPool::start(
            config.browser_pool_size,
            config.max_pages,
            browser.clone(),
        )
        .await?;
        Ok(Self::from_parts(
            config,
            browser,
            Arc::new(CgroupProbe),
            pool,
        ))
    }

    fn from_parts(
        config: CrawlCapacityConfig,
        browser: BrowserConfig,
        probe: Arc<dyn ResourceProbe>,
        pool: ResilientBrowserPool,
    ) -> Self {
        let admission = AdmissionController::new(config.admission_max_active, config.retry_after);
        let domains = DomainLimiter::new(config.per_domain_max_active);
        Self {
            policy: browser.url_policy.clone(),
            config,
            admission,
            domains,
            probe,
            pool,
            browser,
        }
    }

    /// Scrape one URL. The returned JSON matches `scrape_many` rows.
    pub(crate) async fn scrape_value(
        &self,
        url: &str,
        deadline: Duration,
        options: CrawlScrapeOptions,
    ) -> Result<Value, CharlotteError> {
        ensure_headroom(self.probe.as_ref(), &self.config)?;
        let policy = self.policy.clone();
        let domains = self.domains.clone();
        let pool = self.pool.clone();
        let url = url.to_string();
        run_admitted(&self.admission, deadline, async move {
            tracing::info!(url = %url, "crawl admitted");
            policy.check_resolved(&url).await?;
            tracing::info!(url = %url, "crawl waiting for a domain slot");
            let _domain = domains.acquire(&url).await?;
            tracing::info!(url = %url, "crawl starting browser scrape");
            let scraped = pool
                .scrape(
                    &url,
                    options.navigate,
                    options.focus.as_deref(),
                    options.max_html_bytes,
                    options.max_markdown_chars,
                )
                .await;
            match &scraped {
                Ok(_) => tracing::info!(url = %url, "browser scrape finished"),
                Err(error) => tracing::warn!(url = %url, %error, "browser scrape failed"),
            }
            scraped
        })
        .await
    }

    /// Close every Chromium process and the Playwright driver.
    pub async fn close(&self) -> Result<(), CharlotteError> {
        self.pool.close().await
    }

    /// Caller wait configured for this runtime.
    #[must_use]
    pub(crate) fn deadline(&self) -> Duration {
        self.config.crawl_deadline
    }
}

#[cfg(test)]
mod tests;
