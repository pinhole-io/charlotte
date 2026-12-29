//! Shared browser handle for Charlotte tools and crawlers.

pub mod backend;
pub(crate) mod blockdetect;
pub(crate) mod blocklist;
pub mod host;
pub mod obscura;
pub mod playwright;
pub mod pool;
pub(crate) mod resilient_pool;
pub(crate) mod url_policy;

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use playwright_rs::WaitUntil;
use serde_json::Value;
use tokio::sync::Mutex;
use tracing::instrument;

use crate::browser::url_policy::UrlPolicy;
use crate::error::CharlotteError;
use crate::ingest::markdown::{AGENT_DEFAULT_MAX_HTML_BYTES, AGENT_DEFAULT_MAX_MARKDOWN_CHARS};

pub use backend::{BrowserBackend, BrowserBackendKind};
pub use obscura::ObscuraCdpBackend;
pub use playwright::PlaywrightLaunchedBackend;
pub(crate) use playwright::resolve_href;

mod page;

/// Whether the playwright-rs Node driver is locatable on this host.
///
/// Needed for both launched Chromium and Obscura/`connect_over_cdp` — the driver
/// is the CDP client. Deployed harn servers should set `PLAYWRIGHT_DRIVER_PATH`.
#[must_use]
pub fn playwright_driver_available() -> bool {
    playwright_rs::server::driver::get_driver_executable().is_ok()
}

/// Best-effort mitigation of automation signals in Chromium (not a full “undetected” browser patch).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum AutomationProfile {
    #[default]
    Default,
    /// Extra launch flags + context init script to reduce `navigator.webdriver` visibility.
    Stealth,
}

/// Per-navigation options (timeouts, load milestones, optional post-load selector wait).
#[derive(Debug, Clone)]
pub struct NavigateOptions {
    /// When Playwright considers `goto` finished (`load`, `domcontentloaded`, `networkidle`, …).
    pub wait_until: WaitUntil,
    /// When `None`, uses [`BrowserConfig::navigation_timeout`].
    pub timeout: Option<std::time::Duration>,
    /// After navigation, wait until this CSS selector matches (visible).
    pub wait_for_selector: Option<String>,
    pub wait_for_selector_timeout_ms: f64,
}

impl Default for NavigateOptions {
    fn default() -> Self {
        Self {
            wait_until: WaitUntil::Load,
            timeout: None,
            wait_for_selector: None,
            wait_for_selector_timeout_ms: 30_000.0,
        }
    }
}

impl NavigateOptions {
    /// Fast scrape: stop at DOM ready instead of full `load`, with a short wall timeout.
    #[must_use]
    pub fn for_scrape() -> Self {
        Self {
            wait_until: WaitUntil::DomContentLoaded,
            timeout: Some(Duration::from_secs(15)),
            wait_for_selector: None,
            wait_for_selector_timeout_ms: 5_000.0,
        }
    }
}

/// Configuration for launching and using the browser.
#[derive(Debug, Clone)]
pub struct BrowserConfig {
    /// Run Chromium without a window (default true).
    pub headless: bool,
    /// Max time for navigations (`page.goto`).
    pub navigation_timeout: std::time::Duration,
    /// Wall-clock budget for Playwright actions while parsing HTML search results.
    pub web_search_action_timeout: Duration,
    /// Minimum time between consecutive [`BrowserHandle::web_search`] calls (rate-limit DDG).
    pub web_search_cooldown: Duration,
    /// URL template for web search; must contain `{query}` (percent-encoded substitution).
    pub search_url_template: String,
    /// Max characters returned by [`BrowserHandle::page_content`].
    pub max_text_chars: usize,
    /// Max Markdown characters returned by [`BrowserHandle::page_markdown`] and `page_markdown`.
    pub max_markdown_chars: usize,
    /// Max HTML bytes read before Markdown conversion in [`BrowserHandle::page_markdown`].
    pub max_html_bytes: usize,
    /// Abort requests whose URL matches a small built-in tracker/ads substring list.
    pub block_trackers_and_ads: bool,
    /// Abort font requests to reduce bandwidth.
    pub block_fonts: bool,
    /// Extra Chromium flags for typical automation workloads.
    pub performance_launch_args: bool,
    /// Viewport for the browser context (affects layout; `None` uses Playwright default).
    pub viewport: Option<(u32, u32)>,
    /// Overrides the default user agent for the context.
    pub user_agent: Option<String>,
    /// Automation fingerprint tweaks; see [`AutomationProfile`].
    pub automation_profile: AutomationProfile,
    /// Use a specific Chromium/Chrome binary instead of Playwright’s bundled Chromium.
    pub executable_path: Option<String>,
    /// Use an installed channel, e.g. `"chrome"` or `"msedge"`.
    pub channel: Option<String>,
    /// Extra flags appended after performance/stealth args.
    pub extra_chromium_args: Vec<String>,
    /// Load cookies / localStorage from a Playwright-exported storage state JSON.
    pub storage_state_path: Option<PathBuf>,
    /// Optional host allow-list and private-IP blocking for navigations.
    pub url_policy: UrlPolicy,
    /// Reuse the remote browser's persistent default context when attaching over CDP
    /// instead of opening an ephemeral isolated context that closes on drop.
    pub use_default_context: bool,
}

impl BrowserConfig {
    /// Configure whether CDP attachment binds to the remote browser's persistent default context.
    #[must_use]
    pub fn with_default_context(mut self, use_default_context: bool) -> Self {
        self.use_default_context = use_default_context;
        self
    }
}

impl Default for BrowserConfig {
    fn default() -> Self {
        Self {
            headless: true,
            navigation_timeout: std::time::Duration::from_secs(60),
            web_search_action_timeout: Duration::from_secs(120),
            web_search_cooldown: Duration::from_secs(20),
            search_url_template: "https://html.duckduckgo.com/html/?q={query}".to_string(),
            max_text_chars: 48_000,
            max_markdown_chars: AGENT_DEFAULT_MAX_MARKDOWN_CHARS,
            max_html_bytes: AGENT_DEFAULT_MAX_HTML_BYTES,
            block_trackers_and_ads: true,
            block_fonts: true,
            performance_launch_args: true,
            viewport: None,
            user_agent: None,
            automation_profile: AutomationProfile::default(),
            executable_path: None,
            channel: None,
            extra_chromium_args: Vec::new(),
            storage_state_path: None,
            url_policy: UrlPolicy::default(),
            use_default_context: false,
        }
    }
}

/// Handle to a single browser page, shared across Charlotte tools (mutex-serialized).
#[derive(Clone)]
pub struct BrowserHandle {
    inner: Arc<Mutex<Option<Arc<dyn BrowserBackend>>>>,
}

pub(crate) fn tool_error(e: CharlotteError) -> superglue::tools::ToolInvokeError {
    let (message, code) = match e {
        CharlotteError::Closed => ("Charlotte browser session is closed", "closed"),
        CharlotteError::Chat(error) if error.is_cancelled() => {
            ("Charlotte operation was cancelled", "cancelled")
        }
        _ => ("Charlotte operation failed", "charlotte"),
    };
    superglue::tools::ToolInvokeError::handler(message, Some(code.to_string()))
}

#[cfg(test)]
mod tests;
