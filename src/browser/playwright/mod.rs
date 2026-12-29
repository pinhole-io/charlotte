use std::collections::VecDeque;
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use base64::Engine;
use playwright_rs::protocol::CDPSession;
use playwright_rs::server::channel_owner::ChannelOwner;
use playwright_rs::server::connection::{ConnectionExt, deserialize_arc_str};
use playwright_rs::{
    Browser, BrowserContext, BrowserContextOptions, ConnectOverCdpOptions, GotoOptions,
    LaunchOptions, Page, Playwright, ScreenshotOptions, SelectOption, Viewport, WaitForOptions,
    WaitUntil,
};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::Mutex;
use url::Url;

use crate::browser::blockdetect::{detect_block_page, detect_block_page_with_url};
use crate::browser::blocklist;
use crate::error::CharlotteError;
use crate::ingest::markdown::body_html_to_markdown;

use super::backend::BrowserBackend;
use super::{AutomationProfile, BrowserBackendKind, BrowserConfig, NavigateOptions};

mod ddg;
mod launch_attach;
mod network;
mod page;
mod playwright_backend;

use ddg::{parse_ddg_results, web_search_cooldown_remaining};
pub use launch_attach::PlaywrightLaunchedBackend;
pub(crate) use launch_attach::{FreshScrapeError, launch_chromium, scrape_in_fresh_context};
use launch_attach::{
    chromium_launch_args, clamp_scroll_delta, screenshot_json_from_bytes, screenshot_unsupported,
    screenshot_via_dom_render,
};
#[cfg(test)]
use network::push_bounded;
pub(crate) use network::resolve_href;
use network::{
    build_search_url, evaluate_selector_inner_text, is_denied_cdp_method, redirect_changed,
    same_canonical_origin, same_origin, truncate_chars,
};
#[cfg(test)]
use page::cdp_session_matches_active_page;
use page::{
    configure_context, ensure_cdp_session_for_active_page, markdown_from_page,
    optional_css_selector, scrape_page, set_active_page,
};

/// Minimal init script applied in [`AutomationProfile::Stealth`] mode (runs before page scripts).
const STEALTH_INIT_SCRIPT: &str = r#"
(() => {
  const patch = () => {
    try {
      Object.defineProperty(navigator, "webdriver", { get: () => undefined });
    } catch (_) {}
  };
  patch();
})();
"#;

const CONSOLE_CAPTURE_INIT_SCRIPT: &str = r#"
(() => {
  try {
    if (window.__charlotteConsoleBuffer) return;
    Object.defineProperty(window, "__charlotteConsoleBuffer", {
      value: [],
      configurable: false,
      enumerable: false,
      writable: false,
    });
    const push = (level, args) => {
      try {
        const line = args.map((a) => {
          if (typeof a === "string") return a;
          try { return JSON.stringify(a); } catch (_) { return String(a); }
        }).join(" ");
        const row = { level, text: line, ts: Date.now() };
        window.__charlotteConsoleBuffer.push(row);
        if (window.__charlotteConsoleBuffer.length > 500) {
          window.__charlotteConsoleBuffer.splice(0, window.__charlotteConsoleBuffer.length - 500);
        }
      } catch (_) {}
    };
    const levels = ["log","info","warn","error","debug"];
    for (const level of levels) {
      const orig = console[level];
      console[level] = (...args) => {
        push(level, args);
        return orig.apply(console, args);
      };
    }
  } catch (_) {}
})();
"#;

const ACTIVE_NETWORK_GUARD_INIT_SCRIPT: &str = r#"
(() => {
  const blocked = () => { throw new Error("active network API blocked by URL policy"); };
  try { Object.defineProperty(window, "WebSocket", { value: blocked }); } catch (_) {}
  try { Object.defineProperty(window, "RTCPeerConnection", { value: blocked }); } catch (_) {}
  try { Object.defineProperty(window, "webkitRTCPeerConnection", { value: blocked }); } catch (_) {}
})();
"#;

const TYPE_SECRET_JS: &str = r#"
(el, { value, expectedUrl }) => {
  if (window.location.href !== expectedUrl) return false;
  const name = el.localName;
  if (name !== "input" && name !== "textarea") return false;
  el.scrollIntoView({ block: "center", inline: "nearest" });
  el.focus();
  const prototype = name === "textarea"
    ? HTMLTextAreaElement.prototype
    : HTMLInputElement.prototype;
  const setter = Object.getOwnPropertyDescriptor(prototype, "value")?.set;
  if (!setter) return false;
  setter.call(el, value);
  el.dispatchEvent(new Event("input", { bubbles: true }));
  el.dispatchEvent(new Event("change", { bubbles: true }));
  return true;
}
"#;

struct BrowserSession {
    owner: Option<BrowserOwner>,
    context: BrowserContext,
    owns_context: bool,
    page: Page,
    cdp_session: Option<CDPSession>,
    cdp_session_page_url: Option<String>,
    network_events: Arc<Mutex<VecDeque<Value>>>,
    config: BrowserConfig,
    last_web_search_at: Option<Instant>,
}

struct BrowserOwner {
    playwright: Box<Playwright>,
    browser: Option<Browser>,
}

pub(crate) struct PlaywrightBackend {
    inner: Mutex<Option<BrowserSession>>,
    backend_id: &'static str,
}

struct SharedBrowserHost {
    playwright: Playwright,
    browser: Browser,
    default_context: Option<BrowserContext>,
    default_context_configured: bool,
    launched: bool,
}

pub(crate) struct PlaywrightBrowserHost {
    inner: Mutex<Option<SharedBrowserHost>>,
    config: BrowserConfig,
    backend_id: &'static str,
}

impl PlaywrightBrowserHost {
    pub(crate) async fn start(
        backend: BrowserBackendKind,
        config: BrowserConfig,
        cdp_endpoint: Option<&str>,
    ) -> Result<Self, CharlotteError> {
        let playwright = Playwright::launch().await?;
        let (browser, default_context, launched, backend_id) = match backend {
            BrowserBackendKind::Playwright => {
                let mut launch = LaunchOptions::new().headless(config.headless);
                if let Some(path) = &config.executable_path {
                    launch = launch.executable_path(path.clone());
                }
                if let Some(channel) = &config.channel {
                    launch = launch.channel(channel.clone());
                }
                let args = chromium_launch_args(&config);
                if !args.is_empty() {
                    launch = launch.args(args);
                }
                (
                    playwright.chromium().launch_with_options(launch).await?,
                    None,
                    true,
                    "playwright",
                )
            }
            BrowserBackendKind::ObscuraCdp => {
                let endpoint = cdp_endpoint.ok_or_else(|| {
                    CharlotteError::msg("CDP endpoint is required for the CDP browser backend")
                })?;
                let (browser, default_context) =
                    connect_browser_over_cdp(&playwright, endpoint).await?;
                (browser, default_context, false, "obscura-cdp")
            }
        };
        Ok(Self {
            inner: Mutex::new(Some(SharedBrowserHost {
                playwright,
                browser,
                default_context,
                default_context_configured: false,
                launched,
            })),
            config,
            backend_id,
        })
    }

    pub(crate) async fn open_backend(&self) -> Result<Arc<dyn BrowserBackend>, CharlotteError> {
        let persistent_target = {
            let mut guard = self.inner.lock().await;
            let host = guard.as_mut().ok_or(CharlotteError::Closed)?;
            if should_bind_default_context(
                self.config.use_default_context,
                host.default_context.is_some(),
            ) {
                let ctx = host.default_context.clone().ok_or(CharlotteError::Closed)?;
                let needs_config = !host.default_context_configured;
                if needs_config {
                    configure_context(&ctx, &self.config).await?;
                    host.default_context_configured = true;
                }
                Some(ctx)
            } else {
                None
            }
        };
        if let Some(context) = persistent_target {
            let backend = PlaywrightBackend::attach_persistent_shared(
                context,
                self.config.clone(),
                self.backend_id,
            )
            .await?;
            return Ok(Arc::new(backend));
        }

        let browser = {
            let guard = self.inner.lock().await;
            guard
                .as_ref()
                .ok_or(CharlotteError::Closed)?
                .browser
                .clone()
        };
        let backend =
            PlaywrightBackend::attach_shared(browser, self.config.clone(), self.backend_id).await?;
        Ok(Arc::new(backend))
    }

    pub(crate) async fn close(&self) -> Result<(), CharlotteError> {
        let host = self.inner.lock().await.take();
        let Some(host) = host else {
            return Ok(());
        };
        let browser_result = if host.launched {
            host.browser.close().await.map_err(CharlotteError::from)
        } else {
            Ok(())
        };
        let driver_result = host
            .playwright
            .shutdown()
            .await
            .map_err(CharlotteError::from);
        browser_result?;
        driver_result?;
        Ok(())
    }
}

async fn connect_browser_over_cdp(
    playwright: &Playwright,
    endpoint_url: &str,
) -> Result<(Browser, Option<BrowserContext>), CharlotteError> {
    let browser_type = playwright.chromium();
    let options = ConnectOverCdpOptions::new();
    let mut params = serde_json::Map::new();
    params.insert("endpointURL".into(), json!(endpoint_url));
    params.insert(
        "timeout".into(),
        json!(options.timeout.unwrap_or(playwright_rs::DEFAULT_TIMEOUT_MS)),
    );
    if let Some(slow_mo) = options.slow_mo {
        params.insert("slowMo".into(), json!(slow_mo));
    }
    if let Some(headers) = options.headers {
        let entries: Vec<Value> = headers
            .into_iter()
            .map(|(name, value)| json!({ "name": name, "value": value }))
            .collect();
        params.insert("headers".into(), Value::Array(entries));
    }

    #[derive(Deserialize)]
    struct GuidRef {
        #[serde(deserialize_with = "deserialize_arc_str")]
        guid: Arc<str>,
    }

    #[derive(Deserialize)]
    struct ConnectOverCdpResponse {
        browser: GuidRef,
        #[serde(rename = "defaultContext")]
        default_context: Option<GuidRef>,
    }

    let response: ConnectOverCdpResponse = browser_type
        .channel()
        .send("connectOverCDP", Value::Object(params))
        .await?;
    let browser: Browser = browser_type
        .connection()
        .get_typed(&response.browser.guid)
        .await?;
    let default_context = if let Some(context) = response.default_context {
        Some(browser_type.connection().get_typed(&context.guid).await?)
    } else {
        None
    };
    Ok((browser, default_context))
}

async fn create_isolated_context(
    browser: &Browser,
    config: &BrowserConfig,
) -> Result<BrowserContext, CharlotteError> {
    let mut options = BrowserContextOptions::builder().service_workers("block".to_string());
    if let Some((width, height)) = config.viewport {
        options = options.viewport(Viewport { width, height });
    }
    if let Some(user_agent) = &config.user_agent {
        options = options.user_agent(user_agent.clone());
    }
    if let Some(path) = &config.storage_state_path {
        options = options.storage_state_path(path.display().to_string());
    }
    Ok(browser.new_context_with_options(options.build()).await?)
}

const fn should_bind_default_context(use_default_context: bool, has_default_context: bool) -> bool {
    use_default_context && has_default_context
}

fn context_pages(context: &BrowserContext) -> Vec<Page> {
    let tracked: Vec<Page> = context
        .pages()
        .into_iter()
        .filter(|page| !page.is_closed())
        .collect();
    if !tracked.is_empty() {
        return tracked;
    }

    // `playwright-rs` 0.10 populates `BrowserContext::pages()` asynchronously via `tokio::spawn`
    // on `"page"` events and does not push pre-existing CDP targets inside `Page::new`. Fall back
    // to child `Page` objects registered on the connection under `context.guid()`.
    let context_guid = context.guid();
    let mut discovered: Vec<Page> = context
        .connection()
        .all_objects_sync()
        .into_iter()
        .filter_map(|obj| obj.as_any().downcast_ref::<Page>().cloned())
        .filter(|page| {
            !page.is_closed()
                && page
                    .parent()
                    .is_some_and(|parent| parent.guid() == context_guid)
        })
        .collect();
    discovered.sort_by(|a, b| a.guid().cmp(b.guid()));
    discovered
}

#[cfg(test)]
mod optional_css_selector_tests;
