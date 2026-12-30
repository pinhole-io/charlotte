use super::network::install_network_observers;
use super::page::{
    acquire_default_context_page, chromium_performance_args, map_scrape_failure,
    scrape_page_in_context,
};
use super::*;

impl PlaywrightBackend {
    pub(crate) async fn launch(config: BrowserConfig) -> Result<Self, CharlotteError> {
        let playwright = Playwright::launch().await?;
        let mut launch = LaunchOptions::new().headless(config.headless);
        if let Some(ref p) = config.executable_path {
            launch = launch.executable_path(p.clone());
        }
        if let Some(ref ch) = config.channel {
            launch = launch.channel(ch.clone());
        }
        let args = chromium_launch_args(&config);
        if !args.is_empty() {
            launch = launch.args(args);
        }
        let browser = playwright.chromium().launch_with_options(launch).await?;
        Self::attach(playwright, browser, config, "playwright").await
    }

    pub(crate) async fn connect_over_cdp(
        config: BrowserConfig,
        endpoint_url: &str,
    ) -> Result<Self, CharlotteError> {
        let playwright = Playwright::launch().await?;
        Self::attach_over_cdp(playwright, config, endpoint_url).await
    }

    pub(super) async fn attach_over_cdp(
        playwright: Playwright,
        config: BrowserConfig,
        endpoint_url: &str,
    ) -> Result<Self, CharlotteError> {
        let (browser, default_context) =
            connect_browser_over_cdp(&playwright, endpoint_url).await?;
        let (context, page, owns_context) =
            if should_bind_default_context(config.use_default_context, default_context.is_some())
                && let Some(context) = default_context
            {
                configure_context(&context, &config).await?;
                let page = acquire_default_context_page(&context).await?;
                (context, page, false)
            } else {
                let context = create_isolated_context(&browser, &config).await?;
                configure_context(&context, &config).await?;
                let page = context.new_page().await?;
                (context, page, true)
            };

        let network_events = Arc::new(Mutex::new(VecDeque::new()));
        install_network_observers(&page, Arc::clone(&network_events)).await?;
        let session = BrowserSession {
            owner: Some(BrowserOwner {
                playwright: Box::new(playwright),
                browser: None,
            }),
            context,
            owns_context,
            page,
            cdp_session: None,
            cdp_session_page_url: None,
            network_events,
            config,
            last_web_search_at: None,
        };
        Ok(Self {
            inner: Mutex::new(Some(session)),
            backend_id: "obscura-cdp",
        })
    }

    pub(super) async fn attach(
        playwright: Playwright,
        browser: Browser,
        config: BrowserConfig,
        backend_id: &'static str,
    ) -> Result<Self, CharlotteError> {
        let context = create_isolated_context(&browser, &config).await?;
        configure_context(&context, &config).await?;
        let page = context.new_page().await?;
        let network_events = Arc::new(Mutex::new(VecDeque::new()));
        install_network_observers(&page, Arc::clone(&network_events)).await?;
        let session = BrowserSession {
            owner: Some(BrowserOwner {
                playwright: Box::new(playwright),
                browser: Some(browser),
            }),
            context,
            owns_context: true,
            page,
            cdp_session: None,
            cdp_session_page_url: None,
            network_events,
            config,
            last_web_search_at: None,
        };
        Ok(Self {
            inner: Mutex::new(Some(session)),
            backend_id,
        })
    }

    pub(crate) async fn attach_shared(
        browser: Browser,
        config: BrowserConfig,
        backend_id: &'static str,
    ) -> Result<Self, CharlotteError> {
        let context = create_isolated_context(&browser, &config).await?;
        configure_context(&context, &config).await?;
        let page = context.new_page().await?;
        let network_events = Arc::new(Mutex::new(VecDeque::new()));
        install_network_observers(&page, Arc::clone(&network_events)).await?;
        let session = BrowserSession {
            owner: None,
            context,
            owns_context: true,
            page,
            cdp_session: None,
            cdp_session_page_url: None,
            network_events,
            config,
            last_web_search_at: None,
        };
        Ok(Self {
            inner: Mutex::new(Some(session)),
            backend_id,
        })
    }

    pub(super) async fn attach_persistent_shared(
        context: BrowserContext,
        config: BrowserConfig,
        backend_id: &'static str,
    ) -> Result<Self, CharlotteError> {
        let page = acquire_default_context_page(&context).await?;
        let network_events = Arc::new(Mutex::new(VecDeque::new()));
        install_network_observers(&page, Arc::clone(&network_events)).await?;
        let session = BrowserSession {
            owner: None,
            context,
            owns_context: false,
            page,
            cdp_session: None,
            cdp_session_page_url: None,
            network_events,
            config,
            last_web_search_at: None,
        };
        Ok(Self {
            inner: Mutex::new(Some(session)),
            backend_id,
        })
    }
}

pub struct PlaywrightLaunchedBackend;

impl PlaywrightLaunchedBackend {
    pub async fn create(config: BrowserConfig) -> Result<Arc<dyn BrowserBackend>, CharlotteError> {
        let backend = PlaywrightBackend::launch(config).await?;
        Ok(Arc::new(backend))
    }
}

pub(super) fn screenshot_json_from_bytes(bytes: &[u8]) -> Value {
    let b64 = base64::engine::general_purpose::STANDARD.encode(bytes);
    json!({
        "ok": true,
        "format": "png",
        "bytes": bytes.len(),
        "base64": b64,
    })
}

pub(super) fn screenshot_unsupported(err: &playwright_rs::Error) -> bool {
    let msg = err.to_string().to_ascii_lowercase();
    msg.contains("capturescreenshot") || msg.contains("not supported")
}

/// DOM render fallback when Obscura rejects Playwright `Page.captureScreenshot`.
pub(super) async fn screenshot_via_dom_render(
    page: &Page,
    full_page: bool,
) -> Result<Value, CharlotteError> {
    const SCRIPT: &str = r##"
async (opts) => {
  const fullPage = !!opts?.fullPage;
  const vw = Math.max(1, window.innerWidth || 1280);
  const vh = Math.max(1, window.innerHeight || 720);
  const sw = Math.max(document.documentElement.scrollWidth || vw, vw);
  const sh = Math.max(document.documentElement.scrollHeight || vh, vh);
  const w = Math.min(fullPage ? sw : vw, 8192);
  const h = Math.min(fullPage ? sh : vh, 8192);
  const html = document.documentElement.outerHTML;
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${w}" height="${h}">
    <foreignObject width="100%" height="100%">
      <div xmlns="http://www.w3.org/1999/xhtml">${html}</div>
    </foreignObject>
  </svg>`;
  const url = URL.createObjectURL(new Blob([svg], { type: "image/svg+xml;charset=utf-8" }));
  try {
    const img = await new Promise((resolve, reject) => {
      const image = new Image();
      image.onload = () => resolve(image);
      image.onerror = () => reject(new Error("svg render failed"));
      image.src = url;
    });
    const canvas = document.createElement("canvas");
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d");
    if (!ctx) throw new Error("canvas 2d unavailable");
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, w, h);
    ctx.drawImage(img, 0, 0, w, h);
    const dataUrl = canvas.toDataURL("image/png");
    const comma = dataUrl.indexOf(",");
    if (comma < 0) throw new Error("invalid data url");
    return { ok: true, base64: dataUrl.slice(comma + 1) };
  } finally {
    URL.revokeObjectURL(url);
  }
}
"##;

    let value: Value = page
        .evaluate(SCRIPT, Some(&json!({ "fullPage": full_page })))
        .await?;
    let b64 = value
        .get("base64")
        .and_then(Value::as_str)
        .ok_or_else(|| CharlotteError::msg("dom screenshot fallback returned no base64"))?;
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(b64)
        .map_err(|e| CharlotteError::msg(format!("dom screenshot invalid base64: {e}")))?;
    Ok(screenshot_json_from_bytes(&bytes))
}

/// Limits per-axis scroll distance from tool or API callers.
pub(super) const SCROLL_DELTA_CLAMP: i32 = 50_000;

pub(super) fn clamp_scroll_delta(n: i32) -> i32 {
    n.clamp(-SCROLL_DELTA_CLAMP, SCROLL_DELTA_CLAMP)
}

/// A scrape failed because the Chromium process is gone, or for another reason.
#[derive(Debug)]
pub(crate) enum FreshScrapeError {
    /// The Chromium process is no longer connected.
    Disconnected,
    /// Navigation or conversion failed while the browser was still connected.
    Failed(CharlotteError),
}

/// Launch one Chromium process on an existing Playwright driver.
pub(crate) async fn launch_chromium(
    playwright: &Playwright,
    config: &BrowserConfig,
) -> Result<Browser, CharlotteError> {
    let mut launch = LaunchOptions::new().headless(config.headless);
    if let Some(ref path) = config.executable_path {
        launch = launch.executable_path(path.clone());
    }
    if let Some(ref channel) = config.channel {
        launch = launch.channel(channel.clone());
    }
    let args = chromium_launch_args(config);
    if !args.is_empty() {
        launch = launch.args(args);
    }
    Ok(playwright.chromium().launch_with_options(launch).await?)
}

/// Open a new context, scrape one URL, and close the context.
///
/// The context does not outlive the call, so cookies stay off other crawls.
pub(crate) async fn scrape_in_fresh_context(
    browser: &Browser,
    config: &BrowserConfig,
    url: &str,
    options: NavigateOptions,
    focus: Option<&str>,
    max_html_bytes: usize,
    max_markdown_chars: usize,
) -> Result<Value, FreshScrapeError> {
    if !browser.is_connected() {
        return Err(FreshScrapeError::Disconnected);
    }
    let context = match create_isolated_context(browser, config).await {
        Ok(context) => context,
        Err(error) => {
            return Err(map_scrape_failure(browser, error));
        }
    };
    let scraped = scrape_page_in_context(
        &context,
        config,
        url,
        options,
        focus,
        max_html_bytes,
        max_markdown_chars,
    )
    .await;
    let _ = context.unroute_all(None).await;
    let _ = context.close().await;
    match scraped {
        Ok(value) => Ok(value),
        Err(error) => Err(map_scrape_failure(browser, error)),
    }
}

pub(super) fn chromium_launch_args(config: &BrowserConfig) -> Vec<String> {
    let mut args = Vec::new();
    if config.performance_launch_args {
        args.extend(chromium_performance_args());
    }
    if matches!(config.automation_profile, AutomationProfile::Stealth) {
        args.push("--disable-blink-features=AutomationControlled".to_string());
    }
    args.extend(config.extra_chromium_args.iter().cloned());
    args
}

/// Outcome of parsing a DuckDuckGo HTML search results page.
pub(super) struct DdgParseOutcome {
    pub(super) results: Vec<Value>,
    pub(super) blocked_reason: Option<&'static str>,
    pub(super) warning: Option<&'static str>,
}
