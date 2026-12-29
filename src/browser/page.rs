use super::*;

impl BrowserHandle {
    /// Wrap an injected backend.
    #[must_use]
    pub fn from_backend(backend: Arc<dyn BrowserBackend>) -> Self {
        Self {
            inner: Arc::new(Mutex::new(Some(backend))),
        }
    }

    /// Build a browser handle from env-selected backend settings.
    #[instrument(skip_all)]
    pub async fn from_config(config: BrowserConfig) -> Result<Self, CharlotteError> {
        let backend_kind = crate::config::browser_backend_kind_from_env()?;
        match backend_kind {
            BrowserBackendKind::Playwright => {
                if std::env::var_os("CHARLOTTE_CDP_ENDPOINT").is_some() {
                    tracing::warn!(
                        "CHARLOTTE_CDP_ENDPOINT is set but ignored because CHARLOTTE_BROWSER_BACKEND=playwright"
                    );
                }
                let handle = Self::new(config).await?;
                tracing::info!("Charlotte browser backend: {}", backend_kind.as_str());
                Ok(handle)
            }
            BrowserBackendKind::ObscuraCdp => {
                let endpoint = crate::config::cdp_endpoint_from_env();
                let endpoint = endpoint.ok_or_else(|| {
                    CharlotteError::msg(
                        "CHARLOTTE_CDP_ENDPOINT must be set when CHARLOTTE_BROWSER_BACKEND=obscura",
                    )
                })?;
                let handle = Self::connect_over_cdp(config, &endpoint).await?;
                tracing::info!(
                    "Charlotte browser backend: {} ({})",
                    backend_kind.as_str(),
                    endpoint
                );
                Ok(handle)
            }
        }
    }

    /// Launch Playwright, Chromium, and a single page.
    #[instrument(skip_all)]
    pub async fn new(config: BrowserConfig) -> Result<Self, CharlotteError> {
        let backend = PlaywrightLaunchedBackend::create(config).await?;
        Ok(Self::from_backend(backend))
    }

    /// Attach to an existing Chromium instance via the Chrome DevTools Protocol (CDP).
    #[instrument(skip_all)]
    pub async fn connect_over_cdp(
        config: BrowserConfig,
        endpoint_url: &str,
    ) -> Result<Self, CharlotteError> {
        let backend = ObscuraCdpBackend::create(config, endpoint_url).await?;
        Ok(Self::from_backend(backend))
    }

    pub async fn backend_id(&self) -> Result<&'static str, CharlotteError> {
        let guard = self.inner.lock().await;
        let backend = guard.as_ref().ok_or(CharlotteError::Closed)?;
        Ok(backend.backend_id())
    }

    /// Enforce [`BrowserConfig::url_policy`] before navigation (no-op when policy is permissive).
    pub async fn enforce_url_policy(&self, url: &str) -> Result<(), CharlotteError> {
        let guard = self.inner.lock().await;
        let backend = guard.as_ref().ok_or(CharlotteError::Closed)?;
        backend.enforce_url_policy(url).await
    }

    /// Scrape `url` on a new tab so parallel scrapes do not fight over the shared page.
    #[instrument(skip(self, options))]
    pub async fn scrape_isolated(
        &self,
        url: &str,
        options: NavigateOptions,
        focus: Option<&str>,
        max_html_bytes: usize,
        max_markdown_chars: usize,
    ) -> Result<Value, CharlotteError> {
        let backend = {
            let guard = self.inner.lock().await;
            guard.as_ref().ok_or(CharlotteError::Closed)?.clone()
        };
        backend
            .scrape_isolated(url, options, focus, max_html_bytes, max_markdown_chars)
            .await
    }

    /// Close the browser and shut down the Playwright driver.
    #[instrument(skip_all)]
    pub async fn close(&self) -> Result<(), CharlotteError> {
        let backend = {
            let mut guard = self.inner.lock().await;
            guard.take()
        };
        if let Some(backend) = backend {
            backend.close().await?;
        }
        Ok(())
    }

    /// Navigate and return URL + HTTP status when available.
    #[instrument(skip(self))]
    pub async fn navigate(&self, url: &str) -> Result<Value, CharlotteError> {
        self.navigate_with_options(url, NavigateOptions::default())
            .await
    }

    /// Navigate with explicit load/wait behavior (used by crawls and advanced callers).
    #[instrument(skip(self, options))]
    pub async fn navigate_with_options(
        &self,
        url: &str,
        options: NavigateOptions,
    ) -> Result<Value, CharlotteError> {
        let guard = self.inner.lock().await;
        let backend = guard.as_ref().ok_or(CharlotteError::Closed)?;
        backend.navigate_with_options(url, options).await
    }

    /// DuckDuckGo HTML search.
    #[instrument(skip(self))]
    pub async fn web_search(
        &self,
        query: &str,
        max_results: usize,
    ) -> Result<Value, CharlotteError> {
        let guard = self.inner.lock().await;
        let backend = guard.as_ref().ok_or(CharlotteError::Closed)?;
        backend.web_search(query, max_results).await
    }

    /// Visible text for the full page or a CSS selector (truncated to config max).
    #[instrument(skip(self))]
    pub async fn page_content(&self, selector: Option<&str>) -> Result<Value, CharlotteError> {
        let max_chars = self.max_text_chars_limit().await?;
        self.page_content_with_max_chars(selector, max_chars).await
    }

    /// [`Self::page_content`] with an explicit character limit for this call (UTF-8 safe truncation).
    #[instrument(skip(self))]
    pub async fn page_content_with_max_chars(
        &self,
        selector: Option<&str>,
        max_chars: usize,
    ) -> Result<Value, CharlotteError> {
        let guard = self.inner.lock().await;
        let backend = guard.as_ref().ok_or(CharlotteError::Closed)?;
        backend
            .page_content_with_max_chars(selector, max_chars)
            .await
    }

    /// Current `max_text_chars` from [`BrowserConfig`] (used by [`Self::page_content`]).
    pub async fn max_text_chars_limit(&self) -> Result<usize, CharlotteError> {
        let guard = self.inner.lock().await;
        let backend = guard.as_ref().ok_or(CharlotteError::Closed)?;
        backend.max_text_chars_limit().await
    }

    /// Current `max_markdown_chars` from [`BrowserConfig`] (used by `page_markdown`).
    pub async fn max_markdown_chars_limit(&self) -> Result<usize, CharlotteError> {
        let guard = self.inner.lock().await;
        let backend = guard.as_ref().ok_or(CharlotteError::Closed)?;
        backend.max_markdown_chars_limit().await
    }

    /// Current `max_html_bytes` from [`BrowserConfig`] (used by `page_markdown`).
    pub async fn max_html_bytes_limit(&self) -> Result<usize, CharlotteError> {
        let guard = self.inner.lock().await;
        let backend = guard.as_ref().ok_or(CharlotteError::Closed)?;
        backend.max_html_bytes_limit().await
    }

    /// Full HTML document (including doctype), as returned by Playwright [`Page::content`].
    #[instrument(skip(self))]
    pub async fn page_html(&self) -> Result<String, CharlotteError> {
        let guard = self.inner.lock().await;
        let backend = guard.as_ref().ok_or(CharlotteError::Closed)?;
        backend.page_html().await
    }

    /// Snapshot `document.body`, convert to Markdown (MarkItDown-style), optional focus ranking.
    #[instrument(skip(self))]
    pub async fn page_markdown(
        &self,
        focus: Option<&str>,
        max_html_bytes: usize,
        max_markdown_chars: usize,
    ) -> Result<Value, CharlotteError> {
        let guard = self.inner.lock().await;
        let backend = guard.as_ref().ok_or(CharlotteError::Closed)?;
        backend
            .page_markdown(focus, max_html_bytes, max_markdown_chars)
            .await
    }

    /// List links on the current page, optionally scoped to a root `selector`.
    #[instrument(skip(self))]
    pub async fn list_links(
        &self,
        selector: Option<&str>,
        limit: usize,
        same_origin_only: bool,
    ) -> Result<Value, CharlotteError> {
        let guard = self.inner.lock().await;
        let backend = guard.as_ref().ok_or(CharlotteError::Closed)?;
        backend.list_links(selector, limit, same_origin_only).await
    }

    /// Scroll the main window using `window.scrollBy`.
    #[instrument(skip(self))]
    pub async fn scroll_by(&self, delta_x: i32, delta_y: i32) -> Result<Value, CharlotteError> {
        let guard = self.inner.lock().await;
        let backend = guard.as_ref().ok_or(CharlotteError::Closed)?;
        backend.scroll_by(delta_x, delta_y).await
    }

    /// Scroll the first element matching `selector` into the viewport.
    #[instrument(skip(self))]
    pub async fn scroll_into_view(&self, selector: &str) -> Result<Value, CharlotteError> {
        let guard = self.inner.lock().await;
        let backend = guard.as_ref().ok_or(CharlotteError::Closed)?;
        backend.scroll_into_view(selector).await
    }

    #[instrument(skip(self))]
    pub async fn click(
        &self,
        selector: &str,
        timeout_ms: Option<f64>,
    ) -> Result<Value, CharlotteError> {
        let guard = self.inner.lock().await;
        let backend = guard.as_ref().ok_or(CharlotteError::Closed)?;
        backend.click(selector, timeout_ms).await
    }

    #[instrument(skip(self, text))]
    pub async fn type_text(
        &self,
        selector: &str,
        text: &str,
        delay_ms: Option<f64>,
    ) -> Result<Value, CharlotteError> {
        let guard = self.inner.lock().await;
        let backend = guard.as_ref().ok_or(CharlotteError::Closed)?;
        backend.type_text(selector, text, delay_ms).await
    }

    #[instrument(skip(self, text, allowed_origins))]
    pub(crate) async fn type_secret(
        &self,
        selector: &str,
        text: &str,
        allowed_origins: &[String],
    ) -> Result<Value, CharlotteError> {
        let guard = self.inner.lock().await;
        let backend = guard.as_ref().ok_or(CharlotteError::Closed)?;
        backend.type_secret(selector, text, allowed_origins).await
    }

    #[instrument(skip(self, text))]
    pub async fn fill(&self, selector: &str, text: &str) -> Result<Value, CharlotteError> {
        let guard = self.inner.lock().await;
        let backend = guard.as_ref().ok_or(CharlotteError::Closed)?;
        backend.fill(selector, text).await
    }

    #[instrument(skip(self))]
    pub async fn press_key(&self, key: &str) -> Result<Value, CharlotteError> {
        let guard = self.inner.lock().await;
        let backend = guard.as_ref().ok_or(CharlotteError::Closed)?;
        backend.press_key(key).await
    }

    #[instrument(skip(self))]
    pub async fn select_option(
        &self,
        selector: &str,
        value: Option<&str>,
        label: Option<&str>,
        index: Option<usize>,
    ) -> Result<Value, CharlotteError> {
        let guard = self.inner.lock().await;
        let backend = guard.as_ref().ok_or(CharlotteError::Closed)?;
        backend.select_option(selector, value, label, index).await
    }

    #[instrument(skip(self))]
    pub async fn wait_for_selector(
        &self,
        selector: &str,
        timeout_ms: Option<f64>,
    ) -> Result<Value, CharlotteError> {
        let guard = self.inner.lock().await;
        let backend = guard.as_ref().ok_or(CharlotteError::Closed)?;
        backend.wait_for_selector(selector, timeout_ms).await
    }

    #[instrument(skip(self))]
    pub async fn screenshot(&self, full_page: bool) -> Result<Value, CharlotteError> {
        let guard = self.inner.lock().await;
        let backend = guard.as_ref().ok_or(CharlotteError::Closed)?;
        backend.screenshot(full_page).await
    }

    #[instrument(skip(self))]
    pub async fn list_tabs(&self) -> Result<Value, CharlotteError> {
        let guard = self.inner.lock().await;
        let backend = guard.as_ref().ok_or(CharlotteError::Closed)?;
        backend.list_tabs().await
    }

    #[instrument(skip(self))]
    pub async fn switch_tab(
        &self,
        index: Option<usize>,
        url_contains: Option<&str>,
    ) -> Result<Value, CharlotteError> {
        let guard = self.inner.lock().await;
        let backend = guard.as_ref().ok_or(CharlotteError::Closed)?;
        backend.switch_tab(index, url_contains).await
    }

    #[instrument(skip(self, arg))]
    pub async fn evaluate_js(
        &self,
        script: &str,
        arg: Option<Value>,
    ) -> Result<Value, CharlotteError> {
        let guard = self.inner.lock().await;
        let backend = guard.as_ref().ok_or(CharlotteError::Closed)?;
        backend.evaluate_js(script, arg).await
    }

    #[instrument(skip(self, params))]
    pub async fn cdp_call(
        &self,
        method: &str,
        params: Option<Value>,
    ) -> Result<Value, CharlotteError> {
        let guard = self.inner.lock().await;
        let backend = guard.as_ref().ok_or(CharlotteError::Closed)?;
        backend.cdp_call(method, params).await
    }

    #[instrument(skip(self))]
    pub async fn network_requests(&self, limit: usize) -> Result<Value, CharlotteError> {
        let guard = self.inner.lock().await;
        let backend = guard.as_ref().ok_or(CharlotteError::Closed)?;
        backend.network_requests(limit).await
    }

    #[instrument(skip(self))]
    pub async fn console_messages(&self, limit: usize) -> Result<Value, CharlotteError> {
        let guard = self.inner.lock().await;
        let backend = guard.as_ref().ok_or(CharlotteError::Closed)?;
        backend.console_messages(limit).await
    }
}
