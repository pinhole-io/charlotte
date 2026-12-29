use super::*;

mod interaction;
mod navigation;

#[async_trait]
impl BrowserBackend for PlaywrightBackend {
    fn backend_id(&self) -> &'static str {
        self.backend_id
    }

    async fn close(&self) -> Result<(), CharlotteError> {
        self.close_impl().await
    }

    async fn enforce_url_policy(&self, url: &str) -> Result<(), CharlotteError> {
        let policy = {
            let guard = self.inner.lock().await;
            guard
                .as_ref()
                .ok_or(CharlotteError::Closed)?
                .config
                .url_policy
                .clone()
        };
        policy.check_resolved(url).await
    }

    async fn navigate_with_options(
        &self,
        url: &str,
        options: NavigateOptions,
    ) -> Result<Value, CharlotteError> {
        self.navigate_with_options_impl(url, options).await
    }

    async fn web_search(&self, query: &str, max_results: usize) -> Result<Value, CharlotteError> {
        self.web_search_impl(query, max_results).await
    }

    async fn page_content_with_max_chars(
        &self,
        selector: Option<&str>,
        max_chars: usize,
    ) -> Result<Value, CharlotteError> {
        self.page_content_with_max_chars_impl(selector, max_chars)
            .await
    }

    async fn page_html(&self) -> Result<String, CharlotteError> {
        let mut guard = self.inner.lock().await;
        let s = guard.as_mut().ok_or(CharlotteError::Closed)?;
        Ok(s.page.content().await?)
    }

    async fn page_markdown(
        &self,
        focus: Option<&str>,
        max_html_bytes: usize,
        max_markdown_chars: usize,
    ) -> Result<Value, CharlotteError> {
        let mut guard = self.inner.lock().await;
        let s = guard.as_mut().ok_or(CharlotteError::Closed)?;
        markdown_from_page(&s.page, focus, max_html_bytes, max_markdown_chars).await
    }

    async fn list_links(
        &self,
        selector: Option<&str>,
        limit: usize,
        same_origin_only: bool,
    ) -> Result<Value, CharlotteError> {
        self.list_links_impl(selector, limit, same_origin_only)
            .await
    }

    async fn scroll_by(&self, delta_x: i32, delta_y: i32) -> Result<Value, CharlotteError> {
        self.scroll_by_impl(delta_x, delta_y).await
    }

    async fn scroll_into_view(&self, selector: &str) -> Result<Value, CharlotteError> {
        let sel = selector.trim();
        if sel.is_empty() {
            return Err(CharlotteError::msg("selector must not be empty"));
        }
        let mut guard = self.inner.lock().await;
        let s = guard.as_mut().ok_or(CharlotteError::Closed)?;
        let loc = s.page.locator(sel).await;
        loc.scroll_into_view_if_needed().await?;
        Ok(json!({
            "ok": true,
            "selector": sel,
        }))
    }

    async fn click(
        &self,
        selector: &str,
        timeout_ms: Option<f64>,
    ) -> Result<Value, CharlotteError> {
        self.click_impl(selector, timeout_ms).await
    }

    async fn type_text(
        &self,
        selector: &str,
        text: &str,
        delay_ms: Option<f64>,
    ) -> Result<Value, CharlotteError> {
        self.type_text_impl(selector, text, delay_ms).await
    }

    async fn type_secret(
        &self,
        selector: &str,
        text: &str,
        allowed_origins: &[String],
    ) -> Result<Value, CharlotteError> {
        self.type_secret_impl(selector, text, allowed_origins).await
    }

    async fn fill(&self, selector: &str, text: &str) -> Result<Value, CharlotteError> {
        self.fill_impl(selector, text).await
    }

    async fn press_key(&self, key: &str) -> Result<Value, CharlotteError> {
        let k = key.trim();
        if k.is_empty() {
            return Err(CharlotteError::msg("key must not be empty"));
        }
        let mut guard = self.inner.lock().await;
        let s = guard.as_mut().ok_or(CharlotteError::Closed)?;
        s.page.keyboard().press(k, None).await?;
        Ok(json!({ "ok": true, "key": k }))
    }

    async fn select_option(
        &self,
        selector: &str,
        value: Option<&str>,
        label: Option<&str>,
        index: Option<usize>,
    ) -> Result<Value, CharlotteError> {
        self.select_option_impl(selector, value, label, index).await
    }

    async fn wait_for_selector(
        &self,
        selector: &str,
        timeout_ms: Option<f64>,
    ) -> Result<Value, CharlotteError> {
        self.wait_for_selector_impl(selector, timeout_ms).await
    }

    async fn screenshot(&self, full_page: bool) -> Result<Value, CharlotteError> {
        self.screenshot_impl(full_page).await
    }

    async fn list_tabs(&self) -> Result<Value, CharlotteError> {
        let mut guard = self.inner.lock().await;
        let s = guard.as_mut().ok_or(CharlotteError::Closed)?;
        let pages = context_pages(&s.context);
        let mut tabs = Vec::with_capacity(pages.len());
        for (i, p) in pages.iter().enumerate() {
            let title = p.title().await.unwrap_or_default();
            tabs.push(json!({
                "index": i,
                "url": p.url(),
                "title": title,
                "active": p.url() == s.page.url(),
            }));
        }
        Ok(json!({ "tabs": tabs }))
    }

    async fn switch_tab(
        &self,
        index: Option<usize>,
        url_contains: Option<&str>,
    ) -> Result<Value, CharlotteError> {
        self.switch_tab_impl(index, url_contains).await
    }

    async fn evaluate_js(&self, script: &str, arg: Option<Value>) -> Result<Value, CharlotteError> {
        let s = script.trim();
        if s.is_empty() {
            return Err(CharlotteError::msg("script must not be empty"));
        }
        let mut guard = self.inner.lock().await;
        let state = guard.as_mut().ok_or(CharlotteError::Closed)?;
        let value = if let Some(arg) = arg {
            state.page.evaluate::<Value, Value>(s, Some(&arg)).await?
        } else {
            state.page.evaluate::<(), Value>(s, None).await?
        };
        Ok(json!({
            "ok": true,
            "value": value,
        }))
    }

    async fn cdp_call(&self, method: &str, params: Option<Value>) -> Result<Value, CharlotteError> {
        self.cdp_call_impl(method, params).await
    }

    async fn network_requests(&self, limit: usize) -> Result<Value, CharlotteError> {
        self.network_requests_impl(limit).await
    }

    async fn console_messages(&self, limit: usize) -> Result<Value, CharlotteError> {
        self.console_messages_impl(limit).await
    }

    async fn max_text_chars_limit(&self) -> Result<usize, CharlotteError> {
        let guard = self.inner.lock().await;
        let s = guard.as_ref().ok_or(CharlotteError::Closed)?;
        Ok(s.config.max_text_chars)
    }

    async fn max_markdown_chars_limit(&self) -> Result<usize, CharlotteError> {
        let guard = self.inner.lock().await;
        let s = guard.as_ref().ok_or(CharlotteError::Closed)?;
        Ok(s.config.max_markdown_chars)
    }

    async fn max_html_bytes_limit(&self) -> Result<usize, CharlotteError> {
        let guard = self.inner.lock().await;
        let s = guard.as_ref().ok_or(CharlotteError::Closed)?;
        Ok(s.config.max_html_bytes)
    }

    async fn scrape_isolated(
        &self,
        url: &str,
        options: NavigateOptions,
        focus: Option<&str>,
        max_html_bytes: usize,
        max_markdown_chars: usize,
    ) -> Result<Value, CharlotteError> {
        self.scrape_isolated_impl(url, options, focus, max_html_bytes, max_markdown_chars)
            .await
    }
}
