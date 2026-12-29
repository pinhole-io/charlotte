use super::*;

impl PlaywrightBackend {
    pub(super) async fn scroll_by_impl(
        &self,
        delta_x: i32,
        delta_y: i32,
    ) -> Result<Value, CharlotteError> {
        let dx = clamp_scroll_delta(delta_x);
        let dy = clamp_scroll_delta(delta_y);
        let mut guard = self.inner.lock().await;
        let s = guard.as_mut().ok_or(CharlotteError::Closed)?;
        let arg = json!({ "dx": dx, "dy": dy });
        let _: bool = s
            .page
            .evaluate(
                "(arg) => { window.scrollBy(arg.dx, arg.dy); return true; }",
                Some(&arg),
            )
            .await?;
        Ok(json!({
            "ok": true,
            "scrolled": { "delta_x": dx, "delta_y": dy }
        }))
    }

    pub(super) async fn click_impl(
        &self,
        selector: &str,
        timeout_ms: Option<f64>,
    ) -> Result<Value, CharlotteError> {
        let sel = selector.trim();
        if sel.is_empty() {
            return Err(CharlotteError::msg("selector must not be empty"));
        }
        let mut guard = self.inner.lock().await;
        let s = guard.as_mut().ok_or(CharlotteError::Closed)?;
        let loc = s.page.locator(sel).await;
        if let Some(ms) = timeout_ms {
            loc.wait_for(Some(WaitForOptions::builder().timeout(ms).build()))
                .await?;
        }
        loc.click(None).await?;
        Ok(json!({ "ok": true, "selector": sel }))
    }

    pub(super) async fn type_text_impl(
        &self,
        selector: &str,
        text: &str,
        delay_ms: Option<f64>,
    ) -> Result<Value, CharlotteError> {
        let sel = selector.trim();
        if sel.is_empty() {
            return Err(CharlotteError::msg("selector must not be empty"));
        }
        let mut guard = self.inner.lock().await;
        let s = guard.as_mut().ok_or(CharlotteError::Closed)?;
        let loc = s.page.locator(sel).await;
        loc.focus().await?;
        if let Some(delay) = delay_ms {
            let opts = playwright_rs::PressSequentiallyOptions::builder()
                .delay(delay.max(0.0))
                .build();
            loc.press_sequentially(text, Some(opts)).await?;
        } else {
            loc.press_sequentially(text, None).await?;
        }
        Ok(json!({
            "ok": true,
            "selector": sel,
            "chars": text.chars().count(),
        }))
    }

    pub(super) async fn type_secret_impl(
        &self,
        selector: &str,
        text: &str,
        allowed_origins: &[String],
    ) -> Result<Value, CharlotteError> {
        let sel = selector.trim();
        if sel.is_empty() || allowed_origins.is_empty() {
            return Err(CharlotteError::msg(
                "credential selector or origin is invalid",
            ));
        }
        let mut guard = self.inner.lock().await;
        let state = guard.as_mut().ok_or(CharlotteError::Closed)?;
        let expected_url = state.page.url();
        let current_url =
            Url::parse(&expected_url).map_err(|_| CharlotteError::msg("page URL is invalid"))?;
        if !allowed_origins
            .iter()
            .any(|origin| same_canonical_origin(origin, &current_url))
        {
            return Err(CharlotteError::msg(
                "credential origin changed before typing",
            ));
        }
        let locator = state.page.locator(sel).await;
        let accepted = locator
            .evaluate::<bool, _>(
                TYPE_SECRET_JS,
                Some(json!({
                    "value": text,
                    "expectedUrl": expected_url,
                })),
            )
            .await?;
        if !accepted {
            return Err(CharlotteError::msg(
                "credential origin or target changed before typing",
            ));
        }
        Ok(json!({
            "ok": true,
            "selector": sel,
            "chars": text.chars().count(),
        }))
    }

    pub(super) async fn fill_impl(
        &self,
        selector: &str,
        text: &str,
    ) -> Result<Value, CharlotteError> {
        let sel = selector.trim();
        if sel.is_empty() {
            return Err(CharlotteError::msg("selector must not be empty"));
        }
        let mut guard = self.inner.lock().await;
        let s = guard.as_mut().ok_or(CharlotteError::Closed)?;
        let loc = s.page.locator(sel).await;
        loc.fill(text, None).await?;
        Ok(json!({
            "ok": true,
            "selector": sel,
            "chars": text.chars().count(),
        }))
    }

    pub(super) async fn select_option_impl(
        &self,
        selector: &str,
        value: Option<&str>,
        label: Option<&str>,
        index: Option<usize>,
    ) -> Result<Value, CharlotteError> {
        let sel = selector.trim();
        if sel.is_empty() {
            return Err(CharlotteError::msg("selector must not be empty"));
        }
        let choice = if let Some(v) = value.map(str::trim).filter(|v| !v.is_empty()) {
            SelectOption::Value(v.to_string())
        } else if let Some(l) = label.map(str::trim).filter(|l| !l.is_empty()) {
            SelectOption::Label(l.to_string())
        } else if let Some(i) = index {
            SelectOption::Index(i)
        } else {
            return Err(CharlotteError::msg(
                "select_option requires one of value, label, or index",
            ));
        };
        let mut guard = self.inner.lock().await;
        let s = guard.as_mut().ok_or(CharlotteError::Closed)?;
        let loc = s.page.locator(sel).await;
        let selected = loc.select_option(choice, None).await?;
        Ok(json!({
            "ok": true,
            "selector": sel,
            "selected": selected,
        }))
    }

    pub(super) async fn wait_for_selector_impl(
        &self,
        selector: &str,
        timeout_ms: Option<f64>,
    ) -> Result<Value, CharlotteError> {
        let sel = selector.trim();
        if sel.is_empty() {
            return Err(CharlotteError::msg("selector must not be empty"));
        }
        let mut guard = self.inner.lock().await;
        let s = guard.as_mut().ok_or(CharlotteError::Closed)?;
        let loc = s.page.locator(sel).await;
        let opts = timeout_ms.map(|ms| WaitForOptions::builder().timeout(ms).build());
        loc.wait_for(opts).await?;
        Ok(json!({
            "ok": true,
            "selector": sel,
            "timeout_ms": timeout_ms,
        }))
    }

    pub(super) async fn screenshot_impl(&self, full_page: bool) -> Result<Value, CharlotteError> {
        let mut guard = self.inner.lock().await;
        let s = guard.as_mut().ok_or(CharlotteError::Closed)?;
        match s
            .page
            .screenshot(Some(
                ScreenshotOptions::builder().full_page(full_page).build(),
            ))
            .await
        {
            Ok(bytes) => Ok(screenshot_json_from_bytes(&bytes)),
            Err(e) if self.backend_id == "obscura-cdp" && screenshot_unsupported(&e) => {
                let page = s.page.clone();
                drop(guard);
                screenshot_via_dom_render(&page, full_page).await
            }
            Err(e) => Err(CharlotteError::Playwright(e)),
        }
    }

    pub(super) async fn switch_tab_impl(
        &self,
        index: Option<usize>,
        url_contains: Option<&str>,
    ) -> Result<Value, CharlotteError> {
        let mut guard = self.inner.lock().await;
        let s = guard.as_mut().ok_or(CharlotteError::Closed)?;
        let pages = context_pages(&s.context);
        let target = if let Some(i) = index {
            pages.get(i).cloned()
        } else if let Some(fragment) = url_contains.map(str::trim).filter(|f| !f.is_empty()) {
            pages.into_iter().find(|p| p.url().contains(fragment))
        } else {
            None
        }
        .ok_or_else(|| CharlotteError::msg("no tab matched index/url_contains"))?;
        set_active_page(s, target.clone());
        Ok(json!({
            "ok": true,
            "url": target.url(),
            "title": target.title().await.unwrap_or_default(),
        }))
    }

    pub(super) async fn cdp_call_impl(
        &self,
        method: &str,
        params: Option<Value>,
    ) -> Result<Value, CharlotteError> {
        let m = method.trim();
        if m.is_empty() {
            return Err(CharlotteError::msg("method must not be empty"));
        }
        if self.backend_id == "obscura-cdp" {
            return Ok(json!({
                "ok": false,
                "error": "cdp_unsupported_backend",
                "backend": self.backend_id,
                "method": m,
                "reason": "Playwright newCDPSession over connect_over_cdp crashes for this backend (Duplicate target).",
                "hint": "Use eval_js for page-scoped reads/actions, or run cdp only with CHARLOTTE_BROWSER_BACKEND=playwright.",
                "advice": "use_eval_js_or_switch_backend",
            }));
        }
        if is_denied_cdp_method(m) {
            return Ok(json!({
                "ok": false,
                "error": "cdp_method_denied",
                "method": m,
                "reason": "method category denied by default safety policy",
            }));
        }

        let mut guard = self.inner.lock().await;
        let s = guard.as_mut().ok_or(CharlotteError::Closed)?;
        let session = ensure_cdp_session_for_active_page(s).await?;
        let result = session.send(m, params).await?;
        Ok(json!({
            "ok": true,
            "method": m,
            "result": result,
        }))
    }

    pub(super) async fn network_requests_impl(
        &self,
        limit: usize,
    ) -> Result<Value, CharlotteError> {
        let lim = limit.clamp(1, 500);
        let guard = self.inner.lock().await;
        let s = guard.as_ref().ok_or(CharlotteError::Closed)?;
        let events = s.network_events.lock().await;
        let rows = events
            .iter()
            .rev()
            .take(lim)
            .cloned()
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect::<Vec<_>>();
        Ok(json!({
            "ok": true,
            "count": rows.len(),
            "events": rows,
        }))
    }

    pub(super) async fn console_messages_impl(
        &self,
        limit: usize,
    ) -> Result<Value, CharlotteError> {
        let lim = limit.clamp(1, 500);
        let mut guard = self.inner.lock().await;
        let s = guard.as_mut().ok_or(CharlotteError::Closed)?;
        let raw: Value = s
            .page
            .evaluate(
                "(arg) => (window.__charlotteConsoleBuffer || []).slice(-arg.limit)",
                Some(&json!({"limit": lim})),
            )
            .await
            .unwrap_or_else(|_| json!([]));
        Ok(json!({
            "ok": true,
            "count": raw.as_array().map_or(0, |a| a.len()),
            "messages": raw,
        }))
    }
}
