use super::*;

impl PlaywrightBackend {
    pub(super) async fn close_impl(&self) -> Result<(), CharlotteError> {
        let mut guard = self.inner.lock().await;
        if let Some(s) = guard.take() {
            match s.owner {
                Some(BrowserOwner {
                    playwright,
                    browser: Some(browser),
                }) => {
                    let browser_result = browser.close().await.map_err(CharlotteError::from);
                    let driver_result = playwright.shutdown().await.map_err(CharlotteError::from);
                    browser_result?;
                    driver_result?;
                }
                Some(BrowserOwner {
                    playwright,
                    browser: None,
                }) => {
                    let context_result = if s.owns_context {
                        let _ = s.context.unroute_all(None).await;
                        s.context.close().await.map_err(CharlotteError::from)
                    } else {
                        Ok(())
                    };
                    let driver_result = playwright.shutdown().await.map_err(CharlotteError::from);
                    context_result?;
                    driver_result?;
                }
                None => {
                    if s.owns_context {
                        let _ = s.context.unroute_all(None).await;
                        s.context.close().await?;
                    }
                }
            }
        }
        Ok(())
    }

    pub(super) async fn navigate_with_options_impl(
        &self,
        url: &str,
        options: NavigateOptions,
    ) -> Result<Value, CharlotteError> {
        self.enforce_url_policy(url).await?;
        let mut guard = self.inner.lock().await;
        let s = guard.as_mut().ok_or(CharlotteError::Closed)?;
        let timeout = options.timeout.unwrap_or(s.config.navigation_timeout);
        let goto_opts = GotoOptions::new()
            .timeout(timeout)
            .wait_until(options.wait_until);
        let resp = s.page.goto(url, Some(goto_opts)).await?;
        if let Some(sel) = optional_css_selector(options.wait_for_selector.as_deref()) {
            let loc = s.page.locator(sel).await;
            loc.wait_for(Some(
                WaitForOptions::builder()
                    .timeout(options.wait_for_selector_timeout_ms)
                    .build(),
            ))
            .await?;
        }
        let (status, final_url, ok) = match &resp {
            Some(r) => (Some(r.status()), r.url().to_string(), r.ok()),
            None => (None, s.page.url(), true),
        };
        let redirected = redirect_changed(url, &final_url);
        Ok(json!({
            "requested_url": url,
            "url": final_url,
            "status": status,
            "ok": ok,
            "redirected": redirected,
        }))
    }

    pub(super) async fn web_search_impl(
        &self,
        query: &str,
        max_results: usize,
    ) -> Result<Value, CharlotteError> {
        let max_results = max_results.clamp(1, 20);
        let mut guard = self.inner.lock().await;
        let s = guard.as_mut().ok_or(CharlotteError::Closed)?;
        let search_url = build_search_url(&s.config.search_url_template, query);
        drop(guard);
        self.enforce_url_policy(&search_url).await?;
        let cooldown_wait = {
            let guard = self.inner.lock().await;
            let s = guard.as_ref().ok_or(CharlotteError::Closed)?;
            web_search_cooldown_remaining(s.last_web_search_at, s.config.web_search_cooldown)
        };
        if !cooldown_wait.is_zero() {
            tracing::debug!(wait_ms = cooldown_wait.as_millis(), "web_search cooldown");
            tokio::time::sleep(cooldown_wait).await;
        }
        let mut guard = self.inner.lock().await;
        let s = guard.as_mut().ok_or(CharlotteError::Closed)?;
        s.last_web_search_at = Some(Instant::now());
        let opts = GotoOptions::new()
            .timeout(s.config.navigation_timeout)
            .wait_until(WaitUntil::Load);
        s.page.goto(&search_url, Some(opts)).await?;
        let outcome =
            parse_ddg_results(&s.page, max_results, s.config.web_search_action_timeout).await?;
        let mut out = json!({
            "search_url": search_url,
            "results": outcome.results,
        });
        if let Some(reason) = outcome.blocked_reason {
            out["blocked"] = json!(true);
            out["blocked_reason"] = json!(reason);
        }
        if let Some(warning) = outcome.warning {
            out["warning"] = json!(warning);
        }
        Ok(out)
    }

    pub(super) async fn page_content_with_max_chars_impl(
        &self,
        selector: Option<&str>,
        max_chars: usize,
    ) -> Result<Value, CharlotteError> {
        let selector = optional_css_selector(selector);
        let mut guard = self.inner.lock().await;
        let s = guard.as_mut().ok_or(CharlotteError::Closed)?;
        let text = if let Some(sel) = selector {
            evaluate_selector_inner_text(&s.page, sel).await?
        } else {
            let body = s.page.locator("body").await;
            body.inner_text().await?
        };
        let page_title: Option<String> = s
            .page
            .evaluate("() => document.title || ''", None::<&()>)
            .await
            .ok();
        let truncated = truncate_chars(&text, max_chars);
        let mut out = json!({
            "text": truncated,
            "truncated": truncated.chars().count() < text.chars().count(),
            "max_chars": max_chars,
        });
        if let Some(reason) = detect_block_page_with_url(page_title.as_deref(), &text, None) {
            out["blocked"] = json!(true);
            out["blocked_reason"] = json!(reason);
        }
        if let Some(sel) = selector {
            out["selector"] = json!(sel);
        }
        Ok(out)
    }

    pub(super) async fn list_links_impl(
        &self,
        selector: Option<&str>,
        limit: usize,
        same_origin_only: bool,
    ) -> Result<Value, CharlotteError> {
        let limit = limit.clamp(1, 200);
        let mut guard = self.inner.lock().await;
        let s = guard.as_mut().ok_or(CharlotteError::Closed)?;
        let page_url = s.page.url();
        let root = optional_css_selector(selector);
        let base_sel = root
            .map(|sel| format!("{sel} a[href]"))
            .unwrap_or_else(|| "a[href]".to_string());
        let loc = s.page.locator(&base_sel).await;
        let links = loc.all().await?;
        let mut out = Vec::new();
        for link in links.into_iter().take(limit) {
            let href = match link.get_attribute("href").await? {
                Some(h) if !h.is_empty() => h,
                _ => continue,
            };
            if same_origin_only {
                let full = resolve_href(&page_url, &href);
                if !same_origin(&page_url, &full) {
                    continue;
                }
            }
            let text = link
                .inner_text()
                .await
                .unwrap_or_default()
                .trim()
                .to_string();
            out.push(json!({ "href": href, "text": text }));
        }
        Ok(json!({ "links": out }))
    }

    pub(super) async fn scrape_isolated_impl(
        &self,
        url: &str,
        options: NavigateOptions,
        focus: Option<&str>,
        max_html_bytes: usize,
        max_markdown_chars: usize,
    ) -> Result<Value, CharlotteError> {
        self.enforce_url_policy(url).await?;
        let (context, default_timeout) = {
            let guard = self.inner.lock().await;
            let s = guard.as_ref().ok_or(CharlotteError::Closed)?;
            (s.context.clone(), s.config.navigation_timeout)
        };
        let page = context.new_page().await?;
        let timeout = options.timeout.unwrap_or(default_timeout);
        let wall = timeout.saturating_add(Duration::from_secs(8));
        let scraped = tokio::time::timeout(
            wall,
            scrape_page(
                &page,
                url,
                options,
                timeout,
                focus,
                max_html_bytes,
                max_markdown_chars,
            ),
        )
        .await;
        let _ = page.close().await;
        match scraped {
            Ok(result) => result,
            Err(_) => Err(CharlotteError::msg(format!(
                "scrape timed out after {}ms: {url}",
                wall.as_millis()
            ))),
        }
    }
}
