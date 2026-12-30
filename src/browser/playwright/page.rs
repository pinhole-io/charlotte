use super::ddg::DDG_EVAL_TIMEOUT;
use super::network::install_network_policy;
use super::*;

pub(super) async fn acquire_default_context_page(
    context: &BrowserContext,
) -> Result<Page, CharlotteError> {
    tokio::task::yield_now().await;
    if let Some(page) = context_pages(context).into_iter().next() {
        let _ = page.main_frame().await;
        return Ok(page);
    }
    Ok(context.new_page().await?)
}

pub(super) async fn configure_context(
    context: &BrowserContext,
    config: &BrowserConfig,
) -> Result<(), CharlotteError> {
    // playwright-rs 0.10 implements context/page timeout setters by sending
    // `setDefaultNavigationTimeoutNoReply`, which the bundled 1.58.2 driver
    // does not define. Every Charlotte navigation already passes
    // `config.navigation_timeout` on `goto`.
    if matches!(config.automation_profile, AutomationProfile::Stealth) {
        context.add_init_script(STEALTH_INIT_SCRIPT).await?;
    }
    context.add_init_script(CONSOLE_CAPTURE_INIT_SCRIPT).await?;
    if config.url_policy.block_private_ips {
        context
            .add_init_script(ACTIVE_NETWORK_GUARD_INIT_SCRIPT)
            .await?;
    }
    install_network_policy(
        context,
        config.block_trackers_and_ads,
        config.block_fonts,
        config.url_policy.clone(),
    )
    .await
}

pub(super) async fn markdown_from_page(
    page: &Page,
    focus: Option<&str>,
    max_html_bytes: usize,
    max_markdown_chars: usize,
) -> Result<Value, CharlotteError> {
    let url = page.url();
    let snapshot: serde_json::Value = page
        .evaluate(
            "() => ({ body: document.body ? document.body.outerHTML : '', title: document.title || null })",
            None::<&()>,
        )
        .await?;
    let body_html = snapshot.get("body").and_then(|v| v.as_str()).unwrap_or("");
    let title = snapshot.get("title").and_then(|v| v.as_str());
    let result =
        body_html_to_markdown(body_html, title, focus, max_html_bytes, max_markdown_chars)?;
    let mut out = json!({
        "url": url,
        "title": result.title,
        "markdown": result.markdown,
        "truncated": result.truncated,
        "max_markdown_chars": max_markdown_chars,
        "max_html_bytes": max_html_bytes,
        "cleanup": result.cleanup.to_json(),
    });
    let out_title = out.get("title").and_then(|v| v.as_str());
    let out_markdown = out.get("markdown").and_then(|v| v.as_str()).unwrap_or("");
    if let Some(reason) = detect_block_page(out_title, out_markdown) {
        out["blocked"] = json!(true);
        out["blocked_reason"] = json!(reason);
    }
    Ok(out)
}

pub(super) async fn scrape_page(
    page: &Page,
    url: &str,
    options: NavigateOptions,
    timeout: Duration,
    focus: Option<&str>,
    max_html_bytes: usize,
    max_markdown_chars: usize,
) -> Result<Value, CharlotteError> {
    let goto_opts = GotoOptions::new()
        .timeout(timeout)
        .wait_until(options.wait_until);
    let resp = page.goto(url, Some(goto_opts)).await?;
    if let Some(sel) = optional_css_selector(options.wait_for_selector.as_deref()) {
        let loc = page.locator(sel).await;
        loc.wait_for(Some(
            WaitForOptions::builder()
                .timeout(options.wait_for_selector_timeout_ms)
                .build(),
        ))
        .await?;
    }
    let (status, final_url, ok) = match &resp {
        Some(r) => (Some(r.status()), r.url().to_string(), r.ok()),
        None => (None, page.url(), true),
    };
    if !ok {
        return Ok(json!({
            "url": url,
            "ok": false,
            "error": "navigate_not_ok",
            "requested_url": url,
            "final_url": final_url,
            "status": status,
        }));
    }
    let page_md = markdown_from_page(page, focus, max_html_bytes, max_markdown_chars).await?;
    Ok(json!({
        "url": url,
        "ok": true,
        "requested_url": url,
        "final_url": final_url,
        "status": status,
        "title": page_md.get("title").cloned().unwrap_or(Value::Null),
        "markdown": page_md.get("markdown").cloned().unwrap_or_else(|| json!("")),
        "truncated": page_md.get("truncated").cloned().unwrap_or(json!(false)),
        "blocked": page_md.get("blocked").cloned().unwrap_or(json!(false)),
        "blocked_reason": page_md.get("blocked_reason").cloned().unwrap_or(Value::Null),
    }))
}

/// Returns `None` if `sel` is missing, empty, or whitespace-only so Playwright never receives `""`.
pub(super) fn optional_css_selector(sel: Option<&str>) -> Option<&str> {
    let s = sel?;
    let t = s.trim();
    if t.is_empty() { None } else { Some(t) }
}

pub(super) fn set_active_page(session: &mut BrowserSession, page: Page) {
    session.page = page;
    session.cdp_session = None;
    session.cdp_session_page_url = None;
}

pub(super) fn cdp_session_matches_active_page(
    cached_page_url: Option<&str>,
    active_page_url: &str,
) -> bool {
    cached_page_url == Some(active_page_url)
}

pub(super) async fn ensure_cdp_session_for_active_page(
    session: &mut BrowserSession,
) -> Result<CDPSession, CharlotteError> {
    let active_page_url = session.page.url();
    if cdp_session_matches_active_page(session.cdp_session_page_url.as_deref(), &active_page_url)
        && let Some(existing) = session.cdp_session.clone()
    {
        return Ok(existing);
    }
    session.cdp_session = None;
    session.cdp_session_page_url = None;
    let created = session.context.new_cdp_session(&session.page).await?;
    session.cdp_session = Some(created.clone());
    session.cdp_session_page_url = Some(active_page_url);
    Ok(created)
}

pub(super) fn chromium_performance_args() -> Vec<String> {
    vec![
        "--disable-dev-shm-usage".to_string(),
        "--mute-audio".to_string(),
    ]
}

pub(super) async fn scrape_page_in_context(
    context: &BrowserContext,
    config: &BrowserConfig,
    url: &str,
    options: NavigateOptions,
    focus: Option<&str>,
    max_html_bytes: usize,
    max_markdown_chars: usize,
) -> Result<Value, CharlotteError> {
    configure_context(context, config).await?;
    let page = context.new_page().await?;
    let timeout = options.timeout.unwrap_or(config.navigation_timeout);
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

pub(super) fn map_scrape_failure(browser: &Browser, error: CharlotteError) -> FreshScrapeError {
    if browser.is_connected() {
        FreshScrapeError::Failed(error)
    } else {
        FreshScrapeError::Disconnected
    }
}

pub(super) async fn ddg_page_snapshot(page: &Page) -> Option<(Option<String>, String)> {
    let snapshot = tokio::time::timeout(
        DDG_EVAL_TIMEOUT,
        page.evaluate::<(), Value>(
            r#"() => ({
                title: document.title || '',
                text: (document.body && document.body.innerText) ? document.body.innerText : ''
            })"#,
            None,
        ),
    )
    .await
    .ok()?
    .ok()?;
    let title = snapshot
        .get("title")
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .filter(|s| !s.is_empty());
    let text = snapshot
        .get("text")
        .and_then(|v| v.as_str())
        .unwrap_or_default()
        .to_string();
    Some((title, text))
}
