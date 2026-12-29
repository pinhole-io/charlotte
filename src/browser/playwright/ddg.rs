use super::launch_attach::DdgParseOutcome;
use super::page::ddg_page_snapshot;
use super::*;

pub(super) const DDG_EVAL_TIMEOUT: Duration = Duration::from_secs(15);

pub(super) const DDG_POLL: Duration = Duration::from_millis(400);

pub(super) const DDG_NO_RESULT_ROWS_GIVE_UP: Duration = Duration::from_secs(45);

pub(super) const DDG_STALE_ROWS_GIVE_UP: Duration = Duration::from_secs(45);

pub(super) fn web_search_cooldown_remaining(
    last_at: Option<Instant>,
    cooldown: Duration,
) -> Duration {
    if cooldown.is_zero() {
        return Duration::ZERO;
    }
    let Some(last_at) = last_at else {
        return Duration::ZERO;
    };
    cooldown.saturating_sub(last_at.elapsed())
}

/// Parse DuckDuckGo HTML result rows (`div.result`, `a.result__a`, `a.result__snippet`).
///
/// Important: `playwright-rs` hardcodes a 30s timeout on locator helpers, so this scrapes in-page.
pub(super) async fn parse_ddg_results(
    page: &Page,
    max: usize,
    wait_budget: Duration,
) -> Result<DdgParseOutcome, CharlotteError> {
    let deadline = Instant::now() + wait_budget;
    let no_rows_deadline = Instant::now() + DDG_NO_RESULT_ROWS_GIVE_UP.min(wait_budget);
    let mut stale_rows_since: Option<Instant> = None;

    loop {
        if Instant::now() > deadline {
            return Ok(DdgParseOutcome {
                results: Vec::new(),
                blocked_reason: None,
                warning: Some("ddg_parse_timeout"),
            });
        }

        let page_url = page.url();
        if let Some((title, text)) = ddg_page_snapshot(page).await
            && let Some(reason) =
                detect_block_page_with_url(title.as_deref(), &text, Some(&page_url))
        {
            return Ok(DdgParseOutcome {
                results: Vec::new(),
                blocked_reason: Some(reason),
                warning: None,
            });
        }

        let n = ddg_result_row_count(page).await.unwrap_or(0);

        if n == 0 && Instant::now() > no_rows_deadline {
            return Ok(DdgParseOutcome {
                results: Vec::new(),
                blocked_reason: None,
                warning: Some("ddg_no_result_rows"),
            });
        }

        let rows = ddg_scrape_evaluate(page, max).await?;
        if !rows.is_empty() {
            return Ok(DdgParseOutcome {
                results: rows,
                blocked_reason: None,
                warning: None,
            });
        }

        if n > 0 {
            let started = stale_rows_since.get_or_insert_with(Instant::now);
            if started.elapsed() >= DDG_STALE_ROWS_GIVE_UP.min(wait_budget) {
                return Ok(DdgParseOutcome {
                    results: Vec::new(),
                    blocked_reason: None,
                    warning: Some("ddg_stale_result_rows"),
                });
            }
        } else {
            stale_rows_since = None;
        }

        tokio::time::sleep(DDG_POLL).await;
    }
}

pub(super) async fn ddg_result_row_count(page: &Page) -> Option<usize> {
    let value = tokio::time::timeout(
        DDG_EVAL_TIMEOUT,
        page.evaluate::<(), Value>("() => document.querySelectorAll('div.result').length", None),
    )
    .await
    .ok()?
    .ok()?;
    json_value_as_usize(&value)
}

/// Read DDG result rows in the browser context (no per-field Playwright 30s locator cap).
pub(super) async fn ddg_scrape_evaluate(
    page: &Page,
    max: usize,
) -> Result<Vec<Value>, CharlotteError> {
    const SCRAPER: &str = r#"(max) => {
        const lim = Math.min(Math.max(1, Number(max) || 8), 20);
        const rows = [...document.querySelectorAll('div.result')].slice(0, lim);
        const out = [];
        for (const row of rows) {
            const a = row.querySelector('a.result__a');
            const sn = row.querySelector('a.result__snippet');
            const title = (a && a.innerText) ? a.innerText.trim() : '';
            const url = (a && a.getAttribute('href')) ? a.getAttribute('href') : '';
            const snippet = (sn && sn.textContent) ? sn.textContent.trim() : '';
            if (url || title) {
                out.push({ title, url: url || '', snippet: snippet || '' });
            }
        }
        return out;
    }"#;

    let raw = tokio::time::timeout(
        DDG_EVAL_TIMEOUT,
        page.evaluate::<_, Value>(SCRAPER, Some(&max)),
    )
    .await
    .map_err(|_| CharlotteError::msg("timed out scraping DuckDuckGo result rows"))?
    .unwrap_or(Value::Array(vec![]));
    Ok(raw.as_array().cloned().unwrap_or_default())
}

pub(super) fn json_value_as_usize(v: &Value) -> Option<usize> {
    v.as_u64()
        .map(|n| n as usize)
        .or_else(|| v.as_i64().and_then(|n| (n >= 0).then_some(n as usize)))
        .or_else(|| v.as_f64().map(|n| n as usize))
        .or_else(|| v.get("n").and_then(|n| n.as_u64()).map(|n| n as usize))
}
