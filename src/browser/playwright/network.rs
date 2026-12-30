use super::*;

pub(super) async fn install_network_policy(
    context: &BrowserContext,
    block_trackers: bool,
    block_fonts: bool,
    url_policy: super::super::url_policy::UrlPolicy,
) -> Result<(), CharlotteError> {
    context
        .route("**/*", move |route| {
            let block_trackers = block_trackers;
            let block_fonts = block_fonts;
            let url_policy = url_policy.clone();
            async move {
                let req = route.request();
                let url = req.url();
                let rt = req.resource_type();
                if url_policy.check_resolved(url).await.is_err() {
                    return finish_route(route.abort(Some("blockedbyclient")).await);
                }
                if block_trackers && blocklist::url_looks_like_tracker_or_ad(url) {
                    return finish_route(route.abort(Some("blockedbyclient")).await);
                }
                if block_fonts && rt == "font" {
                    return finish_route(route.abort(Some("blockedbyclient")).await);
                }
                finish_route(route.continue_(None).await)
            }
        })
        .await?;
    Ok(())
}

pub(super) async fn install_network_observers(
    page: &Page,
    events: Arc<Mutex<VecDeque<Value>>>,
) -> Result<(), CharlotteError> {
    let req_events = Arc::clone(&events);
    page.on_request(move |req| {
        let req_events = Arc::clone(&req_events);
        async move {
            push_network_event(
                &req_events,
                json!({
                    "kind": "request",
                    "url": req.url(),
                    "method": req.method(),
                    "resource_type": req.resource_type(),
                    "failure": req.failure(),
                }),
            )
            .await;
            Ok(())
        }
    })
    .await?;

    let resp_events = Arc::clone(&events);
    page.on_response(move |resp| {
        let resp_events = Arc::clone(&resp_events);
        async move {
            push_network_event(
                &resp_events,
                json!({
                    "kind": "response",
                    "url": resp.url(),
                    "status": resp.status(),
                    "ok": (200..400).contains(&resp.status()),
                }),
            )
            .await;
            Ok(())
        }
    })
    .await?;

    let fail_events = Arc::clone(&events);
    page.on_request_failed(move |req| {
        let fail_events = Arc::clone(&fail_events);
        async move {
            push_network_event(
                &fail_events,
                json!({
                    "kind": "request_failed",
                    "url": req.url(),
                    "method": req.method(),
                    "failure": req.failure(),
                }),
            )
            .await;
            Ok(())
        }
    })
    .await?;
    Ok(())
}

pub(super) async fn push_network_event(events: &Arc<Mutex<VecDeque<Value>>>, row: Value) {
    let mut guard = events.lock().await;
    push_bounded(&mut guard, row, 500);
}

pub(super) fn push_bounded(buf: &mut VecDeque<Value>, row: Value, cap: usize) {
    buf.push_back(row);
    if cap == 0 {
        buf.clear();
        return;
    }
    if buf.len() > cap {
        let drain = buf.len() - cap;
        buf.drain(..drain);
    }
}

pub(super) fn build_search_url(template: &str, query: &str) -> String {
    let enc = urlencoding::encode(query);
    template.replace("{query}", enc.as_ref())
}

pub(super) fn truncate_chars(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        return s.to_string();
    }
    s.chars().take(max).collect::<String>()
}

/// Read visible text for `sel` via in-page `querySelector` (no Playwright 30s locator wait).
pub(super) async fn evaluate_selector_inner_text(
    page: &Page,
    sel: &str,
) -> Result<String, CharlotteError> {
    let arg = json!({ "sel": sel });
    let value: Option<String> = page
        .evaluate(
            r#"(arg) => {
                const el = document.querySelector(arg.sel);
                if (!el) return null;
                return (el.innerText || "").trim();
            }"#,
            Some(&arg),
        )
        .await?;
    value.ok_or_else(|| CharlotteError::msg(format!("selector not found on page: {sel}")))
}

pub(super) fn same_origin(a: &str, b: &str) -> bool {
    let Ok(ua) = Url::parse(a) else {
        return false;
    };
    let Ok(ub) = Url::parse(b) else {
        return false;
    };
    same_origin_urls(&ua, &ub)
}

pub(super) fn same_canonical_origin(allowed: &str, current: &Url) -> bool {
    let Ok(allowed) = Url::parse(allowed) else {
        return false;
    };
    same_origin_urls(&allowed, current)
}

pub(super) fn same_origin_urls(a: &Url, b: &Url) -> bool {
    a.scheme() == b.scheme()
        && canonical_host(a) == canonical_host(b)
        && a.port_or_known_default() == b.port_or_known_default()
}

pub(super) fn canonical_host(url: &Url) -> Option<String> {
    let host = url.host_str()?.trim_end_matches('.').to_ascii_lowercase();
    (!host.is_empty()).then_some(host)
}

pub(super) fn redirect_changed(requested_url: &str, final_url: &str) -> bool {
    let requested = normalize_redirect_compare_url(requested_url);
    let final_u = normalize_redirect_compare_url(final_url);
    match (requested, final_u) {
        (Some(a), Some(b)) => a != b,
        _ => requested_url != final_url,
    }
}

pub(super) fn normalize_redirect_compare_url(raw: &str) -> Option<String> {
    let mut url = url::Url::parse(raw).ok()?;
    url.set_fragment(None);
    Some(url.to_string())
}

pub(super) fn is_denied_cdp_method(method: &str) -> bool {
    const DENIED_PREFIXES: &[&str] = &[
        "Browser.close",
        "Browser.crash",
        "Browser.crashGpuProcess",
        "Target.",
        "Storage.",
        "Cookie.",
        "Network.setCookie",
        "Network.setCookies",
        "Network.deleteCookies",
        "Browser.setPermission",
        "Browser.grantPermissions",
        "Browser.resetPermissions",
        "Page.setDownloadBehavior",
        "DOM.setFileInputFiles",
        "SystemInfo.",
    ];
    DENIED_PREFIXES.iter().any(|p| method.starts_with(p))
}

pub(crate) fn resolve_href(base_url: &str, href: &str) -> String {
    url::Url::parse(base_url)
        .and_then(|b| b.join(href))
        .map(|u| u.to_string())
        .unwrap_or_else(|_| href.to_string())
}

/// Completes a route action, treating a closed page/context as success.
///
/// Scrapes close the page as soon as navigation finishes. In-flight handlers
/// can still be waiting on DNS; aborting or continuing after that close is
/// expected and should not surface as a warning.
fn finish_route(result: Result<(), playwright_rs::Error>) -> Result<(), playwright_rs::Error> {
    match result {
        Ok(()) => Ok(()),
        Err(err) if is_target_closed_error(&err) => Ok(()),
        Err(err) => Err(err),
    }
}

fn is_target_closed_error(err: &playwright_rs::Error) -> bool {
    let msg = err.to_string().to_ascii_lowercase();
    msg.contains("target page, context or browser has been closed")
        || msg.contains("target closed")
}

#[cfg(test)]
mod tests {
    use super::is_target_closed_error;

    #[test]
    fn closed_target_protocol_errors_are_recognized() {
        let err = playwright_rs::Error::ProtocolError(
            "Target page, context or browser has been closed".into(),
        );
        assert!(is_target_closed_error(&err));
    }

    #[test]
    fn unrelated_protocol_errors_are_not_treated_as_closed() {
        let err = playwright_rs::Error::ProtocolError("net::ERR_FAILED".into());
        assert!(!is_target_closed_error(&err));
    }
}
