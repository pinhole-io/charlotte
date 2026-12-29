use super::{
    PlaywrightBackend, cdp_session_matches_active_page, is_denied_cdp_method,
    optional_css_selector, push_bounded, same_origin, web_search_cooldown_remaining,
};
use crate::browser::backend::BrowserBackend;
use serde_json::json;
use std::collections::VecDeque;
use std::time::{Duration, Instant};
use tokio::sync::Mutex;

#[test]
fn none_empty_and_whitespace_are_omitted() {
    assert_eq!(optional_css_selector(None), None);
    assert_eq!(optional_css_selector(Some("")), None);
    assert_eq!(optional_css_selector(Some("   \t  ")), None);
}

#[test]
fn trims_and_preserves_non_empty() {
    assert_eq!(optional_css_selector(Some("  body  ")), Some("body"));
    assert_eq!(optional_css_selector(Some(".item")), Some(".item"));
}

#[test]
fn origin_comparison_normalizes_a_trailing_dot() {
    assert!(same_origin(
        "https://EXAMPLE.com.:443/path",
        "https://example.com/other"
    ));
}

#[test]
fn cdp_guard_denies_sensitive_methods() {
    assert!(is_denied_cdp_method("Target.attachToTarget"));
    assert!(is_denied_cdp_method("Storage.getCookies"));
    assert!(is_denied_cdp_method("Page.setDownloadBehavior"));
}

#[test]
fn cdp_guard_allows_common_read_methods() {
    assert!(!is_denied_cdp_method("Runtime.evaluate"));
    assert!(!is_denied_cdp_method("DOM.getDocument"));
    assert!(!is_denied_cdp_method("Network.getResponseBody"));
}

#[test]
fn cdp_session_reuse_requires_matching_page_marker() {
    assert!(cdp_session_matches_active_page(
        Some("https://example.com/a"),
        "https://example.com/a"
    ));
    assert!(!cdp_session_matches_active_page(
        Some("https://example.com/a"),
        "https://example.com/b"
    ));
    assert!(!cdp_session_matches_active_page(
        None,
        "https://example.com/a"
    ));
}

#[test]
fn screenshot_unsupported_detects_capture_screenshot_errors() {
    let err = playwright_rs::Error::ProtocolError(
        "Protocol error (Page.captureScreenshot): not supported".into(),
    );
    assert!(super::screenshot_unsupported(&err));
}

#[tokio::test]
async fn obscura_backend_cdp_returns_structured_error() {
    let backend = PlaywrightBackend {
        inner: Mutex::new(None),
        backend_id: "obscura-cdp",
    };
    let out = backend
        .cdp_call("Runtime.evaluate", None)
        .await
        .expect("tool should return structured error");
    assert_eq!(out.get("ok").and_then(|v| v.as_bool()), Some(false));
    assert_eq!(
        out.get("error").and_then(|v| v.as_str()),
        Some("cdp_unsupported_backend")
    );
}

#[test]
fn push_bounded_keeps_recent_entries() {
    let mut buf = VecDeque::new();
    for i in 0..5 {
        push_bounded(&mut buf, json!({"i": i}), 3);
    }
    assert_eq!(buf.len(), 3);
    assert_eq!(buf[0]["i"], 2);
    assert_eq!(buf[2]["i"], 4);
}

#[test]
fn web_search_cooldown_waits_only_when_needed() {
    assert_eq!(
        web_search_cooldown_remaining(None, Duration::from_secs(8)),
        Duration::ZERO
    );
    let just_now = web_search_cooldown_remaining(Some(Instant::now()), Duration::from_secs(8));
    assert!(just_now >= Duration::from_secs(7) && just_now <= Duration::from_secs(8));
    assert_eq!(
        web_search_cooldown_remaining(Some(Instant::now()), Duration::ZERO),
        Duration::ZERO
    );
    let five_secs_ago = Instant::now() - Duration::from_secs(5);
    let remaining = web_search_cooldown_remaining(Some(five_secs_ago), Duration::from_secs(8));
    assert!(remaining >= Duration::from_secs(2) && remaining <= Duration::from_secs(4));
}

#[test]
fn default_context_binding_requires_opt_in_and_server_context() {
    assert!(!super::should_bind_default_context(false, false));
    assert!(!super::should_bind_default_context(false, true));
    assert!(!super::should_bind_default_context(true, false));
    assert!(super::should_bind_default_context(true, true));
}
