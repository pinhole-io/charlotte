//! HTTP `fetch` with Markdown extraction for host-selected Charlotte tools.

use async_trait::async_trait;
use serde_json::{Value, json};

use superglue::http::HttpClient;
use superglue::tools::{Tool, ToolInvokeError, ToolSpec};

use crate::browser::tool_error;
use crate::browser::url_policy::UrlPolicy;
use crate::error::CharlotteError;
use crate::ingest::markdown::{AGENT_DEFAULT_MAX_MARKDOWN_CHARS, html_to_markdown_limited};
use crate::ingest::safe_fetch::{MAX_URL_BYTES, fetch_bounded};
use crate::tools::names::FETCH;

const MAX_BODY_BYTES: usize = 10 * 1024 * 1024;

pub(crate) fn fetch_spec() -> ToolSpec {
    ToolSpec {
        name: FETCH.to_string(),
        description: Some(
            "Fetch an HTTP or HTTPS URL and return extracted Markdown for HTML, or capped plain text. \
             Prefer snippets from web_search when that tool is registered and they already answer the ask. \
             Use this when a page body is needed. Do not fetch many full pages when a few snippets are enough."
                .to_string(),
        ),
        static_tool: false,
        parameters_schema: json!({
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": MAX_URL_BYTES,
                    "description": "Absolute http or https URL"
                }
            },
            "required": ["url"],
            "additionalProperties": false
        }),
    }
}

pub(crate) struct FetchTool {
    pub(crate) http: HttpClient,
    pub(crate) policy: UrlPolicy,
}

#[async_trait]
impl Tool for FetchTool {
    fn spec(&self) -> ToolSpec {
        fetch_spec()
    }

    async fn call(&self, arguments: Value) -> Result<Value, ToolInvokeError> {
        let Some(url) = arguments.get("url").and_then(Value::as_str) else {
            return Ok(failure("invalid arguments", None));
        };
        fetch_url(&self.http, &self.policy, url)
            .await
            .map_err(tool_error)
    }
}

/// Fetch a public URL and return Markdown or capped text for the model.
pub async fn fetch_url(
    http: &HttpClient,
    policy: &UrlPolicy,
    raw_url: &str,
) -> Result<Value, CharlotteError> {
    let resp = match fetch_bounded(raw_url, policy, &http.config.user_agent, MAX_BODY_BYTES).await {
        Ok(resp) => resp,
        Err(error) => return Ok(failure(&error.message, None)),
    };
    if !(200..300).contains(&resp.status) {
        return Ok(failure("request failed", Some(resp.status)));
    }
    if looks_like_pdf(resp.content_type.as_deref(), &resp.body) {
        return Ok(json!({
            "ok": false,
            "error": "pdf_not_supported",
            "status": resp.status,
            "url": resp.final_url,
            "content_type": resp.content_type,
            "message": "URL returned a PDF document; fetch only extracts HTML and plain text. Use paper_read or parse_document instead.",
        }));
    }
    let raw = String::from_utf8_lossy(&resp.body);
    let html = looks_like_html(resp.content_type.as_deref(), &raw);
    let detect_type = if html {
        Some("text/html")
    } else {
        Some("text/plain")
    };
    let (text, truncated) = match extract_body(&resp.body, detect_type) {
        Ok(extracted) => extracted,
        Err(error) => return Ok(failure(&error.to_string(), None)),
    };
    // The stored body is markdown or plain text, not the original HTML document.
    let content_type = if html { "text/markdown" } else { "text/plain" };
    Ok(json!({
        "ok": true,
        "status": resp.status,
        "url": resp.final_url,
        "content_type": content_type,
        "text": text,
        "truncated": truncated,
    }))
}

#[cfg(test)]
fn parse_fetch_url(raw: &str) -> Result<url::Url, &'static str> {
    crate::ingest::safe_fetch::validate_http_url(raw)
}

fn extract_body(body: &[u8], content_type: Option<&str>) -> Result<(String, bool), CharlotteError> {
    let raw = String::from_utf8_lossy(body);
    if looks_like_html(content_type, &raw) {
        return html_to_markdown_limited(&raw, AGENT_DEFAULT_MAX_MARKDOWN_CHARS);
    }
    let truncated = raw.chars().count() > AGENT_DEFAULT_MAX_MARKDOWN_CHARS;
    let text = if truncated {
        raw.chars().take(AGENT_DEFAULT_MAX_MARKDOWN_CHARS).collect()
    } else {
        raw.into_owned()
    };
    Ok((text, truncated))
}

fn looks_like_pdf(content_type: Option<&str>, body: &[u8]) -> bool {
    let trimmed = body
        .iter()
        .position(|b| !b.is_ascii_whitespace())
        .map_or(&[][..], |idx| &body[idx..]);
    trimmed.starts_with(b"%PDF-")
        || content_type.is_some_and(|value| value.to_ascii_lowercase().contains("application/pdf"))
}

fn looks_like_html(content_type: Option<&str>, body: &str) -> bool {
    if content_type.is_some_and(|value| {
        let lower = value.to_ascii_lowercase();
        lower.contains("text/html") || lower.contains("application/xhtml")
    }) {
        return true;
    }
    let head = body
        .chars()
        .take(256)
        .collect::<String>()
        .to_ascii_lowercase();
    head.contains("<html") || head.contains("<!doctype html")
}

fn failure(error: &str, status: Option<u16>) -> Value {
    match status {
        Some(status) => json!({
            "ok": false,
            "error": error,
            "status": status,
        }),
        None => json!({
            "ok": false,
            "error": error
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_html_drops_script_and_returns_markdown() {
        let html = r#"<!DOCTYPE html>
<html><head><title>T</title><script>evil()</script></head>
<body><h1>Hello</h1><p>World</p></body></html>"#;
        let (text, truncated) =
            extract_body(html.as_bytes(), Some("text/html; charset=utf-8")).expect("extract");
        assert!(!truncated);
        assert!(!text.contains("evil"));
        assert!(text.contains("Hello"));
        assert!(text.contains("World"));
    }

    #[test]
    fn extract_long_html_sets_truncated() {
        let mut body = String::from("<!DOCTYPE html><html><body>");
        body.push_str(&"word ".repeat(AGENT_DEFAULT_MAX_MARKDOWN_CHARS));
        body.push_str("</body></html>");
        let (text, truncated) = extract_body(body.as_bytes(), Some("text/html")).expect("extract");
        assert!(truncated);
        assert!(text.chars().count() <= AGENT_DEFAULT_MAX_MARKDOWN_CHARS);
    }

    #[test]
    fn extract_plain_text_caps_without_html_conversion() {
        let body = "a".repeat(AGENT_DEFAULT_MAX_MARKDOWN_CHARS + 10);
        let (text, truncated) = extract_body(body.as_bytes(), Some("text/plain")).expect("extract");
        assert!(truncated);
        assert_eq!(text.chars().count(), AGENT_DEFAULT_MAX_MARKDOWN_CHARS);
        assert_eq!(text, "a".repeat(AGENT_DEFAULT_MAX_MARKDOWN_CHARS));
    }

    #[test]
    fn rejects_credentials_and_schemes() {
        assert!(parse_fetch_url("https://user:pass@example.com/").is_err());
        assert!(parse_fetch_url("file:///etc/passwd").is_err());
        assert!(parse_fetch_url("https://example.com/ok").is_ok());
    }

    #[tokio::test]
    async fn fetch_url_rejects_pdf_clearly() {
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/paper.pdf"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "application/pdf")
                    .set_body_bytes(b"%PDF-1.4\n%binary".to_vec()),
            )
            .mount(&server)
            .await;

        let http = crate::config::http_client_from_env().expect("http");
        let policy = UrlPolicy {
            allow_host_suffixes: vec!["127.0.0.1".to_string()],
            block_private_ips: false,
        };
        let out = fetch_url(&http, &policy, &format!("{}/paper.pdf", server.uri()))
            .await
            .expect("fetch_url");
        assert_eq!(out["ok"], false);
        assert_eq!(out["error"], "pdf_not_supported");
        assert!(out["message"].as_str().unwrap().contains("PDF"));
    }
}
