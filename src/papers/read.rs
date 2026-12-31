//! Paper reading pipeline: arXiv HTML -> open PDF -> HTML landing page -> abstract fallback.

use std::collections::HashMap;
use std::sync::LazyLock;
use std::time::{Duration, Instant};

use regex::Regex;
use serde::{Deserialize, Serialize};
use superglue::http::HttpClient;
use tokio::sync::Mutex;

use crate::browser::url_policy::UrlPolicy;
use crate::error::CharlotteError;
use crate::ingest::markdown::{AGENT_DEFAULT_MAX_MARKDOWN_CHARS, html_to_markdown_limited};
use crate::ingest::pdf::{PdfExtractOptions, fetch_and_extract_pdf, looks_like_pdf};
use crate::ingest::safe_fetch::fetch_bounded;
use crate::papers::{Paper, extract_arxiv_id, fetch_arxiv_by_id, strip_arxiv_version};

const MAX_HTML_BYTES: usize = 8 * 1024 * 1024;
const PAPER_READ_CACHE_TTL: Duration = Duration::from_secs(15 * 60);
const PAPER_READ_CACHE_MAX_ENTRIES: usize = 256;

static PAPER_READ_CACHE: LazyLock<Mutex<HashMap<String, CachedPaperRead>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

#[derive(Clone)]
struct CachedPaperRead {
    result: PaperReadResult,
    stored_at: Instant,
}

/// Which source supplied the returned paper text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PaperReadMethod {
    ArxivHtml,
    Pdf,
    Html,
    Abstract,
}

impl PaperReadMethod {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ArxivHtml => "arxiv_html",
            Self::Pdf => "pdf",
            Self::Html => "html",
            Self::Abstract => "abstract",
        }
    }
}

/// Target paper to read: supply a URL, an arXiv id, or a [`Paper`] record.
#[derive(Debug, Clone, Default)]
pub struct PaperReadTarget {
    pub url: Option<String>,
    pub arxiv_id: Option<String>,
    pub paper: Option<Paper>,
}

/// Extracted paper text together with the method used to obtain it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PaperReadResult {
    pub title: String,
    pub url: String,
    pub source_used: PaperReadMethod,
    pub markdown: String,
    pub truncated: bool,
    pub warnings: Vec<String>,
    pub paper: Option<Paper>,
}

/// Read a paper trying arXiv HTML, then open PDF, then HTML article, then abstract.
pub async fn read_paper(
    http: &HttpClient,
    policy: &UrlPolicy,
    target: &PaperReadTarget,
    max_chars: usize,
) -> Result<PaperReadResult, CharlotteError> {
    let max_chars = max_chars.max(1);
    let cache_key = paper_read_cache_key(target, max_chars);
    if let Some(key) = cache_key.as_deref()
        && let Some(hit) = paper_read_cache_get(key).await
    {
        return Ok(hit);
    }
    let result = read_paper_uncached(http, policy, target, max_chars).await?;
    if let Some(key) = cache_key {
        paper_read_cache_put(key, result.clone()).await;
    }
    Ok(result)
}

fn paper_read_cache_key(target: &PaperReadTarget, max_chars: usize) -> Option<String> {
    let raw_url = target
        .url
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| target.paper.as_ref().map(|p| p.url.as_str()));
    let arxiv_id = target
        .arxiv_id
        .as_deref()
        .and_then(extract_arxiv_id)
        .or_else(|| raw_url.and_then(extract_arxiv_id))
        .or_else(|| {
            target
                .paper
                .as_ref()
                .and_then(|p| p.arxiv_id.as_deref().and_then(extract_arxiv_id))
        });
    let html_url = target
        .paper
        .as_ref()
        .and_then(|paper| paper.html_url.as_deref())
        .unwrap_or("");
    let pdf_url = target
        .paper
        .as_ref()
        .and_then(|paper| paper.pdf_url.as_deref())
        .unwrap_or("");
    let url = raw_url.unwrap_or("");
    if arxiv_id.is_none() && url.is_empty() {
        return None;
    }
    let id = arxiv_id
        .as_deref()
        .map(strip_arxiv_version)
        .unwrap_or_default();
    Some(format!(
        "arxiv:{id}|url:{}|html:{}|pdf:{}|{max_chars}",
        normalize_cache_url(url),
        normalize_cache_url(html_url),
        normalize_cache_url(pdf_url),
    ))
}

fn normalize_cache_url(url: &str) -> String {
    url.trim().trim_end_matches('/').to_ascii_lowercase()
}

async fn paper_read_cache_get(key: &str) -> Option<PaperReadResult> {
    let mut cache = PAPER_READ_CACHE.lock().await;
    let entry = cache.get(key)?;
    if entry.stored_at.elapsed() > PAPER_READ_CACHE_TTL {
        cache.remove(key);
        return None;
    }
    Some(entry.result.clone())
}

async fn paper_read_cache_put(key: String, result: PaperReadResult) {
    let mut cache = PAPER_READ_CACHE.lock().await;
    if cache.len() >= PAPER_READ_CACHE_MAX_ENTRIES {
        cache.retain(|_, entry| entry.stored_at.elapsed() <= PAPER_READ_CACHE_TTL);
    }
    if cache.len() >= PAPER_READ_CACHE_MAX_ENTRIES
        && let Some(oldest) = cache
            .iter()
            .min_by_key(|(_, entry)| entry.stored_at)
            .map(|(k, _)| k.clone())
    {
        cache.remove(&oldest);
    }
    cache.insert(
        key,
        CachedPaperRead {
            result,
            stored_at: Instant::now(),
        },
    );
}

async fn read_paper_uncached(
    http: &HttpClient,
    policy: &UrlPolicy,
    target: &PaperReadTarget,
    max_chars: usize,
) -> Result<PaperReadResult, CharlotteError> {
    let mut paper = target.paper.clone();
    let raw_url = target
        .url
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| paper.as_ref().map(|p| p.url.as_str()));
    let arxiv_id = target
        .arxiv_id
        .as_deref()
        .and_then(extract_arxiv_id)
        .or_else(|| raw_url.and_then(extract_arxiv_id))
        .or_else(|| {
            paper
                .as_ref()
                .and_then(|p| p.arxiv_id.as_deref().and_then(extract_arxiv_id))
        });

    let mut warnings = Vec::new();
    let base_arxiv = arxiv_id.as_deref().map(strip_arxiv_version);

    let html_candidate = paper.as_ref().and_then(|p| p.html_url.clone()).or_else(|| {
        base_arxiv
            .as_ref()
            .map(|id| format!("https://arxiv.org/html/{id}"))
    });

    // 1. Try arXiv HTML when available.
    if let Some(ref html_url) = html_candidate
        && is_arxiv_html_url(html_url)
    {
        match fetch_html_markdown(html_url, policy, &http.config.user_agent, max_chars).await {
            Ok(html_res) if !html_res.markdown.trim().is_empty() => {
                let title = paper
                    .as_ref()
                    .map(|p| p.title.clone())
                    .filter(|t| !t.is_empty())
                    .unwrap_or_else(|| html_url.clone());
                return Ok(PaperReadResult {
                    title,
                    url: html_res.final_url,
                    source_used: PaperReadMethod::ArxivHtml,
                    markdown: html_res.markdown,
                    truncated: html_res.truncated,
                    warnings,
                    paper,
                });
            }
            Ok(_) => warnings.push(format!("arXiv HTML at {html_url} was empty")),
            Err(err) => warnings.push(format!("arXiv HTML unavailable ({html_url}): {err}")),
        }
    }

    // 2. Try direct/open PDF URL.
    let pdf_candidate = paper
        .as_ref()
        .and_then(|p| p.pdf_url.clone())
        .or_else(|| {
            raw_url
                .filter(|u| u.to_ascii_lowercase().contains(".pdf") || u.contains("/pdf/"))
                .map(ToOwned::to_owned)
        })
        .or_else(|| {
            base_arxiv
                .as_ref()
                .map(|id| format!("https://arxiv.org/pdf/{id}"))
        });

    let pdf_opts = PdfExtractOptions {
        max_markdown_chars: max_chars,
        ..Default::default()
    };

    if let Some(ref pdf_url) = pdf_candidate {
        match fetch_and_extract_pdf(pdf_url, policy, &http.config.user_agent, &pdf_opts).await {
            Ok(pdf_res) if !pdf_res.content.markdown.trim().is_empty() => {
                if let Some(note) = pdf_res.content.note {
                    warnings.push(note);
                }
                let title = paper
                    .as_ref()
                    .map(|p| p.title.clone())
                    .filter(|t| !t.is_empty())
                    .unwrap_or_else(|| pdf_res.final_url.clone());
                return Ok(PaperReadResult {
                    title,
                    url: pdf_res.final_url,
                    source_used: PaperReadMethod::Pdf,
                    markdown: pdf_res.content.markdown,
                    truncated: pdf_res.content.truncated,
                    warnings,
                    paper,
                });
            }
            Ok(pdf_res) => {
                if let Some(note) = pdf_res.content.note {
                    warnings.push(note);
                } else {
                    warnings.push(format!("PDF at {pdf_url} produced no text"));
                }
            }
            Err(err) => warnings.push(format!("PDF unavailable ({pdf_url}): {err}")),
        }
    }

    // 3. Try the target URL itself if it was not already tried above: it might be a PDF,
    //    an HTML landing page exposing `citation_pdf_url`, or a readable HTML article.
    if let Some(page_url) = raw_url
        && Some(page_url) != html_candidate.as_deref()
        && Some(page_url) != pdf_candidate.as_deref()
    {
        match fetch_bounded(page_url, policy, &http.config.user_agent, MAX_HTML_BYTES).await {
            Ok(resp) if (200..300).contains(&resp.status) => {
                if looks_like_pdf(resp.content_type.as_deref(), &resp.body) {
                    let body = resp.body;
                    let opts = pdf_opts.clone();
                    if let Ok(Ok(parsed)) = tokio::task::spawn_blocking(move || {
                        crate::ingest::pdf::extract_pdf_markdown(&body, &opts)
                    })
                    .await
                        && !parsed.markdown.trim().is_empty()
                    {
                        let title = paper
                            .as_ref()
                            .map(|p| p.title.clone())
                            .filter(|t| !t.is_empty())
                            .unwrap_or_else(|| resp.final_url.clone());
                        return Ok(PaperReadResult {
                            title,
                            url: resp.final_url,
                            source_used: PaperReadMethod::Pdf,
                            markdown: parsed.markdown,
                            truncated: parsed.truncated,
                            warnings,
                            paper,
                        });
                    }
                } else {
                    let raw_html = String::from_utf8_lossy(&resp.body);
                    if let Some(meta_pdf) = extract_citation_pdf_url(&raw_html, &resp.final_url)
                        && Some(meta_pdf.as_str()) != pdf_candidate.as_deref()
                        && let Ok(pdf_res) = fetch_and_extract_pdf(
                            &meta_pdf,
                            policy,
                            &http.config.user_agent,
                            &pdf_opts,
                        )
                        .await
                        && !pdf_res.content.markdown.trim().is_empty()
                    {
                        let title = paper
                            .as_ref()
                            .map(|p| p.title.clone())
                            .filter(|t| !t.is_empty())
                            .unwrap_or_else(|| pdf_res.final_url.clone());
                        return Ok(PaperReadResult {
                            title,
                            url: pdf_res.final_url,
                            source_used: PaperReadMethod::Pdf,
                            markdown: pdf_res.content.markdown,
                            truncated: pdf_res.content.truncated,
                            warnings,
                            paper,
                        });
                    }
                    if let Ok((md, truncated)) = html_to_markdown_limited(&raw_html, max_chars)
                        && !md.trim().is_empty()
                    {
                        let title = paper
                            .as_ref()
                            .map(|p| p.title.clone())
                            .filter(|t| !t.is_empty())
                            .unwrap_or_else(|| resp.final_url.clone());
                        return Ok(PaperReadResult {
                            title,
                            url: resp.final_url,
                            source_used: PaperReadMethod::Html,
                            markdown: md,
                            truncated,
                            warnings,
                            paper,
                        });
                    }
                }
            }
            Ok(resp) => warnings.push(format!("page fetch returned status {}", resp.status)),
            Err(err) => warnings.push(format!("page fetch failed: {}", err.message)),
        }
    }

    // 4. Fall back to abstract metadata (using provided Paper or fetching arXiv metadata).
    if paper
        .as_ref()
        .and_then(|p| p.abstract_text.as_deref())
        .is_none_or(|a| a.trim().is_empty())
        && let Some(ref aid) = base_arxiv
        && let Ok(Some(fetched)) = fetch_arxiv_by_id(http, aid).await
    {
        paper = Some(fetched);
    }

    if let Some(ref p) = paper
        && let Some(ref abs) = p.abstract_text
        && !abs.trim().is_empty()
    {
        let mut md = format!("# {}\n\n## Abstract\n\n{}", p.title, abs.trim());
        let truncated = md.chars().count() > max_chars;
        if truncated {
            md = md.chars().take(max_chars).collect();
        }
        return Ok(PaperReadResult {
            title: p.title.clone(),
            url: p.url.clone(),
            source_used: PaperReadMethod::Abstract,
            markdown: md,
            truncated,
            warnings,
            paper: Some(p.clone()),
        });
    }

    Err(CharlotteError::msg(format!(
        "could not read paper ({})",
        if warnings.is_empty() {
            "no URL, arXiv id, or abstract provided".to_string()
        } else {
            warnings.join("; ")
        }
    )))
}

struct HtmlMarkdown {
    final_url: String,
    markdown: String,
    truncated: bool,
}

async fn fetch_html_markdown(
    url: &str,
    policy: &UrlPolicy,
    user_agent: &str,
    max_chars: usize,
) -> Result<HtmlMarkdown, CharlotteError> {
    let resp = fetch_bounded(url, policy, user_agent, MAX_HTML_BYTES)
        .await
        .map_err(CharlotteError::from)?;
    if !(200..300).contains(&resp.status) {
        return Err(CharlotteError::msg(format!("HTTP {}", resp.status)));
    }
    if looks_like_pdf(resp.content_type.as_deref(), &resp.body) {
        return Err(CharlotteError::msg("expected HTML, got PDF"));
    }
    let html = String::from_utf8_lossy(&resp.body);
    let cap = max_chars.min(AGENT_DEFAULT_MAX_MARKDOWN_CHARS.max(max_chars));
    let (markdown, truncated) = html_to_markdown_limited(&html, cap)?;
    Ok(HtmlMarkdown {
        final_url: resp.final_url,
        markdown,
        truncated,
    })
}

fn is_arxiv_html_url(url: &str) -> bool {
    url.starts_with("https://arxiv.org/html/")
        || url.starts_with("http://arxiv.org/html/")
        || url.contains("/html/")
}

fn extract_citation_pdf_url(html: &str, base_url: &str) -> Option<String> {
    let re =
        Regex::new(r#"(?i)<meta[^>]+name=["']citation_pdf_url["'][^>]+content=["']([^"']+)["']"#)
            .ok()?;
    let raw = re
        .captures(html)
        .and_then(|c| c.get(1))
        .map(|m| m.as_str().trim())
        .filter(|s| !s.is_empty())?;
    let base = url::Url::parse(base_url).ok()?;
    base.join(raw).ok().map(String::from)
}

#[cfg(test)]
mod tests {
    use super::*;
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    #[tokio::test]
    async fn read_paper_prefers_arxiv_html_then_falls_back_to_pdf_then_abstract() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/html/2312.10997"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/html")
                    .set_body_string(
                        "<html><body><h1>Survey</h1><p>HTML full body</p></body></html>",
                    ),
            )
            .mount(&server)
            .await;

        let http = crate::config::http_client_from_env().expect("http");
        let policy = UrlPolicy {
            allow_host_suffixes: vec!["127.0.0.1".to_string()],
            block_private_ips: false,
        };

        let mut paper = Paper {
            id: "arxiv:2312.10997".to_string(),
            title: "RAG Survey".to_string(),
            authors: vec!["Gao".to_string()],
            year: Some(2023),
            abstract_text: Some("Fallback abstract text.".to_string()),
            url: format!("{}/abs/2312.10997", server.uri()),
            pdf_url: Some(format!("{}/pdf/2312.10997", server.uri())),
            html_url: Some(format!("{}/html/2312.10997", server.uri())),
            doi: None,
            arxiv_id: Some("2312.10997".to_string()),
            source: "arxiv".to_string(),
            venue: None,
        };

        let html_hit = read_paper(
            &http,
            &policy,
            &PaperReadTarget {
                paper: Some(paper.clone()),
                ..Default::default()
            },
            10_000,
        )
        .await
        .expect("html hit");
        assert_eq!(html_hit.source_used, PaperReadMethod::ArxivHtml);
        assert!(html_hit.markdown.contains("HTML full body"));

        // Force HTML miss, PDF hit -> pdf fallback.
        let pdf_bytes = crate::ingest::pdf::tests_helper_minimal_pdf("PDF fallback body");
        Mock::given(method("GET"))
            .and(path("/pdf/2312.10997"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "application/pdf")
                    .set_body_bytes(pdf_bytes),
            )
            .mount(&server)
            .await;

        let mut pdf_paper = paper.clone();
        pdf_paper.html_url = Some(format!("{}/html/missing", server.uri()));
        let pdf_hit = read_paper(
            &http,
            &policy,
            &PaperReadTarget {
                paper: Some(pdf_paper),
                ..Default::default()
            },
            10_000,
        )
        .await
        .expect("pdf fallback");
        assert_eq!(pdf_hit.source_used, PaperReadMethod::Pdf);
        assert!(pdf_hit.markdown.contains("PDF fallback body"));

        // Force HTML miss + PDF miss + abs miss -> abstract fallback.
        paper.html_url = Some(format!("{}/html/missing", server.uri()));
        paper.pdf_url = Some(format!("{}/pdf/missing", server.uri()));
        let abs_hit = read_paper(
            &http,
            &policy,
            &PaperReadTarget {
                paper: Some(paper),
                ..Default::default()
            },
            10_000,
        )
        .await
        .expect("abstract fallback");
        assert_eq!(abs_hit.source_used, PaperReadMethod::Abstract);
        assert!(abs_hit.markdown.contains("Fallback abstract text."));
        assert_eq!(abs_hit.warnings.len(), 3);
    }
}
