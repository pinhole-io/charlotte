//! SearXNG paper search restricted to explicitly allowed paper engines.
//!
//! Never sends `categories=science` without `engines=...`, because SearXNG enables
//! `semantic scholar` in its default science group.

use serde_json::Value;
use superglue::http::HttpClient;

use crate::error::CharlotteError;
use crate::papers::{
    Paper, PaperSourceFailure, canonical_paper_id, extract_arxiv_id, normalize_doi,
    strip_arxiv_version,
};
use crate::search::{SearchConfig, searxng_search_engines};

/// Exact SearXNG engines permitted for paper search (never OpenAlex or Semantic Scholar).
pub const ALLOWED_PAPER_ENGINES: &[&str] = &["google scholar", "pubmed", "openairepublications"];

/// Result of a SearXNG paper search across [`ALLOWED_PAPER_ENGINES`].
#[derive(Debug, Clone)]
pub struct SearxngPaperOutcome {
    pub papers: Vec<Paper>,
    pub engines_ok: Vec<String>,
    pub engines_failed: Vec<PaperSourceFailure>,
    pub all_failed: bool,
}

/// Query local SearXNG using only [`ALLOWED_PAPER_ENGINES`].
pub async fn search_searxng_papers(
    http: &HttpClient,
    config: &SearchConfig,
    query: &str,
    max_results: usize,
) -> Result<SearxngPaperOutcome, CharlotteError> {
    let payload =
        searxng_search_engines(http, config, query, ALLOWED_PAPER_ENGINES, max_results).await?;

    if payload.get("ok").and_then(Value::as_bool) == Some(false) {
        let code = payload
            .get("error")
            .and_then(Value::as_str)
            .unwrap_or("searxng_error");
        let msg = payload
            .get("message")
            .and_then(Value::as_str)
            .unwrap_or(code);
        return Ok(SearxngPaperOutcome {
            papers: Vec::new(),
            engines_ok: Vec::new(),
            engines_failed: ALLOWED_PAPER_ENGINES
                .iter()
                .map(|engine| PaperSourceFailure {
                    source: format!("searxng:{engine}"),
                    reason: msg.to_string(),
                })
                .collect(),
            all_failed: true,
        });
    }

    let mut failed_engines: Vec<String> = Vec::new();
    let mut engines_failed = Vec::new();
    if let Some(unresponsive) = payload
        .get("unresponsive_engines")
        .and_then(Value::as_array)
    {
        for entry in unresponsive {
            let Some(pair) = entry.as_array() else {
                continue;
            };
            let engine = pair.first().and_then(Value::as_str).unwrap_or("").trim();
            if engine.is_empty() || is_excluded_engine(engine) {
                continue;
            }
            let reason = pair
                .get(1)
                .and_then(Value::as_str)
                .unwrap_or("unresponsive")
                .trim();
            failed_engines.push(engine.to_ascii_lowercase());
            engines_failed.push(PaperSourceFailure {
                source: format!("searxng:{engine}"),
                reason: reason.to_string(),
            });
        }
    }

    let engines_ok: Vec<String> = ALLOWED_PAPER_ENGINES
        .iter()
        .filter(|engine| !failed_engines.iter().any(|f| f == *engine))
        .map(|engine| format!("searxng:{engine}"))
        .collect();
    let all_failed = engines_ok.is_empty();

    let rows = payload
        .get("results")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let mut papers = Vec::with_capacity(rows.len());
    for row in rows {
        let engine = row
            .get("engine")
            .and_then(Value::as_str)
            .unwrap_or("searxng")
            .trim();
        if is_excluded_engine(engine) {
            continue;
        }
        if let Some(paper) = map_row_to_paper(&row, engine) {
            papers.push(paper);
        }
    }

    Ok(SearxngPaperOutcome {
        papers,
        engines_ok,
        engines_failed,
        all_failed,
    })
}

fn is_excluded_engine(engine: &str) -> bool {
    let lower = engine.to_ascii_lowercase();
    lower.contains("semantic") || lower.contains("openalex")
}

fn map_row_to_paper(row: &Value, engine: &str) -> Option<Paper> {
    let title = row
        .get("title")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    let url = row.get("url").and_then(Value::as_str).unwrap_or("").trim();
    if title.is_empty() || url.is_empty() {
        return None;
    }
    let snippet = row
        .get("snippet")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned);

    let arxiv_id = extract_arxiv_id(url);
    let doi = normalize_doi(url);
    let (pdf_url, html_url) = if let Some(ref aid) = arxiv_id {
        let base = strip_arxiv_version(aid);
        (
            Some(format!("https://arxiv.org/pdf/{base}")),
            Some(format!("https://arxiv.org/html/{base}")),
        )
    } else if url.to_ascii_lowercase().ends_with(".pdf") {
        (Some(url.to_string()), None)
    } else {
        (None, None)
    };

    let year = extract_year_from_snippet(snippet.as_deref());
    let mut paper = Paper {
        id: String::new(),
        title: title.to_string(),
        authors: Vec::new(),
        year,
        abstract_text: snippet,
        url: url.to_string(),
        pdf_url,
        html_url,
        doi,
        arxiv_id,
        source: format!("searxng:{engine}"),
        venue: None,
    };
    paper.id = canonical_paper_id(&paper);
    Some(paper)
}

fn extract_year_from_snippet(snippet: Option<&str>) -> Option<u16> {
    let text = snippet?;
    for token in text.split(|c: char| !c.is_ascii_digit()) {
        if token.len() == 4
            && let Ok(year) = token.parse::<u16>()
            && (1950..=2030).contains(&year)
        {
            return Some(year);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use serde_json::json;
    use wiremock::matchers::{method, path, query_param};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    use super::*;
    use crate::search::SearchBackendKind;

    #[tokio::test]
    async fn searxng_paper_search_passes_explicit_engines_and_drops_excluded() {
        let mock = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/search"))
            .and(query_param("q", "graph rag"))
            .and(query_param("format", "json"))
            .and(query_param(
                "engines",
                "google scholar,pubmed,openairepublications",
            ))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "results": [
                    {
                        "title": "Graph RAG Survey",
                        "url": "https://arxiv.org/abs/2404.16130",
                        "content": "Published 2024 on knowledge graphs.",
                        "engine": "google scholar"
                    },
                    {
                        "title": "Should Be Filtered",
                        "url": "https://www.semanticscholar.org/paper/123",
                        "content": "Excluded source",
                        "engine": "semantic scholar"
                    }
                ],
                "unresponsive_engines": [["pubmed", "timeout"]]
            })))
            .mount(&mock)
            .await;

        let http = crate::config::http_client_from_env().expect("http");
        let cfg = SearchConfig::new(SearchBackendKind::Searxng, mock.uri(), Duration::ZERO);
        let outcome = search_searxng_papers(&http, &cfg, "graph rag", 10)
            .await
            .expect("searxng paper search");

        assert_eq!(outcome.papers.len(), 1);
        assert_eq!(outcome.papers[0].title, "Graph RAG Survey");
        assert_eq!(outcome.papers[0].arxiv_id.as_deref(), Some("2404.16130"));
        assert_eq!(outcome.papers[0].year, Some(2024));
        assert!(!outcome.all_failed);
        assert_eq!(outcome.engines_failed.len(), 1);
        assert_eq!(outcome.engines_failed[0].source, "searxng:pubmed");
        assert!(
            outcome
                .engines_ok
                .contains(&"searxng:google scholar".to_string())
        );
        assert!(
            outcome
                .engines_ok
                .contains(&"searxng:openairepublications".to_string())
        );
    }
}
