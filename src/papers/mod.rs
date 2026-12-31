//! Academic paper search, reading, deduplication, and reference extraction.

pub mod arxiv;
pub mod prior_work;
pub mod read;
pub mod references;
pub mod searxng;

use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use superglue::http::HttpClient;

use crate::error::CharlotteError;
use crate::search::SearchConfig;

pub use arxiv::{
    ARXIV_MIN_INTERVAL, DEFAULT_ARXIV_API_URL, fetch_arxiv_by_id, parse_arxiv_atom, search_arxiv,
};
pub use prior_work::{
    PriorWorkClaim, PriorWorkMatch, PriorWorkOptions, PriorWorkResult, PriorWorkSeed,
    find_prior_work, find_prior_work_batch, require_typesafe_credentials, screen_idea_claim,
    screen_prior_work_matches, typesafe_credentials,
};
pub use read::{PaperReadMethod, PaperReadResult, PaperReadTarget, read_paper};
pub use references::{
    PaperReference, PaperReferencesResult, extract_references, read_paper_references,
};
pub use searxng::{ALLOWED_PAPER_ENGINES, search_searxng_papers};

/// Normalized metadata for one academic paper or preprint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Paper {
    pub id: String,
    pub title: String,
    pub authors: Vec<String>,
    pub year: Option<u16>,
    pub abstract_text: Option<String>,
    pub url: String,
    pub pdf_url: Option<String>,
    pub html_url: Option<String>,
    pub doi: Option<String>,
    pub arxiv_id: Option<String>,
    pub source: String,
    pub venue: Option<String>,
}

/// Options controlling a federated paper search across arXiv and SearXNG.
#[derive(Debug, Clone)]
pub struct PaperSearchOptions {
    pub max_results_per_source: usize,
    pub max_total_results: usize,
    pub include_arxiv: bool,
    pub include_searxng: bool,
    pub arxiv_api_url: Option<String>,
}

impl Default for PaperSearchOptions {
    fn default() -> Self {
        Self {
            max_results_per_source: 10,
            max_total_results: 15,
            include_arxiv: true,
            include_searxng: true,
            arxiv_api_url: None,
        }
    }
}

/// Failure reported by one search source without aborting the remaining sources.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PaperSourceFailure {
    pub source: String,
    pub reason: String,
}

/// Combined, deduplicated results from paper search.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PaperSearchResult {
    pub query: String,
    pub papers: Vec<Paper>,
    pub sources_ok: Vec<String>,
    pub sources_failed: Vec<PaperSourceFailure>,
    pub incomplete: bool,
}

/// Search arXiv directly and local SearXNG paper engines, then merge and deduplicate.
///
/// One source failing does not stop the other. If arXiv fails or every SearXNG paper
/// engine fails, `incomplete` is set to `true`.
pub async fn search_papers(
    http: &HttpClient,
    search_config: &SearchConfig,
    query: &str,
    options: &PaperSearchOptions,
) -> Result<PaperSearchResult, CharlotteError> {
    let trimmed = query.trim();
    if trimmed.is_empty() {
        return Err(CharlotteError::msg("paper search query must not be empty"));
    }
    let per_source = options.max_results_per_source.clamp(1, 25);
    let max_total = options.max_total_results.clamp(1, 50);

    let mut raw = Vec::new();
    let mut sources_ok = Vec::new();
    let mut sources_failed = Vec::new();
    let mut arxiv_failed = false;
    let mut searxng_all_failed = false;

    if options.include_arxiv {
        let arxiv_res = match options.arxiv_api_url.as_deref() {
            Some(url) => arxiv::search_arxiv_at(http, url, trimmed, per_source, false).await,
            None => search_arxiv(http, trimmed, per_source).await,
        };
        match arxiv_res {
            Ok(papers) => {
                sources_ok.push("arxiv".to_string());
                raw.extend(papers);
            }
            Err(err) => {
                arxiv_failed = true;
                sources_failed.push(PaperSourceFailure {
                    source: "arxiv".to_string(),
                    reason: err.to_string(),
                });
            }
        }
    }

    if options.include_searxng {
        let outcome = search_searxng_papers(http, search_config, trimmed, per_source).await;
        match outcome {
            Ok(res) => {
                sources_ok.extend(res.engines_ok);
                sources_failed.extend(res.engines_failed);
                searxng_all_failed = res.all_failed;
                raw.extend(res.papers);
            }
            Err(err) => {
                searxng_all_failed = true;
                sources_failed.push(PaperSourceFailure {
                    source: "searxng".to_string(),
                    reason: err.to_string(),
                });
            }
        }
    }

    let mut papers = merge_and_dedupe_papers(raw);
    papers.truncate(max_total);
    let incomplete = arxiv_failed || searxng_all_failed || sources_ok.is_empty();

    Ok(PaperSearchResult {
        query: trimmed.to_string(),
        papers,
        sources_ok,
        sources_failed,
        incomplete,
    })
}

/// Deduplicate papers by DOI, then arXiv id (ignoring version suffix), then normalized title.
#[must_use]
pub fn merge_and_dedupe_papers(papers: Vec<Paper>) -> Vec<Paper> {
    let mut merged: Vec<Paper> = Vec::new();
    let mut by_doi: HashMap<String, usize> = HashMap::new();
    let mut by_arxiv: HashMap<String, usize> = HashMap::new();
    let mut by_title: HashMap<String, usize> = HashMap::new();

    for mut paper in papers {
        paper.doi = paper.doi.as_deref().and_then(normalize_doi);
        paper.arxiv_id = paper.arxiv_id.as_deref().and_then(extract_arxiv_id);

        let existing_idx = paper
            .doi
            .as_ref()
            .and_then(|d| by_doi.get(d).copied())
            .or_else(|| {
                paper
                    .arxiv_id
                    .as_ref()
                    .and_then(|id| by_arxiv.get(&strip_arxiv_version(id)).copied())
            })
            .or_else(|| {
                let norm = normalize_title(&paper.title);
                (!norm.is_empty())
                    .then(|| by_title.get(&norm).copied())
                    .flatten()
            });

        if let Some(idx) = existing_idx {
            merge_into(&mut merged[idx], paper);
            register_keys(idx, &merged[idx], &mut by_doi, &mut by_arxiv, &mut by_title);
        } else {
            if paper.id.trim().is_empty() {
                paper.id = canonical_paper_id(&paper);
            }
            let idx = merged.len();
            register_keys(idx, &paper, &mut by_doi, &mut by_arxiv, &mut by_title);
            merged.push(paper);
        }
    }

    merged
}

fn register_keys(
    idx: usize,
    paper: &Paper,
    by_doi: &mut HashMap<String, usize>,
    by_arxiv: &mut HashMap<String, usize>,
    by_title: &mut HashMap<String, usize>,
) {
    if let Some(ref doi) = paper.doi {
        by_doi.entry(doi.clone()).or_insert(idx);
    }
    if let Some(ref arxiv_id) = paper.arxiv_id {
        by_arxiv.entry(strip_arxiv_version(arxiv_id)).or_insert(idx);
    }
    let title = normalize_title(&paper.title);
    if !title.is_empty() {
        by_title.entry(title).or_insert(idx);
    }
}

fn merge_into(dst: &mut Paper, src: Paper) {
    if dst.title.trim().is_empty() && !src.title.trim().is_empty() {
        dst.title = src.title;
    }
    if dst.authors.is_empty() && !src.authors.is_empty() {
        dst.authors = src.authors;
    }
    if dst.year.is_none() {
        dst.year = src.year;
    }
    match (&dst.abstract_text, src.abstract_text) {
        (None, Some(abs)) if !abs.trim().is_empty() => dst.abstract_text = Some(abs),
        (Some(existing), Some(abs)) if abs.len() > existing.len() => dst.abstract_text = Some(abs),
        _ => {}
    }
    if dst.pdf_url.is_none() {
        dst.pdf_url = src.pdf_url;
    }
    if dst.html_url.is_none() {
        dst.html_url = src.html_url;
    }
    if dst.doi.is_none() {
        dst.doi = src.doi;
    }
    if dst.arxiv_id.is_none() {
        dst.arxiv_id = src.arxiv_id;
    }
    if dst.venue.is_none() {
        dst.venue = src.venue;
    }
    if !src.source.is_empty() && !dst.source.split(", ").any(|s| s == src.source) {
        dst.source = format!("{}, {}", dst.source, src.source);
    }
}

/// Build a stable canonical identifier from DOI, arXiv id, or normalized title/URL.
#[must_use]
pub fn canonical_paper_id(paper: &Paper) -> String {
    if let Some(doi) = paper.doi.as_deref().and_then(normalize_doi) {
        return format!("doi:{doi}");
    }
    if let Some(arxiv) = paper.arxiv_id.as_deref().and_then(extract_arxiv_id) {
        return format!("arxiv:{}", strip_arxiv_version(&arxiv));
    }
    let norm = normalize_title(&paper.title);
    if !norm.is_empty() {
        return format!("title:{norm}");
    }
    format!("url:{}", paper.url.trim())
}

/// Normalize a DOI string or `doi.org` URL to lowercase `10.xxxx/...`.
#[must_use]
pub fn normalize_doi(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    let stripped = trimmed
        .strip_prefix("https://doi.org/")
        .or_else(|| trimmed.strip_prefix("http://doi.org/"))
        .or_else(|| trimmed.strip_prefix("https://dx.doi.org/"))
        .or_else(|| trimmed.strip_prefix("http://dx.doi.org/"))
        .or_else(|| trimmed.strip_prefix("doi:"))
        .or_else(|| trimmed.strip_prefix("DOI:"))
        .unwrap_or(trimmed)
        .trim()
        .trim_end_matches(['.', ',', ';', ')']);
    if stripped.starts_with("10.")
        && stripped.contains('/')
        && !stripped.chars().any(char::is_whitespace)
    {
        Some(stripped.to_ascii_lowercase())
    } else {
        None
    }
}

/// Validate and extract an arXiv identifier from a bare id or arXiv URL.
///
/// Accepts modern IDs (`2312.10997` or `2312.10997v2`) and legacy category IDs
/// (`hep-th/9901001`). Rejects anything with unexpected characters so it is safe in URLs.
#[must_use]
pub fn extract_arxiv_id(raw: &str) -> Option<String> {
    let mut s = raw.trim();
    for prefix in [
        "https://arxiv.org/abs/",
        "http://arxiv.org/abs/",
        "https://arxiv.org/pdf/",
        "http://arxiv.org/pdf/",
        "https://arxiv.org/html/",
        "http://arxiv.org/html/",
        "arXiv:",
        "arxiv:",
    ] {
        if let Some(rest) = s.strip_prefix(prefix) {
            s = rest;
            break;
        }
    }
    let s = s
        .split(['?', '#'])
        .next()
        .unwrap_or("")
        .trim()
        .trim_end_matches(".pdf");
    if is_valid_modern_arxiv_id(s) || is_valid_legacy_arxiv_id(s) {
        Some(s.to_string())
    } else {
        None
    }
}

/// Strip an optional `vN` version suffix from an arXiv id.
#[must_use]
pub fn strip_arxiv_version(id: &str) -> String {
    if let Some((base, ver)) = id.rsplit_once('v')
        && !ver.is_empty()
        && ver.chars().all(|c| c.is_ascii_digit())
    {
        return base.to_string();
    }
    id.to_string()
}

fn is_valid_modern_arxiv_id(s: &str) -> bool {
    let core = strip_arxiv_version_slice(s);
    let Some((yymm, num)) = core.split_once('.') else {
        return false;
    };
    yymm.len() == 4
        && yymm.bytes().all(|b| b.is_ascii_digit())
        && (4..=5).contains(&num.len())
        && num.bytes().all(|b| b.is_ascii_digit())
}

fn is_valid_legacy_arxiv_id(s: &str) -> bool {
    let core = strip_arxiv_version_slice(s);
    let Some((cat, num)) = core.split_once('/') else {
        return false;
    };
    !cat.is_empty()
        && cat.len() <= 32
        && cat
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b == b'-' || b == b'.')
        && num.len() == 7
        && num.bytes().all(|b| b.is_ascii_digit())
}

fn strip_arxiv_version_slice(s: &str) -> &str {
    if let Some((base, ver)) = s.rsplit_once('v')
        && !ver.is_empty()
        && ver.bytes().all(|b| b.is_ascii_digit())
    {
        base
    } else {
        s
    }
}

/// Normalize a paper title for fuzzy-exact deduplication.
#[must_use]
pub fn normalize_title(title: &str) -> String {
    let mut out = String::with_capacity(title.len());
    let mut last_space = true;
    for ch in title.chars() {
        if ch.is_alphanumeric() {
            for lc in ch.to_lowercase() {
                out.push(lc);
            }
            last_space = false;
        } else if !last_space {
            out.push(' ');
            last_space = true;
        }
    }
    out.trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_paper(title: &str, source: &str) -> Paper {
        Paper {
            id: String::new(),
            title: title.to_string(),
            authors: Vec::new(),
            year: None,
            abstract_text: None,
            url: "https://example.org/paper".to_string(),
            pdf_url: None,
            html_url: None,
            doi: None,
            arxiv_id: None,
            source: source.to_string(),
            venue: None,
        }
    }

    #[test]
    fn dedupes_by_doi_then_arxiv_then_title_and_merges_fields() {
        let mut a = sample_paper("Attention Is All You Need", "arxiv");
        a.arxiv_id = Some("1706.03762v7".to_string());
        a.pdf_url = Some("https://arxiv.org/pdf/1706.03762".to_string());

        let mut b = sample_paper("Attention Is All You Need!", "searxng:google scholar");
        b.arxiv_id = Some("1706.03762".to_string());
        b.doi = Some("10.5555/3295222.3295349".to_string());
        b.abstract_text = Some("Transformers replace recurrence.".to_string());
        b.year = Some(2017);

        let mut c = sample_paper("attention is all you need", "searxng:openairepublications");
        c.authors = vec!["Ashish Vaswani".to_string()];

        let merged = merge_and_dedupe_papers(vec![a, b, c]);
        assert_eq!(merged.len(), 1);
        assert_eq!(merged[0].doi.as_deref(), Some("10.5555/3295222.3295349"));
        assert_eq!(merged[0].year, Some(2017));
        assert_eq!(merged[0].authors, vec!["Ashish Vaswani"]);
        assert!(merged[0].abstract_text.is_some());
        assert!(merged[0].source.contains("arxiv"));
        assert!(merged[0].source.contains("searxng:google scholar"));
    }

    #[test]
    fn extract_arxiv_id_validates_modern_and_legacy_and_rejects_traversal() {
        assert_eq!(
            extract_arxiv_id("https://arxiv.org/pdf/2312.10997v2.pdf"),
            Some("2312.10997v2".to_string())
        );
        assert_eq!(
            extract_arxiv_id("arXiv:hep-th/9901001"),
            Some("hep-th/9901001".to_string())
        );
        assert_eq!(
            extract_arxiv_id("https://arxiv.org/abs/../../etc/passwd"),
            None
        );
        assert_eq!(extract_arxiv_id("not-an-id"), None);
    }

    #[test]
    fn normalize_doi_handles_urls_and_prefixes() {
        assert_eq!(
            normalize_doi("https://doi.org/10.1145/3292500.3330919."),
            Some("10.1145/3292500.3330919".to_string())
        );
        assert_eq!(normalize_doi("not a doi"), None);
    }
}
