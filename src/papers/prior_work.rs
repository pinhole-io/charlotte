//! Typed prior-work search for claims and mechanisms.
//!
//! Searches academic papers and the web, ranks abstracts/snippets by embedding
//! similarity, looks up references of the closest papers, and reads the top 3.

use std::collections::HashSet;

use serde::{Deserialize, Serialize};
use superglue::http::HttpClient;

use crate::browser::url_policy::UrlPolicy;
use crate::embed::{TextEmbedder, cosine_similarity};
use crate::error::CharlotteError;
use crate::papers::read::{PaperReadMethod, PaperReadTarget, read_paper};
use crate::papers::references::{PaperReference, extract_references};
use crate::papers::{
    Paper, PaperSearchOptions, PaperSourceFailure, normalize_doi, normalize_title, search_papers,
    strip_arxiv_version,
};
use crate::search::{SearchConfig, web_search};

const DEFAULT_EXCERPT_CHARS: usize = 2_400;

/// Options for [`find_prior_work`].
#[derive(Debug, Clone)]
pub struct PriorWorkOptions {
    pub max_results_per_source: usize,
    pub max_read_papers: usize,
    pub max_reference_lookups: usize,
    pub max_chars_per_paper: usize,
    pub max_matches: usize,
    pub include_web: bool,
    pub arxiv_api_url: Option<String>,
}

impl Default for PriorWorkOptions {
    fn default() -> Self {
        Self {
            max_results_per_source: 8,
            max_read_papers: 3,
            max_reference_lookups: 3,
            max_chars_per_paper: 16_000,
            max_matches: 10,
            include_web: true,
            arxiv_api_url: None,
        }
    }
}

/// One candidate match returned by [`find_prior_work`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PriorWorkMatch {
    pub title: String,
    pub url: String,
    pub source: String,
    pub year: Option<u16>,
    pub authors: Vec<String>,
    pub arxiv_id: Option<String>,
    pub doi: Option<String>,
    pub abstract_text: Option<String>,
    pub excerpt: Option<String>,
    pub read_method: Option<PaperReadMethod>,
    pub semantic_score: f32,
}

/// Typed prior-work result with links and source-failure flags.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PriorWorkResult {
    pub claim: String,
    pub mechanism: String,
    pub queries: Vec<String>,
    pub matches: Vec<PriorWorkMatch>,
    pub sources_ok: Vec<String>,
    pub sources_failed: Vec<PaperSourceFailure>,
    /// True when arXiv failed, every SearXNG paper engine failed, or web search failed.
    /// Callers must treat `incomplete == true` as "not fully checked", never as "novel".
    pub incomplete: bool,
}

/// Search papers and the web for prior work matching `(claim, mechanism)`.
///
/// 1. Searches arXiv, SearXNG paper engines (Google Scholar, PubMed, OpenAIRE), and web search.
/// 2. Ranks candidate abstracts and web snippets by embedding cosine similarity.
/// 3. Reads the top `max_read_papers` (default 3) papers and extracts their reference lists.
/// 4. Ranks referenced works that carry links or identifiers alongside the direct hits.
pub async fn find_prior_work(
    http: &HttpClient,
    search_config: &SearchConfig,
    policy: &UrlPolicy,
    embedder: &dyn TextEmbedder,
    claim: &str,
    mechanism: &str,
    options: &PriorWorkOptions,
) -> Result<PriorWorkResult, CharlotteError> {
    let claim = claim.trim();
    let mechanism = mechanism.trim();
    if claim.is_empty() && mechanism.is_empty() {
        return Err(CharlotteError::msg(
            "find_prior_work requires a non-empty claim or mechanism",
        ));
    }

    let query = build_search_query(claim, mechanism);
    let queries = vec![query.clone()];

    let paper_res = search_papers(
        http,
        search_config,
        &query,
        &PaperSearchOptions {
            max_results_per_source: options.max_results_per_source.clamp(1, 20),
            max_total_results: (options.max_results_per_source * 2).clamp(4, 30),
            include_arxiv: true,
            include_searxng: true,
            arxiv_api_url: options.arxiv_api_url.clone(),
        },
    )
    .await?;

    let mut sources_ok = paper_res.sources_ok;
    let mut sources_failed = paper_res.sources_failed;
    let mut incomplete = paper_res.incomplete;

    let mut candidates: Vec<Candidate> = paper_res
        .papers
        .into_iter()
        .map(Candidate::from_paper)
        .collect();

    if options.include_web {
        match web_search(
            http,
            None,
            search_config,
            &query,
            options.max_results_per_source.clamp(1, 15),
        )
        .await
        {
            Ok(val) => {
                sources_ok.push("web".to_string());
                if let Some(rows) = val.get("results").and_then(|v| v.as_array()) {
                    for row in rows {
                        let title = row
                            .get("title")
                            .and_then(|v| v.as_str())
                            .map(str::trim)
                            .unwrap_or("")
                            .to_string();
                        let url = row
                            .get("url")
                            .and_then(|v| v.as_str())
                            .map(str::trim)
                            .unwrap_or("")
                            .to_string();
                        let snippet = row
                            .get("snippet")
                            .and_then(|v| v.as_str())
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .map(ToOwned::to_owned);
                        if !title.is_empty() && !url.is_empty() {
                            candidates.push(Candidate {
                                title,
                                url,
                                source: "web".to_string(),
                                year: None,
                                authors: Vec::new(),
                                arxiv_id: None,
                                doi: None,
                                abstract_text: snippet,
                                paper: None,
                                excerpt: None,
                                read_method: None,
                                semantic_score: 0.0,
                            });
                        }
                    }
                }
            }
            Err(err) => {
                incomplete = true;
                sources_failed.push(PaperSourceFailure {
                    source: "web".to_string(),
                    reason: err.to_string(),
                });
            }
        }
    }

    candidates = dedupe_candidates(candidates);
    if candidates.is_empty() {
        return Ok(PriorWorkResult {
            claim: claim.to_string(),
            mechanism: mechanism.to_string(),
            queries,
            matches: Vec::new(),
            sources_ok,
            sources_failed,
            incomplete,
        });
    }

    let query_text = format!("{claim}\n{mechanism}").trim().to_string();
    let query_vec = rank_candidates(embedder, &query_text, &mut candidates).await?;

    // Read the top N closest candidates and look up references from the closest papers.
    let read_cap = options
        .max_read_papers
        .max(options.max_reference_lookups)
        .min(candidates.len());
    let mut reference_candidates = Vec::new();
    let mut read_done = 0usize;
    let mut ref_lookups_done = 0usize;

    for cand in candidates.iter_mut() {
        if read_done >= options.max_read_papers && ref_lookups_done >= options.max_reference_lookups
        {
            break;
        }
        if cand.url.is_empty() && cand.arxiv_id.is_none() {
            continue;
        }
        if read_done >= read_cap {
            break;
        }

        let target = PaperReadTarget {
            url: (!cand.url.is_empty()).then(|| cand.url.clone()),
            arxiv_id: cand.arxiv_id.clone(),
            paper: cand.paper.clone(),
        };
        if let Ok(read) = read_paper(
            http,
            policy,
            &target,
            options.max_chars_per_paper.max(2_000),
        )
        .await
        {
            if read_done < options.max_read_papers {
                cand.excerpt = Some(clip_chars(&read.markdown, DEFAULT_EXCERPT_CHARS));
                cand.read_method = Some(read.source_used);
                read_done += 1;
            }
            if ref_lookups_done < options.max_reference_lookups {
                let refs = extract_references(&read.markdown, 20);
                for rf in refs {
                    if let Some(rc) = candidate_from_reference(&rf) {
                        reference_candidates.push(rc);
                    }
                }
                ref_lookups_done += 1;
            }
        }
    }

    if !reference_candidates.is_empty() {
        let ref_texts: Vec<String> = reference_candidates
            .iter()
            .map(Candidate::embedding_text)
            .collect();
        let ref_vecs = embedder.embed_texts(&ref_texts).await?;
        for (rc, vec) in reference_candidates.iter_mut().zip(ref_vecs) {
            rc.semantic_score = cosine_similarity(&query_vec, &vec);
        }
        candidates.extend(reference_candidates);
        candidates = dedupe_candidates(candidates);
    }

    candidates.sort_by(|a, b| {
        b.semantic_score
            .partial_cmp(&a.semantic_score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    candidates.truncate(options.max_matches.max(1));

    let matches = candidates.into_iter().map(Candidate::into_match).collect();

    Ok(PriorWorkResult {
        claim: claim.to_string(),
        mechanism: mechanism.to_string(),
        queries,
        matches,
        sources_ok,
        sources_failed,
        incomplete,
    })
}

async fn rank_candidates(
    embedder: &dyn TextEmbedder,
    query_text: &str,
    candidates: &mut [Candidate],
) -> Result<Vec<f32>, CharlotteError> {
    let mut texts = Vec::with_capacity(candidates.len() + 1);
    texts.push(query_text.to_string());
    for cand in candidates.iter() {
        texts.push(cand.embedding_text());
    }
    let mut vecs = embedder.embed_texts(&texts).await?;
    if vecs.is_empty() {
        return Err(CharlotteError::msg("missing query embedding"));
    }
    let query_vec = vecs.remove(0);
    if query_vec.iter().all(|&x| x == 0.0) {
        return Err(CharlotteError::msg(
            "embedder returned a zero query vector; real embeddings are required",
        ));
    }
    for (cand, vec) in candidates.iter_mut().zip(vecs) {
        cand.semantic_score = cosine_similarity(&query_vec, &vec);
    }
    candidates.sort_by(|a, b| {
        b.semantic_score
            .partial_cmp(&a.semantic_score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    Ok(query_vec)
}

#[derive(Debug, Clone)]
struct Candidate {
    title: String,
    url: String,
    source: String,
    year: Option<u16>,
    authors: Vec<String>,
    arxiv_id: Option<String>,
    doi: Option<String>,
    abstract_text: Option<String>,
    paper: Option<Paper>,
    excerpt: Option<String>,
    read_method: Option<PaperReadMethod>,
    semantic_score: f32,
}

impl Candidate {
    fn from_paper(paper: Paper) -> Self {
        Self {
            title: paper.title.clone(),
            url: paper.url.clone(),
            source: paper.source.clone(),
            year: paper.year,
            authors: paper.authors.clone(),
            arxiv_id: paper.arxiv_id.clone(),
            doi: paper.doi.clone(),
            abstract_text: paper.abstract_text.clone(),
            paper: Some(paper),
            excerpt: None,
            read_method: None,
            semantic_score: 0.0,
        }
    }

    fn embedding_text(&self) -> String {
        match &self.abstract_text {
            Some(abs) if !abs.trim().is_empty() => format!("{}\n{}", self.title, abs.trim()),
            _ => self.title.clone(),
        }
    }

    fn into_match(self) -> PriorWorkMatch {
        PriorWorkMatch {
            title: self.title,
            url: self.url,
            source: self.source,
            year: self.year,
            authors: self.authors,
            arxiv_id: self.arxiv_id,
            doi: self.doi,
            abstract_text: self.abstract_text,
            excerpt: self.excerpt,
            read_method: self.read_method,
            semantic_score: self.semantic_score,
        }
    }
}

fn candidate_from_reference(rf: &PaperReference) -> Option<Candidate> {
    let url = rf
        .url
        .clone()
        .or_else(|| {
            rf.arxiv_id
                .as_ref()
                .map(|id| format!("https://arxiv.org/abs/{}", strip_arxiv_version(id)))
        })
        .or_else(|| rf.doi.as_ref().map(|d| format!("https://doi.org/{d}")))?;
    let title = rf.raw.trim().chars().take(220).collect::<String>();
    if title.is_empty() {
        return None;
    }
    Some(Candidate {
        title,
        url,
        source: "reference".to_string(),
        year: rf.year,
        authors: Vec::new(),
        arxiv_id: rf.arxiv_id.clone(),
        doi: rf.doi.clone(),
        abstract_text: Some(rf.raw.clone()),
        paper: None,
        excerpt: None,
        read_method: None,
        semantic_score: 0.0,
    })
}

fn dedupe_candidates(mut candidates: Vec<Candidate>) -> Vec<Candidate> {
    // Keep highest-scored or richer candidate when duplicates appear.
    candidates.sort_by(|a, b| {
        b.semantic_score
            .partial_cmp(&a.semantic_score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| b.excerpt.is_some().cmp(&a.excerpt.is_some()))
    });

    let mut seen_doi = HashSet::new();
    let mut seen_arxiv = HashSet::new();
    let mut seen_url = HashSet::new();
    let mut seen_title = HashSet::new();
    let mut out = Vec::with_capacity(candidates.len());

    for cand in candidates {
        let doi_key = cand.doi.as_deref().and_then(normalize_doi);
        let arxiv_key = cand.arxiv_id.as_deref().map(strip_arxiv_version);
        let url_key = cand.url.trim().trim_end_matches('/').to_ascii_lowercase();
        let title_key = normalize_title(&cand.title);

        if doi_key
            .as_ref()
            .is_some_and(|k| !seen_doi.insert(k.clone()))
        {
            continue;
        }
        if arxiv_key
            .as_ref()
            .is_some_and(|k| !seen_arxiv.insert(k.clone()))
        {
            continue;
        }
        if !url_key.is_empty() && !seen_url.insert(url_key) {
            continue;
        }
        if !title_key.is_empty() && !seen_title.insert(title_key) {
            continue;
        }
        out.push(cand);
    }
    out
}

fn build_search_query(claim: &str, mechanism: &str) -> String {
    const STOPWORDS: &[&str] = &[
        "a",
        "an",
        "the",
        "and",
        "or",
        "but",
        "for",
        "of",
        "to",
        "in",
        "on",
        "at",
        "with",
        "without",
        "by",
        "from",
        "as",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "that",
        "this",
        "these",
        "those",
        "which",
        "where",
        "when",
        "while",
        "into",
        "onto",
        "over",
        "under",
        "via",
        "through",
        "across",
        "among",
        "between",
        "about",
        "against",
        "based",
        "using",
        "used",
        "use",
        "implement",
        "implementing",
        "explore",
        "exploring",
        "leverage",
        "leveraging",
        "utilize",
        "utilizing",
        "develop",
        "developing",
        "design",
        "designing",
        "create",
        "creating",
        "introduce",
        "introducing",
        "build",
        "building",
        "apply",
        "applying",
        "combine",
        "combining",
        "deploy",
        "deploying",
        "establish",
        "establishing",
        "forecast",
        "forecasting",
        "specifically",
        "dynamically",
        "collaboratively",
        "continuously",
        "thereby",
        "most",
        "more",
        "less",
        "likely",
        "next",
        "prior",
        "new",
        "novel",
        "approach",
        "approaches",
        "mechanism",
        "mechanisms",
        "strategy",
        "strategies",
        "method",
        "methods",
        "system",
        "systems",
        "technique",
        "techniques",
        "clear",
        "various",
        "multiple",
        "research",
        "methodology",
        "performance",
        "evaluating",
        "evaluation",
        "combination",
        "changing",
        "reducing",
        "need",
        "allow",
        "enable",
        "enabling",
        "improve",
        "improving",
        "improved",
        "enhancing",
        "better",
        "powered",
        "designed",
        "learned",
    ];
    const MAX_TERMS: usize = 7;
    const MAX_CHARS: usize = 96;

    let combined = match (claim.trim(), mechanism.trim()) {
        ("", m) => m.to_string(),
        (c, "") => c.to_string(),
        (c, m) => format!("{c} {m}"),
    };

    let mut seen = HashSet::new();
    let mut fallback = Vec::new();
    let mut terms = Vec::new();

    for raw in combined.split_whitespace() {
        let token = raw.trim_matches(|c: char| !c.is_alphanumeric() && c != '-' && c != '+');
        if token.len() < 2 {
            continue;
        }
        let lower = token.to_ascii_lowercase();
        if fallback.len() < MAX_TERMS && seen.insert(lower.clone()) {
            fallback.push(token.to_string());
        } else if !seen.contains(&lower) {
            seen.insert(lower.clone());
        } else {
            continue;
        }
        if !STOPWORDS.contains(&lower.as_str()) {
            terms.push(token.to_string());
            if terms.len() >= MAX_TERMS {
                break;
            }
        }
    }

    let chosen = if terms.is_empty() { fallback } else { terms };
    let mut out = String::new();
    for term in chosen {
        let needed = if out.is_empty() {
            term.chars().count()
        } else {
            1 + term.chars().count()
        };
        if !out.is_empty() && out.chars().count() + needed > MAX_CHARS {
            break;
        }
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(&term);
    }
    out
}

fn clip_chars(text: &str, max: usize) -> String {
    let trimmed = text.trim();
    if trimmed.chars().count() <= max {
        trimmed.to_string()
    } else {
        format!("{}...", trimmed.chars().take(max).collect::<String>())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::SearchBackendKind;
    use async_trait::async_trait;
    use serde_json::json;
    use std::time::Duration;
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    struct KeywordEmbedder;

    #[async_trait]
    impl TextEmbedder for KeywordEmbedder {
        fn model_id(&self) -> &str {
            "keyword-test"
        }

        fn dimensions(&self) -> usize {
            2
        }

        async fn embed_texts(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, CharlotteError> {
            Ok(texts
                .iter()
                .map(|t| {
                    let lower = t.to_ascii_lowercase();
                    if lower.contains("evolutionary") || lower.contains("archive") {
                        vec![1.0, 0.0]
                    } else {
                        vec![0.0, 1.0]
                    }
                })
                .collect())
        }
    }

    #[tokio::test]
    async fn find_prior_work_ranks_reads_top_three_and_extracts_references() {
        let searx = MockServer::start().await;
        let arxiv = MockServer::start().await;
        let paper_host = MockServer::start().await;

        let paper_url = format!("{}/paper/evo-archive", paper_host.uri());
        let cited_url = format!("{}/paper/cited-prior", paper_host.uri());

        Mock::given(method("GET"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "application/atom+xml")
                    .set_body_string(
                        r#"<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom"></feed>"#,
                    ),
            )
            .mount(&arxiv)
            .await;

        Mock::given(method("GET"))
            .and(path("/search"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "results": [
                    {
                        "title": "Evolutionary Idea Archive for Novelty Search",
                        "url": paper_url,
                        "content": "Uses an archive of failed hypotheses with evolutionary rounds.",
                        "engine": "pubmed"
                    },
                    {
                        "title": "Unrelated Cooking Recipes",
                        "url": "https://example.org/cooking",
                        "content": "Sourdough bread fermentation notes.",
                        "engine": "google scholar"
                    }
                ],
                "unresponsive_engines": []
            })))
            .mount(&searx)
            .await;

        let html = format!(
            "<html><body><h1>Evolutionary Idea Archive for Novelty Search</h1>\
             <p>We keep an archive of rejected ideas across rounds.</p>\
             <h2>References</h2>\
             <p>[1] Prior Archive Method. <a href=\"{cited_url}\">{cited_url}</a></p>\
             </body></html>"
        );
        Mock::given(method("GET"))
            .and(path("/paper/evo-archive"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/html")
                    .set_body_string(html),
            )
            .mount(&paper_host)
            .await;

        let http = crate::config::http_client_from_env().expect("http");
        let search_config =
            SearchConfig::new(SearchBackendKind::Searxng, searx.uri(), Duration::ZERO);
        let policy = UrlPolicy {
            block_private_ips: false,
            ..Default::default()
        };

        let result = find_prior_work(
            &http,
            &search_config,
            &policy,
            &KeywordEmbedder,
            "evolutionary archive of failed ideas",
            "score candidates across rounds",
            &PriorWorkOptions {
                include_web: true,
                max_read_papers: 3,
                max_reference_lookups: 3,
                arxiv_api_url: Some(format!("{}/api/query", arxiv.uri())),
                ..Default::default()
            },
        )
        .await
        .expect("find_prior_work");

        assert!(!result.matches.is_empty());
        assert_eq!(
            result.matches[0].title,
            "Evolutionary Idea Archive for Novelty Search"
        );
        assert!(result.matches[0].excerpt.is_some());
        assert_eq!(result.matches[0].read_method, Some(PaperReadMethod::Html));
        assert!(
            result
                .matches
                .iter()
                .any(|m| m.source == "reference" && m.url == cited_url),
            "expected extracted reference link in matches: {:?}",
            result.matches
        );
    }

    #[test]
    fn build_search_query_extracts_concise_keywords() {
        let q = build_search_query(
            "Implement an adaptive eviction strategy for KV caches that prioritizes high-frequency access patterns based on learned user preferences from prior corrections.",
            "Utilize machine learning models to predict cache misses.",
        );
        let words: Vec<&str> = q.split_whitespace().collect();
        assert!(words.len() <= 7, "expected <= 7 keywords, got: {q}");
        assert!(q.len() <= 96, "expected <= 96 chars, got: {q}");
        assert!(q.contains("adaptive"));
        assert!(q.contains("eviction"));
        assert!(q.contains("KV"));
        assert!(!q.contains("Implement"));
    }
}
