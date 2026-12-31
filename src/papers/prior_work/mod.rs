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

mod candidate;
mod screen;

pub use screen::{
    ScreenMatch, require_typesafe_credentials, require_typesafe_credentials_from,
    screen_idea_claim, screen_prior_work_matches, typesafe_credentials, typesafe_credentials_from,
};

use candidate::{
    build_round_query, build_search_query, candidate_from_reference, clip_chars, dedupe_candidates,
};

const DEFAULT_EXCERPT_CHARS: usize = 2_400;
const WEAK_PRIOR_WORK_SCORE: f32 = 0.25;

/// One claim and mechanism pair for [`find_prior_work_batch`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PriorWorkClaim {
    pub claim: String,
    pub mechanism: String,
}

/// Source already collected during research and reused as a prior-work candidate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PriorWorkSeed {
    pub title: String,
    pub url: String,
    pub source: String,
}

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
    /// When set, System One drops obviously unrelated candidates before paper reads.
    pub screen: Option<superglue::providers::ProviderCredentials>,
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
            screen: None,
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
    let mut results = find_prior_work_batch(
        http,
        search_config,
        policy,
        embedder,
        "",
        &[PriorWorkClaim {
            claim: claim.to_string(),
            mechanism: mechanism.to_string(),
        }],
        &[],
        options,
    )
    .await?;
    results.pop().ok_or_else(|| {
        CharlotteError::msg("find_prior_work produced no result for the requested claim")
    })
}

/// Search once for a round of claims, then rank and read per claim.
///
/// A shared topic query fills one candidate pool. Each claim is ranked against that
/// pool. If the best score is weak, that claim runs its own query. Paper reads are
/// cached so overlapping top hits are fetched once.
#[allow(clippy::too_many_arguments)]
pub async fn find_prior_work_batch(
    http: &HttpClient,
    search_config: &SearchConfig,
    policy: &UrlPolicy,
    embedder: &dyn TextEmbedder,
    topic: &str,
    claims: &[PriorWorkClaim],
    seeds: &[PriorWorkSeed],
    options: &PriorWorkOptions,
) -> Result<Vec<PriorWorkResult>, CharlotteError> {
    if claims.is_empty() {
        return Ok(Vec::new());
    }

    let pairs: Vec<(String, String)> = claims
        .iter()
        .map(|item| (item.claim.clone(), item.mechanism.clone()))
        .collect();
    let round_query = if topic.trim().is_empty() && claims.len() == 1 {
        let only = claims.first().ok_or_else(|| {
            CharlotteError::msg("find_prior_work_batch requires at least one claim")
        })?;
        build_search_query(&only.claim, &only.mechanism)
    } else {
        build_round_query(topic, &pairs)
    };

    let mut pool = retrieve_prior_work_pool(http, search_config, &round_query, options).await?;
    for seed in seeds {
        if seed.url.trim().is_empty() && seed.title.trim().is_empty() {
            continue;
        }
        pool.candidates.push(Candidate::from_seed(
            seed.title.trim(),
            seed.url.trim(),
            seed.source.trim(),
        ));
    }
    pool.candidates = dedupe_candidates(pool.candidates);

    let mut out = Vec::with_capacity(claims.len());
    for item in claims {
        let claim = item.claim.trim();
        let mechanism = item.mechanism.trim();
        if claim.is_empty() && mechanism.is_empty() {
            return Err(CharlotteError::msg(
                "find_prior_work requires a non-empty claim or mechanism",
            ));
        }
        out.push(
            score_prior_work_claim(
                http,
                search_config,
                policy,
                embedder,
                claim,
                mechanism,
                &round_query,
                &pool,
                options,
            )
            .await?,
        );
    }
    Ok(out)
}

struct PriorWorkPool {
    candidates: Vec<Candidate>,
    sources_ok: Vec<String>,
    sources_failed: Vec<PaperSourceFailure>,
    incomplete: bool,
}

async fn retrieve_prior_work_pool(
    http: &HttpClient,
    search_config: &SearchConfig,
    query: &str,
    options: &PriorWorkOptions,
) -> Result<PriorWorkPool, CharlotteError> {
    let paper_res = search_papers(
        http,
        search_config,
        query,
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
            query,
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

    Ok(PriorWorkPool {
        candidates: dedupe_candidates(candidates),
        sources_ok,
        sources_failed,
        incomplete,
    })
}

#[allow(clippy::too_many_arguments)]
async fn score_prior_work_claim(
    http: &HttpClient,
    search_config: &SearchConfig,
    policy: &UrlPolicy,
    embedder: &dyn TextEmbedder,
    claim: &str,
    mechanism: &str,
    round_query: &str,
    pool: &PriorWorkPool,
    options: &PriorWorkOptions,
) -> Result<PriorWorkResult, CharlotteError> {
    let mut queries = vec![round_query.to_string()];
    let mut candidates = pool.candidates.clone();
    let mut sources_ok = pool.sources_ok.clone();
    let mut sources_failed = pool.sources_failed.clone();
    let mut incomplete = pool.incomplete;

    if !candidates.is_empty() {
        let query_text = format!("{claim}\n{mechanism}").trim().to_string();
        rank_candidates(embedder, &query_text, &mut candidates).await?;
    }

    let best = candidates
        .first()
        .map(|cand| cand.semantic_score)
        .unwrap_or(0.0);
    let claim_query = build_search_query(claim, mechanism);
    if best < WEAK_PRIOR_WORK_SCORE && claim_query != round_query {
        let extra = retrieve_prior_work_pool(http, search_config, &claim_query, options).await?;
        queries.push(claim_query);
        candidates.extend(extra.candidates);
        sources_ok.extend(extra.sources_ok);
        sources_failed.extend(extra.sources_failed);
        incomplete |= extra.incomplete;
        candidates = dedupe_candidates(candidates);
    }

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
    candidates = screen_candidates(http, claim, mechanism, candidates, options).await?;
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
        candidates = screen_candidates(http, claim, mechanism, candidates, options).await?;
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

async fn screen_candidates(
    http: &HttpClient,
    claim: &str,
    mechanism: &str,
    candidates: Vec<Candidate>,
    options: &PriorWorkOptions,
) -> Result<Vec<Candidate>, CharlotteError> {
    let Some(credentials) = options.screen.as_ref() else {
        return Ok(candidates);
    };
    if candidates.is_empty() {
        return Ok(candidates);
    }
    let snippets: Vec<String> = candidates
        .iter()
        .map(|cand| {
            cand.excerpt
                .clone()
                .or_else(|| cand.abstract_text.clone())
                .unwrap_or_default()
        })
        .collect();
    let offered: Vec<screen::ScreenMatch<'_>> = candidates
        .iter()
        .zip(snippets.iter())
        .map(|(cand, snippet)| screen::ScreenMatch {
            title: cand.title.as_str(),
            url: cand.url.as_str(),
            snippet: snippet.as_str(),
        })
        .collect();
    let keep =
        screen::screen_prior_work_matches(http, credentials, claim, mechanism, &offered).await?;
    Ok(candidates
        .into_iter()
        .zip(keep)
        .filter_map(|(cand, keep)| keep.then_some(cand))
        .collect())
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

#[cfg(test)]
mod tests;
