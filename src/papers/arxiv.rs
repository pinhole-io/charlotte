//! Direct arXiv Atom API client with a shared single-connection 3-second limiter.

use std::collections::HashMap;
use std::sync::{LazyLock, OnceLock};
use std::time::{Duration, Instant};

use superglue::http::{ClientConfig, HttpClient, RetryPolicy};
use tokio::sync::Mutex;
use tokio::time::sleep;

use crate::error::CharlotteError;
use crate::papers::{Paper, extract_arxiv_id, normalize_doi, strip_arxiv_version};

/// Official arXiv Atom query endpoint.
pub const DEFAULT_ARXIV_API_URL: &str = "https://export.arxiv.org/api/query";

/// Minimum delay enforced between arXiv API requests per arXiv terms of use.
pub const ARXIV_MIN_INTERVAL: Duration = Duration::from_secs(3);

const ARXIV_REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
const ARXIV_CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
const ARXIV_429_RETRY_DELAY: Duration = Duration::from_secs(5);
const ARXIV_429_COOLDOWN: Duration = Duration::from_secs(15);
const ARXIV_429_MAX_ATTEMPTS: u32 = 3;
const ARXIV_429_MAX_WAIT: Duration = Duration::from_secs(30);

/// Earliest instant the next live arXiv API call may start.
static ARXIV_NEXT_ALLOWED: LazyLock<Mutex<Option<Instant>>> = LazyLock::new(|| Mutex::new(None));
static ARXIV_HTTP_CLIENT: OnceLock<HttpClient> = OnceLock::new();
static ARXIV_SEARCH_CACHE: LazyLock<Mutex<HashMap<ArxivSearchCacheKey, CachedArxivSearch>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

const ARXIV_SEARCH_CACHE_TTL: Duration = Duration::from_secs(15 * 60);
const ARXIV_SEARCH_CACHE_MAX_ENTRIES: usize = 256;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct ArxivSearchCacheKey {
    base_url: String,
    query: String,
    max_results: usize,
}

#[derive(Debug, Clone)]
struct CachedArxivSearch {
    papers: Vec<Paper>,
    stored_at: Instant,
}

fn arxiv_http_client(fallback: &HttpClient) -> HttpClient {
    if let Some(cached) = ARXIV_HTTP_CLIENT.get() {
        return cached.clone();
    }
    let mut cfg = ClientConfig {
        timeout: ARXIV_REQUEST_TIMEOUT,
        connect_timeout: ARXIV_CONNECT_TIMEOUT,
        retry: RetryPolicy {
            max_retries: 0,
            ..RetryPolicy::default()
        },
        ..fallback.config.clone()
    };
    cfg.quota_per_second = None;
    let built = HttpClient::new(cfg).unwrap_or_else(|_| fallback.clone());
    ARXIV_HTTP_CLIENT.get_or_init(|| built).clone()
}

/// Search arXiv for papers matching `query`.
pub async fn search_arxiv(
    http: &HttpClient,
    query: &str,
    max_results: usize,
) -> Result<Vec<Paper>, CharlotteError> {
    search_arxiv_at(http, DEFAULT_ARXIV_API_URL, query, max_results, true).await
}

/// Fetch one arXiv paper's metadata by its arXiv identifier.
pub async fn fetch_arxiv_by_id(
    http: &HttpClient,
    arxiv_id: &str,
) -> Result<Option<Paper>, CharlotteError> {
    let clean = extract_arxiv_id(arxiv_id)
        .ok_or_else(|| CharlotteError::msg(format!("invalid arXiv id: {arxiv_id}")))?;
    let base_id = strip_arxiv_version(&clean);
    let url = format!(
        "{DEFAULT_ARXIV_API_URL}?id_list={}&max_results=1",
        urlencoding::encode(&base_id)
    );
    let bytes = throttled_arxiv_get(http, &url, true).await?;
    let mut papers = parse_arxiv_atom(&bytes)?;
    Ok(papers.pop())
}

pub(crate) async fn search_arxiv_at(
    http: &HttpClient,
    base_url: &str,
    query: &str,
    max_results: usize,
    enforce_rate_limit: bool,
) -> Result<Vec<Paper>, CharlotteError> {
    let trimmed = query.trim();
    if trimmed.is_empty() {
        return Err(CharlotteError::msg("arXiv query must not be empty"));
    }
    let max_results = max_results.clamp(1, 25);
    let cache_key = ArxivSearchCacheKey {
        base_url: base_url.trim().trim_end_matches('/').to_string(),
        query: trimmed
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .to_ascii_lowercase(),
        max_results,
    };
    if let Some(hit) = arxiv_search_cache_get(&cache_key).await {
        return Ok(hit);
    }
    let compact = compact_arxiv_query(trimmed);
    let search_query = format!("all:{compact}");
    let url = format!(
        "{}?search_query={}&start=0&max_results={max_results}",
        base_url.trim_end_matches('/'),
        urlencoding::encode(&search_query)
    );
    let bytes = throttled_arxiv_get(http, &url, enforce_rate_limit).await?;
    let papers = parse_arxiv_atom(&bytes)?;
    arxiv_search_cache_put(cache_key, papers.clone()).await;
    Ok(papers)
}

async fn arxiv_search_cache_get(key: &ArxivSearchCacheKey) -> Option<Vec<Paper>> {
    let mut cache = ARXIV_SEARCH_CACHE.lock().await;
    let entry = cache.get(key)?;
    if entry.stored_at.elapsed() > ARXIV_SEARCH_CACHE_TTL {
        cache.remove(key);
        return None;
    }
    Some(entry.papers.clone())
}

async fn arxiv_search_cache_put(key: ArxivSearchCacheKey, papers: Vec<Paper>) {
    let mut cache = ARXIV_SEARCH_CACHE.lock().await;
    if cache.len() >= ARXIV_SEARCH_CACHE_MAX_ENTRIES {
        cache.retain(|_, entry| entry.stored_at.elapsed() <= ARXIV_SEARCH_CACHE_TTL);
    }
    if cache.len() >= ARXIV_SEARCH_CACHE_MAX_ENTRIES
        && let Some(oldest) = cache
            .iter()
            .min_by_key(|(_, entry)| entry.stored_at)
            .map(|(k, _)| k.clone())
    {
        cache.remove(&oldest);
    }
    cache.insert(
        key,
        CachedArxivSearch {
            papers,
            stored_at: Instant::now(),
        },
    );
}

async fn throttled_arxiv_get(
    http: &HttpClient,
    url: &str,
    enforce_rate_limit: bool,
) -> Result<Vec<u8>, CharlotteError> {
    if !enforce_rate_limit {
        return http
            .get(url)
            .await
            .map(|b| b.to_vec())
            .map_err(|e| CharlotteError::msg(format!("arXiv request failed: {e}")));
    }

    let client = arxiv_http_client(http);
    // Hold the mutex across wait + request so at most one connection runs at a time,
    // spaced by at least ARXIV_MIN_INTERVAL (and cooled down cleanly after HTTP 429).
    let mut next_allowed = ARXIV_NEXT_ALLOWED.lock().await;
    if let Some(deadline) = *next_allowed {
        let now = Instant::now();
        if now < deadline {
            sleep(deadline.saturating_duration_since(now)).await;
        }
    }
    let mut attempt = 0;
    loop {
        match client.get(url).await {
            Ok(bytes) => {
                *next_allowed = Some(Instant::now() + ARXIV_MIN_INTERVAL);
                return Ok(bytes.to_vec());
            }
            Err(err)
                if err.status().is_some_and(|status| status.as_u16() == 429)
                    && attempt + 1 < ARXIV_429_MAX_ATTEMPTS =>
            {
                let fallback = if attempt == 0 {
                    ARXIV_429_RETRY_DELAY
                } else {
                    ARXIV_429_COOLDOWN
                };
                let delay = err
                    .retry_after_hint()
                    .unwrap_or(fallback)
                    .min(ARXIV_429_MAX_WAIT);
                tracing::warn!(
                    attempt = attempt + 1,
                    delay_ms = delay.as_millis() as u64,
                    "arXiv returned 429 Rate exceeded; cooling down before retry"
                );
                sleep(delay).await;
                attempt += 1;
            }
            Err(err) => {
                let extra = if err.status().is_some_and(|status| status.as_u16() == 429) {
                    ARXIV_429_COOLDOWN
                } else {
                    ARXIV_MIN_INTERVAL
                };
                *next_allowed = Some(Instant::now() + extra);
                return Err(CharlotteError::msg(format!("arXiv request failed: {err}")));
            }
        }
    }
}

/// Parse an arXiv Atom XML response into normalized [`Paper`] entries.
pub fn parse_arxiv_atom(bytes: &[u8]) -> Result<Vec<Paper>, CharlotteError> {
    let feed = feed_rs::parser::parse(bytes)
        .map_err(|e| CharlotteError::msg(format!("invalid arXiv Atom feed: {e}")))?;

    let mut out = Vec::with_capacity(feed.entries.len());
    for entry in feed.entries {
        let arxiv_id = extract_arxiv_id(&entry.id);
        let title = entry
            .title
            .map(|t| collapse_ws(&t.content))
            .unwrap_or_default();
        if title.is_empty() {
            continue;
        }

        let authors = entry
            .authors
            .into_iter()
            .filter_map(|p| p.name.as_deref().map(collapse_ws))
            .filter(|name| !name.is_empty())
            .collect();

        let abstract_text = entry
            .summary
            .map(|s| collapse_ws(&s.content))
            .filter(|s| !s.is_empty());

        let year = entry
            .published
            .or(entry.updated)
            .and_then(|dt| u16::try_from(dt.year()).ok());

        let mut pdf_url = None;
        let mut doi = None;
        let mut abs_url = None;

        for link in &entry.links {
            let href = link.href.trim();
            if href.is_empty() {
                continue;
            }
            let title_attr = link.title.as_deref().unwrap_or("");
            let media_type = link.media_type.as_deref().unwrap_or("");
            if title_attr.eq_ignore_ascii_case("pdf")
                || media_type.eq_ignore_ascii_case("application/pdf")
            {
                pdf_url = Some(to_https_arxiv(href));
            } else if title_attr.eq_ignore_ascii_case("doi") || href.contains("doi.org/") {
                if let Some(d) = normalize_doi(href) {
                    doi = Some(d);
                }
            } else if link.rel.as_deref() == Some("alternate") {
                abs_url = Some(to_https_arxiv(href));
            }
        }

        let (url, html_url, resolved_pdf) = if let Some(ref id) = arxiv_id {
            let base = strip_arxiv_version(id);
            (
                abs_url.unwrap_or_else(|| format!("https://arxiv.org/abs/{base}")),
                Some(format!("https://arxiv.org/html/{base}")),
                pdf_url.or_else(|| Some(format!("https://arxiv.org/pdf/{base}"))),
            )
        } else {
            (abs_url.unwrap_or_else(|| entry.id.clone()), None, pdf_url)
        };

        let id = arxiv_id
            .as_deref()
            .map(|aid| format!("arxiv:{}", strip_arxiv_version(aid)))
            .unwrap_or_else(|| url.clone());

        out.push(Paper {
            id,
            title,
            authors,
            year,
            abstract_text,
            url,
            pdf_url: resolved_pdf,
            html_url,
            doi,
            arxiv_id,
            source: "arxiv".to_string(),
            venue: Some("arXiv".to_string()),
        });
    }

    Ok(out)
}

fn to_https_arxiv(url: &str) -> String {
    url.replacen("http://arxiv.org/", "https://arxiv.org/", 1)
}

fn collapse_ws(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn compact_arxiv_query(raw: &str) -> String {
    const STOPWORDS: &[&str] = &[
        "a", "an", "the", "and", "or", "for", "of", "to", "in", "on", "at", "with", "without",
        "by", "from", "as", "into", "that", "this", "is", "are",
    ];
    let tokens: Vec<&str> = raw.split_whitespace().collect();
    if tokens.len() <= 5 {
        return tokens.join(" ");
    }
    let mut kept = Vec::new();
    for raw_tok in &tokens {
        let tok = raw_tok.trim_matches(|c: char| !c.is_alphanumeric() && c != '-' && c != '+');
        if tok.len() < 2 {
            continue;
        }
        let lower = tok.to_ascii_lowercase();
        if STOPWORDS.contains(&lower.as_str()) {
            continue;
        }
        kept.push(tok);
        if kept.len() >= 6 {
            break;
        }
    }
    if kept.is_empty() {
        tokens.into_iter().take(6).collect::<Vec<_>>().join(" ")
    } else {
        kept.join(" ")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wiremock::matchers::{method, path, query_param};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    const SAMPLE_ATOM: &[u8] = br#"<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <title>ArXiv Query</title>
  <entry>
    <id>http://arxiv.org/abs/2312.10997v5</id>
    <updated>2024-03-27T17:00:00Z</updated>
    <published>2023-12-18T18:00:00Z</published>
    <title>Retrieval-Augmented Generation for
      Large Language Models: A Survey</title>
    <summary>  RAG combines retrieval with generation.  </summary>
    <author><name>Yunfan Gao</name></author>
    <author><name>Haofen Wang</name></author>
    <link href="http://arxiv.org/abs/2312.10997v5" rel="alternate" type="text/html"/>
    <link title="pdf" href="http://arxiv.org/pdf/2312.10997v5" rel="related" type="application/pdf"/>
    <link title="doi" href="http://dx.doi.org/10.1000/rag.2023" rel="related"/>
  </entry>
</feed>"#;

    #[test]
    fn parses_arxiv_atom_entry_fields() {
        let papers = parse_arxiv_atom(SAMPLE_ATOM).expect("parse atom");
        assert_eq!(papers.len(), 1);
        let p = &papers[0];
        assert_eq!(p.id, "arxiv:2312.10997");
        assert_eq!(p.arxiv_id.as_deref(), Some("2312.10997v5"));
        assert_eq!(
            p.title,
            "Retrieval-Augmented Generation for Large Language Models: A Survey"
        );
        assert_eq!(p.authors, vec!["Yunfan Gao", "Haofen Wang"]);
        assert_eq!(p.year, Some(2023));
        assert_eq!(
            p.abstract_text.as_deref(),
            Some("RAG combines retrieval with generation.")
        );
        assert_eq!(
            p.html_url.as_deref(),
            Some("https://arxiv.org/html/2312.10997")
        );
        assert_eq!(
            p.pdf_url.as_deref(),
            Some("https://arxiv.org/pdf/2312.10997v5")
        );
        assert_eq!(p.doi.as_deref(), Some("10.1000/rag.2023"));
    }

    #[tokio::test]
    async fn search_arxiv_queries_atom_endpoint() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/api/query"))
            .and(query_param("search_query", "all:rag survey"))
            .and(query_param("max_results", "3"))
            .respond_with(ResponseTemplate::new(200).set_body_bytes(SAMPLE_ATOM))
            .expect(1)
            .mount(&server)
            .await;

        let http = crate::config::http_client_from_env().expect("http");
        let papers = search_arxiv_at(
            &http,
            &format!("{}/api/query", server.uri()),
            "rag survey",
            3,
            false,
        )
        .await
        .expect("search_arxiv_at");
        assert_eq!(papers.len(), 1);
        assert_eq!(papers[0].arxiv_id.as_deref(), Some("2312.10997v5"));

        let cached = search_arxiv_at(
            &http,
            &format!("{}/api/query", server.uri()),
            "rag survey",
            3,
            false,
        )
        .await
        .expect("cached arxiv search");
        assert_eq!(cached.len(), 1);
        assert_eq!(cached[0].arxiv_id.as_deref(), Some("2312.10997v5"));
    }

    #[tokio::test]
    async fn search_arxiv_retries_after_rate_limit() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/api/query"))
            .and(query_param("search_query", "all:rate limit retry"))
            .respond_with(
                ResponseTemplate::new(429)
                    .insert_header("Retry-After", "0")
                    .set_body_string("Rate exceeded"),
            )
            .up_to_n_times(1)
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/query"))
            .and(query_param("search_query", "all:rate limit retry"))
            .respond_with(ResponseTemplate::new(200).set_body_bytes(SAMPLE_ATOM))
            .expect(1)
            .mount(&server)
            .await;

        let http = crate::config::http_client_from_env().expect("http");
        let papers = search_arxiv_at(
            &http,
            &format!("{}/api/query", server.uri()),
            "rate limit retry",
            3,
            true,
        )
        .await
        .expect("arxiv retry");
        assert_eq!(papers.len(), 1);
        assert_eq!(papers[0].arxiv_id.as_deref(), Some("2312.10997v5"));
    }

    #[test]
    fn compacts_long_prose_queries_for_arxiv() {
        assert_eq!(compact_arxiv_query("rag survey"), "rag survey");
        assert_eq!(
            compact_arxiv_query("adaptive caching mechanisms in database management systems"),
            "adaptive caching mechanisms database management systems"
        );
        assert_eq!(
            compact_arxiv_query(
                "Sub-millisecond KV cache eviction without recomputation for long-context LLM serving"
            ),
            "Sub-millisecond KV cache eviction recomputation long-context"
        );
    }
}
