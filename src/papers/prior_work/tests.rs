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
    let search_config = SearchConfig::new(SearchBackendKind::Searxng, searx.uri(), Duration::ZERO);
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

#[tokio::test]
async fn find_prior_work_batch_ranks_two_claims_from_one_search() {
    let searx = MockServer::start().await;
    let arxiv = MockServer::start().await;
    let paper_host = MockServer::start().await;
    let paper_url = format!("{}/paper/evo-archive", paper_host.uri());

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
            "results": [{
                "title": "Evolutionary Idea Archive for Novelty Search",
                "url": paper_url,
                "content": "Uses an archive of failed hypotheses with evolutionary rounds.",
                "engine": "pubmed"
            }],
            "unresponsive_engines": []
        })))
        .expect(2)
        .mount(&searx)
        .await;

    Mock::given(method("GET"))
        .and(path("/paper/evo-archive"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/html")
                .set_body_string(
                    "<html><body><h1>Evolutionary Idea Archive for Novelty Search</h1>\
                     <p>We keep an archive of rejected ideas across rounds.</p></body></html>",
                ),
        )
        .mount(&paper_host)
        .await;

    let http = crate::config::http_client_from_env().expect("http");
    let search_config = SearchConfig::new(SearchBackendKind::Searxng, searx.uri(), Duration::ZERO);
    let policy = UrlPolicy {
        block_private_ips: false,
        ..Default::default()
    };
    let results = find_prior_work_batch(
        &http,
        &search_config,
        &policy,
        &KeywordEmbedder,
        "evolutionary idea archive",
        &[
            PriorWorkClaim {
                claim: "evolutionary archive of failed ideas".to_string(),
                mechanism: "score candidates across rounds".to_string(),
            },
            PriorWorkClaim {
                claim: "keep an evolutionary archive of rejected hypotheses".to_string(),
                mechanism: "rank archive entries each round".to_string(),
            },
        ],
        &[],
        &PriorWorkOptions {
            include_web: true,
            max_read_papers: 1,
            max_reference_lookups: 0,
            arxiv_api_url: Some(format!("{}/api/query", arxiv.uri())),
            ..Default::default()
        },
    )
    .await
    .expect("find_prior_work_batch");

    assert_eq!(results.len(), 2);
    assert_eq!(
        results[0].matches[0].title,
        "Evolutionary Idea Archive for Novelty Search"
    );
    assert_eq!(
        results[1].matches[0].title,
        "Evolutionary Idea Archive for Novelty Search"
    );
}

#[tokio::test]
async fn system_one_screen_drops_junk_before_keeping_matches() {
    let searx = MockServer::start().await;
    let arxiv = MockServer::start().await;
    let paper_host = MockServer::start().await;
    let typesafe = MockServer::start().await;
    let paper_url = format!("{}/paper/evo-archive", paper_host.uri());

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

    Mock::given(method("GET"))
        .and(path("/paper/evo-archive"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/html")
                .set_body_string(
                    "<html><body><h1>Evolutionary Idea Archive for Novelty Search</h1>\
                     <p>We keep an archive of rejected ideas across rounds.</p></body></html>",
                ),
        )
        .mount(&paper_host)
        .await;

    Mock::given(method("POST"))
        .and(path("/v1/systemone"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "model": "jev-latest",
            "answers": {
                "keep_0": { "type": "noul", "noul": 0.93 },
                "keep_1": { "type": "noul", "noul": 0.07 }
            },
            "usage": { "input_tokens": 8, "output_tokens": 2 }
        })))
        .mount(&typesafe)
        .await;

    let http = crate::config::http_client_from_env().expect("http");
    let search_config = SearchConfig::new(SearchBackendKind::Searxng, searx.uri(), Duration::ZERO);
    let policy = UrlPolicy {
        block_private_ips: false,
        ..Default::default()
    };
    let mut creds = superglue::providers::ProviderCredentials::new();
    creds.insert_key(superglue::providers::ProviderId::TypeSafe, "ts-test");
    creds.insert_base_url(superglue::providers::ProviderId::TypeSafe, typesafe.uri());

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
            max_reference_lookups: 0,
            arxiv_api_url: Some(format!("{}/api/query", arxiv.uri())),
            screen: Some(creds),
            ..Default::default()
        },
    )
    .await
    .expect("find_prior_work");

    assert!(
        result
            .matches
            .iter()
            .any(|item| item.title.contains("Evolutionary Idea Archive")),
        "expected kept discovery match: {:?}",
        result.matches
    );
    assert!(
        result
            .matches
            .iter()
            .all(|item| !item.title.contains("Cooking")),
        "expected cooking junk to be dropped: {:?}",
        result.matches
    );
}
