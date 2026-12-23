//! Text embeddings via SuperGlue and cosine similarity helpers.

use async_trait::async_trait;
use superglue::embeddings::{EmbeddingInput, EmbeddingRequest, embed};
use superglue::http::HttpClient;
use superglue::providers::{ProviderCredentials, ProviderId};

use crate::error::CharlotteError;

/// Default SuperGlue embedding model id.
pub const DEFAULT_EMBEDDING_MODEL: &str = "openai:text-embedding-3-small";
/// Default embedding vector dimensions.
pub const DEFAULT_EMBEDDING_DIMS: usize = 1536;

const EMBED_BATCH_SIZE: usize = 48;

/// Text-to-vector embedder used by the paper library and prior-work ranking.
#[async_trait]
pub trait TextEmbedder: Send + Sync {
    fn model_id(&self) -> &str;
    fn dimensions(&self) -> usize;
    async fn embed_texts(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, CharlotteError>;
}

/// SuperGlue-backed text embedder (`POST /v1/embeddings` or provider equivalent).
#[derive(Clone)]
pub struct SuperGlueEmbedder {
    http: HttpClient,
    credentials: ProviderCredentials,
    model_id: String,
    dims: usize,
}

impl SuperGlueEmbedder {
    /// Construct an embedder from explicit provider credentials.
    pub fn new(
        http: HttpClient,
        base_url: &str,
        api_key: &str,
        model_id: &str,
        dimensions: usize,
    ) -> Result<Self, CharlotteError> {
        let model_id = model_id.trim();
        let api_key = api_key.trim();
        if model_id.is_empty() {
            return Err(CharlotteError::msg("embedding model id must not be empty"));
        }
        if api_key.is_empty() {
            return Err(CharlotteError::msg("embedding API key must not be empty"));
        }
        let mut credentials = ProviderCredentials::new();
        credentials.insert_key(ProviderId::OpenAi, api_key);
        let trimmed_base = base_url.trim().trim_end_matches('/');
        if !trimmed_base.is_empty() {
            credentials.insert_base_url(ProviderId::OpenAi, trimmed_base);
        }
        Ok(Self {
            http,
            credentials,
            model_id: model_id.to_string(),
            dims: dimensions.max(1),
        })
    }

    /// Build from environment variables (`CHARLOTTE_EMBEDDING_MODEL` or `PORQUE_EMBEDDING_MODEL`,
    /// `CHARLOTTE_EMBEDDING_DIMS` or `QDRANT_DIMS`, and `OPENAI_API_KEY` / `OPENAI_BASE_URL`).
    pub fn from_env(http: HttpClient) -> Result<Self, CharlotteError> {
        let model = first_non_empty_env(&["CHARLOTTE_EMBEDDING_MODEL", "PORQUE_EMBEDDING_MODEL"])
            .unwrap_or_else(|| DEFAULT_EMBEDDING_MODEL.to_string());
        let dims = first_non_empty_env(&["CHARLOTTE_EMBEDDING_DIMS", "QDRANT_DIMS"])
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&d| d > 0)
            .unwrap_or(DEFAULT_EMBEDDING_DIMS);
        let credentials = ProviderCredentials::from_env();
        let api_key = std::env::var("OPENAI_API_KEY").unwrap_or_default();
        if api_key.trim().is_empty() {
            return Err(CharlotteError::msg(
                "OPENAI_API_KEY must be set for paper library embeddings",
            ));
        }
        let base_url = std::env::var("OPENAI_BASE_URL").unwrap_or_default();
        if base_url.trim().is_empty() {
            Ok(Self {
                http,
                credentials,
                model_id: model,
                dims,
            })
        } else {
            Self::new(http, &base_url, &api_key, &model, dims)
        }
    }
}

#[async_trait]
impl TextEmbedder for SuperGlueEmbedder {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn dimensions(&self) -> usize {
        self.dims
    }

    async fn embed_texts(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, CharlotteError> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let mut all = Vec::with_capacity(texts.len());
        for batch in texts.chunks(EMBED_BATCH_SIZE) {
            let clean: Vec<String> = batch
                .iter()
                .map(|t| {
                    let s = t.trim();
                    if s.is_empty() {
                        " ".to_string()
                    } else {
                        s.to_string()
                    }
                })
                .collect();
            let outcome = embed(
                &self.http,
                &self.credentials,
                EmbeddingRequest {
                    model: self.model_id.clone(),
                    input: EmbeddingInput::Texts(clean),
                    dimensions: Some(self.dims),
                },
            )
            .await
            .map_err(|e| CharlotteError::msg(format!("embedding failed: {e}")))?;

            let mut embeddings = outcome.embeddings;
            embeddings.sort_by_key(|e| e.index);
            if embeddings.len() != batch.len() {
                return Err(CharlotteError::msg(format!(
                    "embedding response count mismatch: expected {}, got {}",
                    batch.len(),
                    embeddings.len()
                )));
            }
            for item in embeddings {
                if item.vector.len() != self.dims {
                    return Err(CharlotteError::msg(format!(
                        "embedding dimension mismatch: expected {}, got {}",
                        self.dims,
                        item.vector.len()
                    )));
                }
                all.push(item.vector);
            }
        }
        Ok(all)
    }
}

/// Cosine similarity in `[-1.0, 1.0]` (`0.0` for zero or mismatched vectors).
#[must_use]
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let x = f64::from(x);
        let y = f64::from(y);
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom == 0.0 {
        0.0
    } else {
        (dot / denom) as f32
    }
}

fn first_non_empty_env(keys: &[&str]) -> Option<String> {
    keys.iter().find_map(|k| {
        std::env::var(k)
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    #[test]
    fn cosine_similarity_handles_orthogonal_and_identical() {
        assert!((cosine_similarity(&[1.0, 0.0], &[1.0, 0.0]) - 1.0).abs() < 1e-5);
        assert!(cosine_similarity(&[1.0, 0.0], &[0.0, 1.0]).abs() < 1e-5);
        assert_eq!(cosine_similarity(&[0.0, 0.0], &[1.0, 0.0]), 0.0);
    }

    #[tokio::test]
    async fn superglue_embedder_batches_via_openai_endpoint() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/embeddings"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "data": [
                    {"index": 1, "embedding": [0.0, 1.0]},
                    {"index": 0, "embedding": [1.0, 0.0]}
                ],
                "model": "text-embedding-3-small"
            })))
            .mount(&server)
            .await;

        let http = crate::config::http_client_from_env().expect("http");
        let embedder = SuperGlueEmbedder::new(
            http,
            &server.uri(),
            "not-a-real-key",
            "openai:text-embedding-3-small",
            2,
        )
        .expect("embedder");
        let vecs = embedder
            .embed_texts(&["first".to_string(), "second".to_string()])
            .await
            .expect("embed");
        assert_eq!(vecs, vec![vec![1.0, 0.0], vec![0.0, 1.0]]);
    }
}
