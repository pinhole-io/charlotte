//! Searchable Qdrant paper library with SuperGlue text embeddings.

use std::sync::Arc;

use qdrant_client::Qdrant;
use qdrant_client::qdrant::point_id::PointIdOptions;
use qdrant_client::qdrant::{
    Condition, CreateCollectionBuilder, CreateFieldIndexCollectionBuilder, DeletePointsBuilder,
    Distance, FieldType, Filter, Value as QdrantValue, VectorParamsBuilder,
};
use serde::{Deserialize, Serialize};
use serde_json::json;

pub use crate::embed::{
    DEFAULT_EMBEDDING_DIMS, DEFAULT_EMBEDDING_MODEL, SuperGlueEmbedder, TextEmbedder,
    cosine_similarity,
};
use crate::error::CharlotteError;
use crate::ingest::chunk::{Chunker, ChunkerConfig};
use crate::ingest::dedup::{DedupConfig, deduplicate_with_meta};
use crate::ingest::validate::{ValidatedChunk, ValidationPipeline, ValidatorConfig};
use crate::papers::Paper;
use crate::utils::qdrant_crud::{
    PointIdArg, QueryNearestOpts, UpsertRow, query_nearest, upsert_points,
};

/// Fixed Qdrant collection reserved for Charlotte's paper library.
pub const DEFAULT_PAPERS_COLLECTION: &str = "charlotte_papers";

/// Summary returned after adding or replacing a paper in [`PaperLibrary`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LibraryAddResult {
    pub paper_id: String,
    pub title: String,
    pub collection: String,
    pub chunks_stored: usize,
    pub duplicates_removed: usize,
    pub embedding_model: String,
}

/// One matching paper section returned by [`PaperLibrary::search_text`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LibraryHit {
    pub paper_id: String,
    pub title: String,
    pub year: Option<u16>,
    pub section: String,
    pub url: String,
    pub text: String,
    pub score: f32,
    pub chunk_index: usize,
}

/// Paper library stored in one isolated Qdrant collection.
#[derive(Clone)]
pub struct PaperLibrary {
    qdrant: Arc<Qdrant>,
    collection: String,
    embedder: Arc<dyn TextEmbedder>,
}

impl PaperLibrary {
    /// Create a library handle bound to a fixed collection name (default: [`DEFAULT_PAPERS_COLLECTION`]).
    ///
    /// Rejects empty names or `porque_*` collection names to isolate papers from Porque memories.
    pub fn new(
        qdrant: Arc<Qdrant>,
        collection: impl Into<String>,
        embedder: Arc<dyn TextEmbedder>,
    ) -> Result<Self, CharlotteError> {
        let collection = collection.into();
        let trimmed = collection.trim();
        if trimmed.is_empty() {
            return Err(CharlotteError::msg(
                "library collection name must not be empty",
            ));
        }
        if trimmed.to_ascii_lowercase().starts_with("porque") {
            return Err(CharlotteError::msg(
                "paper library collection must be separate from Porque memory collections",
            ));
        }
        Ok(Self {
            qdrant,
            collection: trimmed.to_string(),
            embedder,
        })
    }

    /// Fixed collection name for this library.
    #[must_use]
    pub fn collection(&self) -> &str {
        &self.collection
    }

    /// Create the papers Qdrant collection and `paper_id` keyword index if missing.
    pub async fn ensure_collection(&self) -> Result<(), CharlotteError> {
        let dims = u64::try_from(self.embedder.dimensions())
            .map_err(|_| CharlotteError::msg("embedding dimensions overflow"))?;
        let create = CreateCollectionBuilder::new(self.collection.as_str())
            .vectors_config(VectorParamsBuilder::new(dims, Distance::Cosine));
        match self.qdrant.create_collection(create).await {
            Ok(_) => {}
            Err(e) if is_qdrant_conflict(&e) => {}
            Err(e) => {
                return Err(CharlotteError::msg(format!(
                    "qdrant create collection: {e}"
                )));
            }
        }

        match self
            .qdrant
            .create_field_index(
                CreateFieldIndexCollectionBuilder::new(
                    self.collection.as_str(),
                    "paper_id",
                    FieldType::Keyword,
                )
                .wait(true),
            )
            .await
        {
            Ok(_) => {}
            Err(e) if is_qdrant_conflict(&e) => {}
            Err(e) => return Err(CharlotteError::msg(format!("qdrant create index: {e}"))),
        }

        Ok(())
    }

    /// Chunk, validate, deduplicate, embed, and store a paper (replacing any prior points for `paper.id`).
    pub async fn add_paper(
        &self,
        paper: &Paper,
        full_text: &str,
    ) -> Result<LibraryAddResult, CharlotteError> {
        let paper_id = paper.id.trim();
        if paper_id.is_empty() {
            return Err(CharlotteError::msg("paper.id must not be empty"));
        }
        let body = full_text.trim();
        if body.is_empty() {
            return Err(CharlotteError::msg("paper text must not be empty"));
        }

        self.ensure_collection().await?;

        let (chunks, duplicates_removed) = chunk_paper_sections(body)?;
        let texts: Vec<String> = chunks.iter().map(|c| c.text.clone()).collect();
        let vectors = self.embedder.embed_texts(&texts).await?;

        // Replace existing points for the same paper_id so re-adding updates cleanly.
        let delete_req = DeletePointsBuilder::new(self.collection.as_str())
            .points(Filter::must([Condition::matches(
                "paper_id",
                paper_id.to_string(),
            )]))
            .wait(true);
        self.qdrant
            .delete_points(delete_req)
            .await
            .map_err(|e| CharlotteError::msg(format!("qdrant delete prior paper chunks: {e}")))?;

        let model_id = self.embedder.model_id().to_string();
        let mut rows = Vec::with_capacity(chunks.len());
        for (idx, (chunk, vector)) in chunks.into_iter().zip(vectors).enumerate() {
            let point_uuid = deterministic_chunk_uuid(paper_id, idx);
            rows.push(UpsertRow {
                id: PointIdArg::Key(point_uuid),
                vector,
                payload: Some(json!({
                    "paper_id": paper_id,
                    "title": paper.title,
                    "year": paper.year,
                    "section": chunk.section,
                    "url": paper.url,
                    "source": paper.source,
                    "text": chunk.text,
                    "chunk_index": idx,
                    "embedding_model": model_id,
                })),
            });
        }

        let chunks_stored = rows.len();
        upsert_points(&self.qdrant, &self.collection, rows, true)
            .await
            .map_err(|e| CharlotteError::msg(format!("qdrant upsert paper chunks: {e}")))?;

        Ok(LibraryAddResult {
            paper_id: paper_id.to_string(),
            title: paper.title.clone(),
            collection: self.collection.clone(),
            chunks_stored,
            duplicates_removed,
            embedding_model: model_id,
        })
    }

    /// Semantic search over stored paper sections using a plain-text query.
    pub async fn search_text(
        &self,
        query: &str,
        limit: usize,
    ) -> Result<Vec<LibraryHit>, CharlotteError> {
        let trimmed = query.trim();
        if trimmed.is_empty() {
            return Err(CharlotteError::msg(
                "library search query must not be empty",
            ));
        }
        let mut vectors = self.embedder.embed_texts(&[trimmed.to_string()]).await?;
        let vector = vectors
            .pop()
            .ok_or_else(|| CharlotteError::msg("missing query embedding"))?;
        let limit = limit.clamp(1, 50) as u64;
        let resp = query_nearest(
            &self.qdrant,
            &self.collection,
            vector,
            QueryNearestOpts {
                limit,
                with_payload: true,
                with_vectors: false,
                ..Default::default()
            },
        )
        .await
        .map_err(|e| CharlotteError::msg(format!("qdrant library search: {e}")))?;

        let mut hits = Vec::with_capacity(resp.result.len());
        for sp in resp.result {
            let payload = &sp.payload;
            let paper_id = payload_str(payload.get("paper_id"));
            let title = payload_str(payload.get("title"));
            let section = payload_str(payload.get("section"));
            let url = payload_str(payload.get("url"));
            let text = payload_str(payload.get("text"));
            let year = payload_u64(payload.get("year")).and_then(|n| u16::try_from(n).ok());
            let chunk_index = payload_u64(payload.get("chunk_index")).unwrap_or(0) as usize;
            let fallback_id = match sp.id.and_then(|id| id.point_id_options) {
                Some(PointIdOptions::Uuid(s)) => s,
                Some(PointIdOptions::Num(n)) => n.to_string(),
                None => String::new(),
            };
            hits.push(LibraryHit {
                paper_id: if paper_id.is_empty() {
                    fallback_id
                } else {
                    paper_id
                },
                title,
                year,
                section,
                url,
                text,
                score: sp.score,
                chunk_index,
            });
        }
        Ok(hits)
    }
}

#[derive(Debug, Clone)]
struct SectionChunk {
    section: String,
    text: String,
}

fn chunk_paper_sections(body: &str) -> Result<(Vec<SectionChunk>, usize), CharlotteError> {
    let chunker = ChunkerConfig::Hierarchical {
        max_section_chars: 1800,
        subchunk_overlap: 200,
    };
    let drafts = chunker.chunk(body);
    let validator = ValidationPipeline::new(ValidatorConfig {
        min_chars: 40,
        ..Default::default()
    })?;
    let mut accepted = Vec::new();
    for v in validator.validate_source(drafts) {
        if let ValidatedChunk::Accepted(draft) = v {
            accepted.push((draft, "paper".to_string(), None));
        }
    }

    if accepted.is_empty() {
        // Keep short abstracts/notes searchable even below 40 chars.
        return Ok((
            vec![SectionChunk {
                section: extract_section_heading(body).unwrap_or_else(|| "Body".to_string()),
                text: body.to_string(),
            }],
            0,
        ));
    }

    let (kept, dup_removed) = deduplicate_with_meta(accepted, &DedupConfig::default());
    let mut current_section = "Body".to_string();
    let mut out = Vec::with_capacity(kept.len());
    for (draft, _, _) in kept {
        if let Some(heading) = extract_section_heading(&draft.text) {
            current_section = heading;
        }
        out.push(SectionChunk {
            section: current_section.clone(),
            text: draft.text,
        });
    }
    Ok((out, dup_removed))
}

fn extract_section_heading(chunk: &str) -> Option<String> {
    for line in chunk.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix('#') {
            let heading = rest.trim_start_matches('#').trim();
            if !heading.is_empty() {
                return Some(heading.chars().take(120).collect());
            }
        }
    }
    None
}

fn deterministic_chunk_uuid(paper_id: &str, chunk_index: usize) -> String {
    let key = format!("{paper_id}\0{chunk_index}");
    let h1 = fnv1a_64(key.as_bytes(), 0xcbf2_9ce4_8422_2325);
    let h2 = fnv1a_64(key.as_bytes(), 0xaf63_bd4c_8601_b7df);
    let mut b = [0u8; 16];
    b[..8].copy_from_slice(&h1.to_be_bytes());
    b[8..].copy_from_slice(&h2.to_be_bytes());
    b[6] = (b[6] & 0x0f) | 0x50;
    b[8] = (b[8] & 0x3f) | 0x80;
    format!(
        "{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        b[0],
        b[1],
        b[2],
        b[3],
        b[4],
        b[5],
        b[6],
        b[7],
        b[8],
        b[9],
        b[10],
        b[11],
        b[12],
        b[13],
        b[14],
        b[15]
    )
}

fn fnv1a_64(bytes: &[u8], seed: u64) -> u64 {
    let mut hash = seed;
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

fn is_qdrant_conflict(err: &qdrant_client::QdrantError) -> bool {
    let msg = format!("{err} {err:?}").to_ascii_lowercase();
    msg.contains("already exists")
        || msg.contains("already_exist")
        || msg.contains("resource exists")
}

fn payload_str(val: Option<&QdrantValue>) -> String {
    val.and_then(|v| v.as_str())
        .map(ToOwned::to_owned)
        .unwrap_or_default()
}

fn payload_u64(val: Option<&QdrantValue>) -> Option<u64> {
    val.and_then(|v| v.as_integer())
        .and_then(|n| u64::try_from(n).ok())
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;

    #[test]
    fn paper_library_rejects_porque_collections() {
        let qdrant = Arc::new(Qdrant::from_url("http://127.0.0.1:6334").build().unwrap());
        let embedder: Arc<dyn TextEmbedder> = Arc::new(FakeEmbedder);
        let err = PaperLibrary::new(
            Arc::clone(&qdrant),
            "porque_memories",
            Arc::clone(&embedder),
        )
        .err()
        .expect("must reject porque collection");
        assert!(err.to_string().contains("separate from Porque"));
        assert!(PaperLibrary::new(qdrant, DEFAULT_PAPERS_COLLECTION, embedder).is_ok());
    }

    #[test]
    fn chunk_paper_sections_tracks_headings() {
        let doc = "\
# Introduction

This paper studies how evolutionary search improves novelty in scientific ideation over retrieval baselines.

## Method

We maintain an archive of failed hypotheses alongside verified experiments across multiple rounds of refinement.";
        let (chunks, _) = chunk_paper_sections(doc).expect("chunk");
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].section, "Introduction");
        assert_eq!(chunks[1].section, "Method");
    }

    #[test]
    fn deterministic_uuids_have_valid_format_and_vary_by_index() {
        let u0 = deterministic_chunk_uuid("arxiv:2312.10997", 0);
        let u1 = deterministic_chunk_uuid("arxiv:2312.10997", 1);
        assert_eq!(u0.len(), 36);
        assert_ne!(u0, u1);
        assert_eq!(u0, deterministic_chunk_uuid("arxiv:2312.10997", 0));
    }

    struct FakeEmbedder;

    #[async_trait]
    impl TextEmbedder for FakeEmbedder {
        fn model_id(&self) -> &str {
            "fake"
        }
        fn dimensions(&self) -> usize {
            2
        }
        async fn embed_texts(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, CharlotteError> {
            Ok(texts.iter().map(|_| vec![1.0, 0.0]).collect())
        }
    }
}
