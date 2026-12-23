//! Model-callable tools for storing papers in and searching [`PaperLibrary`].
//!
//! Both tools bind to one fixed [`PaperLibrary`] instance and never expose a
//! `collection` parameter to the model.

use std::sync::Arc;

use async_trait::async_trait;
use serde_json::{Value, json};
use superglue::http::HttpClient;
use superglue::tools::{Tool, ToolInvokeError, ToolRegistry, ToolSpec};

use crate::browser::url_policy::UrlPolicy;
use crate::ingest::markdown::AGENT_DEFAULT_MAX_MARKDOWN_CHARS;
use crate::library::PaperLibrary;
use crate::papers::{
    Paper, PaperReadTarget, canonical_paper_id, extract_arxiv_id, normalize_doi, read_paper,
};
use crate::tools::names::{LIBRARY_ADD, LIBRARY_SEARCH};

/// Register `library_add` and `library_search` on `registry` for one fixed library.
pub async fn register_library_tools(
    registry: &ToolRegistry,
    library: Arc<PaperLibrary>,
    http: &HttpClient,
    policy: &UrlPolicy,
) -> Result<(), ToolInvokeError> {
    registry
        .register(Arc::new(LibraryAddTool {
            library: Arc::clone(&library),
            http: http.clone(),
            policy: policy.clone(),
        }))
        .await?;
    registry
        .register(Arc::new(LibrarySearchTool { library }))
        .await?;
    Ok(())
}

struct LibraryAddTool {
    library: Arc<PaperLibrary>,
    http: HttpClient,
    policy: UrlPolicy,
}

#[async_trait]
impl Tool for LibraryAddTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: LIBRARY_ADD.to_string(),
            description: Some(
                "Add or update a paper in Charlotte's fixed paper library. Provide `title` and `text`, \
                 or provide `url` / `arxiv_id` so the paper is read and stored automatically."
                    .to_string(),
            ),
            static_tool: false,
            parameters_schema: json!({
                "type": "object",
                "properties": {
                    "paper_id": { "type": "string", "description": "Optional stable paper id (e.g. arxiv:2312.10997 or doi:...)" },
                    "title": { "type": "string", "description": "Paper title" },
                    "text": { "type": "string", "description": "Full paper markdown or text to index. Optional if url or arxiv_id is given." },
                    "url": { "type": "string", "description": "Canonical paper URL" },
                    "arxiv_id": { "type": "string", "description": "arXiv identifier (e.g. 2312.10997)" },
                    "doi": { "type": "string", "description": "DOI string if known" },
                    "year": { "type": "integer", "minimum": 1900, "maximum": 2100 },
                    "authors": {
                        "type": "array",
                        "items": { "type": "string" }
                    },
                    "source": { "type": "string", "description": "Origin source label (e.g. arxiv, pubmed, web)" }
                },
                "additionalProperties": false
            }),
        }
    }

    async fn call(&self, arguments: Value) -> Result<Value, ToolInvokeError> {
        let mut title = opt_str(&arguments, "title").unwrap_or_default();
        let mut url = opt_str(&arguments, "url").unwrap_or_default();
        let mut arxiv_id = opt_str(&arguments, "arxiv_id")
            .and_then(|s| extract_arxiv_id(&s))
            .or_else(|| extract_arxiv_id(&url));
        let doi = opt_str(&arguments, "doi").and_then(|s| normalize_doi(&s));
        let year = arguments
            .get("year")
            .and_then(Value::as_u64)
            .and_then(|y| u16::try_from(y).ok());
        let authors = arguments
            .get("authors")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(ToOwned::to_owned)
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        let source = opt_str(&arguments, "source").unwrap_or_else(|| {
            if arxiv_id.is_some() {
                "arxiv".to_string()
            } else {
                "library".to_string()
            }
        });

        let mut text = opt_str(&arguments, "text").unwrap_or_default();
        let mut paper_from_read = None;
        if text.is_empty() {
            if url.is_empty() && arxiv_id.is_none() {
                return Err(ToolInvokeError::handler(
                    "provide `text` (with `title`) or `url` / `arxiv_id` to fetch and index",
                    None,
                ));
            }
            let read = read_paper(
                &self.http,
                &self.policy,
                &PaperReadTarget {
                    url: (!url.is_empty()).then(|| url.clone()),
                    arxiv_id: arxiv_id.clone(),
                    paper: None,
                },
                AGENT_DEFAULT_MAX_MARKDOWN_CHARS,
            )
            .await
            .map_err(|e| ToolInvokeError::handler(e.to_string(), None))?;
            text = read.markdown;
            if url.is_empty() {
                url = read.url;
            }
            if title.is_empty() {
                title = read.title;
            }
            if arxiv_id.is_none() {
                arxiv_id = extract_arxiv_id(&url);
            }
            paper_from_read = read.paper;
        }

        if title.is_empty() {
            title = paper_from_read
                .as_ref()
                .map(|p| p.title.clone())
                .filter(|t| !t.is_empty())
                .or_else(|| arxiv_id.as_ref().map(|id| format!("arXiv:{id}")))
                .or_else(|| (!url.is_empty()).then(|| url.clone()))
                .ok_or_else(|| ToolInvokeError::handler("missing string field: title", None))?;
        }

        let explicit_id = opt_str(&arguments, "paper_id");
        let mut paper = paper_from_read.unwrap_or(Paper {
            id: String::new(),
            title: title.clone(),
            authors: Vec::new(),
            year,
            abstract_text: None,
            url: url.clone(),
            pdf_url: None,
            html_url: None,
            arxiv_id: arxiv_id.clone(),
            doi: doi.clone(),
            source,
            venue: None,
        });
        paper.title = title;
        if !url.is_empty() {
            paper.url = url;
        }
        if !authors.is_empty() {
            paper.authors = authors;
        }
        if year.is_some() {
            paper.year = year;
        }
        if arxiv_id.is_some() {
            paper.arxiv_id = arxiv_id;
        }
        if doi.is_some() {
            paper.doi = doi;
        }
        paper.id = explicit_id.unwrap_or_else(|| canonical_paper_id(&paper));

        let result = self
            .library
            .add_paper(&paper, &text)
            .await
            .map_err(|e| ToolInvokeError::handler(e.to_string(), None))?;
        serde_json::to_value(result).map_err(|e| ToolInvokeError::handler(e.to_string(), None))
    }
}

struct LibrarySearchTool {
    library: Arc<PaperLibrary>,
}

#[async_trait]
impl Tool for LibrarySearchTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: LIBRARY_SEARCH.to_string(),
            description: Some(
                "Search Charlotte's paper library by plain-text meaning. Returns matching paper excerpts \
                 with paper_id, title, year, section, url, and similarity score."
                    .to_string(),
            ),
            static_tool: false,
            parameters_schema: json!({
                "type": "object",
                "properties": {
                    "query": { "type": "string", "minLength": 1, "description": "Plain-text semantic search query" },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 50, "default": 8 }
                },
                "required": ["query"],
                "additionalProperties": false
            }),
        }
    }

    async fn call(&self, arguments: Value) -> Result<Value, ToolInvokeError> {
        let query = opt_str(&arguments, "query")
            .ok_or_else(|| ToolInvokeError::handler("missing string field: query", None))?;
        let limit = arguments
            .get("limit")
            .and_then(Value::as_u64)
            .unwrap_or(8)
            .clamp(1, 50) as usize;
        let hits = self
            .library
            .search_text(&query, limit)
            .await
            .map_err(|e| ToolInvokeError::handler(e.to_string(), None))?;
        Ok(json!({
            "collection": self.library.collection(),
            "query": query,
            "hits": hits,
        }))
    }
}

fn opt_str(arguments: &Value, key: &str) -> Option<String> {
    arguments
        .get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::library::TextEmbedder;
    use qdrant_client::Qdrant;

    struct DummyEmbedder;

    #[async_trait]
    impl TextEmbedder for DummyEmbedder {
        fn model_id(&self) -> &str {
            "dummy"
        }
        fn dimensions(&self) -> usize {
            4
        }
        async fn embed_texts(
            &self,
            texts: &[String],
        ) -> Result<Vec<Vec<f32>>, crate::CharlotteError> {
            Ok(texts.iter().map(|_| vec![1.0, 0.0, 0.0, 0.0]).collect())
        }
    }

    #[tokio::test]
    async fn library_tools_register_without_collection_parameter() {
        let qdrant = Arc::new(Qdrant::from_url("http://127.0.0.1:6334").build().unwrap());
        let library = Arc::new(
            PaperLibrary::new(qdrant, "charlotte_papers", Arc::new(DummyEmbedder)).unwrap(),
        );
        let http = crate::config::http_client_from_env().unwrap();
        let registry = ToolRegistry::new();
        register_library_tools(&registry, library, &http, &UrlPolicy::default())
            .await
            .unwrap();
        let specs = registry.list_specs().await;
        assert_eq!(specs.len(), 2);
        for spec in specs {
            assert!(
                spec.parameters_schema["properties"]
                    .get("collection")
                    .is_none(),
                "tool {} must not expose collection parameter",
                spec.name
            );
            assert_eq!(spec.parameters_schema["additionalProperties"], false);
        }
    }
}
