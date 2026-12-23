//! Model-callable tools for searching, reading, and extracting references from academic papers.

use std::sync::Arc;

use async_trait::async_trait;
use serde_json::{Value, json};
use superglue::http::HttpClient;
use superglue::tools::{Tool, ToolInvokeError, ToolRegistry, ToolSpec};

use crate::browser::url_policy::UrlPolicy;
use crate::ingest::markdown::AGENT_DEFAULT_MAX_MARKDOWN_CHARS;
use crate::papers::{
    PaperReadTarget, PaperSearchOptions, read_paper, read_paper_references, search_papers,
};
use crate::search::SearchConfig;
use crate::tools::names::{PAPER_READ, PAPER_REFERENCES, PAPER_SEARCH};

/// Register `paper_search`, `paper_read`, and `paper_references` on `registry`.
pub async fn register_paper_tools(
    registry: &ToolRegistry,
    http: &HttpClient,
    search: &SearchConfig,
    policy: &UrlPolicy,
) -> Result<(), ToolInvokeError> {
    for tool in paper_tools(http, search, policy) {
        registry.register(tool).await?;
    }
    Ok(())
}

pub(crate) fn paper_tools(
    http: &HttpClient,
    search: &SearchConfig,
    policy: &UrlPolicy,
) -> Vec<Arc<dyn Tool>> {
    vec![
        paper_search_tool(http, search),
        paper_read_tool(http, policy),
        paper_references_tool(http, policy),
    ]
}

pub(crate) fn paper_search_tool(http: &HttpClient, search: &SearchConfig) -> Arc<dyn Tool> {
    Arc::new(PaperSearchTool {
        http: http.clone(),
        search: search.clone(),
    })
}

pub(crate) fn paper_read_tool(http: &HttpClient, policy: &UrlPolicy) -> Arc<dyn Tool> {
    Arc::new(PaperReadTool {
        http: http.clone(),
        policy: policy.clone(),
    })
}

pub(crate) fn paper_references_tool(http: &HttpClient, policy: &UrlPolicy) -> Arc<dyn Tool> {
    Arc::new(PaperReferencesTool {
        http: http.clone(),
        policy: policy.clone(),
    })
}

struct PaperSearchTool {
    http: HttpClient,
    search: SearchConfig,
}

#[async_trait]
impl Tool for PaperSearchTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: PAPER_SEARCH.to_string(),
            description: Some(
                "Search academic papers via arXiv and local SearXNG paper engines (Google Scholar, PubMed, OpenAIRE). \
                 Returns deduplicated papers with titles, authors, years, abstracts, and URLs."
                    .to_string(),
            ),
            static_tool: false,
            parameters_schema: json!({
                "type": "object",
                "properties": {
                    "query": { "type": "string", "minLength": 1, "description": "Academic search query" },
                    "max_results": { "type": "integer", "minimum": 1, "maximum": 30, "default": 12 }
                },
                "required": ["query"],
                "additionalProperties": false
            }),
        }
    }

    async fn call(&self, arguments: Value) -> Result<Value, ToolInvokeError> {
        let query = arguments
            .get("query")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| ToolInvokeError::handler("missing string field: query", None))?;
        let max_results = arguments
            .get("max_results")
            .and_then(Value::as_u64)
            .unwrap_or(12)
            .clamp(1, 30) as usize;
        let result = search_papers(
            &self.http,
            &self.search,
            query,
            &PaperSearchOptions {
                max_total_results: max_results,
                ..Default::default()
            },
        )
        .await
        .map_err(|e| ToolInvokeError::handler(e.to_string(), None))?;
        serde_json::to_value(result).map_err(|e| ToolInvokeError::handler(e.to_string(), None))
    }
}

struct PaperReadTool {
    http: HttpClient,
    policy: UrlPolicy,
}

#[async_trait]
impl Tool for PaperReadTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: PAPER_READ.to_string(),
            description: Some(
                "Read an academic paper by URL or arXiv id. Tries arXiv HTML first, then open PDF, then HTML page, then abstract. \
                 Reports `source_used` (`arxiv_html`, `pdf`, `html`, or `abstract`)."
                    .to_string(),
            ),
            static_tool: false,
            parameters_schema: json!({
                "type": "object",
                "properties": {
                    "url": { "type": "string", "description": "Paper abstract, HTML, or PDF URL" },
                    "arxiv_id": { "type": "string", "description": "arXiv identifier (e.g. 2312.10997)" },
                    "max_chars": { "type": "integer", "minimum": 500, "maximum": 120000, "default": AGENT_DEFAULT_MAX_MARKDOWN_CHARS }
                },
                "additionalProperties": false
            }),
        }
    }

    async fn call(&self, arguments: Value) -> Result<Value, ToolInvokeError> {
        let target = parse_read_target(&arguments)?;
        let max_chars = arguments
            .get("max_chars")
            .and_then(Value::as_u64)
            .unwrap_or(AGENT_DEFAULT_MAX_MARKDOWN_CHARS as u64)
            .clamp(500, 120_000) as usize;
        let result = read_paper(&self.http, &self.policy, &target, max_chars)
            .await
            .map_err(|e| ToolInvokeError::handler(e.to_string(), None))?;
        serde_json::to_value(result).map_err(|e| ToolInvokeError::handler(e.to_string(), None))
    }
}

struct PaperReferencesTool {
    http: HttpClient,
    policy: UrlPolicy,
}

#[async_trait]
impl Tool for PaperReferencesTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: PAPER_REFERENCES.to_string(),
            description: Some(
                "Extract the reference list from a paper's own text by URL or arXiv id."
                    .to_string(),
            ),
            static_tool: false,
            parameters_schema: json!({
                "type": "object",
                "properties": {
                    "url": { "type": "string", "description": "Paper abstract, HTML, or PDF URL" },
                    "arxiv_id": { "type": "string", "description": "arXiv identifier (e.g. 2312.10997)" },
                    "max_refs": { "type": "integer", "minimum": 1, "maximum": 200, "default": 50 }
                },
                "additionalProperties": false
            }),
        }
    }

    async fn call(&self, arguments: Value) -> Result<Value, ToolInvokeError> {
        let target = parse_read_target(&arguments)?;
        let max_refs = arguments
            .get("max_refs")
            .and_then(Value::as_u64)
            .unwrap_or(50)
            .clamp(1, 200) as usize;
        let result = read_paper_references(&self.http, &self.policy, &target, max_refs)
            .await
            .map_err(|e| ToolInvokeError::handler(e.to_string(), None))?;
        serde_json::to_value(result).map_err(|e| ToolInvokeError::handler(e.to_string(), None))
    }
}

fn parse_read_target(arguments: &Value) -> Result<PaperReadTarget, ToolInvokeError> {
    let url = arguments
        .get("url")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned);
    let arxiv_id = arguments
        .get("arxiv_id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned);
    if url.is_none() && arxiv_id.is_none() {
        return Err(ToolInvokeError::handler(
            "provide either url or arxiv_id",
            None,
        ));
    }
    Ok(PaperReadTarget {
        url,
        arxiv_id,
        paper: None,
    })
}
