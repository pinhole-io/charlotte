//! [`superglue::tools::Tool`] implementations backed by [`crate::BrowserHandle`].

mod agentic;
mod fetch;
#[cfg(feature = "library")]
mod library;
mod llm;
mod logging;
mod map;
mod names;
mod page;
#[cfg(feature = "papers")]
mod papers;
#[cfg(feature = "documents")]
mod parse;
mod scrape;
mod search;
mod site_crawl;

use std::collections::HashSet;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use superglue::chat::ChatOptions;
use superglue::guardrails::GuardrailRegistry;
use superglue::hooks::HookRegistry;
use superglue::http::HttpClient;
use superglue::tools::{Tool, ToolInvokeError, ToolRegistry, ToolRetryPolicy, ToolSpec};

use crate::browser::{BrowserConfig, BrowserHandle};
use crate::crawl::agentic::CrawlInput;
use crate::crawl::loopguard::{SharedGuardState, new_guard_state};
use crate::crawl::scrape_many::LazyBrowserPool;
use crate::search::SearchConfig;

use agentic::AgenticCrawlTool;
pub(crate) use fetch::FetchTool;
pub use fetch::fetch_url;
#[cfg(feature = "library")]
pub use library::register_library_tools;
use llm::{ExtractTool, SummarizeTool};
use logging::{charlotte_browser_tool_policy, register_browser_tool, wrap_browser_tool};
use map::MapTool;
#[cfg(feature = "documents")]
use names::PARSE_DOCUMENT;
use names::{
    AGENTIC_CRAWL, CONSOLE_MESSAGES, CONTENT, EXTRACT, FETCH, LINKS, LIST_TABS, MAP,
    NETWORK_REQUESTS, PAGE_MARKDOWN, SCRAPE_MANY, SCREENSHOT, SEARCH, SITE_CRAWL_CHUNKS, SUMMARIZE,
    WAIT_FOR,
};
use page::{
    ConsoleMessagesTool, ListLinksTool, ListTabsTool, NetworkRequestsTool, PageContentTool,
    PageMarkdownTool, ScreenshotTool, WaitForTool,
};
#[cfg(feature = "papers")]
pub use papers::register_paper_tools;
#[cfg(feature = "papers")]
pub(crate) use papers::{paper_read_tool, paper_search_tool};
#[cfg(feature = "documents")]
use parse::ParseDocumentTool;
use scrape::ScrapeManyTool;
use search::WebSearchTool;
use site_crawl::SiteCrawlChunksTool;

mod tool_register;

pub(crate) use tool_register::web_search_tool_spec;
pub use tool_register::{register_charlotte_tools, research_read_tools};

// Only read tools and `agentic_crawl` are registered. System One owns every page
// action, so no click, type, scroll, navigate, or script tool is exposed.

/// Which Charlotte browser tools to register on a registry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CharlotteToolProfile {
    /// Snippet-first quick lookup: `web_search` + `scrape_many` only.
    Quick,
    /// Full browser research toolkit.
    #[default]
    Full,
}

/// Tool names registered for each profile (stable for tests and docs).
#[must_use]
pub fn charlotte_tool_names(profile: CharlotteToolProfile) -> &'static [&'static str] {
    match profile {
        CharlotteToolProfile::Quick => &[SEARCH, SCRAPE_MANY],
        CharlotteToolProfile::Full => {
            #[cfg(feature = "documents")]
            {
                &[
                    SEARCH,
                    FETCH,
                    CONTENT,
                    PAGE_MARKDOWN,
                    LINKS,
                    WAIT_FOR,
                    SCREENSHOT,
                    LIST_TABS,
                    MAP,
                    NETWORK_REQUESTS,
                    CONSOLE_MESSAGES,
                    SCRAPE_MANY,
                    EXTRACT,
                    SUMMARIZE,
                    PARSE_DOCUMENT,
                    SITE_CRAWL_CHUNKS,
                    AGENTIC_CRAWL,
                ]
            }
            #[cfg(not(feature = "documents"))]
            {
                &[
                    SEARCH,
                    FETCH,
                    CONTENT,
                    PAGE_MARKDOWN,
                    LINKS,
                    WAIT_FOR,
                    SCREENSHOT,
                    LIST_TABS,
                    MAP,
                    NETWORK_REQUESTS,
                    CONSOLE_MESSAGES,
                    SCRAPE_MANY,
                    EXTRACT,
                    SUMMARIZE,
                    SITE_CRAWL_CHUNKS,
                    AGENTIC_CRAWL,
                ]
            }
        }
    }
}

#[derive(Clone)]
pub struct ToolLlmContext {
    pub http: HttpClient,
    pub hooks: Arc<HookRegistry>,
    pub guardrails: Arc<GuardrailRegistry>,
    pub options: ChatOptions,
}

/// Secret values resolved by a trusted host after tool approval.
#[derive(Debug, Clone)]
pub struct ResolvedCredential {
    /// Exact HTTPS origins where these values may be typed.
    pub origins: Vec<String>,
    /// Named values. The model sees each name, but never its value.
    pub inputs: Vec<CrawlInput>,
}

/// Per-call model and cancellation state supplied by a Charlotte host.
pub trait ToolRuntimeContext: Send + Sync {
    /// Build the current model context. `None` disables optional extraction.
    fn llm_context(&self) -> Result<Option<ToolLlmContext>, ToolInvokeError>;

    /// Resolve when the active host turn is cancelled.
    fn cancelled(&self) -> Pin<Box<dyn Future<Output = ()> + Send + '_>> {
        Box::pin(std::future::pending())
    }

    /// Resolve a host-owned credential alias for the requested seed URL.
    ///
    /// Hosts must enforce the alias-to-origin binding before they read a secret.
    fn resolve_credential<'a>(
        &'a self,
        _alias: &'a str,
        _seed_url: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<ResolvedCredential, ToolInvokeError>> + Send + 'a>>
    {
        Box::pin(async {
            Err(ToolInvokeError::handler(
                "credentials are unavailable",
                Some("credential_unavailable".to_string()),
            ))
        })
    }
}

struct StaticToolRuntimeContext(ToolLlmContext);

impl ToolRuntimeContext for StaticToolRuntimeContext {
    fn llm_context(&self) -> Result<Option<ToolLlmContext>, ToolInvokeError> {
        Ok(Some(self.0.clone()))
    }
}

/// One Charlotte tool that a host can select explicitly.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CharlotteTool {
    WebSearch,
    Fetch,
    AgenticCrawl,
}

impl CharlotteTool {
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::WebSearch => SEARCH,
            Self::Fetch => FETCH,
            Self::AgenticCrawl => AGENTIC_CRAWL,
        }
    }
}

/// Fixed resource caps for host-owned Charlotte tools.
#[derive(Clone)]
pub struct CharlotteToolLimits {
    pub max_search_results: usize,
    pub max_crawl_pages: usize,
    pub max_crawl_steps: usize,
    pub crawl_timeout: std::time::Duration,
    pub respect_robots: bool,
}

fn validate_selected_tools(
    selected: &[CharlotteTool],
    limits: &CharlotteToolLimits,
) -> Result<(), ToolInvokeError> {
    if limits.max_search_results == 0
        || limits.max_search_results > 20
        || limits.max_crawl_pages == 0
        || limits.max_crawl_pages > 50
        || limits.max_crawl_steps == 0
        || limits.max_crawl_steps > 200
        || limits.crawl_timeout.is_zero()
        || limits.crawl_timeout > std::time::Duration::from_secs(300)
    {
        return Err(ToolInvokeError::handler(
            "Charlotte tool limits are invalid",
            Some("invalid_limits".to_string()),
        ));
    }

    let mut names = HashSet::with_capacity(selected.len());
    for tool in selected {
        if !names.insert(tool.name()) {
            return Err(ToolInvokeError::DuplicateRegistration {
                name: tool.name().to_string(),
            });
        }
    }
    Ok(())
}

/// Build exact schemas for selected Charlotte tools without browser resources.
pub fn charlotte_tool_specs(
    selected: &[CharlotteTool],
    limits: &CharlotteToolLimits,
) -> Result<Vec<ToolSpec>, ToolInvokeError> {
    validate_selected_tools(selected, limits)?;
    Ok(selected
        .iter()
        .map(|tool| match tool {
            CharlotteTool::WebSearch => search::web_search_spec(limits.max_search_results),
            CharlotteTool::Fetch => fetch::fetch_spec(),
            CharlotteTool::AgenticCrawl => agentic::agentic_crawl_spec(
                limits.max_crawl_pages,
                limits.max_crawl_steps,
                limits.respect_robots,
            ),
        })
        .collect())
}

impl Default for CharlotteToolLimits {
    fn default() -> Self {
        Self {
            max_search_results: 20,
            max_crawl_pages: 50,
            max_crawl_steps: 200,
            crawl_timeout: std::time::Duration::from_secs(300),
            respect_robots: true,
        }
    }
}

/// A tool paired with the error policy Charlotte requires.
#[derive(Clone)]
pub struct RegisteredCharlotteTool {
    pub tool: Arc<dyn Tool>,
    pub retry_policy: ToolRetryPolicy,
}

/// Runtime-owned Charlotte tools and their isolated browser context.
pub struct CharlotteToolSet {
    browser: Arc<BrowserHandle>,
    tools: Vec<RegisteredCharlotteTool>,
}

#[cfg(test)]
mod profile_tests;
