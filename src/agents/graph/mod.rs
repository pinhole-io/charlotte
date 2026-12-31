//! Fixed research graph.
//!
//! The runner writes a plan first. When that plan needs facts that are not in the task,
//! it gathers those facts and revises the plan. The investigation then searches, reads,
//! and writes. The model does not pick the next node.
//! A thin research read may return to search one time.

use std::future::Future;
use std::sync::Arc;

use async_trait::async_trait;
use jig::{
    AgentRunner, AgentSpec, ApiMode, CoordinationSource, DoneCheck, RoundBudget, StaticDriver,
    SuperGlueCompleter, ToolPolicy, ToolSet, TurnInput, VerifierRegistry, WorkflowRegistry,
};
use secrecy::ExposeSecret;
use serde_json::{Value, json};
use superglue::cancel::CancellationToken;
use superglue::chat::ChatOptions;
use superglue::http::HttpClient;
use superglue::providers::{ProviderCredentials, ProviderId};
use superglue::tools::{Tool, ToolInvokeError, ToolRegistry, ToolSpec};

use crate::CharlotteError;
use crate::browser::{BrowserConfig, BrowserHandle};
use crate::config::{
    apply_browser_config_from_env, http_client_from_env, search_config_from_env,
    url_policy_from_env,
};
use crate::search::{SearchBackendKind, SearchConfig, web_search};
use crate::tools::research_read_tools;

mod event;
mod graph_live;
#[cfg(feature = "papers")]
mod idea;
mod node;
mod topic;
mod types;

#[cfg(test)]
use event::{phase_preview, research_tool_events};
#[cfg(test)]
use graph_live::live_step;
pub use graph_live::{run_research_graph, run_research_graph_with};
#[cfg(feature = "papers")]
pub use idea::{
    IdeaInvestigation, IdeaInvestigationRequest, IdeaNoveltyCheck, IdeaNoveltyMatch,
    IdeaNoveltyVerdict, check_idea_novelty, check_idea_novelty_with, run_idea_investigation,
    run_idea_investigation_with,
};
pub use topic::{
    TopicResearchConfig, parse_topic_decomposition, run_topic_research, run_topic_research_with,
    run_topic_research_with_search,
};
#[cfg(test)]
use types::Live;
pub use types::ResearchGraphWatch;

const PLAN_ROUNDS: u32 = 1;
const DEFAULT_TOOL_ROUNDS: u32 = 250;
const WRITE_ROUNDS: u32 = 2;

const PLAN_INSTRUCTION: &str = "\
Write a research plan for the task.
Reply with JSON only: {\"needs_context\":false,\"plan\":\"...\"}.
Set needs_context to true when the plan needs facts that are not in the task.
Name those gaps in the plan.
When the notes above already contain those facts, set needs_context to false.
Do not call tools.";

/// One node in the research graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResearchNode {
    Plan,
    ContextSearch,
    ContextRead,
    Search,
    Read,
    Write,
    Decompose,
    Investigate,
    Harvest,
}

impl ResearchNode {
    /// Sidebar label for this node.
    #[must_use]
    pub const fn phase(self) -> &'static str {
        match self {
            Self::Plan => "Planning",
            Self::ContextSearch => "Gathering",
            Self::ContextRead => "Context",
            Self::Search => "Searching",
            Self::Read => "Reading",
            Self::Write => "Writing",
            Self::Decompose => "Decomposing",
            Self::Investigate => "Investigating",
            Self::Harvest => "Harvesting",
        }
    }
}

/// One page a search returned.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResearchPage {
    pub title: String,
    pub url: String,
}

/// One step the desk can show while a research graph is still running.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResearchEvent {
    /// The graph entered this node. `preview` is a short plain snippet.
    Phase { node: ResearchNode, preview: String },
    /// A web search is starting.
    Query(String),
    /// Pages returned for `query`. Empty `pages` means the search found nothing.
    Sources {
        query: String,
        pages: Vec<ResearchPage>,
    },
    /// A page read is starting.
    Reading(String),
}

type ResearchSink = Arc<dyn Fn(ResearchEvent) + Send + Sync>;

/// Text from one node.
///
/// `thin` is set only by the research read node.
/// `needs_context` is set only by the plan node.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NodeOutput {
    pub text: String,
    pub thin: bool,
    pub needs_context: bool,
}

/// Position in the fixed graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WalkState {
    pub node: ResearchNode,
    /// True after the context pass, or when the plan did not ask for one.
    pub context_done: bool,
    /// True after a thin research read has returned to search.
    pub read_retried: bool,
}

impl WalkState {
    /// The plan node, before any context pass.
    #[must_use]
    pub const fn start() -> Self {
        Self {
            node: ResearchNode::Plan,
            context_done: false,
            read_retried: false,
        }
    }
}

/// Chat settings from `OPENAI_API_KEY`, `OPENAI_BASE_URL`, and `OPENAI_MODEL`.
///
/// This path stays for Charlotte's own callers. The app passes
/// [`research_chat_options_from`] when Settings hold the values.
pub fn research_chat_options(
    cancel: Option<CancellationToken>,
) -> Result<ChatOptions, CharlotteError> {
    let key =
        std::env::var("OPENAI_API_KEY").map_err(|_| CharlotteError::msg("Set OPENAI_API_KEY."))?;
    let base_url = std::env::var("OPENAI_BASE_URL").unwrap_or_default();
    let model = std::env::var("OPENAI_MODEL").unwrap_or_default();
    research_chat_options_from(&key, &base_url, &model, 4, cancel)
}

/// Chat settings from explicit values. An empty host or model uses the default.
///
/// An empty key returns an error. `tool_rounds` below 1 becomes 250.
pub fn research_chat_options_from(
    api_key: &str,
    base_url: &str,
    model: &str,
    tool_rounds: u32,
    cancel: Option<CancellationToken>,
) -> Result<ChatOptions, CharlotteError> {
    let api_key = api_key.trim();
    if api_key.is_empty() {
        return Err(CharlotteError::msg("Set OPENAI_API_KEY."));
    }
    let base_url = filled(base_url, "https://api.openai.com");
    let model = filled(model, "gpt-5.6-luna");
    let tool_rounds = if tool_rounds < 1 {
        DEFAULT_TOOL_ROUNDS
    } else {
        tool_rounds
    };
    let reasoning_effort = model
        .to_ascii_lowercase()
        .contains("luna")
        .then(|| "none".to_string());
    Ok(ChatOptions {
        base_url,
        api_key: secrecy::SecretString::from(api_key),
        model,
        reasoning_effort,
        max_tool_rounds: tool_rounds,
        temperature: Some(0.2),
        cancel,
        ..Default::default()
    })
}

fn filled(value: &str, fallback: &str) -> String {
    let value = value.trim();
    if value.is_empty() {
        fallback.to_string()
    } else {
        value.to_string()
    }
}

/// Headless browser settings. Private hosts stay blocked.
#[must_use]
pub fn research_browser_config() -> BrowserConfig {
    let mut config = apply_browser_config_from_env(BrowserConfig::default());
    config.headless = true;
    let mut policy = url_policy_from_env();
    policy.block_private_ips = true;
    config.url_policy = policy;
    config
}

/// Read `{"thin":bool,"notes":"..."}` from a read node.
///
/// A bad payload is not thin. The notes are the raw text.
#[must_use]
pub fn parse_read_node(text: &str) -> (String, bool) {
    let Some(value) = read_json(text) else {
        return (text.trim().to_string(), false);
    };
    let Some(thin) = value.get("thin").and_then(Value::as_bool) else {
        return (text.trim().to_string(), false);
    };
    let notes = value
        .get("notes")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_string();
    if notes.is_empty() {
        (text.trim().to_string(), thin)
    } else {
        (notes, thin)
    }
}

/// Read `{"needs_context":bool,"plan":"..."}` from a plan node.
///
/// A bad payload does not ask for context. The plan text is the raw text.
#[must_use]
pub fn parse_plan_node(text: &str) -> (String, bool) {
    let Some(value) = read_json(text) else {
        return (text.trim().to_string(), false);
    };
    let needs_context = value
        .get("needs_context")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let plan = value
        .get("plan")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_string();
    if plan.is_empty() {
        (text.trim().to_string(), needs_context)
    } else {
        (plan, needs_context)
    }
}

fn read_json(text: &str) -> Option<Value> {
    let trimmed = text.trim();
    if let Ok(value) = serde_json::from_str::<Value>(trimmed) {
        return Some(value);
    }
    let start = trimmed.find('{')?;
    let end = trimmed.rfind('}')?;
    serde_json::from_str(&trimmed[start..=end]).ok()
}

/// Next node.
///
/// `needs_context` applies only to the plan, and only before the context pass.
/// `thin` applies only to the research read. That read may return to search once.
#[must_use]
pub fn next_research_node(state: WalkState, needs_context: bool, thin: bool) -> Option<WalkState> {
    Some(match state.node {
        ResearchNode::Plan if needs_context && !state.context_done => WalkState {
            node: ResearchNode::ContextSearch,
            context_done: false,
            read_retried: state.read_retried,
        },
        ResearchNode::Plan => WalkState {
            node: ResearchNode::Search,
            context_done: true,
            read_retried: state.read_retried,
        },
        ResearchNode::ContextSearch => WalkState {
            node: ResearchNode::ContextRead,
            ..state
        },
        ResearchNode::ContextRead => WalkState {
            node: ResearchNode::Plan,
            context_done: true,
            read_retried: state.read_retried,
        },
        ResearchNode::Search => WalkState {
            node: ResearchNode::Read,
            ..state
        },
        ResearchNode::Read if thin && !state.read_retried => WalkState {
            node: ResearchNode::Search,
            context_done: state.context_done,
            read_retried: true,
        },
        ResearchNode::Read => WalkState {
            node: ResearchNode::Write,
            ..state
        },
        ResearchNode::Write
        | ResearchNode::Decompose
        | ResearchNode::Investigate
        | ResearchNode::Harvest => return None,
    })
}

/// Walk the graph with `step`. `step` does the work for one node.
pub async fn run_graph<F, Fut>(
    cancel: &CancellationToken,
    mut step: F,
) -> Result<String, CharlotteError>
where
    F: FnMut(ResearchNode, &str) -> Fut,
    Fut: Future<Output = Result<NodeOutput, CharlotteError>>,
{
    let mut state = WalkState::start();
    let mut prior = String::new();
    loop {
        if cancel.is_cancelled() {
            return Err(CharlotteError::msg("cancelled"));
        }
        let output = step(state.node, &prior).await?;
        prior = join_prior(&prior, state.node, &output.text);
        match next_research_node(state, output.needs_context, output.thin) {
            Some(next) => state = next,
            None => return Ok(output.text),
        }
    }
}

fn join_prior(prior: &str, node: ResearchNode, text: &str) -> String {
    let title = node.phase();
    if prior.is_empty() {
        format!("## {title}\n{text}")
    } else {
        format!("{prior}\n\n## {title}\n{text}")
    }
}

/// Ask the clarifying questions for a Research rune. No browser tools are registered.
pub async fn ask_clarifying_questions(
    query: &str,
    options: &ChatOptions,
) -> Result<String, CharlotteError> {
    let http = http_client_from_env().map_err(|err| CharlotteError::msg(err.to_string()))?;
    crate::agents::brief::clarifying_questions(
        &http,
        &superglue::hooks::HookRegistry::new(),
        &superglue::guardrails::GuardrailRegistry::new(),
        options,
        query,
    )
    .await
}

struct NotedTool {
    inner: Arc<dyn Tool>,
    on_event: ResearchSink,
}

#[cfg(test)]
mod tests;
