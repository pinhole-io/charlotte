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
        ResearchNode::Write => return None,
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

/// Callbacks the desk uses while a research graph runs.
pub struct ResearchGraphWatch<N, P, E>
where
    N: Fn(ResearchNode),
    P: Fn(&str),
    E: Fn(ResearchEvent) + Send + Sync + 'static,
{
    /// Called when the graph enters a node.
    pub on_node: N,
    /// Called with the current plan text.
    pub on_plan: P,
    /// Receives each phase, search, and page read.
    pub on_event: E,
}

/// Run the live graph for one query and its clarifying answers.
///
/// `tool_rounds` caps search and read, including the context pass.
/// Plan stays at 1 round. Write stays at 2 rounds.
/// `watch` receives each phase, search, and page read.
pub async fn run_research_graph<N, P, E>(
    query: &str,
    answers: &[(String, String)],
    cancel: CancellationToken,
    options: ChatOptions,
    tool_rounds: u32,
    watch: ResearchGraphWatch<N, P, E>,
) -> Result<String, CharlotteError>
where
    N: Fn(ResearchNode),
    P: Fn(&str),
    E: Fn(ResearchEvent) + Send + Sync + 'static,
{
    let ResearchGraphWatch {
        on_node,
        on_plan,
        on_event,
    } = watch;
    let http = http_client_from_env().map_err(|err| CharlotteError::msg(err.to_string()))?;
    let search = search_config_from_env()?;
    let browser_config = research_browser_config();
    let task = task_text(query, answers);
    let tool_rounds = if tool_rounds < 1 {
        DEFAULT_TOOL_ROUNDS
    } else {
        tool_rounds
    };
    let mut browser = None;
    let on_event: ResearchSink = Arc::new(on_event);
    let mut live = Live {
        cancel: &cancel,
        task: &task,
        http: &http,
        options: &options,
        tool_rounds,
        search: &search,
        browser_config: &browser_config,
        browser: &mut browser,
        on_event: &on_event,
    };
    let result = walk_live(&mut live, &on_node, &on_plan).await;
    if let Some(browser) = browser {
        let _ = browser.close().await;
    }
    result
}

struct Live<'a> {
    cancel: &'a CancellationToken,
    task: &'a str,
    http: &'a HttpClient,
    options: &'a ChatOptions,
    tool_rounds: u32,
    search: &'a SearchConfig,
    browser_config: &'a BrowserConfig,
    browser: &'a mut Option<BrowserHandle>,
    on_event: &'a ResearchSink,
}

async fn walk_live(
    live: &mut Live<'_>,
    on_node: &impl Fn(ResearchNode),
    on_plan: &impl Fn(&str),
) -> Result<String, CharlotteError> {
    let mut state = WalkState::start();
    let mut prior = String::new();
    let mut latest = String::new();
    loop {
        if live.cancel.is_cancelled() {
            return Err(CharlotteError::msg("cancelled"));
        }
        on_node(state.node);
        (live.on_event)(ResearchEvent::Phase {
            node: state.node,
            preview: phase_preview(state.node, live.task, &latest),
        });
        let output = live_step(live, state.node, &prior).await?;
        if state.node == ResearchNode::Plan && !output.text.trim().is_empty() {
            on_plan(&output.text);
        }
        latest = output.text.clone();
        prior = join_prior(&prior, state.node, &output.text);
        match next_research_node(state, output.needs_context, output.thin) {
            Some(next) => state = next,
            None => return Ok(output.text),
        }
    }
}

fn task_text(query: &str, answers: &[(String, String)]) -> String {
    let mut text = query.trim().to_string();
    if answers.is_empty() {
        return text;
    }
    text.push_str("\n\nClarifying answers:\n");
    for (question, answer) in answers {
        text.push_str(&format!("- {question}\n  {answer}\n"));
    }
    text
}

async fn live_step(
    live: &mut Live<'_>,
    node: ResearchNode,
    prior: &str,
) -> Result<NodeOutput, CharlotteError> {
    let user = format!("{}\n\n{prior}", live.task);
    match node {
        ResearchNode::Plan => {
            let registry = ToolRegistry::new();
            let text = run_node(
                PLAN_INSTRUCTION,
                PLAN_ROUNDS,
                &registry,
                live.http,
                live.options,
                &user,
            )
            .await?;
            let (plan, needs_context) = parse_plan_node(&text);
            Ok(NodeOutput {
                text: plan,
                thin: false,
                needs_context,
            })
        }
        ResearchNode::ContextSearch => {
            search_node(
                live,
                "The plan lists missing facts. Search only for those facts. Call web_search. Report the titles, URLs, and snippets. Do not answer the research question.",
                &user,
            )
            .await
        }
        ResearchNode::ContextRead => {
            read_node(
                live,
                "Read only exact URLs from the Search results above (never invent placeholder URLs such as example.com). Summarize only the missing facts. Do not answer the research question.",
                &user,
                false,
            )
            .await
        }
        ResearchNode::Search => {
            search_node(
                live,
                "Follow the plan. Search the web and academic papers for the investigation. Call web_search or paper_search. Report the titles, URLs, and snippets you will use.",
                &user,
            )
            .await
        }
        ResearchNode::Read => {
            read_node(
                live,
                "Read only exact URLs from the Search results above (never invent placeholder URLs such as example.com). Use paper_read for academic papers or PDFs. If no usable URLs appear above, set thin to true and return immediately without calling tools. Reply with JSON only: {\"thin\":false,\"notes\":\"...\"}.",
                &user,
                true,
            )
            .await
        }
        ResearchNode::Write => {
            let registry = ToolRegistry::new();
            let text = run_node(
                "Write the findings in Markdown. Cite URLs from the notes. Do not call tools.",
                WRITE_ROUNDS,
                &registry,
                live.http,
                live.options,
                &user,
            )
            .await?;
            Ok(NodeOutput {
                text,
                thin: false,
                needs_context: false,
            })
        }
    }
}

async fn search_node(
    live: &mut Live<'_>,
    instruction: &str,
    user: &str,
) -> Result<NodeOutput, CharlotteError> {
    let handle = ensure_browser(live.search, live.browser_config, live.browser).await?;
    let registry = ToolRegistry::new();
    let search: Arc<dyn Tool> = Arc::new(SearchTool {
        http: live.http.clone(),
        search: live.search.clone(),
        browser: handle,
    });
    registry
        .register(Arc::new(ReportFailure::new(noted_tool(
            search,
            Arc::clone(live.on_event),
        ))))
        .await
        .map_err(|err| CharlotteError::msg(err.to_string()))?;
    #[cfg(feature = "papers")]
    {
        let paper_search = crate::tools::paper_search_tool(live.http, live.search);
        registry
            .register(Arc::new(ReportFailure::new(noted_tool(
                paper_search,
                Arc::clone(live.on_event),
            ))))
            .await
            .map_err(|err| CharlotteError::msg(err.to_string()))?;
    }
    let text = run_node(
        instruction,
        live.tool_rounds,
        &registry,
        live.http,
        live.options,
        user,
    )
    .await?;
    Ok(NodeOutput {
        text,
        thin: false,
        needs_context: false,
    })
}

async fn read_node(
    live: &mut Live<'_>,
    instruction: &str,
    user: &str,
    record_thin: bool,
) -> Result<NodeOutput, CharlotteError> {
    let handle = open_browser(live.browser_config, live.browser).await?;
    let registry = ToolRegistry::new();
    for tool in research_read_tools(&handle, live.browser_config, live.http) {
        registry
            .register(Arc::new(ReportFailure::new(noted_tool(
                tool,
                Arc::clone(live.on_event),
            ))))
            .await
            .map_err(|err| CharlotteError::msg(err.to_string()))?;
    }
    #[cfg(feature = "papers")]
    {
        let paper_read = crate::tools::paper_read_tool(live.http, &live.browser_config.url_policy);
        registry
            .register(Arc::new(ReportFailure::new(noted_tool(
                paper_read,
                Arc::clone(live.on_event),
            ))))
            .await
            .map_err(|err| CharlotteError::msg(err.to_string()))?;
    }
    let text = run_node(
        instruction,
        live.tool_rounds,
        &registry,
        live.http,
        live.options,
        user,
    )
    .await?;
    if record_thin {
        let (notes, thin) = parse_read_node(&text);
        Ok(NodeOutput {
            text: notes,
            thin,
            needs_context: false,
        })
    } else {
        Ok(NodeOutput {
            text,
            thin: false,
            needs_context: false,
        })
    }
}

async fn ensure_browser(
    search: &SearchConfig,
    config: &BrowserConfig,
    browser: &mut Option<BrowserHandle>,
) -> Result<Option<BrowserHandle>, CharlotteError> {
    if search.backend == SearchBackendKind::Searxng {
        return Ok(None);
    }
    open_browser(config, browser).await.map(Some)
}

async fn open_browser(
    config: &BrowserConfig,
    browser: &mut Option<BrowserHandle>,
) -> Result<BrowserHandle, CharlotteError> {
    if let Some(browser) = browser {
        return Ok(browser.clone());
    }
    let opened = BrowserHandle::from_config(config.clone()).await?;
    *browser = Some(opened.clone());
    Ok(opened)
}

const GRAPH_SPEC: AgentSpec = AgentSpec {
    id: "charlotte-graph",
    prompt: "You are Charlotte, a careful web researcher.\n\n## Constraints\n- Do not invent URLs, quotes, or facts.",
    instructions: "",
    tools: ToolPolicy::fixed(ToolSet::All),
    max_tool_rounds: RoundBudget::Server,
    coordination: CoordinationSource::Single,
    drivers: &["tool_loop"],
    worktree: false,
    done_check: DoneCheck::None,
    children: &[],
    swarm: false,
    primary: false,
    awaits_verify: false,
    tools_error: "",
};

async fn run_node(
    instruction: &str,
    rounds: u32,
    registry: &ToolRegistry,
    http: &HttpClient,
    options: &ChatOptions,
    user: &str,
) -> Result<String, CharlotteError> {
    let rounds = rounds.max(1);
    let completer = graph_completer(http, options);
    let drivers = vec![Arc::new(StaticDriver {
        id: "tool_loop",
        chooser_line: "Use the research tools.",
        budget: jig::Budget::tool_loop(),
        task: None,
        allowlist: &[],
        prompt: "",
        rounds: None,
        deny_tools: false,
    }) as Arc<dyn jig::EngineDriver>];
    let workflows = WorkflowRegistry::with_chat(rounds);
    let verifiers = VerifierRegistry::with_builtins();
    // Nodes with the same tools share one cached system prompt, so the node
    // instruction travels in the turn context.
    let volatile = vec![instruction.to_string()];
    let thinking = options
        .reasoning_effort
        .clone()
        .unwrap_or_else(|| "none".to_string());
    let cancel = options.cancel.clone().unwrap_or_default();
    let outcome = AgentRunner::run(
        &completer,
        TurnInput {
            spec: &GRAPH_SPEC,
            drivers: &drivers,
            workflows: &workflows,
            verifiers: &verifiers,
            tools: registry,
            history: &[],
            transcript: &[],
            user_text: user,
            stable: &[],
            volatile: &volatile,
            cancel,
            single: true,
            unattended: false,
            server_rounds: rounds,
            swarm_steps: rounds,
            model: &options.model,
            thinking: &thinking,
            temperature: options.temperature,
            steering: None,
            loop_state: None,
            engineering: false,
            resume_user: None,
        },
        |_| {},
    )
    .await
    .map_err(|err| CharlotteError::msg(err.to_string()))?;
    let text = outcome.reply.trim().to_string();
    if text.is_empty() {
        Err(CharlotteError::BriefEmpty)
    } else {
        Ok(text)
    }
}

fn graph_completer(http: &HttpClient, options: &ChatOptions) -> SuperGlueCompleter {
    let mut credentials = ProviderCredentials::from_env();
    credentials.insert_key(ProviderId::OpenAi, options.api_key.expose_secret());
    credentials.insert_base_url(ProviderId::OpenAi, options.base_url.clone());
    let completer = SuperGlueCompleter::from_client(http.clone())
        .with_mode(ApiMode::ChatCompletions)
        .with_base_url(options.base_url.clone());
    completer.set_credentials(credentials);
    #[cfg(test)]
    let _scoped =
        tests::CACHE_HOOK.try_with(|(log, prompt)| log.install(&completer, prompt.clone()));
    completer
}

struct SearchTool {
    http: HttpClient,
    search: SearchConfig,
    browser: Option<BrowserHandle>,
}

#[async_trait]
impl Tool for SearchTool {
    fn spec(&self) -> ToolSpec {
        crate::tools::web_search_tool_spec()
    }

    async fn call(&self, arguments: Value) -> Result<Value, ToolInvokeError> {
        let query = arguments
            .get("query")
            .and_then(Value::as_str)
            .ok_or_else(|| ToolInvokeError::handler("missing string field: query", None))?;
        web_search(&self.http, self.browser.as_ref(), &self.search, query, 8)
            .await
            .map_err(|err| ToolInvokeError::handler(err.to_string(), None))
    }
}

const EVENT_QUERY_CHARS: usize = 300;
const EVENT_TITLE_CHARS: usize = 200;
const EVENT_URL_CHARS: usize = 2_000;
const EVENT_PAGE_CAP: usize = 8;

fn noted_tool(inner: Arc<dyn Tool>, on_event: ResearchSink) -> Arc<dyn Tool> {
    Arc::new(NotedTool { inner, on_event })
}

struct NotedTool {
    inner: Arc<dyn Tool>,
    on_event: ResearchSink,
}

#[async_trait]
impl Tool for NotedTool {
    fn spec(&self) -> ToolSpec {
        self.inner.spec()
    }

    async fn call(&self, arguments: Value) -> Result<Value, ToolInvokeError> {
        let name = self.inner.spec().name;
        for event in research_tool_events(&name, &arguments, None) {
            (self.on_event)(event);
        }
        let result = self.inner.call(arguments.clone()).await?;
        for event in research_tool_events(&name, &arguments, Some(&result)) {
            (self.on_event)(event);
        }
        Ok(result)
    }
}

fn research_tool_events(
    tool: &str,
    arguments: &Value,
    result: Option<&Value>,
) -> Vec<ResearchEvent> {
    match tool {
        "web_search" | "paper_search" => search_events(arguments, result),
        "fetch" | "agentic_crawl" | "scrape_many" | "paper_read" => {
            read_events(tool, arguments, result)
        }
        _ => Vec::new(),
    }
}

fn search_events(arguments: &Value, result: Option<&Value>) -> Vec<ResearchEvent> {
    let query = clip_event(
        arguments.get("query").and_then(Value::as_str).unwrap_or(""),
        EVENT_QUERY_CHARS,
    );
    if query.is_empty() {
        return Vec::new();
    }
    match result {
        None => vec![ResearchEvent::Query(query)],
        Some(value) => vec![ResearchEvent::Sources {
            query,
            pages: pages_from(value),
        }],
    }
}

fn read_events(tool: &str, arguments: &Value, result: Option<&Value>) -> Vec<ResearchEvent> {
    if result.is_some() {
        return Vec::new();
    }
    read_urls(tool, arguments)
        .into_iter()
        .map(ResearchEvent::Reading)
        .collect()
}

fn read_urls(tool: &str, arguments: &Value) -> Vec<String> {
    match tool {
        "fetch" => one_url(arguments.get("url")),
        "paper_read" => {
            let urls = one_url(arguments.get("url"));
            if !urls.is_empty() {
                return urls;
            }
            arguments
                .get("arxiv_id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|id| vec![format!("https://arxiv.org/abs/{id}")])
                .unwrap_or_default()
        }
        "agentic_crawl" => one_url(arguments.get("seed_url")),
        "scrape_many" => arguments
            .get("urls")
            .and_then(Value::as_array)
            .map(|rows| {
                rows.iter()
                    .filter_map(Value::as_str)
                    .filter_map(|url| {
                        let url = clip_event(url, EVENT_URL_CHARS);
                        (!url.is_empty()).then_some(url)
                    })
                    .take(EVENT_PAGE_CAP)
                    .collect()
            })
            .unwrap_or_default(),
        _ => Vec::new(),
    }
}

fn one_url(value: Option<&Value>) -> Vec<String> {
    let Some(url) = value.and_then(Value::as_str) else {
        return Vec::new();
    };
    let url = clip_event(url, EVENT_URL_CHARS);
    if url.is_empty() {
        Vec::new()
    } else {
        vec![url]
    }
}

fn pages_from(value: &Value) -> Vec<ResearchPage> {
    let Some(rows) = value
        .get("results")
        .or_else(|| value.get("papers"))
        .and_then(Value::as_array)
    else {
        return Vec::new();
    };
    rows.iter()
        .filter_map(page_from)
        .take(EVENT_PAGE_CAP)
        .collect()
}

fn page_from(row: &Value) -> Option<ResearchPage> {
    let title = clip_event(
        row.get("title").and_then(Value::as_str).unwrap_or(""),
        EVENT_TITLE_CHARS,
    );
    let url = clip_event(
        row.get("url").and_then(Value::as_str).unwrap_or(""),
        EVENT_URL_CHARS,
    );
    if title.is_empty() && url.is_empty() {
        None
    } else {
        Some(ResearchPage { title, url })
    }
}

/// The desk note for this node. The initial planning step uses the task. Later steps use only
/// the previous step's output and omit internal workflow gate tokens.
fn phase_preview(node: ResearchNode, task: &str, latest: &str) -> String {
    let latest = latest.trim();
    if latest.is_empty() {
        return match node {
            ResearchNode::Plan => collapse_ws(task),
            _ => String::new(),
        };
    }
    if is_gate_token(latest) {
        return String::new();
    }
    latest.to_string()
}

fn is_gate_token(text: &str) -> bool {
    matches!(
        text,
        "Approve the spec." | "Approve the plan." | "Approve the spec and the plan."
    ) || (text.starts_with("Need: ") && !text.contains('\n'))
}

fn collapse_ws(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn clip_event(text: &str, max: usize) -> String {
    text.trim().chars().take(max).collect()
}

/// Turn a tool error into `ok: false` so [`jig::FailureTracker`] can see it.
///
/// The runner cancels the turn when the same failure repeats.
struct ReportFailure {
    inner: Arc<dyn Tool>,
}

impl ReportFailure {
    fn new(inner: Arc<dyn Tool>) -> Self {
        Self { inner }
    }
}

#[async_trait]
impl Tool for ReportFailure {
    fn spec(&self) -> ToolSpec {
        self.inner.spec()
    }

    async fn call(&self, arguments: Value) -> Result<Value, ToolInvokeError> {
        match self.inner.call(arguments).await {
            Ok(value) => Ok(value),
            Err(err) => Ok(json!({"ok": false, "error": err.to_string()})),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU32, Ordering};

    use super::*;

    #[test]
    fn a_phase_preview_uses_the_task_then_the_text_so_far() {
        assert_eq!(
            phase_preview(ResearchNode::Plan, "  fresno ca\nweather ", ""),
            "fresno ca weather"
        );
        let long = "word ".repeat(20);
        let preview = phase_preview(ResearchNode::Plan, &long, "");
        assert_eq!(preview.split_whitespace().count(), 20);
        assert!(!preview.contains('…'));
        assert_eq!(
            phase_preview(ResearchNode::ContextSearch, "task", "gathered facts"),
            "gathered facts"
        );
        assert_eq!(phase_preview(ResearchNode::Search, "task", "   "), "");
        assert_eq!(
            phase_preview(ResearchNode::ContextRead, "task", "Approve the spec."),
            ""
        );
        assert_eq!(
            phase_preview(ResearchNode::Search, "task", "Need: out_of_scope."),
            ""
        );
        assert_eq!(
            phase_preview(
                ResearchNode::ContextSearch,
                "task",
                "## Planning\nFind Fresno.\n",
            ),
            "## Planning\nFind Fresno."
        );
    }

    #[test]
    fn card_phase_is_the_node() {
        assert_eq!(ResearchNode::Plan.phase(), "Planning");
        assert_eq!(ResearchNode::ContextSearch.phase(), "Gathering");
        assert_eq!(ResearchNode::ContextRead.phase(), "Context");
        assert_eq!(ResearchNode::Search.phase(), "Searching");
        assert_eq!(ResearchNode::Read.phase(), "Reading");
        assert_eq!(ResearchNode::Write.phase(), "Writing");
    }

    #[test]
    fn a_search_reports_the_query_then_the_pages() {
        let args = json!({"query": " harness engineering "});
        let start = research_tool_events("web_search", &args, None);
        assert_eq!(
            start,
            vec![ResearchEvent::Query("harness engineering".to_string())]
        );
        let done = research_tool_events(
            "web_search",
            &args,
            Some(&json!({
                "results": [
                    {"title": "Paper", "url": "https://arxiv.org/abs/1", "snippet": "x"},
                    {"title": "", "url": "", "snippet": "skip"}
                ]
            })),
        );
        assert_eq!(
            done,
            vec![ResearchEvent::Sources {
                query: "harness engineering".to_string(),
                pages: vec![ResearchPage {
                    title: "Paper".to_string(),
                    url: "https://arxiv.org/abs/1".to_string(),
                }],
            }]
        );
    }

    #[test]
    fn a_read_reports_the_url_before_the_page_returns() {
        let fetch =
            research_tool_events("fetch", &json!({"url": " https://arxiv.org/abs/1 "}), None);
        assert_eq!(
            fetch,
            vec![ResearchEvent::Reading(
                "https://arxiv.org/abs/1".to_string()
            )]
        );
        assert!(
            research_tool_events(
                "fetch",
                &json!({"url": "https://arxiv.org/abs/1"}),
                Some(&json!({"ok": true})),
            )
            .is_empty()
        );
        let crawl = research_tool_events(
            "agentic_crawl",
            &json!({"seed_url": "https://arxiv.org/abs/2", "goal": "read"}),
            None,
        );
        assert_eq!(
            crawl,
            vec![ResearchEvent::Reading(
                "https://arxiv.org/abs/2".to_string()
            )]
        );
        let many = research_tool_events(
            "scrape_many",
            &json!({"urls": ["https://arxiv.org/abs/3", ""]}),
            None,
        );
        assert_eq!(
            many,
            vec![ResearchEvent::Reading(
                "https://arxiv.org/abs/3".to_string()
            )]
        );
        let paper_read =
            research_tool_events("paper_read", &json!({"arxiv_id": "2312.10997"}), None);
        assert_eq!(
            paper_read,
            vec![ResearchEvent::Reading(
                "https://arxiv.org/abs/2312.10997".to_string()
            )]
        );
    }

    #[test]
    fn paper_search_reports_papers_as_sources() {
        let args = json!({"query": "evolutionary novelty"});
        let done = research_tool_events(
            "paper_search",
            &args,
            Some(&json!({
                "papers": [
                    {"title": "Evo Paper", "url": "https://arxiv.org/abs/2401.00001"}
                ]
            })),
        );
        assert_eq!(
            done,
            vec![ResearchEvent::Sources {
                query: "evolutionary novelty".to_string(),
                pages: vec![ResearchPage {
                    title: "Evo Paper".to_string(),
                    url: "https://arxiv.org/abs/2401.00001".to_string(),
                }],
            }]
        );
    }

    #[test]
    fn an_empty_search_still_reports_that_nothing_came_back() {
        let done = research_tool_events(
            "web_search",
            &json!({"query": "missing"}),
            Some(&json!({"ok": false})),
        );
        assert_eq!(
            done,
            vec![ResearchEvent::Sources {
                query: "missing".to_string(),
                pages: Vec::new(),
            }]
        );
    }

    #[test]
    fn a_plan_that_needs_context_gathers_before_research() {
        let plan = WalkState::start();
        let gather = next_research_node(plan, true, false).expect("gather");
        assert_eq!(gather.node, ResearchNode::ContextSearch);
        let read = next_research_node(gather, false, false).expect("context");
        assert_eq!(read.node, ResearchNode::ContextRead);
        let revised = next_research_node(read, false, false).expect("plan");
        assert_eq!(revised.node, ResearchNode::Plan);
        assert!(revised.context_done);
        let search = next_research_node(revised, true, false).expect("search");
        assert_eq!(search.node, ResearchNode::Search);
    }

    #[test]
    fn a_ready_plan_starts_the_research() {
        let search = next_research_node(WalkState::start(), false, false).expect("search");
        assert_eq!(search.node, ResearchNode::Search);
        assert!(search.context_done);
    }

    #[test]
    fn a_thin_read_returns_to_search_once() {
        let read = WalkState {
            node: ResearchNode::Read,
            context_done: true,
            read_retried: false,
        };
        let again = next_research_node(read, false, true).expect("search");
        assert_eq!(again.node, ResearchNode::Search);
        assert!(again.read_retried);
        let reread = WalkState {
            node: ResearchNode::Read,
            ..again
        };
        let write = next_research_node(reread, false, true).expect("write");
        assert_eq!(write.node, ResearchNode::Write);
    }

    #[test]
    fn plan_json_sets_needs_context_and_a_bad_payload_does_not() {
        let (plan, needs_context) =
            parse_plan_node(r#"{"needs_context":true,"plan":"name the port"}"#);
        assert!(needs_context);
        assert_eq!(plan, "name the port");
        let (plan, needs_context) = parse_plan_node("plain text");
        assert!(!needs_context);
        assert_eq!(plan, "plain text");
    }

    #[test]
    fn read_json_sets_thin_and_a_bad_payload_does_not() {
        let (notes, thin) = parse_read_node(r#"{"thin":true,"notes":"too few"}"#);
        assert!(thin);
        assert_eq!(notes, "too few");
        let (notes, thin) = parse_read_node("plain text");
        assert!(!thin);
        assert_eq!(notes, "plain text");
    }

    #[tokio::test]
    async fn scripted_graph_walks_plan_search_read_write() {
        let cancel = CancellationToken::new();
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let log = Arc::clone(&seen);
        let text = run_graph(&cancel, move |node, _prior| {
            let log = Arc::clone(&log);
            async move {
                log.lock().expect("log").push(node);
                Ok(NodeOutput {
                    text: node.phase().to_string(),
                    thin: false,
                    needs_context: false,
                })
            }
        })
        .await
        .expect("graph");
        assert_eq!(
            *seen.lock().expect("log"),
            [
                ResearchNode::Plan,
                ResearchNode::Search,
                ResearchNode::Read,
                ResearchNode::Write,
            ]
        );
        assert_eq!(text, "Writing");
    }

    #[tokio::test]
    async fn a_plan_gathers_context_once_then_researches() {
        let cancel = CancellationToken::new();
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let log = Arc::clone(&seen);
        let text = run_graph(&cancel, move |node, _prior| {
            let log = Arc::clone(&log);
            async move {
                log.lock().expect("log").push(node);
                Ok(NodeOutput {
                    text: node.phase().to_string(),
                    thin: false,
                    needs_context: node == ResearchNode::Plan,
                })
            }
        })
        .await
        .expect("graph");
        assert_eq!(
            *seen.lock().expect("log"),
            [
                ResearchNode::Plan,
                ResearchNode::ContextSearch,
                ResearchNode::ContextRead,
                ResearchNode::Plan,
                ResearchNode::Search,
                ResearchNode::Read,
                ResearchNode::Write,
            ]
        );
        assert_eq!(text, "Writing");
    }

    #[tokio::test]
    async fn a_thin_read_searches_once_more_then_writes() {
        let cancel = CancellationToken::new();
        let reads = Arc::new(AtomicU32::new(0));
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let log = Arc::clone(&seen);
        let read_count = Arc::clone(&reads);
        let text = run_graph(&cancel, move |node, _prior| {
            let log = Arc::clone(&log);
            let read_count = Arc::clone(&read_count);
            async move {
                log.lock().expect("log").push(node);
                let thin = if node == ResearchNode::Read {
                    read_count.fetch_add(1, Ordering::Relaxed) == 0
                } else {
                    false
                };
                Ok(NodeOutput {
                    text: node.phase().to_string(),
                    thin,
                    needs_context: false,
                })
            }
        })
        .await
        .expect("graph");
        assert_eq!(
            *seen.lock().expect("log"),
            [
                ResearchNode::Plan,
                ResearchNode::Search,
                ResearchNode::Read,
                ResearchNode::Search,
                ResearchNode::Read,
                ResearchNode::Write,
            ]
        );
        assert_eq!(text, "Writing");
    }

    tokio::task_local! {
        pub(super) static CACHE_HOOK: (jig::cache_eval::UsageLog, jig::cache_eval::EvalPrompt);
    }

    async fn searxng() -> (wiremock::MockServer, SearchConfig) {
        use wiremock::matchers::path;
        let server = wiremock::MockServer::start().await;
        wiremock::Mock::given(path("/search"))
            .respond_with(wiremock::ResponseTemplate::new(200).set_body_json(json!({
                "results": [{
                    "title": "Harbor weather",
                    "url": "https://www.apple.com/",
                    "content": "The harbor code is QX-82.",
                    "engine": "duckduckgo"
                }]
            })))
            .mount(&server)
            .await;
        let config = SearchConfig::new(
            SearchBackendKind::Searxng,
            server.uri(),
            std::time::Duration::ZERO,
        );
        (server, config)
    }

    async fn nodes(
        options: &ChatOptions,
        search: &SearchConfig,
        task: &str,
        log: Option<&jig::cache_eval::UsageLog>,
    ) -> Result<Vec<(ResearchNode, String)>, CharlotteError> {
        let http = http_client_from_env().map_err(|err| CharlotteError::msg(err.to_string()))?;
        let cancel = CancellationToken::new();
        let browser_config = BrowserConfig::default();
        let mut browser = None;
        let on_event: ResearchSink = Arc::new(|_| {});
        let mut live = Live {
            cancel: &cancel,
            task,
            http: &http,
            options,
            tool_rounds: 4,
            search,
            browser_config: &browser_config,
            browser: &mut browser,
            on_event: &on_event,
        };
        let mut prior = String::new();
        let mut out = Vec::new();
        for node in [
            ResearchNode::Plan,
            ResearchNode::Search,
            ResearchNode::Write,
        ] {
            if let Some(log) = log {
                log.label(format!("{task} {}", node.phase()));
            }
            let output = live_step(&mut live, node, &prior).await?;
            prior = join_prior(&prior, node, &output.text);
            out.push((node, output.text));
        }
        Ok(out)
    }

    #[tokio::test]
    async fn cache_eval_research_nodes_reuse_each_node_prefix()
    -> Result<(), Box<dyn std::error::Error>> {
        use jig::cache_eval::{CaptureServer, Reply, check_turns};

        let server = CaptureServer::start(|_, call| {
            if !call.has_tools() {
                return Reply::text(
                    json!({ "needs_context": false, "plan": "Find the harbor code." }).to_string(),
                );
            }
            let start = call.current_user_index().unwrap_or(0);
            if call.history[start..].iter().any(|s| s.tool_result) {
                Reply::text("Harbor weather https://www.apple.com/")
            } else {
                Reply::tool("web_search", json!({ "query": "harbor code" }))
            }
        })
        .await?;
        let (search_server, search) = searxng().await;
        let options = research_chat_options_from("test-key", server.url(), "", 4, None)?;
        let mut per_node: [Vec<Vec<jig::cache_eval::Captured>>; 3] = Default::default();
        for task in ["What is the harbor code?", "Who runs the harbor?"] {
            nodes(&options, &search, task, None).await?;
            let calls = server.take();
            jig::cache_eval::check_calls(&calls, 4)?;
            per_node[0].push(calls[..1].to_vec());
            per_node[1].push(calls[1..3].to_vec());
            per_node[2].push(calls[3..].to_vec());
        }
        for (name, turns) in ["plan", "search", "write"].iter().zip(&per_node) {
            check_turns(&format!("charlotte {name} node"), turns, 4)?;
        }
        let (plan, write) = (&per_node[0][0][0], &per_node[2][0][0]);
        assert_eq!(plan.system_text(), write.system_text());
        assert_eq!(plan.prompt_cache_key, write.prompt_cache_key);
        assert!(
            plan.turn_context()
                .unwrap_or_default()
                .contains(PLAN_INSTRUCTION)
        );
        let searches = search_server.received_requests().await.unwrap_or_default();
        assert_eq!(searches.len(), 2);
        Ok(())
    }

    #[tokio::test]
    #[ignore = "calls live providers"]
    async fn cache_eval_live_research_nodes() -> Result<(), Box<dyn std::error::Error>> {
        use jig::cache_eval::{EvalPrompt, UsageLog, check_context_followed};

        let key = std::env::var("OPENAI_API_KEY")?;
        let base = std::env::var("OPENAI_BASE_URL").unwrap_or_default();
        let options = research_chat_options_from(&key, &base, "", 4, None)?;
        let (search_server, search) = searxng().await;
        let log = UsageLog::default();
        let hook = (log.clone(), EvalPrompt::new());
        let tasks = [
            "What is the harbor code? Search only web_search.",
            "Which code does the harbor use? Search only web_search.",
        ];
        CACHE_HOOK
            .scope(hook, async {
                for task in tasks {
                    let out = nodes(&options, &search, task, Some(&log)).await?;
                    let written = &out[2].1;
                    assert!(written.contains("QX-82"), "{written}");
                    check_context_followed(written)?;
                }
                Ok::<_, Box<dyn std::error::Error>>(())
            })
            .await?;
        let searches = search_server.received_requests().await.unwrap_or_default();
        assert!(searches.len() >= 2, "web_search did not run in each pass");
        log.finish("charlotte research nodes")?;
        Ok(())
    }
}
