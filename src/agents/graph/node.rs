use super::event::noted_tool;
use super::graph_live::{GRAPH_SPEC, graph_completer};
use super::types::{Live, ReportFailure, SearchTool};
use super::*;

pub(super) async fn search_node(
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

pub(super) async fn read_node(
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

pub(super) async fn ensure_browser(
    search: &SearchConfig,
    config: &BrowserConfig,
    browser: &mut Option<BrowserHandle>,
) -> Result<Option<BrowserHandle>, CharlotteError> {
    if search.backend == SearchBackendKind::Searxng {
        return Ok(None);
    }
    open_browser(config, browser).await.map(Some)
}

pub(super) async fn open_browser(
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

pub(super) async fn run_node(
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
