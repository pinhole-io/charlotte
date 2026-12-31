use super::event::phase_preview;
use super::node::{read_node, run_node, search_node};
use super::types::Live;
use super::*;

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
    let search = search_config_from_env()?;
    run_research_graph_with(query, answers, cancel, options, tool_rounds, &search, watch).await
}

/// Run the live graph with an explicit [`SearchConfig`].
///
/// Callers that already built a search config, such as the ideas researcher, should
/// use this so graph searches share that throttle and cache.
pub async fn run_research_graph_with<N, P, E>(
    query: &str,
    answers: &[(String, String)],
    cancel: CancellationToken,
    options: ChatOptions,
    tool_rounds: u32,
    search: &SearchConfig,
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
        search,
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

pub(super) async fn walk_live(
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

pub(super) fn task_text(query: &str, answers: &[(String, String)]) -> String {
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

pub(super) async fn live_step(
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
                "Follow the plan. Search the web and academic papers for the investigation. Call web_search or paper_search. `site:` is a host plus the topic (`site:example.com topic`); do not put a path after the host. If a `site:` query returns no results, search again without `site:`. Report the titles, URLs, and snippets you will use.",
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
        ResearchNode::Decompose | ResearchNode::Investigate | ResearchNode::Harvest => Err(
            CharlotteError::msg("topic research stages run outside the single graph walk"),
        ),
    }
}

pub(super) const GRAPH_SPEC: AgentSpec = AgentSpec {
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

pub(super) fn graph_completer(http: &HttpClient, options: &ChatOptions) -> SuperGlueCompleter {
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
