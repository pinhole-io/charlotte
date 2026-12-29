//! CLI: interactive chat with the Charlotte (web) and Babe (Qdrant) agents.

use std::io::{self, Write};
use std::sync::Arc;

use anyhow::Context;
use charlotte::{
    AutomationProfile, BriefMode, BrowserConfig, BrowserHandle, DEFAULT_PAPERS_COLLECTION,
    PaperLibrary, SearchBackendKind, SuperGlueEmbedder, agents, apply_browser_config_from_env,
    charlotte_offload_config, compact_tool_messages, expand_user_request_to_research_brief_shaped,
    http_client_from_env, judge_brief_gate, make_tool_llm_context, new_notepad,
    register_charlotte_notepad_offload, register_charlotte_with_notepad, register_library_tools,
    register_paper_tools, search_config_from_env, should_expand_brief, url_policy_from_env,
};
use clap::{Parser, Subcommand};
use jig::{
    AgentRunner, AgentSpec, EngineDriver, StreamPiece, ToolPoint, TurnInput, VerifierRegistry,
    WorkflowRegistry,
};
use qdrant_client::Qdrant;
use superglue::chat::ChatOptions;
use superglue::guardrails::GuardrailRegistry;
use superglue::hooks::HookRegistry;
use superglue::http::HttpClient;
use superglue::openai::ChatMessage;
use superglue::providers::{ProviderCredentials, ProviderId};

#[derive(Parser)]
#[command(
    name = "charlotte",
    version,
    about = "Interactive chat with Charlotte (web) or Babe (Qdrant) agents"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Interactive REPL (stdin). Subcommands pick the agent.
    Chat {
        #[command(subcommand)]
        agent: ChatAgent,
    },
}

#[derive(Subcommand)]
enum ChatAgent {
    /// Web research: browser tools (navigate, web_search, page_markdown, etc.). Brief expansion is routed by `CHARLOTTE_BRIEF_MODE`.
    Charlotte {
        /// Show the Chromium window (default is headless).
        #[arg(long)]
        headed: bool,
        /// Best-effort stealth automation profile.
        #[arg(long)]
        stealth: bool,
        /// Print debug telemetry (tool calls + reasoning summaries) while chatting.
        #[arg(long)]
        debug_chat: bool,
    },
    /// Paper RAG: search, read, store, and query papers in Qdrant.
    Babe {
        /// Qdrant gRPC URL (also `QDRANT_URL`).
        #[arg(long, default_value = "http://localhost:6334", env = "QDRANT_URL")]
        qdrant_url: String,
    },
}

const DEFAULT_MODEL: &str = "gpt-6-luna";

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    let key = std::env::var("OPENAI_API_KEY").context("set OPENAI_API_KEY for the LLM")?;
    if key.is_empty() {
        anyhow::bail!("OPENAI_API_KEY is empty");
    }

    let base_url =
        std::env::var("OPENAI_BASE_URL").unwrap_or_else(|_| "https://api.openai.com".to_string());
    let model = std::env::var("OPENAI_MODEL").unwrap_or_else(|_| DEFAULT_MODEL.to_string());

    let mut base_opts = ChatOptions {
        base_url,
        api_key: secrecy::SecretString::from(key),
        model,
        // Chat Completions rejects Luna function tools unless this is `none`.
        // The chat loops below use the Responses API, which keeps `high` and
        // still returns tool-call arguments.
        reasoning_effort: Some("high".to_string()),
        max_tool_rounds: 20,
        temperature: Some(0.2),
        ..Default::default()
    };
    let env_creds = ProviderCredentials::from_env();
    if env_creds.has_key(ProviderId::TypeSafe) {
        base_opts.provider_credentials = Some(Arc::new(env_creds));
    }

    let http = http_client_from_env()?;
    let hooks = Arc::new(HookRegistry::new());
    let guardrails = Arc::new(GuardrailRegistry::new());

    match cli.command {
        Command::Chat { agent } => match agent {
            ChatAgent::Charlotte {
                headed,
                stealth,
                debug_chat,
            } => {
                run_charlotte(
                    &http,
                    &hooks,
                    &guardrails,
                    &base_opts,
                    debug_chat,
                    apply_browser_config_from_env(BrowserConfig {
                        headless: !headed,
                        automation_profile: if stealth {
                            AutomationProfile::Stealth
                        } else {
                            AutomationProfile::default()
                        },
                        ..Default::default()
                    }),
                )
                .await?;
            }
            ChatAgent::Babe { qdrant_url } => {
                run_babe(&http, &hooks, &guardrails, &base_opts, &qdrant_url).await?;
            }
        },
    }

    Ok(())
}

async fn should_expand_brief_auto(
    mode: BriefMode,
    http: &HttpClient,
    hooks: &HookRegistry,
    guardrails: &GuardrailRegistry,
    base_opts: &ChatOptions,
    user_text: &str,
) -> anyhow::Result<(bool, &'static str, Option<charlotte::BriefTaskShape>)> {
    match mode {
        BriefMode::Always => Ok((true, "always", None)),
        BriefMode::Never => Ok((false, "never", None)),
        BriefMode::Heuristic => Ok((should_expand_brief(user_text), "heuristic", None)),
        BriefMode::Llm => {
            let decision = judge_brief_gate(http, hooks, guardrails, base_opts, user_text).await?;
            let source = if decision.via_system_one {
                "system_one"
            } else {
                "llm"
            };
            Ok((decision.expand, source, decision.shape))
        }
    }
}

async fn run_charlotte(
    http: &HttpClient,
    hooks: &Arc<HookRegistry>,
    guardrails: &Arc<GuardrailRegistry>,
    base_opts: &ChatOptions,
    debug_chat: bool,
    browser_config: BrowserConfig,
) -> anyhow::Result<()> {
    let browser = BrowserHandle::from_config(browser_config.clone())
        .await
        .map_err(|e| anyhow::anyhow!(e))?;
    let search_config = search_config_from_env().map_err(|e| anyhow::anyhow!(e))?;
    let backend_id = browser.backend_id().await.map_err(|e| anyhow::anyhow!(e))?;
    let cdp_endpoint = std::env::var("CHARLOTTE_CDP_ENDPOINT").ok();
    let tools = superglue::tools::ToolRegistry::new();
    let notepad = new_notepad();
    let llm_context = make_tool_llm_context(http, hooks, guardrails, base_opts);
    register_charlotte_with_notepad(
        &tools,
        &browser,
        &browser_config,
        &search_config,
        http,
        Some(llm_context),
        notepad.clone(),
    )
    .await
    .map_err(|e| anyhow::anyhow!(e.to_string()))?;
    let mut offload_cfg = charlotte_offload_config();
    offload_cfg.auto_offload = true;
    register_charlotte_notepad_offload(hooks.as_ref(), notepad.clone(), offload_cfg.clone()).await;

    let spec = agents::charlotte::charlotte_agent_spec();
    let completer = agents::charlotte::prepare_completer(
        http.clone(),
        Arc::clone(hooks),
        Arc::clone(guardrails),
        base_opts,
    );
    let drivers = agents::charlotte::charlotte_drivers();
    let workflows = WorkflowRegistry::with_chat(500);
    let verifiers = VerifierRegistry::with_builtins();
    let brief_mode_env = std::env::var("CHARLOTTE_BRIEF_MODE").ok();
    let brief_mode = BriefMode::parse_env(brief_mode_env.as_deref());

    println!(
        "Charlotte — web research. Type exit or quit to leave.\n\
         Environment: OPENAI_BASE_URL, OPENAI_MODEL (optional; default gpt-6-luna).\n\
         HTTP: HTTP_MAX_RETRIES, HTTP_RETRY_* , HTTP_QUOTA_PER_SECOND (optional).\n\
         Brief mode: CHARLOTTE_BRIEF_MODE=llm|heuristic|always|never (default llm).\n\
         Browser: CHARLOTTE_STORAGE_STATE_PATH, CHARLOTTE_SEARCH_URL_TEMPLATE, CHARLOTTE_WEB_SEARCH_ACTION_TIMEOUT_SECS, CHARLOTTE_ALLOW_HOST_SUFFIXES, CHARLOTTE_BLOCK_PRIVATE_IPS, CHARLOTTE_BROWSER_BACKEND, CHARLOTTE_CDP_ENDPOINT (optional).\n\
         Search: CHARLOTTE_SEARCH_BACKEND=searxng|browser, CHARLOTTE_SEARXNG_URL (default http://127.0.0.1:18088), CHARLOTTE_SEARXNG_REQUEST_TIMEOUT_SECS (default 120), CHARLOTTE_WEB_SEARCH_COOLDOWN_SECS (default 20).\n\
         Notepad: notepad_* tools enabled; large tool output auto-offloads to stubs.\n\
         Parallel: scrape_many opens isolated tabs on the shared browser (default 3 at a time).\n\
         Active search backend: {search_backend}{search_detail}\n\
         Active browser backend: {backend_id}{}\n\
         Active model: {model}\n\
         Active reasoning: high (Responses API)\n",
        cdp_endpoint
            .as_ref()
            .map(|e| format!(" ({e})"))
            .unwrap_or_default(),
        search_backend = search_config.backend.as_str(),
        search_detail = match search_config.backend {
            SearchBackendKind::Searxng => {
                format!(" ({})", search_config.searxng_base_url)
            }
            SearchBackendKind::Browser => String::new(),
        },
        model = base_opts.model,
    );
    eprintln!("[trace] tool calls print here. Pass --debug-chat for model reasoning.");
    if debug_chat {
        eprintln!("[debug] enabled: reasoning summaries");
    }

    let mut transcript: Vec<ChatMessage> = Vec::new();
    let stdin = io::stdin();
    loop {
        print!("You: ");
        io::stdout().flush().ok();
        let mut line = String::new();
        if stdin.read_line(&mut line)? == 0 {
            break;
        }
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if line.eq_ignore_ascii_case("exit") || line.eq_ignore_ascii_case("quit") {
            break;
        }

        let (should_expand, gate_source, brief_shape) = should_expand_brief_auto(
            brief_mode,
            http,
            hooks.as_ref(),
            guardrails.as_ref(),
            base_opts,
            line,
        )
        .await?;
        eprintln!(
            "brief_mode={} ({gate_source})",
            if should_expand { "expanded" } else { "direct" }
        );
        let mut volatile = Vec::new();
        if should_expand {
            let brief = expand_user_request_to_research_brief_shaped(
                http,
                hooks.as_ref(),
                guardrails.as_ref(),
                base_opts,
                &search_config,
                line,
                brief_shape,
            )
            .await?;
            eprintln!("\n--- Research brief ---\n{brief}\n");
            volatile.push(format!(
                "Research brief (execute with the registered browser tools until success criteria are met):\n\n{brief}"
            ));
        }
        print!("\nCharlotte: ");
        io::stdout().flush().ok();
        let outcome = run_turn(
            &TurnSession {
                completer: &completer,
                spec,
                drivers: &drivers,
                workflows: &workflows,
                verifiers: &verifiers,
                tools: &tools,
                options: base_opts,
                debug_chat,
            },
            &transcript,
            line,
            &volatile,
        )
        .await?;
        println!();
        {
            let mut stored = outcome.transcript;
            let mut np = notepad.write().await;
            compact_tool_messages(&mut stored, &mut np, &offload_cfg);
            transcript = stored;
        }
        if outcome.reply.is_empty() {
            println!("(no text)\n");
        }
    }

    browser.close().await.map_err(|e| anyhow::anyhow!(e))?;
    Ok(())
}

fn render_piece(piece: StreamPiece, debug_chat: bool) {
    match piece {
        StreamPiece::Text(text) => {
            print!("{text}");
            io::stdout().flush().ok();
        }
        StreamPiece::Reasoning(text) if debug_chat => {
            eprint!("{text}");
        }
        StreamPiece::Reasoning(_) => {}
        StreamPiece::Tool(tool) => match tool.point {
            ToolPoint::Call => eprintln!(
                "[tool:call] {}({})",
                tool.name,
                preview(&tool.arguments, 180)
            ),
            ToolPoint::Result => eprintln!(
                "[tool:done] {} {}",
                tool.name,
                if tool.ok { "ok" } else { tool.error.as_str() }
            ),
            ToolPoint::Blocked => eprintln!("[tool:block] {} {}", tool.name, tool.error),
        },
    }
}

struct TurnSession<'a> {
    completer: &'a jig::SuperGlueCompleter,
    spec: &'static AgentSpec,
    drivers: &'a [Arc<dyn EngineDriver>],
    workflows: &'a WorkflowRegistry,
    verifiers: &'a VerifierRegistry,
    tools: &'a superglue::tools::ToolRegistry,
    options: &'a ChatOptions,
    debug_chat: bool,
}

async fn run_turn(
    session: &TurnSession<'_>,
    transcript: &[ChatMessage],
    user_text: &str,
    volatile: &[String],
) -> anyhow::Result<jig::TurnOutcome> {
    let thinking = session
        .options
        .reasoning_effort
        .clone()
        .unwrap_or_else(|| "none".to_string());
    let cancel = superglue::cancel::CancellationToken::new();
    AgentRunner::run(
        session.completer,
        TurnInput {
            spec: session.spec,
            drivers: session.drivers,
            workflows: session.workflows,
            verifiers: session.verifiers,
            tools: session.tools,
            history: &[],
            transcript,
            user_text,
            stable: &[],
            volatile,
            cancel,
            single: true,
            unattended: false,
            server_rounds: 500,
            swarm_steps: 1,
            model: &session.options.model,
            thinking: &thinking,
            temperature: session.options.temperature,
            steering: None,
            loop_state: None,
            engineering: true,
            resume_user: None,
        },
        |piece| render_piece(piece, session.debug_chat),
    )
    .await
    .map_err(|err| anyhow::anyhow!(err.to_string()))
}

fn preview(s: &str, max_chars: usize) -> String {
    let compact = s.split_whitespace().collect::<Vec<_>>().join(" ");
    if compact.chars().count() <= max_chars {
        compact
    } else {
        format!("{}...", compact.chars().take(max_chars).collect::<String>())
    }
}

async fn run_babe(
    http: &HttpClient,
    hooks: &Arc<HookRegistry>,
    guardrails: &Arc<GuardrailRegistry>,
    base_opts: &ChatOptions,
    qdrant_url: &str,
) -> anyhow::Result<()> {
    let api_key = std::env::var("QDRANT_API_KEY")
        .ok()
        .filter(|s| !s.is_empty());
    let client = Qdrant::from_url(qdrant_url)
        .api_key(api_key)
        .build()
        .map_err(|e| anyhow::anyhow!(e))?;

    let search_config = search_config_from_env().map_err(|e| anyhow::anyhow!(e))?;
    let policy = url_policy_from_env();
    let embedder = Arc::new(
        SuperGlueEmbedder::from_env(http.clone()).map_err(|e| anyhow::anyhow!(e.to_string()))?,
    );
    let library = Arc::new(
        PaperLibrary::new(Arc::new(client), DEFAULT_PAPERS_COLLECTION, embedder)
            .map_err(|e| anyhow::anyhow!(e.to_string()))?,
    );

    let tools = superglue::tools::ToolRegistry::new();
    register_paper_tools(&tools, http, &search_config, &policy)
        .await
        .map_err(|e| anyhow::anyhow!(e.to_string()))?;
    register_library_tools(&tools, library, http, &policy)
        .await
        .map_err(|e| anyhow::anyhow!(e.to_string()))?;

    let spec = agents::babe::babe_agent_spec();
    let completer = agents::charlotte::prepare_completer(
        http.clone(),
        Arc::clone(hooks),
        Arc::clone(guardrails),
        base_opts,
    );
    let drivers = agents::babe::babe_drivers();
    let workflows = WorkflowRegistry::with_chat(20);
    let verifiers = VerifierRegistry::with_builtins();

    println!(
        "Babe — paper library RAG. Type exit or quit to leave.\n\
         Qdrant: {qdrant_url} (collection {DEFAULT_PAPERS_COLLECTION}; optional QDRANT_API_KEY).\n"
    );

    let mut transcript: Vec<ChatMessage> = Vec::new();
    let stdin = io::stdin();
    loop {
        print!("You: ");
        io::stdout().flush().ok();
        let mut line = String::new();
        if stdin.read_line(&mut line)? == 0 {
            break;
        }
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if line.eq_ignore_ascii_case("exit") || line.eq_ignore_ascii_case("quit") {
            break;
        }

        print!("\nBabe: ");
        io::stdout().flush().ok();
        let outcome = run_turn(
            &TurnSession {
                completer: &completer,
                spec,
                drivers: &drivers,
                workflows: &workflows,
                verifiers: &verifiers,
                tools: &tools,
                options: base_opts,
                debug_chat: false,
            },
            &transcript,
            line,
            &[],
        )
        .await?;
        println!();
        transcript = outcome.transcript;
        if outcome.reply.is_empty() {
            println!("(no text)\n");
        }
    }

    Ok(())
}

#[cfg(test)]
mod cache_eval {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use jig::cache_eval::{
        CaptureServer, RECALL_FACT, Reply, UsageLog, check_context_followed, check_recall,
        check_turns, engineering_prompts, engineering_reply,
    };
    use serde_json::{Value, json};
    use superglue::tools::{Tool, ToolInvokeError, ToolRegistry, ToolSpec};

    use super::*;

    /// Stands in for `web_search`, so the session needs no browser.
    struct DockSearch(Arc<AtomicUsize>);

    #[async_trait::async_trait]
    impl Tool for DockSearch {
        fn spec(&self) -> ToolSpec {
            ToolSpec::new(
                "web_search",
                json!({
                    "type": "object",
                    "properties": { "query": { "type": "string" } },
                    "required": ["query"]
                }),
            )
            .with_description("Search the web.")
        }

        async fn call(&self, _arguments: Value) -> Result<Value, ToolInvokeError> {
            self.0.fetch_add(1, Ordering::SeqCst);
            Ok(json!({ "results": [{
                "title": "Harbor", "url": "https://www.apple.com/",
                "snippet": "The harbor code is QX-82."
            }]}))
        }
    }

    async fn session(
        options: &ChatOptions,
        credentials: ProviderCredentials,
        prompts: &[String],
        mut after: impl FnMut(usize, &jig::TurnOutcome) -> anyhow::Result<()>,
        log: Option<&UsageLog>,
    ) -> anyhow::Result<usize> {
        let http = http_client_from_env()?;
        let completer = agents::charlotte::prepare_completer(
            http,
            Arc::new(HookRegistry::new()),
            Arc::new(GuardrailRegistry::new()),
            options,
        );
        completer.set_credentials(credentials);
        if let Some(log) = log {
            log.install(&completer, jig::cache_eval::EvalPrompt::new());
        }
        let tools = ToolRegistry::new();
        let searches = Arc::new(AtomicUsize::new(0));
        tools
            .register(Arc::new(DockSearch(Arc::clone(&searches))))
            .await?;
        // One lane, so the eval measures reuse on the same lane.
        let drivers = agents::charlotte::quick_drivers();
        let workflows = WorkflowRegistry::with_chat(500);
        let verifiers = VerifierRegistry::with_builtins();
        let session = TurnSession {
            completer: &completer,
            spec: agents::charlotte::charlotte_agent_spec(),
            drivers: &drivers,
            workflows: &workflows,
            verifiers: &verifiers,
            tools: &tools,
            options,
            debug_chat: false,
        };
        let notepad = new_notepad();
        let mut offload = charlotte_offload_config();
        offload.auto_offload = true;
        let mut transcript = Vec::new();
        for (index, prompt) in prompts.iter().enumerate() {
            if let Some(log) = log {
                log.label(format!("turn {}", index + 1));
            }
            let brief = vec![format!("Research brief: {prompt}")];
            let outcome = run_turn(&session, &transcript, prompt, &brief).await?;
            after(index, &outcome)?;
            let mut stored = outcome.transcript;
            compact_tool_messages(&mut stored, &mut *notepad.write().await, &offload);
            transcript = stored;
        }
        Ok(searches.load(Ordering::SeqCst))
    }

    fn options(base_url: &str, key: &str) -> ChatOptions {
        ChatOptions {
            base_url: base_url.to_string(),
            api_key: secrecy::SecretString::from(key),
            model: DEFAULT_MODEL.to_string(),
            reasoning_effort: Some("high".to_string()),
            max_tool_rounds: 20,
            temperature: Some(0.2),
            ..Default::default()
        }
    }

    #[tokio::test]
    async fn consecutive_session_turns_reuse_the_prefix() -> anyhow::Result<()> {
        let server = CaptureServer::start(|_, call| {
            if let Some(reply) = engineering_reply(call) {
                return reply;
            }
            let start = call.current_user_index().unwrap_or(0);
            if call.has_tools() && !call.history[start..].iter().any(|s| s.tool_result) {
                Reply::tool("web_search", json!({ "query": "harbor code" }))
            } else {
                Reply::text("The harbor code is QX-82.")
            }
        })
        .await?;
        let prompts = [
            "Find the harbor code.",
            "Find it again.",
            "Check once more.",
        ]
        .map(str::to_string);
        let mut turns = Vec::new();
        let searches = session(
            &options(server.url(), "test-key"),
            server.credentials(),
            &prompts,
            |_, outcome| {
                assert_eq!(outcome.reply, "The harbor code is QX-82.");
                turns.push(server.take());
                Ok(())
            },
            None,
        )
        .await?;
        assert_eq!(searches, 3);
        check_turns("charlotte session", &turns, 15)?;
        Ok(())
    }

    #[tokio::test]
    #[ignore = "calls live providers"]
    async fn live_session_turns() -> anyhow::Result<()> {
        let key = std::env::var("OPENAI_API_KEY").context("set OPENAI_API_KEY")?;
        let base_url = std::env::var("OPENAI_BASE_URL")
            .unwrap_or_else(|_| "https://api.openai.com".to_string());
        let log = UsageLog::default();
        let prompts = engineering_prompts(
            &format!("Remember this dock code: {RECALL_FACT}. Do not search. Reply briefly."),
            "What dock code did I give you? Do not search. Include that code in a short reply.",
            "Call the web_search tool with the query harbor code and report the code.",
        );
        let searches = session(
            &options(&base_url, &key),
            ProviderCredentials::from_env(),
            &prompts,
            |index, outcome| {
                let reply = &outcome.reply;
                if index == 1 {
                    check_recall(reply)?;
                }
                if index == 2 {
                    assert!(reply.contains("QX-82"), "{reply}");
                }
                check_context_followed(reply)?;
                Ok(())
            },
            Some(&log),
        )
        .await?;
        assert!(searches > 0, "web_search did not run");
        log.finish("charlotte session")?;
        Ok(())
    }
}
