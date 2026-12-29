use super::*;

pub(crate) async fn run_turn(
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

pub(crate) fn preview(s: &str, max_chars: usize) -> String {
    let compact = s.split_whitespace().collect::<Vec<_>>().join(" ");
    if compact.chars().count() <= max_chars {
        compact
    } else {
        format!("{}...", compact.chars().take(max_chars).collect::<String>())
    }
}

pub(crate) async fn run_babe(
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
