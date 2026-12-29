use std::sync::atomic::{AtomicUsize, Ordering};

use jig::cache_eval::{
    CaptureServer, RECALL_FACT, Reply, UsageLog, check_context_followed, check_recall, check_turns,
    engineering_prompts, engineering_reply,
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
    let base_url =
        std::env::var("OPENAI_BASE_URL").unwrap_or_else(|_| "https://api.openai.com".to_string());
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
