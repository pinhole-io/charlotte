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
    assert_eq!(ResearchNode::Decompose.phase(), "Decomposing");
    assert_eq!(ResearchNode::Investigate.phase(), "Investigating");
    assert_eq!(ResearchNode::Harvest.phase(), "Harvesting");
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
    let fetch = research_tool_events("fetch", &json!({"url": " https://arxiv.org/abs/1 "}), None);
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
    let paper_read = research_tool_events("paper_read", &json!({"arxiv_id": "2312.10997"}), None);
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
    let (plan, needs_context) = parse_plan_node(r#"{"needs_context":true,"plan":"name the port"}"#);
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
async fn cache_eval_research_nodes_reuse_each_node_prefix() -> Result<(), Box<dyn std::error::Error>>
{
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
    assert_eq!(
        searches.len(),
        1,
        "the second identical web_search should reuse the query cache"
    );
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
    assert!(
        !searches.is_empty(),
        "web_search did not run; identical follow-up queries may reuse the cache"
    );
    log.finish("charlotte research nodes")?;
    Ok(())
}
