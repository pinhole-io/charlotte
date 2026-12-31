use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::event::noted_tool;
use super::graph_live::{GRAPH_SPEC, graph_completer};
use super::types::{Live, ReportFailure, SearchTool};
use super::*;

const EMPTY_SEARCH_STOP_AFTER: usize = 2;

struct EmptySearchGuard {
    empty: AtomicUsize,
    seen: Mutex<HashMap<String, Value>>,
}

impl EmptySearchGuard {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            empty: AtomicUsize::new(0),
            seen: Mutex::new(HashMap::new()),
        })
    }

    fn cached(&self, key: &str) -> Option<Value> {
        self.seen
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get(key)
            .cloned()
    }

    fn remember(&self, key: String, value: Value) {
        if search_payload_is_empty(&value) {
            self.empty.fetch_add(1, Ordering::Relaxed);
        }
        self.seen
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert(key, value);
    }

    fn hits_markdown(&self) -> String {
        let seen = self
            .seen
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut lines = Vec::new();
        let mut seen_urls = std::collections::HashSet::new();
        for payload in seen.values() {
            for row in search_rows(payload) {
                let url = row.get("url").and_then(Value::as_str).unwrap_or("").trim();
                if url.is_empty() || !seen_urls.insert(url.to_ascii_lowercase()) {
                    continue;
                }
                let title = row
                    .get("title")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim();
                let snippet = row
                    .get("snippet")
                    .or_else(|| row.get("content"))
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim();
                lines.push(format!("- {title} {url} {snippet}"));
            }
        }
        if lines.is_empty() {
            String::new()
        } else {
            format!("Search hits:\n{}", lines.join("\n"))
        }
    }

    fn should_stop(&self) -> bool {
        self.empty.load(Ordering::Relaxed) >= EMPTY_SEARCH_STOP_AFTER
    }
}

struct GuardedSearchTool {
    inner: Arc<dyn Tool>,
    guard: Arc<EmptySearchGuard>,
}

#[async_trait]
impl Tool for GuardedSearchTool {
    fn spec(&self) -> ToolSpec {
        self.inner.spec()
    }

    async fn call(&self, arguments: Value) -> Result<Value, ToolInvokeError> {
        let tool = self.inner.spec().name;
        let query = arguments
            .get("query")
            .and_then(Value::as_str)
            .unwrap_or("")
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .to_ascii_lowercase();
        let key = format!("{tool}:{query}");
        if let Some(cached) = self.guard.cached(&key) {
            return Ok(cached);
        }
        if self.guard.should_stop() {
            return Ok(json!({
                "ok": false,
                "error": "empty_search_budget",
                "results": [],
                "papers": [],
                "message": "Two searches in this node returned no results. Stop searching and use the sources already found.",
            }));
        }
        let value = self.inner.call(arguments.clone()).await?;
        if search_payload_is_empty(&value)
            && let Some(retry_query) = query_without_site_operator(&query)
        {
            let mut retry_args = arguments;
            if let Some(obj) = retry_args.as_object_mut() {
                obj.insert("query".to_string(), json!(retry_query.clone()));
            }
            let retry = self.inner.call(retry_args).await?;
            if !search_payload_is_empty(&retry) {
                self.guard.remember(key, retry.clone());
                return Ok(retry);
            }
        }
        self.guard.remember(key, value.clone());
        Ok(value)
    }
}

pub(super) fn search_payload_is_empty(value: &Value) -> bool {
    if let Some(results) = value.get("results").and_then(Value::as_array) {
        return results.is_empty();
    }
    if let Some(papers) = value.get("papers").and_then(Value::as_array) {
        return papers.is_empty();
    }
    value.get("ok").and_then(Value::as_bool) == Some(false)
}

fn search_rows(value: &Value) -> Vec<&Value> {
    value
        .get("results")
        .or_else(|| value.get("papers"))
        .and_then(Value::as_array)
        .map(|rows| rows.iter().collect())
        .unwrap_or_default()
}

pub(super) fn query_without_site_operator(query: &str) -> Option<String> {
    let mut kept = Vec::new();
    let mut saw_site = false;
    for token in query.split_whitespace() {
        if token.to_ascii_lowercase().starts_with("site:") {
            saw_site = true;
            continue;
        }
        kept.push(token);
    }
    if !saw_site {
        return None;
    }
    let retry = kept.join(" ");
    if retry.is_empty() { None } else { Some(retry) }
}

pub(super) fn append_search_hits(text: &str, hits: &str) -> String {
    if hits.trim().is_empty() {
        return text.to_string();
    }
    if text.contains(hits.trim()) {
        return text.to_string();
    }
    format!("{text}\n\n{hits}")
}

pub(super) async fn search_node(
    live: &mut Live<'_>,
    instruction: &str,
    user: &str,
) -> Result<NodeOutput, CharlotteError> {
    let handle = ensure_browser(live.search, live.browser_config, live.browser).await?;
    let registry = ToolRegistry::new();
    let guard = EmptySearchGuard::new();
    let search: Arc<dyn Tool> = Arc::new(GuardedSearchTool {
        inner: Arc::new(SearchTool {
            http: live.http.clone(),
            search: live.search.clone(),
            browser: handle,
        }),
        guard: Arc::clone(&guard),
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
        let paper_search = Arc::new(GuardedSearchTool {
            inner: crate::tools::paper_search_tool(live.http, live.search),
            guard: Arc::clone(&guard),
        });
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
        text: append_search_hits(&text, &guard.hits_markdown()),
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
    let registry = ToolRegistry::new();
    if live.search.backend == SearchBackendKind::Searxng {
        let fetch = crate::tools::FetchTool {
            http: live.http.clone(),
            policy: live.browser_config.url_policy.clone(),
        };
        registry
            .register(Arc::new(ReportFailure::new(noted_tool(
                Arc::new(fetch),
                Arc::clone(live.on_event),
            ))))
            .await
            .map_err(|err| CharlotteError::msg(err.to_string()))?;
    } else {
        let handle = open_browser(live.browser_config, live.browser).await?;
        for tool in research_read_tools(&handle, live.browser_config, live.http) {
            registry
                .register(Arc::new(ReportFailure::new(noted_tool(
                    tool,
                    Arc::clone(live.on_event),
                ))))
                .await
                .map_err(|err| CharlotteError::msg(err.to_string()))?;
        }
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct CountingSearch {
        calls: AtomicUsize,
        empty: bool,
    }

    #[async_trait]
    impl Tool for CountingSearch {
        fn spec(&self) -> ToolSpec {
            ToolSpec {
                name: "web_search".to_string(),
                description: None,
                static_tool: false,
                parameters_schema: json!({"type": "object"}),
            }
        }

        async fn call(&self, _arguments: Value) -> Result<Value, ToolInvokeError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            if self.empty {
                Ok(json!({"results": []}))
            } else {
                Ok(json!({"results": [{"title": "Hit", "url": "https://example.org"}]}))
            }
        }
    }

    #[tokio::test]
    async fn empty_search_guard_stops_after_two_misses_and_reuses_queries() {
        let inner = Arc::new(CountingSearch {
            calls: AtomicUsize::new(0),
            empty: true,
        });
        let tool = GuardedSearchTool {
            inner: inner.clone(),
            guard: EmptySearchGuard::new(),
        };
        let first = tool
            .call(json!({"query": "missing one"}))
            .await
            .expect("first");
        let repeat = tool
            .call(json!({"query": "missing one"}))
            .await
            .expect("repeat");
        let second = tool
            .call(json!({"query": "missing two"}))
            .await
            .expect("second");
        let blocked = tool
            .call(json!({"query": "missing three"}))
            .await
            .expect("blocked");
        assert_eq!(first["results"], json!([]));
        assert_eq!(repeat["results"], json!([]));
        assert_eq!(second["results"], json!([]));
        assert_eq!(blocked["error"], "empty_search_budget");
        assert_eq!(inner.calls.load(Ordering::SeqCst), 2);
        assert!(search_payload_is_empty(&first));
    }

    struct SiteSensitiveSearch {
        calls: AtomicUsize,
    }

    #[async_trait]
    impl Tool for SiteSensitiveSearch {
        fn spec(&self) -> ToolSpec {
            ToolSpec {
                name: "web_search".to_string(),
                description: None,
                static_tool: false,
                parameters_schema: json!({"type": "object"}),
            }
        }

        async fn call(&self, arguments: Value) -> Result<Value, ToolInvokeError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let query = arguments.get("query").and_then(Value::as_str).unwrap_or("");
            if query.to_ascii_lowercase().contains("site:") {
                Ok(json!({"results": []}))
            } else {
                Ok(json!({
                    "results": [{
                        "title": "Retry hit",
                        "url": "https://example.org/retry",
                        "snippet": "found without site"
                    }]
                }))
            }
        }
    }

    #[tokio::test]
    async fn empty_site_query_retries_without_site_before_counting_empty() {
        let inner = Arc::new(SiteSensitiveSearch {
            calls: AtomicUsize::new(0),
        });
        let guard = EmptySearchGuard::new();
        let tool = GuardedSearchTool {
            inner: inner.clone(),
            guard: Arc::clone(&guard),
        };
        let result = tool
            .call(json!({"query": "site:redis.io/docs eviction"}))
            .await
            .expect("retry");
        assert_eq!(result["results"][0]["url"], "https://example.org/retry");
        assert_eq!(inner.calls.load(Ordering::SeqCst), 2);
        assert!(!guard.should_stop());
        let hits = guard.hits_markdown();
        assert!(hits.contains("https://example.org/retry"));
        let appended = append_search_hits("model summary without urls", &hits);
        assert!(appended.contains("https://example.org/retry"));
    }

    #[test]
    fn query_without_site_operator_strips_host_and_path_tokens() {
        assert_eq!(
            query_without_site_operator("site:redis.io/docs/latest eviction ttl").as_deref(),
            Some("eviction ttl")
        );
        assert_eq!(query_without_site_operator("cache eviction"), None);
    }
}
