use super::*;

pub(super) const EVENT_QUERY_CHARS: usize = 300;

pub(super) const EVENT_TITLE_CHARS: usize = 200;

pub(super) const EVENT_URL_CHARS: usize = 2_000;

pub(super) const EVENT_PAGE_CAP: usize = 8;

pub(super) fn noted_tool(inner: Arc<dyn Tool>, on_event: ResearchSink) -> Arc<dyn Tool> {
    Arc::new(NotedTool { inner, on_event })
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

pub(super) fn research_tool_events(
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

pub(super) fn search_events(arguments: &Value, result: Option<&Value>) -> Vec<ResearchEvent> {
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

pub(super) fn read_events(
    tool: &str,
    arguments: &Value,
    result: Option<&Value>,
) -> Vec<ResearchEvent> {
    if result.is_some() {
        return Vec::new();
    }
    read_urls(tool, arguments)
        .into_iter()
        .map(ResearchEvent::Reading)
        .collect()
}

pub(super) fn read_urls(tool: &str, arguments: &Value) -> Vec<String> {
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

pub(super) fn one_url(value: Option<&Value>) -> Vec<String> {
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

pub(super) fn pages_from(value: &Value) -> Vec<ResearchPage> {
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

pub(super) fn page_from(row: &Value) -> Option<ResearchPage> {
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
pub(super) fn phase_preview(node: ResearchNode, task: &str, latest: &str) -> String {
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

pub(super) fn is_gate_token(text: &str) -> bool {
    matches!(
        text,
        "Approve the spec." | "Approve the plan." | "Approve the spec and the plan."
    ) || (text.starts_with("Need: ") && !text.contains('\n'))
}

pub(super) fn collapse_ws(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

pub(super) fn clip_event(text: &str, max: usize) -> String {
    text.trim().chars().take(max).collect()
}
