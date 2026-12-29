use super::*;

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

pub(super) struct Live<'a> {
    pub(super) cancel: &'a CancellationToken,
    pub(super) task: &'a str,
    pub(super) http: &'a HttpClient,
    pub(super) options: &'a ChatOptions,
    pub(super) tool_rounds: u32,
    pub(super) search: &'a SearchConfig,
    pub(super) browser_config: &'a BrowserConfig,
    pub(super) browser: &'a mut Option<BrowserHandle>,
    pub(super) on_event: &'a ResearchSink,
}

pub(super) struct SearchTool {
    pub(super) http: HttpClient,
    pub(super) search: SearchConfig,
    pub(super) browser: Option<BrowserHandle>,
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

/// Turn a tool error into `ok: false` so [`jig::FailureTracker`] can see it.
///
/// The runner cancels the turn when the same failure repeats.
pub(super) struct ReportFailure {
    pub(super) inner: Arc<dyn Tool>,
}

impl ReportFailure {
    pub(super) fn new(inner: Arc<dyn Tool>) -> Self {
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
