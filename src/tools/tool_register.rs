use super::*;

impl CharlotteToolSet {
    /// Build an explicit host-selected tool set.
    pub fn build(
        browser: BrowserHandle,
        config: &BrowserConfig,
        search_config: &SearchConfig,
        http: &HttpClient,
        runtime: Option<Arc<dyn ToolRuntimeContext>>,
        selected: &[CharlotteTool],
    ) -> Result<Self, ToolInvokeError> {
        Self::build_with_limits(
            browser,
            config,
            search_config,
            http,
            runtime,
            selected,
            CharlotteToolLimits::default(),
        )
    }

    /// Build an explicit host-selected tool set with stricter host caps.
    pub fn build_with_limits(
        browser: BrowserHandle,
        config: &BrowserConfig,
        search_config: &SearchConfig,
        http: &HttpClient,
        runtime: Option<Arc<dyn ToolRuntimeContext>>,
        selected: &[CharlotteTool],
        limits: CharlotteToolLimits,
    ) -> Result<Self, ToolInvokeError> {
        validate_selected_tools(selected, &limits)?;

        let browser = Arc::new(browser);
        let guard_state = new_guard_state();
        let mut tools = Vec::with_capacity(selected.len());
        for selected_tool in selected {
            let tool: Arc<dyn Tool> = match selected_tool {
                CharlotteTool::WebSearch => Arc::new(WebSearchTool {
                    browser: Arc::clone(&browser),
                    http: http.clone(),
                    search: search_config.clone(),
                    max_results: limits.max_search_results,
                }),
                CharlotteTool::Fetch => Arc::new(FetchTool {
                    http: http.clone(),
                    policy: config.url_policy.clone(),
                }),
                CharlotteTool::AgenticCrawl => Arc::new(AgenticCrawlTool {
                    browser: Arc::clone(&browser),
                    policy: config.url_policy.clone(),
                    http: http.clone(),
                    runtime: runtime.clone(),
                    max_pages: limits.max_crawl_pages,
                    max_steps: limits.max_crawl_steps,
                    timeout: limits.crawl_timeout,
                    respect_robots: limits.respect_robots,
                }),
            };
            tools.push(RegisteredCharlotteTool {
                tool: wrap_browser_tool(tool, Arc::clone(&guard_state)),
                retry_policy: charlotte_browser_tool_policy(),
            });
        }
        Ok(Self { browser, tools })
    }

    /// Return registrations in the caller's selected order.
    #[must_use]
    pub fn tools(&self) -> Vec<RegisteredCharlotteTool> {
        self.tools.clone()
    }

    /// Close this runtime's isolated browser context.
    pub async fn close(&self) -> Result<(), crate::CharlotteError> {
        self.browser.close().await
    }
}

pub(crate) fn web_search_tool_spec() -> ToolSpec {
    search::web_search_spec(8)
}

/// Tools for the research graph read node: `fetch`, `scrape_many`, and `agentic_crawl`.
#[must_use]
pub fn research_read_tools(
    handle: &BrowserHandle,
    config: &BrowserConfig,
    http: &HttpClient,
) -> Vec<Arc<dyn Tool>> {
    let browser = Arc::new(handle.clone());
    let guard_state = new_guard_state();
    let limits = CharlotteToolLimits::default();
    let tools: Vec<Arc<dyn Tool>> = vec![
        Arc::new(FetchTool {
            http: http.clone(),
            policy: config.url_policy.clone(),
        }),
        Arc::new(ScrapeManyTool {
            pool: Arc::new(LazyBrowserPool::new(config.clone(), None)),
            guard_state: Arc::clone(&guard_state),
        }),
        Arc::new(AgenticCrawlTool {
            browser,
            policy: config.url_policy.clone(),
            http: http.clone(),
            runtime: None,
            max_pages: limits.max_crawl_pages,
            max_steps: limits.max_crawl_steps,
            timeout: limits.crawl_timeout,
            respect_robots: limits.respect_robots,
        }),
    ];
    tools
        .into_iter()
        .map(|tool| wrap_browser_tool(tool, Arc::clone(&guard_state)))
        .collect()
}

/// Register all Charlotte browser tools on `registry`.
///
/// Returns the `scrape_many` browser pool. The pool starts on the first scrape.
/// The default size is one browser. Callers must call [`LazyBrowserPool::close`]
/// once they are done with the registry. Session tools keep `handle`.
pub async fn register_charlotte_tools(
    registry: &ToolRegistry,
    handle: &BrowserHandle,
    config: &BrowserConfig,
    search_config: &SearchConfig,
    http: &HttpClient,
    llm: Option<ToolLlmContext>,
    profile: CharlotteToolProfile,
) -> Result<Arc<LazyBrowserPool>, ToolInvokeError> {
    let h = Arc::new(handle.clone());
    let guard_state = new_guard_state();
    let pool = Arc::new(LazyBrowserPool::new(config.clone(), None));
    let llm = llm.map(Arc::new);
    register_browser_tool(
        registry,
        Arc::new(WebSearchTool {
            browser: Arc::clone(&h),
            http: http.clone(),
            search: search_config.clone(),
            max_results: 20,
        }),
        Arc::clone(&guard_state),
    )
    .await?;
    if profile == CharlotteToolProfile::Full {
        register_full_charlotte_tools(registry, &h, &guard_state, llm.clone(), config, http)
            .await?;
    }
    register_browser_tool(
        registry,
        Arc::new(ScrapeManyTool {
            pool: Arc::clone(&pool),
            guard_state: Arc::clone(&guard_state),
        }),
        Arc::clone(&guard_state),
    )
    .await?;
    Ok(pool)
}

pub(super) async fn register_full_charlotte_tools(
    registry: &ToolRegistry,
    h: &Arc<BrowserHandle>,
    guard_state: &SharedGuardState,
    llm: Option<Arc<ToolLlmContext>>,
    config: &BrowserConfig,
    http: &HttpClient,
) -> Result<(), ToolInvokeError> {
    register_browser_tool(
        registry,
        Arc::new(FetchTool {
            http: http.clone(),
            policy: config.url_policy.clone(),
        }),
        Arc::clone(guard_state),
    )
    .await?;
    register_browser_tool(
        registry,
        Arc::new(PageContentTool(Arc::clone(h))),
        Arc::clone(guard_state),
    )
    .await?;
    register_browser_tool(
        registry,
        Arc::new(PageMarkdownTool(Arc::clone(h))),
        Arc::clone(guard_state),
    )
    .await?;
    register_browser_tool(
        registry,
        Arc::new(ListLinksTool(Arc::clone(h))),
        Arc::clone(guard_state),
    )
    .await?;
    register_browser_tool(
        registry,
        Arc::new(WaitForTool(Arc::clone(h))),
        Arc::clone(guard_state),
    )
    .await?;
    register_browser_tool(
        registry,
        Arc::new(ScreenshotTool(Arc::clone(h))),
        Arc::clone(guard_state),
    )
    .await?;
    register_browser_tool(
        registry,
        Arc::new(ListTabsTool(Arc::clone(h))),
        Arc::clone(guard_state),
    )
    .await?;
    register_browser_tool(
        registry,
        Arc::new(MapTool(Arc::clone(h))),
        Arc::clone(guard_state),
    )
    .await?;
    register_browser_tool(
        registry,
        Arc::new(NetworkRequestsTool(Arc::clone(h))),
        Arc::clone(guard_state),
    )
    .await?;
    register_browser_tool(
        registry,
        Arc::new(ConsoleMessagesTool(Arc::clone(h))),
        Arc::clone(guard_state),
    )
    .await?;
    register_browser_tool(
        registry,
        Arc::new(ExtractTool {
            browser: Arc::clone(h),
            llm: llm.clone(),
        }),
        Arc::clone(guard_state),
    )
    .await?;
    register_browser_tool(
        registry,
        Arc::new(SummarizeTool {
            browser: Arc::clone(h),
            llm: llm.clone(),
        }),
        Arc::clone(guard_state),
    )
    .await?;
    #[cfg(feature = "documents")]
    register_browser_tool(
        registry,
        Arc::new(ParseDocumentTool {
            browser: Arc::clone(h),
            policy: config.url_policy.clone(),
        }),
        Arc::clone(guard_state),
    )
    .await?;
    register_browser_tool(
        registry,
        Arc::new(SiteCrawlChunksTool(Arc::clone(h))),
        Arc::clone(guard_state),
    )
    .await?;
    register_browser_tool(
        registry,
        Arc::new(AgenticCrawlTool {
            browser: Arc::clone(h),
            policy: config.url_policy.clone(),
            http: http.clone(),
            runtime: llm.map(|context| {
                Arc::new(StaticToolRuntimeContext(context.as_ref().clone()))
                    as Arc<dyn ToolRuntimeContext>
            }),
            max_pages: 50,
            max_steps: 200,
            timeout: std::time::Duration::from_secs(300),
            respect_robots: true,
        }),
        Arc::clone(guard_state),
    )
    .await?;
    Ok(())
}
