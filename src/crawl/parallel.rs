use super::*;

/// Runs [`deep_crawl`] with [`CrawlRunConfig::include_page_markdown`] set to `true`, then applies `chunker` to each page’s Markdown.
///
/// `output_limits`: pass [`SiteCrawlOutputLimits::default()`] for no cap; use [`SiteCrawlOutputLimits::agent_tool_default()`]
/// for bounded tool-sized payloads.
///
/// Returns `{ stopped_reason, visited_count, pages_in_result, chunks, output }` where `output` describes truncation.
pub async fn site_crawl_with_chunks(
    handle: &BrowserHandle,
    seed_url: &str,
    mut run: CrawlRunConfig,
    hooks: &CrawlHooks,
    chunker: &crate::ingest::chunk::ChunkerConfig,
    output_limits: &SiteCrawlOutputLimits,
) -> Result<Value, CharlotteError> {
    run.include_page_markdown = true;
    let crawl_json = deep_crawl(handle, seed_url, &run, hooks).await?;
    let pages = crawl_json
        .get("pages")
        .and_then(|p| p.as_array())
        .ok_or_else(|| CharlotteError::msg("deep_crawl: missing pages array"))?;

    let mut chunks_out = Vec::new();
    let mut id = 0usize;
    for p in pages {
        let url = p.get("url").and_then(|u| u.as_str()).unwrap_or("");
        let md = p.get("markdown").and_then(|m| m.as_str()).unwrap_or("");
        if md.trim().is_empty() {
            continue;
        }
        for d in chunker.chunk(md) {
            if d.text.trim().is_empty() {
                continue;
            }
            chunks_out.push(json!({
                "id": id,
                "source_url": url,
                "text": d.text,
            }));
            id += 1;
        }
    }

    let (chunks_limited, output_stats) = apply_site_crawl_output_limits(chunks_out, output_limits);

    Ok(json!({
        "stopped_reason": crawl_json.get("stopped_reason"),
        "visited_count": crawl_json.get("visited_count"),
        "pages_in_result": pages.len(),
        "chunks": chunks_limited,
        "output": output_stats,
    }))
}

/// Same as [`deep_crawl`], but uses one browser per pool entry and processes the frontier concurrently.
///
/// Page order in `"pages"` is **not** strictly breadth-first; use [`deep_crawl`] when you need strict BFS ordering.
/// Requires a non-empty [`BrowserPool`].
pub async fn deep_crawl_parallel(
    pool: &BrowserPool,
    seed_url: &str,
    run: &CrawlRunConfig,
    hooks: &CrawlHooks,
) -> Result<Value, CharlotteError> {
    if pool.is_empty() {
        return Err(CharlotteError::msg("BrowserPool is empty"));
    }
    pool.handles()[0].enforce_url_policy(seed_url).await?;
    let robots = if run.respect_robots {
        Some(Arc::new(RobotsFetcher::new()?))
    } else {
        None
    };
    let robots_workers = robots.clone();
    let seed_norm = normalize_crawl_url_ex(seed_url, run.strip_url_fragments)?;
    let frontier = Arc::new(Mutex::new(VecDeque::from([(seed_norm, 0)])));
    let visited = Arc::new(Mutex::new(HashSet::new()));
    let results = Arc::new(Mutex::new(Vec::<Value>::new()));
    let stop = Arc::new(AtomicBool::new(false));
    let in_flight = Arc::new(AtomicUsize::new(0));
    let work = Arc::new(Notify::new());

    let shared = Arc::new(ParallelCrawlShared {
        run: Arc::new(run.clone()),
        hooks: Arc::new(hooks.clone()),
        frontier: Arc::clone(&frontier),
        visited: Arc::clone(&visited),
        results: Arc::clone(&results),
        stop: Arc::clone(&stop),
        in_flight: Arc::clone(&in_flight),
        work: Arc::clone(&work),
        robots: robots_workers,
    });

    let n_workers = pool.handles().len();
    let mut join_set = JoinSet::new();

    for wid in 0..n_workers {
        let handle = pool.handles()[wid].clone();
        let shared_w = Arc::clone(&shared);

        join_set.spawn(async move { parallel_worker_loop(handle, shared_w).await });
    }

    while let Some(joined) = join_set.join_next().await {
        joined.map_err(|e| CharlotteError::msg(format!("crawl worker panicked: {e}")))??;
    }

    let pages = results.lock().await.clone();
    let visited_n = visited.lock().await.len();
    let stopped_reason = if pages.len() >= run.max_pages {
        "max_pages"
    } else {
        "complete"
    };

    Ok(json!({
        "pages": pages,
        "stopped_reason": stopped_reason,
        "visited_count": visited_n,
        "parallel_workers": n_workers,
    }))
}

pub(super) struct ParallelCrawlShared {
    pub(super) run: Arc<CrawlRunConfig>,
    pub(super) hooks: Arc<CrawlHooks>,
    pub(super) frontier: Arc<Mutex<VecDeque<(String, usize)>>>,
    pub(super) visited: Arc<Mutex<HashSet<String>>>,
    pub(super) results: Arc<Mutex<Vec<Value>>>,
    pub(super) stop: Arc<AtomicBool>,
    pub(super) in_flight: Arc<AtomicUsize>,
    pub(super) work: Arc<Notify>,
    pub(super) robots: Option<Arc<RobotsFetcher>>,
}

pub(super) async fn parallel_worker_loop(
    handle: BrowserHandle,
    shared: Arc<ParallelCrawlShared>,
) -> Result<(), CharlotteError> {
    let run = &shared.run;
    let hooks = &shared.hooks;
    let frontier = &shared.frontier;
    let visited = &shared.visited;
    let results = &shared.results;
    let stop = &shared.stop;
    let in_flight = &shared.in_flight;
    let work = &shared.work;
    let robots = &shared.robots;
    loop {
        if stop.load(Ordering::Acquire) {
            break;
        }

        let job = {
            let mut q = frontier.lock().await;
            q.pop_front()
        };

        if job.is_none() {
            let queue_empty = {
                let q = frontier.lock().await;
                q.is_empty()
            };
            let infl = in_flight.load(Ordering::Acquire);
            if queue_empty && infl == 0 {
                stop.store(true, Ordering::Release);
                work.notify_waiters();
                break;
            }
            tokio::select! {
                _ = work.notified() => {}
                _ = sleep(Duration::from_millis(500)) => {}
            }
            continue;
        }

        let (url, depth) = job.unwrap();

        // Reserve work immediately so other workers do not treat the queue as globally idle.
        in_flight.fetch_add(1, Ordering::SeqCst);

        {
            let r = results.lock().await;
            if r.len() >= run.max_pages {
                in_flight.fetch_sub(1, Ordering::SeqCst);
                stop.store(true, Ordering::Release);
                work.notify_waiters();
                break;
            }
        }

        {
            let mut v = visited.lock().await;
            if !v.insert(url.clone()) {
                in_flight.fetch_sub(1, Ordering::SeqCst);
                work.notify_waiters();
                continue;
            }
        }

        let page_res =
            crawl_url_once(&handle, run, hooks, url.clone(), depth, robots.as_ref()).await;

        in_flight.fetch_sub(1, Ordering::SeqCst);
        work.notify_waiters();

        let (page, outlink_norms) = match page_res {
            Ok(p) => p,
            Err(e) => {
                stop.store(true, Ordering::Release);
                return Err(e);
            }
        };

        let mut r = results.lock().await;
        if r.len() >= run.max_pages {
            stop.store(true, Ordering::Release);
            break;
        }
        r.push(page);

        if depth < run.max_depth {
            let mut q = frontier.lock().await;
            for u in &outlink_norms {
                q.push_back((u.clone(), depth + 1));
            }
        }

        if !run.delay_between_pages.is_zero() {
            sleep(run.delay_between_pages).await;
        }

        work.notify_waiters();
    }

    Ok(())
}

/// Fetch one URL: navigation, optional cache, hooks, and a page JSON value (same shape as [`deep_crawl`]).
#[instrument(skip(handle, run, hooks, robots), fields(url = %url, depth))]
pub(super) async fn crawl_url_once(
    handle: &BrowserHandle,
    run: &CrawlRunConfig,
    hooks: &CrawlHooks,
    url: String,
    depth: usize,
    robots: Option<&Arc<RobotsFetcher>>,
) -> Result<(Value, Vec<String>), CharlotteError> {
    handle.enforce_url_policy(&url).await?;
    if let Some(r) = robots
        && !r.is_allowed(&url).await?
    {
        let page = json!({
            "url": url,
            "depth": depth,
            "skipped": "robots_txt",
            "nav": Value::Null,
            "links": json!({ "links": [] }),
            "from_cache": false,
            "markdown": Value::Null,
        });
        return Ok((page, Vec::new()));
    }

    let use_cache = run.page_cache.is_some() && run.cache_ttl.is_some();

    let mut cached_blob = match (&run.page_cache, run.cache_ttl) {
        (Some(cache), Some(ttl)) => cache.get_if_fresh(&url, ttl).await,
        _ => None,
    };

    if run.include_page_markdown {
        cached_blob = cached_blob.filter(|b| b.get("markdown").is_some());
    }

    let from_cache = cached_blob.is_some();

    if !from_cache && let Some(ref h) = hooks.before_navigate {
        h(&url, depth);
    }

    let (nav, links_val, outlink_norms, markdown_json) = if let Some(blob) = cached_blob {
        let nav = blob
            .get("nav")
            .cloned()
            .unwrap_or_else(|| json!({ "url": url.clone() }));
        let links_val = blob
            .get("links")
            .cloned()
            .unwrap_or_else(|| json!({ "links": [] }));
        let norms = blob
            .get("outlinks_normalized")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|x| x.as_str().map(String::from))
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        let markdown_json = blob.get("markdown").cloned().unwrap_or(Value::Null);
        (nav, links_val, norms, markdown_json)
    } else {
        let nav = handle
            .navigate_with_options(&url, run.navigate.clone())
            .await?;
        if !run.after_navigation_delay.is_zero() {
            sleep(run.after_navigation_delay).await;
        }
        let final_url = nav
            .get("url")
            .and_then(|v| v.as_str())
            .unwrap_or(&url)
            .to_string();
        let links_val = handle
            .list_links(None, run.link_limit_per_page, run.same_origin_only)
            .await?;
        let hrefs = extract_hrefs(&links_val);
        let mut normalized_out = Vec::new();
        for h in &hrefs {
            let resolved = resolve_href(&final_url, h);
            if let Ok(n) = normalize_crawl_url_ex(&resolved, run.strip_url_fragments) {
                normalized_out.push(n);
            }
        }

        let markdown_json = if run.include_page_markdown {
            let raw_html = handle.page_html().await?;
            let result = document_html_to_markdown(
                &raw_html,
                None,
                run.max_html_bytes,
                run.max_markdown_chars,
            )?;
            json!(result.markdown)
        } else {
            Value::Null
        };

        if use_cache {
            let cache = run.page_cache.as_ref().unwrap();
            let blob = json!({
                "nav": nav.clone(),
                "links": links_val.clone(),
                "outlinks_normalized": normalized_out.clone(),
                "markdown": markdown_json.clone(),
            });
            cache.insert(url.clone(), blob).await;
        }

        (nav, links_val, normalized_out, markdown_json)
    };

    if let Some(ref h) = hooks.after_page {
        h(&url, depth, &nav);
    }

    let page = json!({
        "url": url,
        "depth": depth,
        "nav": nav,
        "links": links_val,
        "from_cache": from_cache,
        "markdown": markdown_json,
    });

    Ok((page, outlink_norms))
}

pub(super) fn extract_hrefs(links_val: &Value) -> Vec<String> {
    let Some(arr) = links_val.get("links").and_then(|v| v.as_array()) else {
        return Vec::new();
    };
    arr.iter()
        .filter_map(|o| o.get("href").and_then(|v| v.as_str()).map(String::from))
        .collect()
}

pub(super) fn enqueue_from_hrefs(
    queue: &mut VecDeque<(String, usize)>,
    visited: &HashSet<String>,
    normalized_hrefs: &[String],
    next_depth: usize,
) {
    for u in normalized_hrefs {
        if visited.contains(u) {
            continue;
        }
        queue.push_back((u.clone(), next_depth));
    }
}
