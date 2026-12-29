use super::href::{push_path, target_href_set};
use super::*;

pub(super) fn remember_new_document(
    path: &mut Vec<PathHop>,
    visit_counts: &mut HashMap<String, u32>,
    seen_hrefs: &mut HashSet<String>,
    new_targets_since_scroll: &mut u32,
    link_inventories: &HashMap<String, Vec<RawTarget>>,
    next: &ObservePage,
) {
    push_path(path, canonical_page_url(&next.url), next.title.clone());
    enter_document(
        visit_counts,
        seen_hrefs,
        new_targets_since_scroll,
        link_inventories,
        next,
    );
}

/// `back` unwinds the trail: drop the page we left, then land on the one before it.
/// A redirect can land elsewhere, so push whatever the browser actually reached.
pub(super) fn walk_back_path(path: &mut Vec<PathHop>, next: &ObservePage) {
    let next_key = canonical_page_url(&next.url);
    path.pop();
    if path.last().map(|hop| hop.url.as_str()) != Some(next_key.as_str()) {
        push_path(path, next_key, next.title.clone());
    }
}

/// Reset the per-document counters after the crawl reaches a new document.
pub(super) fn enter_document(
    visit_counts: &mut HashMap<String, u32>,
    seen_hrefs: &mut HashSet<String>,
    new_targets_since_scroll: &mut u32,
    link_inventories: &HashMap<String, Vec<RawTarget>>,
    next: &ObservePage,
) {
    let next_key = canonical_page_url(&next.url);
    *visit_counts.entry(next_key.clone()).or_insert(0) += 1;
    *seen_hrefs = target_href_set(&next.targets);
    if let Some(inv) = link_inventories.get(&next_key) {
        seen_hrefs.extend(target_href_set(inv));
    }
    *new_targets_since_scroll = 0;
}

pub(super) fn already_kept(kept: &[Value], url: &str) -> bool {
    let key = canonical_page_url(url);
    kept.iter().any(|row| {
        row.get("url")
            .and_then(Value::as_str)
            .is_some_and(|u| canonical_page_url(u) == key)
    })
}

pub(super) fn kept_page_row(page: &ObservePage) -> Value {
    json!({
        "url": page.url,
        "title": page.title,
        "excerpt": clip_chars(&page.markdown, PAGE_RESULT_CLIP),
    })
}

pub(super) fn ensure_known_target(targets: &[RawTarget], id: &str) -> Result<(), CharlotteError> {
    if targets.iter().any(|t| t.id == id) {
        Ok(())
    } else {
        Err(CharlotteError::msg(format!(
            "rejected unknown target id: {id}"
        )))
    }
}

pub(super) fn target_href<'a>(targets: &'a [RawTarget], id: &str) -> Option<&'a str> {
    targets
        .iter()
        .find(|t| t.id == id)
        .and_then(|t| t.href.as_deref())
}

pub(super) fn credential_origin_allows(config: &AgenticCrawlConfig, url: &str) -> bool {
    let Some(origins) = config.credential_origins.as_ref() else {
        return true;
    };
    !url.trim().is_empty()
        && origins
            .iter()
            .any(|origin| targets::same_origin(origin, url))
}

pub(super) fn redact_credential_values(config: &AgenticCrawlConfig, page: &mut ObservePage) {
    if config.credential_origins.is_none() {
        return;
    }
    let values = config
        .inputs
        .iter()
        .map(CrawlInput::value)
        .filter(|value| value.chars().count() >= 4)
        .collect::<Vec<_>>();
    redact_string(&mut page.url, &values);
    redact_string(&mut page.title, &values);
    redact_string(&mut page.markdown, &values);
    for target in &mut page.targets {
        redact_string(&mut target.label, &values);
        redact_string(&mut target.section, &values);
        if let Some(href) = target.href.as_mut() {
            redact_string(href, &values);
        }
    }
}

pub(super) fn redact_string(value: &mut String, secrets: &[&str]) {
    for secret in secrets {
        if value.contains(secret) {
            *value = value.replace(secret, "[REDACTED]");
        }
    }
}

pub(super) fn credential_origin_left_result() -> Value {
    json!({
        "ok": true,
        "pages": [],
        "trace": [],
        "stopped_reason": "credential_origin_left",
        "via_system_one": { "steps": 0, "heuristic_steps": 0, "extracts": 0 },
        "pages_kept": 0,
        "visited_count": 0,
    })
}

pub(super) async fn check_nav(
    policy: &UrlPolicy,
    robots: &Option<RobotsFetcher>,
    config: &AgenticCrawlConfig,
    page_url: &str,
    url: &str,
) -> Result<(), CharlotteError> {
    policy.check_resolved(url).await?;
    if !credential_origin_allows(config, url) {
        return Err(CharlotteError::msg("navigation left credential origins"));
    }
    if config.same_origin_only && !targets::same_origin(page_url, url) {
        return Err(CharlotteError::msg("navigation left page origin"));
    }
    if let Some(r) = robots
        && !r.is_allowed(url).await?
    {
        return Err(CharlotteError::msg("url blocked by robots.txt"));
    }
    Ok(())
}

pub(super) async fn remember_page(
    kept_pages: &mut Vec<Value>,
    pages_kept: &mut usize,
    extracts: &mut u32,
    page: &ObservePage,
    llm: Option<&AgenticLlm>,
    config: &AgenticCrawlConfig,
    need_extract: bool,
) {
    if already_kept(kept_pages, &page.url) {
        return;
    }
    let mut row = kept_page_row(page);
    if need_extract && let Some(llm) = llm {
        match extract_or_summarize(
            llm,
            &page.markdown,
            &config.goal,
            config.extract_schema.as_ref(),
        )
        .await
        {
            Ok(extracted) => {
                row["extract"] = extracted;
                *extracts += 1;
            }
            Err(err) => {
                row["extract_error"] = json!(err.to_string());
            }
        }
    }
    kept_pages.push(row);
    *pages_kept += 1;
}

pub(super) async fn extract_or_summarize(
    llm: &AgenticLlm,
    markdown: &str,
    goal: &str,
    schema: Option<&Value>,
) -> Result<Value, CharlotteError> {
    if schema.is_some() {
        extract_structured_json(
            &llm.http,
            &llm.hooks,
            &llm.guardrails,
            &llm.options,
            ExtractRequest {
                markdown,
                focus: Some(goal),
                prompt: Some(goal),
                schema,
            },
        )
        .await
    } else {
        summarize_markdown(
            &llm.http,
            &llm.hooks,
            &llm.guardrails,
            &llm.options,
            markdown,
            Some(goal),
            4,
        )
        .await
    }
}

pub(super) fn typesafe_credentials(
    options: Option<&ChatOptions>,
    use_env: bool,
) -> Option<ProviderCredentials> {
    if let Some(opts) = options
        && let Some(creds) = opts.provider_credentials.as_deref()
        && creds.has_key(ProviderId::TypeSafe)
    {
        return Some(creds.clone());
    }
    if !use_env {
        return None;
    }
    let env = ProviderCredentials::from_env();
    env.has_key(ProviderId::TypeSafe).then_some(env)
}

/// Spawn the Browser Use sidecar and run [`agentic_crawl`].
///
/// Opt-in only (`CHARLOTTE_AGENTIC_CRAWL_SIDECAR=1`). Default path is
/// [`agentic_crawl_with_handle`].
pub async fn agentic_crawl_with_sidecar(
    config: &AgenticCrawlConfig,
    http: &HttpClient,
    llm: Option<&AgenticLlm>,
) -> Result<Value, CharlotteError> {
    if config.credential_origins.is_some() {
        return Err(CharlotteError::msg(
            "credential input is unsupported by the sidecar page actor",
        ));
    }
    let mut sidecar = UvSidecar::spawn()?;
    let result = agentic_crawl(&mut sidecar, config, http, llm).await;
    let _ = sidecar.stop().await;
    result
}

/// True when the uv / Browser Use sidecar should run instead of [`HandlePageActor`].
#[must_use]
pub fn agentic_crawl_sidecar_enabled() -> bool {
    match std::env::var("CHARLOTTE_AGENTIC_CRAWL_SIDECAR") {
        Ok(v) => matches!(v.trim(), "1" | "true" | "TRUE" | "yes" | "YES"),
        Err(_) => false,
    }
}
