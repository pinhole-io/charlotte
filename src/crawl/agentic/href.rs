use super::remember_credential::{check_nav, ensure_known_target, target_href};
use super::*;

pub(super) fn target_href_set(targets: &[RawTarget]) -> HashSet<String> {
    targets
        .iter()
        .filter_map(|t| t.href.as_deref().map(canonical_page_url))
        .collect()
}

pub(super) fn count_new_hrefs(seen: &mut HashSet<String>, targets: &[RawTarget]) -> u32 {
    let mut added = 0u32;
    for t in targets {
        if let Some(href) = t.href.as_deref()
            && seen.insert(canonical_page_url(href))
        {
            added += 1;
        }
    }
    added
}

pub(super) fn action_state_key(
    page: &ObservePage,
    decision: &system_one::StepDecision,
) -> ActionStateKey {
    let mut hasher = DefaultHasher::new();
    canonical_page_url(&page.url).hash(&mut hasher);
    page.title.hash(&mut hasher);
    page.markdown.hash(&mut hasher);
    page.scroll_y.hash(&mut hasher);
    page.viewport_h.hash(&mut hasher);
    page.scroll_height.hash(&mut hasher);
    page.at_page_top().hash(&mut hasher);
    page.at_page_bottom().hash(&mut hasher);
    for target in &page.targets {
        target.id.hash(&mut hasher);
        target.kind.hash(&mut hasher);
        target.label.hash(&mut hasher);
        target.href.hash(&mut hasher);
        target.region.hash(&mut hasher);
        target.section.hash(&mut hasher);
        target.in_viewport.hash(&mut hasher);
    }
    ActionStateKey {
        page_fingerprint: hasher.finish(),
        act: decision.act.as_str(),
        target_id: decision.target_id.clone(),
        input_name: decision.input_name.clone(),
    }
}

pub(super) fn push_path(path: &mut Vec<PathHop>, url: String, title: String) {
    path.push(PathHop { url, title });
    if path.len() > PATH_KEEP {
        let drain = path.len() - PATH_KEEP;
        path.drain(..drain);
    }
}

pub(super) async fn dispatch_act(
    actor: &mut dyn PageActor,
    decision: &system_one::StepDecision,
    config: &AgenticCrawlConfig,
    targets: &[RawTarget],
    robots: &Option<RobotsFetcher>,
    page_url: &str,
    back_target: Option<&str>,
) -> Result<Option<ObservePage>, CharlotteError> {
    match decision.act {
        CrawlAct::Stop => Ok(None),
        CrawlAct::Click => {
            let id = decision
                .target_id
                .as_deref()
                .ok_or_else(|| CharlotteError::msg("click missing target"))?;
            ensure_known_target(targets, id)?;
            if let Some(href) = target_href(targets, id) {
                check_nav(&config.url_policy, robots, config, page_url, href).await?;
            }
            actor.click(id).await.map(Some)
        }
        CrawlAct::Follow => {
            let id = decision
                .target_id
                .as_deref()
                .ok_or_else(|| CharlotteError::msg("follow missing target"))?;
            ensure_known_target(targets, id)?;
            let href = target_href(targets, id)
                .ok_or_else(|| CharlotteError::msg("follow target has no href"))?;
            check_nav(&config.url_policy, robots, config, page_url, href).await?;
            actor.follow(id, Some(href)).await.map(Some)
        }
        CrawlAct::Back => {
            let url = back_target
                .ok_or_else(|| CharlotteError::msg("back has no previous page in the trail"))?;
            check_nav(&config.url_policy, robots, config, page_url, url).await?;
            actor.navigate(url).await.map(Some)
        }
        CrawlAct::GetLinks => actor.get_links().await.map(Some),
        CrawlAct::ScrollDown => actor.scroll(SCROLL_DELTA).await.map(Some),
        CrawlAct::ScrollUp => actor.scroll(-SCROLL_DELTA).await.map(Some),
        CrawlAct::Type => {
            let id = decision
                .target_id
                .as_deref()
                .ok_or_else(|| CharlotteError::msg("type missing target"))?;
            ensure_known_target(targets, id)?;
            let target = targets
                .iter()
                .find(|target| target.id == id)
                .ok_or_else(|| CharlotteError::msg("type target disappeared"))?;
            if target.kind != "input" {
                return Err(CharlotteError::msg("type target is not an input"));
            }
            let text = config
                .input_value(decision.input_name.as_deref())
                .ok_or_else(|| CharlotteError::msg("type has no value to enter"))?;
            if let Some(origins) = config.credential_origins.as_ref() {
                actor.type_secret(id, text, origins).await.map(Some)
            } else {
                actor.type_text(id, text).await.map(Some)
            }
        }
    }
}
