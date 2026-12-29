use super::*;

pub(super) fn extract_choice() -> Choice {
    Choice::new(
        "Does this page body contain prose the goal needs? \
         A cookie banner, site chrome, or a table of contents does not count. \
         Answer yes to copy the body into the result. Do that when you will stop on this page. \
         Answer no when the body is only navigation or a form.",
    )
    .option(
        "yes",
        "Extract the body. The result needs this page's prose.",
    )
    .option("no", "Skip extraction. The body is not the answer.")
}

pub(super) fn parse_done(raw: &str) -> Result<bool, String> {
    match raw {
        "yes" => Ok(true),
        "no" => Ok(false),
        other => Err(format!("system_one done not offered: {other}")),
    }
}

/// System One types values it never sees, so the guide names the fields, not the text.
pub(super) fn type_note(ctx: &StepCtx<'_>) -> String {
    if ctx.input_names.is_empty() {
        return String::new();
    }
    format!(
        "\nValues available to type, by name: {}. You choose the field and the name; \
         the text itself is hidden from you.",
        ctx.input_names.join(", ")
    )
}

pub(super) fn confident_choice(response: &SystemOneResponse, id: &str) -> Result<String, String> {
    response
        .answer(id)
        .and_then(|answer| {
            choice_if_confident(answer, SYSTEM_ONE_MIN_CONFIDENCE).or_else(|| answer.choice())
        })
        .map(str::to_string)
        .ok_or_else(|| format!("system_one {id} missing"))
}

/// Teach the browser, not a rule list. System One sees this on every act question.
pub(super) fn act_instructions(ctx: &StepCtx<'_>) -> String {
    let mut guide = String::from(
        "You drive a real web browser to finish the goal. Pick the next action.\n\
         Actions:\n\
         - get_links reads every link on this page, on-screen and off-screen. Use it once per page.\n\
         - follow opens one collected link. Lists that do not fit one request are split: first pick a slice by its sample names, then pick an item in that slice.\n\
         - back returns to the previous page in `path` when this page is a dead end.\n\
         - click operates a control: sort, filter, tab, or submit. Long control lists use the same slices.\n\
         - type fills a field with a provided named value. Long name lists use the same slices.\n\
         - scroll_down and scroll_up reveal more controls. Links never need scrolling.\n\
         - stop ends the crawl.\n\
         Workflows:\n\
         - Link walk: follow a body link toward the topic. The main page grid is in content sections. Help, about, safety, and best-of links in the left rail are nav. Do not wander into help, talk, template, or file pages unless the goal names them.\n\
         - Search: type the query, click search or the search control, then read the results page.\n\
         - Result list (classifieds, search hits, tables): before you follow an item, look at the sort and filter controls in the excerpt and observed targets. \
         If Newest, Recent, or Date descending matches the goal, keep it. If the list is oldest-first or an irrelevant sort (random, distance, price) and the goal wants a current or typical item, click the sort control first. \
         After sort is right, follow an item from the top of the list (low list number, in view). Do not skip to a match buried at the bottom.\n\
         - Form: click or type the named field, then submit. One pass per field.\n\
         Evidence: `path` is the trail from the seed, oldest first. `tried_here` is what you already opened from this page.",
    );
    if ctx.visits_here > 1 {
        guide.push_str(&format!(
            "\nYou have been on this page {} times, and the links you opened from here did not reach the goal. \
             Go back, or open a link you have not tried.",
            ctx.visits_here
        ));
    }
    if repeats_in_path(ctx.path) {
        guide.push_str(
            "\nThe pages in `path` repeat, so you are circling. Break the circle: go back, or open a link you have not tried.",
        );
    }
    guide.push_str(&type_note(ctx));
    guide
}

/// True when any URL appears more than once in the walked path.
pub(super) fn repeats_in_path(path: &[PathHop]) -> bool {
    let mut seen = std::collections::HashSet::new();
    path.iter().any(|hop| !seen.insert(hop.url.as_str()))
}

pub(super) fn tried_count(href: Option<&str>, tried: &[TriedHop]) -> usize {
    let Some(href) = href else {
        return 0;
    };
    let key = canonical_page_url(href);
    tried.iter().filter(|hop| hop.href == key).count()
}

pub(super) fn tried_landing(href: Option<&str>, tried: &[TriedHop]) -> Option<String> {
    let href = href?;
    let key = canonical_page_url(href);
    tried
        .iter()
        .rev()
        .find(|hop| hop.href == key)
        .map(|hop| hop.landed_title.clone())
}

pub(super) fn rank_option_key(rank: usize) -> String {
    format!("t{:03}", rank + 1)
}

pub(super) fn parse_rank_key(raw: &str) -> Option<usize> {
    let rest = raw.strip_prefix('t')?;
    if rest.len() != 3 || !rest.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let n: usize = rest.parse().ok()?;
    if n == 0 {
        return None;
    }
    Some(n - 1)
}

pub(super) fn section_key_for(target_id: &str, sections: &[LinkSection]) -> Option<String> {
    sections
        .iter()
        .find(|s| s.links.iter().any(|t| t.id == target_id))
        .map(|s| s.key.clone())
}

pub(super) fn resolve_ranked_target(
    act: CrawlAct,
    raw: Option<&str>,
    targets: &[RawTarget],
) -> Result<Option<String>, String> {
    let named = raw.filter(|id| *id != "none").map(str::trim);
    if let Some(id) = named {
        if let Some(idx) = parse_rank_key(id)
            && let Some(t) = targets.get(idx)
        {
            if act == CrawlAct::Follow && t.href.is_none() {
                return fallback_target(act, targets);
            }
            return Ok(Some(t.id.clone()));
        }
        if targets.iter().any(|t| t.id == id) {
            if act == CrawlAct::Follow
                && targets
                    .iter()
                    .find(|t| t.id == id)
                    .and_then(|t| t.href.as_ref())
                    .is_none()
            {
                return fallback_target(act, targets);
            }
            return Ok(Some(id.to_string()));
        }
    }
    if matches!(act, CrawlAct::Click | CrawlAct::Type | CrawlAct::Follow) {
        return fallback_target(act, targets);
    }
    Ok(None)
}

pub(super) fn fallback_target(
    act: CrawlAct,
    targets: &[RawTarget],
) -> Result<Option<String>, String> {
    let picked = match act {
        CrawlAct::Follow => targets
            .iter()
            .find(|t| t.kind == "link" && t.href.is_some()),
        CrawlAct::Click | CrawlAct::Type => targets.first(),
        _ => None,
    };
    match picked {
        Some(t) => Ok(Some(t.id.clone())),
        None => Err(format!(
            "system_one {act} needs a target, none available",
            act = act.as_str()
        )),
    }
}

pub(super) fn system_one_unavailable_stop() -> StepDecision {
    StepDecision {
        keep: false,
        act: CrawlAct::Stop,
        target_id: None,
        section_key: None,
        input_name: None,
        need_extract: false,
        via_system_one: false,
    }
}

/// Ask System One for the step. Stop when credentials are missing or System One does not answer.
pub async fn decide_step(
    http: &HttpClient,
    credentials: Option<&ProviderCredentials>,
    ctx: &StepCtx<'_>,
) -> Result<StepDecision, CharlotteError> {
    let Some(creds) = credentials else {
        return Ok(system_one_unavailable_stop());
    };
    for _ in 1..=SYSTEM_ONE_RETRIES {
        if let Ok(decision) = judge_step(http, creds, ctx).await {
            return Ok(decision);
        }
    }
    tracing::warn!(target: "charlotte::agentic_crawl", "System One unavailable");
    Ok(system_one_unavailable_stop())
}
