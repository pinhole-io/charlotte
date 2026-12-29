use super::batch::{
    batch_option_desc, batch_option_key, resolve_batch, resolve_index, resolve_name_batch,
};
use super::key::{
    act_instructions, fallback_target, rank_option_key, resolve_ranked_target, tried_landing,
};
use super::*;

pub(super) async fn ask_act(
    http: &HttpClient,
    credentials: &ProviderCredentials,
    ctx: &StepCtx<'_>,
    state: &Value,
) -> Result<CrawlAct, String> {
    let after_links = ctx.last_act == Some(CrawlAct::GetLinks);
    let mut act = Choice::new(act_instructions(ctx));
    let mut offered: Vec<&str> = Vec::new();
    let mut offer = |act: Choice, key: &'static str, help: &str| {
        offered.push(key);
        act.option(key, help)
    };
    if !ctx.follow_targets.is_empty() {
        act = offer(act, "follow", "Open one collected link on this page.");
    }
    act = offer(
        act,
        "stop",
        "End the crawl. This page already answers the goal.",
    );
    if ctx.path.len() > 1 {
        act = offer(
            act,
            "back",
            "Return to the previous page to try a different link.",
        );
    }
    if !ctx.observed_targets.is_empty() {
        act = offer(
            act,
            "click",
            "Operate a control: sort, filter, search button, or submit.",
        );
    }
    if !after_links && !ctx.has_link_inventory {
        act = offer(act, "get_links", "Read every link on this page.");
    }
    if ctx.can_type && !ctx.observed_targets.is_empty() {
        act = offer(
            act,
            "type",
            "Type one of the provided values into a field on this page.",
        );
    }
    // Scroll only serves the click path. `get_links` already returns off-screen
    // links, so scrolling cannot add a follow candidate once an inventory exists.
    if !ctx.has_link_inventory {
        if !ctx.page.at_page_bottom() {
            act = offer(
                act,
                "scroll_down",
                "Scroll down to see more controls on this page.",
            );
        }
        if !ctx.page.at_page_top() {
            act = offer(act, "scroll_up", "Scroll up to see earlier controls.");
        }
    }
    let raw = ask_choice(http, credentials, state, "act", act).await?;
    // System One output is untrusted. An act outside the menu has no valid dispatch.
    if !offered.contains(&raw.as_str()) {
        return Err(format!("system_one act not offered: {raw}"));
    }
    CrawlAct::parse(&raw).ok_or_else(|| format!("system_one act unknown: {raw}"))
}

pub(super) async fn ask_sliced_targets<'a>(
    http: &HttpClient,
    credentials: &ProviderCredentials,
    state: &Value,
    targets: &'a [RawTarget],
) -> Result<&'a [RawTarget], String> {
    if targets.is_empty() {
        return Err("system_one needs targets, none available".into());
    }
    let mut cur = targets;
    while cur.len() > SYSTEM_ONE_BATCH_CAP {
        let batches: Vec<&[RawTarget]> = cur.chunks(SYSTEM_ONE_BATCH_CAP).collect();
        cur = ask_target_batch(http, credentials, state, &batches).await?;
    }
    Ok(cur)
}

pub(super) async fn ask_target_batch<'a>(
    http: &HttpClient,
    credentials: &ProviderCredentials,
    state: &Value,
    batches: &[&'a [RawTarget]],
) -> Result<&'a [RawTarget], String> {
    if batches.is_empty() {
        return Err("system_one batch needs slices, none available".into());
    }
    let window = if batches.len() > SYSTEM_ONE_BATCH_CAP {
        ask_batch_window(http, credentials, state, batches).await?
    } else {
        batches
    };
    if window.len() == 1 {
        return Ok(window[0]);
    }
    ask_which_target_batch(http, credentials, state, window).await
}

pub(super) async fn ask_batch_window<'a, 'b>(
    http: &HttpClient,
    credentials: &ProviderCredentials,
    state: &Value,
    batches: &'b [&'a [RawTarget]],
) -> Result<&'b [&'a [RawTarget]], String> {
    let window_count = follow_batch_count(batches.len());
    let mut question = Choice::new(
        "There are many slices. Each option is a group of slices. \
         Read the sample names. Pick the group that contains the target you need.",
    );
    for index in 0..window_count {
        let start = index * SYSTEM_ONE_BATCH_CAP;
        let end = (start + SYSTEM_ONE_BATCH_CAP).min(batches.len());
        let window = &batches[start..end];
        let first = window
            .first()
            .and_then(|b| b.first())
            .map(|t| t.label.as_str());
        let last = window
            .last()
            .and_then(|b| b.last())
            .map(|t| t.label.as_str());
        let span = match (first, last) {
            (Some(a), Some(b)) => format!(" · {a} … {b}"),
            _ => String::new(),
        };
        question = question.option(
            batch_option_key(index),
            clip_chars(
                &format!(
                    "group {}/{} · {} slices{span}",
                    index + 1,
                    window_count,
                    window.len()
                ),
                200,
            ),
        );
    }
    let raw = ask_choice(http, credentials, state, "batch_group", question).await?;
    let index =
        resolve_index(&raw).ok_or_else(|| format!("system_one batch group unknown: {raw}"))?;
    let start = index.saturating_mul(SYSTEM_ONE_BATCH_CAP);
    if start >= batches.len() {
        return Err(format!("system_one batch group unknown: {raw}"));
    }
    let end = (start + SYSTEM_ONE_BATCH_CAP).min(batches.len());
    Ok(&batches[start..end])
}

pub(super) async fn ask_which_target_batch<'a>(
    http: &HttpClient,
    credentials: &ProviderCredentials,
    state: &Value,
    batches: &[&'a [RawTarget]],
) -> Result<&'a [RawTarget], String> {
    let mut question = Choice::new(
        "This list does not fit one request. Each option is one slice. \
         Read the sample names. Pick the slice that contains the target you need. \
         Do not pick the first slice only because it is first. \
         On a sorted result list, the first slice is the top of the list.",
    );
    for (index, batch) in batches.iter().enumerate() {
        question = question.option(
            batch_option_key(index),
            batch_option_desc(index, batches, batch),
        );
    }
    let raw = ask_choice(http, credentials, state, "batch", question).await?;
    resolve_batch(&raw, batches).ok_or_else(|| format!("system_one batch unknown: {raw}"))
}

pub(super) async fn ask_sliced_names<'a>(
    http: &HttpClient,
    credentials: &ProviderCredentials,
    state: &Value,
    names: &'a [String],
) -> Result<&'a [String], String> {
    if names.is_empty() {
        return Err("system_one input needs names, none available".into());
    }
    let mut cur = names;
    while cur.len() > SYSTEM_ONE_BATCH_CAP {
        let batches: Vec<&[String]> = cur.chunks(SYSTEM_ONE_BATCH_CAP).collect();
        cur = ask_name_batch(http, credentials, state, &batches).await?;
    }
    Ok(cur)
}

pub(super) async fn ask_name_batch<'a>(
    http: &HttpClient,
    credentials: &ProviderCredentials,
    state: &Value,
    batches: &[&'a [String]],
) -> Result<&'a [String], String> {
    let mut question = Choice::new(
        "There are more named values than one request can hold. \
         Read the sample names. Pick the slice that contains the value you need.",
    );
    for (index, batch) in batches.iter().enumerate() {
        let samples = batch
            .iter()
            .take(12)
            .cloned()
            .collect::<Vec<_>>()
            .join(", ");
        question = question.option(
            batch_option_key(index),
            clip_chars(
                &format!(
                    "slice {}/{} · {} names · {samples}",
                    index + 1,
                    batches.len(),
                    batch.len()
                ),
                200,
            ),
        );
    }
    let raw = ask_choice(http, credentials, state, "input_batch", question).await?;
    resolve_name_batch(&raw, batches)
        .ok_or_else(|| format!("system_one input batch unknown: {raw}"))
}

pub(super) async fn ask_target(
    http: &HttpClient,
    credentials: &ProviderCredentials,
    state: &Value,
    act: CrawlAct,
    targets: &[RawTarget],
    tried_here: &[TriedHop],
) -> Result<Option<String>, String> {
    if targets.is_empty() {
        return fallback_target(act, targets);
    }
    let offered = targets;
    let mut with_targets = state.clone();
    if let Some(obj) = with_targets.as_object_mut() {
        obj.insert(
            "targets".into(),
            Value::Array(
                offered
                    .iter()
                    .enumerate()
                    .map(|(rank, t)| {
                        json!({
                            "rank": rank + 1,
                            "id": t.id,
                            "kind": t.kind,
                            "label": t.label,
                            "href": t.href,
                            "region": t.region,
                            "section": t.section,
                            "in_viewport": t.in_viewport,
                            "opened_from_here": tried_count(t.href.as_deref(), tried_here),
                            "landed_on": tried_landing(t.href.as_deref(), tried_here),
                        })
                    })
                    .collect(),
            ),
        );
    }
    let mut question = Choice::new(
        "Which target should the action use? This list is the remaining page, content first. \
         Lower list numbers are higher on the page. Prefer content over nav. \
         On a results list, pick a top, in-view listing after sort is correct. \
         A target marked as already opened led to the page named; choose it again only if you have a reason.",
    );
    if act != CrawlAct::Follow {
        question = question.option("none", "No target. Use get_links, scroll, or stop.");
    }
    for (rank, t) in offered.iter().enumerate() {
        let loc = if t.region.is_empty() {
            t.kind.clone()
        } else {
            format!("{} {}", t.region, t.kind)
        };
        let desc = match &t.href {
            Some(href) => format!("{loc} {} {href}", t.label),
            None => format!("{loc} {}", t.label),
        };
        let place = if rank == 0 {
            " [top of this list]"
        } else if t.in_viewport {
            " [in view]"
        } else {
            ""
        };
        let note = match tried_landing(t.href.as_deref(), tried_here) {
            Some(title) => format!(
                " [opened {}x from here, led to {}]",
                tried_count(t.href.as_deref(), tried_here),
                clip_chars(&title, 60)
            ),
            None => String::new(),
        };
        question = question.option(
            rank_option_key(rank),
            format!("{}{place}{note}", clip_chars(&desc, 160)),
        );
    }
    let raw = ask_choice(http, credentials, &with_targets, "target", question).await?;
    resolve_ranked_target(act, Some(&raw), offered)
}

pub(super) async fn ask_choice(
    http: &HttpClient,
    credentials: &ProviderCredentials,
    state: &Value,
    id: &str,
    question: Choice,
) -> Result<String, String> {
    let mut questions = Questions::new();
    questions.insert(id, question);
    let response = ask_response(http, credentials, state, questions).await?;
    confident_choice(&response, id)
}

pub(super) async fn ask_response(
    http: &HttpClient,
    credentials: &ProviderCredentials,
    state: &Value,
    questions: Questions,
) -> Result<SystemOneResponse, String> {
    let request = SystemOneRequest::new(state.clone(), questions).with_model("typesafe:jev-latest");
    let work = system_one(http, credentials, request);
    match tokio::time::timeout(SYSTEM_ONE_TIMEOUT, work).await {
        Ok(Ok(response)) => Ok(response),
        Ok(Err(err)) => Err(format!("system_one: {err}")),
        Err(_) => Err("system_one timed out".into()),
    }
}
