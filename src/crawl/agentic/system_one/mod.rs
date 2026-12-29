//! System One (System One) step decisions. Every crawl action comes from System One.

use std::time::Duration;

use serde_json::{Value, json};
use superglue::http::HttpClient;
use superglue::providers::ProviderCredentials;
use superglue::systemone::{
    Choice, Questions, SystemOneRequest, SystemOneResponse, choice_if_confident, system_one,
};

use super::targets::{
    EXCERPT_CLIP, GOAL_CLIP, LinkSection, ObservePage, RawTarget, TITLE_CLIP, canonical_page_url,
    clip_chars,
};
use crate::CharlotteError;

mod ask;
mod batch;
mod key;

use ask::{ask_act, ask_choice, ask_response, ask_sliced_names, ask_sliced_targets, ask_target};
use batch::follow_batch_count;
#[cfg(test)]
use batch::{batch_option_desc, resolve_batch, resolve_name_batch};
pub use key::decide_step;
#[cfg(test)]
use key::{
    act_instructions, parse_rank_key, rank_option_key, resolve_ranked_target, tried_landing,
};
use key::{confident_choice, extract_choice, parse_done, section_key_for, tried_count};

const SYSTEM_ONE_TIMEOUT: Duration = Duration::from_secs(15);
const SYSTEM_ONE_RETRIES: u8 = 2;
const SYSTEM_ONE_MIN_CONFIDENCE: f64 = 0.4;
/// One Choice per request. 40 rich options stay inside System One's 32k token window.
const SYSTEM_ONE_BATCH_CAP: usize = 40;

/// Closed actions System One may pick.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CrawlAct {
    Click,
    Type,
    Follow,
    Back,
    GetLinks,
    ScrollDown,
    ScrollUp,
    Stop,
}

impl CrawlAct {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Click => "click",
            Self::Type => "type",
            Self::Follow => "follow",
            Self::Back => "back",
            Self::GetLinks => "get_links",
            Self::ScrollDown => "scroll_down",
            Self::ScrollUp => "scroll_up",
            Self::Stop => "stop",
        }
    }

    fn parse(raw: &str) -> Option<Self> {
        match raw {
            "click" => Some(Self::Click),
            "type" => Some(Self::Type),
            "follow" => Some(Self::Follow),
            "back" => Some(Self::Back),
            "get_links" => Some(Self::GetLinks),
            "scroll_down" => Some(Self::ScrollDown),
            "scroll_up" => Some(Self::ScrollUp),
            "stop" => Some(Self::Stop),
            _ => None,
        }
    }

    fn keeps_page(self) -> bool {
        !matches!(self, Self::GetLinks | Self::ScrollDown | Self::ScrollUp)
    }
}

/// One System One (or heuristic) decision for a step.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StepDecision {
    pub keep: bool,
    pub act: CrawlAct,
    pub target_id: Option<String>,
    pub section_key: Option<String>,
    /// Which named input to type. `None` means the single unnamed value.
    pub input_name: Option<String>,
    pub need_extract: bool,
    pub via_system_one: bool,
}

/// One hop already walked, oldest first.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PathHop {
    pub url: String,
    pub title: String,
}

/// A follow already tried from the current URL.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TriedHop {
    pub href: String,
    pub landed_title: String,
}

/// Inputs for one System One/heuristic step (keeps call sites under the argument lint).
pub struct StepCtx<'a> {
    pub goal: &'a str,
    pub page: &'a ObservePage,
    pub observed_targets: &'a [RawTarget],
    pub sections: &'a [LinkSection],
    /// Remaining follow links, content first. System One pages these across requests.
    pub follow_targets: &'a [RawTarget],
    pub step: usize,
    pub max_steps: usize,
    pub pages_kept: usize,
    pub max_pages: usize,
    /// True when the run carries any value to type.
    pub can_type: bool,
    /// Names of the values available to type. Values never reach System One.
    pub input_names: &'a [String],
    pub last_act: Option<CrawlAct>,
    /// True when `get_links` already ran on this URL. Do not collect again.
    pub has_link_inventory: bool,
    pub path: &'a [PathHop],
    pub tried_here: &'a [TriedHop],
    /// Pages already kept. System One uses this to count results.
    pub kept: &'a [PathHop],
    /// Every follow already opened, from every page.
    pub opened: &'a [TriedHop],
    pub visits_here: u32,
    pub scrolls_here: u32,
    pub new_targets_since_scroll: u32,
}

/// Ask System One. `Err` on timeout, HTTP failure, or a missing act.
pub async fn judge_step(
    http: &HttpClient,
    credentials: &ProviderCredentials,
    ctx: &StepCtx<'_>,
) -> Result<StepDecision, String> {
    let state = step_state(ctx);
    let (done, extract) = ask_done_and_extract(http, credentials, &state).await?;
    if done {
        return Ok(apply_extract(
            StepDecision {
                keep: true,
                act: CrawlAct::Stop,
                target_id: None,
                section_key: None,
                input_name: None,
                need_extract: false,
                via_system_one: true,
            },
            extract,
        ));
    }
    let act = ask_act(http, credentials, ctx, &state).await?;
    match act {
        CrawlAct::Follow => {
            let links = ask_sliced_targets(http, credentials, &state, ctx.follow_targets).await?;
            let target_id = ask_target(
                http,
                credentials,
                &state,
                CrawlAct::Follow,
                links,
                ctx.tried_here,
            )
            .await?;
            if let Some(href) = target_id
                .as_deref()
                .and_then(|id| ctx.follow_targets.iter().find(|t| t.id == id))
                .and_then(|t| t.href.as_deref())
                && tried_count(Some(href), ctx.tried_here) > 0
            {
                return Err(format!("system_one follow already tried from here: {href}"));
            }
            Ok(apply_extract(
                StepDecision {
                    keep: true,
                    act,
                    target_id: target_id.clone(),
                    section_key: target_id
                        .as_deref()
                        .and_then(|id| section_key_for(id, ctx.sections)),
                    input_name: None,
                    need_extract: false,
                    via_system_one: true,
                },
                extract,
            ))
        }
        CrawlAct::Click | CrawlAct::Type => {
            let controls =
                ask_sliced_targets(http, credentials, &state, ctx.observed_targets).await?;
            let target_id =
                ask_target(http, credentials, &state, act, controls, ctx.tried_here).await?;
            let input_name = if act == CrawlAct::Type {
                ask_input(http, credentials, ctx, &state).await?
            } else {
                None
            };
            Ok(apply_extract(
                StepDecision {
                    keep: true,
                    act,
                    target_id,
                    section_key: None,
                    input_name,
                    need_extract: false,
                    via_system_one: true,
                },
                extract,
            ))
        }
        other => Ok(apply_extract(
            StepDecision {
                keep: other.keeps_page(),
                act: other,
                target_id: None,
                section_key: None,
                input_name: None,
                need_extract: false,
                via_system_one: true,
            },
            extract,
        )),
    }
}

/// System One said the body is worth keeping. A scroll still keeps the page.
fn apply_extract(mut decision: StepDecision, extract: bool) -> StepDecision {
    if extract {
        decision.keep = true;
        decision.need_extract = true;
    }
    decision
}

/// Ask which named value belongs in the field System One just chose.
///
/// System One sees names only. The values stay in the crawl config.
async fn ask_input(
    http: &HttpClient,
    credentials: &ProviderCredentials,
    ctx: &StepCtx<'_>,
    state: &Value,
) -> Result<Option<String>, String> {
    if ctx.input_names.len() < 2 {
        return Ok(ctx.input_names.first().cloned());
    }
    let names = ask_sliced_names(http, credentials, state, ctx.input_names).await?;
    if names.len() == 1 {
        return Ok(Some(names[0].clone()));
    }
    let mut question = Choice::new(
        "Which value belongs in the field you chose? Match the value's name to the field's label.",
    );
    for name in names {
        question = question.option(name, format!("Type the value named {name}."));
    }
    let raw = ask_choice(http, credentials, state, "input", question).await?;
    names
        .iter()
        .find(|name| *name == &raw)
        .cloned()
        .map(Some)
        .ok_or_else(|| format!("system_one input not offered: {raw}"))
}

fn step_state(ctx: &StepCtx<'_>) -> Value {
    json!({
        "goal": clip_chars(ctx.goal, GOAL_CLIP),
        "url": ctx.page.url,
        "title": clip_chars(&ctx.page.title, TITLE_CLIP),
        "excerpt": clip_chars(&ctx.page.markdown, EXCERPT_CLIP),
        "step": ctx.step,
        "max_steps": ctx.max_steps,
        "pages_kept": ctx.pages_kept,
        "max_pages": ctx.max_pages,
        "can_type": ctx.can_type,
        "input_names": ctx.input_names,
        "last_act": ctx.last_act.map(CrawlAct::as_str),
        "has_link_inventory": ctx.has_link_inventory,
        "path": ctx.path.iter().map(|hop| json!({
            "url": hop.url,
            "title": hop.title,
        })).collect::<Vec<_>>(),
        "kept": ctx.kept.iter().take(SYSTEM_ONE_BATCH_CAP).map(|hop| json!({
            "url": hop.url,
            "title": clip_chars(&hop.title, TITLE_CLIP),
        })).collect::<Vec<_>>(),
        "opened": ctx.opened.iter().take(SYSTEM_ONE_BATCH_CAP).map(|hop| json!({
            "href": hop.href,
            "landed_title": clip_chars(&hop.landed_title, TITLE_CLIP),
        })).collect::<Vec<_>>(),
        "tried_here": ctx.tried_here.iter().map(|hop| json!({
            "href": hop.href,
            "landed_title": hop.landed_title,
        })).collect::<Vec<_>>(),
        "visits_here": ctx.visits_here,
        "scrolls_here": ctx.scrolls_here,
        "new_targets_since_scroll": ctx.new_targets_since_scroll,
        "at_top": ctx.page.at_page_top(),
        "at_bottom": ctx.page.at_page_bottom(),
        "previous_page": ctx.path.iter().rev().nth(1).map(|hop| json!({
            "url": hop.url,
            "title": hop.title,
        })),
        "follow_offered": ctx.follow_targets.len(),
        "follow_batches": follow_batch_count(ctx.follow_targets.len()),
        "sections": ctx.sections.iter().map(|s| json!({
            "id": s.key,
            "label": s.label,
            "link_count": s.links.len(),
            "already_opened": s.links.iter()
                .filter(|t| tried_count(t.href.as_deref(), ctx.tried_here) > 0)
                .count(),
        })).collect::<Vec<_>>(),
    })
}

async fn ask_done_and_extract(
    http: &HttpClient,
    credentials: &ProviderCredentials,
    state: &Value,
) -> Result<(bool, bool), String> {
    let mut questions = Questions::new();
    questions.insert("done", done_choice());
    questions.insert("extract", extract_choice());
    let response = ask_response(http, credentials, state, questions).await?;
    let done = parse_done(&confident_choice(&response, "done")?)?;
    // A one-question reply has no extract answer. Leave extraction off.
    let extract = match response.answer("extract") {
        Some(answer) => choice_if_confident(answer, SYSTEM_ONE_MIN_CONFIDENCE)
            .or_else(|| answer.choice())
            .is_some_and(|raw| raw == "yes"),
        None => false,
    };
    Ok((done, extract))
}

fn done_choice() -> Choice {
    Choice::new(
        "Has the crawl already found what was asked? \
         Look at this page, `kept`, and `opened`. This page counts. \
         If the goal asked for several results, answer yes only when that many matching results are in hand. \
         The crawl finds pages. It does not write the final report. \
         If you still need another page, answer no.",
    )
    .option(
        "yes",
        "The crawl has the result, or enough results. Keep this page and stop.",
    )
    .option("no", "Need another page. Pick a next action.")
}

#[cfg(test)]
mod tests;
