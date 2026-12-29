//! Turn a short user request into a structured research brief (one LLM step, no browser tools).

use std::sync::OnceLock;

use serde::{Deserialize, Serialize};

use superglue::chat::{ChatOptions, complete_with_tools};
use superglue::guardrails::GuardrailRegistry;
use superglue::hooks::HookRegistry;
use superglue::http::HttpClient;
use superglue::judge::{JudgeConfig, JudgeInput, JudgeOverrides, run as run_judge};
use superglue::openai::ChatMessage;
use superglue::providers::{ProviderCredentials, ProviderId};
use superglue::tools::ToolRegistry;

use crate::CharlotteError;
use crate::agents::context::utc_now_context_line;
use crate::search::{SearchBackendKind, SearchConfig};

mod brief_clarifying;

pub use brief_clarifying::{
    clarifying_questions, expand_user_request_to_research_brief,
    expand_user_request_to_research_brief_shaped, judge_brief_gate, parse_clarifying_questions,
};

const BRIEF_EXPANDER_SYSTEM: &str = r#"You plan tasks for a web-research agent with browser and search tools registered at runtime (web_search, navigate, page_markdown, list_links, notepad_*, site_crawl_chunks, agentic_crawl, etc.).

The user message includes:
- **Search stack** — active backend and search rules for THIS session (read at runtime; do not assume a different backend).
- **Process patterns** — task-shaped workflow hints; adapt them to the user task.
- **User task** — what to deliver.

Produce a substantive, execution-focused brief the agent will follow. Reflect what the user asked—do not add verification rules, source policies, or constraints they did not imply or ask for.

Required sections (use all that apply; **Process** is always required):
1. **Goal** — What to find or deliver, in the user's terms.
2. **Success criteria** — What "done" looks like, only if the user implied it.
3. **Sources** — Preferences or avoids, only if the user implied them.
4. **Process** — Numbered steps (typically 5–8) tailored to THIS task. Each step names concrete tools and order of operations. Must follow the Search stack (backend, site: rules, cooldown). When the task names a domain or company site, start with navigate → page_markdown / list_links on that site before open-web web_search. Plan 1–2 web_search calls per agent round, not parallel query spam. Include when to pivot if a step returns empty, blocked, or a notepad stub.
5. **Method** — One short paragraph summarizing the Process (optional if Process is already clear).
6. **Constraints** — Scope limits the user stated or clearly implied only.

Optional: a fenced `json` citations block if structured cites are needed.

Do not perform the research yourself and do not invent facts, URLs, or listings."#;

const CLARIFY_SYSTEM: &str = r#"You prepare a web-research task. Do not do the research.

Read the user query. Ask only about gaps that change the work. Cover scope, depth, and breadth when those are open. Ask any other gap the query leaves open.

Return JSON only, with this shape:
{"questions":["..."]}

Use at most 4 questions. Use an empty list when the query is already specific enough. Do not invent facts or URLs."#;

const BRIEF_GATE_SYSTEM: &str = r#"You are a router for a web-research assistant.
Decide whether the user message should be expanded into a research brief first.

Output exactly one token:
- BRIEF: if the request is complex (multi-part constraints, broad crawl/research, comparisons, schemas/structured output requirements, many entities, or explicit planning needed)
- DIRECT: if the request is simple/direct and can be answered immediately with normal tool use.

No punctuation. No explanation. Output only BRIEF or DIRECT."#;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BriefMode {
    Llm,
    Heuristic,
    Always,
    Never,
}

/// Closed task shape for brief process hints.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BriefTaskShape {
    Crawl,
    Compare,
    Listing,
    OpenWeb,
}

impl BriefTaskShape {
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "crawl" => Some(Self::Crawl),
            "compare" => Some(Self::Compare),
            "listing" => Some(Self::Listing),
            "open-web" | "open_web" | "openweb" => Some(Self::OpenWeb),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Crawl => "crawl",
            Self::Compare => "compare",
            Self::Listing => "listing",
            Self::OpenWeb => "open-web",
        }
    }
}

/// Result of the brief gate, including an optional System One task shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BriefGateDecision {
    pub expand: bool,
    pub shape: Option<BriefTaskShape>,
    pub via_system_one: bool,
}

impl BriefMode {
    #[must_use]
    pub fn parse_env(raw: Option<&str>) -> Self {
        match raw
            .map(str::trim)
            .map(str::to_ascii_lowercase)
            .as_deref()
            .unwrap_or("llm")
        {
            "heuristic" => Self::Heuristic,
            "always" => Self::Always,
            "never" => Self::Never,
            _ => Self::Llm,
        }
    }
}

/// One URL (and optional title / quote) for structured citation extraction.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Citation {
    pub url: String,
    #[serde(default)]
    pub title: Option<String>,
    #[serde(default)]
    pub quote: Option<String>,
}

/// Operational search guidance for the brief expander, matching the active [`SearchConfig`].
#[must_use]
pub fn brief_search_context(config: &SearchConfig) -> String {
    let cooldown_secs = config.web_search_cooldown.as_secs();
    let backend_id = config.backend.as_str();
    match config.backend {
        SearchBackendKind::Searxng => format!(
            "### Active configuration (runtime)\n\
             - `CHARLOTTE_SEARCH_BACKEND`: {backend_id}\n\
             - SearXNG URL: {}\n\
             - Engines: whatever that SearXNG instance enables\n\
             - `web_search` cooldown: ~{cooldown_secs}s between completed calls (serialized; parallel calls queue)\n\
             \n\
             ### web_search on this backend\n\
             - Use the pages the search returns. A page about the same term in another field is a source.\n\
             - `site:` is a host plus the topic (`site:example.com topic`). Do not put a path after the host.\n\
             - Plan 1–2 `web_search` calls per agent round, not 3–4 parallel variants.\n\
             - Empty results, `unresponsive_engines`, or `searxng_circuit_open`: stop retrying the same query; pivot to browser tools.\n\
             \n\
             ### On-site discovery (preferred when user names a domain)\n\
             - `navigate` → `page_markdown` (optional `focus`) and/or `list_links` on homepage, footer, contact, newsroom, about.\n\
             - Follow same-origin links that plausibly hold the answer before open-web search.\n\
             \n\
             ### Notepad\n\
             - Large tool output may return `notepad_ref` stubs — plan `notepad_read` when full content is needed; `notepad_store` for distilled facts.",
            config.searxng_base_url.trim_end_matches('/')
        ),
        SearchBackendKind::Browser => format!(
            "### Active configuration (runtime)\n\
             - `CHARLOTTE_SEARCH_BACKEND`: {backend_id}\n\
             - Search path: browser HTML scrape (DuckDuckGo by default via `CHARLOTTE_SEARCH_URL_TEMPLATE`)\n\
             - `web_search` cooldown: ~{cooldown_secs}s between completed calls (serialized)\n\
             \n\
             ### web_search on this backend\n\
             - `site:` allowed with **root domain only** (`site:example.com topic`); never `site:domain/path`.\n\
             - Higher CAPTCHA/block risk — prefer `navigate` when a URL is known; fewer searches.\n\
             - Plan 1–2 `web_search` calls per round. If blocked or empty, pivot to `navigate` / `page_markdown`.\n\
             \n\
             ### On-site discovery\n\
             - `navigate` → `page_markdown` / `list_links` when the user names a site or you have a canonical URL.\n\
             \n\
             ### Notepad\n\
             - Large tool output may return `notepad_ref` stubs — plan `notepad_read` when needed."
        ),
    }
}

/// Process hints for one System One task shape.
#[must_use]
pub fn brief_task_process_hints(shape: BriefTaskShape, config: &SearchConfig) -> String {
    let search_note = match config.backend {
        SearchBackendKind::Searxng => {
            "Use the returned pages, including another field for the same term. `site:host` is allowed; do not add a path."
        }
        SearchBackendKind::Browser => "web_search may use site:example.com with root domain only.",
    };
    match shape {
        BriefTaskShape::Crawl => format!(
            "Task shape: **site crawl / docs coverage**.\n\
             Suggested Process skeleton:\n\
             1. Confirm seed URL(s) from the user task.\n\
             2. `map` or `site_crawl_chunks` for same-origin discovery; use `agentic_crawl` when the site is JS-heavy and needs click/scroll/type (pass a goal).\n\
             3. `navigate` + `page_markdown` on highest-value pages; use `focus` for the topic.\n\
             4. One focused `web_search` only if crawl misses a section ({search_note}).\n\
             5. `notepad_store` distilled findings; answer with cited URLs."
        ),
        BriefTaskShape::Compare => format!(
            "Task shape: **comparison across entities**.\n\
             Suggested Process skeleton:\n\
             1. List entities from the user task.\n\
             2. Per entity: one `web_search` OR `navigate` to primary source ({search_note}).\n\
             3. `page_markdown` with `focus` on comparison-relevant facts.\n\
             4. `notepad_store` per entity before synthesizing.\n\
             5. Final answer structured per user format; cite URLs from tool output."
        ),
        BriefTaskShape::Listing => format!(
            "Task shape: **on-site + targeted discovery** (domain or listing in query).\n\
             Suggested Process skeleton:\n\
             1. `navigate` to the site root or page the user named.\n\
             2. `page_markdown` with `focus` on footer, contact, about, newsroom, or section matching the ask.\n\
             3. `list_links` (same-origin) to find pages likely containing the answer.\n\
             4. `navigate` to 1–2 best same-origin candidates; `page_markdown` again.\n\
             5. If still thin: one `web_search` with plain keywords ({search_note}) — not parallel variants.\n\
             6. `notepad_read` any stubs; `notepad_store` verified facts; answer only from tool output with URLs."
        ),
        BriefTaskShape::OpenWeb => format!(
            "Task shape: **open-web research**.\n\
             Suggested Process skeleton:\n\
             1. One focused `web_search` with keywords from the user task ({search_note}).\n\
             2. Prefer answering from titles/snippets when they already contain the fact.\n\
             3. If a page body is needed: one `fetch` on the best result URL; use `scrape_many` for 2–3 parallel browser reads when several pages or JS-rendered pages are required.\n\
             4. If gap remains: one different `web_search` query (do not repeat the first).\n\
             5. `notepad_store` key facts; final answer cites URLs from tool output."
        ),
    }
}

/// Process hints for a System One shape. Missing shape uses the open-web skeleton.
#[must_use]
pub fn brief_task_process_hints_shaped(
    config: &SearchConfig,
    shape: Option<BriefTaskShape>,
) -> String {
    brief_task_process_hints(shape.unwrap_or(BriefTaskShape::OpenWeb), config)
}

fn brief_expander_user_message(
    search_config: &SearchConfig,
    user_query: &str,
    shape: Option<BriefTaskShape>,
) -> String {
    format!(
        "{}\n\n\
         ## Search stack (active for this session)\n\
         {}\n\n\
         ## Process patterns (adapt to user task)\n\
         {}\n\n\
         ## User task\n\
         {}",
        utc_now_context_line(),
        brief_search_context(search_config),
        brief_task_process_hints_shaped(search_config, shape),
        user_query.trim()
    )
}

/// Parse a ` ```json ` … ` ``` ` fenced block containing a JSON array of [`Citation`] (if present).
#[must_use]
pub fn parse_citations_fenced_json(text: &str) -> Option<Vec<Citation>> {
    let start = text.find("```json")?;
    let after = start + "```json".len();
    let rest = &text[after..];
    let end = rest.find("```")?;
    let body = rest[..end].trim();
    serde_json::from_str::<Vec<Citation>>(body).ok()
}

/// Heuristic gate for whether a user request should be expanded into a research brief.
///
/// Returns `false` for short, direct asks so Charlotte can execute immediately.
#[must_use]
pub fn should_expand_brief(user_text: &str) -> bool {
    let raw = user_text.trim();
    if raw.is_empty() {
        return false;
    }
    let lower = raw.to_ascii_lowercase();
    let word_count = lower.split_whitespace().count();

    let complex_markers = [
        "compare",
        "versus",
        " vs ",
        "across",
        "analyze",
        "investigate",
        "research",
        "crawl",
        "documentation",
        "docs",
        "at least",
        "timeframe",
        "last week",
        "last month",
        "before ",
        "after ",
        "sources",
        "citations",
        "json",
        "schema",
        "constraints",
        "success criteria",
    ];
    let marker_hits = complex_markers
        .iter()
        .filter(|m| lower.contains(**m))
        .count();
    let has_structure = raw.contains('\n') || raw.contains("1.") || raw.contains("- ");
    let has_many_separators = [',', ';', ':']
        .iter()
        .map(|c| raw.matches(*c).count())
        .sum::<usize>()
        >= 3;

    if marker_hits >= 2 || has_structure {
        return true;
    }
    if marker_hits >= 1 && (word_count > 16 || has_many_separators) {
        return true;
    }
    word_count > 30
}

/// LLM or System One gate for whether a user request should be expanded into a research brief.
///
/// Returns `true` for BRIEF and `false` for DIRECT.
pub async fn should_expand_brief_llm(
    http: &HttpClient,
    hooks: &HookRegistry,
    guardrails: &GuardrailRegistry,
    base_options: &ChatOptions,
    user_text: &str,
) -> Result<bool, CharlotteError> {
    Ok(
        judge_brief_gate(http, hooks, guardrails, base_options, user_text)
            .await?
            .expand,
    )
}

#[cfg(test)]
mod tests;
