//! System One–guided crawl on a [`PageActor`].
//!
//! Default actor is the headed [`crate::BrowserHandle`]. The uv sidecar is opt-in.
//! System One picks keep / act / target / extract. Chat runs only when System One asks.

mod handle_actor;
mod sidecar;
mod system_one;
mod targets;

use std::collections::{HashMap, HashSet};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::Arc;
use std::time::Duration;

use secrecy::{ExposeSecret, SecretString};
use serde_json::{Value, json};
use superglue::chat::ChatOptions;
use superglue::guardrails::GuardrailRegistry;
use superglue::hooks::HookRegistry;
use superglue::http::HttpClient;
use superglue::providers::{ProviderCredentials, ProviderId};

use crate::CharlotteError;
use crate::browser::BrowserHandle;
use crate::browser::url_policy::UrlPolicy;
use crate::crawl::robots::RobotsFetcher;
use crate::ingest::extract::{ExtractRequest, extract_structured_json, summarize_markdown};

pub use handle_actor::HandlePageActor;
pub use sidecar::{PageActor, ScriptedPageActor, UvSidecar};
pub use targets::{
    ObservePage, RawTarget, canonical_page_url, clip_chars, page_matches_goal, same_document,
    select_crawl_targets,
};

use system_one::{CrawlAct, PathHop, StepCtx, TriedHop, decide_step};
use targets::{filter_follow_candidates, follow_menu, group_link_sections, without_tried_follows};

mod entry;
mod href;
mod remember_credential;

pub use entry::{agentic_crawl, agentic_crawl_with_handle};
#[cfg(test)]
use href::dispatch_act;
pub use remember_credential::{agentic_crawl_sidecar_enabled, agentic_crawl_with_sidecar};
#[cfg(test)]
use remember_credential::{check_nav, redact_credential_values};

/// Window scroll distance for System One `scroll_down` / `scroll_up`.
const SCROLL_DELTA: i32 = 600;
/// Path hops kept in System One state.
const PATH_KEEP: usize = 20;

/// Lead text kept beside the trace. Chat extract holds the longer brief.
///
/// This matches the excerpt System One already sees (`EXCERPT_CLIP`).
const PAGE_RESULT_CLIP: usize = 2_000;

/// Practical "no limit" for System One steps and kept pages. The chat model must not lower this.
pub const AGENTIC_CRAWL_NO_LIMIT: usize = 9_999_999;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct ActionStateKey {
    page_fingerprint: u64,
    act: &'static str,
    target_id: Option<String>,
    input_name: Option<String>,
}

/// One value the crawl may type into a field.
///
/// System One chooses an input by `name`. Hosts must resolve secret values after the
/// outer model creates the tool call. The value never enters System One or a tool result.
pub struct CrawlInput {
    pub name: String,
    value: SecretString,
}

impl CrawlInput {
    #[must_use]
    pub fn new(name: impl Into<String>, value: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            value: SecretString::from(value.into()),
        }
    }

    /// The text to type. Never log or serialize the result.
    #[must_use]
    pub fn value(&self) -> &str {
        self.value.expose_secret()
    }
}

impl Clone for CrawlInput {
    fn clone(&self) -> Self {
        Self::new(self.name.clone(), self.value.expose_secret())
    }
}

impl std::fmt::Debug for CrawlInput {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CrawlInput")
            .field("name", &self.name)
            .field("value", &"[redacted]")
            .finish()
    }
}

/// Inputs for one `agentic_crawl` run.
#[derive(Debug, Clone)]
pub struct AgenticCrawlConfig {
    pub seed_url: String,
    pub goal: String,
    pub max_pages: usize,
    pub max_steps: usize,
    pub same_origin_only: bool,
    /// Single unnamed value. `inputs` covers a form with more than one field.
    pub input_text: Option<String>,
    pub inputs: Vec<CrawlInput>,
    /// Exact origins allowed while host-resolved credential values are present.
    pub credential_origins: Option<Vec<String>>,
    pub extract_schema: Option<Value>,
    pub respect_robots: bool,
    pub url_policy: UrlPolicy,
    pub delay_between_steps: Duration,
    /// When false, ignore `TYPESAFE_API_KEY` from the process environment (tests).
    pub use_env_system_one: bool,
}

impl AgenticCrawlConfig {
    #[must_use]
    pub fn new(seed_url: impl Into<String>, goal: impl Into<String>) -> Self {
        Self {
            seed_url: seed_url.into(),
            goal: goal.into(),
            max_pages: AGENTIC_CRAWL_NO_LIMIT,
            max_steps: AGENTIC_CRAWL_NO_LIMIT,
            same_origin_only: false,
            input_text: None,
            inputs: Vec::new(),
            credential_origins: None,
            extract_schema: None,
            respect_robots: false,
            url_policy: UrlPolicy::permissive(),
            delay_between_steps: Duration::ZERO,
            use_env_system_one: true,
        }
    }

    /// Names System One may choose between when it types. Empty means one value or none.
    #[must_use]
    pub fn input_names(&self) -> Vec<String> {
        self.inputs.iter().map(|i| i.name.clone()).collect()
    }

    /// True when the run carries anything to type.
    #[must_use]
    pub fn can_type(&self) -> bool {
        !self.inputs.is_empty() || self.input_text.is_some()
    }

    /// The text for System One's chosen input name, or the single unnamed value.
    fn input_value(&self, name: Option<&str>) -> Option<&str> {
        if let Some(name) = name
            && let Some(found) = self.inputs.iter().find(|i| i.name == name)
        {
            return Some(found.value());
        }
        if let [only] = self.inputs.as_slice() {
            return Some(only.value());
        }
        self.input_text.as_deref()
    }
}

/// Chat client used only when System One sets `need_extract`.
#[derive(Clone)]
pub struct AgenticLlm {
    pub http: HttpClient,
    pub hooks: Arc<HookRegistry>,
    pub guardrails: Arc<GuardrailRegistry>,
    pub options: ChatOptions,
}

#[cfg(test)]
mod credential_tests;
