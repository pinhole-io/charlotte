//! Host integration primitives for embedding Charlotte tools with approvals and scoped credentials.

// std
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

// external crates
use async_trait::async_trait;
use lockbox::providers::OnePasswordCli;
use lockbox::{Lockbox, Origin, ProviderRegistry};
use secrecy::ExposeSecret;
use serde_json::Value;
use superglue::tools::{
    OnToolError, Tool, ToolContextPolicy, ToolInvokeError, ToolRetryPolicy, ToolSpec,
};
use url::Url;

// local crate
use crate::crawl::agentic::CrawlInput;
use crate::tools::{CharlotteTool, ResolvedCredential};

mod credential;

pub use credential::{
    agentic_audit_arguments, bounded_environment, load_lockbox, load_lockbox_from_path,
    parse_allowlist, ready_prompt, resolve_lockbox_credential, resolve_scoped_credential,
    sanitized_web_origin,
};
use credential::{
    credential_unavailable, is_valid_credential_alias, project_keys, sanitize_error_reason,
};

const MAX_CREDENTIAL_ALIAS_BYTES: usize = 32;

/// Alias for [`crate::CharlotteTool`] used in host tool selection lists.
pub type CharlotteToolId = CharlotteTool;

/// Standard bounded Charlotte tool set exposed to host runtimes.
pub const SELECTED_TOOLS: &[CharlotteToolId] = &[
    CharlotteTool::WebSearch,
    CharlotteTool::Fetch,
    CharlotteTool::AgenticCrawl,
];

/// Approval resource string shared by bounded public-web read/search tools.
pub const PUBLIC_WEB_RESOURCE: &str = "search://public-web";

/// Interactive approval explanation for `web_search`.
pub const WEB_SEARCH_APPROVAL_DETAIL: &str = "This tool can search the public web.";

/// Interactive approval explanation for `fetch`.
pub const FETCH_APPROVAL_DETAIL: &str =
    "This tool can fetch a public web page and return Markdown.";

/// Interactive approval explanation for `agentic_crawl`.
pub const AGENTIC_CRAWL_APPROVAL_DETAIL: &str = "This tool can browse one public web origin and can use the named credential profile. \
The first call opens one visible browser for this conversation.";

/// Base system-prompt guidance for hosts exposing [`SELECTED_TOOLS`].
pub const READY_PROMPT: &str = "\
## Charlotte web tools
- Use `web_search` for bounded public-web result snippets.
- Use the pages `web_search` returns. A page about the same term in another field is a source.
- Prefer snippets when they answer the ask. Use `fetch` when a page body is needed; it returns Markdown for HTML, or capped plain text.
- Prefer `fetch` before `agentic_crawl` for a static page body.
- Write the report from the snippets and fetched text you already have. Do not fetch many full pages when a few snippets are enough.
- Use `agentic_crawl` for a headed walk, form fill, login, or JS-heavy page on a direct result URL from `web_search`. \
`agentic_crawl` opens one visible browser window for this conversation.
- Do not use a search-engine results page as the `agentic_crawl` seed. Search engines commonly block browser automation.
- Do not spawn agents for public-web search; keep those calls on this turn.
- Do not put secrets in a search query, URL, goal, or extraction schema.
- Put non-secret form values in `agentic_crawl.inputs`.
- Use a listed `credential` profile for passwords or other secrets.";

/// Per-agent scope restricting which [`Lockbox`] credential profile aliases are visible and usable.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CredentialScope {
    /// Permit every origin-bound profile loaded in the [`Lockbox`].
    All,
    /// Permit only the explicitly listed profile aliases.
    Allowlist(BTreeSet<String>),
}

impl CredentialScope {
    /// Scope that denies all credential aliases.
    #[must_use]
    pub fn none() -> Self {
        Self::Allowlist(BTreeSet::new())
    }

    /// Build an allowlist scope from an iterator of profile aliases.
    #[must_use]
    pub fn from_aliases<I, S>(aliases: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self::Allowlist(aliases.into_iter().map(Into::into).collect())
    }

    /// Return whether `alias` is permitted by this scope.
    #[must_use]
    pub fn allows(&self, alias: &str) -> bool {
        match self {
            Self::All => true,
            Self::Allowlist(allowed) => allowed.contains(alias),
        }
    }
}

/// Structured host approval request produced before invoking a Charlotte tool.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostApprovalRequest {
    /// Canonical Charlotte tool name (`web_search`, `fetch`, `agentic_crawl`).
    pub tool_name: String,
    /// Bounded approval resource identifier derived from untrusted tool arguments.
    pub resource: String,
    /// Human-readable capability explanation for interactive prompts.
    pub detail: Option<&'static str>,
    /// Redacted, secret-free argument projection suitable for audit logs.
    pub audit_arguments: Value,
    /// Whether unattended execution requires an exact resource rule rather than a wildcard.
    pub requires_exact_rule: bool,
}

impl HostApprovalRequest {
    /// Build a redacted approval request for a Charlotte tool call.
    #[must_use]
    pub fn for_tool(tool_name: &str, arguments: &Value) -> Self {
        Self {
            tool_name: tool_name.to_string(),
            resource: approval_resource_for_tool(tool_name, arguments),
            detail: approval_detail_for_tool(tool_name),
            audit_arguments: audit_arguments_for_tool(tool_name, arguments),
            requires_exact_rule: true,
        }
    }
}

/// Host callback that authorizes or rejects a Charlotte tool call before execution.
#[async_trait]
pub trait HostApproval: Send + Sync {
    /// Return `Ok(true)` to allow execution, `Ok(false)` to deny, or `Err(reason)` when blocked.
    async fn approve(&self, request: HostApprovalRequest) -> Result<bool, String>;
}

/// [`superglue::tools::Tool`] wrapper enforcing credential preflight and [`HostApproval`].
///
/// Approval runs outside [`crate::tools::CharlotteTool::AgenticCrawl`]'s wall-clock crawl timeout,
/// and credential scope / origin preflight runs before prompting the user.
pub struct GatedCharlotteTool {
    inner: Arc<dyn Tool>,
    approval: Arc<dyn HostApproval>,
    lockbox: Option<Arc<Lockbox>>,
    scope: CredentialScope,
}

impl GatedCharlotteTool {
    /// Wrap a Charlotte tool with scoped credential preflight and host approval.
    #[must_use]
    pub fn new(
        inner: Arc<dyn Tool>,
        approval: Arc<dyn HostApproval>,
        lockbox: Option<Arc<Lockbox>>,
        scope: CredentialScope,
    ) -> Self {
        Self {
            inner,
            approval,
            lockbox,
            scope,
        }
    }

    /// Convert this gated wrapper into a shared [`Tool`] trait object.
    #[must_use]
    pub fn into_arc(self) -> Arc<dyn Tool> {
        Arc::new(self)
    }

    fn preflight(&self, tool_name: &str, arguments: &Value) -> Result<(), ToolInvokeError> {
        if tool_name != CharlotteTool::AgenticCrawl.name() {
            return Ok(());
        }
        let Some(raw_alias) = arguments.get("credential") else {
            return Ok(());
        };
        let Some(alias) = raw_alias
            .as_str()
            .filter(|alias| is_valid_credential_alias(alias))
        else {
            return Err(ToolInvokeError::handler(
                "credential alias is invalid",
                None,
            ));
        };
        if arguments.get("input_text").is_some() || arguments.get("inputs").is_some() {
            return Err(ToolInvokeError::handler(
                "credential cannot be combined with plaintext inputs",
                None,
            ));
        }
        if !self.scope.allows(alias) {
            return Err(credential_unavailable());
        }
        let lockbox = self.lockbox.as_deref().ok_or_else(credential_unavailable)?;
        let seed_url = arguments
            .get("seed_url")
            .and_then(Value::as_str)
            .ok_or_else(credential_unavailable)?;
        if sanitized_web_origin(seed_url).is_none() {
            return Err(credential_unavailable());
        }
        let requested_origin = Origin::from_url(seed_url).map_err(|_| credential_unavailable())?;
        let matches_profile = lockbox.aliases().into_iter().any(|summary| {
            summary.alias.as_str() == alias && summary.origins.contains(&requested_origin)
        });
        if !matches_profile {
            return Err(credential_unavailable());
        }
        Ok(())
    }
}

#[async_trait]
impl Tool for GatedCharlotteTool {
    fn spec(&self) -> ToolSpec {
        self.inner.spec()
    }

    fn is_available(&self) -> bool {
        self.inner.is_available()
    }

    fn context_policy(&self) -> ToolContextPolicy {
        self.inner.context_policy()
    }

    async fn call(&self, arguments: Value) -> Result<Value, ToolInvokeError> {
        let tool_name = self.inner.spec().name;
        self.preflight(&tool_name, &arguments)?;

        let request = HostApprovalRequest::for_tool(&tool_name, &arguments);
        match self.approval.approve(request).await {
            Ok(true) => self.inner.call(arguments).await,
            Ok(false) => Err(ToolInvokeError::handler(
                "tool call denied",
                Some("approval".to_string()),
            )),
            Err(reason) => Err(ToolInvokeError::handler(
                sanitize_error_reason(&reason),
                Some("approval".to_string()),
            )),
        }
    }
}

/// Standard SuperGlue retry policy for host-registered Charlotte tools (`OnToolError::Skip`).
#[must_use]
pub fn charlotte_retry_policy() -> ToolRetryPolicy {
    ToolRetryPolicy {
        on_error: OnToolError::Skip,
    }
}

/// Return the interactive approval explanation for a Charlotte tool name, if known.
#[must_use]
pub fn approval_detail_for_tool(tool_name: &str) -> Option<&'static str> {
    match tool_name {
        "web_search" => Some(WEB_SEARCH_APPROVAL_DETAIL),
        "fetch" => Some(FETCH_APPROVAL_DETAIL),
        "agentic_crawl" => Some(AGENTIC_CRAWL_APPROVAL_DETAIL),
        _ => None,
    }
}

/// Derive the bounded approval resource string for a Charlotte tool call.
#[must_use]
pub fn approval_resource_for_tool(tool_name: &str, arguments: &Value) -> String {
    match tool_name {
        "web_search" => web_search_approval_resource(arguments),
        "fetch" => fetch_approval_resource(arguments),
        "agentic_crawl" => agentic_approval_resource(arguments),
        _ => "tool://default".to_string(),
    }
}

/// Project non-sensitive audit arguments for a Charlotte tool call.
#[must_use]
pub fn audit_arguments_for_tool(tool_name: &str, arguments: &Value) -> Value {
    match tool_name {
        "web_search" => web_search_audit_arguments(arguments),
        "fetch" => fetch_audit_arguments(arguments),
        "agentic_crawl" => agentic_audit_arguments(arguments),
        _ => Value::Object(serde_json::Map::new()),
    }
}

/// Approval resource for `web_search` (`"search://public-web"`).
#[must_use]
pub fn web_search_approval_resource(_arguments: &Value) -> String {
    PUBLIC_WEB_RESOURCE.to_string()
}

/// Redacted audit arguments for `web_search` (`{"max_results": ...}`, omitting `query`).
#[must_use]
pub fn web_search_audit_arguments(arguments: &Value) -> Value {
    project_keys(arguments, &["max_results"])
}

/// Approval resource for `fetch` (`"search://public-web"`).
#[must_use]
pub fn fetch_approval_resource(_arguments: &Value) -> String {
    PUBLIC_WEB_RESOURCE.to_string()
}

/// Redacted audit arguments for `fetch` (`{"host": ...}`, omitting path, query, and userinfo).
#[must_use]
pub fn fetch_audit_arguments(arguments: &Value) -> Value {
    let mut projected = serde_json::Map::new();
    if let Some(raw) = arguments.get("url").and_then(Value::as_str)
        && let Ok(parsed) = Url::parse(raw)
        && let Some(host) = parsed.host_str()
    {
        projected.insert("host".to_string(), Value::String(host.to_string()));
    }
    Value::Object(projected)
}

/// Approval resource for `agentic_crawl`.
///
/// Produces `credential://<alias>/<origin>` when `"credential"` is present and valid,
/// `"credential://invalid"` when `"credential"` is malformed, or `<origin>` otherwise
/// (`"tool://default"` if `seed_url` is missing or invalid).
#[must_use]
pub fn agentic_approval_resource(arguments: &Value) -> String {
    let origin = arguments
        .get("seed_url")
        .and_then(Value::as_str)
        .and_then(sanitized_web_origin)
        .unwrap_or_else(|| "tool://default".to_string());
    let Some(raw_alias) = arguments.get("credential") else {
        return origin;
    };
    let Some(alias) = raw_alias
        .as_str()
        .filter(|alias| is_valid_credential_alias(alias))
    else {
        return "credential://invalid".to_string();
    };
    format!("credential://{alias}/{origin}")
}

#[cfg(test)]
mod tests;
