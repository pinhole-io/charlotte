use super::*;

/// Brief gate. TypeSafe System One returns the gate and the task shape.
pub async fn judge_brief_gate(
    http: &HttpClient,
    hooks: &HookRegistry,
    guardrails: &GuardrailRegistry,
    base_options: &ChatOptions,
    user_text: &str,
) -> Result<BriefGateDecision, CharlotteError> {
    if let Some(creds) = typesafe_credentials(base_options) {
        return judge_brief_system_one(http, &creds, user_text).await;
    }

    let registry = ToolRegistry::new();
    let mut opts = base_options.clone();
    opts.system_prompt = Some(BRIEF_GATE_SYSTEM.to_string());
    opts.max_tool_rounds = 1;

    let user_message = format!("{}\n\n{}", utc_now_context_line(), user_text.trim());
    let messages = vec![ChatMessage::text("user", user_message)];
    let outcome = complete_with_tools(http, &registry, hooks, guardrails, messages, &opts).await?;
    let token = outcome
        .content
        .unwrap_or_default()
        .trim()
        .to_ascii_uppercase();
    if token.contains("BRIEF") {
        return Ok(BriefGateDecision {
            expand: true,
            shape: None,
            via_system_one: false,
        });
    }
    if token.contains("DIRECT") {
        return Ok(BriefGateDecision {
            expand: false,
            shape: None,
            via_system_one: false,
        });
    }
    Err(CharlotteError::msg(format!(
        "brief gate returned unexpected value: {token}"
    )))
}

pub(super) fn typesafe_credentials(options: &ChatOptions) -> Option<ProviderCredentials> {
    if let Some(creds) = options.provider_credentials.as_deref()
        && creds.has_key(ProviderId::TypeSafe)
    {
        return Some(creds.clone());
    }
    let env = ProviderCredentials::from_env();
    env.has_key(ProviderId::TypeSafe).then_some(env)
}

pub(super) fn brief_gate_config() -> &'static JudgeConfig {
    static CONFIG: OnceLock<JudgeConfig> = OnceLock::new();
    CONFIG.get_or_init(|| {
        JudgeConfig::from_json(include_str!("../../../judges/brief_gate.json"))
            .expect("brief gate judge config")
    })
}

pub(super) async fn judge_brief_system_one(
    http: &HttpClient,
    credentials: &ProviderCredentials,
    user_text: &str,
) -> Result<BriefGateDecision, CharlotteError> {
    let verdict = run_judge(
        http,
        credentials,
        brief_gate_config(),
        JudgeInput::text(user_text),
        JudgeOverrides::default(),
    )
    .await
    .map_err(|err| CharlotteError::msg(err.to_string()))?;
    let expand = verdict
        .bool("expand")
        .ok_or_else(|| CharlotteError::msg("brief judge omitted expand"))?;
    let shape_raw = verdict
        .text("shape")
        .ok_or_else(|| CharlotteError::msg("brief judge omitted shape"))?;
    let shape = BriefTaskShape::parse(shape_raw).ok_or_else(|| {
        CharlotteError::msg(format!("brief judge returned unknown shape: {shape_raw}"))
    })?;
    Ok(BriefGateDecision {
        expand,
        shape: Some(shape),
        via_system_one: true,
    })
}

/// Read at most four clarifying questions from model JSON.
///
/// A payload that is not a string list, or an object with a `questions` string list, becomes an empty list.
#[must_use]
pub fn parse_clarifying_questions(text: &str) -> Vec<String> {
    let Some(value) = clarifying_json(text) else {
        return Vec::new();
    };
    let items = if let Some(items) = value.as_array() {
        items
    } else if let Some(items) = value.get("questions").and_then(serde_json::Value::as_array) {
        items
    } else {
        return Vec::new();
    };
    items
        .iter()
        .filter_map(|item| {
            let text = item.as_str()?.trim();
            if text.is_empty() {
                None
            } else {
                Some(text.to_string())
            }
        })
        .take(4)
        .collect()
}

pub(super) fn clarifying_json(text: &str) -> Option<serde_json::Value> {
    let trimmed = text.trim();
    if let Ok(value) = serde_json::from_str(trimmed) {
        return Some(value);
    }
    let start = trimmed.find("```json")?;
    let rest = &trimmed[start + "```json".len()..];
    let end = rest.find("```")?;
    serde_json::from_str(rest[..end].trim()).ok()
}

/// Ask for clarifying questions. This call registers no tools.
///
/// The returned text is model JSON. Call [`parse_clarifying_questions`] before showing it.
pub async fn clarifying_questions(
    http: &HttpClient,
    hooks: &HookRegistry,
    guardrails: &GuardrailRegistry,
    base_options: &ChatOptions,
    user_query: &str,
) -> Result<String, CharlotteError> {
    let registry = ToolRegistry::new();
    let mut opts = base_options.clone();
    opts.system_prompt = Some(CLARIFY_SYSTEM.to_string());
    opts.max_tool_rounds = 1;
    let messages = vec![ChatMessage::text(
        "user",
        format!("{}\n\n{}", utc_now_context_line(), user_query.trim()),
    )];
    let outcome = complete_with_tools(http, &registry, hooks, guardrails, messages, &opts).await?;
    Ok(outcome.content.unwrap_or_default())
}

/// Runs one chat completion (no tools) that rewrites `user_query` into a research brief.
///
/// `base_options` should be the same API settings you use for the main agent (`base_url`, `api_key`,
/// `model`, `temperature`, …). This call overrides `system_prompt` and uses an empty tool list.
pub async fn expand_user_request_to_research_brief(
    http: &HttpClient,
    hooks: &HookRegistry,
    guardrails: &GuardrailRegistry,
    base_options: &ChatOptions,
    search_config: &SearchConfig,
    user_query: &str,
) -> Result<String, CharlotteError> {
    expand_user_request_to_research_brief_shaped(
        http,
        hooks,
        guardrails,
        base_options,
        search_config,
        user_query,
        None,
    )
    .await
}

/// Expand a user request, using an optional System One task shape for process hints.
pub async fn expand_user_request_to_research_brief_shaped(
    http: &HttpClient,
    hooks: &HookRegistry,
    guardrails: &GuardrailRegistry,
    base_options: &ChatOptions,
    search_config: &SearchConfig,
    user_query: &str,
    shape: Option<BriefTaskShape>,
) -> Result<String, CharlotteError> {
    let registry = ToolRegistry::new();
    let mut opts = base_options.clone();
    opts.system_prompt = Some(BRIEF_EXPANDER_SYSTEM.to_string());
    opts.max_tool_rounds = 4;

    let user_message = brief_expander_user_message(search_config, user_query, shape);
    let messages = vec![ChatMessage::text("user", user_message)];
    let outcome = complete_with_tools(http, &registry, hooks, guardrails, messages, &opts).await?;

    let text = outcome
        .content
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .ok_or(CharlotteError::BriefEmpty)?;

    Ok(text)
}
