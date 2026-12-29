use super::*;

/// Redacted audit arguments for `agentic_crawl` (omitting `goal`, `input_text`, `inputs`, and `extract_schema`).
#[must_use]
pub fn agentic_audit_arguments(arguments: &Value) -> Value {
    let mut projected = project_keys(
        arguments,
        &[
            "max_pages",
            "max_steps",
            "same_origin_only",
            "respect_robots",
        ],
    );
    if let Some(projected_map) = projected.as_object_mut() {
        if let Some(alias) = arguments
            .get("credential")
            .and_then(Value::as_str)
            .filter(|alias| is_valid_credential_alias(alias))
        {
            projected_map.insert("credential".to_string(), Value::String(alias.to_string()));
        }
        if let Some(origin) = arguments
            .get("seed_url")
            .and_then(Value::as_str)
            .and_then(sanitized_web_origin)
        {
            projected_map.insert("seed_origin".to_string(), Value::String(origin));
        }
    }
    projected
}

/// Extract an ASCII HTTP/HTTPS origin without userinfo, preserving URL origin serialization
/// (including trailing-dot hosts such as `"https://example.com."`).
#[must_use]
pub fn sanitized_web_origin(value: &str) -> Option<String> {
    let parsed = Url::parse(value).ok()?;
    if !matches!(parsed.scheme(), "http" | "https")
        || !parsed.username().is_empty()
        || parsed.password().is_some()
    {
        return None;
    }
    parsed.host_str()?;
    Some(parsed.origin().ascii_serialization())
}

/// Parse and validate a comma-separated host suffix allowlist (at most 32 hosts, no wildcards).
pub fn parse_allowlist(value: &str) -> Result<Vec<String>, &'static str> {
    let mut hosts = Vec::new();
    for raw in value.split(',') {
        let host = raw.trim().trim_start_matches('.').to_ascii_lowercase();
        if host.is_empty() {
            continue;
        }
        if hosts.len() >= 32
            || host.len() > 253
            || host.starts_with('-')
            || host.ends_with('-')
            || host.chars().any(|character| {
                !character.is_ascii_alphanumeric() && character != '.' && character != '-'
            })
        {
            return Err("Charlotte host allow-list is invalid");
        }
        if !hosts.contains(&host) {
            hosts.push(host);
        }
    }
    Ok(hosts)
}

/// Read an optional environment variable bounded by byte length and free of control characters.
pub fn bounded_environment(name: &str, max_bytes: usize) -> Result<Option<String>, &'static str> {
    match std::env::var(name) {
        Ok(value) if value.trim().is_empty() => Ok(None),
        Ok(value) if value.len() <= max_bytes && !value.chars().any(char::is_control) => {
            Ok(Some(value))
        }
        Ok(_) => Err("Charlotte environment setting is invalid"),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(std::env::VarError::NotUnicode(_)) => Err("Charlotte environment setting is invalid"),
    }
}

/// Load the optional [`Lockbox`] configured by `CHARLOTTE_CREDENTIALS_FILE` using [`OnePasswordCli`].
pub fn load_lockbox() -> Result<Option<Arc<Lockbox>>, &'static str> {
    let Some(path) = bounded_environment("CHARLOTTE_CREDENTIALS_FILE", 4_096)? else {
        return Ok(None);
    };
    let path = PathBuf::from(path);
    load_lockbox_from_path(&path).map(Some)
}

/// Load a [`Lockbox`] from `path` registered with the default [`OnePasswordCli`] provider.
pub fn load_lockbox_from_path(path: &Path) -> Result<Arc<Lockbox>, &'static str> {
    let mut providers = ProviderRegistry::new();
    providers
        .register(Arc::new(OnePasswordCli::default()))
        .map_err(|_| "Charlotte credential provider is unavailable")?;
    let lockbox =
        Lockbox::load(path, providers).map_err(|_| "Charlotte credential profiles are invalid")?;
    Ok(Arc::new(lockbox))
}

/// Resolve an origin-bound [`Lockbox`] credential profile with [`CredentialScope::All`].
///
/// All [`lockbox::LockboxError`] details are redacted to `"credential_unavailable"`.
pub async fn resolve_lockbox_credential(
    lockbox: Option<&Lockbox>,
    alias: &str,
    seed_url: &str,
) -> Result<ResolvedCredential, ToolInvokeError> {
    resolve_scoped_credential(lockbox, &CredentialScope::All, alias, seed_url).await
}

/// Resolve an origin-bound [`Lockbox`] credential profile gated by `scope`.
///
/// Checks `scope` before calling [`Lockbox::resolve`] and redacts all failure details
/// to `"credential_unavailable"`.
pub async fn resolve_scoped_credential(
    lockbox: Option<&Lockbox>,
    scope: &CredentialScope,
    alias: &str,
    seed_url: &str,
) -> Result<ResolvedCredential, ToolInvokeError> {
    if !scope.allows(alias) {
        return Err(credential_unavailable());
    }
    let lockbox = lockbox.ok_or_else(credential_unavailable)?;
    let requested_origin = sanitized_web_origin(seed_url).ok_or_else(credential_unavailable)?;
    let resolved = lockbox
        .resolve(alias, seed_url)
        .await
        .map_err(|_| credential_unavailable())?;
    Ok(ResolvedCredential {
        origins: vec![requested_origin],
        inputs: resolved
            .fields
            .into_iter()
            .map(|(name, value)| {
                CrawlInput::new(name.to_string(), value.expose_secret().to_string())
            })
            .collect(),
    })
}

/// Build the Charlotte system-prompt block listing only credential aliases permitted by `scope`.
#[must_use]
pub fn ready_prompt(lockbox: Option<&Lockbox>, scope: &CredentialScope) -> String {
    let mut prompt = READY_PROMPT.to_string();
    let Some(lockbox) = lockbox else {
        return prompt;
    };
    let aliases: Vec<_> = lockbox
        .aliases()
        .into_iter()
        .filter(|summary| !summary.origins.is_empty() && scope.allows(summary.alias.as_str()))
        .collect();
    if aliases.is_empty() {
        return prompt;
    }
    prompt.push_str("\n- Available credential profiles:");
    for summary in aliases {
        prompt.push_str("\n  - `");
        prompt.push_str(summary.alias.as_str());
        prompt.push_str("`: ");
        for (index, origin) in summary.origins.iter().enumerate() {
            if index > 0 {
                prompt.push_str(", ");
            }
            prompt.push_str(origin.as_str());
        }
    }
    prompt
}

pub(super) fn is_valid_credential_alias(alias: &str) -> bool {
    !alias.is_empty()
        && alias.len() <= MAX_CREDENTIAL_ALIAS_BYTES
        && alias
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-')
}

pub(super) fn project_keys(arguments: &Value, keys: &[&str]) -> Value {
    let mut projected = serde_json::Map::new();
    if let Some(arguments) = arguments.as_object() {
        for key in keys {
            if let Some(value) = arguments.get(*key) {
                projected.insert((*key).to_string(), value.clone());
            }
        }
    }
    Value::Object(projected)
}

pub(super) fn credential_unavailable() -> ToolInvokeError {
    ToolInvokeError::handler(
        "credentials are unavailable",
        Some("credential_unavailable".to_string()),
    )
}

pub(super) fn sanitize_error_reason(reason: &str) -> String {
    let trimmed = reason.trim();
    if trimmed.is_empty() || trimmed.len() > 256 || trimmed.chars().any(char::is_control) {
        "tool call blocked by host approval".to_string()
    } else {
        trimmed.to_string()
    }
}
