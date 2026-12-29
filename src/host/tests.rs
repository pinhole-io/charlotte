use std::fs;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use lockbox::MemoryProvider;
use serde_json::json;

use super::*;

fn test_lockbox() -> (PathBuf, Arc<Lockbox>, MemoryProvider) {
    static NEXT: AtomicUsize = AtomicUsize::new(0);

    let directory = std::env::temp_dir().join(format!(
        "charlotte-host-lockbox-test-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    assert!(fs::create_dir_all(&directory).is_ok());
    let path = directory.join("credentials.toml");
    assert!(
        fs::write(
            &path,
            r#"
[[profile]]
alias = "github"
provider = "onepassword"
origins = ["https://github.com", "https://gist.github.com"]
[profile.fields]
password = "gh-password-ref"
username = "gh-username-ref"

[[profile]]
alias = "stripe"
provider = "onepassword"
origins = ["https://dashboard.stripe.com"]
[profile.fields]
password = "stripe-password-ref"
username = "stripe-username-ref"
"#,
        )
        .is_ok()
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert!(fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).is_ok());
    }
    let provider = MemoryProvider::new();
    provider.insert("gh-password-ref", "marker-gh-pass");
    provider.insert("gh-username-ref", "marker-gh-user");
    provider.insert("stripe-password-ref", "marker-stripe-pass");
    provider.insert("stripe-username-ref", "marker-stripe-user");
    let mut providers = ProviderRegistry::new();
    assert!(providers.register(Arc::new(provider.clone())).is_ok());
    let lockbox = Lockbox::load(&path, providers).expect("load test lockbox");
    (directory, Arc::new(lockbox), provider)
}

struct RecordingTool {
    name: &'static str,
    calls: AtomicUsize,
    available: AtomicBool,
}

impl RecordingTool {
    fn new(name: &'static str) -> Arc<Self> {
        Arc::new(Self {
            name,
            calls: AtomicUsize::new(0),
            available: AtomicBool::new(true),
        })
    }

    fn call_count(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

#[async_trait]
impl Tool for RecordingTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec::new(self.name, json!({"type": "object"}))
    }

    fn is_available(&self) -> bool {
        self.available.load(Ordering::Acquire)
    }

    async fn call(&self, _arguments: Value) -> Result<Value, ToolInvokeError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Ok(json!({"ok": true}))
    }
}

struct RecordingApproval {
    decision: Result<bool, String>,
    requests: Mutex<Vec<HostApprovalRequest>>,
}

impl RecordingApproval {
    fn new(decision: Result<bool, String>) -> Arc<Self> {
        Arc::new(Self {
            decision,
            requests: Mutex::new(Vec::new()),
        })
    }

    fn recorded(&self) -> Vec<HostApprovalRequest> {
        self.requests.lock().expect("requests lock").clone()
    }
}

#[async_trait]
impl HostApproval for RecordingApproval {
    async fn approve(&self, request: HostApprovalRequest) -> Result<bool, String> {
        self.requests.lock().expect("requests lock").push(request);
        self.decision.clone()
    }
}

#[test]
fn selected_tools_exposes_search_fetch_and_agentic_crawl() {
    let names: Vec<_> = SELECTED_TOOLS.iter().map(|tool| tool.name()).collect();
    assert_eq!(names, vec!["web_search", "fetch", "agentic_crawl"]);
}

#[test]
fn allowlist_scope_filters_ready_prompt_aliases() {
    let (directory, lockbox, _) = test_lockbox();

    let all_prompt = ready_prompt(Some(&lockbox), &CredentialScope::All);
    assert!(all_prompt.contains("`github`: https://gist.github.com, https://github.com"));
    assert!(all_prompt.contains("`stripe`: https://dashboard.stripe.com"));
    assert!(!all_prompt.contains("gh-password-ref"));
    assert!(!all_prompt.contains("onepassword"));

    let github_only = CredentialScope::from_aliases(["github"]);
    let scoped_prompt = ready_prompt(Some(&lockbox), &github_only);
    assert!(scoped_prompt.contains("`github`: https://gist.github.com, https://github.com"));
    assert!(!scoped_prompt.contains("stripe"));
    assert!(!scoped_prompt.contains("dashboard.stripe.com"));

    let empty_prompt = ready_prompt(Some(&lockbox), &CredentialScope::none());
    assert_eq!(empty_prompt, READY_PROMPT);
    assert!(!empty_prompt.contains("Available credential profiles"));

    let _ = fs::remove_dir_all(directory);
}

#[tokio::test]
async fn scoped_credential_rejects_unassigned_alias_before_reading_provider() {
    let (directory, lockbox, provider) = test_lockbox();
    let github_only = CredentialScope::from_aliases(["github"]);

    let denied = resolve_scoped_credential(
        Some(&lockbox),
        &github_only,
        "stripe",
        "https://dashboard.stripe.com/login",
    )
    .await
    .expect_err("unassigned alias must fail");
    match denied {
        ToolInvokeError::HandlerFailed { message, code } => {
            assert_eq!(message, "credentials are unavailable");
            assert_eq!(code.as_deref(), Some("credential_unavailable"));
        }
        other => panic!("unexpected error: {other}"),
    }
    assert_eq!(provider.read_count(), 0);

    let allowed = resolve_scoped_credential(
        Some(&lockbox),
        &github_only,
        "github",
        "https://github.com./login",
    )
    .await
    .expect("assigned alias resolves on trailing-dot origin");
    assert_eq!(allowed.origins, vec!["https://github.com."]);
    assert_eq!(allowed.inputs.len(), 2);
    let debug = format!("{allowed:?}");
    assert!(!debug.contains("marker-gh-pass"));
    assert!(!debug.contains("marker-gh-user"));
    assert_eq!(provider.read_count(), 2);

    let wrong_origin =
        resolve_lockbox_credential(Some(&lockbox), "github", "https://evil.example/login")
            .await
            .expect_err("wrong origin must fail");
    assert!(matches!(
        wrong_origin,
        ToolInvokeError::HandlerFailed { ref code, .. }
            if code.as_deref() == Some("credential_unavailable")
    ));
    assert_eq!(provider.read_count(), 2);

    let _ = fs::remove_dir_all(directory);
}

#[test]
fn agentic_approval_resource_handles_public_trailing_dot_credential_and_invalid_urls() {
    assert_eq!(
        agentic_approval_resource(&json!({
            "seed_url": "https://example.com/private?token=marker"
        })),
        "https://example.com"
    );
    assert_eq!(
        agentic_approval_resource(&json!({
            "seed_url": "https://example.com./login?token=marker"
        })),
        "https://example.com."
    );
    assert_eq!(
        agentic_approval_resource(&json!({
            "seed_url": "https://github.com/login?token=marker",
            "credential": "github"
        })),
        "credential://github/https://github.com"
    );
    assert_eq!(
        agentic_approval_resource(&json!({
            "seed_url": "https://github.com/login",
            "credential": "Invalid_Alias!"
        })),
        "credential://invalid"
    );
    assert_eq!(
        agentic_approval_resource(&json!({
            "seed_url": "ftp://example.com/file"
        })),
        "tool://default"
    );
    assert_eq!(
        agentic_approval_resource(&json!({
            "seed_url": "https://user:secret@example.com/path"
        })),
        "tool://default"
    );
    assert_eq!(
        agentic_approval_resource(&json!({"seed_url": "not a url"})),
        "tool://default"
    );
}

#[test]
fn audit_argument_projectors_strip_queries_goals_inputs_and_schemas() {
    assert_eq!(
        web_search_approval_resource(&json!({"query": "marker-query"})),
        "search://public-web"
    );
    let search_audit = web_search_audit_arguments(&json!({
        "query": "marker-secret-query",
        "max_results": 5
    }));
    assert_eq!(search_audit, json!({"max_results": 5}));
    assert!(!search_audit.to_string().contains("marker"));

    assert_eq!(
        fetch_approval_resource(&json!({"url": "https://example.com/path?token=marker"})),
        "search://public-web"
    );
    let fetch_audit = fetch_audit_arguments(&json!({
        "url": "https://example.com/secret-path?token=marker#frag"
    }));
    assert_eq!(fetch_audit, json!({"host": "example.com"}));
    assert!(!fetch_audit.to_string().contains("marker"));
    assert!(!fetch_audit.to_string().contains("secret-path"));

    let crawl_audit = agentic_audit_arguments(&json!({
        "seed_url": "https://github.com/login?token=marker-token",
        "goal": "marker-goal",
        "input_text": "marker-input-text",
        "inputs": {"password": "marker-password"},
        "extract_schema": {"properties": {"secret": {"description": "marker-schema"}}},
        "credential": "github",
        "max_pages": 4,
        "max_steps": 12,
        "same_origin_only": true,
        "respect_robots": true
    }));
    assert_eq!(
        crawl_audit,
        json!({
            "max_pages": 4,
            "max_steps": 12,
            "same_origin_only": true,
            "respect_robots": true,
            "credential": "github",
            "seed_origin": "https://github.com"
        })
    );
    assert!(!crawl_audit.to_string().contains("marker"));

    let invalid_cred_audit = agentic_audit_arguments(&json!({
        "seed_url": "https://github.com/login",
        "goal": "sign in",
        "credential": "MarkerSecretStuffedIntoAlias!"
    }));
    assert!(!invalid_cred_audit.to_string().contains("MarkerSecret"));
}

#[test]
fn parse_allowlist_validates_and_normalizes_hosts() {
    assert_eq!(
        parse_allowlist(" .Example.COM , docs.example.com, example.com ").unwrap(),
        vec!["example.com".to_string(), "docs.example.com".to_string()]
    );
    assert!(parse_allowlist("*.example.com").is_err());
    assert!(parse_allowlist("-bad.example.com").is_err());
    assert!(parse_allowlist(&"a".repeat(254)).is_err());
}

#[tokio::test]
async fn gated_tool_preflight_rejects_unassigned_or_mismatched_credential_without_prompting() {
    let (directory, lockbox, provider) = test_lockbox();
    let inner = RecordingTool::new("agentic_crawl");
    let approval = RecordingApproval::new(Ok(true));
    let gated = GatedCharlotteTool::new(
        Arc::clone(&inner) as Arc<dyn Tool>,
        Arc::clone(&approval) as Arc<dyn HostApproval>,
        Some(Arc::clone(&lockbox)),
        CredentialScope::from_aliases(["github"]),
    );

    let unauthorized = gated
        .call(json!({
            "seed_url": "https://dashboard.stripe.com/login",
            "goal": "check payouts",
            "credential": "stripe"
        }))
        .await
        .expect_err("unassigned alias must fail preflight");
    assert!(matches!(
        unauthorized,
        ToolInvokeError::HandlerFailed { ref code, .. }
            if code.as_deref() == Some("credential_unavailable")
    ));
    assert!(approval.recorded().is_empty());
    assert_eq!(inner.call_count(), 0);
    assert_eq!(provider.read_count(), 0);

    let hallucinated = gated
        .call(json!({
            "seed_url": "https://github.com/login",
            "goal": "sign in",
            "credential": "nonexistent-profile"
        }))
        .await
        .expect_err("unknown alias must fail preflight");
    assert!(matches!(
        hallucinated,
        ToolInvokeError::HandlerFailed { ref code, .. }
            if code.as_deref() == Some("credential_unavailable")
    ));
    assert!(approval.recorded().is_empty());
    assert_eq!(inner.call_count(), 0);

    let wrong_origin = gated
        .call(json!({
            "seed_url": "https://evil.example/login",
            "goal": "sign in",
            "credential": "github"
        }))
        .await
        .expect_err("wrong origin must fail preflight");
    assert!(matches!(
        wrong_origin,
        ToolInvokeError::HandlerFailed { ref code, .. }
            if code.as_deref() == Some("credential_unavailable")
    ));
    assert!(approval.recorded().is_empty());
    assert_eq!(inner.call_count(), 0);

    let _ = fs::remove_dir_all(directory);
}

#[tokio::test]
async fn gated_tool_enforces_host_approval_allow_and_deny_before_execution() {
    let (directory, lockbox, _) = test_lockbox();
    let inner = RecordingTool::new("agentic_crawl");
    let allow = RecordingApproval::new(Ok(true));
    let gated_allow = GatedCharlotteTool::new(
        Arc::clone(&inner) as Arc<dyn Tool>,
        Arc::clone(&allow) as Arc<dyn HostApproval>,
        Some(Arc::clone(&lockbox)),
        CredentialScope::from_aliases(["github"]),
    );

    let ok = gated_allow
        .call(json!({
            "seed_url": "https://github.com/login?token=marker",
            "goal": "marker-goal",
            "credential": "github",
            "max_pages": 3
        }))
        .await
        .expect("approved call succeeds");
    assert_eq!(ok, json!({"ok": true}));
    assert_eq!(inner.call_count(), 1);
    let recorded = allow.recorded();
    assert_eq!(recorded.len(), 1);
    assert_eq!(recorded[0].tool_name, "agentic_crawl");
    assert_eq!(
        recorded[0].resource,
        "credential://github/https://github.com"
    );
    assert!(recorded[0].requires_exact_rule);
    assert_eq!(recorded[0].detail, Some(AGENTIC_CRAWL_APPROVAL_DETAIL));
    assert!(!recorded[0].audit_arguments.to_string().contains("marker"));

    let deny = RecordingApproval::new(Ok(false));
    let gated_deny = GatedCharlotteTool::new(
        Arc::clone(&inner) as Arc<dyn Tool>,
        Arc::clone(&deny) as Arc<dyn HostApproval>,
        Some(Arc::clone(&lockbox)),
        CredentialScope::from_aliases(["github"]),
    );
    let denied = gated_deny
        .call(json!({
            "seed_url": "https://github.com/login",
            "goal": "sign in",
            "credential": "github"
        }))
        .await
        .expect_err("denied approval must block execution");
    assert!(matches!(
        denied,
        ToolInvokeError::HandlerFailed { ref code, .. }
            if code.as_deref() == Some("approval")
    ));
    assert_eq!(inner.call_count(), 1);
    assert_eq!(deny.recorded().len(), 1);

    let err_approval = RecordingApproval::new(Err("unattended rule missing".to_string()));
    let fetch_inner = RecordingTool::new("fetch");
    let gated_fetch = GatedCharlotteTool::new(
        Arc::clone(&fetch_inner) as Arc<dyn Tool>,
        Arc::clone(&err_approval) as Arc<dyn HostApproval>,
        None,
        CredentialScope::none(),
    );
    let blocked = gated_fetch
        .call(json!({"url": "https://example.com/docs?secret=marker"}))
        .await
        .expect_err("errored approval must block execution");
    match blocked {
        ToolInvokeError::HandlerFailed { message, code } => {
            assert_eq!(message, "unattended rule missing");
            assert_eq!(code.as_deref(), Some("approval"));
        }
        other => panic!("unexpected error: {other}"),
    }
    assert_eq!(fetch_inner.call_count(), 0);
    let fetch_requests = err_approval.recorded();
    assert_eq!(fetch_requests.len(), 1);
    assert_eq!(fetch_requests[0].resource, "search://public-web");
    assert_eq!(
        fetch_requests[0].audit_arguments,
        json!({"host": "example.com"})
    );

    let _ = fs::remove_dir_all(directory);
}
