use super::system_one::{CrawlAct, StepDecision};
use super::*;

fn input_target(kind: &str) -> RawTarget {
    RawTarget {
        id: "t1".to_string(),
        kind: kind.to_string(),
        label: "Password".to_string(),
        href: None,
        region: "content".to_string(),
        section: "Sign in".to_string(),
        in_viewport: true,
    }
}

fn page(url: &str, kind: &str) -> ObservePage {
    ObservePage {
        title: "Sign in".to_string(),
        url: url.to_string(),
        markdown: "Sign in".to_string(),
        targets: vec![input_target(kind)],
        ..ObservePage::default()
    }
}

fn credential_config() -> AgenticCrawlConfig {
    let mut config = AgenticCrawlConfig::new("https://example.com/login", "sign in");
    config.inputs = vec![CrawlInput::new("password", "marker-password")];
    config.credential_origins = Some(vec!["https://example.com".to_string()]);
    config
}

fn type_decision() -> StepDecision {
    StepDecision {
        keep: false,
        act: CrawlAct::Type,
        target_id: Some("t1".to_string()),
        section_key: None,
        input_name: Some("password".to_string()),
        need_extract: false,
        via_system_one: true,
    }
}

#[test]
fn credential_values_are_removed_from_page_observations() {
    let config = credential_config();
    let mut observed = ObservePage {
        title: "marker-password title".to_string(),
        url: "https://example.com/?value=marker-password".to_string(),
        markdown: "reflected marker-password".to_string(),
        targets: vec![RawTarget {
            label: "marker-password".to_string(),
            href: Some("https://example.com/marker-password".to_string()),
            section: "Account marker-password".to_string(),
            ..input_target("input")
        }],
        ..ObservePage::default()
    };
    redact_credential_values(&config, &mut observed);
    let serialized = serde_json::to_string(&observed).unwrap();
    assert!(!serialized.contains("marker-password"));
    assert!(serialized.contains("[REDACTED]"));
}

#[tokio::test]
async fn credential_navigation_cannot_leave_allowed_origins() {
    let config = credential_config();
    assert!(
        check_nav(
            &config.url_policy,
            &None,
            &config,
            "https://example.com/login",
            "https://wrong.example/login",
        )
        .await
        .is_err()
    );
    assert!(!config.same_origin_only);
}

#[tokio::test]
async fn credential_typing_rechecks_origin_and_target_kind() {
    let config = credential_config();
    let targets = vec![input_target("input")];
    let mut wrong_origin =
        ScriptedPageActor::new(vec![page("https://wrong.example/login", "input")]);
    assert!(
        dispatch_act(
            &mut wrong_origin,
            &type_decision(),
            &config,
            &targets,
            &None,
            "https://example.com/login",
            None,
        )
        .await
        .is_err()
    );
    assert!(
        wrong_origin
            .actions
            .iter()
            .all(|action| !action.starts_with("type:"))
    );

    let button_targets = vec![input_target("button")];
    let mut safe_origin = ScriptedPageActor::new(vec![page("https://example.com/login", "button")]);
    assert!(
        dispatch_act(
            &mut safe_origin,
            &type_decision(),
            &config,
            &button_targets,
            &None,
            "https://example.com/login",
            None,
        )
        .await
        .is_err()
    );
    assert!(
        safe_origin
            .actions
            .iter()
            .all(|action| !action.starts_with("type:"))
    );

    let mut valid = ScriptedPageActor::new(vec![page("https://example.com/login", "input")]);
    let result = dispatch_act(
        &mut valid,
        &type_decision(),
        &config,
        &targets,
        &None,
        "https://example.com/login",
        None,
    )
    .await;
    assert!(result.is_ok());
    assert_eq!(valid.actions, vec!["type_secret:t1"]);
}

#[tokio::test]
async fn credential_sidecar_run_is_rejected_before_spawn() {
    let http = HttpClient::new(superglue::http::ClientConfig::default()).unwrap();
    let error = agentic_crawl_with_sidecar(&credential_config(), &http, None)
        .await
        .unwrap_err();
    assert!(error.to_string().contains("unsupported"));
}
