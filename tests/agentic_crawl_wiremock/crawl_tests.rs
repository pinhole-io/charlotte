use super::*;

#[tokio::test]
async fn agentic_crawl_system_one_scroll_then_stop() {
    let mock = MockServer::start().await;
    mount_system_one_sequence(&mock, &[("done", "no"), ("act", "scroll_down")]).await;
    mount_system_one_rest(&mock, "done", "yes").await;

    let http = HttpClient::new(ClientConfig::default()).expect("http");
    let mut creds = ProviderCredentials::new();
    creds.insert_key(ProviderId::TypeSafe, "ts-test");
    creds.insert_base_url(ProviderId::TypeSafe, mock.uri());
    let llm = AgenticLlm {
        http: http.clone(),
        hooks: Arc::new(HookRegistry::new()),
        guardrails: Arc::new(GuardrailRegistry::new()),
        options: ChatOptions {
            api_key: secrecy::SecretString::from("sk-test"),
            model: "mock".into(),
            provider_credentials: Some(Arc::new(creds)),
            ..Default::default()
        },
    };

    let mut long_page = page(
        "https://example.com/",
        "Home",
        "Docs",
        "https://example.com/docs",
    );
    long_page.scroll_y = 0;
    long_page.viewport_h = 800;
    long_page.scroll_height = 4000;
    long_page.at_top = true;
    long_page.at_bottom = false;
    let mut actor = ScriptedPageActor::new(vec![long_page]);
    let mut cfg = AgenticCrawlConfig::new("https://example.com/", "docs coverage");
    cfg.use_env_system_one = false;
    cfg.max_steps = 4;
    cfg.max_pages = 4;

    let out = agentic_crawl(&mut actor, &cfg, &http, Some(&llm))
        .await
        .expect("crawl");
    assert_eq!(out["ok"], json!(true));
    assert!(
        actor.actions.iter().any(|a| a == "scroll:600"),
        "expected scroll, got {:?}",
        actor.actions
    );
    assert_eq!(out["stopped_reason"], json!("system_one_stop"));
}

#[tokio::test]
async fn agentic_crawl_stops_before_repeating_an_action_from_the_same_page_state() {
    let mock = MockServer::start().await;
    mount_system_one_sequence(
        &mock,
        &[
            ("done", "no"),
            ("act", "scroll_down"),
            ("done", "no"),
            ("act", "scroll_down"),
            ("done", "no"),
            ("act", "scroll_down"),
            ("done", "no"),
            ("act", "scroll_down"),
        ],
    )
    .await;

    let http = HttpClient::new(ClientConfig::default()).expect("http");
    let llm = mock_llm(&http, mock.uri());
    let mut long_page = page(
        "https://example.com/",
        "Home",
        "Docs",
        "https://example.com/docs",
    );
    long_page.scroll_y = 0;
    long_page.viewport_h = 800;
    long_page.scroll_height = 4000;
    long_page.at_top = true;
    long_page.at_bottom = false;
    let mut actor = ScriptedPageActor::new(vec![long_page]);
    let mut cfg = AgenticCrawlConfig::new("https://example.com/", "find the docs");
    cfg.use_env_system_one = false;
    cfg.max_steps = 4;
    cfg.max_pages = 4;

    let out = agentic_crawl(&mut actor, &cfg, &http, Some(&llm))
        .await
        .expect("crawl");
    assert_eq!(out["stopped_reason"], json!("repeated_action"));
    assert_eq!(
        actor.actions.iter().filter(|a| *a == "scroll:600").count(),
        1,
        "the repeated action must not reach the actor: {:?}",
        actor.actions
    );
}

/// On the seed page the trail has no earlier entry, so `back` is not on the menu
/// and an answer of `back` cannot dispatch. The old code looped on it forever.
#[tokio::test]
async fn agentic_crawl_rejects_back_on_the_seed_page() {
    let mock = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/systemone"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "model": "jev-latest",
            "answers": {
                "act": {
                    "type": "choice",
                    "choice": "back",
                    "probabilities": {},
                    "confidence": 0.99
                }
            },
            "usage": { "input_tokens": 8, "output_tokens": 2 }
        })))
        .mount(&mock)
        .await;

    let http = HttpClient::new(ClientConfig::default()).expect("http");
    let mut creds = ProviderCredentials::new();
    creds.insert_key(ProviderId::TypeSafe, "ts-test");
    creds.insert_base_url(ProviderId::TypeSafe, mock.uri());
    let llm = AgenticLlm {
        http: http.clone(),
        hooks: Arc::new(HookRegistry::new()),
        guardrails: Arc::new(GuardrailRegistry::new()),
        options: ChatOptions {
            api_key: secrecy::SecretString::from("sk-test"),
            model: "mock".into(),
            provider_credentials: Some(Arc::new(creds)),
            ..Default::default()
        },
    };

    let mut actor = ScriptedPageActor::new(vec![page(
        "https://example.com/",
        "Home",
        "Guide",
        "https://example.com/guide",
    )]);
    let mut cfg = AgenticCrawlConfig::new("https://example.com/", "find the changelog");
    cfg.use_env_system_one = false;
    cfg.max_steps = 6;
    cfg.max_pages = 6;

    let out = agentic_crawl(&mut actor, &cfg, &http, Some(&llm))
        .await
        .expect("crawl");
    assert_eq!(out["stopped_reason"], json!("system_one_unavailable"));
    assert!(
        !actor
            .actions
            .iter()
            .any(|a| a.starts_with("navigate:https") && a != "navigate:https://example.com/"),
        "back must not navigate off the trail, got {:?}",
        actor.actions
    );
}

/// A dead end is recoverable: System One follows a link, then walks the trail back.
#[tokio::test]
async fn agentic_crawl_system_one_back_returns_to_the_previous_page() {
    let mock = MockServer::start().await;
    mount_system_one_sequence(
        &mock,
        &[
            ("done", "no"),
            ("act", "follow"),
            ("target", "t001"),
            ("done", "no"),
            ("act", "back"),
            ("done", "no"),
            ("act", "stop"),
        ],
    )
    .await;

    let http = HttpClient::new(ClientConfig::default()).expect("http");
    let mut creds = ProviderCredentials::new();
    creds.insert_key(ProviderId::TypeSafe, "ts-test");
    creds.insert_base_url(ProviderId::TypeSafe, mock.uri());
    let llm = AgenticLlm {
        http: http.clone(),
        hooks: Arc::new(HookRegistry::new()),
        guardrails: Arc::new(GuardrailRegistry::new()),
        options: ChatOptions {
            api_key: secrecy::SecretString::from("sk-test"),
            model: "mock".into(),
            provider_credentials: Some(Arc::new(creds)),
            ..Default::default()
        },
    };

    let mut actor = ScriptedPageActor::new(vec![
        page(
            "https://example.com/",
            "Home",
            "Guide",
            "https://example.com/guide",
        ),
        page(
            "https://example.com/guide",
            "Guide",
            "Home",
            "https://example.com/",
        ),
    ]);
    let mut cfg = AgenticCrawlConfig::new("https://example.com/", "find the changelog");
    cfg.use_env_system_one = false;
    cfg.max_steps = 4;
    cfg.max_pages = 4;

    let out = agentic_crawl(&mut actor, &cfg, &http, Some(&llm))
        .await
        .expect("crawl");
    assert_eq!(out["ok"], json!(true));
    assert_eq!(out["stopped_reason"], json!("system_one_stop"));
    assert!(
        actor
            .actions
            .iter()
            .rev()
            .any(|a| a == "navigate:https://example.com/"),
        "expected back to navigate to the previous trail page, got {:?}",
        actor.actions
    );
    let acts: Vec<&str> = out["trace"]
        .as_array()
        .expect("trace")
        .iter()
        .filter_map(|row| row["act"].as_str())
        .collect();
    assert_eq!(acts, vec!["follow", "back", "stop"], "trace: {acts:?}");
}

/// After follow + back, the opened href is gone from this page's menu.
/// A second follow must take the remaining link.
#[tokio::test]
async fn agentic_crawl_second_follow_from_a_page_cannot_reuse_the_first_href() {
    let mock = MockServer::start().await;
    mount_system_one_sequence(
        &mock,
        &[
            ("done", "no"),
            ("act", "follow"),
            ("target", "t001"),
            ("done", "no"),
            ("act", "back"),
            ("done", "no"),
            ("act", "follow"),
            ("target", "t001"),
            ("done", "no"),
            ("act", "stop"),
        ],
    )
    .await;

    let http = HttpClient::new(ClientConfig::default()).expect("http");
    let mut creds = ProviderCredentials::new();
    creds.insert_key(ProviderId::TypeSafe, "ts-test");
    creds.insert_base_url(ProviderId::TypeSafe, mock.uri());
    let llm = AgenticLlm {
        http: http.clone(),
        hooks: Arc::new(HookRegistry::new()),
        guardrails: Arc::new(GuardrailRegistry::new()),
        options: ChatOptions {
            api_key: secrecy::SecretString::from("sk-test"),
            model: "mock".into(),
            provider_credentials: Some(Arc::new(creds)),
            ..Default::default()
        },
    };

    let mut actor = ScriptedPageActor::new(vec![
        page_two_links(
            "https://example.com/",
            "Home",
            ("t1", "tools", "https://example.com/tools"),
            ("t2", "computers", "https://example.com/computers"),
        ),
        page(
            "https://example.com/tools",
            "Tools",
            "Home",
            "https://example.com/",
        ),
        page(
            "https://example.com/computers",
            "Computers",
            "Home",
            "https://example.com/",
        ),
    ]);
    let mut cfg = AgenticCrawlConfig::new("https://example.com/", "find a laptop listing");
    cfg.use_env_system_one = false;
    cfg.max_steps = 6;
    cfg.max_pages = 6;

    let out = agentic_crawl(&mut actor, &cfg, &http, Some(&llm))
        .await
        .expect("crawl");
    assert_eq!(out["ok"], json!(true));
    let follows: Vec<&String> = actor
        .actions
        .iter()
        .filter(|a| a.starts_with("follow:"))
        .collect();
    assert_eq!(
        follows,
        vec![&"follow:t1".to_string(), &"follow:t2".to_string()],
        "second follow must take the remaining link, got {:?}",
        actor.actions
    );
    let acts: Vec<&str> = out["trace"]
        .as_array()
        .expect("trace")
        .iter()
        .filter_map(|row| row["act"].as_str())
        .collect();
    assert_eq!(
        acts,
        vec!["follow", "back", "follow", "stop"],
        "trace: {acts:?}"
    );
}

#[tokio::test]
async fn credential_crawl_stops_after_javascript_navigation_leaves_origin() {
    let mock = MockServer::start().await;
    mount_system_one_sequence(
        &mock,
        &[("done", "no"), ("act", "click"), ("target", "t001")],
    )
    .await;
    let http = HttpClient::new(ClientConfig::default()).expect("http");
    let llm = mock_llm(&http, mock.uri());
    let mut actor = ScriptedPageActor::new(vec![
        credential_page("https://example.com/login", None, "button"),
        credential_page("https://wrong.example/collect", None, "input"),
    ]);
    let mut config = AgenticCrawlConfig::new("https://example.com/login", "sign in");
    config.use_env_system_one = false;
    config.max_steps = 3;
    config.inputs = vec![charlotte::CrawlInput::new("password", "marker-password")];
    config.credential_origins = Some(vec!["https://example.com".to_string()]);

    let output = agentic_crawl(&mut actor, &config, &http, Some(&llm))
        .await
        .expect("crawl");
    assert_eq!(output["stopped_reason"], "credential_origin_left");
    assert!(!output.to_string().contains("wrong.example"));
    assert!(
        actor
            .actions
            .iter()
            .all(|action| !action.starts_with("type_secret:"))
    );
}
