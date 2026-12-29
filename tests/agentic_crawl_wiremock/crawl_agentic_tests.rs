use super::*;

#[tokio::test]
async fn credential_crawl_redacts_reflected_values_before_system_one_and_result() {
    let mock = MockServer::start().await;
    mount_system_one_sequence(
        &mock,
        &[("done", "no"), ("act", "type"), ("target", "t001")],
    )
    .await;
    mount_system_one_rest(&mock, "done", "yes").await;
    let http = HttpClient::new(ClientConfig::default()).expect("http");
    let llm = mock_llm(&http, mock.uri());
    let mut actor = ScriptedPageActor::new(vec![
        credential_page("https://example.com/login", None, "input"),
        credential_page(
            "https://example.com/account",
            Some("marker-password"),
            "input",
        ),
    ]);
    let mut config = AgenticCrawlConfig::new("https://example.com/login", "sign in");
    config.use_env_system_one = false;
    config.max_steps = 3;
    config.inputs = vec![charlotte::CrawlInput::new("password", "marker-password")];
    config.credential_origins = Some(vec!["https://example.com".to_string()]);

    let output = agentic_crawl(&mut actor, &config, &http, Some(&llm))
        .await
        .expect("crawl");
    assert!(!output.to_string().contains("marker-password"));
    assert!(
        actor
            .actions
            .iter()
            .any(|action| action == "type_secret:t1")
    );
    let requests = mock.received_requests().await.expect("requests");
    assert!(
        requests
            .iter()
            .all(|request| !String::from_utf8_lossy(&request.body).contains("marker-password"))
    );
}

#[tokio::test]
async fn agentic_crawl_system_one_done_yes_keeps_listing_and_stops() {
    let mock = MockServer::start().await;
    mount_system_one_sequence(
        &mock,
        &[
            ("done", "no"),
            ("act", "follow"),
            ("target", "t001"),
            ("done", "yes"),
        ],
    )
    .await;

    let http = HttpClient::new(ClientConfig::default()).expect("http");
    let llm = mock_llm(&http, mock.uri());
    let mut actor = ScriptedPageActor::new(vec![
        page(
            "https://www.craigslist.org/search/area/fresno?cat=sya",
            "fresno computers for sale",
            "Dell laptop",
            "https://www.craigslist.org/view/d/fresno/dell-laptop",
        ),
        ObservePage {
            title: "Dell E7440 laptop 4th Gen i5 - computers".into(),
            url: "https://www.craigslist.org/view/d/fresno/dell-laptop".into(),
            markdown: "Dell E7440 laptop listed today.".into(),
            targets: vec![RawTarget {
                id: "t9".into(),
                kind: "link".into(),
                label: "next ad".into(),
                href: Some("https://www.craigslist.org/view/d/fresno/other".into()),
                ..Default::default()
            }],
            ..Default::default()
        },
    ]);
    let mut cfg = AgenticCrawlConfig::new(
        "https://www.craigslist.org/search/area/fresno?cat=sya",
        "find a current laptop listing",
    );
    cfg.use_env_system_one = false;
    cfg.max_steps = 6;
    cfg.max_pages = 6;

    let out = agentic_crawl(&mut actor, &cfg, &http, Some(&llm))
        .await
        .expect("crawl");
    assert_eq!(out["ok"], json!(true));
    assert_eq!(out["stopped_reason"], json!("system_one_stop"));
    assert_eq!(out["pages_kept"], json!(2));
    let acts: Vec<&str> = out["trace"]
        .as_array()
        .expect("trace")
        .iter()
        .filter_map(|row| row["act"].as_str())
        .collect();
    assert_eq!(acts, vec!["follow", "stop"], "trace: {acts:?}");
    assert_eq!(
        actor
            .actions
            .iter()
            .filter(|a| a.starts_with("follow:"))
            .count(),
        1,
        "must not open another listing after done=yes, actions={:?}",
        actor.actions
    );
}

#[tokio::test]
async fn agentic_crawl_system_one_keeps_going_until_enough_results() {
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
            ("done", "yes"),
        ],
    )
    .await;

    let http = HttpClient::new(ClientConfig::default()).expect("http");
    let llm = mock_llm(&http, mock.uri());
    let mut actor = ScriptedPageActor::new(vec![
        page_two_links(
            "https://www.craigslist.org/search/area/fresno?cat=sya",
            "fresno computers for sale",
            (
                "t1",
                "Dell laptop",
                "https://www.craigslist.org/view/d/fresno/dell",
            ),
            (
                "t2",
                "HP laptop",
                "https://www.craigslist.org/view/d/fresno/hp",
            ),
        ),
        ObservePage {
            title: "Dell laptop".into(),
            url: "https://www.craigslist.org/view/d/fresno/dell".into(),
            markdown: "Dell listing".into(),
            targets: vec![],
            ..Default::default()
        },
        ObservePage {
            title: "HP laptop".into(),
            url: "https://www.craigslist.org/view/d/fresno/hp".into(),
            markdown: "HP listing".into(),
            targets: vec![],
            ..Default::default()
        },
    ]);
    let mut cfg = AgenticCrawlConfig::new(
        "https://www.craigslist.org/search/area/fresno?cat=sya",
        "find 2 current laptop listings",
    );
    cfg.use_env_system_one = false;
    cfg.max_steps = 8;
    cfg.max_pages = 8;

    let out = agentic_crawl(&mut actor, &cfg, &http, Some(&llm))
        .await
        .expect("crawl");
    assert_eq!(out["ok"], json!(true));
    assert_eq!(out["stopped_reason"], json!("system_one_stop"));
    let titles: Vec<&str> = out["pages"]
        .as_array()
        .expect("pages")
        .iter()
        .filter_map(|row| row["title"].as_str())
        .collect();
    assert!(
        titles.contains(&"Dell laptop") && titles.contains(&"HP laptop"),
        "both listings must be kept, pages={titles:?}"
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
async fn agentic_crawl_stops_when_goal_page_reached() {
    let http = HttpClient::new(ClientConfig::default()).expect("http");
    let mut actor = ScriptedPageActor::new(vec![ObservePage {
        title: "Dog food - Wikipedia".into(),
        url: "https://en.wikipedia.org/wiki/Dog_food".into(),
        markdown: "Dog food is food for dogs.".into(),
        targets: vec![RawTarget {
            id: "t1".into(),
            kind: "link".into(),
            label: "Cat food".into(),
            href: Some("https://en.wikipedia.org/wiki/Cat_food".into()),
            ..Default::default()
        }],
        ..Default::default()
    }]);
    let mut cfg = AgenticCrawlConfig::new(
        "https://en.wikipedia.org/wiki/Dog_food",
        "reach Dog food from Sun",
    );
    cfg.use_env_system_one = false;
    cfg.max_steps = 8;
    cfg.max_pages = 8;

    let out = agentic_crawl(&mut actor, &cfg, &http, None)
        .await
        .expect("crawl");
    assert_eq!(out["ok"], json!(true));
    assert_eq!(out["stopped_reason"], json!("goal_reached"));
    assert_eq!(out["pages_kept"], json!(1));
    assert!(
        !actor.actions.iter().any(|a| a.starts_with("follow:")),
        "must not keep walking after the goal page, actions={:?}",
        actor.actions
    );
}

#[tokio::test]
async fn agentic_crawl_extracts_when_system_one_asks() {
    let mock = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/systemone"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_json(system_one_answers(&[("done", "yes"), ("extract", "yes")])),
        )
        .mount(&mock)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_json(chat_completion("Pit bulls are a dog type, not one breed.")),
        )
        .mount(&mock)
        .await;

    let http = HttpClient::new(ClientConfig::default()).expect("http");
    let llm = llm_on_mock(&http, &mock.uri());
    let mut actor = ScriptedPageActor::new(vec![page(
        "https://en.wikipedia.org/wiki/Pit_bull",
        "Pit bull",
        "History",
        "https://en.wikipedia.org/wiki/Bull_and_terrier",
    )]);
    let mut cfg = AgenticCrawlConfig::new(
        "https://en.wikipedia.org/wiki/Pit_bull",
        "why people fear pit bulls",
    );
    cfg.use_env_system_one = false;
    cfg.max_steps = 2;
    cfg.max_pages = 2;

    let out = agentic_crawl(&mut actor, &cfg, &http, Some(&llm))
        .await
        .expect("crawl");
    assert_eq!(out["ok"], json!(true));
    assert_eq!(out["stopped_reason"], json!("system_one_stop"));
    assert_eq!(out["via_system_one"]["extracts"], json!(1));
    assert_eq!(
        out["pages"][0]["extract"]["summary"],
        json!("Pit bulls are a dog type, not one breed.")
    );
    let excerpt = out["pages"][0]["excerpt"].as_str().expect("excerpt");
    assert!(
        excerpt.contains("Pit bull body"),
        "excerpt should be page prose, got {excerpt}"
    );
}

#[tokio::test]
async fn agentic_crawl_uses_extract_schema_without_an_extract_answer() {
    let mock = MockServer::start().await;
    mount_system_one_rest(&mock, "done", "yes").await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_json(chat_completion(r#"{"position":"opposes breed bans"}"#)),
        )
        .mount(&mock)
        .await;

    let http = HttpClient::new(ClientConfig::default()).expect("http");
    let llm = llm_on_mock(&http, &mock.uri());
    let mut actor = ScriptedPageActor::new(vec![page(
        "https://www.aspca.org/position-statement-pit-bulls",
        "ASPCA position",
        "policy",
        "https://www.aspca.org/next",
    )]);
    let mut cfg = AgenticCrawlConfig::new(
        "https://www.aspca.org/position-statement-pit-bulls",
        "ASPCA position on pit bulls",
    );
    cfg.use_env_system_one = false;
    cfg.max_steps = 2;
    cfg.max_pages = 2;
    cfg.extract_schema = Some(json!({
        "type": "object",
        "properties": { "position": { "type": "string" } }
    }));

    let out = agentic_crawl(&mut actor, &cfg, &http, Some(&llm))
        .await
        .expect("crawl");
    assert_eq!(out["via_system_one"]["extracts"], json!(1));
    assert_eq!(
        out["pages"][0]["extract"]["data"]["position"],
        json!("opposes breed bans")
    );
}

#[tokio::test]
#[ignore = "needs Obscura CDP, uv, and browser-use"]
async fn agentic_crawl_live_example_com() {
    let http = HttpClient::new(ClientConfig::default()).expect("http");
    let mut cfg = AgenticCrawlConfig::new("https://example.com/", "read the example page heading");
    cfg.use_env_system_one = true;
    cfg.max_steps = 2;
    cfg.max_pages = 1;
    cfg.same_origin_only = true;
    let out = charlotte::agentic_crawl_with_sidecar(&cfg, &http, None)
        .await
        .expect("live sidecar crawl");
    assert_eq!(out["ok"], json!(true));
    assert!(out["pages_kept"].as_u64().unwrap_or(0) >= 1);
}
