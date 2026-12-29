//! System One–guided crawl against Wiremock + a scripted page actor (no Chrome, no TypeSafe).

use std::sync::Arc;

use charlotte::{
    AgenticCrawlConfig, AgenticLlm, ObservePage, RawTarget, ScriptedPageActor, agentic_crawl,
};
use serde_json::json;
use superglue::chat::ChatOptions;
use superglue::guardrails::GuardrailRegistry;
use superglue::hooks::HookRegistry;
use superglue::http::{ClientConfig, HttpClient};
use superglue::providers::{ProviderCredentials, ProviderId};
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

mod crawl_agentic_tests;
mod crawl_tests;

fn system_one_answer(id: &str, choice: &str) -> serde_json::Value {
    system_one_answers(&[(id, choice)])
}

fn system_one_answers(pairs: &[(&str, &str)]) -> serde_json::Value {
    let mut answers = serde_json::Map::new();
    for (id, choice) in pairs {
        answers.insert(
            (*id).to_string(),
            json!({
                "type": "choice",
                "choice": choice,
                "probabilities": {},
                "confidence": 0.9
            }),
        );
    }
    json!({
        "model": "jev-latest",
        "answers": answers,
        "usage": { "input_tokens": 8, "output_tokens": 2 }
    })
}

fn chat_completion(content: &str) -> serde_json::Value {
    json!({
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "model": "mock",
        "choices": [{
            "index": 0,
            "message": { "role": "assistant", "content": content },
            "finish_reason": "stop"
        }],
        "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30}
    })
}

fn llm_on_mock(http: &HttpClient, mock_uri: &str) -> AgenticLlm {
    let mut creds = ProviderCredentials::new();
    creds.insert_key(ProviderId::TypeSafe, "ts-test");
    creds.insert_base_url(ProviderId::TypeSafe, mock_uri);
    creds.insert_key(ProviderId::OpenAi, "sk-test");
    creds.insert_base_url(ProviderId::OpenAi, mock_uri);
    AgenticLlm {
        http: http.clone(),
        hooks: Arc::new(HookRegistry::new()),
        guardrails: Arc::new(GuardrailRegistry::new()),
        options: ChatOptions {
            api_key: secrecy::SecretString::from("sk-test"),
            model: "mock".into(),
            base_url: mock_uri.to_string(),
            provider_credentials: Some(Arc::new(creds)),
            ..Default::default()
        },
    }
}

async fn mount_system_one_once(mock: &MockServer, id: &str, choice: &str) {
    Mock::given(method("POST"))
        .and(path("/v1/systemone"))
        .respond_with(ResponseTemplate::new(200).set_body_json(system_one_answer(id, choice)))
        .up_to_n_times(1)
        .mount(mock)
        .await;
}

async fn mount_system_one_sequence(mock: &MockServer, pairs: &[(&str, &str)]) {
    for (id, choice) in pairs {
        mount_system_one_once(mock, id, choice).await;
    }
}

fn mock_llm(http: &HttpClient, mock_uri: String) -> AgenticLlm {
    let mut creds = ProviderCredentials::new();
    creds.insert_key(ProviderId::TypeSafe, "ts-test");
    creds.insert_base_url(ProviderId::TypeSafe, mock_uri);
    AgenticLlm {
        http: http.clone(),
        hooks: Arc::new(HookRegistry::new()),
        guardrails: Arc::new(GuardrailRegistry::new()),
        options: ChatOptions {
            api_key: secrecy::SecretString::from("sk-test"),
            model: "mock".into(),
            provider_credentials: Some(Arc::new(creds)),
            ..Default::default()
        },
    }
}

async fn mount_system_one_rest(mock: &MockServer, id: &str, choice: &str) {
    Mock::given(method("POST"))
        .and(path("/v1/systemone"))
        .respond_with(ResponseTemplate::new(200).set_body_json(system_one_answer(id, choice)))
        .mount(mock)
        .await;
}

fn page(url: &str, title: &str, label: &str, href: &str) -> ObservePage {
    ObservePage {
        title: title.into(),
        url: url.into(),
        markdown: format!("{title} body about rust docs"),
        targets: vec![RawTarget {
            id: "t1".into(),
            kind: "link".into(),
            label: label.into(),
            href: Some(href.into()),
            ..Default::default()
        }],
        ..Default::default()
    }
}

fn page_two_links(
    url: &str,
    title: &str,
    first: (&str, &str, &str),
    second: (&str, &str, &str),
) -> ObservePage {
    ObservePage {
        title: title.into(),
        url: url.into(),
        markdown: format!("{title} body"),
        targets: vec![
            RawTarget {
                id: first.0.into(),
                kind: "link".into(),
                label: first.1.into(),
                href: Some(first.2.into()),
                ..Default::default()
            },
            RawTarget {
                id: second.0.into(),
                kind: "link".into(),
                label: second.1.into(),
                href: Some(second.2.into()),
                ..Default::default()
            },
        ],
        ..Default::default()
    }
}

#[tokio::test]
async fn agentic_crawl_uses_system_one_then_stops() {
    let mock = MockServer::start().await;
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

    let mut actor = ScriptedPageActor::new(vec![page(
        "https://example.com/",
        "Example",
        "Rust book",
        "https://example.com/rust",
    )]);
    let mut cfg = AgenticCrawlConfig::new("https://example.com/", "read the rust book");
    cfg.use_env_system_one = false;
    cfg.max_steps = 3;
    cfg.max_pages = 5;

    let out = agentic_crawl(&mut actor, &cfg, &http, Some(&llm))
        .await
        .expect("crawl");
    assert_eq!(out["ok"], json!(true));
    assert_eq!(out["stopped_reason"], json!("system_one_stop"));
    assert_eq!(out["pages_kept"], json!(1));
    assert_eq!(out["via_system_one"]["steps"], json!(1));
    assert!(actor.actions.iter().any(|a| a == "start"));
    assert!(actor.actions.iter().any(|a| a == "stop"));
}

#[tokio::test]
async fn agentic_crawl_without_system_one_does_not_follow() {
    let http = HttpClient::new(ClientConfig::default()).expect("http");
    let mut actor = ScriptedPageActor::new(vec![page(
        "https://example.com/",
        "Home",
        "Docs",
        "https://example.com/docs",
    )]);
    let mut cfg = AgenticCrawlConfig::new("https://example.com/", "docs coverage");
    cfg.use_env_system_one = false;
    cfg.max_steps = 2;
    cfg.max_pages = 2;

    let err = agentic_crawl(&mut actor, &cfg, &http, None)
        .await
        .expect_err("crawl must require System One credentials");
    assert!(
        err.to_string().contains("TYPESAFE_API_KEY"),
        "expected credentials error, got {err}"
    );
    assert!(
        !actor.actions.iter().any(|a| a.starts_with("follow:")),
        "must not follow without System One, actions={:?}",
        actor.actions
    );
}

#[tokio::test]
async fn agentic_crawl_system_one_follow_then_stop() {
    let mock = MockServer::start().await;
    mount_system_one_sequence(
        &mock,
        &[("done", "no"), ("act", "follow"), ("target", "t001")],
    )
    .await;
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

    let mut actor = ScriptedPageActor::new(vec![
        page(
            "https://example.com/",
            "Home",
            "Docs",
            "https://example.com/docs",
        ),
        page(
            "https://example.com/docs",
            "Docs",
            "Home",
            "https://example.com/",
        ),
    ]);
    let mut cfg = AgenticCrawlConfig::new("https://example.com/", "docs coverage");
    cfg.use_env_system_one = false;
    cfg.max_steps = 4;
    cfg.max_pages = 4;

    let out = agentic_crawl(&mut actor, &cfg, &http, Some(&llm))
        .await
        .expect("crawl");
    assert_eq!(out["ok"], json!(true));
    assert_eq!(out["stopped_reason"], json!("system_one_stop"));
    assert!(
        actor.actions.iter().any(|a| a == "follow:t1"),
        "expected System One follow, got {:?}",
        actor.actions
    );
    assert_eq!(out["via_system_one"]["steps"], json!(2));
}

#[tokio::test]
async fn agentic_crawl_system_one_get_links_then_stop() {
    let mock = MockServer::start().await;
    mount_system_one_sequence(&mock, &[("done", "no"), ("act", "get_links")]).await;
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

    let mut actor = ScriptedPageActor::new(vec![page(
        "https://example.com/",
        "Home",
        "Docs",
        "https://example.com/docs",
    )]);
    let mut cfg = AgenticCrawlConfig::new("https://example.com/", "docs coverage");
    cfg.use_env_system_one = false;
    cfg.max_steps = 4;
    cfg.max_pages = 4;

    let out = agentic_crawl(&mut actor, &cfg, &http, Some(&llm))
        .await
        .expect("crawl");
    assert_eq!(out["ok"], json!(true));
    assert!(
        actor.actions.iter().any(|a| a == "get_links"),
        "expected get_links, got {:?}",
        actor.actions
    );
    assert_eq!(out["stopped_reason"], json!("system_one_stop"));
}

fn credential_page(url: &str, reflected: Option<&str>, kind: &str) -> ObservePage {
    let reflected = reflected.unwrap_or("Sign in");
    ObservePage {
        title: format!("{reflected} title"),
        url: url.to_string(),
        markdown: format!("{reflected} body"),
        targets: vec![RawTarget {
            id: "t1".to_string(),
            kind: kind.to_string(),
            label: format!("{reflected} field"),
            section: format!("{reflected} section"),
            in_viewport: true,
            ..RawTarget::default()
        }],
        ..ObservePage::default()
    }
}
