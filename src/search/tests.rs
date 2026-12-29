use super::*;

#[test]
fn build_searxng_search_url_encodes_query() {
    let url = build_searxng_search_url_with_engines(
        "http://127.0.0.1:18088",
        "site:apple.com social",
        &[],
    );
    assert_eq!(
        url,
        "http://127.0.0.1:18088/search?q=site%3Aapple.com%20social&format=json"
    );
}

#[test]
fn parse_searxng_response_maps_content_to_snippet() {
    let body = br#"{
            "results": [
                {"title": "Apple", "url": "https://www.apple.com/", "content": "Official site"},
                {"title": "", "url": "", "content": "skip me"}
            ],
            "unresponsive_engines": [["duckduckgo", "CAPTCHA"]]
        }"#;
    let (rows, unresponsive) = parse_searxng_response(body, 8).expect("parse");
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0]["title"], "Apple");
    assert_eq!(rows[0]["url"], "https://www.apple.com/");
    assert_eq!(rows[0]["snippet"], "Official site");
    assert_eq!(unresponsive.len(), 1);
}

#[test]
fn parse_searxng_response_empty_array() {
    let (rows, unresponsive) = parse_searxng_response(b"{\"results\":[]}", 5).expect("parse");
    assert!(rows.is_empty());
    assert!(unresponsive.is_empty());
}

#[test]
fn circuit_opens_when_many_engines_unresponsive() {
    let unresponsive = vec![
        json!(["brave", "Suspended"]),
        json!(["duckduckgo", "CAPTCHA"]),
        json!(["google cse", "Suspended"]),
    ];
    assert!(should_open_circuit(&[], &unresponsive));
    assert!(!should_open_circuit(
        &[json!({"title": "x", "url": "https://example.com", "snippet": ""})],
        &unresponsive,
    ));
}

#[tokio::test]
async fn searxng_cooldown_waits_between_completed_calls() {
    let throttle = WebSearchThrottle::new();
    let cooldown = Duration::from_millis(80);
    let start = Instant::now();
    mark_web_search_completed(&throttle).await;
    await_web_search_cooldown(&throttle, cooldown).await;
    assert!(start.elapsed() >= Duration::from_millis(70));
}

#[tokio::test]
async fn searxng_gate_serializes_overlapping_calls() {
    let config = SearchConfig::new(
        SearchBackendKind::Searxng,
        DEFAULT_SEARXNG_URL,
        Duration::from_millis(50),
    );
    let t1 = Arc::clone(&config.throttle);
    let t2 = Arc::clone(&config.throttle);
    let start = Instant::now();
    let h1 = tokio::spawn(async move {
        let _permit = t1.gate.acquire().await.unwrap();
        sleep(Duration::from_millis(60)).await;
        mark_web_search_completed(&t1).await;
    });
    let h2 = tokio::spawn(async move {
        let _permit = t2.gate.acquire().await.unwrap();
        mark_web_search_completed(&t2).await;
    });
    let (_, _) = tokio::join!(h1, h2);
    assert!(start.elapsed() >= Duration::from_millis(55));
}

#[tokio::test]
async fn searxng_unreachable_times_out_fast_on_hung_socket()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    use std::net::TcpListener;

    let listener = TcpListener::bind("127.0.0.1:0")?;
    let addr = listener.local_addr()?;
    let (stop_tx, stop_rx) = std::sync::mpsc::channel::<()>();
    let server = std::thread::spawn(move || {
        if let Ok((_stream, _)) = listener.accept() {
            let _ = stop_rx.recv_timeout(Duration::from_secs(2));
        }
    });

    let http = HttpClient::new(superglue::http::ClientConfig::default())?;
    let config = SearchConfig::new(
        SearchBackendKind::Searxng,
        format!("http://{addr}"),
        Duration::ZERO,
    )
    .with_searxng_request_timeout(Duration::from_millis(120));

    let start = Instant::now();
    let value = web_search(&http, None, &config, "fresno weather", 5).await?;
    let elapsed = start.elapsed();
    let _ = stop_tx.send(());
    let _ = server.join();

    assert_eq!(value["ok"], false);
    assert_eq!(value["error"], "searxng_unreachable");
    assert!(
        elapsed < Duration::from_secs(2),
        "expected fast SearXNG timeout, took {elapsed:?}"
    );
    Ok(())
}
