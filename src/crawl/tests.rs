use super::*;

#[test]
fn normalize_strips_fragment() {
    let n = normalize_crawl_url("https://example.com/a#x").unwrap();
    assert_eq!(n, "https://example.com/a");
}

#[test]
fn normalize_preserves_fragment_when_disabled() {
    let n = normalize_crawl_url_ex("https://example.com/a#x", false).unwrap();
    assert_eq!(n, "https://example.com/a#x");
}

#[test]
fn output_limits_no_cap_includes_all_and_stats() {
    let chunks = vec![
        json!({"id": 0, "source_url": "u", "text": "ab"}),
        json!({"id": 1, "source_url": "u", "text": "cd"}),
    ];
    let (out, stats) = apply_site_crawl_output_limits(chunks, &SiteCrawlOutputLimits::default());
    assert_eq!(out.len(), 2);
    assert_eq!(stats["chunks_total"], 2);
    assert_eq!(stats["chunks_returned"], 2);
    assert_eq!(stats["chars_returned"], 4);
    assert_eq!(stats["truncated"], false);
}

#[test]
fn output_limits_max_chunks() {
    let chunks: Vec<Value> = (0..5)
        .map(|i| json!({"id": i, "source_url": "u", "text": "x"}))
        .collect();
    let limits = SiteCrawlOutputLimits {
        max_chunks: 2,
        max_total_text_chars: 0,
    };
    let (out, stats) = apply_site_crawl_output_limits(chunks, &limits);
    assert_eq!(out.len(), 2);
    assert_eq!(stats["truncated"], true);
    assert_eq!(stats["chunks_total"], 5);
}

#[test]
fn output_limits_chars_truncates_last_chunk() {
    let chunks = vec![json!({"id": 0, "source_url": "u", "text": "abcdefghij"})];
    let limits = SiteCrawlOutputLimits {
        max_chunks: 0,
        max_total_text_chars: 4,
    };
    let (out, stats) = apply_site_crawl_output_limits(chunks, &limits);
    assert_eq!(out[0]["text"], "abcd");
    assert_eq!(out[0]["text_truncated"], true);
    assert_eq!(stats["truncated"], true);
    assert_eq!(stats["chars_returned"], 4);
}

#[test]
fn map_urls_from_pages_deduplicates_and_preserves_order() {
    let pages = json!([
        {"url": "https://a.example/"},
        {"url": "https://a.example/docs"},
        {"url": "https://a.example/"},
        {"x": 1}
    ]);
    let urls = map_urls_from_pages(Some(&pages));
    assert_eq!(
        urls,
        vec![
            "https://a.example/".to_string(),
            "https://a.example/docs".to_string()
        ]
    );
}
