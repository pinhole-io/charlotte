use super::*;
use crate::search::SearchBackendKind;

#[test]
fn brief_search_context_searxng_includes_runtime_config() {
    let ctx = brief_search_context(&SearchConfig::default());
    assert!(ctx.contains("CHARLOTTE_SEARCH_BACKEND"));
    assert!(ctx.contains("searxng"));
    assert!(ctx.contains("SearXNG URL"));
    assert!(ctx.contains("site:"));
    assert!(ctx.contains("cooldown"));
}

#[test]
fn brief_search_context_browser_allows_root_site_operator() {
    let ctx = brief_search_context(&SearchConfig::new(
        SearchBackendKind::Browser,
        "http://example.invalid",
        SearchConfig::default().web_search_cooldown,
    ));
    assert!(ctx.contains("browser HTML"));
    assert!(ctx.contains("site:example.com"));
    assert!(ctx.contains("never `site:domain/path`"));
}

#[test]
fn brief_expander_user_message_includes_search_stack_and_process_patterns() {
    let msg = brief_expander_user_message(
        &SearchConfig::default(),
        "find apple.com social accounts",
        None,
    );
    assert!(msg.contains("## Search stack (active for this session)"));
    assert!(msg.contains("## Process patterns (adapt to user task)"));
    assert!(msg.contains("open-web"));
    assert!(msg.contains("## User task"));
    assert!(msg.contains("find apple.com social accounts"));
}

#[test]
fn brief_task_process_hints_follow_the_system_one_shape() {
    let open = brief_task_process_hints(BriefTaskShape::OpenWeb, &SearchConfig::default());
    assert!(open.contains("open-web"));
    assert!(open.contains("fetch"));
    assert!(open.contains("scrape_many"));
    assert!(open.contains("Prefer answering from titles/snippets"));
    let compare = brief_task_process_hints(BriefTaskShape::Compare, &SearchConfig::default());
    assert!(compare.contains("comparison"));
    let missing = brief_task_process_hints_shaped(&SearchConfig::default(), None);
    assert!(missing.contains("open-web"));
}

#[test]
fn parses_citation_fence() {
    let t = r#"Intro text
```json
[{"url":"https://example.com/a","title":"Doc"}]
```
"#;
    let c = parse_citations_fenced_json(t).unwrap();
    assert_eq!(c.len(), 1);
    assert_eq!(c[0].url, "https://example.com/a");
    assert_eq!(c[0].title.as_deref(), Some("Doc"));
}

#[test]
fn brief_gate_skips_simple_direct_request() {
    assert!(!should_expand_brief("find a recipe for fish"));
    assert!(!should_expand_brief("what is the latest rust version"));
}

#[test]
fn brief_gate_expands_complex_request() {
    assert!(should_expand_brief(
        "Compare three hosted vector DBs, include citations and JSON output schema."
    ));
    assert!(should_expand_brief(
        "Crawl this docs site and summarize key auth changes from last month."
    ));
}

#[test]
fn brief_mode_parse_env_defaults_to_llm() {
    assert_eq!(BriefMode::parse_env(None), BriefMode::Llm);
    assert_eq!(BriefMode::parse_env(Some("llm")), BriefMode::Llm);
}

#[test]
fn clarifying_json_keeps_four_questions_and_drops_a_bad_payload() {
    let parsed = parse_clarifying_questions(
        r#"{"questions":["Scope?","Depth?","Breadth?","Time?","Extra?"]}"#,
    );
    assert_eq!(parsed.len(), 4);
    assert_eq!(parsed[0], "Scope?");
    assert!(parse_clarifying_questions("not json").is_empty());
    assert!(parse_clarifying_questions(r#"{"questions":"no"}"#).is_empty());
    assert!(parse_clarifying_questions(r#"{"questions":["", "  "]}"#).is_empty());
}

#[test]
fn brief_mode_parse_env_supports_all_values() {
    assert_eq!(
        BriefMode::parse_env(Some("heuristic")),
        BriefMode::Heuristic
    );
    assert_eq!(BriefMode::parse_env(Some("always")), BriefMode::Always);
    assert_eq!(BriefMode::parse_env(Some("never")), BriefMode::Never);
}
