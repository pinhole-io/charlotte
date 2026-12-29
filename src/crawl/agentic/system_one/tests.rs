use super::*;
use superglue::http::ClientConfig;

fn sample_page() -> ObservePage {
    ObservePage {
        title: "Home".into(),
        url: "https://example.com/".into(),
        markdown: "home".into(),
        targets: vec![],
        ..Default::default()
    }
}

fn sample_ctx<'a>(
    page: &'a ObservePage,
    observed: &'a [RawTarget],
    sections: &'a [LinkSection],
) -> StepCtx<'a> {
    StepCtx {
        goal: "docs",
        page,
        observed_targets: observed,
        sections,
        follow_targets: observed,
        step: 1,
        max_steps: 8,
        pages_kept: 0,
        max_pages: 8,
        can_type: false,
        input_names: &[],
        last_act: None,
        has_link_inventory: false,
        path: &[],
        tried_here: &[],
        kept: &[],
        opened: &[],
        visits_here: 1,
        scrolls_here: 0,
        new_targets_since_scroll: 0,
    }
}

#[tokio::test]
async fn decide_step_without_credentials_stops() {
    let http = HttpClient::new(ClientConfig::default()).expect("http");
    let page = sample_page();
    let targets = vec![RawTarget {
        id: "t1".into(),
        kind: "link".into(),
        label: "Next".into(),
        href: Some("https://example.com/n".into()),
        ..Default::default()
    }];
    let ctx = sample_ctx(&page, &targets, &[]);
    let d = decide_step(&http, None, &ctx).await.expect("decide");
    assert_eq!(d.act, CrawlAct::Stop);
    assert!(!d.via_system_one);
    assert!(!d.keep);
}

#[test]
fn parse_done_accepts_only_yes_and_no() {
    assert!(parse_done("yes").expect("yes"));
    assert!(!parse_done("no").expect("no"));
    assert!(parse_done("stop").is_err());
}

#[test]
fn extract_yes_keeps_a_scroll_and_requests_the_body() {
    let decision = apply_extract(
        StepDecision {
            keep: false,
            act: CrawlAct::ScrollDown,
            target_id: None,
            section_key: None,
            input_name: None,
            need_extract: false,
            via_system_one: true,
        },
        true,
    );
    assert!(decision.keep);
    assert!(decision.need_extract);
    assert_eq!(decision.act, CrawlAct::ScrollDown);
}

#[test]
fn extract_no_leaves_a_scroll_unkept() {
    let decision = apply_extract(
        StepDecision {
            keep: false,
            act: CrawlAct::ScrollDown,
            target_id: None,
            section_key: None,
            input_name: None,
            need_extract: false,
            via_system_one: true,
        },
        false,
    );
    assert!(!decision.keep);
    assert!(!decision.need_extract);
}

#[test]
fn rank_option_keys_are_zero_padded() {
    assert_eq!(rank_option_key(0), "t001");
    assert_eq!(rank_option_key(9), "t010");
    assert_eq!(parse_rank_key("t001"), Some(0));
    assert_eq!(parse_rank_key("t010"), Some(9));
    assert_eq!(parse_rank_key("t1"), None);
}

#[test]
fn resolve_ranked_target_maps_padded_key_to_dom_id() {
    let targets = vec![
        RawTarget {
            id: "t47".into(),
            kind: "link".into(),
            label: "Earth".into(),
            href: Some("https://en.wikipedia.org/wiki/Earth".into()),
            ..Default::default()
        },
        RawTarget {
            id: "t2".into(),
            kind: "link".into(),
            label: "Help".into(),
            href: Some("https://en.wikipedia.org/wiki/Help:Contents".into()),
            ..Default::default()
        },
    ];
    let id = resolve_ranked_target(CrawlAct::Follow, Some("t001"), &targets)
        .expect("resolve")
        .expect("id");
    assert_eq!(id, "t47");
    let id = resolve_ranked_target(CrawlAct::Follow, Some("t2"), &targets)
        .expect("resolve")
        .expect("id");
    assert_eq!(id, "t2");
}

fn test_ctx<'a>(page: &'a ObservePage, path: &'a [PathHop], visits_here: u32) -> StepCtx<'a> {
    StepCtx {
        goal: "reach the Dog page",
        page,
        observed_targets: &[],
        sections: &[],
        follow_targets: &[],
        step: 1,
        max_steps: 10,
        pages_kept: 0,
        max_pages: 10,
        can_type: false,
        input_names: &[],
        last_act: None,
        has_link_inventory: false,
        path,
        tried_here: &[],
        kept: &[],
        opened: &[],
        visits_here,
        scrolls_here: 0,
        new_targets_since_scroll: 0,
    }
}

fn hop(url: &str) -> PathHop {
    PathHop {
        url: url.into(),
        title: url.into(),
    }
}

#[test]
fn act_instructions_teach_every_action_and_ban_nothing() {
    let page = ObservePage::default();
    let path = [hop("https://en.wikipedia.org/wiki/Sun")];
    let text = act_instructions(&test_ctx(&page, &path, 1));
    for action in [
        "get_links",
        "follow",
        "back",
        "click",
        "scroll_down",
        "stop",
    ] {
        assert!(text.contains(action), "guide omits {action}");
    }
    assert!(text.contains("Result list"));
    assert!(text.contains("sort"));
    assert!(text.contains("top of the list"));
    assert!(text.contains("slice"));
    assert!(text.contains("left rail"));
    assert!(!text.contains("Do not follow"));
    assert!(!text.contains("circling"));
}

#[test]
fn act_instructions_report_a_repeated_path() {
    let page = ObservePage::default();
    let path = [
        hop("https://en.wikipedia.org/wiki/Main_Page"),
        hop("https://en.wikipedia.org/wiki/Wikipedia:Contents"),
        hop("https://en.wikipedia.org/wiki/Main_Page"),
    ];
    let text = act_instructions(&test_ctx(&page, &path, 2));
    assert!(text.contains("circling"));
    assert!(text.contains("been on this page 2 times"));
}

#[test]
fn tried_labels_match_on_canonical_href() {
    let tried = [TriedHop {
        href: "https://en.wikipedia.org/wiki/Wikipedia:Contents".into(),
        landed_title: "Wikipedia:Contents - Wikipedia".into(),
    }];
    let href = Some("https://en.wikipedia.org/wiki/Wikipedia:Contents#Overviews");
    assert_eq!(tried_count(href, &tried), 1);
    assert_eq!(
        tried_landing(href, &tried).as_deref(),
        Some("Wikipedia:Contents - Wikipedia")
    );
    assert_eq!(
        tried_count(Some("https://en.wikipedia.org/wiki/Dog"), &tried),
        0
    );
    assert_eq!(tried_count(None, &tried), 0);
}

#[test]
fn parse_scroll_and_get_links_acts() {
    assert_eq!(CrawlAct::parse("get_links"), Some(CrawlAct::GetLinks));
    assert_eq!(CrawlAct::GetLinks.as_str(), "get_links");
    assert_eq!(CrawlAct::parse("scroll_down"), Some(CrawlAct::ScrollDown));
    assert_eq!(CrawlAct::parse("scroll_up"), Some(CrawlAct::ScrollUp));
    assert_eq!(CrawlAct::ScrollDown.as_str(), "scroll_down");
}

#[test]
fn follow_batches_split_for_the_32k_window() {
    let targets: Vec<RawTarget> = (1..=85)
        .map(|i| RawTarget {
            id: format!("t{i}"),
            kind: "link".into(),
            label: format!("Link {i}"),
            href: Some(format!("https://example.com/{i}")),
            ..Default::default()
        })
        .collect();
    let batches: Vec<&[RawTarget]> = targets.chunks(SYSTEM_ONE_BATCH_CAP).collect();
    assert_eq!(follow_batch_count(targets.len()), 3);
    assert_eq!(batches.len(), 3);
    assert_eq!(batches[0].len(), 40);
    assert_eq!(batches[1].len(), 40);
    assert_eq!(batches[2].len(), 5);
    assert!(batch_option_desc(1, &batches, batches[1]).contains("Link 41"));
    assert_eq!(
        resolve_batch("b02", &batches).map(|b| b[0].label.as_str()),
        Some("Link 41")
    );
    assert_eq!(
        resolve_batch("p2", &batches).map(|b| b[0].label.as_str()),
        Some("Link 41")
    );
    assert_eq!(follow_batch_count(300), 8);
    assert_eq!(follow_batch_count(1600), 40);
    assert_eq!(follow_batch_count(1601), 41);
}

#[test]
fn name_batches_split_the_same_way() {
    let names: Vec<String> = (1..=85).map(|i| format!("field_{i}")).collect();
    let batches: Vec<&[String]> = names.chunks(SYSTEM_ONE_BATCH_CAP).collect();
    assert_eq!(batches.len(), 3);
    assert_eq!(
        resolve_name_batch("b02", &batches)
            .and_then(|b| b.first())
            .map(String::as_str),
        Some("field_41")
    );
}

#[test]
fn section_key_for_finds_the_group_that_owns_the_target() {
    let sections = vec![
        LinkSection {
            key: "s01".into(),
            label: "content".into(),
            links: vec![RawTarget {
                id: "t40".into(),
                kind: "link".into(),
                label: "computers".into(),
                ..Default::default()
            }],
        },
        LinkSection {
            key: "s02".into(),
            label: "nav".into(),
            links: vec![RawTarget {
                id: "t4".into(),
                kind: "link".into(),
                label: "help".into(),
                ..Default::default()
            }],
        },
    ];
    assert_eq!(section_key_for("t40", &sections).as_deref(), Some("s01"));
    assert_eq!(section_key_for("t4", &sections).as_deref(), Some("s02"));
    assert_eq!(section_key_for("missing", &sections), None);
}
