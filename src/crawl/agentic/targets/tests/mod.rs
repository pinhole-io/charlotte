use super::*;

mod page_tests;

fn target(id: &str, kind: &str, label: &str, href: Option<&str>) -> RawTarget {
    RawTarget {
        id: id.into(),
        kind: kind.into(),
        label: label.into(),
        href: href.map(ToOwned::to_owned),
        ..Default::default()
    }
}

fn target_in(id: &str, label: &str, href: &str, region: &str, section: &str) -> RawTarget {
    RawTarget {
        id: id.into(),
        kind: "link".into(),
        label: label.into(),
        href: Some(href.into()),
        region: region.into(),
        section: section.into(),
        ..Default::default()
    }
}

#[test]
fn filter_drops_empty_label_and_bad_kind() {
    let policy = UrlPolicy::permissive();
    let raw = vec![
        target("t1", "link", "", Some("https://example.com/a")),
        target("t2", "cookie", "Accept", None),
        target("t3", "button", "Docs", None),
    ];
    let out = filter_targets(&raw, &policy, "https://example.com/", true);
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].id, "t3");
}

#[test]
fn filter_blocks_other_origin_keeps_seen() {
    let policy = UrlPolicy::permissive();
    let raw = vec![
        target("t1", "link", "Other", Some("https://evil.test/x")),
        target("t2", "link", "Seen", Some("https://example.com/seen")),
        target("t3", "link", "New", Some("https://example.com/new")),
    ];
    let out = filter_targets(&raw, &policy, "https://example.com/", true);
    assert_eq!(out.len(), 2);
    assert_eq!(out[0].id, "t2");
    assert_eq!(out[1].id, "t3");
}

#[test]
fn filter_keeps_in_page_wikipedia_links() {
    let policy = UrlPolicy::permissive();
    let raw = vec![
        target(
            "t1",
            "link",
            "Help",
            Some("https://en.wikipedia.org/wiki/Help:Contents"),
        ),
        target(
            "t2",
            "link",
            "Main page",
            Some("https://en.wikipedia.org/wiki/Main_Page"),
        ),
        target(
            "t3",
            "link",
            "Dog",
            Some("https://en.wikipedia.org/wiki/Dog"),
        ),
        target("t4", "link", "Alert", Some("javascript:void(0)")),
    ];
    let out = filter_targets(&raw, &policy, "https://en.wikipedia.org/wiki/Sun", false);
    let ids: Vec<&str> = out.iter().map(|t| t.id.as_str()).collect();
    assert_eq!(ids, ["t1", "t2", "t3"]);
}

#[test]
fn rank_dogs_beats_nav_chrome() {
    let filtered = vec![
        target(
            "t1",
            "link",
            "Help:Contents",
            Some("https://en.wikipedia.org/wiki/Help:Contents"),
        ),
        target(
            "t2",
            "link",
            "Main page",
            Some("https://en.wikipedia.org/wiki/Main_Page"),
        ),
        target(
            "t3",
            "link",
            "Animal",
            Some("https://en.wikipedia.org/wiki/Animal"),
        ),
        target(
            "t4",
            "link",
            "Dog",
            Some("https://en.wikipedia.org/wiki/Dog"),
        ),
    ];
    let ranked = rank_targets(
        "open the page for the sun in wikipedia, using only in page links try to click to the page on dogs",
        filtered,
    );
    assert_eq!(ranked[0].id, "t4");
}

#[test]
fn rank_finds_dog_food_among_many_links() {
    let mut filtered = Vec::new();
    for i in 1..=80 {
        filtered.push(target(
            &format!("t{i}"),
            "link",
            "Sun",
            Some(&format!("https://en.wikipedia.org/wiki/Sun_{i}")),
        ));
    }
    filtered.push(target(
        "t200",
        "link",
        "Dog food",
        Some("https://en.wikipedia.org/wiki/Dog_food"),
    ));
    let ranked = rank_targets("reach Dog food from Sun", filtered);
    assert_eq!(ranked[0].id, "t200");
}

#[test]
fn rank_prefers_goal_overlap() {
    let filtered = vec![
        target("t1", "link", "Pricing", Some("https://example.com/p")),
        target(
            "t2",
            "link",
            "Rust book docs",
            Some("https://example.com/rust"),
        ),
        target("t3", "button", "Menu", None),
    ];
    let ranked = rank_targets("read the rust book", filtered);
    assert_eq!(ranked[0].id, "t2");
    assert_eq!(ranked.len(), 3);
}

#[test]
fn clip_chars_adds_ellipsis() {
    assert_eq!(clip_chars("abcd", 3), "abc…");
    assert_eq!(clip_chars("ab", 3), "ab");
}

#[test]
fn scroll_bottom_uses_flag_or_metrics() {
    let flagged = ObservePage {
        at_bottom: true,
        ..Default::default()
    };
    assert!(flagged.at_page_bottom());

    let metrics = ObservePage {
        scroll_y: 2000,
        viewport_h: 800,
        scroll_height: 2800,
        ..Default::default()
    };
    assert!(metrics.at_page_bottom());

    let mid = ObservePage {
        scroll_y: 100,
        viewport_h: 800,
        scroll_height: 2800,
        ..Default::default()
    };
    assert!(!mid.at_page_bottom());
}

#[test]
fn scroll_top_uses_flag_or_metrics() {
    let flagged = ObservePage {
        at_top: true,
        scroll_y: 40,
        ..Default::default()
    };
    assert!(flagged.at_page_top());

    let top = ObservePage {
        scroll_y: 4,
        ..Default::default()
    };
    assert!(top.at_page_top());

    let mid = ObservePage {
        scroll_y: 100,
        viewport_h: 800,
        scroll_height: 2800,
        ..Default::default()
    };
    assert!(!mid.at_page_top());
}

#[test]
fn group_link_sections_puts_nav_last() {
    let sections = group_link_sections(vec![
        target_in(
            "t1",
            "Help",
            "https://en.wikipedia.org/wiki/Help:Contents",
            "nav",
            "Navigation menu",
        ),
        target_in(
            "t2",
            "Earth",
            "https://en.wikipedia.org/wiki/Earth",
            "content",
            "Physical characteristics",
        ),
        target_in(
            "t3",
            "Star",
            "https://en.wikipedia.org/wiki/Star",
            "content",
            "Physical characteristics",
        ),
    ]);
    assert_eq!(sections.len(), 2);
    assert_eq!(sections[0].key, "s01");
    assert!(sections[0].label.contains("content"));
    assert!(sections[0].label.contains("Physical characteristics"));
    assert_eq!(sections[0].links.len(), 2);
    assert_eq!(sections[1].key, "s02");
    assert!(sections[1].label.contains("nav"));
}

#[test]
fn group_link_sections_puts_other_chrome_after_content() {
    let sections = group_link_sections(vec![
        target_in(
            "t4",
            "help",
            "https://www.craigslist.org/about/help/safety",
            "other",
            "",
        ),
        target_in(
            "t40",
            "computers",
            "https://www.craigslist.org/search/area/fresno?cat=sya",
            "content",
            "",
        ),
    ]);
    assert_eq!(sections[0].links[0].label, "computers");
    assert_eq!(sections[1].links[0].label, "help");
}

#[test]
fn group_link_sections_keeps_large_heading_whole() {
    let mut raw = Vec::new();
    for i in 1..=45 {
        raw.push(target_in(
            &format!("t{i}"),
            &format!("Link {i}"),
            &format!("https://example.com/p{i}"),
            "content",
            "See also",
        ));
    }
    raw.push(target_in(
        "t99",
        "Earth",
        "https://example.com/earth",
        "content",
        "Physical characteristics",
    ));
    let sections = group_link_sections(raw);
    assert_eq!(sections.len(), 2);
    assert_eq!(sections[0].links.len(), 45);
    assert!(sections[0].label.contains("See also"));
    assert!(sections[0].label.contains("Link 1"));
    assert_eq!(sections[1].key, "s02");
    assert!(sections[1].label.contains("Physical characteristics"));
    let menu = follow_menu(&sections);
    assert_eq!(menu.len(), 46);
    assert_eq!(menu[0].label, "Link 1");
    assert_eq!(menu[44].label, "Link 45");
    assert_eq!(menu[45].label, "Earth");
}

#[test]
fn follow_menu_keeps_late_content_links_in_one_choice() {
    let mut raw = Vec::new();
    for i in 1..=50 {
        raw.push(target_in(
            &format!("t{i}"),
            &format!("Link {i}"),
            &format!("https://example.com/p{i}"),
            "content",
            "",
        ));
    }
    raw.push(target_in(
        "t99",
        "help",
        "https://example.com/help",
        "nav",
        "",
    ));
    let sections = group_link_sections(raw);
    let menu = follow_menu(&sections);
    assert_eq!(menu.len(), 51);
    assert_eq!(menu[49].label, "Link 50");
    assert_eq!(menu[50].label, "help");
}

#[test]
fn follow_menu_keeps_every_remaining_link() {
    let mut raw = Vec::new();
    for i in 1..=300 {
        raw.push(target_in(
            &format!("t{i}"),
            &format!("Link {i}"),
            &format!("https://example.com/p{i}"),
            "content",
            "",
        ));
    }
    let sections = group_link_sections(raw);
    let menu = follow_menu(&sections);
    assert_eq!(menu.len(), 300);
    assert_eq!(menu[0].label, "Link 1");
    assert_eq!(menu[299].label, "Link 300");
}

#[test]
fn without_tried_follows_drops_only_the_opened_href() {
    let candidates = vec![
        target_in(
            "t162",
            "tools",
            "https://www.craigslist.org/search/area/fresno?cat=tla",
            "content",
            "",
        ),
        target_in(
            "t200",
            "computers",
            "https://www.craigslist.org/search/area/fresno?cat=sya",
            "content",
            "",
        ),
    ];
    let tried = vec![canonical_page_url(
        "https://www.craigslist.org/search/area/fresno?cat=tla#search=2~gallery~0",
    )];
    let open = without_tried_follows(candidates, &tried);
    let sections = group_link_sections(open);
    assert_eq!(sections.len(), 1);
    assert_eq!(sections[0].links.len(), 1);
    assert_eq!(sections[0].links[0].label, "computers");
}
