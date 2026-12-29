use super::*;

#[test]
fn page_controls_and_media_pages_are_furniture() {
    for url in [
        "https://en.wikipedia.org/wiki/File:The_Sun_in_white_light.jpg",
        "https://en.wikipedia.org/wiki/File%3AThe_Sun_in_white_light.jpg",
        "https://en.wikipedia.org/wiki/Image:Old.png",
        "https://en.wikipedia.org/wiki/Help:Editing?action=edit",
        "https://en.wikipedia.org/w/index.php?title=Sun&action=edit&section=20",
        "https://en.wikipedia.org/w/index.php?title=Sun&veaction=edit",
    ] {
        assert!(is_page_furniture(url), "expected furniture: {url}");
    }
    for url in [
        "https://en.wikipedia.org/wiki/Dog",
        "https://en.wikipedia.org/wiki/Help:Contents",
        "https://en.wikipedia.org/wiki/Filesystem",
        "https://en.wikipedia.org/wiki/Timeline_of_life#Mammals",
        "https://en.wikipedia.org/w/index.php?title=Sun&oldid=12345",
    ] {
        assert!(!is_page_furniture(url), "expected a real page: {url}");
    }
}

/// The Sun page ranked an infobox image link at the top of its first body
/// section, so every run burned three steps on it.
#[test]
fn furniture_loses_its_body_slot_but_stays_in_the_menu() {
    let policy = UrlPolicy::permissive();
    let raw = vec![
        target_in(
            "t398",
            "The Sun in white light",
            "https://en.wikipedia.org/wiki/File:The_Sun_in_white_light.jpg",
            "content",
            "",
        ),
        target_in(
            "t531",
            "edit",
            "https://en.wikipedia.org/w/index.php?title=Sun&action=edit&section=20",
            "content",
            "Formation",
        ),
        target_in(
            "t721",
            "Photosynthesis",
            "https://en.wikipedia.org/wiki/Photosynthesis",
            "content",
            "Sunlight and life",
        ),
    ];
    let filtered = filter_targets(&raw, &policy, "https://en.wikipedia.org/wiki/Sun", false);
    assert_eq!(filtered[0].region, "nav");
    assert_eq!(filtered[1].region, "nav");
    assert_eq!(filtered[2].region, "content");

    let sections = group_link_sections(filtered);
    assert_eq!(sections[0].links.len(), 1);
    assert_eq!(sections[0].links[0].label, "Photosynthesis");
    assert!(sections[0].label.contains("Sunlight and life"));
    // Both furniture links collapse into one trailing nav group.
    assert_eq!(sections.len(), 2);
    assert_eq!(sections[1].links.len(), 2);
    assert!(sections[1].label.contains("nav"));
}

#[test]
fn filter_preserves_region_and_section() {
    let policy = UrlPolicy::permissive();
    let raw = vec![target_in(
        "t9",
        "Earth",
        "https://en.wikipedia.org/wiki/Earth",
        "content",
        "Physical characteristics",
    )];
    let out = filter_targets(&raw, &policy, "https://en.wikipedia.org/wiki/Sun", false);
    assert_eq!(out[0].region, "content");
    assert_eq!(out[0].section, "Physical characteristics");
}

#[test]
fn goal_matches_dog_food_path_not_sun() {
    assert!(page_matches_goal(
        "https://en.wikipedia.org/wiki/Dog_food",
        "Dog food - Wikipedia",
        "dog food"
    ));
    assert!(page_matches_goal(
        "https://en.wikipedia.org/wiki/Dog_food",
        "Dog food",
        "reach Dog food from Sun"
    ));
    assert!(!page_matches_goal(
        "https://en.wikipedia.org/wiki/Sun",
        "Sun - Wikipedia",
        "dog food"
    ));
    assert!(!page_matches_goal(
        "https://en.wikipedia.org/wiki/Sun",
        "Sun - Wikipedia",
        "reach Dog food from Sun"
    ));
    assert!(page_matches_goal(
        "https://en.wikipedia.org/wiki/Sun",
        "Sun - Wikipedia",
        "Sun"
    ));
    assert!(page_matches_goal(
        "https://en.wikipedia.org/wiki/Dog",
        "Dog - Wikipedia",
        "click to the page on dogs"
    ));
    assert!(!page_matches_goal(
        "https://en.wikipedia.org/wiki/Sun",
        "Sun - Wikipedia",
        "click to the page on dogs"
    ));
    assert!(page_matches_goal(
        "https://www.craigslist.org/view/d/fresno/dell-e7440-laptop",
        "Dell E7440 laptop 4th Gen i5 - computers",
        "find a laptop"
    ));
    assert!(!page_matches_goal(
        "https://www.craigslist.org/area/fresno",
        "craigslist: fresno jobs, apartments, for sale",
        "find a laptop"
    ));
}

#[test]
fn same_document_ignores_fragment() {
    assert!(same_document(
        "https://en.wikipedia.org/wiki/Wikipedia:About",
        "https://en.wikipedia.org/wiki/Wikipedia:About#top"
    ));
    assert!(!same_document(
        "https://en.wikipedia.org/wiki/Wikipedia:About",
        "https://en.wikipedia.org/wiki/Dog"
    ));
}

#[test]
fn same_origin_canonicalizes_case_default_port_and_trailing_dot() {
    assert!(same_origin(
        "https://EXAMPLE.com.:443",
        "https://example.com/login"
    ));
    assert!(!same_origin(
        "https://example.com",
        "https://example.com:8443"
    ));
}

#[test]
fn select_drops_current_page_and_excluded_hrefs() {
    let policy = UrlPolicy::permissive();
    let raw = vec![
        target(
            "t6",
            "link",
            "About Wikipedia",
            Some("https://en.wikipedia.org/wiki/Wikipedia:About#footer"),
        ),
        target(
            "t7",
            "link",
            "Help",
            Some("https://en.wikipedia.org/wiki/Help:Contents"),
        ),
        target(
            "t8",
            "link",
            "Dog",
            Some("https://en.wikipedia.org/wiki/Dog"),
        ),
    ];
    let mut exclude = HashSet::new();
    exclude.insert(canonical_page_url(
        "https://en.wikipedia.org/wiki/Help:Contents",
    ));
    let out = select_crawl_targets(
        &raw,
        "page on dogs",
        &policy,
        "https://en.wikipedia.org/wiki/Wikipedia:About",
        false,
        &exclude,
    );
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].id, "t8");
}

#[test]
fn last_hop_dropped_until_a_third_page() {
    let policy = UrlPolicy::permissive();
    let about = "https://en.wikipedia.org/wiki/Wikipedia:About";
    let humans =
        "https://en.wikipedia.org/wiki/Wikipedia:Wikipedia_is_written_by_humans,_for_humans";
    let help = "https://en.wikipedia.org/wiki/Help:Contents";
    let dog = "https://en.wikipedia.org/wiki/Dog";
    let raw = vec![
        target("t6", "link", "About Wikipedia", Some(about)),
        target("t8", "link", "Help", Some(help)),
        target("t9", "link", "Dog", Some(dog)),
    ];
    let mut from_humans = HashSet::new();
    from_humans.insert(canonical_page_url(about));
    let on_humans =
        select_crawl_targets(&raw, "page on dogs", &policy, humans, false, &from_humans);
    let ids: Vec<&str> = on_humans.iter().map(|t| t.id.as_str()).collect();
    assert!(!ids.contains(&"t6"));
    assert!(ids.contains(&"t9"));

    let mut from_help = HashSet::new();
    from_help.insert(canonical_page_url(humans));
    let on_help = select_crawl_targets(&raw, "page on dogs", &policy, help, false, &from_help);
    let ids: Vec<&str> = on_help.iter().map(|t| t.id.as_str()).collect();
    assert!(ids.contains(&"t6"));
    assert!(ids.contains(&"t9"));
}

#[test]
fn rank_dogs_beats_for_humans_essay() {
    let filtered = vec![
        target(
            "t221",
            "link",
            "Wikipedia is written by humans, for humans",
            Some(
                "https://en.wikipedia.org/wiki/Wikipedia:Wikipedia_is_written_by_humans,_for_humans",
            ),
        ),
        target(
            "t6",
            "link",
            "About Wikipedia",
            Some("https://en.wikipedia.org/wiki/Wikipedia:About"),
        ),
        target(
            "t90",
            "link",
            "Dog",
            Some("https://en.wikipedia.org/wiki/Dog"),
        ),
    ];
    let ranked = rank_targets(
        "open the page for the sun in wikipedia, using only in page links try to click to the page on dogs",
        filtered,
    );
    assert_eq!(ranked[0].id, "t90");
}
