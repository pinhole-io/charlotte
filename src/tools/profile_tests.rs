use super::*;

#[test]
fn quick_profile_exposes_only_search_and_scrape_many() {
    assert_eq!(
        charlotte_tool_names(CharlotteToolProfile::Quick),
        &["web_search", "scrape_many"]
    );
}

#[test]
fn full_profile_exposes_reads_and_agentic_crawl_only() {
    let names = charlotte_tool_names(CharlotteToolProfile::Full);
    assert!(names.contains(&"web_search"));
    assert!(names.contains(&"fetch"));
    assert_eq!(names.get(1), Some(&"fetch"));
    assert!(names.contains(&"scrape_many"));
    assert!(names.contains(&"site_crawl_chunks"));
    assert!(names.contains(&"agentic_crawl"));
    for banned in [
        "navigate",
        "click",
        "type",
        "fill",
        "press_key",
        "scroll",
        "select_option",
        "eval_js",
        "cdp",
        "switch_tab",
    ] {
        assert!(
            !names.contains(&banned),
            "Full profile must not expose {banned}; System One owns page actions"
        );
    }
}

#[test]
fn selected_tool_specs_apply_host_limits_without_browser_resources() {
    let limits = CharlotteToolLimits {
        max_search_results: 7,
        max_crawl_pages: 9,
        max_crawl_steps: 11,
        crawl_timeout: std::time::Duration::from_secs(30),
        respect_robots: true,
    };
    let specs = charlotte_tool_specs(
        &[
            CharlotteTool::WebSearch,
            CharlotteTool::Fetch,
            CharlotteTool::AgenticCrawl,
        ],
        &limits,
    )
    .expect("valid selected schemas");

    assert_eq!(specs[0].name, "web_search");
    assert_eq!(
        specs[0].parameters_schema["properties"]["max_results"]["maximum"],
        7
    );
    assert_eq!(
        specs[0].parameters_schema["properties"]["max_results"]["default"],
        7
    );
    assert_eq!(specs[1].name, "fetch");
    assert_eq!(
        specs[1].parameters_schema["properties"]["url"]["type"],
        "string"
    );
    assert_eq!(specs[2].name, "agentic_crawl");
    assert_eq!(
        specs[2].parameters_schema["properties"]["max_pages"]["maximum"],
        9
    );
    assert_eq!(
        specs[2].parameters_schema["properties"]["max_pages"]["default"],
        9
    );
    assert_eq!(
        specs[2].parameters_schema["properties"]["max_steps"]["maximum"],
        11
    );
    assert_eq!(
        specs[2].parameters_schema["properties"]["respect_robots"]["default"],
        true
    );

    let default_specs = charlotte_tool_specs(
        &[CharlotteTool::AgenticCrawl],
        &CharlotteToolLimits::default(),
    )
    .expect("valid default schema");
    assert_eq!(
        default_specs[0].parameters_schema["properties"]["max_pages"]["default"],
        50
    );
}
