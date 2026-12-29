use super::*;

#[test]
fn html_to_markdown_heading_and_paragraph() {
    let html = "<html><body><h1>Title</h1><p>Hello world.</p></body></html>";
    let (md, _) = html_to_markdown_limited(html, 10_000).unwrap();
    assert!(md.contains("Title"), "markdown: {md}");
    assert!(md.contains("Hello world"), "markdown: {md}");
}

#[test]
fn keeps_main_content_and_drops_skip_nav() {
    let html = r##"<!DOCTYPE html><html><body>
            <a href="#mainContent">Skip to main content</a>
            <a href="#sectionNav">Skip to section navigation</a>
            <nav id="sectionNav"><a href="/news">Newsroom</a></nav>
            <main id="mainContent">
                <a href="#sectionNav">Skip to section navigation</a>
                <h1>Intuit Reports Results</h1><p>Revenue grew in the quarter.</p>
            </main>
            <footer>Copyright Intuit</footer>
        </body></html>"##;
    let (md, _) = html_to_markdown_limited(html, 10_000).unwrap();
    assert!(md.contains("Intuit Reports Results"), "{md}");
    assert!(md.contains("Revenue grew"), "{md}");
    assert!(!md.to_ascii_lowercase().contains("skip to"), "{md}");
    assert!(!md.contains("Newsroom"), "{md}");
    assert!(!md.contains("Copyright"), "{md}");
}

#[test]
fn strips_script_and_style() {
    let html = "<body><script>x=1</script><style>.a{}</style><p>Keep</p></body>";
    let prepared = prepare_body_html_from_document(&format!("<html>{html}</html>"));
    assert!(!prepared.body_html.contains("<script"));
    assert!(!prepared.body_html.contains("<style"));
    assert!(prepared.body_html.contains("Keep"));
}

#[test]
fn focus_ranks_price_section() {
    let md =
        "# Product\nIron Flask bottle\n\n## Shipping\nWe ship fast.\n\n## Price\n$29.99 today\n";
    let (focused, _, stats) = apply_focus_and_limit(md, Some("price"), 500);
    assert!(stats.focus_applied);
    assert!(focused.contains("29.99") || focused.contains("Price"));
}

#[test]
fn post_process_strips_javascript_links() {
    let md = "Click [here](javascript:void(0)) now";
    let out = post_process_markdown(md);
    assert!(!out.contains("javascript"));
    assert!(out.contains("here"));
}

#[test]
fn truncate_str_by_bytes_respects_utf8_boundary() {
    let s = "ééé";
    assert_eq!(truncate_str_by_bytes(s, 5), "éé");
}

#[test]
fn clamp_agent_limits() {
    assert_eq!(clamp_agent_markdown_chars(0), 1);
    assert_eq!(clamp_agent_markdown_chars(50_000), 50_000);
    assert_eq!(
        clamp_agent_markdown_chars(500_000),
        AGENT_MAX_MARKDOWN_CHARS_CAP
    );
}
