use super::*;
use serde_json::json;

#[test]
fn observe_reads_article_paragraphs() {
    for source in [OBSERVE_JS, GET_LINKS_JS] {
        assert!(source.contains("function charlottePageText"));
        assert!(source.contains("function charlotteCleanText"));
        assert!(source.contains("markdown: body.slice(0, 8000)"));
        assert!(source.contains("const body = charlottePageText()"));
        assert!(
            source.contains(
                "proseText.length >= 400 && proseText.length * 2 >= cleanRootText.length"
            )
        );
        assert!(!source.contains("document.body.innerText"));
    }
}

#[test]
fn charlotte_page_text_preserves_non_paragraph_content_and_skips_chrome() {
    for source in [OBSERVE_JS, GET_LINKS_JS] {
        assert!(source.contains("nav, aside, footer, header, script, style, noscript"));
        assert!(source.contains("st.display === \"none\""));
        assert!(source.contains("\"TABLE\""));
        assert!(source.contains("return cleanRootText;"));
    }
}

#[test]
fn tid_selector_accepts_t_ids() {
    assert_eq!(
        tid_selector("t1").expect("sel"),
        r#"[data-charlotte-tid="t1"]"#
    );
    assert!(tid_selector("").is_err());
    assert!(tid_selector("t1]; attack").is_err());
}

#[test]
fn observe_page_from_eval_unwraps_evaluate_js() {
    let raw = json!({
        "ok": true,
        "value": {
            "title": "Dog food",
            "url": "https://en.wikipedia.org/wiki/Dog_food",
            "markdown": "Dog food is food for dogs.",
            "targets": [
                {"id": "t1", "kind": "link", "label": "Dog", "href": "/wiki/Dog"}
            ],
            "scroll_y": 2400,
            "viewport_h": 800,
            "scroll_height": 3200,
            "at_top": false,
            "at_bottom": true
        }
    });
    let page = observe_page_from_eval(&raw).expect("page");
    assert_eq!(page.title, "Dog food");
    assert_eq!(page.url, "https://en.wikipedia.org/wiki/Dog_food");
    assert!(page.at_page_bottom());
    assert_eq!(page.targets.len(), 1);
    assert_eq!(page.targets[0].id, "t1");
    assert_eq!(page.targets[0].kind, "link");
    assert_eq!(page.targets[0].region, "");
    assert!(!page.targets[0].in_viewport);
}

#[test]
fn observe_page_from_eval_parses_json_string_value() {
    let inner = json!({
        "title": "Sun",
        "url": "https://en.wikipedia.org/wiki/Sun",
        "markdown": "The Sun",
        "targets": []
    });
    let raw = json!({ "ok": true, "value": inner.to_string() });
    let page = observe_page_from_eval(&raw).expect("page");
    assert_eq!(page.title, "Sun");
    assert!(page.targets.is_empty());
}
