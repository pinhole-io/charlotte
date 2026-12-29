use super::*;

/// Drop `nav` and `aside` subtrees from HTML that scraper already serialized.
pub(super) fn strip_nav_and_aside(html: &str) -> String {
    let doc = Html::parse_document(html);
    let Ok(sel) = Selector::parse("nav, aside, [role=\"navigation\"], [role=\"banner\"]") else {
        return html.to_string();
    };
    let body = body_inner_html(&doc, html);
    let mut chunks: Vec<String> = doc.select(&sel).map(|el| el.html()).collect();
    chunks.sort_by_key(|chunk| std::cmp::Reverse(chunk.len()));
    let mut out = body;
    for chunk in chunks {
        if chunk.is_empty() {
            continue;
        }
        out = out.replace(&chunk, "");
    }
    out
}

pub(super) fn strip_skip_links(html: &str) -> String {
    static SKIP: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    let skip = SKIP.get_or_init(|| {
        Regex::new(r#"(?is)<a\b[^>]*\bhref\s*=\s*["']#[^"']*["'][^>]*>\s*skip\s+to\b[^<]*</a>"#)
            .expect("skip link regex")
    });
    skip.replace_all(html, "").to_string()
}

pub(super) fn convert_html_to_markdown(html: &str) -> Result<String, CharlotteError> {
    let converter = HtmlToMarkdown::builder()
        .skip_tags(vec!["script", "style", "noscript", "nav", "aside"])
        .options(Options {
            heading_style: HeadingStyle::Atx,
            ..Default::default()
        })
        .build();

    match converter.convert(html) {
        Ok(md) => Ok(post_process_markdown(&md)),
        Err(_) => Ok(post_process_markdown(&html_to_plain_text(html))),
    }
}

pub(super) fn html_to_plain_text(html: &str) -> String {
    let wrapped = format!("<html><body>{html}</body></html>");
    let doc = Html::parse_document(&wrapped);
    let body_sel = Selector::parse("body").expect("valid body selector");
    doc.select(&body_sel)
        .next()
        .map(|el| el.text().collect::<Vec<_>>().join("\n"))
        .unwrap_or_default()
}

pub(super) fn document_title(doc: &Html) -> Option<String> {
    let sel = Selector::parse("title").ok()?;
    let t = doc.select(&sel).next()?.text().collect::<String>();
    let t = t.trim();
    if t.is_empty() {
        None
    } else {
        Some(t.to_string())
    }
}

pub(super) fn strip_script_and_style_tags(html: &str) -> String {
    static SCRIPT: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    static STYLE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    let script = SCRIPT
        .get_or_init(|| Regex::new(r"(?is)<script\b[^>]*>.*?</script>").expect("script regex"));
    let style =
        STYLE.get_or_init(|| Regex::new(r"(?is)<style\b[^>]*>.*?</style>").expect("style regex"));
    let s = script.replace_all(html, "");
    style.replace_all(&s, "").to_string()
}

pub(super) fn post_process_markdown(md: &str) -> String {
    static DATA_IMG: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    static BLANK: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    static BAD_LINK: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();

    let bad = BAD_LINK.get_or_init(|| {
        Regex::new(r"(?i)\[([^\]]*)\]\((?:javascript|data|mailto|tel):[^)]*\)")
            .expect("bad link regex")
    });
    let data_img = DATA_IMG
        .get_or_init(|| Regex::new(r"!\[([^\]]*)\]\(data:[^)]{80,}\)").expect("data img regex"));
    let blank = BLANK.get_or_init(|| Regex::new(r"\n{3,}").expect("blank regex"));

    let mut s = bad.replace_all(md, "$1").to_string();
    s = data_img.replace_all(&s, "![$1](data:...)").to_string();
    s = blank.replace_all(&s, "\n\n").to_string();
    s.trim().to_string()
}

pub(super) fn heading_level(line: &str) -> Option<usize> {
    let t = line.trim_start();
    if !t.starts_with('#') {
        return None;
    }
    let n = t.chars().take_while(|c| *c == '#').count();
    if !(1..=6).contains(&n) {
        return None;
    }
    match t.chars().nth(n) {
        None => Some(n),
        Some(c) if c.is_whitespace() => Some(n),
        _ => None,
    }
}

pub(super) fn focus_terms_from_query(focus: &str) -> Vec<String> {
    focus
        .to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .map(str::trim)
        .filter(|w| w.len() >= 3 && !STOPWORDS.contains(w))
        .map(str::to_string)
        .collect()
}

pub(super) fn score_section(section: &str, terms: &[String]) -> f64 {
    if terms.is_empty() {
        return 0.0;
    }
    let lower = section.to_lowercase();
    let mut score = 0.0;
    let first_line = section.lines().next().unwrap_or("").to_lowercase();
    for term in terms {
        let count = lower.matches(term.as_str()).count();
        if count > 0 {
            score += count as f64;
        }
        if first_line.contains(term.as_str()) {
            score += 2.0;
        }
    }
    score
}

pub(super) fn section_char_len(s: &str) -> usize {
    s.chars().count()
}

pub(super) fn truncate_chars_clone(s: &str, max_chars: usize) -> String {
    let n = s.chars().count();
    if n <= max_chars {
        return s.to_string();
    }
    s.chars().take(max_chars).collect()
}
