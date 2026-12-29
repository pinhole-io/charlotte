//! HTML → Markdown conversion (MarkItDown-style) with optional focus ranking.

use std::cmp::Ordering;

use htmd::HtmlToMarkdown;
use htmd::options::{HeadingStyle, Options};
use regex::Regex;
use scraper::{Html, Selector};
use serde_json::{Value, json};

use crate::error::CharlotteError;

mod strip;

#[cfg(test)]
use strip::post_process_markdown;
use strip::{
    convert_html_to_markdown, document_title, focus_terms_from_query, heading_level, score_section,
    section_char_len, strip_nav_and_aside, strip_script_and_style_tags, strip_skip_links,
    truncate_chars_clone,
};

/// Default markdown length for agent tool calls (~8k tokens). Keeps multi-page sessions within typical model context.
pub const AGENT_DEFAULT_MAX_MARKDOWN_CHARS: usize = 32_000;
/// Upper bound when the model explicitly requests a higher `max_markdown_chars`.
pub const AGENT_MAX_MARKDOWN_CHARS_CAP: usize = 100_000;
/// Default HTML byte budget before Markdown conversion in agent tools.
pub const AGENT_DEFAULT_MAX_HTML_BYTES: usize = 600_000;
/// Upper bound for explicit `max_html_bytes` on agent tools.
pub const AGENT_MAX_HTML_BYTES_CAP: usize = 2_000_000;

const STOPWORDS: &[&str] = &[
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how", "in", "is", "it", "of",
    "on", "or", "that", "the", "this", "to", "was", "what", "when", "where", "which", "who",
    "with",
];

/// Clamp an agent-requested markdown limit to [`AGENT_MAX_MARKDOWN_CHARS_CAP`].
pub fn clamp_agent_markdown_chars(n: usize) -> usize {
    n.clamp(1, AGENT_MAX_MARKDOWN_CHARS_CAP)
}

/// Clamp an agent-requested HTML byte limit to [`AGENT_MAX_HTML_BYTES_CAP`].
pub fn clamp_agent_html_bytes(n: usize) -> usize {
    n.clamp(1, AGENT_MAX_HTML_BYTES_CAP)
}

/// Truncate `s` to at most `max` UTF-8 bytes on a char boundary.
pub fn truncate_str_by_bytes(s: &str, max: usize) -> &str {
    if s.len() <= max {
        return s;
    }
    let mut end = max;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

/// Result of MarkItDown-style page conversion.
#[derive(Debug, Clone)]
pub struct PageMarkdownResult {
    pub title: Option<String>,
    pub markdown: String,
    pub truncated: bool,
    pub cleanup: PageMarkdownCleanup,
}

/// Metadata about conversion and optional focus filtering.
#[derive(Debug, Clone)]
pub struct PageMarkdownCleanup {
    pub body_only: bool,
    pub focus_applied: bool,
    pub sections_total: usize,
    pub sections_included: usize,
}

impl PageMarkdownCleanup {
    pub fn to_json(&self) -> Value {
        json!({
            "body_only": self.body_only,
            "focus_applied": self.focus_applied,
            "sections_total": self.sections_total,
            "sections_included": self.sections_included,
        })
    }
}

/// Prepared body HTML and document title from a full HTML document.
#[derive(Debug, Clone)]
pub struct PreparedHtml {
    pub body_html: String,
    pub title: Option<String>,
}

/// Extract the main content region and `<title>` from a full HTML document.
///
/// Prefers `main`, `[role=main]`, `#mainContent`, `#content`, then `article`.
/// Drops skip links and navigation chrome. Strips script and style.
pub fn prepare_body_html_from_document(html: &str) -> PreparedHtml {
    let doc = Html::parse_document(html);
    let title = document_title(&doc);
    PreparedHtml {
        body_html: content_region_html(&doc, html),
        title,
    }
}

/// Convert a full HTML **document** to focused Markdown (crawl path).
pub fn document_html_to_markdown(
    html: &str,
    focus: Option<&str>,
    max_html_bytes: usize,
    max_markdown_chars: usize,
) -> Result<PageMarkdownResult, CharlotteError> {
    let truncated_doc = truncate_str_by_bytes(html, max_html_bytes);
    let title = prepare_body_html_from_document(truncated_doc).title;
    // Pass the full document so main-content extraction runs once.
    body_html_to_markdown(
        truncated_doc,
        title.as_deref(),
        focus,
        max_html_bytes,
        max_markdown_chars,
    )
}

/// Convert a **body** HTML snapshot (`document.body.outerHTML`) to Markdown (browser path).
pub fn body_html_to_markdown(
    body_html: &str,
    title: Option<&str>,
    focus: Option<&str>,
    max_html_bytes: usize,
    max_markdown_chars: usize,
) -> Result<PageMarkdownResult, CharlotteError> {
    let truncated = truncate_str_by_bytes(body_html, max_html_bytes);
    let html_truncated = truncated.len() < body_html.len();
    let doc = Html::parse_document(truncated);
    let cleaned = content_region_html(&doc, truncated);
    let md = convert_html_to_markdown(&cleaned)?;
    let (markdown, md_truncated, cleanup) = apply_focus_and_limit(&md, focus, max_markdown_chars);
    Ok(PageMarkdownResult {
        title: title
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string),
        markdown,
        truncated: html_truncated || md_truncated,
        cleanup: PageMarkdownCleanup {
            body_only: true,
            focus_applied: cleanup.focus_applied,
            sections_total: cleanup.sections_total,
            sections_included: cleanup.sections_included,
        },
    })
}

/// Convert HTML to Markdown, skipping script/style/noscript, then truncate to `max_md_chars`.
/// Returns `(markdown, truncated)` where `truncated` is true if output was cut to the limit.
pub fn html_to_markdown_limited(
    html: &str,
    max_md_chars: usize,
) -> Result<(String, bool), CharlotteError> {
    let prepared = prepare_body_html_from_document(html);
    let md = convert_html_to_markdown(&prepared.body_html)?;
    let truncated = md.chars().count() > max_md_chars;
    Ok((truncate_chars_clone(&md, max_md_chars), truncated))
}

/// Split markdown into logical sections (lead + heading-delimited blocks).
pub fn split_markdown_sections(text: &str) -> Vec<String> {
    let normalized = text.replace("\r\n", "\n");
    let lines: Vec<&str> = normalized.split('\n').collect();
    if lines.is_empty() {
        return Vec::new();
    }

    let mut heads: Vec<(usize, usize)> = Vec::new();
    for (i, line) in lines.iter().enumerate() {
        if let Some(level) = heading_level(line) {
            heads.push((i, level));
        }
    }

    if heads.is_empty() {
        let t = normalized.trim();
        return if t.is_empty() {
            Vec::new()
        } else {
            vec![t.to_string()]
        };
    }

    let mut sections: Vec<String> = Vec::new();
    if heads[0].0 > 0 {
        let pre = lines[..heads[0].0].join("\n");
        if !pre.trim().is_empty() {
            sections.push(pre);
        }
    }
    for i in 0..heads.len() {
        let start = heads[i].0;
        let level = heads[i].1;
        let end_line = heads[(i + 1)..]
            .iter()
            .find(|(_, lev)| *lev <= level)
            .map(|(ln, _)| *ln)
            .unwrap_or(lines.len());
        let body = lines[start..end_line].join("\n");
        if !body.trim().is_empty() {
            sections.push(body);
        }
    }
    sections
}

struct FocusPackResult {
    focus_applied: bool,
    sections_total: usize,
    sections_included: usize,
}

fn apply_focus_and_limit(
    md: &str,
    focus: Option<&str>,
    max_chars: usize,
) -> (String, bool, FocusPackResult) {
    let sections = split_markdown_sections(md);
    let sections_total = sections.len().max(1);

    let focus_terms = focus.map(focus_terms_from_query).filter(|t| !t.is_empty());

    if focus_terms.is_none() {
        let truncated = md.chars().count() > max_chars;
        return (
            truncate_chars_clone(md, max_chars),
            truncated,
            FocusPackResult {
                focus_applied: false,
                sections_total,
                sections_included: sections.len(),
            },
        );
    }

    let terms = focus_terms.unwrap();
    let mut scored: Vec<(usize, f64, usize)> = sections
        .iter()
        .enumerate()
        .map(|(i, sec)| (i, score_section(sec, &terms), section_char_len(sec)))
        .collect();

    // Always include lead section (index 0) when present.
    let mut included: Vec<usize> = Vec::new();
    let mut char_budget = 0usize;
    let mut truncated = false;

    if let Some((0, _, len)) = scored.first().copied() {
        if len <= max_chars {
            included.push(0);
            char_budget += len;
        } else {
            let lead = truncate_chars_clone(&sections[0], max_chars);
            return (
                lead,
                true,
                FocusPackResult {
                    focus_applied: true,
                    sections_total,
                    sections_included: 1,
                },
            );
        }
    }

    scored.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });

    for (idx, _score, len) in scored {
        if included.contains(&idx) {
            continue;
        }
        let sep = if included.is_empty() { 0 } else { 2 };
        if char_budget + sep + len > max_chars {
            truncated = true;
            continue;
        }
        char_budget += sep + len;
        included.push(idx);
    }

    included.sort_unstable();
    let parts: Vec<String> = included.into_iter().map(|i| sections[i].clone()).collect();
    if parts.is_empty() {
        let truncated = md.chars().count() > max_chars;
        return (
            truncate_chars_clone(md, max_chars),
            truncated,
            FocusPackResult {
                focus_applied: true,
                sections_total,
                sections_included: 0,
            },
        );
    }

    let joined = parts.join("\n\n");
    let out_truncated = truncated || joined.chars().count() > max_chars;
    let sections_included = parts.len();
    (
        truncate_chars_clone(&joined, max_chars),
        out_truncated,
        FocusPackResult {
            focus_applied: true,
            sections_total,
            sections_included,
        },
    )
}

/// Minimum alphanumeric characters before a main region replaces the body.
const MIN_MAIN_REGION_ALNUM: usize = 80;

const MAIN_REGION_SELECTORS: &[&str] = &[
    "main",
    "[role=\"main\"]",
    "#mainContent",
    "#content",
    "article",
];

/// HTML of the page content: the main region when it has real text, otherwise the body.
///
/// Skip links and `nav` / `aside` chrome are removed. Script and style tags are removed.
fn content_region_html(doc: &Html, fallback: &str) -> String {
    let raw = main_region_inner_html(doc).unwrap_or_else(|| body_inner_html(doc, fallback));
    let without_chrome = strip_nav_and_aside(&raw);
    strip_skip_links(&strip_script_and_style_tags(&without_chrome))
}

fn main_region_inner_html(doc: &Html) -> Option<String> {
    for selector in MAIN_REGION_SELECTORS {
        let Ok(sel) = Selector::parse(selector) else {
            continue;
        };
        if let Some(el) = doc.select(&sel).next() {
            let inner = el.inner_html();
            let alnum = inner.chars().filter(|c| c.is_alphanumeric()).count();
            if alnum >= MIN_MAIN_REGION_ALNUM {
                return Some(inner);
            }
        }
    }
    None
}

fn body_inner_html(doc: &Html, fallback: &str) -> String {
    let body_sel = Selector::parse("body").expect("valid body selector");
    doc.select(&body_sel)
        .next()
        .map(|el| el.inner_html())
        .unwrap_or_else(|| fallback.to_string())
}

#[cfg(test)]
mod tests;
