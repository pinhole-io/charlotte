use super::*;

/// True when a link operates on the current page instead of leading onward.
///
/// MediaWiki renders page controls as ordinary body links: a section-edit
/// control beside every heading, and a media description page behind every
/// image. A link walk cannot progress through either, so they belong with the
/// navigation chrome. They stay in the menu; they only lose their body slot.
pub(super) fn is_page_furniture(url: &str) -> bool {
    let Ok(parsed) = Url::parse(url) else {
        return false;
    };
    if parsed
        .query_pairs()
        .any(|(key, _)| key == "action" || key == "veaction")
    {
        return true;
    }
    let Some(page) = parsed.path_segments().and_then(Iterator::last) else {
        return false;
    };
    let page = page.to_ascii_lowercase();
    MEDIA_PAGE_PREFIXES
        .iter()
        .any(|prefix| page.starts_with(prefix))
}

pub(super) fn normalize_region(raw: &str) -> String {
    match raw.trim().to_ascii_lowercase().as_str() {
        "nav" => "nav".into(),
        "content" => "content".into(),
        _ => "other".into(),
    }
}

/// Host + path + query, no fragment. Used to detect a no-op follow.
#[must_use]
pub fn canonical_page_url(url: &str) -> String {
    let Ok(mut parsed) = Url::parse(url.trim()) else {
        return url.trim().to_string();
    };
    parsed.set_fragment(None);
    let mut out = parsed.to_string();
    if out.ends_with('/') && parsed.path() != "/" {
        out.pop();
    }
    out
}

/// True when both URLs are the same document (fragments ignored).
#[must_use]
pub fn same_document(a: &str, b: &str) -> bool {
    let left = canonical_page_url(a);
    let right = canonical_page_url(b);
    !left.is_empty() && left == right
}

#[must_use]
pub fn same_origin(a: &str, b: &str) -> bool {
    let Ok(ua) = Url::parse(a) else {
        return false;
    };
    let Ok(ub) = Url::parse(b) else {
        return false;
    };
    ua.scheme() == ub.scheme()
        && canonical_host(&ua) == canonical_host(&ub)
        && ua.port_or_known_default() == ub.port_or_known_default()
}

pub(super) fn canonical_host(url: &Url) -> Option<String> {
    let host = url.host_str()?.trim_end_matches('.').to_ascii_lowercase();
    (!host.is_empty()).then_some(host)
}

pub(super) fn resolve_href(base: &str, href: &str) -> String {
    if let Ok(abs) = Url::parse(href) {
        return abs.to_string();
    }
    if let Ok(base) = Url::parse(base)
        && let Ok(joined) = base.join(href)
    {
        return joined.to_string();
    }
    href.to_string()
}

pub(super) fn tokenize(s: &str) -> HashSet<String> {
    s.to_ascii_lowercase()
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|t| t.len() >= 2)
        .map(ToOwned::to_owned)
        .collect()
}

/// Goal tokens for ranking: drop stopwords, add a simple singular form.
pub(super) fn tokenize_for_rank(s: &str) -> HashSet<String> {
    const STOP: &[&str] = &[
        "page",
        "pages",
        "wiki",
        "wikipedia",
        "the",
        "on",
        "to",
        "from",
        "using",
        "only",
        "in",
        "click",
        "article",
        "link",
        "links",
        "open",
        "try",
        "get",
        "find",
        "reach",
        "for",
        "by",
        "is",
        "as",
        "and",
    ];
    let mut tokens = tokenize(s);
    let extra: Vec<String> = tokens
        .iter()
        .filter(|w| w.len() > 3 && w.ends_with('s') && !w.ends_with("ss"))
        .map(|w| w[..w.len() - 1].to_string())
        .collect();
    tokens.extend(extra);
    tokens.retain(|w| !STOP.contains(&w.as_str()));
    tokens
}

pub(super) fn is_javascript_href(url: &str) -> bool {
    url.trim().to_ascii_lowercase().starts_with("javascript:")
}

pub(super) fn stems_eq(a: &str, b: &str) -> bool {
    if a == b {
        return true;
    }
    let (shorter, longer) = if a.len() < b.len() { (a, b) } else { (b, a) };
    longer.len() > 3 && longer == format!("{shorter}s")
}

/// True when every goal token is the last path segment or a simple plural of it.
pub(super) fn leftover_is_inflection(last: &HashSet<String>, goal: &HashSet<String>) -> bool {
    if last.is_empty() || !last.is_subset(goal) {
        return false;
    }
    goal.iter().all(|g| last.iter().any(|l| stems_eq(l, g)))
}

/// True when the URL path or title matches the crawl goal (token overlap).
///
/// `Dog_food` / “dog food” match. `Sun` does not match “dog food”.
#[must_use]
pub fn page_matches_goal(url: &str, title: &str, goal: &str) -> bool {
    let goal_tokens = tokenize_for_rank(goal);
    if goal_tokens.is_empty() {
        return false;
    }
    let last_seg = last_path_segment_tokens(url);
    if last_seg.len() >= 2 && last_seg.is_subset(&goal_tokens) {
        return true;
    }
    if leftover_is_inflection(&last_seg, &goal_tokens) {
        return true;
    }
    let mut combined = url_path_tokens(url);
    combined.extend(tokenize(title));
    if goal_tokens.is_subset(&combined) {
        return true;
    }
    let overlap = goal_tokens.intersection(&combined).count();
    overlap >= 2 && overlap * 2 >= goal_tokens.len()
}

pub(super) fn url_path_tokens(url: &str) -> HashSet<String> {
    match Url::parse(url) {
        Ok(parsed) => tokenize(parsed.path()),
        Err(_) => tokenize(url),
    }
}

pub(super) fn last_path_segment_tokens(url: &str) -> HashSet<String> {
    let path = match Url::parse(url) {
        Ok(parsed) => parsed.path().to_string(),
        Err(_) => url.to_string(),
    };
    let last = path.rsplit('/').find(|s| !s.is_empty()).unwrap_or("");
    tokenize(last)
}
