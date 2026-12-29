//! Filter and rank observe targets before they go to System One.

use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};
use url::Url;

use crate::browser::url_policy::UrlPolicy;

mod page;

pub use page::{canonical_page_url, page_matches_goal, same_document, same_origin};
use page::{
    is_javascript_href, is_page_furniture, last_path_segment_tokens, normalize_region,
    resolve_href, tokenize_for_rank,
};

/// Interactive element returned by the sidecar `observe` / `get_links` command.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct RawTarget {
    pub id: String,
    pub kind: String,
    #[serde(default)]
    pub label: String,
    #[serde(default)]
    pub href: Option<String>,
    /// `nav`, `content`, or `other`. Empty deserializes as `other`.
    #[serde(default)]
    pub region: String,
    /// Nearest preceding heading, clipped to 60 characters.
    #[serde(default)]
    pub section: String,
    #[serde(default)]
    pub in_viewport: bool,
}

/// Links of one page region and heading, in first-seen order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LinkSection {
    pub key: String,
    pub label: String,
    pub links: Vec<RawTarget>,
}

/// One page snapshot from the sidecar.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct ObservePage {
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub url: String,
    #[serde(default)]
    pub markdown: String,
    #[serde(default)]
    pub targets: Vec<RawTarget>,
    #[serde(default)]
    pub scroll_y: u32,
    #[serde(default)]
    pub viewport_h: u32,
    #[serde(default)]
    pub scroll_height: u32,
    #[serde(default)]
    pub at_top: bool,
    #[serde(default)]
    pub at_bottom: bool,
}

const SCROLL_SLACK: u32 = 8;

impl ObservePage {
    /// True when the viewport is at the bottom (or the page does not scroll).
    #[must_use]
    pub fn at_page_bottom(&self) -> bool {
        if self.at_bottom {
            return true;
        }
        if self.scroll_height == 0 || self.viewport_h == 0 {
            return false;
        }
        self.scroll_y.saturating_add(self.viewport_h) + SCROLL_SLACK >= self.scroll_height
    }

    /// True when the viewport is at the top of the page.
    #[must_use]
    pub fn at_page_top(&self) -> bool {
        self.at_top || self.scroll_y <= SCROLL_SLACK
    }
}

/// Allowed target kinds after filter.
const KINDS: &[&str] = &["link", "button", "input", "select"];

pub const RAW_TARGET_CAP: usize = 1500;
pub const LABEL_CLIP: usize = 80;
pub const SECTION_CLIP: usize = 60;
pub const GOAL_CLIP: usize = 2000;
pub const TITLE_CLIP: usize = 120;
pub const EXCERPT_CLIP: usize = 2000;

/// Truncate to `max` Unicode scalars and add an ellipsis when clipped.
#[must_use]
pub fn clip_chars(s: &str, max: usize) -> String {
    let count = s.chars().count();
    if count <= max {
        return s.to_string();
    }
    let mut out: String = s.chars().take(max).collect();
    out.push('…');
    out
}

/// Keep a target when kind, label, and UrlPolicy pass. Origin filter is opt-in.
pub fn filter_targets(
    raw: &[RawTarget],
    policy: &UrlPolicy,
    seed_url: &str,
    same_origin_only: bool,
) -> Vec<RawTarget> {
    let mut out = Vec::new();
    for (index, t) in raw.iter().take(RAW_TARGET_CAP).enumerate() {
        let kind = t.kind.trim().to_ascii_lowercase();
        if !KINDS.contains(&kind.as_str()) {
            continue;
        }
        let label = clip_chars(t.label.trim(), LABEL_CLIP);
        if label.is_empty() {
            continue;
        }
        let href = t
            .href
            .as_deref()
            .map(str::trim)
            .filter(|h| !h.is_empty())
            .map(|h| resolve_href(seed_url, h));
        if let Some(ref url) = href {
            if policy.check(url).is_err() {
                continue;
            }
            if same_origin_only && !same_origin(seed_url, url) {
                continue;
            }
            if is_javascript_href(url) {
                continue;
            }
        }
        let furniture = href.as_deref().is_some_and(is_page_furniture);
        out.push(RawTarget {
            id: if t.id.trim().is_empty() {
                format!("t{}", index + 1)
            } else {
                t.id.trim().to_string()
            },
            kind,
            label,
            href,
            region: if furniture {
                "nav".into()
            } else {
                normalize_region(&t.region)
            },
            // Furniture carries the heading it sat under. Dropping it collapses
            // one edit control per heading into a single nav group.
            section: if furniture {
                String::new()
            } else {
                clip_chars(t.section.trim(), SECTION_CLIP)
            },
            in_viewport: t.in_viewport,
        });
    }
    out
}

/// Score by goal overlap: last path segment counts double, then label.
/// Keep every target. System One pages the list across requests.
#[must_use]
pub fn rank_targets(goal: &str, filtered: Vec<RawTarget>) -> Vec<RawTarget> {
    let goal_tokens = tokenize_for_rank(goal);
    let mut scored: Vec<(usize, usize, RawTarget)> = filtered
        .into_iter()
        .enumerate()
        .map(|(ord, t)| {
            let label_score = tokenize_for_rank(&t.label)
                .intersection(&goal_tokens)
                .count();
            let path_score = t
                .href
                .as_deref()
                .map(last_path_segment_tokens)
                .map(|seg| seg.intersection(&goal_tokens).count())
                .unwrap_or(0);
            let score = path_score.saturating_mul(2).saturating_add(label_score);
            (score, ord, t)
        })
        .collect();
    scored.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
    scored.into_iter().map(|(_, _, t)| t).collect()
}

/// Filter then rank. Used for the observed click/type menu only.
#[must_use]
pub fn select_crawl_targets(
    raw: &[RawTarget],
    goal: &str,
    policy: &UrlPolicy,
    page_url: &str,
    same_origin_only: bool,
    exclude_hrefs: &HashSet<String>,
) -> Vec<RawTarget> {
    rank_targets(
        goal,
        filter_observed_targets(raw, policy, page_url, same_origin_only, exclude_hrefs),
    )
}

/// Policy-safe observed targets. Buttons without href stay in the click/type list.
#[must_use]
pub fn filter_observed_targets(
    raw: &[RawTarget],
    policy: &UrlPolicy,
    page_url: &str,
    same_origin_only: bool,
    exclude_hrefs: &HashSet<String>,
) -> Vec<RawTarget> {
    filter_targets(raw, policy, page_url, same_origin_only)
        .into_iter()
        .filter(|t| match &t.href {
            Some(href) => {
                !same_document(page_url, href) && !exclude_hrefs.contains(&canonical_page_url(href))
            }
            None => true,
        })
        .collect()
}

/// Distinct followable hrefs. First occurrence wins. No keyword cut.
#[must_use]
pub fn filter_follow_candidates(
    raw: &[RawTarget],
    policy: &UrlPolicy,
    page_url: &str,
    same_origin_only: bool,
    exclude_hrefs: &HashSet<String>,
) -> Vec<RawTarget> {
    let mut seen = HashSet::new();
    filter_targets(raw, policy, page_url, same_origin_only)
        .into_iter()
        .filter(|t| {
            let Some(href) = t.href.as_deref() else {
                return false;
            };
            if same_document(page_url, href) {
                return false;
            }
            let key = canonical_page_url(href);
            if exclude_hrefs.contains(&key) {
                return false;
            }
            seen.insert(key)
        })
        .collect()
}

/// Drop hrefs already followed from this page. They stay available from other pages.
#[must_use]
pub fn without_tried_follows(candidates: Vec<RawTarget>, tried_hrefs: &[String]) -> Vec<RawTarget> {
    let banned: HashSet<String> = tried_hrefs.iter().map(|h| canonical_page_url(h)).collect();
    candidates
        .into_iter()
        .filter(|t| {
            t.href
                .as_deref()
                .is_none_or(|href| !banned.contains(&canonical_page_url(href)))
        })
        .collect()
}

/// Group followable links by `(region, section)`. Content first. Nav and
/// unclassified chrome (`other`) last.
///
/// Grouping is only reading order. System One does not pick a heading first.
#[must_use]
pub fn group_link_sections(filtered: Vec<RawTarget>) -> Vec<LinkSection> {
    let mut body_order: Vec<(String, String)> = Vec::new();
    let mut nav_order: Vec<(String, String)> = Vec::new();
    let mut buckets: HashMap<(String, String), Vec<RawTarget>> = HashMap::new();
    for t in filtered {
        let region = normalize_region(&t.region);
        let section = t.section.clone();
        let key = (region.clone(), section.clone());
        if !buckets.contains_key(&key) {
            if region == "nav" || region == "other" {
                nav_order.push(key.clone());
            } else {
                body_order.push(key.clone());
            }
        }
        buckets.entry(key).or_default().push(t);
    }
    let mut sections = Vec::new();
    for group_key in body_order.into_iter().chain(nav_order) {
        let Some(links) = buckets.remove(&group_key) else {
            continue;
        };
        let (region, section) = group_key;
        sections.push(LinkSection {
            key: String::new(),
            label: section_label(&region, &section, &links),
            links,
        });
    }
    for (index, section) in sections.iter_mut().enumerate() {
        section.key = format!("s{:02}", index + 1);
    }
    sections
}

/// Flatten grouped links in reading order. System One pages the list across requests.
#[must_use]
pub fn follow_menu(sections: &[LinkSection]) -> Vec<RawTarget> {
    sections
        .iter()
        .flat_map(|s| s.links.iter().cloned())
        .collect()
}

fn section_label(region: &str, section: &str, links: &[RawTarget]) -> String {
    let samples: Vec<&str> = links
        .iter()
        .map(|t| t.label.as_str())
        .filter(|s| !s.is_empty())
        .take(3)
        .collect();
    let sample = if samples.is_empty() {
        String::new()
    } else {
        format!(" · {}", samples.join(", "))
    };
    if section.is_empty() {
        format!("{region} · {} links{sample}", links.len())
    } else {
        format!("{region} · {section} · {} links{sample}", links.len())
    }
}

/// Page prefixes for media description pages, raw and percent-encoded.
const MEDIA_PAGE_PREFIXES: &[&str] = &[
    "file:", "file%3a", "image:", "image%3a", "media:", "media%3a",
];

#[cfg(test)]
mod tests;
