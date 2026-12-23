//! Extract a paper's reference list from its own text.

use regex::Regex;
use serde::{Deserialize, Serialize};
use superglue::http::HttpClient;

use crate::browser::url_policy::UrlPolicy;
use crate::error::CharlotteError;
use crate::papers::{
    PaperReadMethod, PaperReadTarget, extract_arxiv_id, normalize_doi, read_paper,
};

const MAX_PAPER_CHARS_FOR_REFS: usize = 250_000;

/// One bibliographic entry extracted from a paper's References section.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PaperReference {
    pub index: usize,
    pub raw: String,
    pub year: Option<u16>,
    pub arxiv_id: Option<String>,
    pub doi: Option<String>,
    pub url: Option<String>,
}

/// References extracted from a paper together with how the paper text was obtained.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PaperReferencesResult {
    pub title: String,
    pub url: String,
    pub source_used: PaperReadMethod,
    pub references: Vec<PaperReference>,
    pub warnings: Vec<String>,
}

/// Read a paper and extract references from its References / Bibliography section.
pub async fn read_paper_references(
    http: &HttpClient,
    policy: &UrlPolicy,
    target: &PaperReadTarget,
    max_refs: usize,
) -> Result<PaperReferencesResult, CharlotteError> {
    let read = read_paper(http, policy, target, MAX_PAPER_CHARS_FOR_REFS).await?;
    let max_refs = max_refs.clamp(1, 200);
    let references = extract_references(&read.markdown, max_refs);
    let mut warnings = read.warnings;
    if references.is_empty() {
        warnings.push(format!(
            "no References section found in {} text",
            read.source_used.as_str()
        ));
    }
    Ok(PaperReferencesResult {
        title: read.title,
        url: read.url,
        source_used: read.source_used,
        references,
        warnings,
    })
}

/// Parse reference entries from extracted paper Markdown or plain text.
#[must_use]
pub fn extract_references(text: &str, max_refs: usize) -> Vec<PaperReference> {
    let Some(section) = slice_references_section(text) else {
        return Vec::new();
    };
    let raw_entries = split_reference_entries(section);
    raw_entries
        .into_iter()
        .take(max_refs)
        .enumerate()
        .map(|(i, raw)| build_reference(i + 1, raw))
        .collect()
}

fn slice_references_section(text: &str) -> Option<&str> {
    let heading_re = Regex::new(
        r"(?im)^(?:#{1,6}\s*|\*\*)?(?:references|bibliography|works cited)(?:\*\*)?\s*:?\s*$",
    )
    .ok()?;
    let last_match = heading_re.find_iter(text).last()?;
    let after = &text[last_match.end()..];

    let appendix_re =
        Regex::new(r"(?im)^(?:#{1,6}\s+)(?:appendix|appendices|supplementary)\b").ok()?;
    if let Some(app) = appendix_re.find(after) {
        Some(&after[..app.start()])
    } else {
        Some(after)
    }
}

fn split_reference_entries(section: &str) -> Vec<String> {
    let numbered_re = Regex::new(r"^\s*(?:\[(\d{1,3})\]|(\d{1,3})\.)\s+(.+)$").ok();
    let mut entries = Vec::new();
    let mut current = String::new();
    let mut saw_numbered = false;

    for raw_line in section.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            if !saw_numbered && !current.is_empty() {
                entries.push(std::mem::take(&mut current));
            }
            continue;
        }
        if line == "---" {
            continue;
        }
        if let Some(ref re) = numbered_re
            && let Some(caps) = re.captures(line)
        {
            saw_numbered = true;
            if !current.is_empty() {
                entries.push(std::mem::take(&mut current));
            }
            current = caps
                .get(3)
                .map(|m| m.as_str().trim().to_string())
                .unwrap_or_default();
            continue;
        }
        if !current.is_empty() {
            current.push(' ');
        }
        current.push_str(line);
    }
    if !current.is_empty() {
        entries.push(current);
    }
    entries
        .into_iter()
        .map(|e| e.split_whitespace().collect::<Vec<_>>().join(" "))
        .filter(|e| e.len() >= 12)
        .collect()
}

fn build_reference(index: usize, raw: String) -> PaperReference {
    let year_re = Regex::new(r"\b(19\d{2}|20[0-3]\d)\b").ok();
    let arxiv_re =
        Regex::new(r"(?i)(?:arXiv:\s*|arxiv\.org/(?:abs|pdf|html)/)(\d{4}\.\d{4,5}(?:v\d+)?)").ok();
    let doi_re = Regex::new(r"(?i)\b(10\.\d{4,9}/[^\s,;)\]]+)").ok();
    let url_re = Regex::new(r#"https?://[^\s<>"')\]]+"#).ok();

    let year = year_re
        .as_ref()
        .and_then(|re| re.find_iter(&raw).last())
        .and_then(|m| m.as_str().parse::<u16>().ok());
    let arxiv_id = arxiv_re
        .as_ref()
        .and_then(|re| re.captures(&raw))
        .and_then(|c| c.get(1))
        .and_then(|m| extract_arxiv_id(m.as_str()));
    let doi = doi_re
        .as_ref()
        .and_then(|re| re.find(&raw))
        .and_then(|m| normalize_doi(m.as_str()));
    let url = url_re
        .as_ref()
        .and_then(|re| re.find(&raw))
        .map(|m| m.as_str().trim_end_matches(['.', ',', ';']).to_string());

    PaperReference {
        index,
        raw,
        year,
        arxiv_id,
        doi,
        url,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_numbered_references_and_metadata() {
        let md = "\
# Introduction

Some body text citing [1].

## References

[1] Ashish Vaswani et al. Attention Is All You Need. NeurIPS 2017. arXiv:1706.03762.
[2] Patrick Lewis et al. Retrieval-Augmented Generation. 2020. https://doi.org/10.1145/123456.789

## Appendix A

Not a reference.
";
        let refs = extract_references(md, 20);
        assert_eq!(refs.len(), 2);
        assert_eq!(refs[0].index, 1);
        assert_eq!(refs[0].year, Some(2017));
        assert_eq!(refs[0].arxiv_id.as_deref(), Some("1706.03762"));
        assert_eq!(refs[1].doi.as_deref(), Some("10.1145/123456.789"));
        assert_eq!(
            refs[1].url.as_deref(),
            Some("https://doi.org/10.1145/123456.789")
        );
    }
}
