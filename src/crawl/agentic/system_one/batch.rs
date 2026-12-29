use super::*;

pub(super) fn follow_batch_count(len: usize) -> usize {
    if len == 0 {
        return 0;
    }
    len.div_ceil(SYSTEM_ONE_BATCH_CAP)
}

pub(super) fn resolve_name_batch<'a>(raw: &str, batches: &[&'a [String]]) -> Option<&'a [String]> {
    resolve_index(raw).and_then(|i| batches.get(i).copied())
}

pub(super) fn resolve_index(raw: &str) -> Option<usize> {
    let rest = raw.strip_prefix('b').or_else(|| raw.strip_prefix('p'))?;
    let n: usize = rest.parse().ok()?;
    n.checked_sub(1)
}

pub(super) fn batch_option_key(index: usize) -> String {
    format!("b{:02}", index + 1)
}

pub(super) fn batch_option_desc(
    index: usize,
    batches: &[&[RawTarget]],
    batch: &[RawTarget],
) -> String {
    let samples: Vec<&str> = batch
        .iter()
        .map(|t| t.label.as_str())
        .filter(|s| !s.is_empty())
        .take(12)
        .collect();
    let sample = if samples.is_empty() {
        String::new()
    } else {
        format!(" · {}", samples.join(", "))
    };
    let nav = batch
        .iter()
        .filter(|t| t.region == "nav" || t.region == "other")
        .count();
    let kind = if nav == batch.len() {
        "nav"
    } else if nav == 0 {
        "body"
    } else {
        "mixed"
    };
    clip_chars(
        &format!(
            "slice {}/{} · {kind} · {} links{sample}",
            index + 1,
            batches.len(),
            batch.len()
        ),
        200,
    )
}

pub(super) fn resolve_batch<'a>(raw: &str, batches: &[&'a [RawTarget]]) -> Option<&'a [RawTarget]> {
    resolve_index(raw).and_then(|i| batches.get(i).copied())
}
