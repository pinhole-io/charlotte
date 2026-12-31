use super::*;

impl Candidate {
    pub(super) fn from_seed(title: &str, url: &str, source: &str) -> Self {
        Self {
            title: title.to_string(),
            url: url.to_string(),
            source: source.to_string(),
            year: None,
            authors: Vec::new(),
            arxiv_id: crate::papers::extract_arxiv_id(url),
            doi: None,
            abstract_text: None,
            paper: None,
            excerpt: None,
            read_method: None,
            semantic_score: 0.0,
        }
    }

    pub(super) fn from_paper(paper: Paper) -> Self {
        Self {
            title: paper.title.clone(),
            url: paper.url.clone(),
            source: paper.source.clone(),
            year: paper.year,
            authors: paper.authors.clone(),
            arxiv_id: paper.arxiv_id.clone(),
            doi: paper.doi.clone(),
            abstract_text: paper.abstract_text.clone(),
            paper: Some(paper),
            excerpt: None,
            read_method: None,
            semantic_score: 0.0,
        }
    }

    pub(super) fn embedding_text(&self) -> String {
        match &self.abstract_text {
            Some(abs) if !abs.trim().is_empty() => format!("{}\n{}", self.title, abs.trim()),
            _ => self.title.clone(),
        }
    }

    pub(super) fn into_match(self) -> PriorWorkMatch {
        PriorWorkMatch {
            title: self.title,
            url: self.url,
            source: self.source,
            year: self.year,
            authors: self.authors,
            arxiv_id: self.arxiv_id,
            doi: self.doi,
            abstract_text: self.abstract_text,
            excerpt: self.excerpt,
            read_method: self.read_method,
            semantic_score: self.semantic_score,
        }
    }
}

pub(super) fn candidate_from_reference(rf: &PaperReference) -> Option<Candidate> {
    let url = rf
        .url
        .clone()
        .or_else(|| {
            rf.arxiv_id
                .as_ref()
                .map(|id| format!("https://arxiv.org/abs/{}", strip_arxiv_version(id)))
        })
        .or_else(|| rf.doi.as_ref().map(|d| format!("https://doi.org/{d}")))?;
    let title = rf.raw.trim().chars().take(220).collect::<String>();
    if title.is_empty() {
        return None;
    }
    Some(Candidate {
        title,
        url,
        source: "reference".to_string(),
        year: rf.year,
        authors: Vec::new(),
        arxiv_id: rf.arxiv_id.clone(),
        doi: rf.doi.clone(),
        abstract_text: Some(rf.raw.clone()),
        paper: None,
        excerpt: None,
        read_method: None,
        semantic_score: 0.0,
    })
}

pub(super) fn dedupe_candidates(mut candidates: Vec<Candidate>) -> Vec<Candidate> {
    // Keep highest-scored or richer candidate when duplicates appear.
    candidates.sort_by(|a, b| {
        b.semantic_score
            .partial_cmp(&a.semantic_score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| b.excerpt.is_some().cmp(&a.excerpt.is_some()))
    });

    let mut seen_doi = HashSet::new();
    let mut seen_arxiv = HashSet::new();
    let mut seen_url = HashSet::new();
    let mut seen_title = HashSet::new();
    let mut out = Vec::with_capacity(candidates.len());

    for cand in candidates {
        let doi_key = cand.doi.as_deref().and_then(normalize_doi);
        let arxiv_key = cand.arxiv_id.as_deref().map(strip_arxiv_version);
        let url_key = cand.url.trim().trim_end_matches('/').to_ascii_lowercase();
        let title_key = normalize_title(&cand.title);

        if doi_key
            .as_ref()
            .is_some_and(|k| !seen_doi.insert(k.clone()))
        {
            continue;
        }
        if arxiv_key
            .as_ref()
            .is_some_and(|k| !seen_arxiv.insert(k.clone()))
        {
            continue;
        }
        if !url_key.is_empty() && !seen_url.insert(url_key) {
            continue;
        }
        if !title_key.is_empty() && !seen_title.insert(title_key) {
            continue;
        }
        out.push(cand);
    }
    out
}

pub(super) fn build_round_query(topic: &str, claims: &[(String, String)]) -> String {
    let mut counts: Vec<(String, usize)> = Vec::new();
    for (claim, mechanism) in claims {
        for token in format!("{claim} {mechanism}").split_whitespace() {
            let cleaned = token
                .trim_matches(|c: char| !c.is_alphanumeric() && c != '-' && c != '+')
                .to_string();
            if cleaned.len() < 3 {
                continue;
            }
            let key = cleaned.to_ascii_lowercase();
            if let Some((_, count)) = counts.iter_mut().find(|(word, _)| word == &key) {
                *count += 1;
            } else {
                counts.push((key, 1));
            }
        }
    }
    counts.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let common = counts
        .into_iter()
        .take(7)
        .map(|(word, _)| word)
        .collect::<Vec<_>>()
        .join(" ");
    build_search_query(topic, &common)
}

pub(super) fn build_search_query(claim: &str, mechanism: &str) -> String {
    const STOPWORDS: &[&str] = &[
        "a",
        "an",
        "the",
        "and",
        "or",
        "but",
        "for",
        "of",
        "to",
        "in",
        "on",
        "at",
        "with",
        "without",
        "by",
        "from",
        "as",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "that",
        "this",
        "these",
        "those",
        "which",
        "where",
        "when",
        "while",
        "into",
        "onto",
        "over",
        "under",
        "via",
        "through",
        "across",
        "among",
        "between",
        "about",
        "against",
        "based",
        "using",
        "used",
        "use",
        "implement",
        "implementing",
        "explore",
        "exploring",
        "leverage",
        "leveraging",
        "utilize",
        "utilizing",
        "develop",
        "developing",
        "design",
        "designing",
        "create",
        "creating",
        "introduce",
        "introducing",
        "build",
        "building",
        "apply",
        "applying",
        "combine",
        "combining",
        "deploy",
        "deploying",
        "establish",
        "establishing",
        "forecast",
        "forecasting",
        "specifically",
        "dynamically",
        "collaboratively",
        "continuously",
        "thereby",
        "most",
        "more",
        "less",
        "likely",
        "next",
        "prior",
        "new",
        "novel",
        "approach",
        "approaches",
        "mechanism",
        "mechanisms",
        "strategy",
        "strategies",
        "method",
        "methods",
        "system",
        "systems",
        "technique",
        "techniques",
        "clear",
        "various",
        "multiple",
        "research",
        "methodology",
        "performance",
        "evaluating",
        "evaluation",
        "combination",
        "changing",
        "reducing",
        "need",
        "allow",
        "enable",
        "enabling",
        "improve",
        "improving",
        "improved",
        "enhancing",
        "better",
        "powered",
        "designed",
        "learned",
    ];
    const MAX_TERMS: usize = 7;
    const MAX_CHARS: usize = 96;

    let combined = match (claim.trim(), mechanism.trim()) {
        ("", m) => m.to_string(),
        (c, "") => c.to_string(),
        (c, m) => format!("{c} {m}"),
    };

    let mut seen = HashSet::new();
    let mut fallback = Vec::new();
    let mut terms = Vec::new();

    for raw in combined.split_whitespace() {
        let token = raw.trim_matches(|c: char| !c.is_alphanumeric() && c != '-' && c != '+');
        if token.len() < 2 {
            continue;
        }
        let lower = token.to_ascii_lowercase();
        if fallback.len() < MAX_TERMS && seen.insert(lower.clone()) {
            fallback.push(token.to_string());
        } else if !seen.contains(&lower) {
            seen.insert(lower.clone());
        } else {
            continue;
        }
        if !STOPWORDS.contains(&lower.as_str()) {
            terms.push(token.to_string());
            if terms.len() >= MAX_TERMS {
                break;
            }
        }
    }

    let chosen = if terms.is_empty() { fallback } else { terms };
    let mut out = String::new();
    for term in chosen {
        let needed = if out.is_empty() {
            term.chars().count()
        } else {
            1 + term.chars().count()
        };
        if !out.is_empty() && out.chars().count() + needed > MAX_CHARS {
            break;
        }
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(&term);
    }
    out
}

pub(super) fn clip_chars(text: &str, max: usize) -> String {
    let trimmed = text.trim();
    if trimmed.chars().count() <= max {
        trimmed.to_string()
    } else {
        format!("{}...", trimmed.chars().take(max).collect::<String>())
    }
}
