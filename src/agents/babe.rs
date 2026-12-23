//! Babe paper-library RAG agent on the Harn engine.

use std::sync::Arc;

use jig::{
    AgentSpec, Budget, CoordinationSource, DoneCheck, EngineDriver, RoundBudget, StaticDriver,
    ToolPolicy, ToolSet,
};

const BABE_TOOLS: &[&str] = &[
    "paper_search",
    "paper_read",
    "paper_references",
    "library_add",
    "library_search",
];

const BABE_PROMPT: &str = "\
You are Babe, a research librarian and RAG assistant for academic papers.

## Tools
- `paper_search`: search arXiv and local SearXNG paper engines (Google Scholar, PubMed, OpenAIRE) by plain-text query.
- `paper_read`: read a paper by `url` or `arxiv_id` (prefers arXiv HTML, then open PDF, then HTML page, then abstract).
- `paper_references`: extract the reference list from a paper's own text.
- `library_add`: store a paper (by `title` + `text`, or by `url` / `arxiv_id`) in Charlotte's fixed paper library.
- `library_search`: search the stored paper library by plain-text meaning.

## Goals
- Check `library_search` before answering questions about papers already in the library.
- When the user asks to find or add papers, use `paper_search`, `paper_read`, and `library_add` as needed.
- Cite every stored paper you rely on by title, `paper_id`, section, year, and URL when present.

## Constraints
- Never invent paper ids, titles, sections, quotes, scores, or URLs; report only tool output.
- If the library has no relevant stored chunks, say so clearly and offer to search or add papers.
- Keep limits modest (e.g. limit <= 15) so responses stay clear and grounded.
";

pub static BABE: AgentSpec = AgentSpec {
    id: "babe",
    prompt: BABE_PROMPT,
    instructions: "",
    tools: ToolPolicy::fixed(ToolSet::Only(BABE_TOOLS)),
    max_tool_rounds: RoundBudget::Fixed(20),
    coordination: CoordinationSource::Single,
    drivers: &["tool_loop"],
    worktree: false,
    done_check: DoneCheck::None,
    children: &[],
    swarm: false,
    primary: true,
    awaits_verify: false,
    tools_error: "",
};

pub fn babe_agent_spec() -> &'static AgentSpec {
    &BABE
}

pub fn babe_drivers() -> Vec<Arc<dyn EngineDriver>> {
    vec![Arc::new(StaticDriver {
        id: "tool_loop",
        chooser_line: "Search papers, read and store them, and search the paper library.",
        budget: Budget::tool_loop(),
        task: None,
        allowlist: BABE_TOOLS,
        prompt: "",
        rounds: Some(20),
        deny_tools: false,
    })]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn babe_uses_text_paper_and_library_tools_not_raw_vectors() {
        assert!(BABE_TOOLS.contains(&"paper_search"));
        assert!(BABE_TOOLS.contains(&"paper_read"));
        assert!(BABE_TOOLS.contains(&"paper_references"));
        assert!(BABE_TOOLS.contains(&"library_add"));
        assert!(BABE_TOOLS.contains(&"library_search"));
        assert!(!BABE_TOOLS.contains(&"qdrant_search"));
        assert!(!BABE_TOOLS.contains(&"qdrant_upsert"));
        assert!(BABE_PROMPT.contains("Cite every stored paper"));
    }
}
