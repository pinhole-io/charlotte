//! Live demo: investigate one idea with a prior-work novelty check, then topic research.
//!
//! Prerequisites:
//! - `OPENAI_API_KEY` set.
//! - `TYPESAFE_API_KEY` set for the System One screen.
//! - Search backend from `CHARLOTTE_SEARCH_BACKEND` (default SearXNG at
//!   `CHARLOTTE_SEARXNG_URL`, or `http://127.0.0.1:18088`).
//!
//! ```text
//! export OPENAI_API_KEY=sk-...
//! cargo run --example charlotte_idea -- "Skip-list eviction for critical tokens"
//! cargo run --example charlotte_idea -- \
//!   --mechanism "Keep a skip list of user-marked tokens during cache eviction" \
//!   "Skip-list eviction for critical tokens"
//! ```
//!
//! Progress goes to stderr. The cited Markdown report goes to stdout.

use charlotte::{
    IdeaInvestigationRequest, ResearchEvent, ResearchGraphWatch, ResearchNode, SuperGlueEmbedder,
    TopicResearchConfig, http_client_from_env, research_chat_options, run_idea_investigation,
    search_config_from_env,
};
use superglue::cancel::CancellationToken;

const TOOL_ROUNDS: u32 = 6;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let parsed = parse_args()?;
    if parsed.help {
        print_help();
        return Ok(());
    }
    if parsed.claim.trim().is_empty() {
        return Err("pass an idea claim to investigate".into());
    }

    let options = research_chat_options(None)?;
    let search = search_config_from_env()?;
    let http = http_client_from_env()?;
    let embedder = SuperGlueEmbedder::from_env(http)?;
    let cancel = CancellationToken::new();
    let cancel_watch = cancel.clone();
    tokio::spawn(async move {
        if tokio::signal::ctrl_c().await.is_ok() {
            cancel_watch.cancel();
        }
    });

    let mechanism = parsed.mechanism.clone().unwrap_or_default();
    eprintln!(
        "Investigating idea:\n{} {}\n",
        parsed.claim.trim(),
        mechanism.trim()
    );
    let investigation = run_idea_investigation(
        &IdeaInvestigationRequest {
            claim: parsed.claim,
            mechanism,
            notes: parsed.notes.unwrap_or_default(),
            urls: parsed.urls,
        },
        cancel,
        options,
        TopicResearchConfig {
            tool_rounds: TOOL_ROUNDS,
            ..TopicResearchConfig::default()
        },
        &search,
        &embedder,
        ResearchGraphWatch {
            on_node: |node: ResearchNode| {
                eprintln!("node {}", node.phase());
            },
            on_plan: |plan: &str| {
                let preview: String = plan.chars().take(160).collect();
                if !preview.trim().is_empty() {
                    eprintln!("plan {preview}");
                }
            },
            on_event: |event| match event {
                ResearchEvent::Phase { node, preview } => {
                    if preview.trim().is_empty() {
                        eprintln!("phase {}", node.phase());
                    } else {
                        eprintln!("phase {}: {preview}", node.phase());
                    }
                }
                ResearchEvent::Query(query) => eprintln!("search {query}"),
                ResearchEvent::Reading(url) => eprintln!("read {url}"),
                ResearchEvent::Sources { query, pages } => {
                    eprintln!("sources {} for {query}", pages.len());
                }
            },
        },
    )
    .await?;

    eprintln!("novelty {}", investigation.verdict.as_str());
    println!("{}", investigation.report);
    Ok(())
}

struct ParsedArgs {
    help: bool,
    claim: String,
    mechanism: Option<String>,
    notes: Option<String>,
    urls: Vec<String>,
}

fn parse_args() -> Result<ParsedArgs, Box<dyn std::error::Error>> {
    let mut help = false;
    let mut mechanism = None;
    let mut notes = None;
    let mut urls = Vec::new();
    let mut rest = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => help = true,
            "--mechanism" => {
                mechanism = Some(require_value(&mut args, "--mechanism")?);
            }
            "--notes" => {
                notes = Some(require_value(&mut args, "--notes")?);
            }
            "--url" => {
                urls.push(require_value(&mut args, "--url")?);
            }
            other if other.starts_with('-') => {
                return Err(format!("unknown option {other}").into());
            }
            _ => rest.push(arg),
        }
    }
    Ok(ParsedArgs {
        help,
        claim: rest.join(" "),
        mechanism,
        notes,
        urls,
    })
}

fn require_value(
    args: &mut impl Iterator<Item = String>,
    flag: &str,
) -> Result<String, Box<dyn std::error::Error>> {
    args.next()
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
        .ok_or_else(|| format!("{flag} requires a value").into())
}

fn print_help() {
    println!(
        "\
Usage:
  charlotte_idea [OPTIONS] CLAIM...

Investigate one idea: check prior work, then print a cited report.

Options:
      --mechanism TEXT   Proposed mechanism for the idea
      --notes TEXT       Prior notes or evidence already gathered
      --url URL          Existing source URL; repeat for more than one
  -h, --help             Show this help

Environment:
  OPENAI_API_KEY                         Required
  TYPESAFE_API_KEY                       Required
  OPENAI_BASE_URL                        Optional
  OPENAI_MODEL                           Optional
  CHARLOTTE_SEARCH_BACKEND               searxng (default) or browser
  CHARLOTTE_SEARXNG_URL                  Default http://127.0.0.1:18088
  CHARLOTTE_WEB_SEARCH_COOLDOWN_SECS     Default 20
"
    );
}
