//! Live CLI: check whether one idea already exists.
//!
//! This runs the prior-work novelty gate only. It does not write a design report.
//!
//! Prerequisites:
//! - `OPENAI_API_KEY` set.
//! - `TYPESAFE_API_KEY` set for the System One screen.
//! - Search backend from `CHARLOTTE_SEARCH_BACKEND` (default SearXNG at
//!   `CHARLOTTE_SEARXNG_URL`, or `http://127.0.0.1:18088`).
//!
//! ```text
//! export OPENAI_API_KEY=sk-...
//! cargo run --example charlotte_idea_novelty
//! cargo run --example charlotte_idea_novelty -- \
//!   --mechanism "Keep a skip list of user-marked tokens during cache eviction" \
//!   "Skip-list eviction for critical tokens"
//! ```
//!
//! With no claim, the skip-list fixture is used.

use charlotte::{
    IdeaNoveltyCheck, SuperGlueEmbedder, check_idea_novelty, http_client_from_env,
    research_chat_options, search_config_from_env,
};

const DEFAULT_CLAIM: &str = "Skip-list eviction for critical tokens";
const DEFAULT_MECHANISM: &str = "Keep a skip list of user-marked tokens during cache eviction";

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let parsed = parse_args()?;
    if parsed.help {
        print_help();
        return Ok(());
    }

    let (claim, mechanism) = resolve_claim_and_mechanism(parsed.claim, parsed.mechanism);

    let options = research_chat_options(None)?;
    let search = search_config_from_env()?;
    let http = http_client_from_env()?;
    let embedder = SuperGlueEmbedder::from_env(http)?;

    eprintln!("Checking novelty:\n{claim} {mechanism}\n");
    let check = check_idea_novelty(&claim, &mechanism, options, &search, &embedder).await?;
    print_check(&check);
    Ok(())
}

fn print_check(check: &IdeaNoveltyCheck) {
    println!("verdict: {}", check.verdict.as_str());
    println!("incomplete: {}", check.incomplete);
    println!("claim: {}", check.claim);
    if !check.mechanism.is_empty() {
        println!("mechanism: {}", check.mechanism);
    }
    println!("rationale: {}", check.novelty_rationale);
    if !check.sources_failed.is_empty() {
        println!("failed sources:");
        for failure in &check.sources_failed {
            println!("- {}: {}", failure.source, failure.reason);
        }
    }
    match &check.closest_match {
        Some(closest) => {
            println!(
                "closest: {} ({}) score {:.3}",
                closest.title, closest.url, closest.semantic_score
            );
            if let Some(difference) = &closest.difference {
                println!("difference: {difference}");
            }
        }
        None => println!("closest: none"),
    }
    if check.matches.is_empty() {
        println!("matches: none");
        return;
    }
    println!("matches:");
    for item in &check.matches {
        println!(
            "- {} ({}) [{}] score {:.3}",
            item.title, item.url, item.source, item.semantic_score
        );
    }
}

struct ParsedArgs {
    help: bool,
    claim: String,
    mechanism: Option<String>,
}

fn parse_args() -> Result<ParsedArgs, Box<dyn std::error::Error>> {
    let mut help = false;
    let mut mechanism = None;
    let mut rest = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => help = true,
            "--mechanism" => {
                mechanism = Some(require_value(&mut args, "--mechanism")?);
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

fn resolve_claim_and_mechanism(claim: String, mechanism: Option<String>) -> (String, String) {
    let mechanism = mechanism.filter(|value| !value.trim().is_empty());
    if claim.trim().is_empty() {
        if let Some(mechanism) = mechanism {
            return (mechanism, String::new());
        }
        return (DEFAULT_CLAIM.to_string(), DEFAULT_MECHANISM.to_string());
    }
    let mechanism = mechanism.unwrap_or_else(|| {
        if claim == DEFAULT_CLAIM {
            DEFAULT_MECHANISM.to_string()
        } else {
            String::new()
        }
    });
    (claim, mechanism)
}

fn print_help() {
    println!(
        "\
Usage:
  charlotte_idea_novelty [OPTIONS] [CLAIM...]

Check whether an idea already exists. Prints the novelty verdict, closest
match, and prior-work URLs. Does not write a design report.

With no claim and no mechanism, uses the skip-list eviction fixture.
If only --mechanism is passed, that text is the claim.

Options:
      --mechanism TEXT   Proposed mechanism for the idea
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

#[cfg(test)]
mod tests {
    use super::resolve_claim_and_mechanism;

    #[test]
    fn mechanism_only_does_not_reuse_skip_list_claim() {
        let (claim, mechanism) =
            resolve_claim_and_mechanism(String::new(), Some("Big foot is really a duck".into()));
        assert_eq!(claim, "Big foot is really a duck");
        assert!(mechanism.is_empty());
    }
}
