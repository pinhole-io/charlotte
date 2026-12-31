//! System One screens for idea novelty and prior-work matches.

use std::time::Duration;

use serde_json::json;
use superglue::chat::ChatOptions;
use superglue::http::HttpClient;
use superglue::providers::{ProviderCredentials, ProviderId};
use superglue::systemone::{Noul, Questions, SystemOneRequest, system_one};

use crate::CharlotteError;

const SYSTEM_ONE_TIMEOUT: Duration = Duration::from_secs(15);
const SYSTEM_ONE_RETRIES: usize = 2;
const SYSTEM_ONE_BATCH_CAP: usize = 10;
const CLAIM_KEEP_THRESHOLD: f64 = 0.5;
const MATCH_DROP_THRESHOLD: f64 = 0.4;
const CLAIM_QUESTION: &str = "coherent";

/// One prior-work candidate offered to the System One match screen.
#[derive(Debug, Clone, Copy)]
pub struct ScreenMatch<'a> {
    /// Candidate title.
    pub title: &'a str,
    /// Candidate URL.
    pub url: &'a str,
    /// Abstract, snippet, or excerpt.
    pub snippet: &'a str,
}

/// Load TypeSafe credentials from chat options, then the process environment.
#[must_use]
pub fn typesafe_credentials(options: &ChatOptions) -> Option<ProviderCredentials> {
    typesafe_credentials_from(options, true)
}

/// Load TypeSafe credentials, optionally ignoring `TYPESAFE_API_KEY`.
#[must_use]
pub fn typesafe_credentials_from(
    options: &ChatOptions,
    use_env: bool,
) -> Option<ProviderCredentials> {
    if let Some(creds) = options.provider_credentials.as_deref()
        && creds.has_key(ProviderId::TypeSafe)
    {
        return Some(creds.clone());
    }
    if !use_env {
        return None;
    }
    let env = ProviderCredentials::from_env();
    env.has_key(ProviderId::TypeSafe).then_some(env)
}

/// Require TypeSafe credentials for an idea novelty check.
pub fn require_typesafe_credentials(
    options: &ChatOptions,
) -> Result<ProviderCredentials, CharlotteError> {
    require_typesafe_credentials_from(options, true)
}

/// Require TypeSafe credentials, optionally ignoring the process environment.
pub fn require_typesafe_credentials_from(
    options: &ChatOptions,
    use_env: bool,
) -> Result<ProviderCredentials, CharlotteError> {
    typesafe_credentials_from(options, use_env).ok_or_else(|| {
        CharlotteError::msg("idea novelty requires TYPESAFE_API_KEY for the System One screen")
    })
}

/// Return true when System One judges the claim and mechanism coherent.
pub async fn screen_idea_claim(
    http: &HttpClient,
    credentials: &ProviderCredentials,
    claim: &str,
    mechanism: &str,
) -> Result<bool, CharlotteError> {
    let state = json!({
        "claim": clip(claim, 400),
        "mechanism": clip(mechanism, 400),
    });
    let mut questions = Questions::new();
    questions.insert(
        CLAIM_QUESTION,
        Noul::new(
            "Is this a coherent claim worth checking against prior work? \
             Answer yes for a claim that can be checked, including non-technical claims. \
             Answer no only for nonsense, gibberish, or text that is not a claim.",
        )
        .criteria(
            "The claim is coherent and can be checked.",
            "The claim is nonsense or not a claim.",
        ),
    );
    let response = ask_system_one(http, credentials, state, questions).await?;
    let Some(answer) = response.answer(CLAIM_QUESTION) else {
        return Err(CharlotteError::msg(
            "system_one claim screen returned no coherent answer",
        ));
    };
    Ok(answer
        .noul()
        .is_some_and(|value| value >= CLAIM_KEEP_THRESHOLD))
}

/// Keep matches that are relevant or could still be a prior-work discovery.
///
/// Obvious mismatches are dropped. Missing or uncertain answers stay.
pub async fn screen_prior_work_matches(
    http: &HttpClient,
    credentials: &ProviderCredentials,
    claim: &str,
    mechanism: &str,
    matches: &[ScreenMatch<'_>],
) -> Result<Vec<bool>, CharlotteError> {
    let mut keep = vec![true; matches.len()];
    for (batch_index, chunk) in matches.chunks(SYSTEM_ONE_BATCH_CAP).enumerate() {
        let start = batch_index * SYSTEM_ONE_BATCH_CAP;
        let items: Vec<_> = chunk
            .iter()
            .enumerate()
            .map(|(offset, item)| {
                json!({
                    "index": start + offset,
                    "title": clip(item.title, 200),
                    "url": clip(item.url, 240),
                    "snippet": clip(item.snippet, 280),
                })
            })
            .collect();
        let state = json!({
            "claim": clip(claim, 400),
            "mechanism": clip(mechanism, 400),
            "matches": items,
        });
        let mut questions = Questions::new();
        for offset in 0..chunk.len() {
            questions.insert(
                format!("keep_{offset}"),
                Noul::new(format!(
                    "Should match {offset} stay in the prior-work list for this claim? \
                     Answer yes if it is about the claim, or if it could still be a real \
                     prior-work discovery. Answer no only when it is obviously unrelated, \
                     such as a physics paper for a Bigfoot question."
                ))
                .criteria(
                    "Keep this match: it is relevant or could be a discovery.",
                    "Drop this match: it is obviously unrelated.",
                ),
            );
        }
        let response = ask_system_one(http, credentials, state, questions).await?;
        for offset in 0..chunk.len() {
            let id = format!("keep_{offset}");
            if let Some(answer) = response.answer(&id)
                && answer
                    .noul()
                    .is_some_and(|value| value < MATCH_DROP_THRESHOLD)
                && let Some(slot) = keep.get_mut(start + offset)
            {
                *slot = false;
            }
        }
    }
    Ok(keep)
}

async fn ask_system_one(
    http: &HttpClient,
    credentials: &ProviderCredentials,
    state: serde_json::Value,
    questions: Questions,
) -> Result<superglue::systemone::SystemOneResponse, CharlotteError> {
    let request = SystemOneRequest::new(state, questions).with_model("typesafe:jev-latest");
    let mut last_error = String::from("system_one failed");
    for _ in 0..SYSTEM_ONE_RETRIES {
        let work = system_one(http, credentials, request.clone());
        match tokio::time::timeout(SYSTEM_ONE_TIMEOUT, work).await {
            Ok(Ok(response)) => return Ok(response),
            Ok(Err(err)) => last_error = format!("system_one: {err}"),
            Err(_) => last_error = "system_one timed out".to_string(),
        }
    }
    Err(CharlotteError::msg(last_error))
}

fn clip(text: &str, max: usize) -> String {
    superglue::systemone::clip_state(text, max)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    fn creds_for(mock: &MockServer) -> ProviderCredentials {
        let mut creds = ProviderCredentials::new();
        creds.insert_key(ProviderId::TypeSafe, "ts-test");
        creds.insert_base_url(ProviderId::TypeSafe, mock.uri());
        creds
    }

    fn noul_body(pairs: &[(&str, f64)]) -> serde_json::Value {
        let mut answers = serde_json::Map::new();
        for (id, noul) in pairs {
            answers.insert((*id).to_string(), json!({ "type": "noul", "noul": noul }));
        }
        json!({
            "model": "jev-latest",
            "answers": answers,
            "usage": { "input_tokens": 8, "output_tokens": 2 }
        })
    }

    #[test]
    fn missing_typesafe_credentials_are_required() {
        let options = ChatOptions::new("http://127.0.0.1:9", "sk-test", "gpt-test");
        let err = require_typesafe_credentials_from(&options, false).expect_err("missing key");
        assert!(err.to_string().contains("TYPESAFE_API_KEY"));
    }

    #[tokio::test]
    async fn incoherent_claim_is_rejected_by_system_one() {
        let mock = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/systemone"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(noul_body(&[("coherent", 0.05)])),
            )
            .mount(&mock)
            .await;
        let http = HttpClient::new(superglue::http::ClientConfig::default()).expect("http");
        let keep = screen_idea_claim(&http, &creds_for(&mock), "Big foot is really a duck", "")
            .await
            .expect("screen");
        assert!(!keep);
    }

    #[tokio::test]
    async fn obvious_junk_match_is_dropped_and_discovery_is_kept() {
        let mock = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/systemone"))
            .respond_with(ResponseTemplate::new(200).set_body_json(noul_body(&[
                ("keep_0", 0.92),
                ("keep_1", 0.08),
                ("keep_2", 0.61),
            ])))
            .mount(&mock)
            .await;
        let http = HttpClient::new(superglue::http::ClientConfig::default()).expect("http");
        let matches = [
            ScreenMatch {
                title: "Bigfoot - Wikipedia",
                url: "https://en.wikipedia.org/wiki/Bigfoot",
                snippet: "Folkloric ape-like creature",
            },
            ScreenMatch {
                title: "FOOT experiment oxygen beam",
                url: "https://arxiv.org/abs/2501.00553v3",
                snippet: "Fragmentation cross sections of an oxygen beam",
            },
            ScreenMatch {
                title: "Unexpected cache pinning note",
                url: "https://example.org/pin",
                snippet: "A surprising but plausible related mechanism",
            },
        ];
        let keep = screen_prior_work_matches(
            &http,
            &creds_for(&mock),
            "Big foot is really a duck",
            "",
            &matches,
        )
        .await
        .expect("screen");
        assert_eq!(keep, vec![true, false, true]);
    }
}
