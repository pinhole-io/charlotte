//! Topic research orchestrator.
//!
//! Decomposes a question, investigates each facet with the single graph walk,
//! follows only gated sparks, and writes one cited report.

use std::collections::HashSet;
use std::sync::Arc;

use async_trait::async_trait;
use serde::Deserialize;
use serde_json::Value;
use tokio::sync::Semaphore;
use tokio::task::JoinSet;

use super::graph_live::task_text;
use super::node::run_node;
use super::*;

const DECOMPOSE_INSTRUCTION: &str = "\
Decompose the research question from first principles. Name the real problem, the \
constraints that must hold, the assumptions that may be false, and 4 to 8 independent \
facets that can be investigated separately. Do not answer the question. \
Return JSON only: {\"problem\":\"...\",\"constraints\":[\"...\"],\"assumptions\":[\"...\"],\
\"facets\":[{\"id\":\"...\",\"question\":\"...\",\"why_it_matters\":\"...\"}],\
\"success_criteria\":[\"...\"],\"out_of_scope\":[\"...\"]}";

const HARVEST_INSTRUCTION: &str = "\
Extract surprising connections that the assigned facet reports would miss. \
Join methods, constraints, or findings from different traces. \
Do not restate a facet question or the original topic. \
Return JSON only: {\"sparks\":[{\"claim\":\"...\",\"mechanism\":\"...\",\
\"connection\":\"...\",\"origin_trace\":\"...\"}]}";

const SCREEN_INSTRUCTION: &str = "\
Keep only sparks that are remotely novel or a new way to connect existing pieces. \
Drop restatements of facet questions or the original topic. \
Return JSON only: {\"decisions\":[{\"index\":0,\"keep\":true,\"reason\":\"...\"}]}";

const SYNTH_INSTRUCTION: &str = "\
Write one cited Markdown report that answers the original question. \
Use the facet reports and kept spark findings. Cite only URLs that appear in those traces. \
Do not invent URLs, quotes, or facts. Do not call tools.";

const MIN_CONNECTION_CHARS: usize = 8;
const SPARK_DUPLICATE_JACCARD: f32 = 0.55;

/// Caps for one topic-research run.
#[derive(Debug, Clone)]
pub struct TopicResearchConfig {
    /// Search and read rounds for each child graph.
    pub tool_rounds: u32,
    /// Maximum decomposition facets.
    pub max_facets: usize,
    /// Concurrent child graphs.
    pub max_parallel_graphs: usize,
    /// Harvested sparks per harvest call.
    pub max_sparks: usize,
    /// Extra graphs for kept sparks.
    pub max_spark_followups: usize,
    /// Follow-up harvest hops.
    pub max_spark_depth: u32,
}

impl Default for TopicResearchConfig {
    fn default() -> Self {
        Self {
            tool_rounds: DEFAULT_TOOL_ROUNDS,
            max_facets: 8,
            max_parallel_graphs: 8,
            max_sparks: 8,
            max_spark_followups: 4,
            max_spark_depth: 1,
        }
    }
}

/// One independent subproblem from first-principles decomposition.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TopicFacet {
    /// Stable facet id.
    pub id: String,
    /// Question this facet investigates.
    pub question: String,
    /// Why the facet matters.
    pub why_it_matters: String,
}

/// First-principles breakdown of a research question.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TopicDecomposition {
    /// Restated underlying problem.
    pub problem: String,
    /// Hard requirements.
    pub constraints: Vec<String>,
    /// Beliefs worth challenging.
    pub assumptions: Vec<String>,
    /// Independent subproblems.
    pub facets: Vec<TopicFacet>,
    /// What a finished report must cover.
    pub success_criteria: Vec<String>,
    /// Work the report should skip.
    pub out_of_scope: Vec<String>,
}

impl TopicDecomposition {
    fn fallback(query: &str) -> Self {
        let query = query.trim();
        Self {
            problem: query.to_string(),
            constraints: Vec::new(),
            assumptions: Vec::new(),
            facets: vec![TopicFacet {
                id: "topic".to_string(),
                question: query.to_string(),
                why_it_matters: "original question".to_string(),
            }],
            success_criteria: Vec::new(),
            out_of_scope: Vec::new(),
        }
    }

    fn prompt_block(&self) -> String {
        let mut out = String::from("Problem breakdown:\n");
        if !self.problem.trim().is_empty() {
            out.push_str(&format!("Problem: {}\n", self.problem.trim()));
        }
        push_list(&mut out, "Constraints", &self.constraints);
        push_list(&mut out, "Assumptions", &self.assumptions);
        if !self.facets.is_empty() {
            out.push_str("Facets:\n");
            for facet in &self.facets {
                out.push_str(&format!(
                    "- [{}] {} ({})\n",
                    facet.id.trim(),
                    facet.question.trim(),
                    facet.why_it_matters.trim()
                ));
            }
        }
        push_list(&mut out, "Success criteria", &self.success_criteria);
        push_list(&mut out, "Out of scope", &self.out_of_scope);
        out
    }
}

#[derive(Deserialize)]
struct RawDecomposition {
    #[serde(default)]
    problem: String,
    #[serde(default)]
    constraints: Vec<String>,
    #[serde(default)]
    assumptions: Vec<String>,
    #[serde(default)]
    facets: Vec<RawFacet>,
    #[serde(default)]
    success_criteria: Vec<String>,
    #[serde(default)]
    out_of_scope: Vec<String>,
}

#[derive(Deserialize)]
struct RawFacet {
    #[serde(default)]
    id: String,
    #[serde(default)]
    question: String,
    #[serde(default)]
    why_it_matters: String,
}

#[derive(Debug, Clone)]
struct TopicSpark {
    claim: String,
    mechanism: String,
    connection: String,
    origin_trace: String,
    kept: bool,
}

#[derive(Deserialize)]
struct SparkWrapper {
    #[serde(default)]
    sparks: Vec<RawSpark>,
}

#[derive(Deserialize)]
struct RawSpark {
    #[serde(default)]
    claim: String,
    #[serde(default)]
    mechanism: String,
    #[serde(default)]
    connection: String,
    #[serde(default)]
    origin_trace: String,
}

/// Parse a decomposition payload, falling back to the original question.
#[must_use]
pub fn parse_topic_decomposition(raw: &str, query: &str, max_facets: usize) -> TopicDecomposition {
    let Some(val) = read_json(raw) else {
        return TopicDecomposition::fallback(query);
    };
    let Ok(parsed) = serde_json::from_value::<RawDecomposition>(val) else {
        return TopicDecomposition::fallback(query);
    };
    let mut facets = Vec::new();
    for (idx, facet) in parsed.facets.into_iter().enumerate() {
        let question = facet.question.trim();
        if question.is_empty() {
            continue;
        }
        let id = facet.id.trim();
        facets.push(TopicFacet {
            id: if id.is_empty() {
                format!("facet_{}", idx + 1)
            } else {
                id.to_string()
            },
            question: question.to_string(),
            why_it_matters: facet.why_it_matters.trim().to_string(),
        });
    }
    if facets.is_empty() {
        return TopicDecomposition::fallback(query);
    }
    let cap = max_facets.max(1);
    if facets.len() > cap {
        facets.truncate(cap);
    }
    let mut decomposition = TopicDecomposition {
        problem: parsed.problem.trim().to_string(),
        constraints: clean_list(parsed.constraints),
        assumptions: clean_list(parsed.assumptions),
        facets,
        success_criteria: clean_list(parsed.success_criteria),
        out_of_scope: clean_list(parsed.out_of_scope),
    };
    if decomposition.problem.is_empty() {
        decomposition.problem = query.trim().to_string();
    }
    decomposition
}

/// Run topic research with default caps.
pub async fn run_topic_research<N, P, E>(
    query: &str,
    answers: &[(String, String)],
    cancel: CancellationToken,
    options: ChatOptions,
    tool_rounds: u32,
    watch: ResearchGraphWatch<N, P, E>,
) -> Result<String, CharlotteError>
where
    N: Fn(ResearchNode) + Send + Sync + 'static,
    P: Fn(&str) + Send + Sync + 'static,
    E: Fn(ResearchEvent) + Send + Sync + 'static,
{
    let config = TopicResearchConfig {
        tool_rounds: if tool_rounds < 1 {
            DEFAULT_TOOL_ROUNDS
        } else {
            tool_rounds
        },
        ..TopicResearchConfig::default()
    };
    run_topic_research_with(query, answers, cancel, options, config, watch).await
}

/// Run topic research with explicit caps.
pub async fn run_topic_research_with<N, P, E>(
    query: &str,
    answers: &[(String, String)],
    cancel: CancellationToken,
    options: ChatOptions,
    config: TopicResearchConfig,
    watch: ResearchGraphWatch<N, P, E>,
) -> Result<String, CharlotteError>
where
    N: Fn(ResearchNode) + Send + Sync + 'static,
    P: Fn(&str) + Send + Sync + 'static,
    E: Fn(ResearchEvent) + Send + Sync + 'static,
{
    let search = search_config_from_env()?;
    run_topic_research_with_search(query, answers, cancel, options, config, &search, watch).await
}

/// Run topic research with explicit caps and an explicit search backend.
pub async fn run_topic_research_with_search<N, P, E>(
    query: &str,
    answers: &[(String, String)],
    cancel: CancellationToken,
    options: ChatOptions,
    config: TopicResearchConfig,
    search: &SearchConfig,
    watch: ResearchGraphWatch<N, P, E>,
) -> Result<String, CharlotteError>
where
    N: Fn(ResearchNode) + Send + Sync + 'static,
    P: Fn(&str) + Send + Sync + 'static,
    E: Fn(ResearchEvent) + Send + Sync + 'static,
{
    let http = http_client_from_env().map_err(|err| CharlotteError::msg(err.to_string()))?;
    let host = Arc::new(LiveTopicHost {
        http,
        options,
        search: search.clone(),
        cancel: cancel.clone(),
        tool_rounds: if config.tool_rounds < 1 {
            DEFAULT_TOOL_ROUNDS
        } else {
            config.tool_rounds
        },
        watch: SharedWatch::new(watch),
    });
    run_topic_research_on(query, answers, cancel, config, host).await
}

#[async_trait]
trait TopicResearchHost: Send + Sync {
    async fn complete(&self, instruction: &str, user: &str) -> Result<String, CharlotteError>;
    async fn investigate(
        &self,
        query: &str,
        answers: &[(String, String)],
        label: &str,
    ) -> Result<String, CharlotteError>;
    fn emit_node(&self, node: ResearchNode);
    fn emit_plan(&self, plan: &str);
    fn emit_phase(&self, node: ResearchNode, preview: &str);
}

struct SharedWatch {
    on_node: Arc<dyn Fn(ResearchNode) + Send + Sync>,
    on_plan: Arc<dyn Fn(&str) + Send + Sync>,
    on_event: ResearchSink,
}

impl SharedWatch {
    fn new<N, P, E>(watch: ResearchGraphWatch<N, P, E>) -> Self
    where
        N: Fn(ResearchNode) + Send + Sync + 'static,
        P: Fn(&str) + Send + Sync + 'static,
        E: Fn(ResearchEvent) + Send + Sync + 'static,
    {
        Self {
            on_node: Arc::new(watch.on_node),
            on_plan: Arc::new(watch.on_plan),
            on_event: Arc::new(watch.on_event),
        }
    }
}

struct LiveTopicHost {
    http: HttpClient,
    options: ChatOptions,
    search: SearchConfig,
    cancel: CancellationToken,
    tool_rounds: u32,
    watch: SharedWatch,
}

#[async_trait]
impl TopicResearchHost for LiveTopicHost {
    async fn complete(&self, instruction: &str, user: &str) -> Result<String, CharlotteError> {
        let registry = ToolRegistry::new();
        run_node(
            instruction,
            WRITE_ROUNDS,
            &registry,
            &self.http,
            &self.options,
            user,
        )
        .await
    }

    async fn investigate(
        &self,
        query: &str,
        answers: &[(String, String)],
        label: &str,
    ) -> Result<String, CharlotteError> {
        let on_node = Arc::clone(&self.watch.on_node);
        let on_plan = Arc::clone(&self.watch.on_plan);
        let on_event = Arc::clone(&self.watch.on_event);
        let label = label.trim().to_string();
        run_research_graph_with(
            query,
            answers,
            self.cancel.clone(),
            self.options.clone(),
            self.tool_rounds,
            &self.search,
            ResearchGraphWatch {
                on_node: move |node| on_node(node),
                on_plan: move |plan| on_plan(plan),
                on_event: move |event| on_event(label_research_event(&label, event)),
            },
        )
        .await
    }

    fn emit_node(&self, node: ResearchNode) {
        (self.watch.on_node)(node);
    }

    fn emit_plan(&self, plan: &str) {
        (self.watch.on_plan)(plan);
    }

    fn emit_phase(&self, node: ResearchNode, preview: &str) {
        (self.watch.on_event)(ResearchEvent::Phase {
            node,
            preview: preview.to_string(),
        });
    }
}

async fn run_topic_research_on(
    query: &str,
    answers: &[(String, String)],
    cancel: CancellationToken,
    config: TopicResearchConfig,
    host: Arc<dyn TopicResearchHost>,
) -> Result<String, CharlotteError> {
    check_cancel(&cancel)?;
    host.emit_node(ResearchNode::Decompose);
    host.emit_phase(ResearchNode::Decompose, query);
    let decompose_user = task_text(query, answers);
    let raw = host
        .complete(DECOMPOSE_INSTRUCTION, &decompose_user)
        .await?;
    let decomposition = parse_topic_decomposition(&raw, query, config.max_facets);
    host.emit_plan(&decomposition.prompt_block());

    if decomposition.facets.len() <= 1 {
        check_cancel(&cancel)?;
        return host.investigate(query, answers, "topic").await;
    }

    let parent = task_text(query, answers);
    let breakdown = decomposition.prompt_block();
    let facet_jobs: Vec<FacetJob> = decomposition
        .facets
        .iter()
        .map(|facet| FacetJob {
            query: facet_query(&parent, &breakdown, facet),
            answers: Vec::new(),
            label: facet.id.clone(),
        })
        .collect();

    host.emit_node(ResearchNode::Investigate);
    host.emit_phase(
        ResearchNode::Investigate,
        &format!("{} facets", facet_jobs.len()),
    );
    let facet_reports = run_jobs(
        facet_jobs,
        config.max_parallel_graphs,
        cancel.clone(),
        Arc::clone(&host),
    )
    .await?;
    check_cancel(&cancel)?;

    let mut traces = Vec::new();
    traces.push(Trace {
        source: "decomposition".to_string(),
        text: breakdown.clone(),
    });
    for (idx, report) in facet_reports.iter().enumerate() {
        let facet_id = decomposition
            .facets
            .get(idx)
            .map(|facet| facet.id.as_str())
            .unwrap_or("facet");
        traces.push(Trace {
            source: format!("facet:{facet_id}"),
            text: report.clone(),
        });
    }

    let facet_questions: Vec<String> = decomposition
        .facets
        .iter()
        .map(|facet| facet.question.clone())
        .collect();
    let mut sparks = harvest_and_gate(
        host.as_ref(),
        query,
        &traces,
        &facet_questions,
        config.max_sparks,
    )
    .await?;
    let spark_reports = follow_sparks(
        Arc::clone(&host),
        SparkFollow {
            parent: &parent,
            breakdown: &breakdown,
            depth: 0,
            config: &config,
        },
        &mut sparks,
        cancel.clone(),
    )
    .await?;
    for (claim, report) in &spark_reports {
        traces.push(Trace {
            source: format!("spark:{claim}"),
            text: report.clone(),
        });
    }

    if config.max_spark_depth > 0 && !spark_reports.is_empty() {
        let mut deeper = harvest_and_gate(
            host.as_ref(),
            query,
            &traces,
            &facet_questions,
            config.max_sparks,
        )
        .await?;
        let deeper_reports = follow_sparks(
            Arc::clone(&host),
            SparkFollow {
                parent: &parent,
                breakdown: &breakdown,
                depth: 1,
                config: &config,
            },
            &mut deeper,
            cancel.clone(),
        )
        .await?;
        sparks.extend(deeper);
        for (claim, report) in deeper_reports {
            traces.push(Trace {
                source: format!("spark:{claim}"),
                text: report,
            });
        }
    }

    check_cancel(&cancel)?;
    host.emit_node(ResearchNode::Write);
    host.emit_phase(ResearchNode::Write, query);
    let urls = collect_urls(&traces);
    let user = synthesis_prompt(SynthesisInput {
        query,
        answers,
        decomposition: &decomposition,
        facet_reports: &facet_reports,
        sparks: &sparks,
        traces: &traces,
        urls: &urls,
    });
    host.complete(SYNTH_INSTRUCTION, &user).await
}

struct FacetJob {
    query: String,
    answers: Vec<(String, String)>,
    label: String,
}

struct Trace {
    source: String,
    text: String,
}

async fn run_jobs(
    jobs: Vec<FacetJob>,
    limit: usize,
    cancel: CancellationToken,
    host: Arc<dyn TopicResearchHost>,
) -> Result<Vec<String>, CharlotteError> {
    if jobs.is_empty() {
        return Ok(Vec::new());
    }
    let limit = limit.max(1);
    let sem = Arc::new(Semaphore::new(limit));
    let mut set = JoinSet::new();
    let job_count = jobs.len();
    for (idx, job) in jobs.into_iter().enumerate() {
        check_cancel(&cancel)?;
        let permit_sem = Arc::clone(&sem);
        let cancel = cancel.clone();
        let host = Arc::clone(&host);
        set.spawn(async move {
            check_cancel(&cancel)?;
            let permit = permit_sem
                .acquire_owned()
                .await
                .map_err(|_| CharlotteError::msg("topic research pool closed"))?;
            check_cancel(&cancel)?;
            let report = host.investigate(&job.query, &job.answers, &job.label).await;
            drop(permit);
            report.map(|text| (idx, text))
        });
    }

    let mut slots: Vec<Option<String>> = vec![None; job_count];
    while let Some(joined) = set.join_next().await {
        match joined {
            Ok(Ok((idx, text))) => {
                if let Some(slot) = slots.get_mut(idx) {
                    *slot = Some(text);
                }
            }
            Ok(Err(err)) => {
                set.abort_all();
                return Err(err);
            }
            Err(err) => {
                set.abort_all();
                return Err(CharlotteError::msg(format!(
                    "topic research join failed: {err}"
                )));
            }
        }
    }
    let mut reports = Vec::new();
    for slot in slots {
        let Some(text) = slot else {
            return Err(CharlotteError::msg("topic research job missing"));
        };
        reports.push(text);
    }
    Ok(reports)
}

async fn harvest_and_gate(
    host: &dyn TopicResearchHost,
    query: &str,
    traces: &[Trace],
    facet_questions: &[String],
    max_sparks: usize,
) -> Result<Vec<TopicSpark>, CharlotteError> {
    host.emit_node(ResearchNode::Harvest);
    host.emit_phase(ResearchNode::Harvest, query);
    let user = format!(
        "Question: {query}\nFacet questions: {}\n\n{}",
        facet_questions.join("; "),
        trace_block(traces)
    );
    let raw = host.complete(HARVEST_INSTRUCTION, &user).await?;
    let mut sparks = parse_sparks(&raw, max_sparks);
    for spark in &mut sparks {
        if let Some(reason) = cheap_spark_gate(spark, facet_questions, query) {
            spark.kept = false;
            let _ = reason;
        } else {
            spark.kept = true;
        }
    }
    if sparks.iter().any(|spark| spark.kept) {
        screen_sparks(host, query, facet_questions, &mut sparks).await?;
    }
    Ok(sparks)
}

async fn screen_sparks(
    host: &dyn TopicResearchHost,
    query: &str,
    facet_questions: &[String],
    sparks: &mut [TopicSpark],
) -> Result<(), CharlotteError> {
    let payload: Vec<Value> = sparks
        .iter()
        .enumerate()
        .filter(|(_, spark)| spark.kept)
        .map(|(idx, spark)| {
            json!({
                "index": idx,
                "claim": spark.claim,
                "mechanism": spark.mechanism,
                "connection": spark.connection,
                "origin_trace": spark.origin_trace
            })
        })
        .collect();
    if payload.is_empty() {
        return Ok(());
    }
    let user = format!(
        "Question: {query}\nFacet questions: {facet_questions:?}\nSparks:\n{}",
        serde_json::to_string_pretty(&payload).unwrap_or_default()
    );
    let raw = host.complete(SCREEN_INSTRUCTION, &user).await?;
    let Some(val) = read_json(&raw) else {
        return Ok(());
    };
    let Some(rows) = val.get("decisions").and_then(Value::as_array) else {
        return Ok(());
    };
    for row in rows {
        let Some(idx) = row.get("index").and_then(Value::as_u64) else {
            continue;
        };
        let Ok(idx) = usize::try_from(idx) else {
            continue;
        };
        let keep = row.get("keep").and_then(Value::as_bool).unwrap_or(true);
        if keep {
            continue;
        }
        if let Some(spark) = sparks.get_mut(idx) {
            spark.kept = false;
        }
    }
    Ok(())
}

struct SparkFollow<'a> {
    parent: &'a str,
    breakdown: &'a str,
    depth: u32,
    config: &'a TopicResearchConfig,
}

async fn follow_sparks(
    host: Arc<dyn TopicResearchHost>,
    follow: SparkFollow<'_>,
    sparks: &mut [TopicSpark],
    cancel: CancellationToken,
) -> Result<Vec<(String, String)>, CharlotteError> {
    if follow.depth >= follow.config.max_spark_depth {
        return Ok(Vec::new());
    }
    let mut jobs = Vec::new();
    let mut claims = Vec::new();
    for spark in sparks.iter_mut() {
        if !spark.kept {
            continue;
        }
        if jobs.len() >= follow.config.max_spark_followups {
            spark.kept = false;
            continue;
        }
        claims.push(spark.claim.clone());
        jobs.push(FacetJob {
            query: spark_query(follow.parent, follow.breakdown, spark),
            answers: Vec::new(),
            label: format!("spark:{}", spark.claim),
        });
    }
    if jobs.is_empty() {
        return Ok(Vec::new());
    }
    host.emit_node(ResearchNode::Investigate);
    let reports = run_jobs(jobs, follow.config.max_parallel_graphs, cancel, host).await?;
    Ok(claims.into_iter().zip(reports).collect())
}

fn parse_sparks(raw: &str, max_sparks: usize) -> Vec<TopicSpark> {
    let Some(val) = read_json(raw) else {
        return Vec::new();
    };
    let Ok(wrapper) = serde_json::from_value::<SparkWrapper>(val) else {
        return Vec::new();
    };
    wrapper
        .sparks
        .into_iter()
        .filter(|spark| !spark.claim.trim().is_empty())
        .take(max_sparks.max(1))
        .map(|spark| TopicSpark {
            claim: spark.claim.trim().to_string(),
            mechanism: spark.mechanism.trim().to_string(),
            connection: spark.connection.trim().to_string(),
            origin_trace: spark.origin_trace.trim().to_string(),
            kept: false,
        })
        .collect()
}

fn cheap_spark_gate(spark: &TopicSpark, facet_questions: &[String], query: &str) -> Option<String> {
    if spark.claim.trim().len() < 8 {
        return Some("spark claim is empty or too short".to_string());
    }
    if spark.mechanism.trim().len() < 15 {
        return Some("spark missing concrete mechanism".to_string());
    }
    if spark.connection.trim().len() < MIN_CONNECTION_CHARS {
        return Some("spark missing a cross-trace connection".to_string());
    }
    if spark.origin_trace.trim().is_empty() {
        return Some("spark missing origin trace".to_string());
    }
    if !spark_joins_traces(spark) {
        return Some("spark does not join two traces".to_string());
    }
    if spark_restates_parent(spark, query) {
        return Some("spark restates the original question".to_string());
    }
    for question in facet_questions {
        if token_jaccard(&spark.claim, question) >= SPARK_DUPLICATE_JACCARD {
            return Some("spark restates a facet question".to_string());
        }
    }
    None
}

fn spark_restates_parent(spark: &TopicSpark, query: &str) -> bool {
    let combined = format!("{} {}", spark.claim, spark.mechanism);
    token_jaccard(&spark.claim, query) >= SPARK_DUPLICATE_JACCARD
        || token_jaccard(&combined, query) >= SPARK_DUPLICATE_JACCARD
        || token_jaccard(&spark.claim, query.trim()) >= SPARK_DUPLICATE_JACCARD
}

fn label_research_event(label: &str, event: ResearchEvent) -> ResearchEvent {
    let label = label.trim();
    if label.is_empty() {
        return event;
    }
    match event {
        ResearchEvent::Phase { node, preview } => ResearchEvent::Phase {
            node,
            preview: format!("[{label}] {preview}"),
        },
        ResearchEvent::Query(query) => ResearchEvent::Query(format!("[{label}] {query}")),
        ResearchEvent::Reading(url) => ResearchEvent::Reading(format!("[{label}] {url}")),
        ResearchEvent::Sources { query, pages } => ResearchEvent::Sources {
            query: format!("[{label}] {query}"),
            pages,
        },
    }
}

fn spark_joins_traces(spark: &TopicSpark) -> bool {
    let origin = spark.origin_trace.to_ascii_lowercase();
    let connection = spark.connection.to_ascii_lowercase();
    origin.contains('+')
        || origin.contains(',')
        || origin.contains('/')
        || origin.contains(" and ")
        || connection.contains("join")
        || connection.contains(" from ")
        || connection.contains(" with ")
        || connection.contains("facet")
        || connection.contains("trace")
}

fn facet_query(parent: &str, breakdown: &str, facet: &TopicFacet) -> String {
    format!(
        "Parent question:\n{parent}\n\n{breakdown}\nInvestigate this facet only:\n[{}] {}\nWhy it matters: {}",
        facet.id, facet.question, facet.why_it_matters
    )
}

fn spark_query(parent: &str, breakdown: &str, spark: &TopicSpark) -> String {
    format!(
        "Parent question:\n{parent}\n\n{breakdown}\nInvestigate this cross-trace connection:\nClaim: {}\nMechanism: {}\nConnection: {}",
        spark.claim, spark.mechanism, spark.connection
    )
}

struct SynthesisInput<'a> {
    query: &'a str,
    answers: &'a [(String, String)],
    decomposition: &'a TopicDecomposition,
    facet_reports: &'a [String],
    sparks: &'a [TopicSpark],
    traces: &'a [Trace],
    urls: &'a [String],
}

fn synthesis_prompt(input: SynthesisInput<'_>) -> String {
    let mut out = task_text(input.query, input.answers);
    out.push_str("\n\n");
    out.push_str(&input.decomposition.prompt_block());
    out.push_str("\nFacet reports:\n");
    for (idx, report) in input.facet_reports.iter().enumerate() {
        let id = input
            .decomposition
            .facets
            .get(idx)
            .map(|facet| facet.id.as_str())
            .unwrap_or("facet");
        out.push_str(&format!("\n## {id}\n{report}\n"));
    }
    let kept: Vec<&TopicSpark> = input.sparks.iter().filter(|spark| spark.kept).collect();
    if !kept.is_empty() {
        out.push_str("\nKept connections:\n");
        for spark in kept {
            out.push_str(&format!(
                "- {} :: {} ({})\n",
                spark.claim, spark.mechanism, spark.connection
            ));
        }
    }
    out.push_str("\nAllowed URLs:\n");
    if input.urls.is_empty() {
        out.push_str("- none\n");
    } else {
        for url in input.urls {
            out.push_str(&format!("- {url}\n"));
        }
    }
    out.push_str("\nTrace notes:\n");
    out.push_str(&trace_block(input.traces));
    out
}

fn trace_block(traces: &[Trace]) -> String {
    let mut out = String::new();
    for trace in traces {
        out.push_str(&format!("## {}\n{}\n\n", trace.source, trace.text));
    }
    out
}

fn collect_urls(traces: &[Trace]) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut urls = Vec::new();
    for trace in traces {
        for raw in trace.text.split_whitespace() {
            let trimmed = raw.trim_matches(|ch: char| {
                matches!(
                    ch,
                    '(' | ')' | '[' | ']' | '<' | '>' | ',' | '.' | '"' | '\''
                )
            });
            if !(trimmed.starts_with("http://") || trimmed.starts_with("https://")) {
                continue;
            }
            let key = trimmed.trim_end_matches('/').to_ascii_lowercase();
            if seen.insert(key) {
                urls.push(trimmed.to_string());
            }
        }
    }
    urls
}

fn token_jaccard(a: &str, b: &str) -> f32 {
    let ta = tokens(a);
    let tb = tokens(b);
    if ta.is_empty() || tb.is_empty() {
        return 0.0;
    }
    let inter = ta.intersection(&tb).count();
    let union = ta.union(&tb).count();
    if union == 0 {
        0.0
    } else {
        inter as f32 / union as f32
    }
}

fn tokens(text: &str) -> HashSet<String> {
    text.split(|ch: char| !ch.is_alphanumeric())
        .map(str::trim)
        .filter(|token| token.len() > 2)
        .map(str::to_ascii_lowercase)
        .collect()
}

fn clean_list(items: Vec<String>) -> Vec<String> {
    items
        .into_iter()
        .map(|item| item.trim().to_string())
        .filter(|item| !item.is_empty())
        .collect()
}

fn push_list(out: &mut String, label: &str, items: &[String]) {
    if items.is_empty() {
        return;
    }
    out.push_str(label);
    out.push_str(":\n");
    for item in items {
        out.push_str(&format!("- {item}\n"));
    }
}

fn check_cancel(cancel: &CancellationToken) -> Result<(), CharlotteError> {
    if cancel.is_cancelled() {
        Err(CharlotteError::msg("cancelled"))
    } else {
        Ok(())
    }
}

#[cfg(test)]
pub(super) use scripted::ScriptedHost;

#[cfg(test)]
mod scripted {
    use std::collections::VecDeque;
    use std::sync::Mutex;

    use super::*;

    pub(in super::super) struct ScriptedHost {
        pub replies: Mutex<VecDeque<String>>,
        pub graphs: Mutex<Vec<String>>,
        pub completes: Mutex<Vec<String>>,
        pub delay_ms: u64,
    }

    impl ScriptedHost {
        pub(in super::super) fn new(replies: Vec<String>) -> Self {
            Self {
                replies: Mutex::new(replies.into()),
                graphs: Mutex::new(Vec::new()),
                completes: Mutex::new(Vec::new()),
                delay_ms: 0,
            }
        }
    }

    #[async_trait]
    impl TopicResearchHost for ScriptedHost {
        async fn complete(&self, _instruction: &str, user: &str) -> Result<String, CharlotteError> {
            self.completes
                .lock()
                .unwrap_or_else(|err| err.into_inner())
                .push(user.to_string());
            self.replies
                .lock()
                .unwrap_or_else(|err| err.into_inner())
                .pop_front()
                .ok_or_else(|| CharlotteError::msg("scripted reply missing"))
        }

        async fn investigate(
            &self,
            query: &str,
            _answers: &[(String, String)],
            _label: &str,
        ) -> Result<String, CharlotteError> {
            if self.delay_ms > 0 {
                tokio::time::sleep(std::time::Duration::from_millis(self.delay_ms)).await;
            }
            self.graphs
                .lock()
                .unwrap_or_else(|err| err.into_inner())
                .push(query.to_string());
            Ok(format!(
                "Findings for {query}\nhttps://example.org/{}\n",
                self.graphs
                    .lock()
                    .unwrap_or_else(|err| err.into_inner())
                    .len()
            ))
        }

        fn emit_node(&self, _node: ResearchNode) {}
        fn emit_plan(&self, _plan: &str) {}
        fn emit_phase(&self, _node: ResearchNode, _preview: &str) {}
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::*;

    fn two_facet_json() -> String {
        serde_json::json!({
            "problem": "keep schema and types aligned",
            "constraints": ["no codegen"],
            "assumptions": ["build-time checks are required"],
            "facets": [
                {"id": "detect", "question": "how to detect silent drift", "why_it_matters": "catch breakage"},
                {"id": "align", "question": "how to keep rust types aligned", "why_it_matters": "type safety"}
            ],
            "success_criteria": ["cited report"],
            "out_of_scope": ["ui"]
        })
        .to_string()
    }

    #[test]
    fn parse_decomposition_caps_facets_and_falls_back() {
        let raw = r#"{
            "problem": "retrieve vectors quickly",
            "facets": [
                {"id": "index", "question": "how to index", "why_it_matters": "latency"},
                {"id": "", "question": "how to cache", "why_it_matters": "cost"},
                {"id": "empty", "question": "  ", "why_it_matters": "skip"},
                {"id": "rank", "question": "how to rank", "why_it_matters": "quality"}
            ]
        }"#;
        let parsed = parse_topic_decomposition(raw, "vector search", 2);
        assert_eq!(parsed.facets.len(), 2);
        assert_eq!(
            parsed.facets.get(1).map(|facet| facet.id.as_str()),
            Some("facet_2")
        );

        let fallback = parse_topic_decomposition("not json", "vector search", 8);
        assert_eq!(fallback.facets.len(), 1);
        assert_eq!(
            fallback.facets.first().map(|facet| facet.question.as_str()),
            Some("vector search")
        );
    }

    #[tokio::test]
    async fn orchestrator_runs_one_graph_per_facet_and_returns_one_report() {
        let host = Arc::new(ScriptedHost::new(vec![
            two_facet_json(),
            serde_json::json!({ "sparks": [] }).to_string(),
            "Final cited report https://example.org/1".to_string(),
        ]));
        let report = run_topic_research_on(
            "schema drift",
            &[],
            CancellationToken::new(),
            TopicResearchConfig {
                max_spark_depth: 0,
                ..TopicResearchConfig::default()
            },
            Arc::clone(&host) as Arc<dyn TopicResearchHost>,
        )
        .await
        .expect("report");
        assert_eq!(report, "Final cited report https://example.org/1");
        let graphs = host.graphs.lock().unwrap_or_else(|err| err.into_inner());
        assert_eq!(graphs.len(), 2);
        assert!(graphs.iter().any(|query| query.contains("silent drift")));
        assert!(
            graphs
                .iter()
                .any(|query| query.contains("rust types aligned"))
        );
    }

    #[tokio::test]
    async fn restated_spark_is_dropped_and_not_researched() {
        let host = Arc::new(ScriptedHost::new(vec![
            two_facet_json(),
            serde_json::json!({
                "sparks": [{
                    "claim": "how to detect silent drift",
                    "mechanism": "Compare migration files against compiled query types",
                    "connection": "joins detect traces with align traces",
                    "origin_trace": "facet:detect+facet:align"
                }]
            })
            .to_string(),
            "Final cited report".to_string(),
        ]));
        run_topic_research_on(
            "schema drift",
            &[],
            CancellationToken::new(),
            TopicResearchConfig {
                max_spark_depth: 0,
                ..TopicResearchConfig::default()
            },
            Arc::clone(&host) as Arc<dyn TopicResearchHost>,
        )
        .await
        .expect("report");
        let graphs = host.graphs.lock().unwrap_or_else(|err| err.into_inner());
        assert_eq!(graphs.len(), 2);
        assert!(
            graphs
                .iter()
                .all(|query| !query.contains("cross-trace connection"))
        );
    }

    #[tokio::test]
    async fn cross_trace_spark_gets_one_follow_up() {
        let host = Arc::new(ScriptedHost::new(vec![
            two_facet_json(),
            serde_json::json!({
                "sparks": [{
                    "claim": "Use migration hashes as a runtime type fingerprint",
                    "mechanism": "Hash the live schema and compare it with the fingerprint baked into query types",
                    "connection": "joins detect traces with align traces",
                    "origin_trace": "facet:detect+facet:align"
                }]
            })
            .to_string(),
            serde_json::json!({
                "decisions": [{"index": 0, "keep": true, "reason": "new combination"}]
            })
            .to_string(),
            serde_json::json!({ "sparks": [] }).to_string(),
            "Final cited report".to_string(),
        ]));
        run_topic_research_on(
            "schema drift",
            &[],
            CancellationToken::new(),
            TopicResearchConfig {
                max_spark_depth: 1,
                max_spark_followups: 1,
                ..TopicResearchConfig::default()
            },
            Arc::clone(&host) as Arc<dyn TopicResearchHost>,
        )
        .await
        .expect("report");
        let graphs = host.graphs.lock().unwrap_or_else(|err| err.into_inner());
        assert_eq!(graphs.len(), 3);
        assert!(
            graphs
                .iter()
                .any(|query| query.contains("runtime type fingerprint"))
        );
    }

    #[tokio::test]
    async fn cancel_stops_new_facet_jobs() {
        let host = Arc::new(ScriptedHost {
            replies: Mutex::new(vec![two_facet_json()].into()),
            graphs: Mutex::new(Vec::new()),
            completes: Mutex::new(Vec::new()),
            delay_ms: 80,
        });
        let cancel = CancellationToken::new();
        let cancel_task = cancel.clone();
        tokio::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
            cancel_task.cancel();
        });
        let err = run_topic_research_on(
            "schema drift",
            &[],
            cancel,
            TopicResearchConfig {
                max_parallel_graphs: 1,
                max_spark_depth: 0,
                ..TopicResearchConfig::default()
            },
            Arc::clone(&host) as Arc<dyn TopicResearchHost>,
        )
        .await
        .expect_err("cancelled");
        assert!(err.to_string().contains("cancelled"));
        let graphs = host.graphs.lock().unwrap_or_else(|err| err.into_inner());
        assert!(graphs.len() < 2);
    }

    #[tokio::test]
    async fn decompose_receives_clarifying_answers() {
        let host = Arc::new(ScriptedHost::new(vec![
            two_facet_json(),
            serde_json::json!({ "sparks": [] }).to_string(),
            "Final cited report https://example.org/1".to_string(),
        ]));
        run_topic_research_on(
            "schema drift",
            &[(
                "What mechanism does this idea propose?".to_string(),
                "Compare migration files against compiled query types".to_string(),
            )],
            CancellationToken::new(),
            TopicResearchConfig {
                max_spark_depth: 0,
                ..TopicResearchConfig::default()
            },
            Arc::clone(&host) as Arc<dyn TopicResearchHost>,
        )
        .await
        .expect("report");
        let completes = host.completes.lock().unwrap_or_else(|err| err.into_inner());
        let first = completes.first().expect("decompose payload");
        assert!(first.contains("schema drift"));
        assert!(first.contains("Compare migration files against compiled query types"));
    }

    #[test]
    fn spark_that_restates_parent_claim_and_mechanism_is_dropped() {
        let spark = TopicSpark {
            claim: "Skip-list eviction for critical tokens".into(),
            mechanism: "Keep a skip list of user-marked tokens during cache eviction".into(),
            connection: "joins eviction traces with skip-list traces".into(),
            origin_trace: "facet:evict+facet:index".into(),
            kept: false,
        };
        let reason = cheap_spark_gate(
            &spark,
            &["how to evict tokens".into()],
            "Skip-list eviction for critical tokens Keep a skip list of user-marked tokens during cache eviction",
        );
        assert_eq!(
            reason.as_deref(),
            Some("spark restates the original question")
        );
    }

    #[test]
    fn labeled_progress_prefixes_search_and_read_events() {
        let labeled =
            label_research_event("detect", ResearchEvent::Query("schema drift".to_string()));
        assert_eq!(
            labeled,
            ResearchEvent::Query("[detect] schema drift".to_string())
        );
    }
}
