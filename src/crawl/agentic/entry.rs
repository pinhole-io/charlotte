use super::href::{action_state_key, count_new_hrefs, dispatch_act, target_href_set};
use super::remember_credential::{
    already_kept, credential_origin_allows, credential_origin_left_result, enter_document,
    kept_page_row, redact_credential_values, remember_new_document, remember_page, target_href,
    typesafe_credentials, walk_back_path,
};
use super::*;

/// Run a bounded System One–guided crawl on `actor`.
pub async fn agentic_crawl(
    actor: &mut dyn PageActor,
    config: &AgenticCrawlConfig,
    http: &HttpClient,
    llm: Option<&AgenticLlm>,
) -> Result<Value, CharlotteError> {
    config.url_policy.check_resolved(&config.seed_url).await?;
    if config.credential_origins.is_some() && !actor.supports_secret_input() {
        return Err(CharlotteError::msg(
            "credential input is unsupported by this page actor",
        ));
    }
    let robots = if config.respect_robots {
        Some(RobotsFetcher::with_policy(config.url_policy.clone())?)
    } else {
        None
    };
    if let Some(r) = &robots
        && !r.is_allowed(&config.seed_url).await?
    {
        return Err(CharlotteError::msg("seed_url blocked by robots.txt"));
    }

    actor.start().await?;
    let mut page = actor.navigate(&config.seed_url).await?;
    if page.url.trim().is_empty() {
        page.url = config.seed_url.clone();
    }
    if !credential_origin_allows(config, &page.url) {
        let _ = actor.stop().await;
        return Ok(credential_origin_left_result());
    }
    redact_credential_values(config, &mut page);

    let creds = typesafe_credentials(llm.map(|l| &l.options), config.use_env_system_one);
    let input_names = config.input_names();
    let mut visited = HashSet::new();
    visited.insert(page.url.clone());
    let mut link_inventories: HashMap<String, Vec<RawTarget>> = HashMap::new();
    let mut exclude_hrefs: HashSet<String> = HashSet::new();
    let mut path = vec![PathHop {
        url: canonical_page_url(&page.url),
        title: page.title.clone(),
    }];
    let mut tried: HashMap<String, Vec<TriedHop>> = HashMap::new();
    let mut visit_counts: HashMap<String, u32> = HashMap::new();
    visit_counts.insert(canonical_page_url(&page.url), 1);
    let mut scrolls_on: HashMap<String, u32> = HashMap::new();
    let mut seen_hrefs = target_href_set(&page.targets);
    let mut new_targets_since_scroll = 0u32;
    let mut attempted_actions = HashSet::new();

    let mut kept_pages = Vec::new();
    let mut trace = Vec::new();
    let mut pages_kept = 0usize;
    let mut last_act = None;
    let mut system_one_steps = 0u32;
    let mut heuristic_steps = 0u32;
    let mut extracts = 0u32;
    let mut stopped_reason = "max_steps".to_string();

    for step in 1..=config.max_steps {
        if !config.delay_between_steps.is_zero() && step > 1 {
            tokio::time::sleep(config.delay_between_steps).await;
        }
        if creds.is_none() {
            if page_matches_goal(&page.url, &page.title, &config.goal) {
                tracing::info!(
                    target: "charlotte::agentic_crawl",
                    step,
                    "crawl goal reached"
                );
                if !already_kept(&kept_pages, &page.url) {
                    kept_pages.push(kept_page_row(&page));
                    pages_kept += 1;
                }
                trace.push(json!({
                    "step": step,
                    "url": page.url,
                    "act": "stop",
                    "target": Value::Null,
                    "keep": true,
                    "need_extract": false,
                    "via_system_one": false,
                    "goal_reached": true,
                }));
                stopped_reason = "goal_reached".into();
                break;
            }
            return Err(CharlotteError::msg(
                "System One credentials missing. Set TYPESAFE_API_KEY so agentic_crawl can pick actions.",
            ));
        }
        let page_url = if page.url.trim().is_empty() {
            config.seed_url.as_str()
        } else {
            page.url.as_str()
        };
        let page_key = canonical_page_url(page_url);
        let inventory_live = link_inventories.contains_key(&page_key);
        let raw_targets = link_inventories
            .get(&page_key)
            .map(Vec::as_slice)
            .unwrap_or(page.targets.as_slice());
        let observed = select_crawl_targets(
            &page.targets,
            &config.goal,
            &config.url_policy,
            page_url,
            config.same_origin_only,
            &exclude_hrefs,
        );
        let empty_tried = Vec::new();
        let tried_here = tried.get(&page_key).unwrap_or(&empty_tried);
        let follow_candidates = filter_follow_candidates(
            raw_targets,
            &config.url_policy,
            page_url,
            config.same_origin_only,
            &exclude_hrefs,
        );
        let tried_hrefs: Vec<String> = tried_here.iter().map(|hop| hop.href.clone()).collect();
        let sections = group_link_sections(without_tried_follows(follow_candidates, &tried_hrefs));
        let follow_targets = follow_menu(&sections);
        let kept: Vec<PathHop> = kept_pages
            .iter()
            .filter_map(|row| {
                Some(PathHop {
                    url: row.get("url")?.as_str()?.to_string(),
                    title: row.get("title")?.as_str()?.to_string(),
                })
            })
            .collect();
        let opened: Vec<TriedHop> = tried.values().flatten().cloned().collect();
        let ctx = StepCtx {
            goal: &config.goal,
            page: &page,
            observed_targets: &observed,
            sections: &sections,
            follow_targets: &follow_targets,
            step,
            max_steps: config.max_steps,
            pages_kept,
            max_pages: config.max_pages,
            can_type: config.can_type(),
            input_names: &input_names,
            last_act,
            has_link_inventory: inventory_live,
            path: &path,
            tried_here,
            kept: &kept,
            opened: &opened,
            visits_here: visit_counts.get(&page_key).copied().unwrap_or(1),
            scrolls_here: scrolls_on.get(&page_key).copied().unwrap_or(0),
            new_targets_since_scroll,
        };
        let mut decision = decide_step(http, creds.as_ref(), &ctx).await?;
        // The caller passed a schema. That is a request to extract every new page.
        if config.extract_schema.is_some() && !page.markdown.trim().is_empty() {
            decision.keep = true;
            decision.need_extract = true;
        }
        if decision.via_system_one {
            system_one_steps += 1;
        } else {
            heuristic_steps += 1;
        }
        let source = if decision.via_system_one {
            "system_one"
        } else {
            "no_system_one"
        };
        tracing::info!(
            target: "charlotte::agentic_crawl",
            step,
            source,
            keep = decision.keep,
            act = decision.act.as_str(),
            need_extract = decision.need_extract,
            "crawl step decided"
        );

        if decision.act != CrawlAct::Stop
            && !attempted_actions.insert(action_state_key(&page, &decision))
        {
            trace.push(json!({
                "step": step,
                "url": page.url,
                "act": decision.act.as_str(),
                "section": decision.section_key,
                "target": decision.target_id,
                "keep": decision.keep,
                "need_extract": decision.need_extract,
                "via_system_one": decision.via_system_one,
                "blocked": "repeated_action",
            }));
            // The crawl is stuck on this page. Keep its text before leaving.
            remember_page(
                &mut kept_pages,
                &mut pages_kept,
                &mut extracts,
                &page,
                llm,
                config,
                decision.need_extract,
            )
            .await;
            stopped_reason = "repeated_action".into();
            break;
        }

        if decision.keep {
            remember_page(
                &mut kept_pages,
                &mut pages_kept,
                &mut extracts,
                &page,
                llm,
                config,
                decision.need_extract,
            )
            .await;
        }

        trace.push(json!({
            "step": step,
            "url": page.url,
            "act": decision.act.as_str(),
            "section": decision.section_key,
            "target": decision.target_id,
            "keep": decision.keep,
            "need_extract": decision.need_extract,
            "via_system_one": decision.via_system_one,
        }));

        if pages_kept >= config.max_pages {
            stopped_reason = "max_pages".into();
            break;
        }
        if decision.act == CrawlAct::Stop {
            stopped_reason = if decision.via_system_one {
                "system_one_stop".into()
            } else {
                "system_one_unavailable".into()
            };
            break;
        }

        let action_targets: &[RawTarget] = match decision.act {
            CrawlAct::Follow => &follow_targets,
            CrawlAct::Click | CrawlAct::Type => &observed,
            _ => &[],
        };
        let followed_href = if decision.act == CrawlAct::Follow {
            decision
                .target_id
                .as_deref()
                .and_then(|id| target_href(action_targets, id))
                .map(ToOwned::to_owned)
        } else {
            None
        };
        // `back` walks the crawl's own trail. Session history would step off the
        // crawl entirely, into the blank tab the browser started on.
        let back_target = if decision.act == CrawlAct::Back {
            path.iter().rev().nth(1).map(|hop| hop.url.clone())
        } else {
            None
        };
        let next = dispatch_act(
            actor,
            &decision,
            config,
            action_targets,
            &robots,
            page_url,
            back_target.as_deref(),
        )
        .await?;
        if let Some(mut next) = next {
            if !credential_origin_allows(config, &next.url) {
                stopped_reason = "credential_origin_left".into();
                break;
            }
            redact_credential_values(config, &mut next);
            if !next.url.is_empty() && next.url != page.url {
                visited.insert(next.url.clone());
            }
            if decision.act == CrawlAct::GetLinks {
                link_inventories.insert(canonical_page_url(&next.url), next.targets.clone());
                let _ = count_new_hrefs(&mut seen_hrefs, &next.targets);
            }
            if matches!(decision.act, CrawlAct::ScrollDown | CrawlAct::ScrollUp) {
                *scrolls_on.entry(page_key.clone()).or_insert(0) += 1;
                new_targets_since_scroll = count_new_hrefs(&mut seen_hrefs, &next.targets);
            }
            if decision.act == CrawlAct::Follow {
                if let Some(href) = &followed_href {
                    tried.entry(page_key.clone()).or_default().push(TriedHop {
                        href: canonical_page_url(href),
                        landed_title: next.title.clone(),
                    });
                }
                if same_document(&page.url, &next.url) {
                    if let Some(href) = followed_href {
                        exclude_hrefs.insert(canonical_page_url(&href));
                    }
                } else {
                    exclude_hrefs.clear();
                    remember_new_document(
                        &mut path,
                        &mut visit_counts,
                        &mut seen_hrefs,
                        &mut new_targets_since_scroll,
                        &link_inventories,
                        &next,
                    );
                }
                if let Some(inv) = link_inventories.get(&canonical_page_url(&next.url)) {
                    next.targets = inv.clone();
                }
            }
            if matches!(decision.act, CrawlAct::Click | CrawlAct::Type)
                && !same_document(&page.url, &next.url)
            {
                exclude_hrefs.clear();
                remember_new_document(
                    &mut path,
                    &mut visit_counts,
                    &mut seen_hrefs,
                    &mut new_targets_since_scroll,
                    &link_inventories,
                    &next,
                );
            }
            if decision.act == CrawlAct::Back {
                exclude_hrefs.clear();
                walk_back_path(&mut path, &next);
                enter_document(
                    &mut visit_counts,
                    &mut seen_hrefs,
                    &mut new_targets_since_scroll,
                    &link_inventories,
                    &next,
                );
                if let Some(inv) = link_inventories.get(&canonical_page_url(&next.url)) {
                    next.targets = inv.clone();
                }
            }
            page = next;
            last_act = Some(decision.act);
        } else {
            stopped_reason = "dispatch_failed".into();
            break;
        }
    }

    let _ = actor.stop().await;
    Ok(json!({
        "ok": true,
        "pages": kept_pages,
        "trace": trace,
        "stopped_reason": stopped_reason,
        "via_system_one": { "steps": system_one_steps, "heuristic_steps": heuristic_steps, "extracts": extracts },
        "pages_kept": pages_kept,
        "visited_count": visited.len(),
    }))
}

/// Run [`agentic_crawl`] on the shared headed [`BrowserHandle`].
pub async fn agentic_crawl_with_handle(
    handle: Arc<BrowserHandle>,
    config: &AgenticCrawlConfig,
    http: &HttpClient,
    llm: Option<&AgenticLlm>,
) -> Result<Value, CharlotteError> {
    let mut actor = HandlePageActor::new(handle);
    agentic_crawl(&mut actor, config, http, llm).await
}
