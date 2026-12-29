use super::*;

#[cfg_attr(not(feature = "serve"), allow(dead_code))]
#[async_trait]
impl CrawlExecutor for CrawlRuntime {
    fn ready_browser_count(&self) -> usize {
        self.pool.ready_browser_count()
    }

    fn browser_pool_size(&self) -> usize {
        self.config.browser_pool_size
    }

    fn server_deadline(&self) -> Duration {
        self.config.crawl_deadline
    }

    fn cancel_margin(&self) -> Duration {
        self.config.cancel_margin
    }

    async fn scrape(&self, url: &str, deadline: Duration) -> Result<CrawlPage, CharlotteError> {
        let value = self
            .scrape_value(
                url,
                deadline,
                CrawlScrapeOptions::from_browser(&self.browser),
            )
            .await?;
        Ok(CrawlPage::from_value(url, &value))
    }
}

/// The shorter of the server deadline and the client timeout minus `margin`.
#[must_use]
#[cfg_attr(not(any(test, feature = "serve")), allow(dead_code))]
pub(crate) fn effective_deadline(
    server: Duration,
    client_timeout_s: Option<f64>,
    margin: Duration,
) -> Duration {
    let Some(secs) = client_timeout_s else {
        return server;
    };
    if !secs.is_finite() || secs <= 0.0 {
        return Duration::ZERO;
    }
    let client = Duration::from_secs_f64(secs);
    server.min(client.saturating_sub(margin))
}

/// Memory and task counts from the host. Missing files mean the limit is unknown.
pub(crate) trait ResourceProbe: Send + Sync {
    /// Current sample. `None` fields mean the probe has no reading.
    fn sample(&self) -> ResourceSample;
}

/// One reading from a [`ResourceProbe`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ResourceSample {
    /// Current memory use in bytes.
    pub memory_bytes: Option<u64>,
    /// Current task count.
    pub task_count: Option<u64>,
}

/// Read cgroup v2 files, then cgroup v1 paths.
#[derive(Debug, Default)]
pub(crate) struct CgroupProbe;

impl ResourceProbe for CgroupProbe {
    fn sample(&self) -> ResourceSample {
        ResourceSample {
            memory_bytes: read_cgroup_counter(&[
                "/sys/fs/cgroup/memory.current",
                "/sys/fs/cgroup/memory/memory.usage_in_bytes",
            ]),
            task_count: read_cgroup_counter(&[
                "/sys/fs/cgroup/pids.current",
                "/sys/fs/cgroup/pids/pids.current",
            ]),
        }
    }
}

/// Refuse the crawl when a soft limit is already reached.
pub(crate) fn ensure_headroom(
    probe: &dyn ResourceProbe,
    config: &CrawlCapacityConfig,
) -> Result<(), CharlotteError> {
    let sample = probe.sample();
    if let Some(bytes) = sample.memory_bytes
        && bytes >= config.memory_soft_limit
    {
        return Err(CharlotteError::Overloaded {
            reason: OverloadReason::Memory,
            retry_after: config.retry_after,
        });
    }
    if let Some(tasks) = sample.task_count
        && tasks >= config.task_soft_limit
    {
        return Err(CharlotteError::Overloaded {
            reason: OverloadReason::Tasks,
            retry_after: config.retry_after,
        });
    }
    Ok(())
}

pub(crate) fn read_cgroup_counter(paths: &[&str]) -> Option<u64> {
    for path in paths {
        let Ok(text) = std::fs::read_to_string(path) else {
            continue;
        };
        let text = text.trim();
        if text == "max" {
            return None;
        }
        if let Ok(value) = text.parse::<u64>() {
            return Some(value);
        }
    }
    None
}

#[derive(Clone)]
pub(crate) struct AdmissionController {
    pub(super) inner: Arc<AdmissionInner>,
}

pub(super) struct AdmissionInner {
    pub(super) free: Mutex<Vec<usize>>,
    pub(super) retry_after: Duration,
}

pub(crate) struct AdmissionLease {
    pub(super) slot: usize,
    pub(super) inner: Arc<AdmissionInner>,
    pub(super) released: bool,
}

impl AdmissionController {
    pub(crate) fn new(max_active: usize, retry_after: Duration) -> Self {
        Self {
            inner: Arc::new(AdmissionInner {
                free: Mutex::new((0..max_active).collect()),
                retry_after,
            }),
        }
    }

    pub(crate) fn try_acquire(&self) -> Result<AdmissionLease, CharlotteError> {
        let mut free = lock_mutex(&self.inner.free);
        let Some(slot) = free.pop() else {
            return Err(CharlotteError::Overloaded {
                reason: OverloadReason::Admission,
                retry_after: self.inner.retry_after,
            });
        };
        Ok(AdmissionLease {
            slot,
            inner: Arc::clone(&self.inner),
            released: false,
        })
    }

    #[cfg(test)]
    pub(crate) fn available(&self) -> usize {
        lock_mutex(&self.inner.free).len()
    }
}

impl Drop for AdmissionLease {
    fn drop(&mut self) {
        if self.released {
            return;
        }
        self.released = true;
        let mut free = lock_mutex(&self.inner.free);
        if !free.contains(&self.slot) {
            free.push(self.slot);
        }
    }
}

/// Run `work` on a slot. On timeout the slot stays held until `work` ends.
pub(crate) async fn run_admitted<T, Fut>(
    admission: &AdmissionController,
    deadline: Duration,
    work: Fut,
) -> Result<T, CharlotteError>
where
    T: Send + 'static,
    Fut: Future<Output = Result<T, CharlotteError>> + Send + 'static,
{
    let lease = admission.try_acquire()?;
    let (sender, receiver) = tokio::sync::oneshot::channel();
    tokio::spawn(async move {
        let result = work.await;
        drop(lease);
        let _ = sender.send(result);
    });
    match tokio::time::timeout(deadline, receiver).await {
        Ok(Ok(result)) => result,
        Ok(Err(_)) => Err(CharlotteError::msg("crawl task ended without a result")),
        Err(_) => Err(CharlotteError::DeadlineExceeded { deadline }),
    }
}

#[derive(Clone)]
pub(super) struct DomainLimiter {
    pub(super) inner: Arc<DomainInner>,
}

pub(super) struct DomainInner {
    pub(super) max_active: usize,
    pub(super) hosts: Mutex<HashMap<String, Arc<Semaphore>>>,
}

pub(super) struct DomainPermit {
    pub(super) _permit: OwnedSemaphorePermit,
}

impl DomainLimiter {
    pub(super) fn new(max_active: usize) -> Self {
        Self {
            inner: Arc::new(DomainInner {
                max_active,
                hosts: Mutex::new(HashMap::new()),
            }),
        }
    }

    pub(super) async fn acquire(&self, url: &str) -> Result<DomainPermit, CharlotteError> {
        let semaphore = self.semaphore_for(url)?;
        let permit = semaphore
            .acquire_owned()
            .await
            .map_err(|_| CharlotteError::msg("domain limiter is closed"))?;
        Ok(DomainPermit { _permit: permit })
    }

    #[cfg(test)]
    pub(super) fn try_acquire(&self, url: &str) -> Result<Option<DomainPermit>, CharlotteError> {
        let semaphore = self.semaphore_for(url)?;
        match semaphore.try_acquire_owned() {
            Ok(permit) => Ok(Some(DomainPermit { _permit: permit })),
            Err(_) => Ok(None),
        }
    }

    pub(super) fn semaphore_for(&self, url: &str) -> Result<Arc<Semaphore>, CharlotteError> {
        let host = host_key(url)?;
        let mut hosts = lock_mutex(&self.inner.hosts);
        if let Some(existing) = hosts.get(&host) {
            return Ok(Arc::clone(existing));
        }
        if hosts.len() >= MAX_TRACKED_DOMAINS {
            hosts.retain(|_, semaphore| semaphore.available_permits() < self.inner.max_active);
            if hosts.len() >= MAX_TRACKED_DOMAINS {
                return Err(CharlotteError::msg("too many domains in flight"));
            }
        }
        let semaphore = Arc::new(Semaphore::new(self.inner.max_active));
        hosts.insert(host, Arc::clone(&semaphore));
        Ok(semaphore)
    }
}

pub(super) fn host_key(url: &str) -> Result<String, CharlotteError> {
    let parsed = Url::parse(url).map_err(|_| CharlotteError::msg("invalid URL"))?;
    parsed
        .host_str()
        .map(|host| host.to_ascii_lowercase())
        .ok_or_else(|| CharlotteError::msg("URL has no host"))
}

pub(super) fn lock_mutex<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

pub(super) fn env_usize(key: &str) -> Result<Option<usize>, CharlotteError> {
    let Some(raw) = env_raw(key) else {
        return Ok(None);
    };
    let value = raw
        .parse::<usize>()
        .map_err(|_| CharlotteError::msg(format!("{key} must be an integer greater than zero")))?;
    if value == 0 {
        return Err(CharlotteError::msg(format!(
            "{key} must be an integer greater than zero"
        )));
    }
    Ok(Some(value))
}

pub(super) fn env_u64(key: &str) -> Result<Option<u64>, CharlotteError> {
    let Some(raw) = env_raw(key) else {
        return Ok(None);
    };
    raw.parse::<u64>()
        .map(Some)
        .map_err(|_| CharlotteError::msg(format!("{key} must be an integer")))
}

pub(super) fn env_raw(key: &str) -> Option<String> {
    let raw = std::env::var(key).ok()?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

/// True when `error` is a URL policy rejection the caller can treat as a bad request.
#[must_use]
#[cfg_attr(not(feature = "serve"), allow(dead_code))]
pub(crate) fn is_url_rejection(error: &CharlotteError) -> bool {
    matches!(
        error.to_string().as_str(),
        "invalid URL"
            | "URL scheme is not allowed"
            | "URL user information is not allowed"
            | "URL has no host"
            | "URL has no network port"
            | "URL host could not be resolved"
            | "URL host resolved to no addresses"
            | "blocked non-public network address"
            | "blocked metadata-style host"
            | "host is not in the URL allow-list"
    )
}
