use super::*;
use std::sync::atomic::{AtomicBool, Ordering};
use tokio::sync::Notify;

struct FakeProbe {
    memory_bytes: Option<u64>,
    task_count: Option<u64>,
}

impl ResourceProbe for FakeProbe {
    fn sample(&self) -> ResourceSample {
        ResourceSample {
            memory_bytes: self.memory_bytes,
            task_count: self.task_count,
        }
    }
}

#[test]
fn pool_larger_than_the_page_cap_is_rejected() {
    let mut config = CrawlCapacityConfig::agent();
    config.browser_pool_size = config.max_pages + 1;
    assert!(config.validate().is_err());
}

#[test]
fn missing_cgroup_file_is_unknown() {
    assert!(read_cgroup_counter(&["/no/such/charlotte/cgroup"]).is_none());
}

#[test]
fn resource_probe_trips_memory_and_task_limits() {
    let config = CrawlCapacityConfig::agent();
    let under = FakeProbe {
        memory_bytes: Some(1),
        task_count: Some(1),
    };
    assert!(ensure_headroom(&under, &config).is_ok());

    let memory = FakeProbe {
        memory_bytes: Some(config.memory_soft_limit),
        task_count: None,
    };
    let memory_error = ensure_headroom(&memory, &config).unwrap_err();
    assert!(matches!(
        memory_error,
        CharlotteError::Overloaded {
            reason: OverloadReason::Memory,
            ..
        }
    ));

    let tasks = FakeProbe {
        memory_bytes: None,
        task_count: Some(config.task_soft_limit),
    };
    let task_error = ensure_headroom(&tasks, &config).unwrap_err();
    assert!(matches!(
        task_error,
        CharlotteError::Overloaded {
            reason: OverloadReason::Tasks,
            ..
        }
    ));
}

#[test]
fn admission_rejects_when_every_slot_is_taken() {
    let admission = AdmissionController::new(1, DEFAULT_RETRY_AFTER);
    let held = admission.try_acquire().expect("first slot");
    let rejected = match admission.try_acquire() {
        Err(error) => error,
        Ok(_lease) => panic!("second acquire should fail"),
    };
    assert!(matches!(
        rejected,
        CharlotteError::Overloaded {
            reason: OverloadReason::Admission,
            ..
        }
    ));
    drop(held);
    assert!(admission.try_acquire().is_ok());
}

#[test]
fn domain_limiter_caps_one_host() {
    let limiter = DomainLimiter::new(2);
    let first = limiter
        .try_acquire("https://Example.com/a")
        .expect("host")
        .expect("first permit");
    let _second = limiter
        .try_acquire("https://example.com/b")
        .expect("host")
        .expect("second permit");
    assert!(
        limiter
            .try_acquire("https://example.com/c")
            .expect("host")
            .is_none()
    );
    assert!(
        limiter
            .try_acquire("https://other.test/")
            .expect("other host")
            .is_some()
    );
    drop(first);
    assert!(
        limiter
            .try_acquire("https://example.com/d")
            .expect("host")
            .is_some()
    );
}

#[tokio::test]
async fn deadline_returns_while_the_lease_stays_held() {
    let admission = AdmissionController::new(1, DEFAULT_RETRY_AFTER);
    let release = Arc::new(Notify::new());
    let entered = Arc::new(Notify::new());
    let release_task = Arc::clone(&release);
    let entered_task = Arc::clone(&entered);
    let pending = tokio::spawn({
        let admission = admission.clone();
        async move {
            run_admitted(&admission, Duration::from_millis(40), async move {
                entered_task.notify_one();
                release_task.notified().await;
                Ok::<(), CharlotteError>(())
            })
            .await
        }
    });
    entered.notified().await;
    let error = pending.await.expect("task").unwrap_err();
    assert!(matches!(error, CharlotteError::DeadlineExceeded { .. }));
    assert_eq!(admission.available(), 0);
    release.notify_one();
    let released = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&released);
    tokio::time::timeout(Duration::from_secs(1), async move {
        loop {
            if admission.available() == 1 {
                flag.store(true, Ordering::SeqCst);
                break;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("slot released");
    assert!(released.load(Ordering::SeqCst));
}

#[test]
fn client_timeout_shortens_the_server_deadline() {
    let server = Duration::from_secs(80);
    let margin = Duration::from_secs(5);
    assert_eq!(
        effective_deadline(server, Some(30.0), margin),
        Duration::from_secs(25)
    );
    assert_eq!(effective_deadline(server, None, margin), server);
    assert_eq!(effective_deadline(server, Some(90.0), margin), server);
}
