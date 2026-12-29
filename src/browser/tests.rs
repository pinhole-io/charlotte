use super::*;

#[tokio::test]
async fn from_config_uses_default_cdp_endpoint_for_obscura_backend() {
    let kind =
        crate::config::browser_backend_kind_from_value(Some("obscura")).expect("obscura backend");
    assert_eq!(kind, BrowserBackendKind::ObscuraCdp);
    let endpoint = crate::config::cdp_endpoint_from_value(None).expect("default CDP endpoint");
    // This should no longer fail due to missing endpoint config.
    match BrowserHandle::connect_over_cdp(BrowserConfig::default(), &endpoint).await {
        Ok(handle) => {
            let backend = handle.backend_id().await.expect("backend id");
            assert_eq!(backend, "obscura-cdp");
            handle.close().await.expect("close browser");
        }
        Err(err) => {
            assert!(
                !err.to_string()
                    .contains("CHARLOTTE_CDP_ENDPOINT must be set"),
                "missing-endpoint error should not happen anymore: {err}"
            );
        }
    }
}

#[test]
fn browser_config_defaults_to_isolated_context_and_supports_builder() {
    let default_cfg = BrowserConfig::default();
    assert!(!default_cfg.use_default_context);

    let persistent_cfg = BrowserConfig::default().with_default_context(true);
    assert!(persistent_cfg.use_default_context);
}
