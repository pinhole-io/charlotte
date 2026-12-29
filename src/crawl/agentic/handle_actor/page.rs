use super::constants::GET_LINKS_JS;
use super::*;

impl HandlePageActor {
    /// Wrap an existing handle. Does not launch or close the browser.
    #[must_use]
    pub fn new(handle: Arc<BrowserHandle>) -> Self {
        Self { handle }
    }

    pub(super) async fn observe_now(&self) -> Result<ObservePage, CharlotteError> {
        let raw = self.handle.evaluate_js(OBSERVE_JS, None).await?;
        observe_page_from_eval(&raw)
    }

    pub(super) async fn settle_observe(&self) -> Result<ObservePage, CharlotteError> {
        tokio::time::sleep(SETTLE).await;
        match self.observe_now().await {
            Ok(page) => Ok(page),
            Err(err) if is_destroyed_context(&err) => {
                tokio::time::sleep(SETTLE).await;
                self.observe_now().await
            }
            Err(err) => Err(err),
        }
    }

    /// Bring a target into view the way a person would before operating it.
    /// Best effort: a control outside the viewport still clicks without this.
    pub(super) async fn reveal(&self, target_id: &str) {
        if let Ok(sel) = tid_selector(target_id) {
            let _ = self.handle.scroll_into_view(&sel).await;
        }
    }

    pub(super) async fn click_tid(&self, target_id: &str) -> Result<ObservePage, CharlotteError> {
        let id = target_id.trim();
        if id.is_empty() || !id.bytes().all(|b| b.is_ascii_alphanumeric()) {
            return Err(CharlotteError::msg(format!("invalid target id: {id}")));
        }
        self.reveal(id).await;
        let raw = self
            .handle
            .evaluate_js(CLICK_TID_JS, Some(serde_json::json!(id)))
            .await?;
        let inner = raw.get("value").cloned().unwrap_or(raw);
        let value = match inner {
            Value::String(s) => serde_json::from_str(&s).unwrap_or(Value::Null),
            other => other,
        };
        if value.get("ok").and_then(|v| v.as_bool()) != Some(true) {
            return Err(CharlotteError::msg(format!(
                "no element with data-charlotte-tid={id}"
            )));
        }
        self.settle_observe().await
    }
}

#[async_trait]
impl PageActor for HandlePageActor {
    fn supports_secret_input(&self) -> bool {
        true
    }

    async fn start(&mut self) -> Result<(), CharlotteError> {
        Ok(())
    }

    async fn navigate(&mut self, url: &str) -> Result<ObservePage, CharlotteError> {
        self.handle.navigate(url).await?;
        self.settle_observe().await
    }

    async fn observe(&mut self) -> Result<ObservePage, CharlotteError> {
        self.observe_now().await
    }

    async fn click(&mut self, target_id: &str) -> Result<ObservePage, CharlotteError> {
        self.click_tid(target_id).await
    }

    async fn type_text(
        &mut self,
        target_id: &str,
        text: &str,
    ) -> Result<ObservePage, CharlotteError> {
        let sel = tid_selector(target_id)?;
        self.reveal(target_id).await;
        self.handle.type_text(&sel, text, None).await?;
        self.settle_observe().await
    }

    async fn type_secret(
        &mut self,
        target_id: &str,
        text: &str,
        allowed_origins: &[String],
    ) -> Result<ObservePage, CharlotteError> {
        // Keep the origin check, target check, and value assignment in one JS task.
        let selector = tid_selector(target_id)?;
        self.handle
            .type_secret(&selector, text, allowed_origins)
            .await?;
        self.settle_observe().await
    }

    async fn press(&mut self, key: &str) -> Result<ObservePage, CharlotteError> {
        self.handle.press_key(key).await?;
        self.settle_observe().await
    }

    async fn wait(&mut self, ms: u64) -> Result<ObservePage, CharlotteError> {
        let capped = ms.min(5_000);
        tokio::time::sleep(Duration::from_millis(capped)).await;
        self.observe_now().await
    }

    async fn scroll(&mut self, delta: i32) -> Result<ObservePage, CharlotteError> {
        self.handle.scroll_by(0, delta).await?;
        self.settle_observe().await
    }

    async fn follow(
        &mut self,
        target_id: &str,
        href: Option<&str>,
    ) -> Result<ObservePage, CharlotteError> {
        match href.map(str::trim).filter(|url| !url.is_empty()) {
            Some(url) => self.navigate(url).await,
            None => self.click_tid(target_id).await,
        }
    }

    async fn get_links(&mut self) -> Result<ObservePage, CharlotteError> {
        let raw = self.handle.evaluate_js(GET_LINKS_JS, None).await?;
        observe_page_from_eval(&raw)
    }

    async fn stop(&mut self) -> Result<(), CharlotteError> {
        Ok(())
    }
}

pub(super) fn is_destroyed_context(err: &CharlotteError) -> bool {
    let text = err.to_string().to_ascii_lowercase();
    text.contains("execution context was destroyed")
        || text.contains("most likely because of a navigation")
}

/// CSS selector for a `data-charlotte-tid` id (`t1`, `t2`, …).
pub(crate) fn tid_selector(id: &str) -> Result<String, CharlotteError> {
    let id = id.trim();
    if id.is_empty() || !id.bytes().all(|b| b.is_ascii_alphanumeric()) {
        return Err(CharlotteError::msg(format!("invalid target id: {id}")));
    }
    Ok(format!(r#"[data-charlotte-tid="{id}"]"#))
}

/// Parse `evaluate_js` output (`{ok, value}`) or a bare observe object.
pub(crate) fn observe_page_from_eval(raw: &Value) -> Result<ObservePage, CharlotteError> {
    let inner = raw.get("value").cloned().unwrap_or_else(|| raw.clone());
    let page_val = match inner {
        Value::String(s) => serde_json::from_str(&s)
            .map_err(|e| CharlotteError::msg(format!("observe JSON string: {e}")))?,
        other => other,
    };
    if page_val.as_object().is_none() {
        return Err(CharlotteError::msg("observe returned a non-object"));
    }
    serde_json::from_value(page_val)
        .map_err(|e| CharlotteError::msg(format!("observe page shape: {e}")))
}
