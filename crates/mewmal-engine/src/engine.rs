use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::sync::{Arc, PoisonError, RwLock};

use tokio::sync::watch;

use crate::error::EngineError;
use crate::id::{ModelRef, ProviderId, SessionId};
use crate::model::ModelSpec;
use crate::provider::LlmProvider;
use crate::session::{
    CreateSessionParams, Session, SessionHandle, SessionSnapshot, SessionSummary, is_cleanup_done,
    wait_for_cleanup,
};

pub const DEFAULT_REPLAY_CAPACITY: usize = 1_024;
pub const DEFAULT_SUBSCRIBER_CAPACITY: usize = 256;

pub(crate) struct EngineConfig {
    providers: HashMap<ProviderId, Arc<dyn LlmProvider>>,
    models: Vec<ModelSpec>,
    model_index: HashMap<ModelRef, usize>,
    replay_capacity: usize,
    subscriber_capacity: usize,
}

impl EngineConfig {
    pub(crate) fn models(&self) -> &[ModelSpec] {
        &self.models
    }

    pub(crate) fn model(&self, model_ref: &ModelRef) -> Option<&ModelSpec> {
        self.model_index
            .get(model_ref)
            .map(|&idx| &self.models[idx])
    }

    pub(crate) fn provider(&self, provider_id: &ProviderId) -> Option<Arc<dyn LlmProvider>> {
        self.providers.get(provider_id).cloned()
    }

    pub(crate) const fn replay_capacity(&self) -> usize {
        self.replay_capacity
    }

    pub(crate) const fn subscriber_capacity(&self) -> usize {
        self.subscriber_capacity
    }
}

pub struct EngineBuilder {
    providers: Vec<(ProviderId, Arc<dyn LlmProvider>)>,
    models: Vec<ModelSpec>,
    replay_capacity: usize,
    subscriber_capacity: usize,
}

impl EngineBuilder {
    pub fn new() -> Self {
        Self {
            providers: Vec::new(),
            models: Vec::new(),
            replay_capacity: DEFAULT_REPLAY_CAPACITY,
            subscriber_capacity: DEFAULT_SUBSCRIBER_CAPACITY,
        }
    }

    pub fn provider(mut self, provider_id: ProviderId, provider: Arc<dyn LlmProvider>) -> Self {
        self.providers.push((provider_id, provider));
        self
    }

    pub fn model(mut self, spec: ModelSpec) -> Self {
        self.models.push(spec);
        self
    }

    pub fn models(mut self, specs: impl IntoIterator<Item = ModelSpec>) -> Self {
        self.models.extend(specs);
        self
    }

    pub const fn replay_capacity(mut self, capacity: usize) -> Self {
        self.replay_capacity = capacity;
        self
    }

    pub const fn subscriber_capacity(mut self, capacity: usize) -> Self {
        self.subscriber_capacity = capacity;
        self
    }

    pub fn build(self) -> Result<Engine, EngineError> {
        if self.replay_capacity == 0 {
            return Err(EngineError::invalid_configuration(
                "replay_capacity must be greater than zero",
            )
            .with_detail("field", "replay_capacity"));
        }
        if self.subscriber_capacity == 0 {
            return Err(EngineError::invalid_configuration(
                "subscriber_capacity must be greater than zero",
            )
            .with_detail("field", "subscriber_capacity"));
        }
        if self.subscriber_capacity > tokio::sync::Semaphore::MAX_PERMITS {
            return Err(EngineError::invalid_configuration(
                "subscriber_capacity exceeds runtime channel limit",
            )
            .with_detail("field", "subscriber_capacity"));
        }
        if self.providers.is_empty() {
            return Err(EngineError::invalid_configuration(
                "at least one provider must be registered",
            )
            .with_detail("field", "providers"));
        }

        let mut provider_map = HashMap::with_capacity(self.providers.len());
        for (provider_id, provider) in self.providers {
            if provider_map.contains_key(&provider_id) {
                return Err(
                    EngineError::invalid_configuration("duplicate provider_id registered")
                        .with_detail("provider_id", provider_id.as_str()),
                );
            }
            provider_map.insert(provider_id, provider);
        }

        if self.models.is_empty() {
            return Err(EngineError::invalid_configuration(
                "at least one model must be registered",
            )
            .with_detail("field", "models"));
        }

        let mut model_index = HashMap::with_capacity(self.models.len());
        for (idx, spec) in self.models.iter().enumerate() {
            if !provider_map.contains_key(&spec.provider_id) {
                return Err(EngineError::invalid_configuration(
                    "model references an unregistered provider",
                )
                .with_detail("provider_id", spec.provider_id.as_str())
                .with_detail("model_id", spec.model_id.as_str()));
            }
            if spec.max_output_tokens == 0 {
                return Err(EngineError::invalid_configuration(
                    "model max_output_tokens must be greater than zero",
                )
                .with_detail("provider_id", spec.provider_id.as_str())
                .with_detail("model_id", spec.model_id.as_str())
                .with_detail("field", "max_output_tokens"));
            }
            let model_ref = spec.model_ref();
            if model_index.contains_key(&model_ref) {
                return Err(
                    EngineError::invalid_configuration("duplicate model_ref registered")
                        .with_detail("provider_id", spec.provider_id.as_str())
                        .with_detail("model_id", spec.model_id.as_str()),
                );
            }
            model_index.insert(model_ref, idx);
        }

        let config = Arc::new(EngineConfig {
            providers: provider_map,
            models: self.models,
            model_index,
            replay_capacity: self.replay_capacity,
            subscriber_capacity: self.subscriber_capacity,
        });

        Ok(Engine {
            config,
            sessions: RwLock::new(SessionRegistry::default()),
        })
    }
}

impl Default for EngineBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for EngineBuilder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EngineBuilder")
            .field("provider_count", &self.providers.len())
            .field("model_count", &self.models.len())
            .field("replay_capacity", &self.replay_capacity)
            .field("subscriber_capacity", &self.subscriber_capacity)
            .finish()
    }
}

#[derive(Default)]
struct SessionRegistry {
    active: BTreeMap<SessionId, Arc<Session>>,
    closing: HashMap<SessionId, watch::Receiver<bool>>,
}

impl SessionRegistry {
    fn prune_finished_closing(&mut self) {
        self.closing.retain(|_, rx| !is_cleanup_done(rx));
    }
}

pub struct Engine {
    config: Arc<EngineConfig>,
    sessions: RwLock<SessionRegistry>,
}

impl Engine {
    pub fn builder() -> EngineBuilder {
        EngineBuilder::new()
    }

    pub fn list_models(&self) -> &[ModelSpec] {
        self.config.models()
    }

    pub fn create_session(
        &self,
        params: CreateSessionParams,
    ) -> Result<(SessionHandle, SessionSnapshot), EngineError> {
        if self.config.model(&params.model).is_none() {
            return Err(EngineError::invalid_input("unknown model")
                .with_detail("provider_id", params.model.provider_id.as_str())
                .with_detail("model_id", params.model.model_id.as_str()));
        }

        let session = Arc::new(Session::new(
            Arc::clone(&self.config),
            params.model,
            params.system_prompt,
        ));
        let snapshot = session.snapshot();
        let handle = SessionHandle::new(Arc::clone(&session));

        let mut registry = self
            .sessions
            .write()
            .unwrap_or_else(PoisonError::into_inner);
        registry.prune_finished_closing();
        registry.active.insert(session.id(), session);

        Ok((handle, snapshot))
    }

    pub fn list_sessions(&self) -> Vec<SessionSummary> {
        let registry = self.sessions.read().unwrap_or_else(PoisonError::into_inner);
        registry
            .active
            .values()
            .map(|session| session.summary())
            .collect()
    }

    pub fn session(&self, session_id: SessionId) -> Result<SessionHandle, EngineError> {
        let registry = self.sessions.read().unwrap_or_else(PoisonError::into_inner);
        let session = registry.active.get(&session_id).ok_or_else(|| {
            EngineError::not_found("session not found")
                .with_detail("session_id", session_id.to_string())
        })?;
        Ok(SessionHandle::new(Arc::clone(session)))
    }

    pub async fn close_session(&self, session_id: SessionId) -> Result<(), EngineError> {
        let (done, signals) = {
            let mut registry = self
                .sessions
                .write()
                .unwrap_or_else(PoisonError::into_inner);
            registry.prune_finished_closing();

            if let Some(session) = registry.active.get(&session_id) {
                let (done, signals) = session.begin_close();
                registry.active.remove(&session_id);
                if let Some(rx) = &done
                    && !is_cleanup_done(rx)
                {
                    registry.closing.insert(session_id, rx.clone());
                }
                (done, signals)
            } else if let Some(rx) = registry.closing.get(&session_id).cloned() {
                (Some(rx), Default::default())
            } else {
                return Err(EngineError::not_found("session not found")
                    .with_detail("session_id", session_id.to_string()));
            }
        };

        signals.send();
        if let Some(rx) = done {
            wait_for_cleanup(rx).await;
            self.sessions
                .write()
                .unwrap_or_else(PoisonError::into_inner)
                .closing
                .remove(&session_id);
        }

        Ok(())
    }
}

impl fmt::Debug for Engine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let session_count = self
            .sessions
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .active
            .len();
        f.debug_struct("Engine")
            .field("model_count", &self.config.models().len())
            .field("session_count", &session_count)
            .finish()
    }
}
