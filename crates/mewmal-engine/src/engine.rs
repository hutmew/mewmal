use std::collections::{HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, Weak};

use async_trait::async_trait;
use mewmal_core::{
    ApiFormat, AuthFlowStart, BoxEventStream, ConnectionId, CreateSessionRequest, EngineError,
    ErrorCode, ProviderId, Record, Result, SessionConfig, SessionHeader, SessionId,
    ports::{
        ApiAdapter, ApprovalPolicy, CompactionStrategy, CredentialStore, Engine,
        ExecutionEnvironment, InstructionEntry, InstructionProvider, InstructionScope,
        ModelCatalogSource, OAuthMethod, OAuthProvider, SessionFilter, SessionHandle,
        SessionObserver, SessionStore, SessionSummary, ToolProvider,
    },
    record::RECORD_FORMAT_VERSION,
};

use crate::auth::AuthManager;
use crate::config::{
    Clock, ConnectionProfile, EngineConfig, ManualApprovalPolicy, NoopExecutionEnvironment,
    SystemClock,
};
use crate::history;
use crate::locks::ResourceLockTable;
use crate::projection;
use crate::session::{EngineDeps, SessionRuntime};

pub struct EngineBuilder {
    store: Arc<dyn SessionStore>,
    config: EngineConfig,
    connections: HashMap<ConnectionId, ConnectionProfile>,
    adapters: HashMap<ApiFormat, Arc<dyn ApiAdapter>>,
    tool_providers: Vec<Arc<dyn ToolProvider>>,
    approval_policy: Option<Arc<dyn ApprovalPolicy>>,
    execution_env: Option<Arc<dyn ExecutionEnvironment>>,
    catalog: Option<Arc<dyn ModelCatalogSource>>,
    instruction_provider: Option<Arc<dyn InstructionProvider>>,
    compaction_strategy: Option<Arc<dyn CompactionStrategy>>,
    observers: Vec<Arc<dyn SessionObserver>>,
    oauth_providers: HashMap<ProviderId, Arc<dyn OAuthProvider>>,
    credential_store: Option<Arc<dyn CredentialStore>>,
    clock: Option<Arc<dyn Clock>>,
}

impl EngineBuilder {
    pub fn new(store: Arc<dyn SessionStore>) -> Self {
        Self {
            store,
            config: EngineConfig::default(),
            connections: HashMap::new(),
            adapters: HashMap::new(),
            tool_providers: Vec::new(),
            approval_policy: None,
            execution_env: None,
            catalog: None,
            instruction_provider: None,
            compaction_strategy: None,
            observers: Vec::new(),
            oauth_providers: HashMap::new(),
            credential_store: None,
            clock: None,
        }
    }

    pub fn with_config(mut self, config: EngineConfig) -> Self {
        self.config = config;
        self
    }

    pub fn with_connection(mut self, profile: ConnectionProfile) -> Self {
        self.connections.insert(profile.id.clone(), profile);
        self
    }

    pub fn with_api_adapter(mut self, adapter: Arc<dyn ApiAdapter>) -> Self {
        self.adapters.insert(adapter.format(), adapter);
        self
    }

    pub fn with_tool_provider(mut self, provider: Arc<dyn ToolProvider>) -> Self {
        self.tool_providers.push(provider);
        self
    }

    pub fn with_approval_policy(mut self, policy: Arc<dyn ApprovalPolicy>) -> Self {
        self.approval_policy = Some(policy);
        self
    }

    pub fn with_execution_environment(mut self, env: Arc<dyn ExecutionEnvironment>) -> Self {
        self.execution_env = Some(env);
        self
    }

    pub fn with_catalog(mut self, catalog: Arc<dyn ModelCatalogSource>) -> Self {
        self.catalog = Some(catalog);
        self
    }

    pub fn with_instruction_provider(mut self, provider: Arc<dyn InstructionProvider>) -> Self {
        self.instruction_provider = Some(provider);
        self
    }

    pub fn with_compaction_strategy(mut self, strategy: Arc<dyn CompactionStrategy>) -> Self {
        self.compaction_strategy = Some(strategy);
        self
    }

    pub fn with_observer(mut self, observer: Arc<dyn SessionObserver>) -> Self {
        self.observers.push(observer);
        self
    }

    pub fn with_oauth_provider(mut self, provider: Arc<dyn OAuthProvider>) -> Self {
        self.oauth_providers.insert(provider.id().clone(), provider);
        self
    }

    pub fn with_credential_store(mut self, store: Arc<dyn CredentialStore>) -> Self {
        self.credential_store = Some(store);
        self
    }

    pub fn with_clock(mut self, clock: Arc<dyn Clock>) -> Self {
        self.clock = Some(clock);
        self
    }

    pub fn build(self) -> Result<DefaultEngine> {
        self.config.validate()?;
        let clock = self.clock.unwrap_or_else(|| Arc::new(SystemClock));
        let auth = AuthManager::new(
            self.oauth_providers,
            self.credential_store,
            &self.connections,
            Arc::clone(&clock),
            self.config.event_buffer_capacity,
            self.observers.clone(),
        )?;
        let deps = Arc::new(EngineDeps {
            config: self.config,
            connections: self.connections,
            adapters: self.adapters,
            tool_providers: self.tool_providers,
            approval_policy: self
                .approval_policy
                .unwrap_or_else(|| Arc::new(ManualApprovalPolicy)),
            execution_env: self
                .execution_env
                .unwrap_or_else(|| Arc::new(NoopExecutionEnvironment)),
            catalog: self.catalog,
            instruction_provider: self.instruction_provider,
            compaction_strategy: self.compaction_strategy,
            observers: self.observers,
            clock,
            locks: Arc::new(ResourceLockTable::default()),
        });

        Ok(DefaultEngine {
            store: self.store,
            deps,
            auth,
            sessions: Arc::new(Mutex::new(SessionTable::default())),
            incomplete_cleanups: Arc::new(Mutex::new(HashSet::new())),
            session_ops: SessionOpLocks::default(),
        })
    }
}

#[derive(Default)]
struct SessionOpLocks {
    entries: Mutex<HashMap<SessionId, Weak<tokio::sync::Mutex<()>>>>,
}

impl SessionOpLocks {
    async fn lock(&self, session_id: SessionId) -> tokio::sync::OwnedMutexGuard<()> {
        let mutex = {
            let mut entries = self.entries.lock().unwrap_or_else(|err| err.into_inner());
            entries.retain(|_, weak| weak.strong_count() > 0);
            if let Some(existing) = entries.get(&session_id).and_then(Weak::upgrade) {
                existing
            } else {
                let created = Arc::new(tokio::sync::Mutex::new(()));
                entries.insert(session_id, Arc::downgrade(&created));
                created
            }
        };
        mutex.lock_owned().await
    }
}

const MAX_UNDELIVERED_CLOSE_RESULTS: usize = 256;

#[derive(Default)]
struct SessionTable {
    active: HashMap<SessionId, Arc<SessionRuntime>>,
    undelivered_close_results: VecDeque<(SessionId, u64, Result<()>)>,
}

impl SessionTable {
    fn insert_active(&mut self, session_id: SessionId, runtime: Arc<SessionRuntime>) {
        self.clear_undelivered_close(session_id);
        self.active.insert(session_id, runtime);
    }

    fn finish_close(&mut self, session_id: SessionId, instance_id: u64, result: Result<()>) {
        if self
            .active
            .get(&session_id)
            .is_some_and(|active| active.instance_id() == instance_id)
        {
            self.active.remove(&session_id);
            self.undelivered_close_results
                .retain(|(id, _, _)| *id != session_id);
            self.undelivered_close_results
                .push_back((session_id, instance_id, result));
            while self.undelivered_close_results.len() > MAX_UNDELIVERED_CLOSE_RESULTS {
                self.undelivered_close_results.pop_front();
            }
        }
    }

    fn clear_undelivered_close(&mut self, session_id: SessionId) {
        self.undelivered_close_results
            .retain(|(id, _, _)| *id != session_id);
    }

    fn clear_undelivered_close_for_instance(&mut self, session_id: SessionId, instance_id: u64) {
        self.undelivered_close_results
            .retain(|(id, inst, _)| !(*id == session_id && *inst == instance_id));
    }

    fn take_undelivered_close(
        &mut self,
        session_id: SessionId,
        observer_ctx: Option<(SessionId, u64)>,
    ) -> Option<Result<()>> {
        let index = self
            .undelivered_close_results
            .iter()
            .position(|(id, inst, _)| {
                if *id != session_id {
                    return false;
                }
                !matches!(
                    observer_ctx,
                    Some((ctx_session_id, ctx_instance_id))
                        if ctx_session_id == session_id && *inst != ctx_instance_id
                )
            })?;
        self.undelivered_close_results
            .remove(index)
            .map(|(_, _, result)| result)
    }
}

pub struct DefaultEngine {
    store: Arc<dyn SessionStore>,
    deps: Arc<EngineDeps>,
    auth: AuthManager,
    sessions: Arc<Mutex<SessionTable>>,
    incomplete_cleanups: Arc<Mutex<HashSet<SessionId>>>,
    session_ops: SessionOpLocks,
}

async fn cleanup_incomplete_session(
    store: &Arc<dyn SessionStore>,
    incomplete_cleanups: &Mutex<HashSet<SessionId>>,
    session_id: SessionId,
) -> Option<EngineError> {
    match store.delete(session_id).await {
        Ok(_) => None,
        Err(err) => {
            let mut incomplete = incomplete_cleanups
                .lock()
                .unwrap_or_else(|err| err.into_inner());
            incomplete.insert(session_id);
            Some(err)
        }
    }
}

impl DefaultEngine {
    pub fn config(&self) -> &EngineConfig {
        &self.deps.config
    }

    pub fn compaction_strategy(&self) -> Option<&Arc<dyn CompactionStrategy>> {
        self.deps.compaction_strategy.as_ref()
    }

    pub fn credential_store(&self) -> Option<&Arc<dyn CredentialStore>> {
        self.auth.credential_store()
    }

    pub fn oauth_provider(&self, provider_id: &ProviderId) -> Option<&Arc<dyn OAuthProvider>> {
        self.auth.oauth_provider(provider_id)
    }

    async fn reject_incomplete_session(&self, session_id: SessionId) -> Result<()> {
        let is_incomplete = self
            .incomplete_cleanups
            .lock()
            .unwrap_or_else(|err| err.into_inner())
            .contains(&session_id);
        if !is_incomplete {
            return Ok(());
        }
        match self.store.delete(session_id).await {
            Ok(_) => {
                self.incomplete_cleanups
                    .lock()
                    .unwrap_or_else(|err| err.into_inner())
                    .remove(&session_id);
                Err(
                    EngineError::new(ErrorCode::NotFound, "session creation did not complete")
                        .with_detail("session_id", session_id.to_string()),
                )
            }
            Err(cleanup_err) => Err(EngineError::new(
                ErrorCode::StorageFailure,
                "incomplete session cleanup failed",
            )
            .with_detail("session_id", session_id.to_string())
            .with_detail("cleanup_error", cleanup_err.to_string())),
        }
    }

    async fn initialize_session<F>(
        &self,
        header: SessionHeader,
        config: SessionConfig,
        instructions: Vec<InstructionEntry>,
        build_records: F,
        sync_metadata: bool,
    ) -> Result<Arc<dyn SessionHandle>>
    where
        F: FnOnce(usize) -> Vec<Record> + Send + 'static,
    {
        let op_guard = self.session_ops.lock(header.id).await;
        let store = Arc::clone(&self.store);
        let deps = Arc::clone(&self.deps);
        let sessions = Arc::clone(&self.sessions);
        let incomplete_cleanups = Arc::clone(&self.incomplete_cleanups);
        let (tx, rx) = tokio::sync::oneshot::channel();

        tokio::spawn(async move {
            let mut writer = match store.create(header.clone()).await {
                Ok(writer) => writer,
                Err(err) => {
                    let _ = tx.send(Err(err));
                    return;
                }
            };
            if tx.is_closed() {
                drop(writer);
                cleanup_incomplete_session(&store, &incomplete_cleanups, header.id).await;
                return;
            }

            let initial_records = build_records(writer.records().len());
            let init_result: Result<()> = async {
                for record in initial_records {
                    writer.append(record).await?;
                }
                if sync_metadata {
                    let mut metadata = writer.metadata().clone();
                    metadata.message_count = projection::count_messages(writer.records());
                    metadata.updated_at_ms = metadata.updated_at_ms.max(header.created_at_ms);
                    writer.update_metadata(metadata).await?;
                }
                Ok(())
            }
            .await;

            match init_result {
                Ok(()) if !tx.is_closed() => {}
                Ok(()) => {
                    drop(writer);
                    cleanup_incomplete_session(&store, &incomplete_cleanups, header.id).await;
                    return;
                }
                Err(mut err) => {
                    drop(writer);
                    if let Some(cleanup_err) =
                        cleanup_incomplete_session(&store, &incomplete_cleanups, header.id).await
                    {
                        err = err.with_detail("cleanup_error", cleanup_err.to_string());
                    }
                    let _ = tx.send(Err(err));
                    return;
                }
            }

            let runtime = Arc::new(SessionRuntime::from_writer(
                writer,
                config,
                instructions,
                deps,
            ));
            let handle = Arc::clone(&runtime) as Arc<dyn SessionHandle>;
            let mut active = sessions.lock().unwrap_or_else(|err| err.into_inner());
            if tx.send(Ok(handle)).is_ok() {
                active.insert_active(header.id, runtime);
                return;
            }
            drop(active);
            let (_, observer_task) = runtime.close_state_and_writer(|_| {}).await;
            drop(runtime);
            cleanup_incomplete_session(&store, &incomplete_cleanups, header.id).await;
            drop(op_guard);
            SessionRuntime::finish_close_observers(observer_task).await;
        });

        rx.await.unwrap_or_else(|_| {
            Err(EngineError::new(
                ErrorCode::Internal,
                "session creation task terminated unexpectedly",
            ))
        })
    }
}

fn collect_instruction_directories(entries: &[InstructionEntry]) -> Vec<PathBuf> {
    let mut seen = HashSet::new();
    let mut directories = Vec::new();
    for entry in entries {
        if let InstructionScope::Directory { directory } = &entry.scope
            && seen.insert(directory.clone())
        {
            directories.push(directory.clone());
        }
    }
    directories
}

#[async_trait]
impl Engine for DefaultEngine {
    async fn create_session(
        &self,
        request: CreateSessionRequest,
    ) -> Result<Arc<dyn SessionHandle>> {
        let instructions = if let Some(provider) = &self.deps.instruction_provider {
            provider.load_initial(&request.cwd).await?
        } else {
            Vec::new()
        };
        let directories = collect_instruction_directories(&instructions);

        let now = self.deps.clock.now_ms();
        let header = SessionHeader {
            id: SessionId::new(),
            cwd: request.cwd,
            parent_session_id: None,
            created_at_ms: now,
            version: RECORD_FORMAT_VERSION,
        };
        let mut config = request.config;
        if config.selection.is_none() {
            config.selection = self.deps.config.default_selection.clone();
        }
        let initial_records =
            history::build_initial_session_records(&config, false, directories, now);

        self.initialize_session(
            header,
            config,
            instructions,
            move |_| initial_records,
            false,
        )
        .await
    }

    async fn resume_session(&self, session_id: SessionId) -> Result<Arc<dyn SessionHandle>> {
        let _op_guard = self.session_ops.lock(session_id).await;
        let existing = {
            let sessions = self.sessions.lock().unwrap_or_else(|err| err.into_inner());
            sessions.active.get(&session_id).cloned()
        };
        if let Some(existing) = existing {
            if let Some(mut rx) = existing.close_completion() {
                let _ = rx.wait_for(Option::is_some).await;
            } else {
                return Ok(existing as Arc<dyn SessionHandle>);
            }
        }
        self.reject_incomplete_session(session_id).await?;

        let mut writer = self.store.open(session_id).await?;
        let selection = match projection::last_selection(writer.records()) {
            Some(persisted) => persisted,
            None => self.deps.config.default_selection.clone(),
        };
        let (system_prompt, read_only) = projection::last_session_config(writer.records());
        let config = SessionConfig {
            system_prompt,
            selection,
            read_only,
        };
        let instructions = if let Some(provider) = &self.deps.instruction_provider {
            provider.load_initial(&writer.header().cwd).await?
        } else {
            Vec::new()
        };
        let reconciled = crate::session::reconcile_metadata(
            writer.header(),
            writer.metadata(),
            writer.records(),
        );
        let metadata_warning = if reconciled != *writer.metadata() {
            writer.update_metadata(reconciled).await.err()
        } else {
            None
        };

        let runtime = Arc::new(SessionRuntime::from_writer(
            writer,
            config,
            instructions,
            Arc::clone(&self.deps),
        ));
        {
            let mut sessions = self.sessions.lock().unwrap_or_else(|err| err.into_inner());
            sessions.insert_active(session_id, Arc::clone(&runtime));
        }
        if let Some(warning) = metadata_warning {
            runtime.emit_warning(warning);
        }
        Ok(runtime)
    }

    async fn get_session(&self, session_id: SessionId) -> Result<Arc<dyn SessionHandle>> {
        let runtime = {
            let sessions = self.sessions.lock().unwrap_or_else(|err| err.into_inner());
            sessions.active.get(&session_id).cloned()
        };
        runtime
            .filter(|runtime| runtime.close_completion().is_none())
            .map(|runtime| runtime as Arc<dyn SessionHandle>)
            .ok_or_else(|| {
                EngineError::new(ErrorCode::NotFound, "session is not active")
                    .with_detail("session_id", session_id.to_string())
            })
    }

    async fn fork_session(
        &self,
        source_session_id: SessionId,
        cwd: Option<PathBuf>,
        config: SessionConfig,
    ) -> Result<Arc<dyn SessionHandle>> {
        let (source_header, source_config, source_records) = {
            let _source_guard = self.session_ops.lock(source_session_id).await;
            let active = {
                let sessions = self.sessions.lock().unwrap_or_else(|err| err.into_inner());
                sessions.active.get(&source_session_id).cloned()
            };
            if let Some(runtime) = active {
                runtime.fork_source_snapshot()
            } else {
                self.reject_incomplete_session(source_session_id).await?;
                let writer = self.store.open(source_session_id).await?;
                let header = writer.header().clone();
                let records = writer.records().to_vec();
                let selection = match projection::last_selection(&records) {
                    Some(persisted) => persisted,
                    None => self.deps.config.default_selection.clone(),
                };
                let (system_prompt, read_only) = projection::last_session_config(&records);
                drop(writer);
                (
                    header,
                    SessionConfig {
                        system_prompt,
                        selection,
                        read_only,
                    },
                    records,
                )
            }
        };

        let child_cwd = cwd.unwrap_or(source_header.cwd);
        let instructions = if let Some(provider) = &self.deps.instruction_provider {
            provider.load_initial(&child_cwd).await?
        } else {
            Vec::new()
        };
        let directories = collect_instruction_directories(&instructions);

        let now = self.deps.clock.now_ms();
        let child_header = SessionHeader {
            id: SessionId::new(),
            cwd: child_cwd,
            parent_session_id: Some(source_session_id),
            created_at_ms: now,
            version: RECORD_FORMAT_VERSION,
        };
        let resolved_fork = history::resolve_fork_config(
            &source_config,
            &source_records,
            config,
            self.deps.config.default_selection.as_ref(),
        );
        let child_config = resolved_fork.config;
        let selection_cleared = resolved_fork.selection_cleared;
        let child_config_for_records = child_config.clone();
        self.initialize_session(
            child_header,
            child_config,
            instructions,
            move |initial_store_len| {
                history::build_forked_records(
                    &source_records,
                    &child_config_for_records,
                    selection_cleared,
                    directories,
                    initial_store_len,
                    now,
                )
            },
            true,
        )
        .await
    }

    async fn list_sessions(&self, filter: SessionFilter) -> Result<Vec<SessionSummary>> {
        let has_incomplete = !self
            .incomplete_cleanups
            .lock()
            .unwrap_or_else(|err| err.into_inner())
            .is_empty();
        if !has_incomplete {
            return self.store.list(filter).await;
        }
        let requested_limit = filter.limit;
        let mut store_filter = filter;
        store_filter.limit = None;
        let mut summaries = self.store.list(store_filter).await?;
        let incomplete = self
            .incomplete_cleanups
            .lock()
            .unwrap_or_else(|err| err.into_inner());
        if !incomplete.is_empty() {
            summaries.retain(|summary| !incomplete.contains(&summary.id));
        }
        if let Some(limit) = requested_limit {
            summaries.truncate(limit);
        }
        Ok(summaries)
    }

    async fn close_session(&self, session_id: SessionId) -> Result<()> {
        let observer_ctx = crate::events::current_observer_context();
        let (instance_id, flush_result, observer_task) = {
            let _op_guard = self.session_ops.lock(session_id).await;
            let runtime = {
                let mut sessions = self.sessions.lock().unwrap_or_else(|err| err.into_inner());
                match sessions.active.get(&session_id) {
                    Some(active) => {
                        let stale_observer = matches!(
                            observer_ctx,
                            Some((ctx_session_id, ctx_instance_id))
                                if ctx_session_id == session_id
                                    && active.instance_id() != ctx_instance_id
                        );
                        if stale_observer {
                            None
                        } else {
                            Some(Arc::clone(active))
                        }
                    }
                    None => {
                        if let Some(undelivered) =
                            sessions.take_undelivered_close(session_id, observer_ctx)
                        {
                            return undelivered;
                        }
                        None
                    }
                }
            }
            .ok_or_else(|| {
                EngineError::new(ErrorCode::NotFound, "session is not active")
                    .with_detail("session_id", session_id.to_string())
            })?;
            let instance_id = runtime.instance_id();
            let sessions = Arc::clone(&self.sessions);
            let (result, observer_task) = runtime
                .close_state_and_writer(move |close_result| {
                    let mut sessions = sessions.lock().unwrap_or_else(|err| err.into_inner());
                    sessions.finish_close(session_id, instance_id, close_result.clone());
                })
                .await;
            (instance_id, result, observer_task)
        };
        SessionRuntime::finish_close_observers(observer_task).await;
        self.sessions
            .lock()
            .unwrap_or_else(|err| err.into_inner())
            .clear_undelivered_close_for_instance(session_id, instance_id);
        flush_result
    }

    async fn subscribe(&self, after_seq: Option<u64>) -> Result<BoxEventStream> {
        self.auth.subscribe(after_seq)
    }

    async fn start_auth_flow(
        &self,
        provider_id: &ProviderId,
        method: Option<OAuthMethod>,
    ) -> Result<AuthFlowStart> {
        self.auth.start_auth_flow(provider_id, method).await
    }

    async fn cancel_auth_flow(&self, provider_id: &ProviderId) -> Result<()> {
        self.auth.cancel_auth_flow(provider_id).await
    }

    async fn logout(&self, provider_id: &ProviderId) -> Result<()> {
        self.auth.logout(provider_id).await
    }
}
