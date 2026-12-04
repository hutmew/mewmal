use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use mewmal_core::{
    ApiFormat, ApprovalAudit, AssistantResponse, BoxEventStream, CompactionBoundary, CompactionId,
    CompactionRecord, ConnectionId, EngineError, EngineEvent, ErrorCode, ExecutionId,
    ImageInputSupport, InteractionId, InteractionKind, InteractionResponse, ModelCost, ModelId,
    ModelSelection, ProcessSnapshot, ProviderId, Record, ResponseStatus, Result, RewindTarget,
    SelectionChange, SelectionPatch, SessionConfig, SessionConfigChange, SessionHeader, SessionId,
    SessionMetadata, SessionSnapshot, ShellCommandRequest, ToolExecution, TurnFinishReason, TurnId,
    TurnInput, UserMessage,
    ports::{
        ApiAdapter, ApprovalPolicy, CompactionInput, CompactionPlan, CompactionResult,
        CompactionStrategy, ExecutionEnvironment, GenerationSink, GenerationStreamEvent,
        InstructionEntry, InstructionProvider, ModelCatalogSource, ModelQuery, PreparedRequest,
        RequestPurpose, ResolvedModel, SessionHandle, SessionObserver, SessionWriter, ToolContext,
        ToolProvider,
    },
};
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

use crate::config::{Clock, ConnectionProfile, EngineConfig};
use crate::events::{EventHub, next_runtime_instance_id};
use crate::history;
use crate::interaction::{InteractionBroker, await_interaction_response};
use crate::locks::ResourceLockTable;
use crate::projection;
use crate::race_cancel;
use crate::tools::{
    BatchOutcome, CollectedTools, ToolBatchContext, ToolRuntimeBridge, collect_tool_definitions,
    collect_tool_instructions, execute_tool_batch,
};

const REWIND_COST_LOOKUP_TIMEOUT: Duration = Duration::from_secs(5);

pub(crate) struct EngineDeps {
    pub config: EngineConfig,
    pub connections: HashMap<ConnectionId, ConnectionProfile>,
    pub adapters: HashMap<ApiFormat, Arc<dyn ApiAdapter>>,
    pub tool_providers: Vec<Arc<dyn ToolProvider>>,
    pub approval_policy: Arc<dyn ApprovalPolicy>,
    pub execution_env: Arc<dyn ExecutionEnvironment>,
    pub catalog: Option<Arc<dyn ModelCatalogSource>>,
    pub instruction_provider: Option<Arc<dyn InstructionProvider>>,
    pub compaction_strategy: Option<Arc<dyn CompactionStrategy>>,
    pub observers: Vec<Arc<dyn SessionObserver>>,
    pub clock: Arc<dyn Clock>,
    pub locks: Arc<ResourceLockTable>,
}

struct ActiveTurn {
    turn_id: TurnId,
    generation: u64,
    cancel: CancellationToken,
    steer_queue: VecDeque<TurnInput>,
    task: Option<JoinHandle<()>>,
}

enum SessionMutation {
    Configuring,
    Rewinding,
    Compacting { cancel: CancellationToken },
}

impl SessionMutation {
    fn conflict_message(&self) -> &'static str {
        match self {
            Self::Configuring => "session configuration is in progress",
            Self::Rewinding => "session rewind is in progress",
            Self::Compacting { .. } => "session compaction is in progress",
        }
    }
}

enum TurnLifecycle {
    Idle,
    Mutating(SessionMutation),
    Running(ActiveTurn),
    Closed,
}

struct BackgroundCompaction {
    generation: u64,
    boundary: CompactionBoundary,
    snapshot_len: usize,
    selection: ModelSelection,
    api_format: ApiFormat,
    cancel: CancellationToken,
    task: Option<JoinHandle<Result<CompactionResult>>>,
}

impl BackgroundCompaction {
    fn task_mut(&mut self) -> Option<&mut JoinHandle<Result<CompactionResult>>> {
        self.task.as_mut()
    }

    fn clear_task(&mut self) {
        self.task = None;
    }

    fn is_finished(&self) -> bool {
        self.task.as_ref().is_some_and(JoinHandle::is_finished)
    }
}

impl Drop for BackgroundCompaction {
    fn drop(&mut self) {
        self.cancel.cancel();
        if let Some(handle) = self.task.take() {
            handle.abort();
        }
    }
}

struct MutationGuard {
    inner: Arc<SessionInner>,
    cancel: Option<CancellationToken>,
    cancel_compaction_generation: Option<u64>,
    active: bool,
}

impl MutationGuard {
    fn new(
        inner: Arc<SessionInner>,
        cancel: Option<CancellationToken>,
        cancel_compaction_generation: Option<u64>,
    ) -> Self {
        Self {
            inner,
            cancel,
            cancel_compaction_generation,
            active: true,
        }
    }

    fn disarm(&mut self) {
        self.active = false;
        self.cancel_compaction_generation = None;
    }

    fn finish_with_compaction_error(mut self, generation: u64, err: &EngineError) {
        self.active = false;
        self.cancel_compaction_generation = None;
        let mut core = self
            .inner
            .core
            .lock()
            .unwrap_or_else(|lock_err| lock_err.into_inner());
        if matches!(core.lifecycle, TurnLifecycle::Mutating(_)) {
            core.lifecycle = TurnLifecycle::Idle;
        }
        if !matches!(core.lifecycle, TurnLifecycle::Closed) && core.generation == generation {
            core.events.emit(
                Some(self.inner.id),
                self.inner.deps.clock.now_ms(),
                EngineEvent::CompactionFailed {
                    automatic: false,
                    error: err.clone(),
                },
            );
        }
    }
}

impl Drop for MutationGuard {
    fn drop(&mut self) {
        if self.active {
            if let Some(cancel) = &self.cancel {
                cancel.cancel();
            }
            let mut core = self
                .inner
                .core
                .lock()
                .unwrap_or_else(|err| err.into_inner());
            if matches!(core.lifecycle, TurnLifecycle::Mutating(_)) {
                core.lifecycle = TurnLifecycle::Idle;
                if let Some(expected_gen) = self.cancel_compaction_generation
                    && core.generation == expected_gen
                {
                    core.events.emit(
                        Some(self.inner.id),
                        self.inner.deps.clock.now_ms(),
                        EngineEvent::CompactionFailed {
                            automatic: false,
                            error: EngineError::new(ErrorCode::Cancelled, "compaction cancelled"),
                        },
                    );
                }
            }
        }
    }
}

struct TurnExitGuard {
    inner: Arc<SessionInner>,
    turn_id: TurnId,
    generation: u64,
}

impl Drop for TurnExitGuard {
    fn drop(&mut self) {
        self.inner.finish_turn_if_active(
            self.turn_id,
            self.generation,
            TurnFinishReason::Interrupted,
            None,
        );
    }
}

struct SessionCore {
    header: SessionHeader,
    metadata: SessionMetadata,
    config: SessionConfig,
    instructions: Vec<InstructionEntry>,
    records: Vec<Record>,
    generation: u64,
    lifecycle: TurnLifecycle,
    background_compaction: Option<BackgroundCompaction>,
    events: EventHub,
    interactions: InteractionBroker,
    observer_task: Option<JoinHandle<()>>,
}

impl SessionCore {
    fn is_turn_active_uncancelled(&self, expected_generation: u64) -> bool {
        self.generation == expected_generation
            && matches!(
                &self.lifecycle,
                TurnLifecycle::Running(active) if !active.cancel.is_cancelled()
            )
    }
}

struct StepSnapshot {
    selection: ModelSelection,
    cwd: PathBuf,
    read_only: bool,
    base_system_prompt: Option<String>,
    instructions: Vec<InstructionEntry>,
    records: Vec<Record>,
}

enum PostStepAction {
    DrainSteer(Vec<TurnInput>),
    Finished,
    Superseded,
}

enum GenerationAttempt {
    Succeeded(Box<AssistantResponse>),
    Terminal,
}

struct SessionInner {
    id: SessionId,
    instance_id: u64,
    deps: Arc<EngineDeps>,
    writer: Arc<tokio::sync::Mutex<Box<dyn SessionWriter>>>,
    core: Mutex<SessionCore>,
}

pub(crate) struct SessionRuntime {
    inner: Arc<SessionInner>,
}

impl SessionRuntime {
    pub(crate) fn from_writer(
        writer: Box<dyn SessionWriter>,
        config: SessionConfig,
        instructions: Vec<InstructionEntry>,
        deps: Arc<EngineDeps>,
    ) -> Self {
        let header = writer.header().clone();
        let mut metadata = writer.metadata().clone();
        let records = writer.records().to_vec();
        metadata.message_count = projection::count_messages(&records);
        let generation = records
            .iter()
            .rev()
            .find_map(|record| match record {
                Record::Rewind(rewind) => Some(rewind.generation),
                _ => None,
            })
            .unwrap_or(0);
        let id = header.id;
        let instance_id = next_runtime_instance_id();
        let (events, observer_task) = EventHub::new(
            id,
            instance_id,
            deps.config.event_buffer_capacity,
            deps.observers.clone(),
        );

        Self {
            inner: Arc::new(SessionInner {
                id,
                instance_id,
                deps,
                writer: Arc::new(tokio::sync::Mutex::new(writer)),
                core: Mutex::new(SessionCore {
                    header,
                    metadata,
                    config,
                    instructions,
                    records,
                    generation,
                    lifecycle: TurnLifecycle::Idle,
                    background_compaction: None,
                    events,
                    interactions: InteractionBroker::default(),
                    observer_task,
                }),
            }),
        }
    }

    pub(crate) fn instance_id(&self) -> u64 {
        self.inner.instance_id
    }

    pub(crate) fn fork_source_snapshot(&self) -> (SessionHeader, SessionConfig, Vec<Record>) {
        let core = self
            .inner
            .core
            .lock()
            .unwrap_or_else(|err| err.into_inner());
        (
            core.header.clone(),
            core.config.clone(),
            core.records.clone(),
        )
    }

    pub(crate) async fn close_state_and_writer(
        &self,
        on_closed: impl FnOnce(),
    ) -> (Result<()>, Option<JoinHandle<()>>) {
        {
            let mut core = self
                .inner
                .core
                .lock()
                .unwrap_or_else(|err| err.into_inner());
            match &core.lifecycle {
                TurnLifecycle::Running(active) => {
                    active.cancel.cancel();
                    core.interactions.cancel_all();
                }
                TurnLifecycle::Mutating(SessionMutation::Compacting { cancel }) => {
                    cancel.cancel();
                }
                TurnLifecycle::Idle | TurnLifecycle::Mutating(_) | TurnLifecycle::Closed => {}
            }
            core.background_compaction = None;
        }

        let (observer_task, flush_result) = {
            let mut writer = self.inner.writer.lock().await;
            let (active_task, observer_task) = {
                let mut core = self
                    .inner
                    .core
                    .lock()
                    .unwrap_or_else(|err| err.into_inner());
                if matches!(core.lifecycle, TurnLifecycle::Closed) {
                    drop(core);
                    on_closed();
                    return (Ok(()), None);
                }
                let previous = std::mem::replace(&mut core.lifecycle, TurnLifecycle::Closed);
                core.generation = core.generation.saturating_add(1);
                core.interactions.cancel_all();
                core.background_compaction = None;
                let task = match previous {
                    TurnLifecycle::Running(mut active) => {
                        active.cancel.cancel();
                        core.events.emit(
                            Some(self.inner.id),
                            self.inner.deps.clock.now_ms(),
                            EngineEvent::TurnFinished {
                                turn_id: active.turn_id,
                                reason: TurnFinishReason::Interrupted,
                                error: None,
                            },
                        );
                        active.task.take()
                    }
                    TurnLifecycle::Mutating(SessionMutation::Compacting { cancel }) => {
                        cancel.cancel();
                        None
                    }
                    TurnLifecycle::Idle | TurnLifecycle::Mutating(_) | TurnLifecycle::Closed => {
                        None
                    }
                };
                core.events.close_channels();
                (task, core.observer_task.take())
            };
            on_closed();
            if let Some(handle) = active_task {
                handle.abort();
            }
            let flush_result = writer.flush().await;
            (observer_task, flush_result)
        };

        (flush_result, observer_task)
    }

    pub(crate) async fn finish_close_observers(observer_task: Option<JoinHandle<()>>) {
        if let Some(handle) = observer_task
            && tokio::task::try_id() != Some(handle.id())
        {
            let _ = handle.await;
        }
    }
}

struct FencedGenerationSink {
    inner: Arc<SessionInner>,
    turn_id: TurnId,
    attempt: u32,
    generation: u64,
}

impl GenerationSink for FencedGenerationSink {
    fn emit(&self, event: GenerationStreamEvent) {
        let mapped = match event {
            GenerationStreamEvent::PhaseChanged { phase } => EngineEvent::PhaseChanged {
                turn_id: self.turn_id,
                attempt: self.attempt,
                phase,
            },
            GenerationStreamEvent::TextDelta { delta } => EngineEvent::TextDelta {
                turn_id: self.turn_id,
                attempt: self.attempt,
                delta,
            },
            GenerationStreamEvent::ReasoningSummaryDelta { delta } => {
                EngineEvent::ReasoningSummaryDelta {
                    turn_id: self.turn_id,
                    attempt: self.attempt,
                    delta,
                }
            }
            GenerationStreamEvent::ToolCallStarted { call } => EngineEvent::ToolCallStarted {
                turn_id: self.turn_id,
                attempt: self.attempt,
                call,
            },
            GenerationStreamEvent::ToolArgumentsDelta { call_id, delta } => {
                EngineEvent::ToolArgumentsDelta {
                    turn_id: self.turn_id,
                    attempt: self.attempt,
                    call_id,
                    delta,
                }
            }
        };
        let _ = self.inner.emit_fenced(self.generation, mapped);
    }
}

struct FencedToolBridge {
    inner: Arc<SessionInner>,
    generation: u64,
}

#[async_trait]
impl ToolRuntimeBridge for FencedToolBridge {
    fn emit_event(&self, event: EngineEvent) -> bool {
        self.inner.emit_fenced(self.generation, event)
    }

    async fn request_interaction(
        &self,
        kind: InteractionKind,
        cancel: &CancellationToken,
    ) -> Result<InteractionResponse> {
        let (id, rx) = {
            let mut core = self
                .inner
                .core
                .lock()
                .unwrap_or_else(|err| err.into_inner());
            if !core.is_turn_active_uncancelled(self.generation) {
                return Err(EngineError::new(
                    ErrorCode::Cancelled,
                    "turn generation superseded",
                ));
            }
            let SessionCore {
                interactions,
                events,
                ..
            } = &mut *core;
            interactions.register(
                kind,
                self.generation,
                self.inner.id,
                events,
                self.inner.deps.clock.as_ref(),
            )
        };

        let inner = Arc::clone(&self.inner);
        await_interaction_response(rx, cancel, move || {
            let mut core = inner.core.lock().unwrap_or_else(|err| err.into_inner());
            core.interactions.remove(id);
        })
        .await
    }

    async fn persist_approval_audit(&self, audit: ApprovalAudit) -> Result<bool> {
        self.inner
            .persist_approval_audit_fenced(self.generation, audit)
            .await
    }

    async fn persist_tool_outcome(
        &self,
        audit: Option<ApprovalAudit>,
        execution: ToolExecution,
    ) -> Result<bool> {
        self.inner
            .persist_tool_outcome_fenced(self.generation, audit, execution)
            .await
    }
}

impl SessionInner {
    fn is_generation_active(&self, generation: u64) -> bool {
        let core = self.core.lock().unwrap_or_else(|err| err.into_inner());
        core.is_turn_active_uncancelled(generation)
    }

    fn emit_fenced(&self, expected_generation: u64, event: EngineEvent) -> bool {
        let mut core = self.core.lock().unwrap_or_else(|err| err.into_inner());
        if !core.is_turn_active_uncancelled(expected_generation) {
            return false;
        }
        core.events
            .emit(Some(self.id), self.deps.clock.now_ms(), event);
        true
    }

    fn finish_turn_if_active(
        &self,
        turn_id: TurnId,
        expected_generation: u64,
        reason: TurnFinishReason,
        error: Option<EngineError>,
    ) {
        let mut core = self.core.lock().unwrap_or_else(|err| err.into_inner());
        if core.generation != expected_generation {
            return;
        }
        let active_cancelled = match &core.lifecycle {
            TurnLifecycle::Running(active) if active.turn_id == turn_id => {
                active.cancel.is_cancelled()
            }
            _ => return,
        };
        core.lifecycle = TurnLifecycle::Idle;
        let (final_reason, final_error) = if active_cancelled {
            (TurnFinishReason::Interrupted, None)
        } else {
            (reason, error)
        };
        if matches!(final_reason, TurnFinishReason::Interrupted) {
            core.generation = core.generation.saturating_add(1);
            core.background_compaction = None;
        }
        core.interactions.cancel_generation(expected_generation);
        core.events.emit(
            Some(self.id),
            self.deps.clock.now_ms(),
            EngineEvent::TurnFinished {
                turn_id,
                reason: final_reason,
                error: final_error,
            },
        );
    }

    fn drain_steer_or_finish_completed(
        &self,
        turn_id: TurnId,
        expected_generation: u64,
    ) -> PostStepAction {
        let mut core = self.core.lock().unwrap_or_else(|err| err.into_inner());
        if core.generation != expected_generation {
            return PostStepAction::Superseded;
        }
        match &mut core.lifecycle {
            TurnLifecycle::Running(active) if active.turn_id == turn_id => {
                if active.cancel.is_cancelled() {
                    core.lifecycle = TurnLifecycle::Idle;
                    core.generation = core.generation.saturating_add(1);
                    core.background_compaction = None;
                    core.interactions.cancel_generation(expected_generation);
                    core.events.emit(
                        Some(self.id),
                        self.deps.clock.now_ms(),
                        EngineEvent::TurnFinished {
                            turn_id,
                            reason: TurnFinishReason::Interrupted,
                            error: None,
                        },
                    );
                    return PostStepAction::Finished;
                }
                if !active.steer_queue.is_empty() {
                    let drained = active.steer_queue.drain(..).collect();
                    return PostStepAction::DrainSteer(drained);
                }
                core.lifecycle = TurnLifecycle::Idle;
                core.interactions.cancel_generation(expected_generation);
                core.events.emit(
                    Some(self.id),
                    self.deps.clock.now_ms(),
                    EngineEvent::TurnFinished {
                        turn_id,
                        reason: TurnFinishReason::Completed,
                        error: None,
                    },
                );
                PostStepAction::Finished
            }
            _ => PostStepAction::Superseded,
        }
    }

    fn take_queued_steers(&self, turn_id: TurnId, expected_generation: u64) -> Vec<TurnInput> {
        let mut core = self.core.lock().unwrap_or_else(|err| err.into_inner());
        if core.generation != expected_generation {
            return Vec::new();
        }
        match &mut core.lifecycle {
            TurnLifecycle::Running(active)
                if active.turn_id == turn_id && !active.cancel.is_cancelled() =>
            {
                active.steer_queue.drain(..).collect()
            }
            _ => Vec::new(),
        }
    }

    fn snapshot_step(&self, expected_generation: u64) -> Option<StepSnapshot> {
        let core = self.core.lock().unwrap_or_else(|err| err.into_inner());
        if !core.is_turn_active_uncancelled(expected_generation) {
            return None;
        }
        let selection = core.config.selection.clone()?;
        Some(StepSnapshot {
            selection,
            cwd: core.header.cwd.clone(),
            read_only: core.config.read_only,
            base_system_prompt: core.config.system_prompt.clone(),
            instructions: core.instructions.clone(),
            records: core.records.clone(),
        })
    }

    fn commit_appended_record_locked(
        &self,
        core: &mut SessionCore,
        record: Record,
        extra_event: Option<EngineEvent>,
    ) {
        let record_ts = record.created_at_ms();
        if projection::is_counted_message(&record) {
            core.metadata.message_count = core.metadata.message_count.saturating_add(1);
        }
        core.records.push(record.clone());
        core.metadata.updated_at_ms = core.metadata.updated_at_ms.max(record_ts);
        let now = self.deps.clock.now_ms();
        core.events.emit(
            Some(self.id),
            now,
            EngineEvent::RecordAppended {
                record: Box::new(record),
            },
        );
        if let Some(event) = extra_event {
            core.events.emit(Some(self.id), now, event);
        }
    }

    async fn persist_record_fenced(
        &self,
        expected_generation: u64,
        record: Record,
        extra_event: Option<EngineEvent>,
    ) -> Result<bool> {
        let mut writer = self.writer.lock().await;
        {
            let core = self.core.lock().unwrap_or_else(|err| err.into_inner());
            if !core.is_turn_active_uncancelled(expected_generation) {
                return Ok(false);
            }
        }

        writer.append(record.clone()).await?;

        let updated_metadata = {
            let mut core = self.core.lock().unwrap_or_else(|err| err.into_inner());
            let extra_event =
                extra_event.filter(|_| core.is_turn_active_uncancelled(expected_generation));
            self.commit_appended_record_locked(&mut core, record, extra_event);
            core.metadata.clone()
        };

        if let Err(err) = writer.update_metadata(updated_metadata).await {
            let _ = self.emit_fenced(expected_generation, EngineEvent::Warning { error: err });
        }
        Ok(true)
    }

    async fn persist_approval_audit_fenced(
        &self,
        expected_generation: u64,
        audit: ApprovalAudit,
    ) -> Result<bool> {
        let committed = self
            .persist_record_fenced(expected_generation, Record::Approval(audit), None)
            .await?;
        Ok(committed && self.is_generation_active(expected_generation))
    }

    async fn persist_tool_outcome_fenced(
        &self,
        expected_generation: u64,
        audit: Option<ApprovalAudit>,
        execution: ToolExecution,
    ) -> Result<bool> {
        let mut writer = self.writer.lock().await;
        {
            let core = self.core.lock().unwrap_or_else(|err| err.into_inner());
            if !core.is_turn_active_uncancelled(expected_generation) {
                return Ok(false);
            }
        }

        let mut wrote_approval = false;
        if let Some(audit) = audit {
            let record = Record::Approval(audit);
            writer.append(record.clone()).await?;
            wrote_approval = true;
            let mut core = self.core.lock().unwrap_or_else(|err| err.into_inner());
            self.commit_appended_record_locked(&mut core, record, None);
        }

        let record = Record::Tool(execution.clone());
        if let Err(err) = writer.append(record.clone()).await {
            if wrote_approval {
                let metadata = self
                    .core
                    .lock()
                    .unwrap_or_else(|err| err.into_inner())
                    .metadata
                    .clone();
                let _ = writer.update_metadata(metadata).await;
            }
            return Err(err);
        }

        let updated_metadata = {
            let mut core = self.core.lock().unwrap_or_else(|err| err.into_inner());
            let tool_finished = core
                .is_turn_active_uncancelled(expected_generation)
                .then(|| EngineEvent::ToolFinished {
                    execution: Box::new(execution),
                });
            self.commit_appended_record_locked(&mut core, record, tool_finished);
            core.metadata.clone()
        };

        if let Err(err) = writer.update_metadata(updated_metadata).await {
            let _ = self.emit_fenced(expected_generation, EngineEvent::Warning { error: err });
        }
        Ok(true)
    }

    async fn run_turn(
        self: Arc<Self>,
        turn_id: TurnId,
        generation: u64,
        input: TurnInput,
        cancel: CancellationToken,
    ) {
        let _exit_guard = TurnExitGuard {
            inner: Arc::clone(&self),
            turn_id,
            generation,
        };

        if !self.emit_fenced(generation, EngineEvent::TurnStarted { turn_id }) {
            return;
        }

        let mut pending_inputs = vec![input];
        let mut pending_from_steer = false;

        for _step in 0..self.deps.config.max_turn_steps {
            if cancel.is_cancelled() || !self.is_generation_active(generation) {
                return;
            }

            let Some(step) = self.snapshot_step(generation) else {
                return;
            };

            let Some(profile) = self.deps.connections.get(&step.selection.connection_id) else {
                let err = EngineError::new(
                    ErrorCode::InvalidConfiguration,
                    "unknown connection_id in model selection",
                )
                .with_detail("connection_id", step.selection.connection_id.as_str());
                self.finish_turn_if_active(
                    turn_id,
                    generation,
                    TurnFinishReason::Failed,
                    Some(err),
                );
                return;
            };

            let resolved_model = if let Some(catalog) = &self.deps.catalog {
                let query = ModelQuery {
                    provider_id: profile.provider_id.clone(),
                    model_id: Some(step.selection.model_id.clone()),
                    require_tool_call: false,
                };
                match race_cancel(&cancel, catalog.resolve(&query)).await {
                    None => return,
                    Some(Ok(models)) => select_resolved_model(
                        &models,
                        &step.selection.model_id,
                        profile.provider_id.as_ref(),
                    ),
                    Some(Err(err)) => {
                        self.finish_turn_if_active(
                            turn_id,
                            generation,
                            TurnFinishReason::Failed,
                            Some(err),
                        );
                        return;
                    }
                }
            } else {
                None
            };

            let capabilities = resolved_model
                .as_ref()
                .map(|resolved| &resolved.model.capabilities);

            let api_format = profile.default_api_format.resolve(
                profile.auto_api_format,
                capabilities.and_then(|cap| cap.api_format),
            );
            let Some(adapter) = self.deps.adapters.get(&api_format).cloned() else {
                let err = EngineError::new(
                    ErrorCode::UnsupportedCapability,
                    "no api adapter registered for resolved api format",
                )
                .with_detail("api_format", api_format.as_str());
                self.finish_turn_if_active(
                    turn_id,
                    generation,
                    TurnFinishReason::Failed,
                    Some(err),
                );
                return;
            };

            let mut messages = projection::project_messages(&step.records);

            if let Some(cap) = capabilities {
                let pending_has_images = pending_inputs
                    .iter()
                    .any(|item| projection::parts_contain_images(&item.parts));
                if cap.image_input == ImageInputSupport::Unsupported
                    && (projection::messages_contain_images(&messages) || pending_has_images)
                {
                    let err = EngineError::new(
                        ErrorCode::UnsupportedCapability,
                        "selected model does not support image input",
                    )
                    .with_detail("model_id", step.selection.model_id.as_str());
                    self.finish_turn_if_active(
                        turn_id,
                        generation,
                        TurnFinishReason::Failed,
                        Some(err),
                    );
                    return;
                }
                if let Some(effort) = step.selection.options.effort.as_deref()
                    && !cap.reasoning.levels.is_empty()
                    && !cap.reasoning.supports_level(effort)
                {
                    let err = EngineError::new(
                        ErrorCode::InvalidConfiguration,
                        "selected reasoning effort is not supported by model",
                    )
                    .with_detail("model_id", step.selection.model_id.as_str())
                    .with_detail("effort", effort);
                    self.finish_turn_if_active(
                        turn_id,
                        generation,
                        TurnFinishReason::Failed,
                        Some(err),
                    );
                    return;
                }
            }

            if !pending_inputs.is_empty() {
                let to_persist = std::mem::take(&mut pending_inputs);
                let was_steer = std::mem::take(&mut pending_from_steer);
                for user_input in to_persist {
                    let parts = user_input.parts;
                    let user_record = Record::User(UserMessage {
                        turn_id,
                        parts: parts.clone(),
                        created_at_ms: self.deps.clock.now_ms(),
                    });
                    match self
                        .persist_record_fenced(generation, user_record, None)
                        .await
                    {
                        Ok(true) => {
                            if !parts.is_empty() {
                                messages.push(mewmal_core::ports::InputMessage {
                                    role: mewmal_core::ports::Role::User,
                                    parts: parts
                                        .into_iter()
                                        .map(mewmal_core::ports::InputPart::Content)
                                        .collect(),
                                });
                            }
                        }
                        Ok(false) => return,
                        Err(err) => {
                            self.finish_turn_if_active(
                                turn_id,
                                generation,
                                TurnFinishReason::Failed,
                                Some(err),
                            );
                            return;
                        }
                    }
                }
                if was_steer && !self.emit_fenced(generation, EngineEvent::SteerApplied { turn_id })
                {
                    return;
                }
            }

            let tool_ctx = ToolContext {
                session_id: self.id,
                turn_id,
                cwd: step.cwd.clone(),
                read_only: step.read_only,
                env: Arc::clone(&self.deps.execution_env),
            };
            let allow_tools = capabilities.is_none_or(|cap| cap.tool_call);
            let (collected_tools, tool_instructions) = if allow_tools {
                let collected = match race_cancel(
                    &cancel,
                    collect_tool_definitions(&self.deps.tool_providers, &tool_ctx),
                )
                .await
                {
                    None => return,
                    Some(Ok(collected)) => collected,
                    Some(Err(err)) => {
                        self.finish_turn_if_active(
                            turn_id,
                            generation,
                            TurnFinishReason::Failed,
                            Some(err),
                        );
                        return;
                    }
                };
                for warning in &collected.warnings {
                    if !self.emit_fenced(
                        generation,
                        EngineEvent::Warning {
                            error: warning.clone(),
                        },
                    ) {
                        return;
                    }
                }
                let instructions = match race_cancel(
                    &cancel,
                    collect_tool_instructions(&self.deps.tool_providers, &tool_ctx),
                )
                .await
                {
                    None => return,
                    Some(Ok(insts)) => insts,
                    Some(Err(err)) => {
                        self.finish_turn_if_active(
                            turn_id,
                            generation,
                            TurnFinishReason::Failed,
                            Some(err),
                        );
                        return;
                    }
                };
                (collected, instructions)
            } else {
                (
                    CollectedTools {
                        definitions: Vec::new(),
                        owners: HashMap::new(),
                        warnings: Vec::new(),
                    },
                    Vec::new(),
                )
            };

            let system_prompt = projection::compose_system_prompt(
                step.base_system_prompt.as_deref(),
                &step.instructions,
                &tool_instructions,
            );
            let project_instructions =
                projection::compose_system_prompt(None, &step.instructions, &[]);

            let messages = match self
                .maybe_compact_before_generation(
                    turn_id,
                    generation,
                    &step.selection,
                    api_format,
                    capabilities,
                    &system_prompt,
                    &project_instructions,
                    &cancel,
                )
                .await
            {
                CompactionStepOutcome::Continue(Some(updated_messages)) => updated_messages,
                CompactionStepOutcome::Continue(None) => messages,
                CompactionStepOutcome::StopTurn => return,
            };

            let request = PreparedRequest {
                format: api_format,
                model: step.selection.model_id.clone(),
                system_prompt,
                messages,
                tools: collected_tools.definitions,
                reasoning_method: capabilities
                    .map(|cap| cap.reasoning.method)
                    .unwrap_or_default(),
                output_limit: capabilities.and_then(|cap| cap.output_limit),
                options: step.selection.options.clone(),
                purpose: RequestPurpose::Conversation,
            };

            let gen_params = GenerationParams {
                turn_id,
                generation,
                selection: &step.selection,
                api_format,
                adapter: &adapter,
                request: &request,
                allow_tools,
            };
            let response = match self.generate_with_retries(&gen_params, &cancel).await {
                GenerationAttempt::Succeeded(response) => *response,
                GenerationAttempt::Terminal => return,
            };

            match response.status {
                ResponseStatus::Failed => {
                    let err = EngineError::new(
                        ErrorCode::ProviderUnavailable,
                        response
                            .reason
                            .clone()
                            .unwrap_or_else(|| "model generation failed".to_string()),
                    );
                    self.finish_turn_if_active(
                        turn_id,
                        generation,
                        TurnFinishReason::Failed,
                        Some(err),
                    );
                    return;
                }
                ResponseStatus::Interrupted => {
                    self.finish_turn_if_active(
                        turn_id,
                        generation,
                        TurnFinishReason::Interrupted,
                        None,
                    );
                    return;
                }
                ResponseStatus::Completed | ResponseStatus::Incomplete => {}
            }

            let tool_calls = if allow_tools {
                projection::extract_completed_tool_calls(&response)
            } else {
                Vec::new()
            };
            if !tool_calls.is_empty() {
                let history_snapshot = {
                    let core = self.core.lock().unwrap_or_else(|err| err.into_inner());
                    if !core.is_turn_active_uncancelled(generation) {
                        return;
                    }
                    core.records.clone()
                };
                let batch_ctx = ToolBatchContext {
                    advertised_tools: collected_tools.owners,
                    approval_policy: Arc::clone(&self.deps.approval_policy),
                    locks: Arc::clone(&self.deps.locks),
                    tool_ctx,
                    project_instructions,
                    history_snapshot,
                    clock: Arc::clone(&self.deps.clock),
                    bridge: Arc::new(FencedToolBridge {
                        inner: Arc::clone(&self),
                        generation,
                    }),
                    cancel: cancel.clone(),
                };

                match execute_tool_batch(tool_calls, batch_ctx).await {
                    BatchOutcome::Cancelled => return,
                    BatchOutcome::Failed(err) => {
                        self.finish_turn_if_active(
                            turn_id,
                            generation,
                            TurnFinishReason::Failed,
                            Some(err),
                        );
                        return;
                    }
                    BatchOutcome::Completed => {}
                }

                let steers = self.take_queued_steers(turn_id, generation);
                if !steers.is_empty() {
                    pending_inputs = steers;
                    pending_from_steer = true;
                }
                continue;
            }

            match self.drain_steer_or_finish_completed(turn_id, generation) {
                PostStepAction::DrainSteer(steers) => {
                    pending_inputs = steers;
                    pending_from_steer = true;
                    continue;
                }
                PostStepAction::Finished | PostStepAction::Superseded => return,
            }
        }

        let err = EngineError::new(
            ErrorCode::InvalidState,
            "turn exceeded configured max_turn_steps",
        )
        .with_detail("max_turn_steps", self.deps.config.max_turn_steps);
        self.finish_turn_if_active(turn_id, generation, TurnFinishReason::Failed, Some(err));
    }

    async fn generate_with_retries(
        self: &Arc<Self>,
        params: &GenerationParams<'_>,
        cancel: &CancellationToken,
    ) -> GenerationAttempt {
        let turn_id = params.turn_id;
        let generation = params.generation;
        let max_retries = self.deps.config.retry.max_retries;
        let mut attempt: u32 = 1;

        loop {
            if cancel.is_cancelled() || !self.is_generation_active(generation) {
                self.finish_turn_if_active(
                    turn_id,
                    generation,
                    TurnFinishReason::Interrupted,
                    None,
                );
                return GenerationAttempt::Terminal;
            }
            if !self.emit_fenced(generation, EngineEvent::AttemptStarted { turn_id, attempt }) {
                return GenerationAttempt::Terminal;
            }

            let sink = FencedGenerationSink {
                inner: Arc::clone(self),
                turn_id,
                attempt,
                generation,
            };

            match race_cancel(
                cancel,
                params
                    .adapter
                    .generate(params.request, &sink, cancel.child_token()),
            )
            .await
            {
                None => {
                    self.finish_turn_if_active(
                        turn_id,
                        generation,
                        TurnFinishReason::Interrupted,
                        None,
                    );
                    return GenerationAttempt::Terminal;
                }
                Some(Ok(outcome)) => {
                    let unexpected_tool_calls = !params.allow_tools
                        && outcome.status == ResponseStatus::Completed
                        && outcome
                            .parts
                            .iter()
                            .any(|part| matches!(part, mewmal_core::AssistantPart::ToolCall(_)));
                    if unexpected_tool_calls {
                        let err = EngineError::new(
                            ErrorCode::ProtocolError,
                            "model emitted tool calls despite tool_call capability being disabled",
                        )
                        .with_detail("model_id", params.selection.model_id.as_str());
                        let failed = AssistantResponse {
                            turn_id,
                            attempt,
                            selection: params.selection.clone(),
                            api_format: params.api_format,
                            parts: Vec::new(),
                            status: ResponseStatus::Failed,
                            reason: Some(err.message.clone()),
                            usage: outcome.usage,
                            effective_service_tier: outcome.effective_service_tier,
                            created_at_ms: self.deps.clock.now_ms(),
                        };
                        match self
                            .persist_record_fenced(
                                generation,
                                Record::Assistant(failed.clone()),
                                Some(EngineEvent::AttemptFinished {
                                    response: Box::new(failed),
                                }),
                            )
                            .await
                        {
                            Ok(true) => {
                                self.finish_turn_if_active(
                                    turn_id,
                                    generation,
                                    TurnFinishReason::Failed,
                                    Some(err),
                                );
                            }
                            Ok(false) => {}
                            Err(store_err) => {
                                self.finish_turn_if_active(
                                    turn_id,
                                    generation,
                                    TurnFinishReason::Failed,
                                    Some(store_err),
                                );
                            }
                        }
                        return GenerationAttempt::Terminal;
                    }
                    let response = AssistantResponse {
                        turn_id,
                        attempt,
                        selection: params.selection.clone(),
                        api_format: params.api_format,
                        parts: outcome.parts,
                        status: outcome.status,
                        reason: outcome.reason,
                        usage: outcome.usage,
                        effective_service_tier: outcome.effective_service_tier,
                        created_at_ms: self.deps.clock.now_ms(),
                    };
                    match self
                        .persist_record_fenced(
                            generation,
                            Record::Assistant(response.clone()),
                            Some(EngineEvent::AttemptFinished {
                                response: Box::new(response.clone()),
                            }),
                        )
                        .await
                    {
                        Ok(true) => return GenerationAttempt::Succeeded(Box::new(response)),
                        Ok(false) => return GenerationAttempt::Terminal,
                        Err(err) => {
                            self.finish_turn_if_active(
                                turn_id,
                                generation,
                                TurnFinishReason::Failed,
                                Some(err),
                            );
                            return GenerationAttempt::Terminal;
                        }
                    }
                }
                Some(Err(err)) => {
                    if cancel.is_cancelled() || !self.is_generation_active(generation) {
                        self.finish_turn_if_active(
                            turn_id,
                            generation,
                            TurnFinishReason::Interrupted,
                            None,
                        );
                        return GenerationAttempt::Terminal;
                    }
                    let failed = AssistantResponse {
                        turn_id,
                        attempt,
                        selection: params.selection.clone(),
                        api_format: params.api_format,
                        parts: Vec::new(),
                        status: if err.code == ErrorCode::Cancelled {
                            ResponseStatus::Interrupted
                        } else {
                            ResponseStatus::Failed
                        },
                        reason: Some(err.message.clone()),
                        usage: None,
                        effective_service_tier: None,
                        created_at_ms: self.deps.clock.now_ms(),
                    };
                    match self
                        .persist_record_fenced(
                            generation,
                            Record::Assistant(failed.clone()),
                            Some(EngineEvent::AttemptFinished {
                                response: Box::new(failed),
                            }),
                        )
                        .await
                    {
                        Ok(true) => {}
                        Ok(false) => return GenerationAttempt::Terminal,
                        Err(store_err) => {
                            self.finish_turn_if_active(
                                turn_id,
                                generation,
                                TurnFinishReason::Failed,
                                Some(store_err),
                            );
                            return GenerationAttempt::Terminal;
                        }
                    }

                    if err.retryable && attempt <= max_retries {
                        let retry_after_ms = self.deps.config.retry.backoff_ms(attempt, &err);
                        if !self.emit_fenced(
                            generation,
                            EngineEvent::Retrying {
                                turn_id,
                                attempt,
                                max_retries,
                                retry_after_ms,
                                error: err,
                            },
                        ) {
                            return GenerationAttempt::Terminal;
                        }
                        if retry_after_ms > 0
                            && race_cancel(
                                cancel,
                                tokio::time::sleep(Duration::from_millis(retry_after_ms)),
                            )
                            .await
                            .is_none()
                        {
                            self.finish_turn_if_active(
                                turn_id,
                                generation,
                                TurnFinishReason::Interrupted,
                                None,
                            );
                            return GenerationAttempt::Terminal;
                        }
                        attempt = attempt.saturating_add(1);
                        continue;
                    }

                    if err.code == ErrorCode::Cancelled {
                        self.finish_turn_if_active(
                            turn_id,
                            generation,
                            TurnFinishReason::Interrupted,
                            None,
                        );
                    } else {
                        self.finish_turn_if_active(
                            turn_id,
                            generation,
                            TurnFinishReason::Failed,
                            Some(err),
                        );
                    }
                    return GenerationAttempt::Terminal;
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn maybe_compact_before_generation(
        self: &Arc<Self>,
        turn_id: TurnId,
        generation: u64,
        selection: &ModelSelection,
        api_format: ApiFormat,
        capabilities: Option<&mewmal_core::ModelCapabilities>,
        system_prompt: &str,
        project_instructions: &str,
        cancel: &CancellationToken,
    ) -> CompactionStepOutcome {
        let mut updated_messages: Option<Vec<mewmal_core::ports::InputMessage>> = None;

        let finished_bg = {
            let mut core = self.core.lock().unwrap_or_else(|err| err.into_inner());
            if !core.is_turn_active_uncancelled(generation) {
                return CompactionStepOutcome::StopTurn;
            }
            match core.background_compaction.as_ref() {
                Some(bg) if bg.generation != generation => {
                    core.background_compaction = None;
                    None
                }
                Some(bg) if bg.is_finished() => core.background_compaction.take(),
                _ => None,
            }
        };

        if let Some(mut bg) = finished_bg
            && bg.task_mut().is_some()
        {
            let join_result = bg.task_mut().expect("checked above").await;
            bg.clear_task();
            match join_result {
                Ok(Ok(mut result)) => {
                    result.completed_in_background = true;
                    match self
                        .commit_automatic_compaction(
                            generation,
                            bg.snapshot_len,
                            &bg.boundary,
                            &bg.selection,
                            bg.api_format,
                            result,
                        )
                        .await
                    {
                        Ok(Some(messages)) => updated_messages = Some(messages),
                        Ok(None) => return CompactionStepOutcome::StopTurn,
                        Err(err) => {
                            let _ = self.emit_fenced(
                                generation,
                                EngineEvent::CompactionFailed {
                                    automatic: true,
                                    error: err,
                                },
                            );
                        }
                    }
                }
                Ok(Err(err)) => {
                    let _ = self.emit_fenced(
                        generation,
                        EngineEvent::CompactionFailed {
                            automatic: true,
                            error: err,
                        },
                    );
                }
                Err(_) => {
                    let _ = self.emit_fenced(
                        generation,
                        EngineEvent::CompactionFailed {
                            automatic: true,
                            error: EngineError::new(
                                ErrorCode::Internal,
                                "background compaction task terminated unexpectedly",
                            ),
                        },
                    );
                }
            }
        }

        let Some(strategy) = self.deps.compaction_strategy.clone() else {
            return CompactionStepOutcome::Continue(updated_messages);
        };

        let mut current_records = {
            let core = self.core.lock().unwrap_or_else(|err| err.into_inner());
            if !core.is_turn_active_uncancelled(generation) {
                return CompactionStepOutcome::StopTurn;
            }
            core.records.clone()
        };

        let estimated_tokens = projection::estimate_context_tokens(&current_records, system_prompt);
        let context_limit =
            capabilities.and_then(|cap| (cap.context_limit > 0).then_some(cap.context_limit));
        let max_summary_tokens = self.deps.config.max_summary_tokens;

        match strategy.plan(&current_records, estimated_tokens, context_limit) {
            CompactionPlan::None => CompactionStepOutcome::Continue(updated_messages),
            CompactionPlan::PrepareBackground { boundary } => {
                if let Err(err) = history::validate_planned_boundary(&current_records, &boundary) {
                    let _ = self.emit_fenced(
                        generation,
                        EngineEvent::CompactionFailed {
                            automatic: true,
                            error: err,
                        },
                    );
                    return CompactionStepOutcome::Continue(updated_messages);
                }
                let should_spawn = {
                    let core = self.core.lock().unwrap_or_else(|err| err.into_inner());
                    if !core.is_turn_active_uncancelled(generation) {
                        return CompactionStepOutcome::StopTurn;
                    }
                    core.background_compaction.is_none()
                };
                if !should_spawn {
                    return CompactionStepOutcome::Continue(updated_messages);
                }

                if !self.emit_fenced(
                    generation,
                    EngineEvent::CompactionStarted { automatic: true },
                ) {
                    return CompactionStepOutcome::StopTurn;
                }

                let input = CompactionInput {
                    session_id: self.id,
                    selection: selection.clone(),
                    system_prompt: system_prompt.to_string(),
                    instructions: project_instructions.to_string(),
                    records: history::project_compaction_records(
                        &current_records,
                        boundary.covered_record_count,
                    ),
                    boundary: boundary.clone(),
                    max_summary_tokens,
                };
                let bg_cancel = CancellationToken::new();
                let task_cancel = bg_cancel.child_token();
                let task = tokio::spawn(async move { strategy.compact(input, task_cancel).await });

                let mut core = self.core.lock().unwrap_or_else(|err| err.into_inner());
                if core.is_turn_active_uncancelled(generation)
                    && core.background_compaction.is_none()
                {
                    core.background_compaction = Some(BackgroundCompaction {
                        generation,
                        boundary,
                        snapshot_len: current_records.len(),
                        selection: selection.clone(),
                        api_format,
                        cancel: bg_cancel,
                        task: Some(task),
                    });
                } else {
                    bg_cancel.cancel();
                    task.abort();
                }
                CompactionStepOutcome::Continue(updated_messages)
            }
            CompactionPlan::CompactNow { boundary } => {
                if let Err(err) = history::validate_planned_boundary(&current_records, &boundary) {
                    if !self.emit_fenced(
                        generation,
                        EngineEvent::CompactionFailed {
                            automatic: true,
                            error: err,
                        },
                    ) {
                        return CompactionStepOutcome::StopTurn;
                    }
                    return CompactionStepOutcome::Continue(updated_messages);
                }

                let pending_bg = {
                    let mut core = self.core.lock().unwrap_or_else(|err| err.into_inner());
                    if !core.is_turn_active_uncancelled(generation) {
                        return CompactionStepOutcome::StopTurn;
                    }
                    match core.background_compaction.as_ref() {
                        Some(bg) if bg.generation == generation => {
                            core.background_compaction.take()
                        }
                        Some(_) => {
                            core.background_compaction = None;
                            None
                        }
                        None => None,
                    }
                };

                if let Some(mut bg) = pending_bg
                    && bg.task_mut().is_some()
                {
                    let wait_start = self.deps.clock.now_ms();
                    let waited = {
                        let handle = bg.task_mut().expect("checked above");
                        race_cancel(cancel, handle).await
                    };
                    match waited {
                        None => {
                            self.finish_turn_if_active(
                                turn_id,
                                generation,
                                TurnFinishReason::Interrupted,
                                None,
                            );
                            return CompactionStepOutcome::StopTurn;
                        }
                        Some(join_result) => {
                            bg.clear_task();
                            match join_result {
                                Ok(Ok(mut result)) => {
                                    let waited_ms =
                                        self.deps.clock.now_ms().saturating_sub(wait_start);
                                    result.wait_duration_ms =
                                        result.wait_duration_ms.max(waited_ms);
                                    result.completed_in_background = true;
                                    match self
                                        .commit_automatic_compaction(
                                            generation,
                                            bg.snapshot_len,
                                            &bg.boundary,
                                            &bg.selection,
                                            bg.api_format,
                                            result,
                                        )
                                        .await
                                    {
                                        Ok(Some(messages)) => {
                                            return CompactionStepOutcome::Continue(Some(messages));
                                        }
                                        Ok(None) => return CompactionStepOutcome::StopTurn,
                                        Err(err) => {
                                            if !self.emit_fenced(
                                                generation,
                                                EngineEvent::CompactionFailed {
                                                    automatic: true,
                                                    error: err,
                                                },
                                            ) {
                                                return CompactionStepOutcome::StopTurn;
                                            }
                                        }
                                    }
                                }
                                Ok(Err(err)) => {
                                    if !self.emit_fenced(
                                        generation,
                                        EngineEvent::CompactionFailed {
                                            automatic: true,
                                            error: err,
                                        },
                                    ) {
                                        return CompactionStepOutcome::StopTurn;
                                    }
                                }
                                Err(_) => {
                                    if !self.emit_fenced(
                                        generation,
                                        EngineEvent::CompactionFailed {
                                            automatic: true,
                                            error: EngineError::new(
                                                ErrorCode::Internal,
                                                "background compaction task terminated unexpectedly",
                                            ),
                                        },
                                    ) {
                                        return CompactionStepOutcome::StopTurn;
                                    }
                                }
                            }
                        }
                    }
                    current_records = {
                        let core = self.core.lock().unwrap_or_else(|err| err.into_inner());
                        if !core.is_turn_active_uncancelled(generation) {
                            return CompactionStepOutcome::StopTurn;
                        }
                        core.records.clone()
                    };
                }

                if !self.emit_fenced(
                    generation,
                    EngineEvent::CompactionStarted { automatic: true },
                ) {
                    return CompactionStepOutcome::StopTurn;
                }

                let input = CompactionInput {
                    session_id: self.id,
                    selection: selection.clone(),
                    system_prompt: system_prompt.to_string(),
                    instructions: project_instructions.to_string(),
                    records: history::project_compaction_records(
                        &current_records,
                        boundary.covered_record_count,
                    ),
                    boundary: boundary.clone(),
                    max_summary_tokens,
                };
                let wait_start = self.deps.clock.now_ms();
                match race_cancel(cancel, strategy.compact(input, cancel.child_token())).await {
                    None => {
                        self.finish_turn_if_active(
                            turn_id,
                            generation,
                            TurnFinishReason::Interrupted,
                            None,
                        );
                        CompactionStepOutcome::StopTurn
                    }
                    Some(Ok(mut result)) => {
                        let waited_ms = self.deps.clock.now_ms().saturating_sub(wait_start);
                        result.wait_duration_ms = result.wait_duration_ms.max(waited_ms);
                        result.completed_in_background = false;
                        match self
                            .commit_automatic_compaction(
                                generation,
                                current_records.len(),
                                &boundary,
                                selection,
                                api_format,
                                result,
                            )
                            .await
                        {
                            Ok(Some(messages)) => CompactionStepOutcome::Continue(Some(messages)),
                            Ok(None) => CompactionStepOutcome::StopTurn,
                            Err(err) => {
                                let _ = self.emit_fenced(
                                    generation,
                                    EngineEvent::CompactionFailed {
                                        automatic: true,
                                        error: err,
                                    },
                                );
                                CompactionStepOutcome::Continue(updated_messages)
                            }
                        }
                    }
                    Some(Err(err)) => {
                        let _ = self.emit_fenced(
                            generation,
                            EngineEvent::CompactionFailed {
                                automatic: true,
                                error: err,
                            },
                        );
                        CompactionStepOutcome::Continue(updated_messages)
                    }
                }
            }
        }
    }

    async fn commit_automatic_compaction(
        &self,
        expected_generation: u64,
        snapshot_len: usize,
        planned: &CompactionBoundary,
        selection: &ModelSelection,
        api_format: ApiFormat,
        result: CompactionResult,
    ) -> Result<Option<Vec<mewmal_core::ports::InputMessage>>> {
        let mut writer = self.writer.lock().await;
        {
            let core = self.core.lock().unwrap_or_else(|err| err.into_inner());
            if !core.is_turn_active_uncancelled(expected_generation) {
                return Ok(None);
            }
            history::validate_compaction_result(&core.records, snapshot_len, planned, &result)?;
        }

        let now = self.deps.clock.now_ms();
        let mut attempt_committed = false;
        if let Some(usage) = result.usage {
            let attempt_record = Record::CompactionAttempt(AssistantResponse {
                turn_id: TurnId::new(),
                attempt: 1,
                selection: selection.clone(),
                api_format,
                parts: Vec::new(),
                status: ResponseStatus::Completed,
                reason: None,
                usage: Some(usage),
                effective_service_tier: None,
                created_at_ms: now,
            });
            writer.append(attempt_record.clone()).await?;
            let cancelled_metadata = {
                let mut core = self.core.lock().unwrap_or_else(|err| err.into_inner());
                self.commit_appended_record_locked(&mut core, attempt_record, None);
                (!core.is_turn_active_uncancelled(expected_generation))
                    .then(|| core.metadata.clone())
            };
            attempt_committed = true;
            if let Some(metadata) = cancelled_metadata {
                let _ = writer.update_metadata(metadata).await;
                return Ok(None);
            }
        }

        let compaction_record = CompactionRecord {
            id: CompactionId::new(),
            summary: result.summary,
            boundary: result.boundary,
            wait_duration_ms: result.wait_duration_ms,
            completed_in_background: result.completed_in_background,
            created_at_ms: now,
        };
        if let Err(err) = writer
            .append(Record::Compaction(compaction_record.clone()))
            .await
        {
            if attempt_committed {
                let metadata = self
                    .core
                    .lock()
                    .unwrap_or_else(|err| err.into_inner())
                    .metadata
                    .clone();
                let _ = writer.update_metadata(metadata).await;
            }
            return Err(err);
        }

        let (updated_metadata, projected_messages) = {
            let mut core = self.core.lock().unwrap_or_else(|err| err.into_inner());
            let still_active = core.is_turn_active_uncancelled(expected_generation);
            let event = still_active.then(|| EngineEvent::CompactionCompleted {
                record: compaction_record.clone(),
            });
            self.commit_appended_record_locked(
                &mut core,
                Record::Compaction(compaction_record),
                event,
            );
            (
                core.metadata.clone(),
                still_active.then(|| projection::project_messages(&core.records)),
            )
        };

        if let Err(err) = writer.update_metadata(updated_metadata).await {
            let _ = self.emit_fenced(expected_generation, EngineEvent::Warning { error: err });
        }
        Ok(projected_messages)
    }

    async fn resolve_model_costs_best_effort(
        &self,
        keys: &[(ConnectionId, ModelId)],
    ) -> HashMap<(ConnectionId, ModelId), Option<ModelCost>> {
        let mut costs = HashMap::new();
        let Some(catalog) = &self.deps.catalog else {
            return costs;
        };
        let deadline = tokio::time::Instant::now() + REWIND_COST_LOOKUP_TIMEOUT;
        for (connection_id, model_id) in keys {
            let provider_id = self
                .deps
                .connections
                .get(connection_id)
                .and_then(|profile| profile.provider_id.clone());
            let query = ModelQuery {
                provider_id: provider_id.clone(),
                model_id: Some(model_id.clone()),
                require_tool_call: false,
            };
            let resolved = match tokio::time::timeout_at(deadline, catalog.resolve(&query)).await {
                Ok(Ok(models)) => select_resolved_model(&models, model_id, provider_id.as_ref())
                    .and_then(|resolved| resolved.model.cost),
                Ok(Err(_)) => None,
                Err(_) => break,
            };
            costs.insert((connection_id.clone(), model_id.clone()), resolved);
        }
        costs
    }
}

enum CompactionStepOutcome {
    Continue(Option<Vec<mewmal_core::ports::InputMessage>>),
    StopTurn,
}

struct GenerationParams<'a> {
    turn_id: TurnId,
    generation: u64,
    selection: &'a ModelSelection,
    api_format: ApiFormat,
    adapter: &'a Arc<dyn ApiAdapter>,
    request: &'a PreparedRequest,
    allow_tools: bool,
}

fn select_resolved_model(
    models: &[ResolvedModel],
    model_id: &ModelId,
    provider_id: Option<&ProviderId>,
) -> Option<ResolvedModel> {
    if let Some(pid) = provider_id {
        if let Some(exact) = models.iter().find(|candidate| {
            candidate.model.id == *model_id && candidate.provider_id.as_ref() == Some(pid)
        }) {
            return Some(exact.clone());
        }
        return models
            .iter()
            .find(|candidate| candidate.model.id == *model_id && candidate.provider_id.is_none())
            .cloned();
    }
    models
        .iter()
        .find(|candidate| candidate.model.id == *model_id)
        .cloned()
}

#[async_trait]
impl SessionHandle for SessionRuntime {
    fn id(&self) -> SessionId {
        self.inner.id
    }

    async fn snapshot(&self) -> Result<SessionSnapshot> {
        let core = self
            .inner
            .core
            .lock()
            .unwrap_or_else(|err| err.into_inner());
        let pending_interactions = core.interactions.pending_requests();
        let seq = core.events.current_seq();
        let system_prompt = projection::compose_system_prompt(
            core.config.system_prompt.as_deref(),
            &core.instructions,
            &[],
        );
        let active_turn = match &core.lifecycle {
            TurnLifecycle::Running(active) => Some(active.turn_id),
            TurnLifecycle::Idle | TurnLifecycle::Mutating(_) | TurnLifecycle::Closed => None,
        };

        Ok(SessionSnapshot {
            header: core.header.clone(),
            metadata: core.metadata.clone(),
            selection: core.config.selection.clone(),
            system_prompt: core.config.system_prompt.clone(),
            read_only: core.config.read_only,
            seq,
            generation: core.generation,
            active_turn,
            last_response_status: projection::last_response_status(&core.records),
            pending_interactions,
            active_processes: Vec::new(),
            total_usage: projection::compute_total_usage(&core.records),
            estimated_context_tokens: projection::estimate_context_tokens(
                &core.records,
                &system_prompt,
            ),
            records: core.records.clone(),
        })
    }

    async fn subscribe(&self, after_seq: Option<u64>) -> Result<BoxEventStream> {
        let mut core = self
            .inner
            .core
            .lock()
            .unwrap_or_else(|err| err.into_inner());
        core.events.subscribe(after_seq)
    }

    async fn submit_turn(&self, input: TurnInput) -> Result<TurnId> {
        input.validate()?;

        let mut core = self
            .inner
            .core
            .lock()
            .unwrap_or_else(|err| err.into_inner());
        match &core.lifecycle {
            TurnLifecycle::Closed => {
                return Err(EngineError::new(
                    ErrorCode::InvalidState,
                    "session is closed",
                ));
            }
            TurnLifecycle::Running(_) => {
                return Err(EngineError::new(
                    ErrorCode::Conflict,
                    "a turn is already running in this session",
                ));
            }
            TurnLifecycle::Mutating(mutation) => {
                return Err(EngineError::new(
                    ErrorCode::Conflict,
                    mutation.conflict_message(),
                ));
            }
            TurnLifecycle::Idle => {}
        }

        let Some(selection) = &core.config.selection else {
            return Err(EngineError::new(
                ErrorCode::InvalidConfiguration,
                "no model selection configured for session",
            ));
        };

        let Some(profile) = self.inner.deps.connections.get(&selection.connection_id) else {
            return Err(EngineError::new(
                ErrorCode::InvalidConfiguration,
                "unknown connection_id in model selection",
            )
            .with_detail("connection_id", selection.connection_id.as_str()));
        };

        if !profile.auto_api_format || self.inner.deps.catalog.is_none() {
            if !self
                .inner
                .deps
                .adapters
                .contains_key(&profile.default_api_format)
            {
                return Err(EngineError::new(
                    ErrorCode::UnsupportedCapability,
                    "no api adapter registered for connection api format",
                )
                .with_detail("api_format", profile.default_api_format.as_str()));
            }
        } else if self.inner.deps.adapters.is_empty() {
            return Err(EngineError::new(
                ErrorCode::UnsupportedCapability,
                "no api adapter registered",
            ));
        }

        let turn_id = TurnId::new();
        let generation = core.generation;
        let cancel = CancellationToken::new();
        let inner = Arc::clone(&self.inner);
        let task_cancel = cancel.clone();
        let task = tokio::spawn(async move {
            inner
                .run_turn(turn_id, generation, input, task_cancel)
                .await;
        });

        core.lifecycle = TurnLifecycle::Running(ActiveTurn {
            turn_id,
            generation,
            cancel,
            steer_queue: VecDeque::new(),
            task: Some(task),
        });

        Ok(turn_id)
    }

    async fn steer(&self, input: TurnInput) -> Result<()> {
        input.validate()?;

        let mut core = self
            .inner
            .core
            .lock()
            .unwrap_or_else(|err| err.into_inner());
        let (turn_id, queued_count) = match &mut core.lifecycle {
            TurnLifecycle::Running(active) if !active.cancel.is_cancelled() => {
                active.steer_queue.push_back(input);
                (active.turn_id, active.steer_queue.len())
            }
            TurnLifecycle::Idle | TurnLifecycle::Mutating(_) | TurnLifecycle::Running(_) => {
                return Err(EngineError::new(
                    ErrorCode::InvalidState,
                    "cannot steer when no turn is running",
                ));
            }
            TurnLifecycle::Closed => {
                return Err(EngineError::new(
                    ErrorCode::InvalidState,
                    "session is closed",
                ));
            }
        };
        core.events.emit(
            Some(self.inner.id),
            self.inner.deps.clock.now_ms(),
            EngineEvent::SteerQueued {
                turn_id,
                queued_count,
            },
        );
        Ok(())
    }

    async fn interrupt(&self) -> Result<()> {
        let target_turn = {
            let mut core = self
                .inner
                .core
                .lock()
                .unwrap_or_else(|err| err.into_inner());
            match &core.lifecycle {
                TurnLifecycle::Idle
                | TurnLifecycle::Mutating(
                    SessionMutation::Configuring | SessionMutation::Rewinding,
                ) => return Ok(()),
                TurnLifecycle::Mutating(SessionMutation::Compacting { cancel }) => {
                    cancel.cancel();
                    return Ok(());
                }
                TurnLifecycle::Closed => {
                    return Err(EngineError::new(
                        ErrorCode::InvalidState,
                        "session is closed",
                    ));
                }
                TurnLifecycle::Running(active) => {
                    active.cancel.cancel();
                    let turn_id = active.turn_id;
                    let generation = active.generation;
                    core.background_compaction = None;
                    core.interactions.cancel_generation(generation);
                    turn_id
                }
            }
        };

        let _writer = self.inner.writer.lock().await;
        let mut core = self
            .inner
            .core
            .lock()
            .unwrap_or_else(|err| err.into_inner());
        match &core.lifecycle {
            TurnLifecycle::Idle | TurnLifecycle::Mutating(_) => Ok(()),
            TurnLifecycle::Closed => Err(EngineError::new(
                ErrorCode::InvalidState,
                "session is closed",
            )),
            TurnLifecycle::Running(active) if active.turn_id != target_turn => Ok(()),
            TurnLifecycle::Running(_) => {
                let previous = std::mem::replace(&mut core.lifecycle, TurnLifecycle::Idle);
                let TurnLifecycle::Running(active) = previous else {
                    unreachable!("checked Running variant above");
                };
                core.generation = core.generation.saturating_add(1);
                core.background_compaction = None;
                active.cancel.cancel();
                core.interactions.cancel_generation(active.generation);
                core.events.emit(
                    Some(self.inner.id),
                    self.inner.deps.clock.now_ms(),
                    EngineEvent::TurnFinished {
                        turn_id: active.turn_id,
                        reason: TurnFinishReason::Interrupted,
                        error: None,
                    },
                );
                Ok(())
            }
        }
    }

    async fn reply_interaction(
        &self,
        interaction_id: InteractionId,
        response: InteractionResponse,
    ) -> Result<()> {
        let mut core = self
            .inner
            .core
            .lock()
            .unwrap_or_else(|err| err.into_inner());
        if matches!(core.lifecycle, TurnLifecycle::Closed) {
            return Err(EngineError::new(
                ErrorCode::InvalidState,
                "session is closed",
            ));
        }
        let generation = core.generation;
        let SessionCore {
            interactions,
            events,
            ..
        } = &mut *core;
        interactions.reply(
            interaction_id,
            response,
            generation,
            self.inner.id,
            events,
            self.inner.deps.clock.as_ref(),
        )
    }

    async fn rewind(&self, target: RewindTarget) -> Result<()> {
        let (cut, removed_models) = {
            let mut core = self
                .inner
                .core
                .lock()
                .unwrap_or_else(|err| err.into_inner());
            match &core.lifecycle {
                TurnLifecycle::Closed => {
                    return Err(EngineError::new(
                        ErrorCode::InvalidState,
                        "session is closed",
                    ));
                }
                TurnLifecycle::Running(_) => {
                    return Err(EngineError::new(
                        ErrorCode::Conflict,
                        "cannot rewind session while a turn is running",
                    ));
                }
                TurnLifecycle::Mutating(mutation) => {
                    return Err(EngineError::new(
                        ErrorCode::Conflict,
                        mutation.conflict_message(),
                    ));
                }
                TurnLifecycle::Idle => {}
            }
            let cut = history::resolve_rewind_cut(&core.records, target)?;
            if cut == core.records.len() {
                return Ok(());
            }
            core.lifecycle = TurnLifecycle::Mutating(SessionMutation::Rewinding);
            let removed_models = history::collect_usage_model_keys(&core.records[cut..]);
            (cut, removed_models)
        };

        let mut guard = MutationGuard::new(Arc::clone(&self.inner), None, None);
        let cost_lookup = self
            .inner
            .resolve_model_costs_best_effort(&removed_models)
            .await;
        let mut writer = Arc::clone(&self.inner.writer).lock_owned().await;

        let inner = Arc::clone(&self.inner);
        let (tx, rx) = tokio::sync::oneshot::channel();
        tokio::spawn(async move {
            let now = inner.deps.clock.now_ms();
            let (new_generation, new_records, new_metadata) = {
                let core = inner.core.lock().unwrap_or_else(|err| err.into_inner());
                if matches!(core.lifecycle, TurnLifecycle::Closed) {
                    drop(core);
                    drop(guard);
                    drop(writer);
                    let _ = tx.send(Err(EngineError::new(
                        ErrorCode::InvalidState,
                        "session is closed",
                    )));
                    return;
                }
                if !matches!(
                    core.lifecycle,
                    TurnLifecycle::Mutating(SessionMutation::Rewinding)
                ) {
                    drop(core);
                    drop(guard);
                    drop(writer);
                    let _ = tx.send(Err(EngineError::new(
                        ErrorCode::Conflict,
                        "session state changed before rewind commit",
                    )));
                    return;
                }
                let new_generation = core.generation.saturating_add(1);
                let archive = history::build_usage_archive(&core.records[cut..], &cost_lookup, now);
                let new_records = history::build_rewound_records(
                    &core.records,
                    cut,
                    &core.config,
                    archive,
                    new_generation,
                    now,
                );
                let mut new_metadata = core.metadata.clone();
                new_metadata.updated_at_ms = new_metadata.updated_at_ms.max(now);
                new_metadata.message_count = projection::count_messages(&new_records);
                (new_generation, new_records, new_metadata)
            };

            let replacement = match writer
                .replace(new_records.clone(), new_metadata.clone())
                .await
            {
                Ok(result) => result,
                Err(err) => {
                    drop(guard);
                    drop(writer);
                    let _ = tx.send(Err(err));
                    return;
                }
            };
            if !replacement.replaced {
                drop(guard);
                drop(writer);
                let _ = tx.send(Err(EngineError::new(
                    ErrorCode::StorageFailure,
                    "session store did not commit rewind replacement",
                )));
                return;
            }

            {
                let mut core = inner.core.lock().unwrap_or_else(|err| err.into_inner());
                core.background_compaction = None;
                core.records = new_records;
                core.metadata = new_metadata;
                core.generation = new_generation;
                core.lifecycle = TurnLifecycle::Idle;
                guard.disarm();
                let record_count = core.records.len();
                let updated_metadata = core.metadata.clone();
                let emit_now = inner.deps.clock.now_ms();
                core.events.emit(
                    Some(inner.id),
                    emit_now,
                    EngineEvent::Rewound {
                        generation: new_generation,
                        record_count,
                    },
                );
                core.events.emit(
                    Some(inner.id),
                    emit_now,
                    EngineEvent::MetadataUpdated {
                        metadata: updated_metadata,
                    },
                );
                if let Some(warning) = replacement.metadata_warning {
                    core.events.emit(
                        Some(inner.id),
                        emit_now,
                        EngineEvent::Warning { error: warning },
                    );
                }
            }
            drop(writer);
            let _ = tx.send(Ok(()));
        });

        rx.await.unwrap_or_else(|_| {
            Err(EngineError::new(
                ErrorCode::Internal,
                "session rewind task terminated unexpectedly",
            ))
        })
    }

    async fn compact(&self) -> Result<()> {
        let Some(strategy) = self.inner.deps.compaction_strategy.clone() else {
            return Err(EngineError::new(
                ErrorCode::UnsupportedCapability,
                "no compaction strategy configured",
            ));
        };

        let compact_cancel = CancellationToken::new();
        let (generation, selection, base_prompt, instructions, records_snapshot, planned_boundary) = {
            let mut core = self
                .inner
                .core
                .lock()
                .unwrap_or_else(|err| err.into_inner());
            match &core.lifecycle {
                TurnLifecycle::Closed => {
                    return Err(EngineError::new(
                        ErrorCode::InvalidState,
                        "session is closed",
                    ));
                }
                TurnLifecycle::Running(_) => {
                    return Err(EngineError::new(
                        ErrorCode::Conflict,
                        "cannot compact session while a turn is running",
                    ));
                }
                TurnLifecycle::Mutating(mutation) => {
                    return Err(EngineError::new(
                        ErrorCode::Conflict,
                        mutation.conflict_message(),
                    ));
                }
                TurnLifecycle::Idle => {}
            }

            let Some(selection) = core.config.selection.clone() else {
                return Err(EngineError::new(
                    ErrorCode::InvalidConfiguration,
                    "no model selection configured for session",
                ));
            };
            if !self
                .inner
                .deps
                .connections
                .contains_key(&selection.connection_id)
            {
                return Err(EngineError::new(
                    ErrorCode::InvalidConfiguration,
                    "unknown connection_id in model selection",
                )
                .with_detail("connection_id", selection.connection_id.as_str()));
            }
            if !history::has_compactable_records(&core.records) {
                return Ok(());
            }

            core.background_compaction = None;
            core.lifecycle = TurnLifecycle::Mutating(SessionMutation::Compacting {
                cancel: compact_cancel.clone(),
            });
            let generation = core.generation;
            let records_snapshot = core.records.clone();
            let planned_boundary = CompactionBoundary {
                covered_record_count: records_snapshot.len(),
                fingerprint: None,
            };
            core.events.emit(
                Some(self.inner.id),
                self.inner.deps.clock.now_ms(),
                EngineEvent::CompactionStarted { automatic: false },
            );
            (
                generation,
                selection,
                core.config.system_prompt.clone(),
                core.instructions.clone(),
                records_snapshot,
                planned_boundary,
            )
        };

        let mut guard = MutationGuard::new(
            Arc::clone(&self.inner),
            Some(compact_cancel.clone()),
            Some(generation),
        );
        let profile = self
            .inner
            .deps
            .connections
            .get(&selection.connection_id)
            .expect("connection_id validated above");
        let resolved_model = if let Some(catalog) = &self.inner.deps.catalog {
            let query = ModelQuery {
                provider_id: profile.provider_id.clone(),
                model_id: Some(selection.model_id.clone()),
                require_tool_call: false,
            };
            match race_cancel(&compact_cancel, catalog.resolve(&query)).await {
                None => {
                    let err = EngineError::new(ErrorCode::Cancelled, "compaction cancelled");
                    guard.finish_with_compaction_error(generation, &err);
                    return Err(err);
                }
                Some(Ok(models)) => select_resolved_model(
                    &models,
                    &selection.model_id,
                    profile.provider_id.as_ref(),
                ),
                Some(Err(err)) => {
                    guard.finish_with_compaction_error(generation, &err);
                    return Err(err);
                }
            }
        } else {
            None
        };

        let capabilities = resolved_model
            .as_ref()
            .map(|resolved| &resolved.model.capabilities);
        let api_format = profile.default_api_format.resolve(
            profile.auto_api_format,
            capabilities.and_then(|cap| cap.api_format),
        );
        let max_summary_tokens = self.inner.deps.config.max_summary_tokens;
        let system_prompt =
            projection::compose_system_prompt(base_prompt.as_deref(), &instructions, &[]);
        let project_instructions = projection::compose_system_prompt(None, &instructions, &[]);

        let input = CompactionInput {
            session_id: self.inner.id,
            selection: selection.clone(),
            system_prompt,
            instructions: project_instructions,
            records: history::project_compaction_records(
                &records_snapshot,
                planned_boundary.covered_record_count,
            ),
            boundary: planned_boundary.clone(),
            max_summary_tokens,
        };

        let wait_start = self.inner.deps.clock.now_ms();
        let mut result = match race_cancel(
            &compact_cancel,
            strategy.compact(input, compact_cancel.child_token()),
        )
        .await
        {
            None => {
                let err = EngineError::new(ErrorCode::Cancelled, "compaction cancelled");
                guard.finish_with_compaction_error(generation, &err);
                return Err(err);
            }
            Some(Ok(result)) => result,
            Some(Err(err)) => {
                guard.finish_with_compaction_error(generation, &err);
                return Err(err);
            }
        };

        let waited_ms = self.inner.deps.clock.now_ms().saturating_sub(wait_start);
        result.wait_duration_ms = result.wait_duration_ms.max(waited_ms);
        result.completed_in_background = false;

        if let Err(err) = history::validate_compaction_result(
            &records_snapshot,
            records_snapshot.len(),
            &planned_boundary,
            &result,
        ) {
            guard.finish_with_compaction_error(generation, &err);
            return Err(err);
        }

        let mut writer = Arc::clone(&self.inner.writer).lock_owned().await;
        let inner = Arc::clone(&self.inner);
        let (tx, rx) = tokio::sync::oneshot::channel();
        tokio::spawn(async move {
            {
                let core = inner.core.lock().unwrap_or_else(|err| err.into_inner());
                if matches!(core.lifecycle, TurnLifecycle::Closed) {
                    drop(core);
                    guard.disarm();
                    drop(writer);
                    let _ = tx.send(Err(EngineError::new(
                        ErrorCode::InvalidState,
                        "session is closed",
                    )));
                    return;
                }
                let still_compacting = core.generation == generation
                    && matches!(
                        &core.lifecycle,
                        TurnLifecycle::Mutating(SessionMutation::Compacting { cancel })
                            if !cancel.is_cancelled()
                    );
                if !still_compacting {
                    drop(core);
                    let err = EngineError::new(ErrorCode::Cancelled, "compaction cancelled");
                    guard.finish_with_compaction_error(generation, &err);
                    drop(writer);
                    let _ = tx.send(Err(err));
                    return;
                }
                if let Err(err) = history::validate_compaction_result(
                    &core.records,
                    records_snapshot.len(),
                    &planned_boundary,
                    &result,
                ) {
                    drop(core);
                    guard.finish_with_compaction_error(generation, &err);
                    drop(writer);
                    let _ = tx.send(Err(err));
                    return;
                }
            }

            let now = inner.deps.clock.now_ms();
            let mut attempt_committed = false;
            if let Some(usage) = result.usage {
                let attempt_record = Record::CompactionAttempt(AssistantResponse {
                    turn_id: TurnId::new(),
                    attempt: 1,
                    selection: selection.clone(),
                    api_format,
                    parts: Vec::new(),
                    status: ResponseStatus::Completed,
                    reason: None,
                    usage: Some(usage),
                    effective_service_tier: None,
                    created_at_ms: now,
                });
                if let Err(err) = writer.append(attempt_record.clone()).await {
                    guard.finish_with_compaction_error(generation, &err);
                    drop(writer);
                    let _ = tx.send(Err(err));
                    return;
                }
                let cancelled_metadata = {
                    let mut core = inner.core.lock().unwrap_or_else(|err| err.into_inner());
                    inner.commit_appended_record_locked(&mut core, attempt_record, None);
                    let still_compacting = core.generation == generation
                        && matches!(
                            &core.lifecycle,
                            TurnLifecycle::Mutating(SessionMutation::Compacting { cancel })
                                if !cancel.is_cancelled()
                        );
                    (!still_compacting).then(|| core.metadata.clone())
                };
                attempt_committed = true;
                if let Some(metadata) = cancelled_metadata {
                    let _ = writer.update_metadata(metadata).await;
                    let err = EngineError::new(ErrorCode::Cancelled, "compaction cancelled");
                    guard.finish_with_compaction_error(generation, &err);
                    drop(writer);
                    let _ = tx.send(Err(err));
                    return;
                }
            }

            let compaction_record = CompactionRecord {
                id: CompactionId::new(),
                summary: result.summary,
                boundary: result.boundary,
                wait_duration_ms: result.wait_duration_ms,
                completed_in_background: false,
                created_at_ms: now,
            };
            if let Err(err) = writer
                .append(Record::Compaction(compaction_record.clone()))
                .await
            {
                if attempt_committed {
                    let metadata = inner
                        .core
                        .lock()
                        .unwrap_or_else(|err| err.into_inner())
                        .metadata
                        .clone();
                    let _ = writer.update_metadata(metadata).await;
                }
                guard.finish_with_compaction_error(generation, &err);
                drop(writer);
                let _ = tx.send(Err(err));
                return;
            }

            let updated_metadata = {
                let mut core = inner.core.lock().unwrap_or_else(|err| err.into_inner());
                core.lifecycle = TurnLifecycle::Idle;
                guard.disarm();
                inner.commit_appended_record_locked(
                    &mut core,
                    Record::Compaction(compaction_record.clone()),
                    Some(EngineEvent::CompactionCompleted {
                        record: compaction_record,
                    }),
                );
                core.metadata.clone()
            };

            if let Err(err) = writer.update_metadata(updated_metadata).await {
                let mut core = inner.core.lock().unwrap_or_else(|err| err.into_inner());
                if !matches!(core.lifecycle, TurnLifecycle::Closed) {
                    core.events.emit(
                        Some(inner.id),
                        inner.deps.clock.now_ms(),
                        EngineEvent::Warning { error: err },
                    );
                }
            }
            drop(writer);
            let _ = tx.send(Ok(()));
        });

        rx.await.unwrap_or_else(|_| {
            Err(EngineError::new(
                ErrorCode::Internal,
                "session compaction task terminated unexpectedly",
            ))
        })
    }

    async fn configure(&self, config: SessionConfig) -> Result<()> {
        let mut writer = Arc::clone(&self.inner.writer).lock_owned().await;
        let (record_to_append, selection_changed) = {
            let mut core = self
                .inner
                .core
                .lock()
                .unwrap_or_else(|err| err.into_inner());
            match &core.lifecycle {
                TurnLifecycle::Closed => {
                    return Err(EngineError::new(
                        ErrorCode::InvalidState,
                        "session is closed",
                    ));
                }
                TurnLifecycle::Running(_) => {
                    return Err(EngineError::new(
                        ErrorCode::Conflict,
                        "cannot configure session while a turn is running",
                    ));
                }
                TurnLifecycle::Mutating(mutation) => {
                    return Err(EngineError::new(
                        ErrorCode::Conflict,
                        mutation.conflict_message(),
                    ));
                }
                TurnLifecycle::Idle => {}
            }
            let now = self.inner.deps.clock.now_ms();
            let config_changed = config.read_only != core.config.read_only
                || config.system_prompt != core.config.system_prompt;
            let selection_changed = config.selection != core.config.selection;
            let record_to_append =
                if config_changed || (selection_changed && config.selection.is_none()) {
                    let selection = if selection_changed {
                        match &config.selection {
                            Some(selection) => SelectionPatch::Set {
                                selection: selection.clone(),
                            },
                            None => SelectionPatch::Clear,
                        }
                    } else {
                        SelectionPatch::Unchanged
                    };
                    Some(Record::Config(SessionConfigChange {
                        system_prompt: config.system_prompt.clone(),
                        selection,
                        read_only: config.read_only,
                        created_at_ms: now,
                    }))
                } else if selection_changed {
                    config.selection.as_ref().map(|selection| {
                        Record::Selection(SelectionChange {
                            selection: selection.clone(),
                            created_at_ms: now,
                        })
                    })
                } else {
                    None
                };
            if record_to_append.is_some() {
                core.lifecycle = TurnLifecycle::Mutating(SessionMutation::Configuring);
            }
            (record_to_append, selection_changed)
        };

        let Some(record) = record_to_append else {
            return Ok(());
        };

        let mut guard = MutationGuard::new(Arc::clone(&self.inner), None, None);
        let inner = Arc::clone(&self.inner);
        let (tx, rx) = tokio::sync::oneshot::channel();
        tokio::spawn(async move {
            if let Err(err) = writer.append(record.clone()).await {
                drop(guard);
                drop(writer);
                let _ = tx.send(Err(err));
                return;
            }

            let updated_metadata = {
                let mut core = inner.core.lock().unwrap_or_else(|err| err.into_inner());
                core.lifecycle = TurnLifecycle::Idle;
                guard.disarm();
                core.config = config;
                let selection_event = if selection_changed {
                    core.config
                        .selection
                        .clone()
                        .map(|selection| EngineEvent::SelectionChanged { selection })
                } else {
                    None
                };
                inner.commit_appended_record_locked(&mut core, record, selection_event);
                core.metadata.clone()
            };

            if let Err(err) = writer.update_metadata(updated_metadata).await {
                let mut core = inner.core.lock().unwrap_or_else(|err| err.into_inner());
                if !matches!(core.lifecycle, TurnLifecycle::Closed) {
                    core.events.emit(
                        Some(inner.id),
                        inner.deps.clock.now_ms(),
                        EngineEvent::Warning { error: err },
                    );
                }
            }
            drop(writer);
            let _ = tx.send(Ok(()));
        });

        rx.await.unwrap_or_else(|_| {
            Err(EngineError::new(
                ErrorCode::Internal,
                "session configuration task terminated unexpectedly",
            ))
        })
    }

    async fn exec_shell(&self, _request: ShellCommandRequest) -> Result<ExecutionId> {
        Err(EngineError::new(
            ErrorCode::UnsupportedCapability,
            "exec_shell is not yet implemented",
        ))
    }

    async fn list_processes(&self) -> Result<Vec<ProcessSnapshot>> {
        Ok(Vec::new())
    }

    async fn stop_process(&self, _execution_id: &ExecutionId) -> Result<()> {
        Err(EngineError::new(
            ErrorCode::UnsupportedCapability,
            "stop_process is not yet implemented",
        ))
    }
}
