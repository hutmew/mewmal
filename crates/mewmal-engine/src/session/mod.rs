mod compaction;
mod mutations;
mod shell;
mod turn;

use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use mewmal_core::{
    ApiFormat, ApprovalAudit, BoxEventStream, CompactionBoundary, ConnectionId, EngineError,
    EngineEvent, ErrorCode, ExecutionId, InteractionId, InteractionResponse, ModelId,
    ModelSelection, ProcessSnapshot, ProviderId, Record, Result, RewindTarget, SessionConfig,
    SessionHeader, SessionId, SessionMetadata, SessionSnapshot, ShellCommandRequest, ToolExecution,
    TurnFinishReason, TurnId, TurnInput,
    ports::{
        ApiAdapter, ApprovalPolicy, CompactionResult, CompactionStrategy, ExecutionEnvironment,
        InstructionEntry, InstructionProvider, ModelCatalogSource, ResolvedModel, SessionHandle,
        SessionObserver, SessionWriter, ToolProvider,
    },
};
use tokio::sync::watch;
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

use crate::config::{Clock, ConnectionProfile, EngineConfig};
use crate::events::{EventHub, next_runtime_instance_id};
use crate::interaction::InteractionBroker;
use crate::locks::ResourceLockTable;
use crate::projection;
use shell::ProcessRegistry;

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
        if std::thread::panicking() {
            self.inner.finish_turn_if_active(
                self.turn_id,
                self.generation,
                TurnFinishReason::Failed,
                Some(EngineError::new(
                    ErrorCode::Internal,
                    "turn task terminated unexpectedly",
                )),
            );
        } else {
            self.inner.finish_turn_if_active(
                self.turn_id,
                self.generation,
                TurnFinishReason::Interrupted,
                None,
            );
        }
    }
}

struct CloseCallbackGuard<F: FnOnce(&Result<()>)>(Option<F>);

impl<F: FnOnce(&Result<()>)> CloseCallbackGuard<F> {
    fn new(callback: F) -> Self {
        Self(Some(callback))
    }

    fn run(&mut self, result: &Result<()>) {
        if let Some(callback) = self.0.take() {
            callback(result);
        }
    }
}

impl<F: FnOnce(&Result<()>)> Drop for CloseCallbackGuard<F> {
    fn drop(&mut self) {
        if let Some(callback) = self.0.take() {
            let err = Err(EngineError::new(
                ErrorCode::Internal,
                "session close finalizer terminated unexpectedly",
            ));
            callback(&err);
        }
    }
}

struct CloseWaitGuard {
    inner: Arc<SessionInner>,
    armed: bool,
}

impl CloseWaitGuard {
    fn new(inner: Arc<SessionInner>) -> Self {
        Self { inner, armed: true }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for CloseWaitGuard {
    fn drop(&mut self) {
        if self.armed {
            let mut core = self
                .inner
                .core
                .lock()
                .unwrap_or_else(|err| err.into_inner());
            core.closing_waiters = core.closing_waiters.saturating_sub(1);
        }
    }
}

async fn await_close_completion(mut rx: watch::Receiver<Option<Result<()>>>) -> Result<()> {
    rx.wait_for(Option::is_some)
        .await
        .ok()
        .and_then(|guard| guard.clone())
        .unwrap_or_else(|| {
            Err(EngineError::new(
                ErrorCode::Internal,
                "session close finalizer terminated unexpectedly",
            ))
        })
}

struct SessionCore {
    header: SessionHeader,
    metadata: SessionMetadata,
    config: SessionConfig,
    instructions: Vec<InstructionEntry>,
    records: Vec<Record>,
    generation: u64,
    history_epoch: u64,
    lifecycle: TurnLifecycle,
    closing_waiters: usize,
    next_spawn_id: u64,
    pending_spawns: Vec<(u64, CancellationToken)>,
    close_completion: Option<watch::Receiver<Option<Result<()>>>>,
    background_compaction: Option<BackgroundCompaction>,
    processes: ProcessRegistry,
    events: EventHub,
    interactions: InteractionBroker,
    observer_task: Option<JoinHandle<()>>,
}

impl SessionCore {
    fn is_turn_active(&self, expected_generation: u64) -> bool {
        self.generation == expected_generation
            && matches!(&self.lifecycle, TurnLifecycle::Running(_))
    }

    fn is_turn_active_uncancelled(&self, expected_generation: u64) -> bool {
        self.generation == expected_generation
            && matches!(
                &self.lifecycle,
                TurnLifecycle::Running(active) if !active.cancel.is_cancelled()
            )
    }

    fn is_manual_compaction_active(&self, expected_generation: u64) -> bool {
        self.generation == expected_generation
            && matches!(
                &self.lifecycle,
                TurnLifecycle::Mutating(SessionMutation::Compacting { cancel })
                    if !cancel.is_cancelled()
            )
    }

    fn register_pending_spawn(&mut self) -> (u64, CancellationToken) {
        let spawn_id = self.next_spawn_id;
        self.next_spawn_id = self.next_spawn_id.saturating_add(1);
        let cancel = CancellationToken::new();
        self.pending_spawns.push((spawn_id, cancel.clone()));
        (spawn_id, cancel)
    }

    fn remove_pending_spawn(&mut self, spawn_id: u64) {
        self.pending_spawns.retain(|(id, _)| *id != spawn_id);
    }

    fn cancel_pending_spawns(&self) {
        for (_, cancel) in &self.pending_spawns {
            cancel.cancel();
        }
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

struct SessionInner {
    id: SessionId,
    instance_id: u64,
    deps: Arc<EngineDeps>,
    writer: Arc<tokio::sync::Mutex<Option<Box<dyn SessionWriter>>>>,
    shell_launch_gate: Arc<tokio::sync::RwLock<()>>,
    core: Mutex<SessionCore>,
}

pub(crate) fn reconcile_metadata(
    header: &SessionHeader,
    stored: &SessionMetadata,
    records: &[Record],
) -> SessionMetadata {
    let mut metadata = stored.clone();
    metadata.message_count = projection::count_messages(records);
    let latest_record_ts = records
        .iter()
        .map(Record::created_at_ms)
        .fold(header.created_at_ms, u64::max);
    metadata.updated_at_ms = metadata.updated_at_ms.max(latest_record_ts);
    metadata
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
        let records = writer.records().to_vec();
        let metadata = reconcile_metadata(&header, writer.metadata(), &records);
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
                writer: Arc::new(tokio::sync::Mutex::new(Some(writer))),
                shell_launch_gate: Arc::new(tokio::sync::RwLock::new(())),
                core: Mutex::new(SessionCore {
                    header,
                    metadata,
                    config,
                    instructions,
                    records,
                    generation,
                    history_epoch: 0,
                    lifecycle: TurnLifecycle::Idle,
                    closing_waiters: 0,
                    next_spawn_id: 0,
                    pending_spawns: Vec::new(),
                    close_completion: None,
                    background_compaction: None,
                    processes: ProcessRegistry::default(),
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

    pub(crate) fn emit_warning(&self, error: EngineError) {
        let mut core = self
            .inner
            .core
            .lock()
            .unwrap_or_else(|err| err.into_inner());
        if !matches!(core.lifecycle, TurnLifecycle::Closed) {
            core.events.emit(
                Some(self.inner.id),
                self.inner.deps.clock.now_ms(),
                EngineEvent::Warning { error },
            );
        }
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

    pub(crate) fn close_completion(&self) -> Option<watch::Receiver<Option<Result<()>>>> {
        let core = self
            .inner
            .core
            .lock()
            .unwrap_or_else(|err| err.into_inner());
        core.close_completion.clone()
    }

    pub(crate) async fn close_state_and_writer(
        &self,
        on_closed: impl FnOnce(&Result<()>) + Send + 'static,
    ) -> (Result<()>, Option<JoinHandle<()>>) {
        let phase1 = {
            let mut core = self
                .inner
                .core
                .lock()
                .unwrap_or_else(|err| err.into_inner());
            if let Some(rx) = core.close_completion.clone() {
                Err(rx)
            } else {
                core.closing_waiters = core.closing_waiters.saturating_add(1);
                Ok(CloseWaitGuard::new(Arc::clone(&self.inner)))
            }
        };

        let mut close_wait_guard = match phase1 {
            Ok(guard) => guard,
            Err(rx) => {
                let result = await_close_completion(rx).await;
                on_closed(&result);
                return (result, None);
            }
        };

        let mut writer = Arc::clone(&self.inner.writer).lock_owned().await;
        let close_plan = {
            let mut core = self
                .inner
                .core
                .lock()
                .unwrap_or_else(|err| err.into_inner());
            core.closing_waiters = core.closing_waiters.saturating_sub(1);
            close_wait_guard.disarm();
            if let Some(rx) = core.close_completion.clone() {
                Err(Some(rx))
            } else if matches!(core.lifecycle, TurnLifecycle::Closed) {
                Err(None)
            } else {
                let previous = std::mem::replace(&mut core.lifecycle, TurnLifecycle::Closed);
                core.generation = core.generation.saturating_add(1);
                core.interactions.cancel_all();
                core.background_compaction = None;
                core.cancel_pending_spawns();
                let process_tasks = core.processes.drain_for_close();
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
                let (close_tx, close_rx) = watch::channel(None);
                core.close_completion = Some(close_rx.clone());
                Ok((
                    task,
                    core.observer_task.take(),
                    process_tasks,
                    close_tx,
                    close_rx,
                ))
            }
        };

        let (active_task, observer_task, process_tasks, close_tx, close_rx) = match close_plan {
            Ok(plan) => plan,
            Err(Some(rx)) => {
                drop(writer);
                let result = await_close_completion(rx).await;
                on_closed(&result);
                return (result, None);
            }
            Err(None) => {
                drop(writer);
                let result = Ok(());
                on_closed(&result);
                return (result, None);
            }
        };

        if let Some(handle) = active_task {
            handle.abort();
        }
        tokio::spawn(async move {
            let mut on_closed_guard = CloseCallbackGuard::new(on_closed);
            let flush_result = match writer.take() {
                Some(mut owned_writer) => {
                    let result = owned_writer.flush().await;
                    drop(owned_writer);
                    result
                }
                None => Ok(()),
            };
            drop(writer);
            let process_close_result = shell::await_closed_processes(process_tasks).await;
            let result = flush_result.and(process_close_result);
            on_closed_guard.run(&result);
            let _ = close_tx.send(Some(result));
        });

        let result = await_close_completion(close_rx).await;
        (result, observer_task)
    }

    pub(crate) async fn finish_close_observers(observer_task: Option<JoinHandle<()>>) {
        if let Some(handle) = observer_task
            && tokio::task::try_id() != Some(handle.id())
        {
            let _ = handle.await;
        }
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

    fn emit_fenced_with_cancel(
        &self,
        expected_generation: u64,
        event: EngineEvent,
        cancel: &CancellationToken,
    ) -> bool {
        let mut core = self.core.lock().unwrap_or_else(|err| err.into_inner());
        if cancel.is_cancelled() || !core.is_turn_active_uncancelled(expected_generation) {
            return false;
        }
        core.events
            .emit(Some(self.id), self.deps.clock.now_ms(), event);
        true
    }

    fn cancel_batch_fenced(&self, expected_generation: u64, cancel: &CancellationToken) {
        let mut core = self.core.lock().unwrap_or_else(|err| err.into_inner());
        cancel.cancel();
        if core.is_turn_active_uncancelled(expected_generation) {
            let SessionCore {
                interactions,
                events,
                ..
            } = &mut *core;
            interactions.cancel_generation_with_events(
                expected_generation,
                self.id,
                events,
                self.deps.clock.as_ref(),
            );
        }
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

    fn drain_steer_or_finish(
        &self,
        turn_id: TurnId,
        expected_generation: u64,
        reason: TurnFinishReason,
        error: Option<EngineError>,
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
                        reason,
                        error,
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
        let mut writer_guard = self.writer.lock().await;
        {
            let core = self.core.lock().unwrap_or_else(|err| err.into_inner());
            if !core.is_turn_active_uncancelled(expected_generation) {
                return Ok(false);
            }
        }
        let Some(writer) = writer_guard.as_deref_mut() else {
            return Ok(false);
        };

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
        let mut writer_guard = self.writer.lock().await;
        {
            let core = self.core.lock().unwrap_or_else(|err| err.into_inner());
            if !core.is_turn_active_uncancelled(expected_generation) {
                return Ok(false);
            }
        }
        let Some(writer) = writer_guard.as_deref_mut() else {
            return Ok(false);
        };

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
            active_processes: core.processes.snapshots(),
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
        let now = self.inner.deps.clock.now_ms();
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
        core.events.emit(
            Some(self.inner.id),
            now,
            EngineEvent::TurnStarted { turn_id },
        );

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
                    core.background_compaction = None;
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
        if matches!(&core.lifecycle, TurnLifecycle::Running(active) if active.cancel.is_cancelled())
        {
            return Err(EngineError::new(
                ErrorCode::InvalidState,
                "turn is being interrupted",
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
        self.rewind_session(target).await
    }

    async fn compact(&self) -> Result<()> {
        self.compact_session().await
    }

    async fn configure(&self, config: SessionConfig) -> Result<()> {
        self.configure_session(config).await
    }

    async fn exec_shell(&self, request: ShellCommandRequest) -> Result<ExecutionId> {
        self.exec_shell_session(request).await
    }

    async fn list_processes(&self) -> Result<Vec<ProcessSnapshot>> {
        self.list_processes_session().await
    }

    async fn stop_process(&self, execution_id: &ExecutionId) -> Result<()> {
        self.stop_process_session(execution_id).await
    }
}

#[cfg(test)]
mod tests {
    use mewmal_core::{
        AskUserOption, AskUserOutcome, AskUserPrompt, AskUserQuestion, InteractionKind, OptionId,
        QuestionId, record::RECORD_FORMAT_VERSION,
    };

    use crate::config::{ManualApprovalPolicy, NoopExecutionEnvironment, SystemClock};

    use super::*;

    fn test_session_inner(generation: u64, turn_cancel: CancellationToken) -> Arc<SessionInner> {
        let id = SessionId::new();
        let instance_id = next_runtime_instance_id();
        let deps = Arc::new(EngineDeps {
            config: EngineConfig::default(),
            connections: HashMap::new(),
            adapters: HashMap::new(),
            tool_providers: Vec::new(),
            approval_policy: Arc::new(ManualApprovalPolicy),
            execution_env: Arc::new(NoopExecutionEnvironment),
            catalog: None,
            instruction_provider: None,
            compaction_strategy: None,
            observers: Vec::new(),
            clock: Arc::new(SystemClock),
            locks: Arc::new(ResourceLockTable::default()),
        });
        let (events, observer_task) = EventHub::new(id, instance_id, 64, Vec::new());
        Arc::new(SessionInner {
            id,
            instance_id,
            deps,
            writer: Arc::new(tokio::sync::Mutex::new(None)),
            shell_launch_gate: Arc::new(tokio::sync::RwLock::new(())),
            core: Mutex::new(SessionCore {
                header: SessionHeader {
                    id,
                    cwd: PathBuf::from("/workspace"),
                    parent_session_id: None,
                    created_at_ms: 1,
                    version: RECORD_FORMAT_VERSION,
                },
                metadata: SessionMetadata {
                    title: None,
                    message_count: 0,
                    updated_at_ms: 1,
                    extra: serde_json::Map::new(),
                },
                config: SessionConfig::default(),
                instructions: Vec::new(),
                records: Vec::new(),
                generation,
                history_epoch: 0,
                lifecycle: TurnLifecycle::Running(ActiveTurn {
                    turn_id: TurnId::new(),
                    generation,
                    cancel: turn_cancel,
                    steer_queue: VecDeque::new(),
                    task: None,
                }),
                closing_waiters: 0,
                next_spawn_id: 0,
                pending_spawns: Vec::new(),
                close_completion: None,
                background_compaction: None,
                processes: ProcessRegistry::default(),
                events,
                interactions: InteractionBroker::default(),
                observer_task,
            }),
        })
    }

    fn sample_ask_kind() -> InteractionKind {
        InteractionKind::AskUser(AskUserPrompt {
            questions: vec![AskUserQuestion {
                id: QuestionId::parse("q1").unwrap(),
                question: "proceed?".into(),
                options: vec![AskUserOption {
                    id: OptionId::parse("yes").unwrap(),
                    label: "Yes".into(),
                    description: String::new(),
                }],
                multi_select: false,
            }],
        })
    }

    #[test]
    fn cancel_batch_fenced_sweeps_pending_interaction_before_waiter_drop_and_preserves_interrupt_semantics()
     {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let turn_cancel = CancellationToken::new();
            let inner = test_session_inner(1, turn_cancel.clone());
            let handle = SessionRuntime {
                inner: Arc::clone(&inner),
            };
            let mut stream = handle.subscribe(None).await.unwrap();

            let (ask_id, _alive_rx) = {
                let mut core = inner.core.lock().unwrap();
                let SessionCore {
                    interactions,
                    events,
                    ..
                } = &mut *core;
                interactions.register(
                    sample_ask_kind(),
                    1,
                    inner.id,
                    events,
                    inner.deps.clock.as_ref(),
                )
            };

            let batch_cancel = turn_cancel.child_token();
            inner.cancel_batch_fenced(1, &batch_cancel);

            let late_err = handle
                .reply_interaction(
                    ask_id,
                    InteractionResponse::AskUser(AskUserOutcome::Cancelled),
                )
                .await
                .unwrap_err();
            assert_eq!(late_err.code, ErrorCode::NotFound);
            assert!(
                handle
                    .snapshot()
                    .await
                    .unwrap()
                    .pending_interactions
                    .is_empty()
            );

            let mut cancelled_events = 0usize;
            let mut poll_cx = std::task::Context::from_waker(std::task::Waker::noop());
            while let std::task::Poll::Ready(Some(env)) =
                futures_core::Stream::poll_next(stream.as_mut(), &mut poll_cx)
            {
                if matches!(env.event, EngineEvent::InteractionCancelled { id } if id == ask_id) {
                    cancelled_events += 1;
                }
            }
            assert_eq!(cancelled_events, 1);

            let seq_after_sweep = inner.core.lock().unwrap().events.current_seq();
            {
                let mut core = inner.core.lock().unwrap();
                let SessionCore {
                    interactions,
                    events,
                    ..
                } = &mut *core;
                assert!(!interactions.cancel_interaction(
                    ask_id,
                    inner.id,
                    events,
                    inner.deps.clock.as_ref(),
                ));
            }
            assert_eq!(
                inner.core.lock().unwrap().events.current_seq(),
                seq_after_sweep
            );

            let (won_id, won_rx) = {
                let mut core = inner.core.lock().unwrap();
                let SessionCore {
                    interactions,
                    events,
                    ..
                } = &mut *core;
                interactions.register(
                    sample_ask_kind(),
                    1,
                    inner.id,
                    events,
                    inner.deps.clock.as_ref(),
                )
            };
            handle
                .reply_interaction(
                    won_id,
                    InteractionResponse::AskUser(AskUserOutcome::Cancelled),
                )
                .await
                .unwrap();
            assert!(matches!(
                won_rx.await.unwrap(),
                InteractionResponse::AskUser(AskUserOutcome::Cancelled)
            ));
            let seq_after_reply = inner.core.lock().unwrap().events.current_seq();
            inner.cancel_batch_fenced(1, &turn_cancel.child_token());
            assert_eq!(
                inner.core.lock().unwrap().events.current_seq(),
                seq_after_reply
            );

            let (bug11_id, _bug11_rx) = {
                let mut core = inner.core.lock().unwrap();
                let SessionCore {
                    interactions,
                    events,
                    ..
                } = &mut *core;
                interactions.register(
                    sample_ask_kind(),
                    1,
                    inner.id,
                    events,
                    inner.deps.clock.as_ref(),
                )
            };
            let seq_before_interrupt_sweep = inner.core.lock().unwrap().events.current_seq();
            turn_cancel.cancel();
            inner.cancel_batch_fenced(1, &turn_cancel.child_token());
            assert_eq!(
                inner.core.lock().unwrap().events.current_seq(),
                seq_before_interrupt_sweep
            );
            let pending = handle.snapshot().await.unwrap().pending_interactions;
            assert_eq!(pending.len(), 1);
            assert_eq!(pending[0].id, bug11_id);
        });
    }
}
