use std::collections::{BTreeSet, HashMap, HashSet};
use std::future::Future;
use std::pin::pin;
use std::sync::Arc;
use std::task::Poll;

use async_trait::async_trait;
use mewmal_core::{
    ApprovalAudit, AskUserOutcome, AskUserPrompt, CallId, ContentPart, EngineError, EngineEvent,
    ErrorCode, InteractionKind, InteractionResponse, Record, Result, ToolApprovalDecision,
    ToolCall, ToolExecution, ToolResult, ToolStatus, TurnId,
    ports::{
        ApprovalContext, ApprovalDecision, ApprovalPolicy, PreparedToolCall, ResourceLock, Tool,
        ToolContext, ToolDefinition, ToolExecutionSink, ToolProvider,
    },
};
use serde_json::{Map, Value};
use tokio::sync::{mpsc, oneshot, watch};
use tokio::task::JoinSet;
use tokio_util::sync::CancellationToken;

use crate::config::Clock;
use crate::locks::ResourceLockTable;
use crate::projection;
use crate::race_cancel;

#[async_trait]
pub(crate) trait ToolRuntimeBridge: Send + Sync {
    fn emit_event(&self, event: EngineEvent, cancel: &CancellationToken) -> bool;

    fn cancel_batch(&self, cancel: &CancellationToken);

    async fn request_interaction(
        &self,
        kind: InteractionKind,
        cancel: &CancellationToken,
    ) -> Result<InteractionResponse>;

    async fn persist_approval_audit(&self, audit: ApprovalAudit) -> Result<bool>;

    async fn persist_tool_outcome(
        &self,
        audit: Option<ApprovalAudit>,
        execution: ToolExecution,
    ) -> Result<bool>;
}

pub(crate) struct CollectedTools {
    pub definitions: Vec<ToolDefinition>,
    pub owners: HashMap<String, Arc<dyn ToolProvider>>,
    pub warnings: Vec<EngineError>,
}

pub(crate) struct ToolBatchContext {
    pub advertised_tools: HashMap<String, Arc<dyn ToolProvider>>,
    pub approval_policy: Arc<dyn ApprovalPolicy>,
    pub locks: Arc<ResourceLockTable>,
    pub tool_ctx: ToolContext,
    pub project_instructions: Arc<str>,
    pub history_snapshot: Arc<[Record]>,
    pub clock: Arc<dyn Clock>,
    pub bridge: Arc<dyn ToolRuntimeBridge>,
    pub cancel: CancellationToken,
}

struct CompletedToolCall {
    audit: Option<ApprovalAudit>,
    execution: ToolExecution,
    completion: Option<CompletionSignal>,
}

pub(crate) enum BatchOutcome {
    Completed,
    Cancelled,
    Failed(EngineError),
}

enum SingleCallOutcome {
    Completed(Box<CompletedToolCall>),
    PredecessorFailed,
    Cancelled,
}

enum PredecessorWait {
    Ready,
    PredecessorFailed,
    Cancelled,
}

struct FencedToolExecutionSink {
    turn_id: TurnId,
    bridge: Arc<dyn ToolRuntimeBridge>,
    cancel: CancellationToken,
}

#[async_trait]
impl ToolExecutionSink for FencedToolExecutionSink {
    fn emit_output(&self, call_id: &CallId, chunk: String) {
        let _ = self.bridge.emit_event(
            EngineEvent::ToolOutput {
                turn_id: self.turn_id,
                call_id: call_id.clone(),
                output: chunk,
            },
            &self.cancel,
        );
    }

    async fn ask_user(&self, prompt: AskUserPrompt) -> Result<AskUserOutcome> {
        prompt.validate()?;
        if self.cancel.is_cancelled() {
            return Err(EngineError::new(
                ErrorCode::Cancelled,
                "interaction cancelled",
            ));
        }
        let response = self
            .bridge
            .request_interaction(InteractionKind::AskUser(prompt), &self.cancel)
            .await?;
        match response {
            InteractionResponse::AskUser(outcome) => Ok(outcome),
            _ => Err(EngineError::new(
                ErrorCode::ProtocolError,
                "unexpected interaction response kind for ask_user",
            )),
        }
    }

    async fn request_custom(&self, name: String, payload: Value) -> Result<Value> {
        if name.trim().is_empty() {
            return Err(EngineError::new(
                ErrorCode::InvalidInput,
                "custom interaction name must not be blank",
            ));
        }
        if self.cancel.is_cancelled() {
            return Err(EngineError::new(
                ErrorCode::Cancelled,
                "interaction cancelled",
            ));
        }
        let response = self
            .bridge
            .request_interaction(InteractionKind::Custom { name, payload }, &self.cancel)
            .await?;
        match response {
            InteractionResponse::Custom { payload } => Ok(payload),
            _ => Err(EngineError::new(
                ErrorCode::ProtocolError,
                "unexpected interaction response kind for custom interaction",
            )),
        }
    }
}

pub(crate) async fn collect_tool_definitions(
    providers: &[Arc<dyn ToolProvider>],
    ctx: &ToolContext,
) -> Result<CollectedTools> {
    let mut owners: HashMap<String, Arc<dyn ToolProvider>> = HashMap::new();
    let mut definitions = Vec::new();
    let mut warnings = Vec::new();
    for provider in providers {
        for def in provider.definitions(ctx).await? {
            if let Some(existing) = owners.get(&def.name) {
                warnings.push(
                    EngineError::new(
                        ErrorCode::Conflict,
                        format!(
                            "duplicate tool '{}' from provider '{}' ignored; keeping provider '{}'",
                            def.name,
                            provider.name(),
                            existing.name(),
                        ),
                    )
                    .with_detail("tool_name", def.name.clone())
                    .with_detail("existing_provider", existing.name())
                    .with_detail("shadowed_provider", provider.name()),
                );
            } else {
                owners.insert(def.name.clone(), Arc::clone(provider));
                definitions.push(def);
            }
        }
    }
    Ok(CollectedTools {
        definitions,
        owners,
        warnings,
    })
}

pub(crate) async fn collect_tool_instructions(
    providers: &[Arc<dyn ToolProvider>],
    ctx: &ToolContext,
) -> Result<Vec<String>> {
    let mut instructions = Vec::new();
    for provider in providers {
        if let Some(text) = provider.instructions(ctx).await?
            && !text.trim().is_empty()
        {
            instructions.push(text);
        }
    }
    Ok(instructions)
}

async fn resolve_advertised_tool(
    advertised_tools: &HashMap<String, Arc<dyn ToolProvider>>,
    name: &str,
    ctx: &ToolContext,
) -> Result<Option<Arc<dyn Tool>>> {
    let Some(provider) = advertised_tools.get(name) else {
        return Ok(None);
    };
    provider.resolve(name, ctx).await
}

struct ApprovalPersistRequest {
    audit: ApprovalAudit,
    reply: oneshot::Sender<()>,
}

enum BatchEvent {
    Cancelled,
    Approval(ApprovalPersistRequest),
    TaskFinished(std::result::Result<SingleCallOutcome, tokio::task::JoinError>),
    AllTasksDone,
}

struct BatchCancelGuard(Option<(Arc<dyn ToolRuntimeBridge>, CancellationToken)>);

impl BatchCancelGuard {
    fn new(bridge: Arc<dyn ToolRuntimeBridge>, cancel: CancellationToken) -> Self {
        Self(Some((bridge, cancel)))
    }

    fn disarm(&mut self) {
        self.0 = None;
    }
}

impl Drop for BatchCancelGuard {
    fn drop(&mut self) {
        if let Some((bridge, cancel)) = self.0.take() {
            bridge.cancel_batch(&cancel);
        }
    }
}

async fn catch_unwind_future<F, T>(fut: F) -> std::result::Result<T, ()>
where
    F: Future<Output = T>,
{
    let mut fut = Box::pin(fut);
    let outcome = std::future::poll_fn(|cx| {
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| fut.as_mut().poll(cx))) {
            Ok(Poll::Pending) => Poll::Pending,
            Ok(Poll::Ready(value)) => Poll::Ready(Ok(value)),
            Err(_) => Poll::Ready(Err(())),
        }
    })
    .await;
    if std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || drop(fut))).is_err() {
        return Err(());
    }
    outcome
}

async fn abort_and_drain_batch(
    bridge: &dyn ToolRuntimeBridge,
    batch_cancel: &CancellationToken,
    join_set: &mut JoinSet<SingleCallOutcome>,
) {
    bridge.cancel_batch(batch_cancel);
    join_set.abort_all();
    while join_set.join_next().await.is_some() {}
}

async fn abort_and_drain_batch_on_failure(
    batch_cancel: &CancellationToken,
    join_set: &mut JoinSet<SingleCallOutcome>,
    ctx: &ToolBatchContext,
    turn_cancel: &CancellationToken,
) -> bool {
    ctx.bridge.cancel_batch(batch_cancel);
    join_set.abort_all();
    let mut not_cancelled = true;
    while let Some(res) = join_set.join_next().await {
        if not_cancelled
            && !turn_cancel.is_cancelled()
            && let Ok(SingleCallOutcome::Completed(item)) = res
        {
            let CompletedToolCall {
                audit,
                execution,
                completion,
            } = *item;
            drop(completion);
            match catch_unwind_future(ctx.bridge.persist_tool_outcome(audit, execution)).await {
                Ok(Ok(true)) => {}
                Ok(Ok(false)) => not_cancelled = false,
                Ok(Err(_)) | Err(()) => {}
            }
        }
    }
    not_cancelled && !turn_cancel.is_cancelled()
}

enum PreparedSlot {
    EarlyCompleted(Box<CompletedToolCall>),
    ReadOnlyDenied {
        locks: Vec<ResourceLock>,
        item: Box<CompletedToolCall>,
    },
    Ready {
        tool: Arc<dyn Tool>,
        prepared: Box<PreparedToolCall>,
    },
}

enum Phase2Call {
    ReadOnlyDenied {
        locks: Vec<ResourceLock>,
        item: Box<CompletedToolCall>,
    },
    Ready {
        tool: Arc<dyn Tool>,
        prepared: Box<PreparedToolCall>,
    },
}

enum PrepareTaskOutcome {
    Prepared { index: usize, slot: PreparedSlot },
    Cancelled,
}

enum PrepareEvent {
    Cancelled,
    TaskFinished(std::result::Result<PrepareTaskOutcome, tokio::task::JoinError>),
    AllTasksDone,
}

struct CompletionSignal {
    tx: watch::Sender<bool>,
}

impl CompletionSignal {
    fn new() -> (Self, watch::Receiver<bool>) {
        let (tx, rx) = watch::channel(false);
        (Self { tx }, rx)
    }

    fn complete(self) {
        let _ = self.tx.send(true);
    }
}

struct LockOrderGate {
    predecessors: Vec<watch::Receiver<bool>>,
    completion: CompletionSignal,
}

fn build_lock_order_gates(prepared_locks: &[&[ResourceLock]]) -> Vec<LockOrderGate> {
    let mut last_by_lock: HashMap<ResourceLock, (usize, watch::Receiver<bool>)> = HashMap::new();
    let mut gates = Vec::with_capacity(prepared_locks.len());
    for (idx, locks) in prepared_locks.iter().enumerate() {
        let (completion, done_rx) = CompletionSignal::new();
        let mut predecessors = Vec::new();
        let mut seen_in_call = BTreeSet::new();
        let mut seen_predecessors = HashSet::new();
        for lock in *locks {
            if seen_in_call.insert(lock.clone()) {
                if let Some((prev_idx, prev)) = last_by_lock.get(lock)
                    && seen_predecessors.insert(*prev_idx)
                {
                    predecessors.push(prev.clone());
                }
                last_by_lock.insert(lock.clone(), (idx, done_rx.clone()));
            }
        }
        gates.push(LockOrderGate {
            predecessors,
            completion,
        });
    }
    gates
}

async fn wait_for_predecessors(
    predecessors: &mut [watch::Receiver<bool>],
    cancel: &CancellationToken,
) -> PredecessorWait {
    for rx in predecessors {
        if *rx.borrow() {
            continue;
        }
        match race_cancel(cancel, rx.wait_for(|done| *done)).await {
            Some(Ok(_)) => {}
            Some(Err(_)) => {
                if cancel.is_cancelled() {
                    return PredecessorWait::Cancelled;
                }
                return PredecessorWait::PredecessorFailed;
            }
            None => return PredecessorWait::Cancelled,
        }
    }
    if cancel.is_cancelled() {
        PredecessorWait::Cancelled
    } else {
        PredecessorWait::Ready
    }
}

async fn abort_and_drain_prepare(
    bridge: &dyn ToolRuntimeBridge,
    batch_cancel: &CancellationToken,
    prepare_set: &mut JoinSet<PrepareTaskOutcome>,
) {
    bridge.cancel_batch(batch_cancel);
    prepare_set.abort_all();
    while prepare_set.join_next().await.is_some() {}
}

async fn prepare_tool_batch(
    calls: Vec<ToolCall>,
    turn_cancel: &CancellationToken,
    batch_cancel: &CancellationToken,
    ctx: &Arc<ToolBatchContext>,
    prepare_set: &mut JoinSet<PrepareTaskOutcome>,
) -> std::result::Result<Vec<PreparedSlot>, BatchOutcome> {
    let call_count = calls.len();
    for (index, call) in calls.into_iter().enumerate() {
        let shared = Arc::clone(ctx);
        prepare_set.spawn(async move { prepare_single_call(index, call, shared).await });
    }

    let mut slots: Vec<Option<PreparedSlot>> = (0..call_count).map(|_| None).collect();
    loop {
        let next_event = {
            let mut cancelled = pin!(turn_cancel.cancelled());
            std::future::poll_fn(|cx| {
                if turn_cancel.is_cancelled() || cancelled.as_mut().poll(cx).is_ready() {
                    return Poll::Ready(PrepareEvent::Cancelled);
                }
                match prepare_set.poll_join_next(cx) {
                    Poll::Ready(Some(outcome)) => {
                        return Poll::Ready(PrepareEvent::TaskFinished(outcome));
                    }
                    Poll::Ready(None) => return Poll::Ready(PrepareEvent::AllTasksDone),
                    Poll::Pending => {}
                }
                Poll::Pending
            })
            .await
        };

        match next_event {
            PrepareEvent::Cancelled => {
                abort_and_drain_prepare(ctx.bridge.as_ref(), batch_cancel, prepare_set).await;
                return Err(BatchOutcome::Cancelled);
            }
            PrepareEvent::AllTasksDone => break,
            PrepareEvent::TaskFinished(Ok(PrepareTaskOutcome::Prepared { index, slot })) => {
                slots[index] = Some(slot);
            }
            PrepareEvent::TaskFinished(Ok(PrepareTaskOutcome::Cancelled)) => {
                abort_and_drain_prepare(ctx.bridge.as_ref(), batch_cancel, prepare_set).await;
                return Err(BatchOutcome::Cancelled);
            }
            PrepareEvent::TaskFinished(Err(join_err)) => {
                abort_and_drain_prepare(ctx.bridge.as_ref(), batch_cancel, prepare_set).await;
                if turn_cancel.is_cancelled() {
                    return Err(BatchOutcome::Cancelled);
                }
                return Err(BatchOutcome::Failed(EngineError::new(
                    ErrorCode::Internal,
                    format!("tool prepare task failed unexpectedly: {join_err}"),
                )));
            }
        }
    }

    if turn_cancel.is_cancelled() {
        return Err(BatchOutcome::Cancelled);
    }

    Ok(slots.into_iter().flatten().collect())
}

#[allow(clippy::too_many_arguments)]
async fn drive_tool_batch(
    calls: Vec<ToolCall>,
    turn_cancel: &CancellationToken,
    batch_cancel: &CancellationToken,
    ctx: &Arc<ToolBatchContext>,
    approval_tx: mpsc::Sender<ApprovalPersistRequest>,
    approval_rx: &mut mpsc::Receiver<ApprovalPersistRequest>,
    prepare_set: &mut JoinSet<PrepareTaskOutcome>,
    join_set: &mut JoinSet<SingleCallOutcome>,
) -> BatchOutcome {
    let slots = match prepare_tool_batch(calls, turn_cancel, batch_cancel, ctx, prepare_set).await {
        Ok(slots) => slots,
        Err(outcome) => return outcome,
    };

    let mut phase2_calls = Vec::new();
    for slot in slots {
        match slot {
            PreparedSlot::EarlyCompleted(item) => {
                let CompletedToolCall {
                    audit, execution, ..
                } = *item;
                match ctx.bridge.persist_tool_outcome(audit, execution).await {
                    Ok(true) => {}
                    Ok(false) => return BatchOutcome::Cancelled,
                    Err(err) => {
                        if turn_cancel.is_cancelled() {
                            return BatchOutcome::Cancelled;
                        }
                        return BatchOutcome::Failed(err);
                    }
                }
            }
            PreparedSlot::ReadOnlyDenied { locks, item } => {
                phase2_calls.push(Phase2Call::ReadOnlyDenied { locks, item });
            }
            PreparedSlot::Ready { tool, prepared } => {
                phase2_calls.push(Phase2Call::Ready { tool, prepared });
            }
        }
    }

    if turn_cancel.is_cancelled() {
        return BatchOutcome::Cancelled;
    }

    for entry in &phase2_calls {
        if let Phase2Call::Ready { prepared, .. } = entry
            && !ctx.bridge.emit_event(
                EngineEvent::ToolPrepared {
                    turn_id: ctx.tool_ctx.turn_id,
                    call: prepared.call.clone(),
                },
                &ctx.cancel,
            )
        {
            return BatchOutcome::Cancelled;
        }
    }

    let lock_slices: Vec<&[ResourceLock]> = phase2_calls
        .iter()
        .map(|entry| match entry {
            Phase2Call::ReadOnlyDenied { locks, .. } => locks.as_slice(),
            Phase2Call::Ready { prepared, .. } => prepared.locks.as_slice(),
        })
        .collect();
    let gates = build_lock_order_gates(&lock_slices);

    for (entry, gate) in phase2_calls.into_iter().zip(gates) {
        let shared = Arc::clone(ctx);
        match entry {
            Phase2Call::ReadOnlyDenied { item, .. } => {
                join_set.spawn(async move { execute_read_only_denied(item, gate, shared).await });
            }
            Phase2Call::Ready { tool, prepared } => {
                let tx = approval_tx.clone();
                join_set.spawn(async move {
                    execute_prepared_call(tool, prepared, gate, shared, tx).await
                });
            }
        }
    }
    drop(approval_tx);

    let mut saw_predecessor_failed = false;
    loop {
        let next_event = {
            let mut cancelled = pin!(turn_cancel.cancelled());
            std::future::poll_fn(|cx| {
                if turn_cancel.is_cancelled() || cancelled.as_mut().poll(cx).is_ready() {
                    return Poll::Ready(BatchEvent::Cancelled);
                }
                match join_set.poll_join_next(cx) {
                    Poll::Ready(Some(outcome)) => {
                        return Poll::Ready(BatchEvent::TaskFinished(outcome));
                    }
                    Poll::Ready(None) => return Poll::Ready(BatchEvent::AllTasksDone),
                    Poll::Pending => {}
                }
                if let Poll::Ready(Some(req)) = approval_rx.poll_recv(cx) {
                    return Poll::Ready(BatchEvent::Approval(req));
                }
                Poll::Pending
            })
            .await
        };

        match next_event {
            BatchEvent::Cancelled => {
                abort_and_drain_batch(ctx.bridge.as_ref(), batch_cancel, join_set).await;
                return BatchOutcome::Cancelled;
            }
            BatchEvent::AllTasksDone => break,
            BatchEvent::Approval(req) => match ctx.bridge.persist_approval_audit(req.audit).await {
                Ok(true) => {
                    let _ = req.reply.send(());
                }
                Ok(false) => {
                    abort_and_drain_batch(ctx.bridge.as_ref(), batch_cancel, join_set).await;
                    return BatchOutcome::Cancelled;
                }
                Err(err) => {
                    ctx.bridge.cancel_batch(batch_cancel);
                    drop(req.reply);
                    if !abort_and_drain_batch_on_failure(batch_cancel, join_set, ctx, turn_cancel)
                        .await
                    {
                        return BatchOutcome::Cancelled;
                    }
                    return BatchOutcome::Failed(err);
                }
            },
            BatchEvent::TaskFinished(Ok(SingleCallOutcome::Completed(item))) => {
                let CompletedToolCall {
                    audit,
                    execution,
                    completion,
                } = *item;
                match ctx.bridge.persist_tool_outcome(audit, execution).await {
                    Ok(true) => {
                        if let Some(completion) = completion {
                            completion.complete();
                        }
                    }
                    Ok(false) => {
                        drop(completion);
                        abort_and_drain_batch(ctx.bridge.as_ref(), batch_cancel, join_set).await;
                        return BatchOutcome::Cancelled;
                    }
                    Err(err) => {
                        drop(completion);
                        if !abort_and_drain_batch_on_failure(
                            batch_cancel,
                            join_set,
                            ctx,
                            turn_cancel,
                        )
                        .await
                        {
                            return BatchOutcome::Cancelled;
                        }
                        return BatchOutcome::Failed(err);
                    }
                }
            }
            BatchEvent::TaskFinished(Ok(SingleCallOutcome::PredecessorFailed)) => {
                if turn_cancel.is_cancelled() {
                    abort_and_drain_batch(ctx.bridge.as_ref(), batch_cancel, join_set).await;
                    return BatchOutcome::Cancelled;
                }
                saw_predecessor_failed = true;
            }
            BatchEvent::TaskFinished(Ok(SingleCallOutcome::Cancelled)) => {
                abort_and_drain_batch(ctx.bridge.as_ref(), batch_cancel, join_set).await;
                return BatchOutcome::Cancelled;
            }
            BatchEvent::TaskFinished(Err(join_err)) => {
                if !abort_and_drain_batch_on_failure(batch_cancel, join_set, ctx, turn_cancel).await
                {
                    return BatchOutcome::Cancelled;
                }
                return BatchOutcome::Failed(EngineError::new(
                    ErrorCode::Internal,
                    format!("tool task failed unexpectedly: {join_err}"),
                ));
            }
        }
    }

    if turn_cancel.is_cancelled() {
        return BatchOutcome::Cancelled;
    }

    if saw_predecessor_failed {
        return BatchOutcome::Failed(EngineError::new(
            ErrorCode::Internal,
            "tool dependency aborted unexpectedly",
        ));
    }

    BatchOutcome::Completed
}

pub(crate) async fn execute_tool_batch(
    calls: Vec<ToolCall>,
    mut ctx: ToolBatchContext,
) -> BatchOutcome {
    let turn_cancel = ctx.cancel.clone();
    let batch_cancel = turn_cancel.child_token();
    ctx.cancel = batch_cancel.clone();
    let ctx = Arc::new(ctx);
    let (approval_tx, mut approval_rx) =
        mpsc::channel::<ApprovalPersistRequest>(calls.len().max(1));
    let mut prepare_set = JoinSet::new();
    let mut join_set = JoinSet::new();
    let mut batch_guard = BatchCancelGuard::new(Arc::clone(&ctx.bridge), batch_cancel.clone());

    let outcome = catch_unwind_future(drive_tool_batch(
        calls,
        &turn_cancel,
        &batch_cancel,
        &ctx,
        approval_tx,
        &mut approval_rx,
        &mut prepare_set,
        &mut join_set,
    ))
    .await;

    match outcome {
        Ok(BatchOutcome::Completed) => {
            batch_guard.disarm();
            BatchOutcome::Completed
        }
        Ok(other) => other,
        Err(()) => {
            abort_and_drain_prepare(ctx.bridge.as_ref(), &batch_cancel, &mut prepare_set).await;
            let not_cancelled =
                abort_and_drain_batch_on_failure(&batch_cancel, &mut join_set, &ctx, &turn_cancel)
                    .await;
            if !not_cancelled {
                BatchOutcome::Cancelled
            } else {
                BatchOutcome::Failed(EngineError::new(
                    ErrorCode::Internal,
                    "tool batch driver failed unexpectedly",
                ))
            }
        }
    }
}

async fn prepare_single_call(
    index: usize,
    call: ToolCall,
    ctx: Arc<ToolBatchContext>,
) -> PrepareTaskOutcome {
    if ctx.cancel.is_cancelled() {
        return PrepareTaskOutcome::Cancelled;
    }

    let tool = match race_cancel(
        &ctx.cancel,
        resolve_advertised_tool(&ctx.advertised_tools, &call.name, &ctx.tool_ctx),
    )
    .await
    {
        None => return PrepareTaskOutcome::Cancelled,
        Some(Ok(Some(tool))) => tool,
        Some(Ok(None)) => {
            let err = EngineError::new(ErrorCode::NotFound, format!("unknown tool: {}", call.name))
                .with_detail("tool_name", call.name.clone());
            return PrepareTaskOutcome::Prepared {
                index,
                slot: PreparedSlot::EarlyCompleted(Box::new(completed_error_call(
                    &ctx,
                    call,
                    None,
                    ToolStatus::Failed,
                    err,
                ))),
            };
        }
        Some(Err(err)) => {
            if ctx.cancel.is_cancelled() {
                return PrepareTaskOutcome::Cancelled;
            }
            let status = map_tool_error_status(err.code);
            return PrepareTaskOutcome::Prepared {
                index,
                slot: PreparedSlot::EarlyCompleted(Box::new(completed_error_call(
                    &ctx, call, None, status, err,
                ))),
            };
        }
    };

    let prepared = match race_cancel(&ctx.cancel, tool.prepare(&call, &ctx.tool_ctx)).await {
        None => return PrepareTaskOutcome::Cancelled,
        Some(Ok(prepared)) => prepared,
        Some(Err(err)) => {
            if ctx.cancel.is_cancelled() {
                return PrepareTaskOutcome::Cancelled;
            }
            let status = map_tool_error_status(err.code);
            return PrepareTaskOutcome::Prepared {
                index,
                slot: PreparedSlot::EarlyCompleted(Box::new(completed_error_call(
                    &ctx, call, None, status, err,
                ))),
            };
        }
    };

    if prepared.call.id != call.id || prepared.call.name != call.name {
        let err = EngineError::new(
            ErrorCode::ProtocolError,
            "tool prepare returned mismatched call id or name",
        )
        .with_detail("expected_call_id", call.id.as_str())
        .with_detail("actual_call_id", prepared.call.id.as_str())
        .with_detail("expected_tool_name", call.name.clone())
        .with_detail("actual_tool_name", prepared.call.name.clone());
        return PrepareTaskOutcome::Prepared {
            index,
            slot: PreparedSlot::EarlyCompleted(Box::new(completed_error_call(
                &ctx,
                call,
                None,
                ToolStatus::Failed,
                err,
            ))),
        };
    }

    if ctx.tool_ctx.read_only && !prepared.read_only {
        let err = EngineError::new(
            ErrorCode::ToolDenied,
            format!(
                "tool '{}' denied because session is read-only",
                prepared.call.name
            ),
        )
        .with_detail("tool_name", prepared.call.name.clone())
        .with_detail("reason", "read_only");
        return PrepareTaskOutcome::Prepared {
            index,
            slot: PreparedSlot::ReadOnlyDenied {
                locks: prepared.locks,
                item: Box::new(completed_error_call(
                    &ctx,
                    prepared.call,
                    None,
                    ToolStatus::Denied,
                    err,
                )),
            },
        };
    }

    PrepareTaskOutcome::Prepared {
        index,
        slot: PreparedSlot::Ready {
            tool,
            prepared: Box::new(prepared),
        },
    }
}

async fn execute_read_only_denied(
    mut item: Box<CompletedToolCall>,
    mut gate: LockOrderGate,
    ctx: Arc<ToolBatchContext>,
) -> SingleCallOutcome {
    if ctx.cancel.is_cancelled() {
        return SingleCallOutcome::Cancelled;
    }
    match wait_for_predecessors(&mut gate.predecessors, &ctx.cancel).await {
        PredecessorWait::Ready => {}
        PredecessorWait::PredecessorFailed => return SingleCallOutcome::PredecessorFailed,
        PredecessorWait::Cancelled => return SingleCallOutcome::Cancelled,
    }
    item.execution.created_at_ms = ctx.clock.now_ms();
    item.completion = Some(gate.completion);
    SingleCallOutcome::Completed(item)
}

async fn execute_prepared_call(
    tool: Arc<dyn Tool>,
    prepared: Box<PreparedToolCall>,
    mut gate: LockOrderGate,
    ctx: Arc<ToolBatchContext>,
    approval_tx: mpsc::Sender<ApprovalPersistRequest>,
) -> SingleCallOutcome {
    let prepared = *prepared;
    if ctx.cancel.is_cancelled() {
        return SingleCallOutcome::Cancelled;
    }

    if prepared.requires_approval {
        match evaluate_approval(&prepared, &ctx).await {
            ApprovalStep::Approved(audit) => {
                let (reply_tx, reply_rx) = oneshot::channel();
                if race_cancel(
                    &ctx.cancel,
                    approval_tx.send(ApprovalPersistRequest {
                        audit,
                        reply: reply_tx,
                    }),
                )
                .await
                .is_none_or(|res| res.is_err())
                {
                    return SingleCallOutcome::Cancelled;
                }
                if race_cancel(&ctx.cancel, reply_rx)
                    .await
                    .is_none_or(|res| res.is_err())
                {
                    return SingleCallOutcome::Cancelled;
                }
                if ctx.cancel.is_cancelled() {
                    return SingleCallOutcome::Cancelled;
                }
            }
            ApprovalStep::Denied(audit) => {
                match wait_for_predecessors(&mut gate.predecessors, &ctx.cancel).await {
                    PredecessorWait::Ready => {}
                    PredecessorWait::PredecessorFailed => {
                        return SingleCallOutcome::PredecessorFailed;
                    }
                    PredecessorWait::Cancelled => return SingleCallOutcome::Cancelled,
                }
                let execution = build_denied_execution(
                    ctx.tool_ctx.turn_id,
                    prepared.call,
                    &audit,
                    ctx.clock.now_ms(),
                );
                return SingleCallOutcome::Completed(Box::new(CompletedToolCall {
                    audit: Some(audit),
                    execution,
                    completion: Some(gate.completion),
                }));
            }
            ApprovalStep::Cancelled => return SingleCallOutcome::Cancelled,
        }
    }

    match wait_for_predecessors(&mut gate.predecessors, &ctx.cancel).await {
        PredecessorWait::Ready => {}
        PredecessorWait::PredecessorFailed => return SingleCallOutcome::PredecessorFailed,
        PredecessorWait::Cancelled => return SingleCallOutcome::Cancelled,
    }

    let guards = match ctx.locks.acquire_all(&prepared.locks, &ctx.cancel).await {
        Ok(guards) => guards,
        Err(_) => return SingleCallOutcome::Cancelled,
    };

    let call_for_record = prepared.call.clone();
    let sink = FencedToolExecutionSink {
        turn_id: ctx.tool_ctx.turn_id,
        bridge: Arc::clone(&ctx.bridge),
        cancel: ctx.cancel.clone(),
    };

    let exec_result = race_cancel(
        &ctx.cancel,
        tool.execute(prepared, &ctx.tool_ctx, &sink, ctx.cancel.child_token()),
    )
    .await;

    drop(guards);

    match exec_result {
        None => SingleCallOutcome::Cancelled,
        Some(Ok(output)) => {
            if ctx.cancel.is_cancelled() {
                return SingleCallOutcome::Cancelled;
            }
            let execution = ToolExecution {
                turn_id: ctx.tool_ctx.turn_id,
                result: ToolResult {
                    call_id: call_for_record.id.clone(),
                    tool_name: call_for_record.name.clone(),
                    status: output.status,
                    content: output.content,
                    metadata: output.metadata,
                },
                call: call_for_record,
                created_at_ms: ctx.clock.now_ms(),
            };
            SingleCallOutcome::Completed(Box::new(CompletedToolCall {
                audit: None,
                execution,
                completion: Some(gate.completion),
            }))
        }
        Some(Err(err)) => {
            if ctx.cancel.is_cancelled() {
                return SingleCallOutcome::Cancelled;
            }
            let status = map_tool_error_status(err.code);
            completed_error(&ctx, call_for_record, None, status, err, gate.completion)
        }
    }
}

enum ApprovalStep {
    Approved(ApprovalAudit),
    Denied(ApprovalAudit),
    Cancelled,
}

async fn evaluate_approval(
    prepared: &mewmal_core::ports::PreparedToolCall,
    ctx: &ToolBatchContext,
) -> ApprovalStep {
    let approval_ctx = ApprovalContext {
        session_id: ctx.tool_ctx.session_id,
        turn_id: ctx.tool_ctx.turn_id,
        prepared: prepared.clone(),
        project_instructions: Arc::clone(&ctx.project_instructions),
        history: Arc::clone(&ctx.history_snapshot),
    };

    let decision = match race_cancel(
        &ctx.cancel,
        ctx.approval_policy
            .evaluate(&approval_ctx, ctx.cancel.child_token()),
    )
    .await
    {
        None => return ApprovalStep::Cancelled,
        Some(Ok(decision)) => decision,
        Some(Err(err)) => {
            if ctx.cancel.is_cancelled() {
                return ApprovalStep::Cancelled;
            }
            let mut evaluation_error = Map::new();
            if let Ok(code) = serde_json::to_value(err.code) {
                evaluation_error.insert("code".into(), code);
            }
            evaluation_error.insert("retryable".into(), Value::Bool(err.retryable));
            evaluation_error.insert("message".into(), Value::String(err.message));
            if !err.details.is_empty() {
                evaluation_error.insert("details".into(), Value::Object(err.details));
            }
            let mut evidence = Map::new();
            evidence.insert("evaluation_error".into(), Value::Object(evaluation_error));
            let audit = ApprovalAudit {
                turn_id: ctx.tool_ctx.turn_id,
                call_id: prepared.call.id.clone(),
                tool_name: prepared.call.name.clone(),
                policy_name: ctx.approval_policy.name().to_string(),
                approved: false,
                reason: Some("approval policy evaluation failed".into()),
                evidence,
                created_at_ms: ctx.clock.now_ms(),
            };
            return ApprovalStep::Denied(audit);
        }
    };

    match decision {
        ApprovalDecision::Allow { reason, evidence } => ApprovalStep::Approved(ApprovalAudit {
            turn_id: ctx.tool_ctx.turn_id,
            call_id: prepared.call.id.clone(),
            tool_name: prepared.call.name.clone(),
            policy_name: ctx.approval_policy.name().to_string(),
            approved: true,
            reason,
            evidence,
            created_at_ms: ctx.clock.now_ms(),
        }),
        ApprovalDecision::Deny { reason, evidence } => {
            let reason = if reason.trim().is_empty() {
                "tool execution denied".to_string()
            } else {
                reason
            };
            let audit = ApprovalAudit {
                turn_id: ctx.tool_ctx.turn_id,
                call_id: prepared.call.id.clone(),
                tool_name: prepared.call.name.clone(),
                policy_name: ctx.approval_policy.name().to_string(),
                approved: false,
                reason: Some(reason),
                evidence,
                created_at_ms: ctx.clock.now_ms(),
            };
            ApprovalStep::Denied(audit)
        }
        ApprovalDecision::AskInteraction => {
            let response = match ctx
                .bridge
                .request_interaction(
                    InteractionKind::ToolApproval {
                        call: prepared.call.clone(),
                        preview: prepared.preview.clone(),
                    },
                    &ctx.cancel,
                )
                .await
            {
                Ok(response) => response,
                Err(_) => return ApprovalStep::Cancelled,
            };

            match response {
                InteractionResponse::ToolApproval(ToolApprovalDecision::Approve) => {
                    ApprovalStep::Approved(ApprovalAudit {
                        turn_id: ctx.tool_ctx.turn_id,
                        call_id: prepared.call.id.clone(),
                        tool_name: prepared.call.name.clone(),
                        policy_name: "interaction".to_string(),
                        approved: true,
                        reason: None,
                        evidence: Map::new(),
                        created_at_ms: ctx.clock.now_ms(),
                    })
                }
                InteractionResponse::ToolApproval(ToolApprovalDecision::Deny { reason }) => {
                    let audit = ApprovalAudit {
                        turn_id: ctx.tool_ctx.turn_id,
                        call_id: prepared.call.id.clone(),
                        tool_name: prepared.call.name.clone(),
                        policy_name: "interaction".to_string(),
                        approved: false,
                        reason,
                        evidence: Map::new(),
                        created_at_ms: ctx.clock.now_ms(),
                    };
                    ApprovalStep::Denied(audit)
                }
                _ => {
                    let audit = ApprovalAudit {
                        turn_id: ctx.tool_ctx.turn_id,
                        call_id: prepared.call.id.clone(),
                        tool_name: prepared.call.name.clone(),
                        policy_name: "interaction".to_string(),
                        approved: false,
                        reason: Some("unexpected interaction response kind".into()),
                        evidence: Map::new(),
                        created_at_ms: ctx.clock.now_ms(),
                    };
                    ApprovalStep::Denied(audit)
                }
            }
        }
    }
}

fn completed_error_call(
    ctx: &ToolBatchContext,
    call: ToolCall,
    audit: Option<ApprovalAudit>,
    status: ToolStatus,
    err: EngineError,
) -> CompletedToolCall {
    let metadata = serde_json::to_value(&err).ok();
    let execution = ToolExecution {
        turn_id: ctx.tool_ctx.turn_id,
        result: ToolResult {
            call_id: call.id.clone(),
            tool_name: call.name.clone(),
            status,
            content: vec![ContentPart::Text { text: err.message }],
            metadata,
        },
        call,
        created_at_ms: ctx.clock.now_ms(),
    };
    CompletedToolCall {
        audit,
        execution,
        completion: None,
    }
}

fn completed_error(
    ctx: &ToolBatchContext,
    call: ToolCall,
    audit: Option<ApprovalAudit>,
    status: ToolStatus,
    err: EngineError,
    completion: CompletionSignal,
) -> SingleCallOutcome {
    let mut item = completed_error_call(ctx, call, audit, status, err);
    item.completion = Some(completion);
    SingleCallOutcome::Completed(Box::new(item))
}

fn build_denied_execution(
    turn_id: TurnId,
    call: ToolCall,
    audit: &ApprovalAudit,
    created_at_ms: u64,
) -> ToolExecution {
    let result = projection::build_denied_tool_result(&call, audit);
    ToolExecution {
        turn_id,
        call,
        result,
        created_at_ms,
    }
}

fn map_tool_error_status(code: ErrorCode) -> ToolStatus {
    match code {
        ErrorCode::Cancelled => ToolStatus::Interrupted,
        ErrorCode::Timeout => ToolStatus::TimedOut,
        ErrorCode::ToolDenied | ErrorCode::PermissionDenied => ToolStatus::Denied,
        _ => ToolStatus::Failed,
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::task::{Context, Waker};

    use mewmal_core::ports::ToolExecutionOutput;
    use mewmal_core::{SessionId, ToolApprovalPreview};

    use crate::config::NoopExecutionEnvironment;

    use super::*;

    struct TestClock;

    impl Clock for TestClock {
        fn now_ms(&self) -> u64 {
            1_000
        }
    }

    struct RecordingBridge {
        events: Mutex<Vec<EngineEvent>>,
    }

    impl RecordingBridge {
        fn new() -> Self {
            Self {
                events: Mutex::new(Vec::new()),
            }
        }
    }

    #[async_trait]
    impl ToolRuntimeBridge for RecordingBridge {
        fn emit_event(&self, event: EngineEvent, cancel: &CancellationToken) -> bool {
            let mut events = self.events.lock().unwrap();
            if cancel.is_cancelled() {
                return false;
            }
            events.push(event);
            true
        }

        fn cancel_batch(&self, cancel: &CancellationToken) {
            let _events = self.events.lock().unwrap();
            cancel.cancel();
        }

        async fn request_interaction(
            &self,
            _kind: InteractionKind,
            _cancel: &CancellationToken,
        ) -> Result<InteractionResponse> {
            Err(EngineError::new(ErrorCode::Cancelled, "unused"))
        }

        async fn persist_approval_audit(&self, _audit: ApprovalAudit) -> Result<bool> {
            Ok(true)
        }

        async fn persist_tool_outcome(
            &self,
            _audit: Option<ApprovalAudit>,
            _execution: ToolExecution,
        ) -> Result<bool> {
            Ok(true)
        }
    }

    struct AlwaysDenyTestPolicy;

    #[async_trait]
    impl ApprovalPolicy for AlwaysDenyTestPolicy {
        fn name(&self) -> &str {
            "deny-all"
        }

        async fn evaluate(
            &self,
            _ctx: &ApprovalContext,
            _cancel: CancellationToken,
        ) -> Result<ApprovalDecision> {
            Ok(ApprovalDecision::Deny {
                reason: "blocked".into(),
                evidence: Map::new(),
            })
        }
    }

    struct CountingTestTool {
        name: String,
        runs: Arc<AtomicUsize>,
    }

    #[async_trait]
    impl Tool for CountingTestTool {
        fn definition(&self) -> ToolDefinition {
            ToolDefinition {
                name: self.name.clone(),
                description: "counting tool".into(),
                parameters: serde_json::json!({"type": "object"}),
                strict: None,
                read_only: false,
            }
        }

        async fn prepare(&self, call: &ToolCall, _ctx: &ToolContext) -> Result<PreparedToolCall> {
            Ok(PreparedToolCall {
                call: call.clone(),
                preview: ToolApprovalPreview::default(),
                locks: Vec::new(),
                requires_approval: false,
                read_only: false,
                validated_input: serde_json::json!({}),
            })
        }

        async fn execute(
            &self,
            _prepared: PreparedToolCall,
            _ctx: &ToolContext,
            _sink: &dyn ToolExecutionSink,
            _cancel: CancellationToken,
        ) -> Result<ToolExecutionOutput> {
            self.runs.fetch_add(1, Ordering::SeqCst);
            Ok(ToolExecutionOutput {
                status: ToolStatus::Succeeded,
                content: Vec::new(),
                metadata: None,
            })
        }
    }

    fn test_batch_context(
        bridge: Arc<dyn ToolRuntimeBridge>,
        cancel: CancellationToken,
    ) -> Arc<ToolBatchContext> {
        let session_id = SessionId::new();
        let turn_id = TurnId::new();
        Arc::new(ToolBatchContext {
            advertised_tools: HashMap::new(),
            approval_policy: Arc::new(AlwaysDenyTestPolicy),
            locks: Arc::new(ResourceLockTable::default()),
            tool_ctx: ToolContext {
                session_id,
                turn_id,
                cwd: PathBuf::from("/workspace"),
                read_only: false,
                env: Arc::new(NoopExecutionEnvironment),
            },
            project_instructions: Arc::from(""),
            history_snapshot: Arc::from(Vec::<Record>::new()),
            clock: Arc::new(TestClock),
            bridge,
            cancel,
        })
    }

    #[test]
    fn lock_order_gates_deduplicate_per_call_keys_and_build_diamond_dag() {
        let a = ResourceLock::new("a");
        let b = ResourceLock::new("b");
        let l0 = [a.clone(), a.clone(), b.clone()];
        let l1 = [a.clone(), b.clone()];
        let l2 = [a.clone()];
        let l3 = [b.clone()];
        let l4 = [a, b];
        let slices: Vec<&[ResourceLock]> = vec![&l0, &l1, &l2, &l3, &l4];

        let gates = build_lock_order_gates(&slices);
        assert_eq!(gates.len(), 5);
        assert!(gates[0].predecessors.is_empty());
        assert_eq!(gates[1].predecessors.len(), 1);
        assert_eq!(gates[2].predecessors.len(), 1);
        assert_eq!(gates[3].predecessors.len(), 1);
        assert_eq!(gates[4].predecessors.len(), 2);
    }

    #[test]
    fn gate_futures_hold_denied_middle_and_successor_and_distinguish_closed_gate_from_cancel() {
        let lock = ResourceLock::new("shared-x");
        let l0 = [lock.clone()];
        let l1 = [lock.clone()];
        let l2 = [lock.clone()];
        let mut gates = build_lock_order_gates(&[&l0, &l1, &l2]).into_iter();
        let head_gate = gates.next().unwrap();
        let mid_gate = gates.next().unwrap();
        let tail_gate = gates.next().unwrap();

        let bridge = Arc::new(RecordingBridge::new());
        let cancel = CancellationToken::new();
        let ctx = test_batch_context(bridge, cancel.clone());
        let (approval_tx, _approval_rx) = mpsc::channel(4);

        let mid_runs = Arc::new(AtomicUsize::new(0));
        let tail_runs = Arc::new(AtomicUsize::new(0));
        let mid_tool = Arc::new(CountingTestTool {
            name: "mid".into(),
            runs: Arc::clone(&mid_runs),
        });
        let tail_tool = Arc::new(CountingTestTool {
            name: "tail".into(),
            runs: Arc::clone(&tail_runs),
        });
        let mid_prepared = Box::new(PreparedToolCall {
            call: ToolCall {
                id: CallId::parse("mid-1").unwrap(),
                name: "mid".into(),
                arguments: serde_json::json!({}),
                provider_state: None,
            },
            preview: ToolApprovalPreview::default(),
            locks: vec![lock.clone()],
            requires_approval: true,
            read_only: false,
            validated_input: serde_json::json!({}),
        });
        let tail_prepared = Box::new(PreparedToolCall {
            call: ToolCall {
                id: CallId::parse("tail-1").unwrap(),
                name: "tail".into(),
                arguments: serde_json::json!({}),
                provider_state: None,
            },
            preview: ToolApprovalPreview::default(),
            locks: vec![lock.clone()],
            requires_approval: false,
            read_only: false,
            validated_input: serde_json::json!({}),
        });

        let mut mid_fut = Box::pin(execute_prepared_call(
            mid_tool,
            mid_prepared,
            mid_gate,
            Arc::clone(&ctx),
            approval_tx.clone(),
        ));
        let mut tail_fut = Box::pin(execute_prepared_call(
            tail_tool,
            tail_prepared,
            tail_gate,
            Arc::clone(&ctx),
            approval_tx,
        ));

        let mut cx = Context::from_waker(Waker::noop());
        assert!(mid_fut.as_mut().poll(&mut cx).is_pending());
        assert!(tail_fut.as_mut().poll(&mut cx).is_pending());
        assert_eq!(tail_runs.load(Ordering::SeqCst), 0);

        head_gate.completion.complete();
        let mid_completed = match mid_fut.as_mut().poll(&mut cx) {
            Poll::Ready(SingleCallOutcome::Completed(item)) => item,
            _ => panic!("expected denied middle call to complete after head"),
        };
        assert_eq!(mid_runs.load(Ordering::SeqCst), 0);
        assert!(mid_completed.completion.is_some());
        assert!(tail_fut.as_mut().poll(&mut cx).is_pending());
        assert_eq!(tail_runs.load(Ordering::SeqCst), 0);

        mid_completed.completion.unwrap().complete();
        assert!(matches!(
            tail_fut.as_mut().poll(&mut cx),
            Poll::Ready(SingleCallOutcome::Completed(_))
        ));
        assert_eq!(tail_runs.load(Ordering::SeqCst), 1);

        let mut dropped_gates = build_lock_order_gates(&[&l0, &l1]).into_iter();
        let dropped_head = dropped_gates.next().unwrap();
        let mut dropped_succ = dropped_gates.next().unwrap();
        drop(dropped_head.completion);
        let mut wait_failed = Box::pin(wait_for_predecessors(
            &mut dropped_succ.predecessors,
            &cancel,
        ));
        assert!(matches!(
            wait_failed.as_mut().poll(&mut cx),
            Poll::Ready(PredecessorWait::PredecessorFailed)
        ));

        let mut cancelled_gates = build_lock_order_gates(&[&l0, &l1]).into_iter();
        let _live_head = cancelled_gates.next().unwrap();
        let mut cancelled_succ = cancelled_gates.next().unwrap();
        let cancel2 = CancellationToken::new();
        cancel2.cancel();
        let mut wait_cancelled = Box::pin(wait_for_predecessors(
            &mut cancelled_succ.predecessors,
            &cancel2,
        ));
        assert!(matches!(
            wait_cancelled.as_mut().poll(&mut cx),
            Poll::Ready(PredecessorWait::Cancelled)
        ));
    }

    #[test]
    fn emit_output_after_cancel_batch_is_blocked_under_shared_lock() {
        let bridge = Arc::new(RecordingBridge::new());
        let cancel = CancellationToken::new();
        let sink = FencedToolExecutionSink {
            turn_id: TurnId::new(),
            bridge: Arc::clone(&bridge) as _,
            cancel: cancel.clone(),
        };
        let call_id = CallId::parse("out-1").unwrap();

        sink.emit_output(&call_id, "before".into());
        bridge.cancel_batch(&cancel);
        sink.emit_output(&call_id, "after".into());

        let emitted = bridge.events.lock().unwrap();
        assert_eq!(emitted.len(), 1);
        match &emitted[0] {
            EngineEvent::ToolOutput { output, .. } => assert_eq!(output, "before"),
            other => panic!("unexpected event: {other:?}"),
        }
    }
}
