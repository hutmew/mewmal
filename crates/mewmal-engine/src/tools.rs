use std::collections::HashMap;
use std::sync::Arc;

use async_trait::async_trait;
use mewmal_core::{
    ApprovalAudit, CallId, ContentPart, EngineError, EngineEvent, ErrorCode, InteractionKind,
    InteractionResponse, Record, Result, ToolApprovalDecision, ToolCall, ToolExecution, ToolResult,
    ToolStatus, TurnId,
    ports::{
        ApprovalContext, ApprovalDecision, ApprovalPolicy, Tool, ToolContext, ToolDefinition,
        ToolOutputSink, ToolProvider,
    },
};
use serde_json::{Map, Value, json};
use tokio::task::JoinSet;
use tokio_util::sync::CancellationToken;

use crate::config::Clock;
use crate::locks::ResourceLockTable;
use crate::race_cancel;

#[async_trait]
pub(crate) trait ToolRuntimeBridge: Send + Sync {
    fn emit_event(&self, event: EngineEvent) -> bool;

    async fn request_interaction(
        &self,
        kind: InteractionKind,
        cancel: &CancellationToken,
    ) -> Result<InteractionResponse>;

    async fn persist_tool_outcome(
        &self,
        audit: Option<ApprovalAudit>,
        execution: ToolExecution,
    ) -> Result<bool>;
}

pub(crate) struct CollectedTools {
    pub definitions: Vec<ToolDefinition>,
    pub owners: HashMap<String, Arc<dyn ToolProvider>>,
}

pub(crate) struct ToolBatchContext {
    pub advertised_tools: HashMap<String, Arc<dyn ToolProvider>>,
    pub approval_policy: Arc<dyn ApprovalPolicy>,
    pub locks: Arc<ResourceLockTable>,
    pub tool_ctx: ToolContext,
    pub project_instructions: String,
    pub history_snapshot: Vec<Record>,
    pub clock: Arc<dyn Clock>,
    pub bridge: Arc<dyn ToolRuntimeBridge>,
    pub cancel: CancellationToken,
}

struct CompletedToolCall {
    audit: Option<ApprovalAudit>,
    execution: ToolExecution,
}

pub(crate) enum BatchOutcome {
    Completed,
    Cancelled,
    Failed(EngineError),
}

enum SingleCallOutcome {
    Completed(Box<CompletedToolCall>),
    Cancelled,
}

struct FencedToolOutputSink {
    turn_id: TurnId,
    bridge: Arc<dyn ToolRuntimeBridge>,
}

impl ToolOutputSink for FencedToolOutputSink {
    fn emit_output(&self, call_id: &CallId, chunk: String) {
        let _ = self.bridge.emit_event(EngineEvent::ToolOutput {
            turn_id: self.turn_id,
            call_id: call_id.clone(),
            output: chunk,
        });
    }
}

pub(crate) async fn collect_tool_definitions(
    providers: &[Arc<dyn ToolProvider>],
    ctx: &ToolContext,
) -> Result<CollectedTools> {
    let mut owners = HashMap::new();
    let mut definitions = Vec::new();
    for provider in providers {
        for def in provider.definitions(ctx).await? {
            if !owners.contains_key(&def.name) {
                owners.insert(def.name.clone(), Arc::clone(provider));
                definitions.push(def);
            }
        }
    }
    Ok(CollectedTools {
        definitions,
        owners,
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

pub(crate) async fn execute_tool_batch(
    calls: Vec<ToolCall>,
    ctx: ToolBatchContext,
) -> BatchOutcome {
    let ctx = Arc::new(ctx);
    let mut join_set = JoinSet::new();

    for call in calls {
        let shared = Arc::clone(&ctx);
        join_set.spawn(async move { execute_single_call(call, shared).await });
    }

    loop {
        match race_cancel(&ctx.cancel, join_set.join_next()).await {
            None => {
                join_set.abort_all();
                return BatchOutcome::Cancelled;
            }
            Some(None) => break,
            Some(Some(Ok(SingleCallOutcome::Completed(item)))) => {
                match ctx
                    .bridge
                    .persist_tool_outcome(item.audit, item.execution)
                    .await
                {
                    Ok(true) => {}
                    Ok(false) => {
                        join_set.abort_all();
                        return BatchOutcome::Cancelled;
                    }
                    Err(err) => {
                        join_set.abort_all();
                        return BatchOutcome::Failed(err);
                    }
                }
            }
            Some(Some(Ok(SingleCallOutcome::Cancelled))) => {
                join_set.abort_all();
                return BatchOutcome::Cancelled;
            }
            Some(Some(Err(join_err))) => {
                join_set.abort_all();
                if ctx.cancel.is_cancelled() {
                    return BatchOutcome::Cancelled;
                }
                return BatchOutcome::Failed(EngineError::new(
                    ErrorCode::Internal,
                    format!("tool task failed unexpectedly: {join_err}"),
                ));
            }
        }
    }

    if ctx.cancel.is_cancelled() {
        return BatchOutcome::Cancelled;
    }

    BatchOutcome::Completed
}

async fn execute_single_call(call: ToolCall, ctx: Arc<ToolBatchContext>) -> SingleCallOutcome {
    if ctx.cancel.is_cancelled() {
        return SingleCallOutcome::Cancelled;
    }

    let tool = match race_cancel(
        &ctx.cancel,
        resolve_advertised_tool(&ctx.advertised_tools, &call.name, &ctx.tool_ctx),
    )
    .await
    {
        None => return SingleCallOutcome::Cancelled,
        Some(Ok(Some(tool))) => tool,
        Some(Ok(None)) => {
            let err = EngineError::new(ErrorCode::NotFound, format!("unknown tool: {}", call.name))
                .with_detail("tool_name", call.name.clone());
            return completed_error(&ctx, call, None, ToolStatus::Failed, err);
        }
        Some(Err(err)) => {
            if ctx.cancel.is_cancelled() {
                return SingleCallOutcome::Cancelled;
            }
            let status = map_tool_error_status(err.code);
            return completed_error(&ctx, call, None, status, err);
        }
    };

    let prepared = match race_cancel(&ctx.cancel, tool.prepare(&call, &ctx.tool_ctx)).await {
        None => return SingleCallOutcome::Cancelled,
        Some(Ok(prepared)) => prepared,
        Some(Err(err)) => {
            if ctx.cancel.is_cancelled() {
                return SingleCallOutcome::Cancelled;
            }
            let status = map_tool_error_status(err.code);
            return completed_error(&ctx, call, None, status, err);
        }
    };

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
        return completed_error(&ctx, prepared.call, None, ToolStatus::Denied, err);
    }

    if !ctx.bridge.emit_event(EngineEvent::ToolPrepared {
        turn_id: ctx.tool_ctx.turn_id,
        call: prepared.call.clone(),
    }) {
        return SingleCallOutcome::Cancelled;
    }

    let audit = if prepared.requires_approval {
        match evaluate_approval(&prepared, &ctx).await {
            ApprovalStep::Approved(audit) => Some(audit),
            ApprovalStep::Denied { audit, reason } => {
                let execution = build_denied_execution(
                    ctx.tool_ctx.turn_id,
                    prepared.call,
                    reason,
                    &audit.evidence,
                    ctx.clock.now_ms(),
                );
                return SingleCallOutcome::Completed(Box::new(CompletedToolCall {
                    audit: Some(audit),
                    execution,
                }));
            }
            ApprovalStep::Cancelled => return SingleCallOutcome::Cancelled,
        }
    } else {
        None
    };

    let _guards = match ctx.locks.acquire_all(&prepared.locks, &ctx.cancel).await {
        Ok(guards) => guards,
        Err(_) => return SingleCallOutcome::Cancelled,
    };

    let call_for_record = prepared.call.clone();
    let sink = FencedToolOutputSink {
        turn_id: ctx.tool_ctx.turn_id,
        bridge: Arc::clone(&ctx.bridge),
    };

    match race_cancel(
        &ctx.cancel,
        tool.execute(prepared, &ctx.tool_ctx, &sink, ctx.cancel.child_token()),
    )
    .await
    {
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
            SingleCallOutcome::Completed(Box::new(CompletedToolCall { audit, execution }))
        }
        Some(Err(err)) => {
            if ctx.cancel.is_cancelled() {
                return SingleCallOutcome::Cancelled;
            }
            let status = map_tool_error_status(err.code);
            completed_error(&ctx, call_for_record, audit, status, err)
        }
    }
}

enum ApprovalStep {
    Approved(ApprovalAudit),
    Denied {
        audit: ApprovalAudit,
        reason: String,
    },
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
        project_instructions: ctx.project_instructions.clone(),
        history: ctx.history_snapshot.clone(),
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
            let reason = err.message;
            let audit = ApprovalAudit {
                turn_id: ctx.tool_ctx.turn_id,
                call_id: prepared.call.id.clone(),
                tool_name: prepared.call.name.clone(),
                policy_name: ctx.approval_policy.name().to_string(),
                approved: false,
                reason: Some(reason.clone()),
                evidence: err.details,
                created_at_ms: ctx.clock.now_ms(),
            };
            return ApprovalStep::Denied { audit, reason };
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
            let audit = ApprovalAudit {
                turn_id: ctx.tool_ctx.turn_id,
                call_id: prepared.call.id.clone(),
                tool_name: prepared.call.name.clone(),
                policy_name: ctx.approval_policy.name().to_string(),
                approved: false,
                reason: Some(reason.clone()),
                evidence,
                created_at_ms: ctx.clock.now_ms(),
            };
            ApprovalStep::Denied { audit, reason }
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
                    let message = reason
                        .clone()
                        .unwrap_or_else(|| "tool execution denied by user".to_string());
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
                    ApprovalStep::Denied {
                        audit,
                        reason: message,
                    }
                }
                _ => {
                    let reason = "unexpected interaction response kind".to_string();
                    let audit = ApprovalAudit {
                        turn_id: ctx.tool_ctx.turn_id,
                        call_id: prepared.call.id.clone(),
                        tool_name: prepared.call.name.clone(),
                        policy_name: "interaction".to_string(),
                        approved: false,
                        reason: Some(reason.clone()),
                        evidence: Map::new(),
                        created_at_ms: ctx.clock.now_ms(),
                    };
                    ApprovalStep::Denied { audit, reason }
                }
            }
        }
    }
}

fn completed_error(
    ctx: &ToolBatchContext,
    call: ToolCall,
    audit: Option<ApprovalAudit>,
    status: ToolStatus,
    err: EngineError,
) -> SingleCallOutcome {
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
    SingleCallOutcome::Completed(Box::new(CompletedToolCall { audit, execution }))
}

fn build_denied_execution(
    turn_id: TurnId,
    call: ToolCall,
    reason: String,
    evidence: &Map<String, Value>,
    created_at_ms: u64,
) -> ToolExecution {
    let metadata = if evidence.is_empty() {
        Some(json!({ "reason": reason }))
    } else {
        Some(json!({ "reason": reason, "evidence": evidence }))
    };
    ToolExecution {
        turn_id,
        result: ToolResult {
            call_id: call.id.clone(),
            tool_name: call.name.clone(),
            status: ToolStatus::Denied,
            content: vec![ContentPart::Text { text: reason }],
            metadata,
        },
        call,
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
