use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use mewmal_core::{
    ApiFormat, ApprovalAudit, AssistantPart, AssistantResponse, CallId, EngineError, EngineEvent,
    ErrorCode, ImageInputSupport, InteractionKind, InteractionResponse, ModelSelection, Record,
    ResponseStatus, Result, ToolExecution, TurnFinishReason, TurnId, TurnInput, UserMessage,
    ports::{
        ApiAdapter, GenerationSink, GenerationStreamEvent, ModelQuery, PreparedRequest,
        RequestPurpose, ToolContext,
    },
};
use tokio_util::sync::CancellationToken;

use super::compaction::CompactionStepOutcome;
use super::{PostStepAction, SessionCore, SessionInner, TurnExitGuard, select_resolved_model};
use crate::interaction::await_interaction_response;
use crate::projection;
use crate::race_cancel;
use crate::tools::{
    BatchOutcome, CollectedTools, ToolBatchContext, ToolRuntimeBridge, collect_tool_definitions,
    collect_tool_instructions, execute_tool_batch,
};

enum GenerationAttempt {
    Succeeded(Box<AssistantResponse>),
    Terminal,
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
    fn emit_event(&self, event: EngineEvent, cancel: &CancellationToken) -> bool {
        self.inner
            .emit_fenced_with_cancel(self.generation, event, cancel)
    }

    fn cancel_batch(&self, cancel: &CancellationToken) {
        self.inner.cancel_batch_fenced(self.generation, cancel);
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
            if cancel.is_cancelled() || !core.is_turn_active_uncancelled(self.generation) {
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
        let generation = self.generation;
        await_interaction_response(rx, cancel, move || {
            let mut core = inner.core.lock().unwrap_or_else(|err| err.into_inner());
            if !core.is_turn_active(generation) {
                core.interactions.remove(id);
            } else if core.is_turn_active_uncancelled(generation) {
                let SessionCore {
                    interactions,
                    events,
                    ..
                } = &mut *core;
                interactions.cancel_interaction(id, inner.id, events, inner.deps.clock.as_ref());
            }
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
    pub(super) async fn run_turn(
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

        let mut pending_inputs = vec![input];
        let mut pending_from_steer = false;
        let mut steps_taken = 0usize;

        loop {
            if cancel.is_cancelled() || !self.is_generation_active(generation) {
                return;
            }
            if !pending_from_steer {
                steps_taken = steps_taken.saturating_add(1);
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
                let history_snapshot: Arc<[Record]> = {
                    let core = self.core.lock().unwrap_or_else(|err| err.into_inner());
                    if !core.is_turn_active_uncancelled(generation) {
                        return;
                    }
                    Arc::from(core.records.as_slice())
                };
                let batch_ctx = ToolBatchContext {
                    advertised_tools: collected_tools.owners,
                    approval_policy: Arc::clone(&self.deps.approval_policy),
                    locks: Arc::clone(&self.deps.locks),
                    tool_ctx,
                    project_instructions: Arc::from(project_instructions),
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

                if let Some(max_steps) = self.deps.config.max_turn_steps
                    && steps_taken >= max_steps
                {
                    let err = EngineError::new(
                        ErrorCode::InvalidState,
                        "turn exceeded configured max_turn_steps",
                    )
                    .with_detail("max_turn_steps", max_steps);
                    match self.drain_steer_or_finish(
                        turn_id,
                        generation,
                        TurnFinishReason::Failed,
                        Some(err),
                    ) {
                        PostStepAction::DrainSteer(steers) => {
                            pending_inputs = steers;
                            pending_from_steer = true;
                            continue;
                        }
                        PostStepAction::Finished | PostStepAction::Superseded => return,
                    }
                }

                let steers = self.take_queued_steers(turn_id, generation);
                if !steers.is_empty() {
                    pending_inputs = steers;
                    pending_from_steer = true;
                }
                continue;
            }

            match self.drain_steer_or_finish(turn_id, generation, TurnFinishReason::Completed, None)
            {
                PostStepAction::DrainSteer(steers) => {
                    pending_inputs = steers;
                    pending_from_steer = true;
                    continue;
                }
                PostStepAction::Finished | PostStepAction::Superseded => return,
            }
        }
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
                    let protocol_violation = if outcome.status == ResponseStatus::Completed {
                        let unexpected_tool_calls = !params.allow_tools
                            && outcome
                                .parts
                                .iter()
                                .any(|part| matches!(part, AssistantPart::ToolCall(_)));
                        if unexpected_tool_calls {
                            Some(
                                EngineError::new(
                                    ErrorCode::ProtocolError,
                                    "model emitted tool calls despite tool_call capability being disabled",
                                )
                                .with_detail("model_id", params.selection.model_id.as_str()),
                            )
                        } else {
                            first_duplicate_call_id(&outcome.parts).map(|duplicate_id| {
                                EngineError::new(
                                    ErrorCode::ProtocolError,
                                    "model response contained duplicate tool call id",
                                )
                                .with_detail("call_id", duplicate_id.as_str())
                            })
                        }
                    } else {
                        None
                    };
                    if let Some(err) = protocol_violation {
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
}

fn first_duplicate_call_id(parts: &[AssistantPart]) -> Option<&CallId> {
    let mut seen = HashSet::new();
    for part in parts {
        if let AssistantPart::ToolCall(call) = part
            && !seen.insert(&call.id)
        {
            return Some(&call.id);
        }
    }
    None
}
