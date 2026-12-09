use std::sync::Arc;

use mewmal_core::{
    ApiFormat, AssistantResponse, CompactionBoundary, CompactionId, CompactionRecord, EngineError,
    EngineEvent, ErrorCode, ModelSelection, Record, ResponseStatus, Result, TurnFinishReason,
    TurnId,
    ports::{CompactionInput, CompactionPlan, CompactionResult, ModelQuery, SessionWriter},
};
use tokio_util::sync::CancellationToken;

use super::{
    BackgroundCompaction, MutationGuard, SessionCore, SessionInner, SessionMutation,
    SessionRuntime, TurnLifecycle, select_resolved_model,
};
use crate::history;
use crate::projection;
use crate::race_cancel;

pub(super) enum CompactionStepOutcome {
    Continue(Option<Vec<mewmal_core::ports::InputMessage>>),
    StopTurn,
}

enum CompactionCommitMode {
    Automatic {
        generation: u64,
    },
    Manual {
        generation: u64,
        guard: MutationGuard,
    },
}

impl CompactionCommitMode {
    fn is_active(&self, core: &SessionCore) -> bool {
        match self {
            Self::Automatic { generation } => core.is_turn_active_uncancelled(*generation),
            Self::Manual { generation, .. } => core.is_manual_compaction_active(*generation),
        }
    }

    fn finish_error(self, err: EngineError) -> Result<CompactionCommitOutcome> {
        if let Self::Manual { generation, guard } = self {
            guard.finish_with_compaction_error(generation, &err);
        }
        Err(err)
    }

    fn finish_cancelled(self) -> Result<CompactionCommitOutcome> {
        match self {
            Self::Automatic { .. } => Ok(CompactionCommitOutcome::Cancelled),
            Self::Manual { generation, guard } => {
                let err = EngineError::new(ErrorCode::Cancelled, "compaction cancelled");
                guard.finish_with_compaction_error(generation, &err);
                Err(err)
            }
        }
    }
}

struct CompactionCommitParams<'a> {
    snapshot_len: usize,
    planned: &'a CompactionBoundary,
    selection: &'a ModelSelection,
    api_format: ApiFormat,
    result: CompactionResult,
}

enum CompactionCommitOutcome {
    Committed(Option<Vec<mewmal_core::ports::InputMessage>>),
    Cancelled,
}

impl SessionInner {
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn maybe_compact_before_generation(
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
        let Some(writer_ref) = writer.as_deref_mut() else {
            return Ok(None);
        };
        match self
            .persist_compaction_records(
                writer_ref,
                CompactionCommitMode::Automatic {
                    generation: expected_generation,
                },
                CompactionCommitParams {
                    snapshot_len,
                    planned,
                    selection,
                    api_format,
                    result,
                },
            )
            .await?
        {
            CompactionCommitOutcome::Committed(messages) => Ok(messages),
            CompactionCommitOutcome::Cancelled => Ok(None),
        }
    }

    async fn persist_compaction_records(
        &self,
        writer: &mut dyn SessionWriter,
        mut mode: CompactionCommitMode,
        params: CompactionCommitParams<'_>,
    ) -> Result<CompactionCommitOutcome> {
        enum PreCheck {
            Ready,
            Closed,
            Inactive,
            Invalid(EngineError),
        }

        let pre_check = {
            let core = self.core.lock().unwrap_or_else(|err| err.into_inner());
            if matches!(mode, CompactionCommitMode::Manual { .. })
                && matches!(core.lifecycle, TurnLifecycle::Closed)
            {
                PreCheck::Closed
            } else if !mode.is_active(&core) {
                PreCheck::Inactive
            } else if let Err(err) = history::validate_compaction_result(
                &core.records,
                params.snapshot_len,
                params.planned,
                &params.result,
            ) {
                PreCheck::Invalid(err)
            } else {
                PreCheck::Ready
            }
        };

        match pre_check {
            PreCheck::Ready => {}
            PreCheck::Closed => {
                if let CompactionCommitMode::Manual { mut guard, .. } = mode {
                    guard.disarm();
                }
                return Err(EngineError::new(
                    ErrorCode::InvalidState,
                    "session is closed",
                ));
            }
            PreCheck::Inactive => return mode.finish_cancelled(),
            PreCheck::Invalid(err) => return mode.finish_error(err),
        }

        let now = self.deps.clock.now_ms();
        let mut attempt_committed = false;
        if let Some(usage) = params.result.usage {
            let attempt_record = Record::CompactionAttempt(AssistantResponse {
                turn_id: TurnId::new(),
                attempt: 1,
                selection: params.selection.clone(),
                api_format: params.api_format,
                parts: Vec::new(),
                status: ResponseStatus::Completed,
                reason: None,
                usage: Some(usage),
                effective_service_tier: None,
                created_at_ms: now,
            });
            if let Err(err) = writer.append(attempt_record.clone()).await {
                return mode.finish_error(err);
            }
            let cancelled_metadata = {
                let mut core = self.core.lock().unwrap_or_else(|err| err.into_inner());
                self.commit_appended_record_locked(&mut core, attempt_record, None);
                (!mode.is_active(&core)).then(|| core.metadata.clone())
            };
            attempt_committed = true;
            if let Some(metadata) = cancelled_metadata {
                let _ = writer.update_metadata(metadata).await;
                return mode.finish_cancelled();
            }
        }

        let compaction_record = CompactionRecord {
            id: CompactionId::new(),
            summary: params.result.summary,
            boundary: params.result.boundary,
            wait_duration_ms: params.result.wait_duration_ms,
            completed_in_background: params.result.completed_in_background,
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
            return mode.finish_error(err);
        }

        let (updated_metadata, outcome) = {
            let mut core = self.core.lock().unwrap_or_else(|err| err.into_inner());
            let (emit_event, project_messages) = match &mut mode {
                CompactionCommitMode::Automatic { generation } => {
                    let active = core.is_turn_active_uncancelled(*generation);
                    (active, active)
                }
                CompactionCommitMode::Manual { guard, .. } => {
                    core.lifecycle = TurnLifecycle::Idle;
                    guard.disarm();
                    (true, false)
                }
            };
            let event = emit_event.then(|| EngineEvent::CompactionCompleted {
                record: compaction_record.clone(),
            });
            self.commit_appended_record_locked(
                &mut core,
                Record::Compaction(compaction_record),
                event,
            );
            let outcome = if !emit_event {
                CompactionCommitOutcome::Cancelled
            } else if project_messages {
                CompactionCommitOutcome::Committed(Some(projection::project_messages(
                    &core.records,
                )))
            } else {
                CompactionCommitOutcome::Committed(None)
            };
            (core.metadata.clone(), outcome)
        };

        if let Err(err) = writer.update_metadata(updated_metadata).await {
            match mode {
                CompactionCommitMode::Automatic { generation } => {
                    let _ = self.emit_fenced(generation, EngineEvent::Warning { error: err });
                }
                CompactionCommitMode::Manual { .. } => {
                    let mut core = self.core.lock().unwrap_or_else(|err| err.into_inner());
                    if !matches!(core.lifecycle, TurnLifecycle::Closed) {
                        core.events.emit(
                            Some(self.id),
                            self.deps.clock.now_ms(),
                            EngineEvent::Warning { error: err },
                        );
                    }
                }
            }
        }

        Ok(outcome)
    }
}

impl SessionRuntime {
    pub(super) async fn compact_session(&self) -> Result<()> {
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

        let guard = MutationGuard::new(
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
            let outcome = if let Some(writer_ref) = writer.as_deref_mut() {
                inner
                    .persist_compaction_records(
                        writer_ref,
                        CompactionCommitMode::Manual { generation, guard },
                        CompactionCommitParams {
                            snapshot_len: records_snapshot.len(),
                            planned: &planned_boundary,
                            selection: &selection,
                            api_format,
                            result,
                        },
                    )
                    .await
                    .map(|_| ())
            } else {
                drop(guard);
                Err(EngineError::new(
                    ErrorCode::InvalidState,
                    "session is closed",
                ))
            };
            drop(writer);
            let _ = tx.send(outcome);
        });

        rx.await.unwrap_or_else(|_| {
            Err(EngineError::new(
                ErrorCode::Internal,
                "session compaction task terminated unexpectedly",
            ))
        })
    }
}
