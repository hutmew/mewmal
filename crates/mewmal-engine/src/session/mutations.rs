use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use mewmal_core::{
    ConnectionId, EngineError, EngineEvent, ErrorCode, ModelCost, ModelId, Record, Result,
    RewindTarget, SelectionChange, SelectionPatch, SessionConfig, SessionConfigChange,
    ports::ModelQuery,
};

use super::{
    MutationGuard, SessionInner, SessionMutation, SessionRuntime, TurnLifecycle,
    select_resolved_model,
};
use crate::history;
use crate::projection;

const REWIND_COST_LOOKUP_TIMEOUT: Duration = Duration::from_secs(5);

impl SessionInner {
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

impl SessionRuntime {
    pub(super) async fn rewind_session(&self, target: RewindTarget) -> Result<()> {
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

            let Some(writer_ref) = writer.as_deref_mut() else {
                drop(guard);
                drop(writer);
                let _ = tx.send(Err(EngineError::new(
                    ErrorCode::InvalidState,
                    "session is closed",
                )));
                return;
            };

            let replacement = match writer_ref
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
                core.history_epoch = core.history_epoch.saturating_add(1);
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

    pub(super) async fn configure_session(&self, config: SessionConfig) -> Result<()> {
        let shell_launch_guard = if config.read_only {
            Some(
                Arc::clone(&self.inner.shell_launch_gate)
                    .write_owned()
                    .await,
            )
        } else {
            None
        };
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
            let Some(writer_ref) = writer.as_deref_mut() else {
                drop(guard);
                drop(writer);
                drop(shell_launch_guard);
                let _ = tx.send(Err(EngineError::new(
                    ErrorCode::InvalidState,
                    "session is closed",
                )));
                return;
            };
            if let Err(err) = writer_ref.append(record.clone()).await {
                drop(guard);
                drop(writer);
                drop(shell_launch_guard);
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

            if let Err(err) = writer_ref.update_metadata(updated_metadata).await {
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
            drop(shell_launch_guard);
            let _ = tx.send(Ok(()));
        });

        rx.await.unwrap_or_else(|_| {
            Err(EngineError::new(
                ErrorCode::Internal,
                "session configuration task terminated unexpectedly",
            ))
        })
    }
}
