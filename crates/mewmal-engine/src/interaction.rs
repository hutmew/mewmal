use std::collections::HashMap;

use mewmal_core::{
    EngineError, EngineEvent, ErrorCode, InteractionId, InteractionKind, InteractionRequest,
    InteractionResponse, Result, SessionId,
};
use tokio::sync::oneshot;
use tokio_util::sync::CancellationToken;

use crate::config::Clock;
use crate::events::EventHub;
use crate::race_cancel;

struct PendingInteraction {
    order: u64,
    request: InteractionRequest,
    generation: u64,
    tx: oneshot::Sender<InteractionResponse>,
}

#[derive(Default)]
pub(crate) struct InteractionBroker {
    next_order: u64,
    pending: HashMap<InteractionId, PendingInteraction>,
}

struct CleanupGuard<F: FnOnce()> {
    cleanup: Option<F>,
}

impl<F: FnOnce()> CleanupGuard<F> {
    fn new(cleanup: F) -> Self {
        Self {
            cleanup: Some(cleanup),
        }
    }

    fn disarm(&mut self) {
        self.cleanup = None;
    }
}

impl<F: FnOnce()> Drop for CleanupGuard<F> {
    fn drop(&mut self) {
        if let Some(cleanup) = self.cleanup.take() {
            cleanup();
        }
    }
}

impl InteractionBroker {
    pub(crate) fn register(
        &mut self,
        kind: InteractionKind,
        generation: u64,
        session_id: SessionId,
        events: &mut EventHub,
        clock: &dyn Clock,
    ) -> (InteractionId, oneshot::Receiver<InteractionResponse>) {
        let id = InteractionId::new();
        let request = InteractionRequest { id, kind };
        let (tx, rx) = oneshot::channel();
        let order = self.next_order;
        self.next_order = self.next_order.saturating_add(1);
        self.pending.insert(
            id,
            PendingInteraction {
                order,
                request: request.clone(),
                generation,
                tx,
            },
        );
        events.emit(
            Some(session_id),
            clock.now_ms(),
            EngineEvent::InteractionRequested { request },
        );
        (id, rx)
    }

    pub(crate) fn remove(&mut self, id: InteractionId) {
        self.pending.remove(&id);
    }

    pub(crate) fn cancel_interaction(
        &mut self,
        id: InteractionId,
        session_id: SessionId,
        events: &mut EventHub,
        clock: &dyn Clock,
    ) -> bool {
        if self.pending.remove(&id).is_some() {
            events.emit(
                Some(session_id),
                clock.now_ms(),
                EngineEvent::InteractionCancelled { id },
            );
            true
        } else {
            false
        }
    }

    pub(crate) fn reply(
        &mut self,
        interaction_id: InteractionId,
        response: InteractionResponse,
        current_generation: u64,
        session_id: SessionId,
        events: &mut EventHub,
        clock: &dyn Clock,
    ) -> Result<()> {
        let Some(entry) = self.pending.get(&interaction_id) else {
            return Err(
                EngineError::new(ErrorCode::NotFound, "interaction not found")
                    .with_detail("interaction_id", interaction_id.to_string()),
            );
        };
        if entry.generation != current_generation {
            self.pending.remove(&interaction_id);
            return Err(EngineError::new(
                ErrorCode::InvalidState,
                "interaction belongs to a superseded generation",
            )
            .with_detail("interaction_id", interaction_id.to_string()));
        }
        if entry.tx.is_closed() {
            return Err(EngineError::new(
                ErrorCode::InvalidState,
                "interaction is no longer active",
            )
            .with_detail("interaction_id", interaction_id.to_string()));
        }
        response.validate_for(&entry.request)?;
        let removed = self
            .pending
            .remove(&interaction_id)
            .expect("entry checked above");
        events.emit(
            Some(session_id),
            clock.now_ms(),
            EngineEvent::InteractionResolved {
                id: interaction_id,
                response: response.clone(),
            },
        );
        let _ = removed.tx.send(response);
        Ok(())
    }

    pub(crate) fn cancel_generation(&mut self, generation: u64) {
        self.pending
            .retain(|_, entry| entry.generation != generation);
    }

    pub(crate) fn cancel_generation_with_events(
        &mut self,
        generation: u64,
        session_id: SessionId,
        events: &mut EventHub,
        clock: &dyn Clock,
    ) {
        let mut removed: Vec<(u64, InteractionId)> = self
            .pending
            .iter()
            .filter_map(|(&id, entry)| {
                (entry.generation == generation).then_some((entry.order, id))
            })
            .collect();
        removed.sort_by_key(|(order, _)| *order);
        for (_, id) in removed {
            if self.pending.remove(&id).is_some() {
                events.emit(
                    Some(session_id),
                    clock.now_ms(),
                    EngineEvent::InteractionCancelled { id },
                );
            }
        }
    }

    pub(crate) fn cancel_all(&mut self) {
        self.pending.clear();
    }

    pub(crate) fn pending_requests(&self) -> Vec<InteractionRequest> {
        let mut ordered: Vec<(u64, InteractionRequest)> = self
            .pending
            .values()
            .map(|entry| (entry.order, entry.request.clone()))
            .collect();
        ordered.sort_by_key(|(order, _)| *order);
        ordered.into_iter().map(|(_, req)| req).collect()
    }
}

pub(crate) async fn await_interaction_response<F: FnOnce()>(
    rx: oneshot::Receiver<InteractionResponse>,
    cancel: &CancellationToken,
    on_cancel_or_drop: F,
) -> Result<InteractionResponse> {
    let mut guard = CleanupGuard::new(on_cancel_or_drop);
    match race_cancel(cancel, rx).await {
        Some(Ok(response)) => {
            guard.disarm();
            Ok(response)
        }
        Some(Err(_)) | None => Err(EngineError::new(
            ErrorCode::Cancelled,
            "interaction cancelled",
        )),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use mewmal_core::{AskUserOutcome, ToolApprovalDecision, ToolApprovalPreview, ToolCall};
    use serde_json::json;

    use super::*;

    struct FixedClock(u64);

    impl Clock for FixedClock {
        fn now_ms(&self) -> u64 {
            self.0
        }
    }

    fn approval_kind() -> InteractionKind {
        InteractionKind::ToolApproval {
            call: ToolCall {
                id: mewmal_core::CallId::parse("call-1").unwrap(),
                name: "mutate".into(),
                arguments: json!({}),
                provider_state: None,
            },
            preview: ToolApprovalPreview::default(),
        }
    }

    #[test]
    fn stale_generation_reply_removes_entry_and_returns_invalid_state() {
        let mut broker = InteractionBroker::default();
        let session_id = SessionId::new();
        let (mut events, _) = EventHub::new(session_id, 1, 16, Vec::new());
        let clock = FixedClock(10);

        let (id, _rx) = broker.register(approval_kind(), 1, session_id, &mut events, &clock);
        assert_eq!(broker.pending_requests().len(), 1);

        let err = broker
            .reply(
                id,
                InteractionResponse::ToolApproval(ToolApprovalDecision::Approve),
                2,
                session_id,
                &mut events,
                &clock,
            )
            .unwrap_err();
        assert_eq!(err.code, ErrorCode::InvalidState);
        assert!(broker.pending_requests().is_empty());
    }

    #[test]
    fn invalid_reply_keeps_pending_and_drop_guard_cleans_up_on_cancel() {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .enable_time()
            .build()
            .unwrap();
        rt.block_on(async {
            let broker = Mutex::new(InteractionBroker::default());
            let session_id = SessionId::new();
            let (mut events, _) = EventHub::new(session_id, 1, 16, Vec::new());
            let clock = FixedClock(20);

            let (id, rx) = broker.lock().unwrap().register(
                approval_kind(),
                1,
                session_id,
                &mut events,
                &clock,
            );

            let invalid = broker
                .lock()
                .unwrap()
                .reply(
                    id,
                    InteractionResponse::AskUser(AskUserOutcome::Cancelled),
                    1,
                    session_id,
                    &mut events,
                    &clock,
                )
                .unwrap_err();
            assert_eq!(invalid.code, ErrorCode::InvalidInput);
            assert_eq!(broker.lock().unwrap().pending_requests().len(), 1);

            let cancel = CancellationToken::new();
            cancel.cancel();
            let err = await_interaction_response(rx, &cancel, || {
                broker.lock().unwrap().remove(id);
            })
            .await
            .unwrap_err();
            assert_eq!(err.code, ErrorCode::Cancelled);
            assert!(broker.lock().unwrap().pending_requests().is_empty());

            let (closed_id, closed_rx) = broker.lock().unwrap().register(
                approval_kind(),
                1,
                session_id,
                &mut events,
                &clock,
            );
            let seq_before = events.current_seq();
            drop(closed_rx);
            let closed_err = broker
                .lock()
                .unwrap()
                .reply(
                    closed_id,
                    InteractionResponse::ToolApproval(ToolApprovalDecision::Approve),
                    1,
                    session_id,
                    &mut events,
                    &clock,
                )
                .unwrap_err();
            assert_eq!(closed_err.code, ErrorCode::InvalidState);
            assert_eq!(events.current_seq(), seq_before);
            assert_eq!(broker.lock().unwrap().pending_requests().len(), 1);
        });
    }

    #[test]
    fn cancel_generation_with_events_removes_entries_in_order_and_rejects_subsequent_reply() {
        let mut broker = InteractionBroker::default();
        let session_id = SessionId::new();
        let (mut events, _) = EventHub::new(session_id, 1, 16, Vec::new());
        let clock = FixedClock(30);

        let (id1, _rx1) = broker.register(approval_kind(), 1, session_id, &mut events, &clock);
        let (id2, _rx2) = broker.register(approval_kind(), 1, session_id, &mut events, &clock);
        let (id_other, _rx_other) =
            broker.register(approval_kind(), 2, session_id, &mut events, &clock);

        let before = events.current_seq();
        broker.cancel_generation_with_events(1, session_id, &mut events, &clock);
        let after = events.current_seq();
        assert_eq!(after, before + 2);

        let err = broker
            .reply(
                id1,
                InteractionResponse::ToolApproval(ToolApprovalDecision::Approve),
                1,
                session_id,
                &mut events,
                &clock,
            )
            .unwrap_err();
        assert_eq!(err.code, ErrorCode::NotFound);

        assert!(!broker.cancel_interaction(id2, session_id, &mut events, &clock));
        assert_eq!(events.current_seq(), after);

        let remaining = broker.pending_requests();
        assert_eq!(remaining.len(), 1);
        assert_eq!(remaining[0].id, id_other);
    }
}
