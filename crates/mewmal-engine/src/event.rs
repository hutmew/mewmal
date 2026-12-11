use std::collections::VecDeque;
use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Weak};

use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;

use crate::error::EngineError;
use crate::id::{ModelRef, SessionId, TurnId};
use crate::message::{AssistantMessage, UserMessage};
use crate::session::Session;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum SessionState {
    Idle,
    Running { turn_id: TurnId },
    Closed,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActiveTurnSnapshot {
    pub turn_id: TurnId,
    pub model: ModelRef,
    pub text: String,
    pub reasoning: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EventEnvelope {
    pub seq: u64,
    pub timestamp_ms: i64,
    pub session_id: SessionId,
    pub event: SessionEvent,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum SessionEvent {
    TurnStarted {
        turn_id: TurnId,
        model: ModelRef,
        user_message: UserMessage,
    },
    TextDelta {
        turn_id: TurnId,
        delta: String,
    },
    ReasoningDelta {
        turn_id: TurnId,
        delta: String,
    },
    TurnCompleted {
        turn_id: TurnId,
        message: AssistantMessage,
    },
    TurnCancelled {
        turn_id: TurnId,
        partial_message: Option<AssistantMessage>,
    },
    TurnFailed {
        turn_id: TurnId,
        error: EngineError,
        partial_message: Option<AssistantMessage>,
    },
    ModelChanged {
        previous_model: ModelRef,
        current_model: ModelRef,
    },
    SessionClosed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SubscriptionClosedReason {
    Lagged,
    SessionClosed,
}

#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SubscriptionItem {
    Event(EventEnvelope),
    Closed(SubscriptionClosedReason),
}

pub(crate) struct SubscriptionSender {
    id: u64,
    tx: mpsc::Sender<EventEnvelope>,
    lagged: Arc<AtomicBool>,
}

impl SubscriptionSender {
    pub(crate) const fn id(&self) -> u64 {
        self.id
    }

    pub(crate) fn is_closed(&self) -> bool {
        self.tx.is_closed()
    }

    pub(crate) fn try_deliver(&self, envelope: EventEnvelope) -> bool {
        match self.tx.try_send(envelope) {
            Ok(()) => true,
            Err(mpsc::error::TrySendError::Full(_)) => {
                self.lagged.store(true, Ordering::Release);
                false
            }
            Err(mpsc::error::TrySendError::Closed(_)) => false,
        }
    }

    pub(crate) fn deliver_final(self, envelope: EventEnvelope) {
        if matches!(
            self.tx.try_send(envelope),
            Err(mpsc::error::TrySendError::Full(_))
        ) {
            self.lagged.store(true, Ordering::Release);
        }
        drop(self.tx);
    }
}

pub(crate) fn subscription_channel(
    subscription_id: u64,
    session_id: SessionId,
    session: Weak<Session>,
    replay: VecDeque<EventEnvelope>,
    capacity: usize,
) -> (SubscriptionSender, EventSubscription) {
    let (tx, live) = mpsc::channel(capacity);
    let lagged = Arc::new(AtomicBool::new(false));
    let sender = SubscriptionSender {
        id: subscription_id,
        tx,
        lagged: Arc::clone(&lagged),
    };
    let subscription = EventSubscription {
        subscription_id,
        session_id,
        session,
        replay,
        live,
        lagged,
        closed_emitted: false,
    };
    (sender, subscription)
}

pub struct EventSubscription {
    subscription_id: u64,
    session_id: SessionId,
    session: Weak<Session>,
    replay: VecDeque<EventEnvelope>,
    live: mpsc::Receiver<EventEnvelope>,
    lagged: Arc<AtomicBool>,
    closed_emitted: bool,
}

impl Drop for EventSubscription {
    fn drop(&mut self) {
        self.live.close();
        if let Some(session) = self.session.upgrade() {
            session.unregister_subscriber(self.subscription_id);
        }
    }
}

impl EventSubscription {
    pub const fn session_id(&self) -> SessionId {
        self.session_id
    }

    pub async fn recv(&mut self) -> Option<SubscriptionItem> {
        if self.closed_emitted {
            return None;
        }
        if let Some(envelope) = self.replay.pop_front() {
            return Some(SubscriptionItem::Event(envelope));
        }
        match self.live.recv().await {
            Some(envelope) => Some(SubscriptionItem::Event(envelope)),
            None => {
                self.closed_emitted = true;
                let reason = if self.lagged.load(Ordering::Acquire) {
                    SubscriptionClosedReason::Lagged
                } else {
                    SubscriptionClosedReason::SessionClosed
                };
                Some(SubscriptionItem::Closed(reason))
            }
        }
    }
}

impl fmt::Debug for EventSubscription {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EventSubscription")
            .field("session_id", &self.session_id)
            .field("replay_len", &self.replay.len())
            .field("closed_emitted", &self.closed_emitted)
            .finish()
    }
}
