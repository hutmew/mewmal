use std::collections::VecDeque;
use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use tokio::sync::watch;
use tokio_util::sync::CancellationToken;

use crate::engine::EngineConfig;
use crate::error::{EngineError, ErrorCode};
use crate::event::{
    ActiveTurnSnapshot, EventEnvelope, EventSubscription, SessionEvent, SessionState,
    SubscriberWakeups, SubscriptionSender, subscription_channel,
};
use crate::id::{ModelRef, SessionId, TurnId};
use crate::message::{
    AssistantMessage, AssistantPart, ContentPart, Message, TurnStatus, UserMessage,
    project_messages_for_request, validate_user_parts,
};
use crate::model::{ApiFormat, Usage};
use crate::provider::{
    CompletionOutput, CompletionRequest, CompletionSink, CompletionStatus, LlmProvider,
};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CreateSessionParams {
    pub model: ModelRef,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_prompt: Option<String>,
}

impl CreateSessionParams {
    pub const fn new(model: ModelRef) -> Self {
        Self {
            model,
            system_prompt: None,
        }
    }

    pub fn with_system_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.system_prompt = Some(prompt.into());
        self
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionSnapshot {
    pub session_id: SessionId,
    pub model: ModelRef,
    pub system_prompt: Option<String>,
    pub state: SessionState,
    pub seq: u64,
    pub messages: Vec<Message>,
    pub active_turn: Option<ActiveTurnSnapshot>,
    pub usage: Usage,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionSummary {
    pub session_id: SessionId,
    pub model: ModelRef,
    pub state: SessionState,
    pub seq: u64,
    pub created_at_ms: i64,
}

pub(crate) fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_millis()).unwrap_or(i64::MAX))
}

pub(crate) fn is_cleanup_done(rx: &watch::Receiver<bool>) -> bool {
    *rx.borrow() || rx.has_changed().is_err()
}

pub(crate) async fn wait_for_cleanup(mut rx: watch::Receiver<bool>) {
    let _ = rx.wait_for(|&done| done).await;
}

#[derive(Default)]
#[must_use]
pub(crate) struct CloseSignals {
    cancel: Option<CancellationToken>,
    subscribers: SubscriberWakeups,
}

impl CloseSignals {
    pub(crate) fn send(self) {
        if let Some(cancel) = self.cancel {
            cancel.cancel();
        }
        self.subscribers.wake();
    }
}

enum SessionLifecycle {
    Idle,
    Running {
        turn_id: TurnId,
        cancel: CancellationToken,
        done: watch::Receiver<bool>,
        active: ActiveTurnAccumulator,
    },
    Closed,
}

impl SessionLifecycle {
    fn as_state(&self) -> SessionState {
        match self {
            Self::Idle => SessionState::Idle,
            Self::Running { turn_id, .. } => SessionState::Running { turn_id: *turn_id },
            Self::Closed => SessionState::Closed,
        }
    }
}

struct ActiveTurnAccumulator {
    model: ModelRef,
    api_format: ApiFormat,
    text: String,
    reasoning: String,
    parts: Vec<AssistantPart>,
}

impl ActiveTurnAccumulator {
    fn new(model: ModelRef, api_format: ApiFormat) -> Self {
        Self {
            model,
            api_format,
            text: String::new(),
            reasoning: String::new(),
            parts: Vec::new(),
        }
    }

    fn push_text_delta(&mut self, delta: &str) {
        self.text.push_str(delta);
        if delta.is_empty() {
            return;
        }
        if let Some(AssistantPart::Text { text }) = self.parts.last_mut() {
            text.push_str(delta);
        } else {
            self.parts.push(AssistantPart::Text {
                text: delta.to_owned(),
            });
        }
    }

    fn push_reasoning_delta(&mut self, delta: &str) {
        self.reasoning.push_str(delta);
        if delta.is_empty() {
            return;
        }
        if let Some(AssistantPart::Reasoning {
            text,
            provider_state: None,
        }) = self.parts.last_mut()
        {
            text.push_str(delta);
        } else {
            self.parts.push(AssistantPart::Reasoning {
                text: delta.to_owned(),
                provider_state: None,
            });
        }
    }

    fn to_snapshot(&self, turn_id: TurnId) -> ActiveTurnSnapshot {
        ActiveTurnSnapshot {
            turn_id,
            model: self.model.clone(),
            text: self.text.clone(),
            reasoning: self.reasoning.clone(),
        }
    }

    fn into_partial_message(
        self,
        turn_id: TurnId,
        status: TurnStatus,
        created_at_ms: i64,
    ) -> Option<AssistantMessage> {
        if self.parts.is_empty() {
            return None;
        }
        Some(AssistantMessage {
            turn_id,
            model: self.model,
            api_format: self.api_format,
            parts: self.parts,
            status,
            usage: None,
            created_at_ms,
        })
    }
}

struct SessionInner {
    session_id: SessionId,
    replay_capacity: usize,
    model: ModelRef,
    lifecycle: SessionLifecycle,
    seq: u64,
    messages: Vec<Message>,
    usage: Usage,
    replay: VecDeque<EventEnvelope>,
    next_subscriber_id: u64,
    subscribers: Vec<SubscriptionSender>,
}

impl SessionInner {
    fn record_event(&mut self, event: SessionEvent) -> EventEnvelope {
        self.seq += 1;
        let envelope = EventEnvelope {
            seq: self.seq,
            timestamp_ms: now_ms(),
            session_id: self.session_id,
            event,
        };

        if self.replay.len() == self.replay_capacity {
            self.replay.pop_front();
        }
        self.replay.push_back(envelope.clone());
        envelope
    }

    fn publish_event(&mut self, event: SessionEvent) -> SubscriberWakeups {
        let envelope = self.record_event(event);
        let mut wakeups = SubscriberWakeups::default();
        self.subscribers
            .retain(|sub| sub.try_deliver(envelope.clone(), &mut wakeups));
        wakeups
    }

    fn commit_turn_start(
        &mut self,
        turn_id: TurnId,
        user_message: UserMessage,
        api_format: ApiFormat,
        cancel: CancellationToken,
        done: watch::Receiver<bool>,
    ) -> (Vec<Message>, SubscriberWakeups) {
        let active_model = self.model.clone();
        let active = ActiveTurnAccumulator::new(active_model.clone(), api_format);
        self.lifecycle = SessionLifecycle::Running {
            turn_id,
            cancel,
            done,
            active,
        };
        self.messages.push(Message::User(user_message.clone()));
        let request_messages =
            project_messages_for_request(&self.messages, &self.model, api_format);
        let wakeups = self.publish_event(SessionEvent::TurnStarted {
            turn_id,
            model: active_model,
            user_message,
        });
        (request_messages, wakeups)
    }

    fn is_running_turn(&self, turn_id: TurnId) -> bool {
        matches!(
            self.lifecycle,
            SessionLifecycle::Running {
                turn_id: active_id,
                ..
            } if active_id == turn_id
        )
    }
}

pub(crate) struct Session {
    id: SessionId,
    created_at_ms: i64,
    system_prompt: Option<String>,
    config: Arc<EngineConfig>,
    inner: Mutex<SessionInner>,
}

impl Session {
    pub(crate) fn new(
        config: Arc<EngineConfig>,
        model: ModelRef,
        system_prompt: Option<String>,
    ) -> Self {
        let id = SessionId::new();
        let replay_capacity = config.replay_capacity();
        Self {
            id,
            created_at_ms: now_ms(),
            system_prompt,
            config,
            inner: Mutex::new(SessionInner {
                session_id: id,
                replay_capacity,
                model,
                lifecycle: SessionLifecycle::Idle,
                seq: 0,
                messages: Vec::new(),
                usage: Usage::default(),
                replay: VecDeque::with_capacity(replay_capacity.min(1_024)),
                next_subscriber_id: 1,
                subscribers: Vec::new(),
            }),
        }
    }

    pub(crate) const fn id(&self) -> SessionId {
        self.id
    }

    fn lock_inner(&self) -> MutexGuard<'_, SessionInner> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub(crate) fn snapshot(&self) -> SessionSnapshot {
        let inner = self.lock_inner();
        let (state, active_turn) = match &inner.lifecycle {
            SessionLifecycle::Idle => (SessionState::Idle, None),
            SessionLifecycle::Running {
                turn_id, active, ..
            } => (
                SessionState::Running { turn_id: *turn_id },
                Some(active.to_snapshot(*turn_id)),
            ),
            SessionLifecycle::Closed => (SessionState::Closed, None),
        };
        SessionSnapshot {
            session_id: self.id,
            model: inner.model.clone(),
            system_prompt: self.system_prompt.clone(),
            state,
            seq: inner.seq,
            messages: inner.messages.clone(),
            active_turn,
            usage: inner.usage,
        }
    }

    pub(crate) fn summary(&self) -> SessionSummary {
        let inner = self.lock_inner();
        SessionSummary {
            session_id: self.id,
            model: inner.model.clone(),
            state: inner.lifecycle.as_state(),
            seq: inner.seq,
            created_at_ms: self.created_at_ms,
        }
    }

    pub(crate) fn subscribe(
        self: &Arc<Self>,
        after_seq: Option<u64>,
    ) -> Result<EventSubscription, EngineError> {
        let mut inner = self.lock_inner();
        if matches!(inner.lifecycle, SessionLifecycle::Closed) {
            return Err(EngineError::invalid_state(
                "cannot subscribe to a closed session",
            ));
        }

        let replay = match after_seq {
            None => VecDeque::new(),
            Some(cursor) if cursor > inner.seq => {
                return Err(EngineError::invalid_state(
                    "requested after_seq is ahead of current session sequence",
                )
                .with_detail("requested_after_seq", cursor)
                .with_detail("current_seq", inner.seq));
            }
            Some(cursor) => {
                if cursor < inner.seq
                    && let Some(oldest) = inner.replay.front()
                    && cursor.saturating_add(1) < oldest.seq
                {
                    return Err(EngineError::invalid_state(
                        "requested after_seq has been evicted from replay buffer",
                    )
                    .with_detail("requested_after_seq", cursor)
                    .with_detail("oldest_available_seq", oldest.seq)
                    .with_detail("current_seq", inner.seq));
                }
                inner
                    .replay
                    .iter()
                    .filter(|env| env.seq > cursor)
                    .cloned()
                    .collect()
            }
        };

        inner.subscribers.retain(|sub| !sub.is_closed());
        let subscription_id = inner.next_subscriber_id;
        inner.next_subscriber_id += 1;
        let (sender, subscription) = subscription_channel(
            subscription_id,
            self.id,
            Arc::downgrade(self),
            replay,
            self.config.subscriber_capacity(),
        );
        inner.subscribers.push(sender);
        drop(inner);

        Ok(subscription)
    }

    pub(crate) fn unregister_subscriber(&self, subscription_id: u64) {
        let mut inner = self.lock_inner();
        inner
            .subscribers
            .retain(|sub| sub.id() != subscription_id && !sub.is_closed());
    }

    pub(crate) async fn send_message(
        self: &Arc<Self>,
        parts: Vec<ContentPart>,
    ) -> Result<TurnId, EngineError> {
        let rt = tokio::runtime::Handle::try_current()
            .map_err(|_| EngineError::internal("send_message requires an active tokio runtime"))?;

        let (turn_id, cancel, done_tx, provider, request, wakeups) = {
            let mut inner = self.lock_inner();
            match inner.lifecycle {
                SessionLifecycle::Closed => {
                    return Err(EngineError::invalid_state(
                        "cannot send message to a closed session",
                    ));
                }
                SessionLifecycle::Running { .. } => {
                    return Err(EngineError::conflict("turn already running in session"));
                }
                SessionLifecycle::Idle => {}
            }

            validate_user_parts(&parts)?;

            let model_spec = self.config.model(&inner.model).ok_or_else(|| {
                EngineError::internal("active session model missing from engine registry")
            })?;
            let provider = self
                .config
                .provider(&model_spec.provider_id)
                .ok_or_else(|| {
                    EngineError::internal("active session provider missing from engine registry")
                })?;

            let turn_id = TurnId::new();
            let cancel = CancellationToken::new();
            let (done_tx, done_rx) = watch::channel(false);
            let user_message = UserMessage {
                parts,
                created_at_ms: now_ms(),
            };

            let provider_id = model_spec.provider_id.clone();
            let api_format = model_spec.api_format;
            let model_id = model_spec.model_id.clone();
            let max_output_tokens = model_spec.max_output_tokens;
            let system_prompt = self.system_prompt.clone();

            let (request_messages, wakeups) =
                inner.commit_turn_start(turn_id, user_message, api_format, cancel.clone(), done_rx);

            let request = CompletionRequest {
                provider_id,
                api_format,
                model_id,
                max_output_tokens,
                system_prompt,
                messages: request_messages,
            };

            (turn_id, cancel, done_tx, provider, request, wakeups)
        };

        let guard = TurnDropGuard {
            session: Arc::downgrade(self),
            turn_id,
            completed: false,
            done_tx,
        };
        rt.spawn(run_turn(guard, provider, request, cancel));
        wakeups.wake();

        Ok(turn_id)
    }

    pub(crate) fn cancel_turn(&self) -> Result<bool, EngineError> {
        let cancel = match &self.lock_inner().lifecycle {
            SessionLifecycle::Running { cancel, .. } => cancel.clone(),
            SessionLifecycle::Idle => return Ok(false),
            SessionLifecycle::Closed => {
                return Err(EngineError::invalid_state(
                    "cannot cancel turn on a closed session",
                ));
            }
        };
        cancel.cancel();
        Ok(true)
    }

    pub(crate) fn set_model(&self, model: ModelRef) -> Result<ModelRef, EngineError> {
        let mut inner = self.lock_inner();
        match inner.lifecycle {
            SessionLifecycle::Closed => {
                return Err(EngineError::invalid_state(
                    "cannot change model on a closed session",
                ));
            }
            SessionLifecycle::Running { .. } => {
                return Err(EngineError::conflict(
                    "cannot change model while a turn is running",
                ));
            }
            SessionLifecycle::Idle => {}
        }

        if self.config.model(&model).is_none() {
            return Err(EngineError::invalid_input("unknown model")
                .with_detail("provider_id", model.provider_id.as_str())
                .with_detail("model_id", model.model_id.as_str()));
        }

        let previous_model = std::mem::replace(&mut inner.model, model.clone());
        let wakeups = inner.publish_event(SessionEvent::ModelChanged {
            previous_model,
            current_model: model.clone(),
        });
        drop(inner);
        wakeups.wake();

        Ok(model)
    }

    pub(crate) fn begin_close(&self) -> (Option<watch::Receiver<bool>>, CloseSignals) {
        let mut inner = self.lock_inner();
        let (cancel, done) = match std::mem::replace(&mut inner.lifecycle, SessionLifecycle::Closed)
        {
            SessionLifecycle::Closed => return (None, CloseSignals::default()),
            SessionLifecycle::Idle => (None, None),
            SessionLifecycle::Running { cancel, done, .. } => (Some(cancel), Some(done)),
        };
        let subscribers = inner.publish_event(SessionEvent::SessionClosed);
        inner.subscribers.clear();
        (
            done,
            CloseSignals {
                cancel,
                subscribers,
            },
        )
    }

    fn emit_text_delta(&self, turn_id: TurnId, delta: String) {
        let mut inner = self.lock_inner();
        match &mut inner.lifecycle {
            SessionLifecycle::Running {
                turn_id: active_id,
                active,
                ..
            } if *active_id == turn_id => {
                active.push_text_delta(&delta);
            }
            _ => return,
        }
        let wakeups = inner.publish_event(SessionEvent::TextDelta { turn_id, delta });
        drop(inner);
        wakeups.wake();
    }

    fn emit_reasoning_delta(&self, turn_id: TurnId, delta: String) {
        let mut inner = self.lock_inner();
        match &mut inner.lifecycle {
            SessionLifecycle::Running {
                turn_id: active_id,
                active,
                ..
            } if *active_id == turn_id => {
                active.push_reasoning_delta(&delta);
            }
            _ => return,
        }
        let wakeups = inner.publish_event(SessionEvent::ReasoningDelta { turn_id, delta });
        drop(inner);
        wakeups.wake();
    }

    fn finish_turn(&self, turn_id: TurnId, result: Result<CompletionOutput, EngineError>) {
        let mut inner = self.lock_inner();
        if !inner.is_running_turn(turn_id) {
            return;
        }
        let SessionLifecycle::Running { active, .. } =
            std::mem::replace(&mut inner.lifecycle, SessionLifecycle::Idle)
        else {
            unreachable!("checked active running turn before replacing lifecycle");
        };
        let completed_at = now_ms();

        let event = match result {
            Ok(output) => {
                let status = match output.status {
                    CompletionStatus::Completed => TurnStatus::Completed,
                    CompletionStatus::Incomplete => TurnStatus::Incomplete,
                };
                if let Some(usage) = output.usage {
                    inner.usage.accumulate(usage);
                }
                let message = AssistantMessage {
                    turn_id,
                    model: active.model,
                    api_format: active.api_format,
                    parts: output.parts,
                    status,
                    usage: output.usage,
                    created_at_ms: completed_at,
                };
                inner.messages.push(Message::Assistant(message.clone()));
                SessionEvent::TurnCompleted { turn_id, message }
            }
            Err(error) if error.code == ErrorCode::Cancelled => {
                let partial_message =
                    active.into_partial_message(turn_id, TurnStatus::Cancelled, completed_at);
                if let Some(ref message) = partial_message {
                    inner.messages.push(Message::Assistant(message.clone()));
                }
                SessionEvent::TurnCancelled {
                    turn_id,
                    partial_message,
                }
            }
            Err(error) => {
                let partial_message =
                    active.into_partial_message(turn_id, TurnStatus::Failed, completed_at);
                if let Some(ref message) = partial_message {
                    inner.messages.push(Message::Assistant(message.clone()));
                }
                SessionEvent::TurnFailed {
                    turn_id,
                    error,
                    partial_message,
                }
            }
        };
        let wakeups = inner.publish_event(event);
        drop(inner);
        wakeups.wake();
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        let (_, signals) = self.begin_close();
        signals.send();
    }
}

struct TurnDropGuard {
    session: Weak<Session>,
    turn_id: TurnId,
    completed: bool,
    done_tx: watch::Sender<bool>,
}

impl CompletionSink for TurnDropGuard {
    fn emit_text_delta(&self, delta: String) {
        if let Some(session) = self.session.upgrade() {
            session.emit_text_delta(self.turn_id, delta);
        }
    }

    fn emit_reasoning_delta(&self, delta: String) {
        if let Some(session) = self.session.upgrade() {
            session.emit_reasoning_delta(self.turn_id, delta);
        }
    }
}

impl TurnDropGuard {
    fn finish(&mut self, result: Result<CompletionOutput, EngineError>) {
        if let Some(session) = self.session.upgrade() {
            session.finish_turn(self.turn_id, result);
        }
        self.completed = true;
        let _ = self.done_tx.send(true);
    }
}

impl Drop for TurnDropGuard {
    fn drop(&mut self) {
        if !self.completed {
            self.finish(Err(EngineError::internal(
                "provider task aborted before completion",
            )));
        }
    }
}

async fn run_turn(
    mut guard: TurnDropGuard,
    provider: Arc<dyn LlmProvider>,
    request: CompletionRequest,
    cancel: CancellationToken,
) {
    let result = if cancel.is_cancelled() {
        Err(EngineError::cancelled(
            "turn cancelled before provider dispatch",
        ))
    } else {
        provider.complete(request, &guard, cancel).await
    };
    drop(provider);
    guard.finish(result);
}

#[derive(Clone)]
pub struct SessionHandle {
    session: Arc<Session>,
}

impl SessionHandle {
    pub(crate) fn new(session: Arc<Session>) -> Self {
        Self { session }
    }

    pub fn id(&self) -> SessionId {
        self.session.id()
    }

    pub fn snapshot(&self) -> SessionSnapshot {
        self.session.snapshot()
    }

    pub fn subscribe(&self, after_seq: Option<u64>) -> Result<EventSubscription, EngineError> {
        self.session.subscribe(after_seq)
    }

    pub async fn send_message(&self, parts: Vec<ContentPart>) -> Result<TurnId, EngineError> {
        self.session.send_message(parts).await
    }

    pub fn cancel_turn(&self) -> Result<bool, EngineError> {
        self.session.cancel_turn()
    }

    pub fn set_model(&self, model: ModelRef) -> Result<ModelRef, EngineError> {
        self.session.set_model(model)
    }
}

impl fmt::Debug for SessionHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SessionHandle")
            .field("session_id", &self.session.id())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use crate::engine::Engine;
    use crate::error::EngineError;
    use crate::id::{ModelId, ModelRef, ProviderId};
    use crate::model::{ApiFormat, ModelSpec};
    use crate::provider::{
        CompletionOutput, CompletionRequest, CompletionSink, CompletionStatus, LlmProvider,
    };
    use crate::session::CreateSessionParams;
    use async_trait::async_trait;
    use tokio_util::sync::CancellationToken;

    struct IdleTestProvider;

    #[async_trait]
    impl LlmProvider for IdleTestProvider {
        async fn complete(
            &self,
            _request: CompletionRequest,
            _sink: &dyn CompletionSink,
            _cancel: CancellationToken,
        ) -> Result<CompletionOutput, EngineError> {
            Ok(CompletionOutput {
                status: CompletionStatus::Completed,
                parts: Vec::new(),
                usage: None,
            })
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn dropping_subscriptions_on_idle_session_reclaims_subscribers_without_events() {
        let provider_id = ProviderId::new("idle-provider").unwrap();
        let model_id = ModelId::new("idle-model").unwrap();
        let model = ModelRef::new(provider_id.clone(), model_id.clone());
        let engine = Engine::builder()
            .provider(provider_id.clone(), Arc::new(IdleTestProvider))
            .model(ModelSpec {
                provider_id,
                model_id,
                display_name: "Idle Model".to_owned(),
                api_format: ApiFormat::OpenAiResponses,
                max_output_tokens: 128,
            })
            .build()
            .unwrap();

        let (handle, _) = engine
            .create_session(CreateSessionParams::new(model))
            .unwrap();

        for _ in 0..200 {
            let sub = handle.subscribe(None).unwrap();
            drop(sub);
        }
        assert!(handle.session.lock_inner().subscribers.is_empty());
        assert_eq!(handle.snapshot().seq, 0);

        let mut tasks = Vec::with_capacity(200);
        for _ in 0..200 {
            let h = handle.clone();
            tasks.push(tokio::spawn(async move {
                let sub = h.subscribe(None).unwrap();
                tokio::task::yield_now().await;
                drop(sub);
            }));
        }
        for task in tasks {
            task.await.unwrap();
        }

        assert!(handle.session.lock_inner().subscribers.is_empty());
        assert_eq!(handle.snapshot().seq, 0);
    }
}
