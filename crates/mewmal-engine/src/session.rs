use std::collections::VecDeque;
use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

use crate::engine::EngineConfig;
use crate::error::{EngineError, ErrorCode};
use crate::event::{
    ActiveTurnSnapshot, EventEnvelope, EventSubscription, SessionEvent, SessionState,
    SubscriptionSender, subscription_channel,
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

enum SessionLifecycle {
    Idle,
    Running {
        turn_id: TurnId,
        cancel: CancellationToken,
        task: JoinHandle<()>,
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

    fn publish_event(&mut self, event: SessionEvent) {
        let envelope = self.record_event(event);
        self.subscribers
            .retain(|sub| sub.try_deliver(envelope.clone()));
    }

    fn publish_session_closed(&mut self) {
        let envelope = self.record_event(SessionEvent::SessionClosed);
        for sub in self.subscribers.drain(..) {
            sub.deliver_final(envelope.clone());
        }
    }

    fn start_turn(
        &mut self,
        turn_id: TurnId,
        user_message: UserMessage,
        api_format: ApiFormat,
        cancel: CancellationToken,
        spawn_task: impl FnOnce(Vec<Message>) -> JoinHandle<()>,
    ) {
        self.messages.push(Message::User(user_message.clone()));
        let request_messages =
            project_messages_for_request(&self.messages, &self.model, api_format);
        let active_model = self.model.clone();
        let active = ActiveTurnAccumulator::new(active_model.clone(), api_format);
        self.publish_event(SessionEvent::TurnStarted {
            turn_id,
            model: active_model,
            user_message,
        });
        let task = spawn_task(request_messages);
        self.lifecycle = SessionLifecycle::Running {
            turn_id,
            cancel,
            task,
            active,
        };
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
        &self,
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

        let (sender, subscription) =
            subscription_channel(self.id, replay, self.config.subscriber_capacity());
        inner.subscribers.push(sender);

        Ok(subscription)
    }

    pub(crate) async fn send_message(
        self: &Arc<Self>,
        parts: Vec<ContentPart>,
    ) -> Result<TurnId, EngineError> {
        let rt = tokio::runtime::Handle::try_current()
            .map_err(|_| EngineError::internal("send_message requires an active tokio runtime"))?;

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
        let user_message = UserMessage {
            parts,
            created_at_ms: now_ms(),
        };

        let provider_id = model_spec.provider_id.clone();
        let api_format = model_spec.api_format;
        let model_id = model_spec.model_id.clone();
        let max_output_tokens = model_spec.max_output_tokens;
        let system_prompt = self.system_prompt.clone();
        let session_arc = Arc::clone(self);
        let task_cancel = cancel.clone();

        inner.start_turn(
            turn_id,
            user_message,
            api_format,
            cancel,
            move |request_messages| {
                let request = CompletionRequest {
                    provider_id,
                    api_format,
                    model_id,
                    max_output_tokens,
                    system_prompt,
                    messages: request_messages,
                };
                rt.spawn(run_turn(
                    session_arc,
                    provider,
                    turn_id,
                    request,
                    task_cancel,
                ))
            },
        );

        Ok(turn_id)
    }

    pub(crate) fn cancel_turn(&self) -> Result<bool, EngineError> {
        let inner = self.lock_inner();
        match &inner.lifecycle {
            SessionLifecycle::Running { cancel, .. } => {
                cancel.cancel();
                Ok(true)
            }
            SessionLifecycle::Idle => Ok(false),
            SessionLifecycle::Closed => Err(EngineError::invalid_state(
                "cannot cancel turn on a closed session",
            )),
        }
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
        inner.publish_event(SessionEvent::ModelChanged {
            previous_model,
            current_model: model.clone(),
        });

        Ok(model)
    }

    pub(crate) async fn close(&self) {
        let join_handle = {
            let mut inner = self.lock_inner();
            let handle = match std::mem::replace(&mut inner.lifecycle, SessionLifecycle::Closed) {
                SessionLifecycle::Closed => return,
                SessionLifecycle::Idle => None,
                SessionLifecycle::Running { cancel, task, .. } => {
                    cancel.cancel();
                    Some(task)
                }
            };
            inner.publish_session_closed();
            handle
        };

        if let Some(handle) = join_handle {
            let _ = handle.await;
        }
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
        inner.publish_event(SessionEvent::TextDelta { turn_id, delta });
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
        inner.publish_event(SessionEvent::ReasoningDelta { turn_id, delta });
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

        match result {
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
                inner.publish_event(SessionEvent::TurnCompleted { turn_id, message });
            }
            Err(error) if error.code == ErrorCode::Cancelled => {
                let partial_message =
                    active.into_partial_message(turn_id, TurnStatus::Cancelled, completed_at);
                if let Some(ref message) = partial_message {
                    inner.messages.push(Message::Assistant(message.clone()));
                }
                inner.publish_event(SessionEvent::TurnCancelled {
                    turn_id,
                    partial_message,
                });
            }
            Err(error) => {
                let partial_message =
                    active.into_partial_message(turn_id, TurnStatus::Failed, completed_at);
                if let Some(ref message) = partial_message {
                    inner.messages.push(Message::Assistant(message.clone()));
                }
                inner.publish_event(SessionEvent::TurnFailed {
                    turn_id,
                    error,
                    partial_message,
                });
            }
        }
    }
}

struct SessionCompletionSink {
    session: Arc<Session>,
    turn_id: TurnId,
}

impl CompletionSink for SessionCompletionSink {
    fn emit_text_delta(&self, delta: String) {
        self.session.emit_text_delta(self.turn_id, delta);
    }

    fn emit_reasoning_delta(&self, delta: String) {
        self.session.emit_reasoning_delta(self.turn_id, delta);
    }
}

struct TurnDropGuard {
    session: Arc<Session>,
    turn_id: TurnId,
    completed: bool,
}

impl TurnDropGuard {
    fn disarm(&mut self) {
        self.completed = true;
    }
}

impl Drop for TurnDropGuard {
    fn drop(&mut self) {
        if !self.completed {
            self.session.finish_turn(
                self.turn_id,
                Err(EngineError::internal("provider task panicked")),
            );
        }
    }
}

async fn run_turn(
    session: Arc<Session>,
    provider: Arc<dyn LlmProvider>,
    turn_id: TurnId,
    request: CompletionRequest,
    cancel: CancellationToken,
) {
    let mut guard = TurnDropGuard {
        session: Arc::clone(&session),
        turn_id,
        completed: false,
    };
    let sink = SessionCompletionSink {
        session: Arc::clone(&session),
        turn_id,
    };

    let result = provider.complete(request, &sink, cancel).await;
    session.finish_turn(turn_id, result);
    guard.disarm();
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
