//! The caller drives each turn by reading its events. Dropping the turn
//! interrupts generation and keeps any text already delivered.
//!
//! ```
//! use futures_util::{StreamExt, stream};
//! use mewmal::{Model, ModelEvent, ModelRequest, ModelStream, Session, TurnEvent, TurnOutcome};
//!
//! struct LocalModel;
//!
//! impl Model for LocalModel {
//!     fn stream(&self, _request: ModelRequest) -> ModelStream {
//!         stream::iter([
//!             Ok(ModelEvent::TextDelta("Hello!".into())),
//!             Ok(ModelEvent::Completed),
//!         ]).boxed()
//!     }
//! }
//!
//! # futures_executor::block_on(async {
//! let session = Session::new(LocalModel);
//! let mut turn = session.submit("Hi")?;
//! while let Some(event) = turn.next_event().await {
//!     match event {
//!         TurnEvent::Started => {}
//!         TurnEvent::TextDelta(text) => print!("{text}"),
//!         TurnEvent::Finished(outcome) => assert_eq!(outcome, TurnOutcome::Completed),
//!     }
//! }
//! # Ok::<(), mewmal::SubmitError>(())
//! # }).unwrap();
//! ```

mod model;

pub use model::{Message, Model, ModelError, ModelEvent, ModelRequest, ModelStream};

use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use futures_util::stream::{self, AbortHandle, StreamExt};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SessionId(u64);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TurnId(u64);

fn next_id() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubmitError {
    BlankInput,
    Busy,
}

impl fmt::Display for SubmitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::BlankInput => "input is blank",
            Self::Busy => "session already has an active turn",
        })
    }
}

impl std::error::Error for SubmitError {}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TurnEvent {
    Started,
    TextDelta(String),
    Finished(TurnOutcome),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TurnOutcome {
    Completed,
    Interrupted,
    Failed(ModelError),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TurnRecord {
    pub id: TurnId,
    pub messages: Vec<Message>,
    pub outcome: TurnOutcome,
}

impl TurnRecord {
    fn model_input(&self) -> &[Message] {
        match (self.outcome, self.messages.as_slice()) {
            (TurnOutcome::Failed(_), [previous @ .., Message::Assistant(_)]) => previous,
            (_, messages) => messages,
        }
    }
}

#[derive(Clone)]
pub struct Session {
    id: SessionId,
    model: Arc<dyn Model>,
    state: Arc<Mutex<SessionState>>,
}

#[derive(Default)]
struct SessionState {
    history: Vec<TurnRecord>,
    active: Option<ActiveTurn>,
}

struct ActiveTurn {
    id: TurnId,
    user: String,
    assistant: String,
    abort: Option<AbortHandle>,
}

impl SessionState {
    fn request(&self, user: &str) -> ModelRequest {
        let mut messages = Vec::new();
        for turn in &self.history {
            messages.extend_from_slice(turn.model_input());
        }
        messages.push(Message::User(user.to_owned()));
        ModelRequest { messages }
    }

    fn finish(&mut self, outcome: TurnOutcome) {
        let active = self.active.take().expect("only an active turn can finish");
        let mut messages = vec![Message::User(active.user)];
        if !active.assistant.is_empty() {
            messages.push(Message::Assistant(active.assistant));
        }
        self.history.push(TurnRecord {
            id: active.id,
            messages,
            outcome,
        });
    }
}

impl Session {
    pub fn new(model: impl Model + 'static) -> Self {
        Self {
            id: SessionId(next_id()),
            model: Arc::new(model),
            state: Arc::default(),
        }
    }

    pub fn id(&self) -> SessionId {
        self.id
    }

    /// Includes only turns that have reached a terminal outcome.
    pub fn history(&self) -> Vec<TurnRecord> {
        self.state.lock().unwrap().history.clone()
    }

    pub fn submit(&self, text: impl Into<String>) -> Result<Turn, SubmitError> {
        let user = text.into();
        if user.trim().is_empty() {
            return Err(SubmitError::BlankInput);
        }
        let mut state = self.state.lock().unwrap();
        if state.active.is_some() {
            return Err(SubmitError::Busy);
        }

        let id = TurnId(next_id());
        let model = self.model.clone();
        let request = state.request(&user);
        let output = stream::once(async move { model.stream(request) }).flatten();
        let (output, abort) = stream::abortable(output);
        state.active = Some(ActiveTurn {
            id,
            user,
            assistant: String::new(),
            abort: Some(abort),
        });

        Ok(Turn {
            id,
            state: self.state.clone(),
            started: false,
            output: Some(output.boxed()),
        })
    }

    /// Returns true for the first cancellation of the active turn.
    /// The session remains busy until the caller reads `Finished` or drops the turn.
    pub fn cancel(&self, id: TurnId) -> bool {
        let abort = self
            .state
            .lock()
            .unwrap()
            .active
            .as_mut()
            .filter(|turn| turn.id == id)
            .and_then(|turn| turn.abort.take());
        if let Some(abort) = abort {
            // A waker may re-enter the session, so wake outside the lock.
            abort.abort();
            true
        } else {
            false
        }
    }
}

#[must_use = "dropping an unfinished turn interrupts it"]
pub struct Turn {
    id: TurnId,
    state: Arc<Mutex<SessionState>>,
    started: bool,
    output: Option<ModelStream>,
}

impl Turn {
    pub fn id(&self) -> TurnId {
        self.id
    }

    pub async fn next_event(&mut self) -> Option<TurnEvent> {
        let output = self.output.as_mut()?;
        if !self.started {
            self.started = true;
            return Some(TurnEvent::Started);
        }

        let event = output.next().await;
        let mut state = self.state.lock().unwrap();
        let active = state
            .active
            .as_mut()
            .expect("turn is active until Finished");
        let outcome = match event {
            _ if active.abort.is_none() => TurnOutcome::Interrupted,
            Some(Ok(ModelEvent::TextDelta(text))) => {
                active.assistant.push_str(&text);
                return Some(TurnEvent::TextDelta(text));
            }
            Some(Ok(ModelEvent::Completed)) => TurnOutcome::Completed,
            Some(Err(error)) => TurnOutcome::Failed(error),
            None => TurnOutcome::Failed(ModelError::UnexpectedEof),
        };
        state.finish(outcome);
        drop(state);
        self.output.take();
        Some(TurnEvent::Finished(outcome))
    }
}

impl Drop for Turn {
    fn drop(&mut self) {
        if self.output.is_some() {
            self.state.lock().unwrap().finish(TurnOutcome::Interrupted);
        }
    }
}
