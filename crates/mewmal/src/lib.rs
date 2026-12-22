//! The engine runs each conversation independently. Clients can send commands,
//! disconnect, and look up the same session by ID to observe its progress.
//!
//! ```
//! use futures_util::{StreamExt, stream};
//! use mewmal::{Engine, Model, ModelEvent, ModelRequest, ModelStream, SessionEvent, TurnOutcome};
//!
//! # #[tokio::main(flavor = "current_thread")]
//! # async fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let engine = Engine::new();
//! let session = engine.create_session(LocalModel);
//! let (snapshot, mut events) = session.subscribe().await?;
//! assert!(snapshot.history.is_empty());
//! session.submit("Hi").await?;
//! loop {
//!     match events.recv().await? {
//!         SessionEvent::TextDelta { text, .. } => print!("{text}"),
//!         SessionEvent::TurnFinished { outcome, .. } => {
//!             assert_eq!(outcome, TurnOutcome::Completed);
//!             break;
//!         }
//!         _ => {}
//!     }
//! }
//! # Ok(())
//! # }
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
//! ```

mod model;

pub use model::{Message, Model, ModelError, ModelEvent, ModelRequest, ModelStream};

use std::collections::HashMap;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use futures_util::StreamExt;
use tokio::sync::{broadcast, mpsc, oneshot};
use tokio::task::coop::cooperative;

#[derive(Default)]
pub struct Engine {
    sessions: Mutex<HashMap<SessionId, Arc<Session>>>,
}

impl Engine {
    pub fn new() -> Self {
        Self::default()
    }

    /// Starts a session on the current Tokio runtime. The engine keeps it
    /// available by ID even when the last client disconnects.
    ///
    /// # Panics
    /// Panics outside a Tokio runtime.
    pub fn create_session(&self, model: impl Model + 'static) -> Arc<Session> {
        let session = Arc::new(Session {
            id: SessionId::new(),
            commands: SessionTask::spawn(model),
        });
        self.sessions
            .lock()
            .unwrap()
            .insert(session.id(), Arc::clone(&session));
        session
    }

    pub fn session_ids(&self) -> Vec<SessionId> {
        self.sessions.lock().unwrap().keys().copied().collect()
    }

    pub fn session(&self, id: SessionId) -> Option<Arc<Session>> {
        self.sessions.lock().unwrap().get(&id).cloned()
    }

    /// Ends lookup by ID. Existing handles and accepted work remain valid.
    pub fn remove_session(&self, id: SessionId) -> bool {
        self.sessions.lock().unwrap().remove(&id).is_some()
    }
}

pub struct Session {
    id: SessionId,
    commands: mpsc::Sender<Command>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Submission {
    Started { turn_id: TurnId },
    Queued { turn_id: TurnId, input_id: InputId },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubmitError {
    BlankInput,
    Closed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SessionClosed;

impl Session {
    pub fn id(&self) -> SessionId {
        self.id
    }

    /// Starts a turn when idle or queues input for the active turn's next request.
    pub async fn submit(&self, text: impl Into<String>) -> Result<Submission, SubmitError> {
        let text = text.into();
        if text.trim().is_empty() {
            return Err(SubmitError::BlankInput);
        }
        self.request(|reply| Command::Submit(text, reply))
            .await
            .map_err(|SessionClosed| SubmitError::Closed)
    }

    /// Returns true only when this command interrupts the targeted turn.
    /// Pending inputs then start a new turn automatically.
    pub async fn cancel(&self, id: TurnId) -> Result<bool, SessionClosed> {
        self.request(|reply| Command::Cancel(id, reply)).await
    }

    /// Returns false if the input is no longer pending in this session.
    pub async fn withdraw(&self, id: InputId) -> Result<bool, SessionClosed> {
        self.request(|reply| Command::Withdraw(id, reply)).await
    }

    /// Sends inputs left pending after a failure. Returns `None` if a turn
    /// is active or the queue is empty.
    pub async fn send_pending(&self) -> Result<Option<TurnId>, SessionClosed> {
        self.request(Command::SendPending).await
    }

    /// Returns the current state and a bounded subscription starting at the next event.
    pub async fn subscribe(&self) -> Result<(SessionSnapshot, Subscription), SessionClosed> {
        self.request(Command::Subscribe).await
    }

    async fn request<T>(
        &self,
        command: impl FnOnce(oneshot::Sender<T>) -> Command,
    ) -> Result<T, SessionClosed> {
        let (reply, response) = oneshot::channel();
        self.commands
            .send(command(reply))
            .await
            .map_err(|_| SessionClosed)?;
        response.await.map_err(|_| SessionClosed)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionSnapshot {
    pub history: Vec<TurnRecord>,
    pub active: Option<ActiveTurn>,
    pub pending: Vec<UserInput>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TurnRecord {
    pub id: TurnId,
    pub messages: Vec<Message>,
    pub outcome: TurnOutcome,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TurnOutcome {
    Completed,
    Interrupted,
    Failed(ModelError),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActiveTurn {
    pub id: TurnId,
    pub messages: Vec<Message>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UserInput {
    pub id: InputId,
    pub text: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SessionEvent {
    TurnStarted(TurnId),
    InputQueued(UserInput),
    InputWithdrawn(InputId),
    /// The new user messages for this request, in order. The pending queue is now empty.
    InputsApplied {
        turn_id: TurnId,
        inputs: Vec<UserInput>,
    },
    TextDelta {
        turn_id: TurnId,
        text: String,
    },
    TurnFinished {
        turn_id: TurnId,
        outcome: TurnOutcome,
    },
}

#[derive(Debug)]
pub struct Subscription {
    events: broadcast::Receiver<SessionEvent>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubscriptionError {
    Lagged(u64),
    Closed,
}

impl Subscription {
    /// After a lag error, call [`Session::subscribe`] again to recover missed state.
    pub async fn recv(&mut self) -> Result<SessionEvent, SubscriptionError> {
        use broadcast::error::RecvError;
        self.events.recv().await.map_err(|error| match error {
            RecvError::Lagged(count) => SubscriptionError::Lagged(count),
            RecvError::Closed => SubscriptionError::Closed,
        })
    }
}

enum Command {
    Submit(String, oneshot::Sender<Submission>),
    Cancel(TurnId, oneshot::Sender<bool>),
    Withdraw(InputId, oneshot::Sender<bool>),
    SendPending(oneshot::Sender<Option<TurnId>>),
    Subscribe(oneshot::Sender<(SessionSnapshot, Subscription)>),
}

struct SessionTask<M> {
    model: M,
    active: Option<RunningTurn>,
    history: Vec<TurnRecord>,
    pending: Vec<UserInput>,
    events: broadcast::Sender<SessionEvent>,
}

struct RunningTurn {
    turn: ActiveTurn,
    stream: ModelStream,
}

impl<M: Model + 'static> SessionTask<M> {
    fn spawn(model: M) -> mpsc::Sender<Command> {
        let (commands, receiver) = mpsc::channel(32);
        let task = Self {
            model,
            active: None,
            history: Vec::new(),
            pending: Vec::new(),
            events: broadcast::Sender::new(256),
        };
        tokio::spawn(task.run(receiver));
        commands
    }

    async fn run(mut self, mut commands: mpsc::Receiver<Command>) {
        while let Some(command) = commands.recv().await {
            self.handle(command);

            while let Some(active) = &mut self.active {
                tokio::select! {
                    Some(command) = commands.recv() => self.handle(command),
                    event = cooperative(active.stream.next()) => self.advance(event),
                }
            }
        }
    }

    fn handle(&mut self, command: Command) {
        match command {
            Command::Submit(text, reply) => {
                let _ = reply.send(self.submit(text));
            }
            Command::Cancel(id, reply) => {
                let target_is_active = self
                    .active
                    .as_ref()
                    .is_some_and(|active| active.turn.id == id);
                if target_is_active {
                    self.finish_request(TurnOutcome::Interrupted);
                }
                let _ = reply.send(target_is_active);
            }
            Command::Withdraw(id, reply) => {
                let index = self.pending.iter().position(|input| input.id == id);
                if let Some(index) = index {
                    self.pending.remove(index);
                    let _ = self.events.send(SessionEvent::InputWithdrawn(id));
                }
                let _ = reply.send(index.is_some());
            }
            Command::SendPending(reply) => {
                let ready = self.active.is_none() && !self.pending.is_empty();
                let _ = reply.send(ready.then(|| self.start_turn()));
            }
            Command::Subscribe(reply) => {
                let snapshot = SessionSnapshot {
                    history: self.history.clone(),
                    active: self.active.as_ref().map(|active| active.turn.clone()),
                    pending: self.pending.clone(),
                };
                let subscription = Subscription {
                    events: self.events.subscribe(),
                };
                let _ = reply.send((snapshot, subscription));
            }
        }
    }

    fn submit(&mut self, text: String) -> Submission {
        let input = UserInput {
            id: InputId::new(),
            text,
        };
        if let Some(active) = &self.active {
            let input_id = input.id;
            self.pending.push(input.clone());
            let _ = self.events.send(SessionEvent::InputQueued(input));
            Submission::Queued {
                turn_id: active.turn.id,
                input_id,
            }
        } else {
            self.pending.push(input);
            Submission::Started {
                turn_id: self.start_turn(),
            }
        }
    }

    fn start_turn(&mut self) -> TurnId {
        let id = TurnId::new();
        let _ = self.events.send(SessionEvent::TurnStarted(id));
        self.start_request(ActiveTurn {
            id,
            messages: Vec::new(),
        });
        id
    }

    fn start_request(&mut self, mut turn: ActiveTurn) {
        let inputs = std::mem::take(&mut self.pending);
        turn.messages
            .extend(inputs.iter().map(|input| Message::User(input.text.clone())));
        let _ = self.events.send(SessionEvent::InputsApplied {
            turn_id: turn.id,
            inputs,
        });

        let messages = self
            .history
            .iter()
            .flat_map(TurnRecord::model_input)
            .chain(&turn.messages)
            .cloned()
            .collect();
        let stream = self.model.stream(ModelRequest { messages });
        self.active = Some(RunningTurn { turn, stream });
    }

    fn advance(&mut self, event: Option<Result<ModelEvent, ModelError>>) {
        match event {
            Some(Ok(ModelEvent::TextDelta(text))) => {
                let turn = &mut self.active.as_mut().expect("active model stream").turn;
                match turn.messages.last_mut() {
                    Some(Message::Assistant(reply)) => reply.push_str(&text),
                    _ if !text.is_empty() => turn.messages.push(Message::Assistant(text.clone())),
                    _ => {}
                }
                let _ = self.events.send(SessionEvent::TextDelta {
                    turn_id: turn.id,
                    text,
                });
            }
            Some(Ok(ModelEvent::Completed)) => self.finish_request(TurnOutcome::Completed),
            Some(Err(error)) => self.finish_request(TurnOutcome::Failed(error)),
            None => self.finish_request(TurnOutcome::Failed(ModelError::UnexpectedEof)),
        }
    }

    fn finish_request(&mut self, outcome: TurnOutcome) {
        let RunningTurn { turn, stream } = self.active.take().expect("active model stream");
        drop(stream);

        if outcome == TurnOutcome::Completed && !self.pending.is_empty() {
            self.start_request(turn);
            return;
        }

        self.history.push(TurnRecord {
            id: turn.id,
            messages: turn.messages,
            outcome,
        });
        let _ = self.events.send(SessionEvent::TurnFinished {
            turn_id: turn.id,
            outcome,
        });

        if outcome == TurnOutcome::Interrupted && !self.pending.is_empty() {
            self.start_turn();
        }
    }
}

impl TurnRecord {
    fn model_input(&self) -> &[Message] {
        match (self.outcome, self.messages.as_slice()) {
            (TurnOutcome::Failed(_), [previous @ .., Message::Assistant(_)]) => previous,
            (_, messages) => messages,
        }
    }
}

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SessionId(u64);

impl SessionId {
    fn new() -> Self {
        Self(NEXT_ID.fetch_add(1, Ordering::Relaxed))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TurnId(u64);

impl TurnId {
    fn new() -> Self {
        Self(NEXT_ID.fetch_add(1, Ordering::Relaxed))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct InputId(u64);

impl InputId {
    fn new() -> Self {
        Self(NEXT_ID.fetch_add(1, Ordering::Relaxed))
    }
}

impl fmt::Display for SessionClosed {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("session closed")
    }
}

impl std::error::Error for SessionClosed {}

impl fmt::Display for SubmitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BlankInput => f.write_str("input is blank"),
            Self::Closed => SessionClosed.fmt(f),
        }
    }
}

impl std::error::Error for SubmitError {}

impl fmt::Display for SubscriptionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Lagged(count) => write!(f, "missed {count} session events"),
            Self::Closed => SessionClosed.fmt(f),
        }
    }
}

impl std::error::Error for SubscriptionError {}
