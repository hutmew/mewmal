use std::sync::Arc;

use futures_util::{StreamExt, stream};
use mewmal::Message::{Assistant, User};
use mewmal::SessionEvent::*;
use mewmal::TurnOutcome::{Completed, Failed, Interrupted};
use mewmal::{
    ActiveTurn, Engine, Message, Model, ModelError, ModelEvent, ModelRequest, ModelStream, Session,
    SessionEvent, Submission, SubmitError, SubscriptionError, TurnId, TurnOutcome, TurnRecord,
    UserInput,
};
use tokio::sync::{Semaphore, mpsc};

struct TestModel {
    requests: mpsc::UnboundedSender<Request>,
    stream_slot: Arc<Semaphore>,
}

struct Request {
    messages: Vec<Message>,
    response: mpsc::UnboundedSender<Result<ModelEvent, ModelError>>,
}

impl Model for TestModel {
    fn stream(&self, request: ModelRequest) -> ModelStream {
        let slot = self
            .stream_slot
            .clone()
            .try_acquire_owned()
            .expect("previous model stream must be dropped before the next request");
        let (response, mut input) = mpsc::unbounded_channel();
        self.requests
            .send(Request {
                messages: request.messages,
                response,
            })
            .unwrap();
        stream::poll_fn(move |cx| {
            let _hold_slot = &slot;
            input.poll_recv(cx)
        })
        .boxed()
    }
}

impl Request {
    fn delta(&self, text: &str) {
        self.response
            .send(Ok(ModelEvent::TextDelta(text.into())))
            .unwrap();
    }

    fn complete(&self) {
        self.response.send(Ok(ModelEvent::Completed)).unwrap();
    }
}

fn session(engine: &Engine) -> (Arc<Session>, mpsc::UnboundedReceiver<Request>) {
    let (requests, receiver) = mpsc::unbounded_channel();
    let model = TestModel {
        requests,
        stream_slot: Arc::new(Semaphore::new(1)),
    };
    (engine.create_session(model), receiver)
}

async fn start(session: &Session, text: &str) -> TurnId {
    let Submission::Started { turn_id } = session.submit(text).await.unwrap() else {
        panic!("expected a new turn");
    };
    turn_id
}

async fn steer(session: &Session, expected: TurnId, text: &str) -> UserInput {
    let Submission::Queued { turn_id, input_id } = session.submit(text).await.unwrap() else {
        panic!("expected a steering input");
    };
    assert_eq!(turn_id, expected);
    UserInput {
        id: input_id,
        text: text.into(),
    }
}

fn delta(turn_id: TurnId, text: &str) -> SessionEvent {
    TextDelta {
        turn_id,
        text: text.into(),
    }
}

fn finished(turn_id: TurnId, outcome: TurnOutcome) -> SessionEvent {
    TurnFinished { turn_id, outcome }
}

#[tokio::test]
async fn the_user_can_switch_devices_mid_reply_and_withdraw_one_input() {
    let engine = Engine::new();
    let (tui, mut requests) = session(&engine);
    let id = tui.id();
    let (_, mut terminal) = tui.subscribe().await.unwrap();
    let turn_id = start(&tui, " first ").await;
    let first = requests.recv().await.unwrap();
    assert_eq!(first.messages, [User(" first ".into())]);
    assert_eq!(terminal.recv().await.unwrap(), TurnStarted(turn_id));
    let InputsApplied {
        turn_id: target,
        inputs,
    } = terminal.recv().await.unwrap()
    else {
        panic!("expected the initial request");
    };
    assert_eq!(target, turn_id);
    assert_eq!(inputs.len(), 1);
    assert_eq!(inputs[0].text, " first ");

    first.delta("part");
    assert_eq!(terminal.recv().await.unwrap(), delta(turn_id, "part"));
    let tests = steer(&tui, turn_id, "tests").await;
    let docs = steer(&tui, turn_id, "docs").await;
    let review = steer(&tui, turn_id, "review").await;
    for input in [&tests, &docs, &review] {
        assert_eq!(terminal.recv().await.unwrap(), InputQueued(input.clone()));
    }
    drop(terminal);
    drop(tui);

    let phone = engine.session(id).unwrap();
    let (snapshot, mut mobile) = phone.subscribe().await.unwrap();
    assert!(snapshot.history.is_empty());
    assert_eq!(
        snapshot.active,
        Some(ActiveTurn {
            id: turn_id,
            messages: vec![User(" first ".into()), Assistant("part".into())],
        })
    );
    assert_eq!(
        snapshot.pending,
        [tests.clone(), docs.clone(), review.clone()]
    );
    let tui = engine.session(id).unwrap();
    let (_, mut terminal) = tui.subscribe().await.unwrap();
    assert!(phone.withdraw(docs.id).await.unwrap());
    assert!(!tui.withdraw(docs.id).await.unwrap());
    assert_eq!(tui.send_pending().await.unwrap(), None);
    first.delta("ial");
    first.complete();

    let second = requests.recv().await.unwrap();
    let messages = vec![
        User(" first ".into()),
        Assistant("partial".into()),
        User("tests".into()),
        User("review".into()),
    ];
    assert_eq!(second.messages, messages);
    assert!(!phone.withdraw(tests.id).await.unwrap());
    for event in [
        InputWithdrawn(docs.id),
        delta(turn_id, "ial"),
        InputsApplied {
            turn_id,
            inputs: vec![tests, review],
        },
    ] {
        assert_eq!(terminal.recv().await.unwrap(), event);
        assert_eq!(mobile.recv().await.unwrap(), event);
    }

    drop(terminal);
    drop(tui);
    second.complete();
    assert_eq!(mobile.recv().await.unwrap(), finished(turn_id, Completed));
    let (snapshot, _) = phone.subscribe().await.unwrap();
    assert!(snapshot.active.is_none());
    assert!(snapshot.pending.is_empty());
    assert_eq!(
        snapshot.history,
        [TurnRecord {
            id: turn_id,
            messages,
            outcome: Completed
        }]
    );
}

#[tokio::test]
async fn a_client_can_disconnect_and_return_to_a_completed_reply() {
    let engine = Engine::new();
    let (tui, mut requests) = session(&engine);
    let id = tui.id();
    let (_, terminal) = tui.subscribe().await.unwrap();
    let turn_id = start(&tui, "question").await;
    let first = requests.recv().await.unwrap();
    drop(terminal);
    drop(tui);

    first.delta("");
    first.delta("an");
    first.delta("swer");
    first.complete();
    first.response.closed().await;

    assert_eq!(engine.session_ids(), [id]);
    let phone = engine.session(id).unwrap();
    let (snapshot, _) = phone.subscribe().await.unwrap();
    assert_eq!(
        snapshot.history,
        [TurnRecord {
            id: turn_id,
            messages: vec![User("question".into()), Assistant("answer".into())],
            outcome: Completed,
        }]
    );
    start(&phone, "follow-up").await;
    let second = requests.recv().await.unwrap();
    assert_eq!(
        second.messages,
        [
            User("question".into()),
            Assistant("answer".into()),
            User("follow-up".into())
        ]
    );
    second.complete();
    second.response.closed().await;
}

#[tokio::test]
async fn an_always_ready_model_leaves_room_for_cancellation_on_the_same_thread() {
    struct ReadyModel;

    impl Model for ReadyModel {
        fn stream(&self, _request: ModelRequest) -> ModelStream {
            let deltas = (0..100_000).map(|_| Ok(ModelEvent::TextDelta("x".into())));
            stream::iter(deltas.chain([Ok(ModelEvent::Completed)])).boxed()
        }
    }

    let engine = Engine::new();
    let tui = engine.create_session(ReadyModel);
    let turn = start(&tui, "one").await;
    let phone = engine.session(tui.id()).unwrap();
    assert!(phone.cancel(turn).await.unwrap());
    let (snapshot, _) = phone.subscribe().await.unwrap();
    assert_eq!(snapshot.history[0].outcome, Interrupted);
}

#[tokio::test]
async fn cancellation_drops_a_stalled_request_and_starts_pending_work_in_a_new_turn() {
    let (session, mut requests) = session(&Engine::new());
    let turn_id = start(&session, "one").await;
    let first = requests.recv().await.unwrap();
    let (_, mut events) = session.subscribe().await.unwrap();
    first.delta("partial");
    assert_eq!(events.recv().await.unwrap(), delta(turn_id, "partial"));
    let input = steer(&session, turn_id, "two").await;
    assert_eq!(events.recv().await.unwrap(), InputQueued(input.clone()));
    assert!(session.cancel(turn_id).await.unwrap());
    assert!(first.response.is_closed());
    assert_eq!(events.recv().await.unwrap(), finished(turn_id, Interrupted));
    let TurnStarted(next) = events.recv().await.unwrap() else {
        panic!("expected an automatic follow-up");
    };
    assert_ne!(turn_id, next);
    assert!(!session.cancel(turn_id).await.unwrap());
    assert_eq!(
        events.recv().await.unwrap(),
        InputsApplied {
            turn_id: next,
            inputs: vec![input]
        }
    );
    let second = requests.recv().await.unwrap();
    assert_eq!(
        second.messages,
        [
            User("one".into()),
            Assistant("partial".into()),
            User("two".into())
        ]
    );
    second.complete();
    assert_eq!(events.recv().await.unwrap(), finished(next, Completed));
    let (snapshot, _) = session.subscribe().await.unwrap();
    assert_eq!(
        snapshot.history[0],
        TurnRecord {
            id: turn_id,
            messages: vec![User("one".into()), Assistant("partial".into())],
            outcome: Interrupted,
        }
    );
}

#[tokio::test]
async fn send_pending_replays_the_successful_step_but_omits_the_failed_partial() {
    for error in [ModelError::RequestFailed, ModelError::UnexpectedEof] {
        let (session, mut requests) = session(&Engine::new());
        let turn_id = start(&session, "one").await;
        let first = requests.recv().await.unwrap();
        steer(&session, turn_id, "two").await;
        first.delta("answer");
        first.complete();

        let second = requests.recv().await.unwrap();
        let keep = steer(&session, turn_id, "three").await;
        let remove = steer(&session, turn_id, "four").await;
        let (_, mut events) = session.subscribe().await.unwrap();
        second.delta("partial");
        if error == ModelError::RequestFailed {
            second.response.send(Err(error)).unwrap();
        } else {
            drop(second);
        }
        assert_eq!(events.recv().await.unwrap(), delta(turn_id, "partial"));
        assert_eq!(
            events.recv().await.unwrap(),
            finished(turn_id, Failed(error))
        );
        let (snapshot, _) = session.subscribe().await.unwrap();
        assert!(snapshot.active.is_none());
        assert_eq!(snapshot.pending, [keep.clone(), remove.clone()]);
        assert_eq!(
            snapshot.history,
            [TurnRecord {
                id: turn_id,
                messages: vec![
                    User("one".into()),
                    Assistant("answer".into()),
                    User("two".into()),
                    Assistant("partial".into()),
                ],
                outcome: Failed(error),
            }]
        );

        assert!(session.withdraw(remove.id).await.unwrap());
        let retry = session.send_pending().await.unwrap().unwrap();
        assert_ne!(turn_id, retry);
        assert!(!session.withdraw(keep.id).await.unwrap());
        let third = requests.recv().await.unwrap();
        assert_eq!(
            third.messages,
            [
                User("one".into()),
                Assistant("answer".into()),
                User("two".into()),
                User("three".into()),
            ]
        );
        third.complete();
        third.response.closed().await;
        assert_eq!(session.send_pending().await.unwrap(), None);
    }
}

#[tokio::test]
async fn idle_submission_applies_existing_pending_inputs_before_the_new_text() {
    let (session, mut requests) = session(&Engine::new());
    start(&session, "question").await;
    let previous = requests.recv().await.unwrap();
    previous.delta("answer");
    previous.complete();
    previous.response.closed().await;

    let turn_id = start(&session, "one").await;
    let first = requests.recv().await.unwrap();
    steer(&session, turn_id, "two").await;
    first.response.send(Err(ModelError::RequestFailed)).unwrap();
    first.response.closed().await;
    assert_eq!(session.submit("  ").await, Err(SubmitError::BlankInput));
    let next = start(&session, "three").await;
    assert_ne!(turn_id, next);
    let second = requests.recv().await.unwrap();
    assert_eq!(
        second.messages,
        [
            User("question".into()),
            Assistant("answer".into()),
            User("one".into()),
            User("two".into()),
            User("three".into())
        ]
    );
    second.complete();
    second.response.closed().await;
}

#[tokio::test]
async fn accepted_steering_runs_to_completion_without_handles_or_observers() {
    let engine = Engine::new();
    let (session, mut requests) = session(&engine);
    let turn_id = start(&session, "one").await;
    let first = requests.recv().await.unwrap();
    let id = session.id();
    assert!(engine.remove_session(id));
    assert!(!engine.remove_session(id));
    assert!(engine.session(id).is_none());
    assert!(engine.session_ids().is_empty());
    steer(&session, turn_id, "two").await;
    drop(session);

    first.delta("answer");
    first.complete();
    let second = requests.recv().await.unwrap();
    assert_eq!(
        second.messages,
        [
            User("one".into()),
            Assistant("answer".into()),
            User("two".into())
        ]
    );
    second.complete();
    assert!(requests.recv().await.is_none());
    assert!(second.response.is_closed());
}

#[tokio::test]
async fn a_lagging_client_can_resubscribe_without_delaying_another_client() {
    let (session, mut requests) = session(&Engine::new());
    let turn_id = start(&session, "one").await;
    let first = requests.recv().await.unwrap();
    let (_, mut slow) = session.subscribe().await.unwrap();
    let (_, mut fast) = session.subscribe().await.unwrap();
    for _ in 0..1024 {
        first.delta("x");
        assert_eq!(fast.recv().await.unwrap(), delta(turn_id, "x"));
    }
    assert!(matches!(slow.recv().await, Err(SubscriptionError::Lagged(count)) if count > 0));
    let (snapshot, mut recovered) = session.subscribe().await.unwrap();
    assert_eq!(
        snapshot.active.unwrap().messages,
        [User("one".into()), Assistant("x".repeat(1024))]
    );
    first.complete();
    drop(session);
    for events in [&mut fast, &mut recovered] {
        assert_eq!(events.recv().await.unwrap(), finished(turn_id, Completed));
        assert_eq!(events.recv().await, Err(SubscriptionError::Closed));
    }
}

#[tokio::test]
async fn a_stalled_session_cannot_block_or_steer_another_session() {
    let engine = Engine::new();
    let (a, mut requests_a) = session(&engine);
    let (b, mut requests_b) = session(&engine);
    assert_ne!(a.id(), b.id());
    assert_eq!(a.submit(" \t\n").await, Err(SubmitError::BlankInput));
    let first = start(&a, "one").await;
    let stalled = requests_a.recv().await.unwrap();
    let input = steer(&a, first, "two").await;
    let other = start(&b, "other").await;
    let request = requests_b.recv().await.unwrap();
    let other_input = steer(&b, other, "two").await;
    assert!(!b.cancel(first).await.unwrap());
    assert!(!b.withdraw(input.id).await.unwrap());
    assert!(b.withdraw(other_input.id).await.unwrap());
    assert_eq!(request.messages, [User("other".into())]);
    request.complete();
    request.response.closed().await;
    assert!(!b.cancel(other).await.unwrap());
    assert!(!stalled.response.is_closed());
    assert!(a.withdraw(input.id).await.unwrap());
    assert!(a.cancel(first).await.unwrap());
    assert!(!a.cancel(first).await.unwrap());
}
