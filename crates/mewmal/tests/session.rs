use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Wake, Waker};

use futures_util::{FutureExt, StreamExt, stream};
use mewmal::Message::{Assistant, User};
use mewmal::TurnEvent::{Finished, Started, TextDelta};
use mewmal::TurnOutcome::{Completed, Failed, Interrupted};
use mewmal::{
    Model, ModelError, ModelEvent, ModelRequest, ModelStream, Session, SubmitError, Turn,
    TurnEvent, TurnId, TurnRecord,
};

struct Script {
    replies: Mutex<std::vec::IntoIter<ModelStream>>,
    requests: Arc<Mutex<Vec<ModelRequest>>>,
}

impl Model for Script {
    fn stream(&self, request: ModelRequest) -> ModelStream {
        self.requests.lock().unwrap().push(request);
        self.replies
            .lock()
            .unwrap()
            .next()
            .expect("unexpected request")
    }
}

fn session(replies: Vec<ModelStream>) -> (Session, Arc<Mutex<Vec<ModelRequest>>>) {
    let script = Script {
        replies: Mutex::new(replies.into_iter()),
        requests: Arc::default(),
    };
    let requests = script.requests.clone();
    (Session::new(script), requests)
}

fn next(turn: &mut Turn) -> Option<TurnEvent> {
    turn.next_event().now_or_never().expect("unexpected stall")
}

fn finish_followup(session: &Session) {
    let mut turn = session.submit("two").unwrap();
    assert_eq!(next(&mut turn), Some(Started));
    assert_eq!(next(&mut turn), Some(Finished(Completed)));
    assert_eq!(next(&mut turn), None);
}

fn delta(text: &str) -> Result<ModelEvent, ModelError> {
    Ok(ModelEvent::TextDelta(text.into()))
}

fn completed() -> ModelStream {
    stream::iter([Ok(ModelEvent::Completed)]).boxed()
}

#[test]
fn pulls_deltas_until_explicit_completion_and_replays_history() {
    let reply = stream::iter([
        delta("a"),
        delta("b"),
        Ok(ModelEvent::Completed),
        delta("late"),
    ]);
    let (session, requests) = session(vec![reply.boxed(), completed()]);
    let mut turn = session.submit(" first ").unwrap();
    assert!(matches!(session.submit("queued"), Err(SubmitError::Busy)));
    assert_eq!(next(&mut turn), Some(Started));
    assert!(requests.lock().unwrap().is_empty());
    assert_eq!(next(&mut turn), Some(TextDelta("a".into())));
    assert_eq!(next(&mut turn), Some(TextDelta("b".into())));
    assert!(session.history().is_empty());
    assert_eq!(next(&mut turn), Some(Finished(Completed)));
    assert_eq!(
        session.history(),
        [TurnRecord {
            id: turn.id(),
            messages: vec![User(" first ".into()), Assistant("ab".into())],
            outcome: Completed,
        }]
    );

    let mut second = session.submit("second").unwrap();
    assert_ne!(turn.id(), second.id());
    assert_eq!(next(&mut turn), None);
    drop(turn);
    assert_eq!(next(&mut second), Some(Started));
    assert_eq!(next(&mut second), Some(Finished(Completed)));
    assert_eq!(
        requests.lock().unwrap()[0].messages,
        [User(" first ".into())]
    );
    assert_eq!(
        requests.lock().unwrap()[1].messages,
        [
            User(" first ".into()),
            Assistant("ab".into()),
            User("second".into())
        ]
    );
}

#[test]
fn rejects_blank_and_overlapping_input_but_allows_independent_sessions() {
    let (a, _) = session(vec![stream::pending().boxed()]);
    let (b, _) = session(vec![completed()]);
    assert_ne!(a.id(), b.id());
    assert!(matches!(a.submit(" \t\n"), Err(SubmitError::BlankInput)));
    let mut stalled = a.submit("one").unwrap();
    assert_eq!(next(&mut stalled), Some(Started));
    assert!(stalled.next_event().now_or_never().is_none());
    assert!(matches!(a.clone().submit("two"), Err(SubmitError::Busy)));
    let mut other = b.submit("other").unwrap();
    assert!(!b.cancel(stalled.id()));
    assert_eq!(next(&mut other), Some(Started));
    assert_eq!(next(&mut other), Some(Finished(Completed)));
    assert!(a.history().is_empty());
}

struct WakeFlag(AtomicBool);

impl Wake for WakeFlag {
    fn wake(self: Arc<Self>) {
        self.0.store(true, Ordering::SeqCst);
    }
}

#[test]
fn cancel_wakes_a_stalled_read_and_preserves_partial_text() {
    let reply = stream::iter([delta("partial")]).chain(stream::pending());
    let (session, requests) = session(vec![reply.boxed(), completed()]);
    let mut turn = session.submit("one").unwrap();
    let id = turn.id();
    assert_eq!(next(&mut turn), Some(Started));
    assert_eq!(next(&mut turn), Some(TextDelta("partial".into())));
    {
        let flag = Arc::new(WakeFlag(AtomicBool::new(false)));
        let waker = Waker::from(flag.clone());
        let mut context = Context::from_waker(&waker);
        let mut read = std::pin::pin!(turn.next_event());
        assert!(read.as_mut().poll(&mut context).is_pending());
        assert!(!flag.0.load(Ordering::SeqCst));
        assert!(session.cancel(id));
        assert!(flag.0.load(Ordering::SeqCst));
        assert!(!session.cancel(id));
        assert!(matches!(session.submit("too soon"), Err(SubmitError::Busy)));
        assert_eq!(
            read.poll(&mut context),
            Poll::Ready(Some(Finished(Interrupted)))
        );
    }
    assert_eq!(next(&mut turn), None);
    assert_eq!(session.history()[0].outcome, Interrupted);
    let mut later = session.submit("two").unwrap();
    assert!(!session.cancel(id));
    assert_eq!(next(&mut later), Some(Started));
    assert_eq!(next(&mut later), Some(Finished(Completed)));
    assert_eq!(
        requests.lock().unwrap()[1].messages,
        [
            User("one".into()),
            Assistant("partial".into()),
            User("two".into())
        ]
    );
}

#[test]
fn cancellation_during_a_model_poll_wins_over_the_unpublished_event() {
    for event in [
        delta("late"),
        Ok(ModelEvent::Completed),
        Err(ModelError::RequestFailed),
    ] {
        let target = Arc::new(Mutex::new(None::<(Session, TurnId)>));
        let callback = target.clone();
        let reply = stream::once(async move {
            let (session, id) = callback.lock().unwrap().take().unwrap();
            assert!(session.cancel(id));
            event
        });
        let (session, _) = session(vec![reply.boxed()]);
        let mut turn = session.submit("one").unwrap();
        *target.lock().unwrap() = Some((session.clone(), turn.id()));
        assert_eq!(next(&mut turn), Some(Started));
        assert_eq!(next(&mut turn), Some(Finished(Interrupted)));
        assert_eq!(next(&mut turn), None);
        assert_eq!(session.history()[0].messages, [User("one".into())]);
    }
}

#[test]
fn cancel_before_start_skips_the_request_and_retains_the_user_input() {
    let (session, requests) = session(vec![completed()]);
    let mut turn = session.submit("one").unwrap();
    assert!(session.cancel(turn.id()));
    assert_eq!(next(&mut turn), Some(Started));
    assert_eq!(next(&mut turn), Some(Finished(Interrupted)));
    assert_eq!(next(&mut turn), None);
    assert!(requests.lock().unwrap().is_empty());

    finish_followup(&session);
    assert_eq!(
        requests.lock().unwrap()[0].messages,
        [User("one".into()), User("two".into())]
    );
}

#[test]
fn dropping_an_unfinished_turn_releases_the_session_and_saves_partial_text() {
    let reply = stream::iter([delta("partial"), delta("unread")]);
    let (session, requests) = session(vec![reply.boxed(), completed()]);
    let mut turn = session.submit("one").unwrap();
    let id = turn.id();
    assert_eq!(next(&mut turn), Some(Started));
    assert_eq!(next(&mut turn), Some(TextDelta("partial".into())));
    drop(turn);
    assert_eq!(
        session.history(),
        [TurnRecord {
            id,
            messages: vec![User("one".into()), Assistant("partial".into())],
            outcome: Interrupted,
        }]
    );
    finish_followup(&session);
    assert_eq!(
        requests.lock().unwrap()[1].messages,
        [
            User("one".into()),
            Assistant("partial".into()),
            User("two".into())
        ]
    );
}

#[test]
fn failures_keep_partial_history_but_replay_only_the_user_input() {
    for (end, error) in [
        (
            Some(Err(ModelError::RequestFailed)),
            ModelError::RequestFailed,
        ),
        (None, ModelError::UnexpectedEof),
    ] {
        let reply = stream::iter([delta("partial")].into_iter().chain(end));
        let (session, requests) = session(vec![reply.boxed(), completed()]);
        let mut turn = session.submit("one").unwrap();
        assert_eq!(next(&mut turn), Some(Started));
        assert_eq!(next(&mut turn), Some(TextDelta("partial".into())));
        assert_eq!(next(&mut turn), Some(Finished(Failed(error))));
        assert_eq!(next(&mut turn), None);
        assert_eq!(
            session.history()[0].messages,
            [User("one".into()), Assistant("partial".into())]
        );
        assert_eq!(session.history()[0].outcome, Failed(error));
        finish_followup(&session);
        assert_eq!(
            requests.lock().unwrap()[1].messages,
            [User("one".into()), User("two".into())]
        );
    }
}

#[test]
fn failure_before_the_first_delta_preserves_the_previous_reply() {
    let first = stream::iter([delta("answer"), Ok(ModelEvent::Completed)]);
    let failure = stream::iter([Err(ModelError::RequestFailed)]);
    let (session, requests) = session(vec![first.boxed(), failure.boxed(), completed()]);

    let mut turn = session.submit("question").unwrap();
    assert_eq!(next(&mut turn), Some(Started));
    assert_eq!(next(&mut turn), Some(TextDelta("answer".into())));
    assert_eq!(next(&mut turn), Some(Finished(Completed)));

    let mut failed = session.submit("follow-up").unwrap();
    assert_eq!(next(&mut failed), Some(Started));
    assert_eq!(
        next(&mut failed),
        Some(Finished(Failed(ModelError::RequestFailed)))
    );
    assert_eq!(session.history()[1].messages, [User("follow-up".into())]);

    let mut retry = session.submit("retry").unwrap();
    assert_eq!(next(&mut retry), Some(Started));
    assert_eq!(next(&mut retry), Some(Finished(Completed)));
    assert_eq!(
        requests.lock().unwrap()[2].messages,
        [
            User("question".into()),
            Assistant("answer".into()),
            User("follow-up".into()),
            User("retry".into()),
        ]
    );
}
