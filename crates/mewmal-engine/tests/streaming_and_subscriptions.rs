use std::sync::Arc;
use std::time::Duration;

use mewmal_engine::{
    ApiFormat, AssistantPart, CancellationToken, CompletionOutput, CompletionRequest,
    CompletionSink, CompletionStatus, ContentPart, CreateSessionParams, Engine, EngineError,
    ErrorCode, EventSubscription, LlmProvider, ModelId, ModelRef, ModelSpec, ProviderId,
    SessionEvent, SessionState, SubscriptionClosedReason, SubscriptionItem, async_trait,
};
use serde_json::json;
use tokio::sync::{Notify, mpsc};

struct BurstProvider {
    chunks: usize,
    gate: Option<Arc<Notify>>,
}

#[async_trait]
impl LlmProvider for BurstProvider {
    async fn complete(
        &self,
        _request: CompletionRequest,
        sink: &dyn CompletionSink,
        _cancel: CancellationToken,
    ) -> Result<CompletionOutput, EngineError> {
        if let Some(gate) = &self.gate {
            gate.notified().await;
        }
        let mut full = String::new();
        for idx in 0..self.chunks {
            let chunk = format!("{idx}:");
            full.push_str(&chunk);
            sink.emit_text_delta(chunk);
        }
        Ok(CompletionOutput {
            status: CompletionStatus::Completed,
            parts: vec![AssistantPart::Text { text: full }],
            usage: None,
        })
    }
}

struct PacedProvider {
    chunks: usize,
    step_rx: tokio::sync::Mutex<mpsc::UnboundedReceiver<()>>,
}

#[async_trait]
impl LlmProvider for PacedProvider {
    async fn complete(
        &self,
        _request: CompletionRequest,
        sink: &dyn CompletionSink,
        _cancel: CancellationToken,
    ) -> Result<CompletionOutput, EngineError> {
        let mut rx = self.step_rx.lock().await;
        let mut full = String::new();
        for idx in 0..self.chunks {
            rx.recv().await.expect("healthy subscriber ack expected");
            let chunk = format!("{idx}:");
            full.push_str(&chunk);
            sink.emit_text_delta(chunk);
        }
        rx.recv().await.expect("final ack expected");
        Ok(CompletionOutput {
            status: CompletionStatus::Completed,
            parts: vec![AssistantPart::Text { text: full }],
            usage: None,
        })
    }
}

fn setup_burst_engine(
    chunks: usize,
    gate: Option<Arc<Notify>>,
    replay_capacity: usize,
    subscriber_capacity: usize,
) -> (Engine, ModelRef) {
    let provider_id = ProviderId::new("provider-stream").unwrap();
    let model_id = ModelId::new("model-stream").unwrap();
    let model = ModelRef::new(provider_id.clone(), model_id.clone());

    let engine = Engine::builder()
        .provider(
            provider_id.clone(),
            Arc::new(BurstProvider { chunks, gate }),
        )
        .model(ModelSpec {
            provider_id,
            model_id,
            display_name: "Stream Model".to_owned(),
            api_format: ApiFormat::OpenAiResponses,
            max_output_tokens: 4_096,
        })
        .replay_capacity(replay_capacity)
        .subscriber_capacity(subscriber_capacity)
        .build()
        .unwrap();

    (engine, model)
}

#[tokio::test]
async fn subscribe_cursor_rules_and_eviction_recovery() {
    let (engine, model) = setup_burst_engine(10, None, 6, 2);
    let (handle, _) = engine
        .create_session(CreateSessionParams::new(model))
        .unwrap();

    let err = handle.subscribe(Some(1)).unwrap_err();
    assert_eq!(err.code, ErrorCode::InvalidState);
    assert_eq!(err.details.get("requested_after_seq"), Some(&json!(1)));
    assert_eq!(err.details.get("current_seq"), Some(&json!(0)));

    handle.set_model(handle.snapshot().model).unwrap();
    let mut from_zero = handle.subscribe(Some(0)).unwrap();
    match from_zero.recv().await {
        Some(SubscriptionItem::Event(env)) => {
            assert_eq!(env.seq, 1);
            assert!(matches!(env.event, SessionEvent::ModelChanged { .. }));
        }
        other => panic!("expected replayed seq 1 from after_seq=0, got {other:?}"),
    }
    drop(from_zero);

    handle
        .send_message(vec![ContentPart::text("turn 1")])
        .await
        .unwrap();

    tokio::time::timeout(Duration::from_secs(5), async {
        while handle.snapshot().state != SessionState::Idle {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("turn 1 should finish promptly");

    let snap = handle.snapshot();
    assert_eq!(snap.seq, 13);

    let err = handle.subscribe(Some(6)).unwrap_err();
    assert_eq!(err.code, ErrorCode::InvalidState);
    assert_eq!(err.details.get("requested_after_seq"), Some(&json!(6)));
    assert_eq!(err.details.get("oldest_available_seq"), Some(&json!(8)));
    assert_eq!(err.details.get("current_seq"), Some(&json!(13)));

    let mut boundary_sub = handle.subscribe(Some(7)).unwrap();
    assert_eq!(boundary_sub.session_id(), handle.id());
    let mut replayed = Vec::new();
    for _ in 0..6 {
        match boundary_sub.recv().await {
            Some(SubscriptionItem::Event(env)) => replayed.push(env.seq),
            other => panic!("expected replayed event, got {other:?}"),
        }
    }
    assert_eq!(replayed, (8..=13).collect::<Vec<_>>());

    let mut head_sub = handle.subscribe(None).unwrap();
    let mut recovered_sub = handle.subscribe(Some(snap.seq)).unwrap();

    handle.set_model(snap.model).unwrap();

    for sub in [&mut head_sub, &mut boundary_sub, &mut recovered_sub] {
        match sub.recv().await {
            Some(SubscriptionItem::Event(env)) => {
                assert_eq!(env.seq, 14);
                assert!(matches!(env.event, SessionEvent::ModelChanged { .. }));
            }
            other => panic!("expected live ModelChanged at seq 14, got {other:?}"),
        }
    }

    engine.close_session(handle.id()).await.unwrap();
    assert_eq!(
        handle.subscribe(None).unwrap_err().code,
        ErrorCode::InvalidState
    );
}

#[tokio::test]
async fn slow_subscriber_lags_without_blocking_healthy_subscribers_or_session() {
    let (step_tx, step_rx) = mpsc::unbounded_channel();
    let provider_id = ProviderId::new("provider-paced").unwrap();
    let model_id = ModelId::new("model-paced").unwrap();
    let model = ModelRef::new(provider_id.clone(), model_id.clone());

    let engine = Engine::builder()
        .provider(
            provider_id.clone(),
            Arc::new(PacedProvider {
                chunks: 10,
                step_rx: tokio::sync::Mutex::new(step_rx),
            }),
        )
        .model(ModelSpec {
            provider_id,
            model_id,
            display_name: "Paced Model".to_owned(),
            api_format: ApiFormat::OpenAiResponses,
            max_output_tokens: 1_024,
        })
        .replay_capacity(64)
        .subscriber_capacity(4)
        .build()
        .unwrap();

    let (handle, _) = engine
        .create_session(CreateSessionParams::new(model))
        .unwrap();

    let mut slow_sub = handle.subscribe(Some(0)).unwrap();
    let mut healthy_sub = handle.subscribe(Some(0)).unwrap();

    let healthy_task = tokio::spawn(async move {
        let mut seqs = Vec::new();
        while let Some(item) = healthy_sub.recv().await {
            match item {
                SubscriptionItem::Event(env) => match env.event {
                    SessionEvent::TurnCompleted { .. } => {
                        seqs.push(env.seq);
                        break;
                    }
                    SessionEvent::TurnFailed { error, .. } => {
                        panic!("unexpected TurnFailed in healthy subscriber: {error}");
                    }
                    SessionEvent::TurnCancelled { .. } => {
                        panic!("unexpected TurnCancelled in healthy subscriber");
                    }
                    _ => {
                        seqs.push(env.seq);
                        let _ = step_tx.send(());
                    }
                },
                SubscriptionItem::Closed(reason) => {
                    panic!("healthy subscriber closed unexpectedly: {reason:?}");
                }
            }
        }
        seqs
    });

    handle
        .send_message(vec![ContentPart::text("flood")])
        .await
        .unwrap();

    let healthy_seqs = tokio::time::timeout(Duration::from_secs(5), healthy_task)
        .await
        .expect("healthy subscriber timed out")
        .unwrap();
    assert_eq!(healthy_seqs, (1..=12).collect::<Vec<_>>());

    let mut slow_events = Vec::new();
    let mut close_reason = None;
    while let Some(item) = slow_sub.recv().await {
        match item {
            SubscriptionItem::Event(env) => slow_events.push(env.seq),
            SubscriptionItem::Closed(reason) => {
                close_reason = Some(reason);
                break;
            }
        }
    }
    assert_eq!(slow_events, vec![1, 2, 3, 4]);
    assert_eq!(close_reason, Some(SubscriptionClosedReason::Lagged));
    assert_eq!(slow_sub.recv().await, None);

    let mut full_on_close = handle.subscribe(None).unwrap();
    for _ in 0..4 {
        handle.set_model(handle.snapshot().model).unwrap();
    }
    let mut ready_on_close = handle.subscribe(None).unwrap();
    engine.close_session(handle.id()).await.unwrap();

    let mut full_reason = None;
    while let Some(item) = full_on_close.recv().await {
        if let SubscriptionItem::Closed(reason) = item {
            full_reason = Some(reason);
            break;
        }
    }
    assert_eq!(full_reason, Some(SubscriptionClosedReason::Lagged));

    let mut saw_session_closed_event = false;
    let mut ready_reason = None;
    while let Some(item) = ready_on_close.recv().await {
        match item {
            SubscriptionItem::Event(env) => {
                if env.event == SessionEvent::SessionClosed {
                    saw_session_closed_event = true;
                }
            }
            SubscriptionItem::Closed(reason) => {
                ready_reason = Some(reason);
                break;
            }
        }
    }
    assert!(saw_session_closed_event);
    assert_eq!(ready_reason, Some(SubscriptionClosedReason::SessionClosed));
}

#[tokio::test]
async fn ten_thousand_deltas_delivered_concurrently_to_two_subscribers_without_drops() {
    const CHUNKS: usize = 10_000;
    let gate = Arc::new(Notify::new());
    let (engine, model) = setup_burst_engine(CHUNKS, Some(Arc::clone(&gate)), 1_024, CHUNKS + 16);
    let (handle, _) = engine
        .create_session(CreateSessionParams::new(model))
        .unwrap();

    let sub_a = handle.subscribe(Some(0)).unwrap();
    let sub_b = handle.subscribe(Some(0)).unwrap();

    let consume = |mut sub: EventSubscription| {
        tokio::spawn(async move {
            let mut expected_seq = 1_u64;
            let mut text = String::new();
            let mut delta_count = 0_usize;

            while let Some(item) = sub.recv().await {
                match item {
                    SubscriptionItem::Event(env) => {
                        assert_eq!(env.seq, expected_seq);
                        expected_seq += 1;
                        match env.event {
                            SessionEvent::TextDelta { delta, .. } => {
                                delta_count += 1;
                                text.push_str(&delta);
                            }
                            SessionEvent::TurnCompleted { .. } => break,
                            SessionEvent::TurnFailed { error, .. } => {
                                panic!("unexpected TurnFailed during 10k stream: {error}");
                            }
                            SessionEvent::TurnCancelled { .. } => {
                                panic!("unexpected TurnCancelled during 10k stream");
                            }
                            _ => {}
                        }
                    }
                    SubscriptionItem::Closed(reason) => {
                        panic!("unexpected subscription close: {reason:?}");
                    }
                }
            }

            (delta_count, expected_seq - 1, text)
        })
    };

    let task_a = consume(sub_a);
    let task_b = consume(sub_b);

    handle
        .send_message(vec![ContentPart::text("10k stream")])
        .await
        .unwrap();
    gate.notify_one();

    let (count_a, last_seq_a, text_a) = tokio::time::timeout(Duration::from_secs(5), task_a)
        .await
        .expect("subscriber A timed out")
        .unwrap();
    let (count_b, last_seq_b, text_b) = tokio::time::timeout(Duration::from_secs(5), task_b)
        .await
        .expect("subscriber B timed out")
        .unwrap();

    let expected_text: String = (0..CHUNKS).map(|idx| format!("{idx}:")).collect();
    assert_eq!(count_a, CHUNKS);
    assert_eq!(count_b, CHUNKS);
    assert_eq!(last_seq_a, (CHUNKS + 2) as u64);
    assert_eq!(last_seq_b, (CHUNKS + 2) as u64);
    assert_eq!(text_a, expected_text);
    assert_eq!(text_b, expected_text);
}

#[test]
fn subscriber_wake_can_read_the_session_and_registry() {
    use std::sync::mpsc;
    use std::task::{Context, Wake, Waker};

    struct ReadOnWake {
        engine: Arc<Engine>,
        handle: mewmal_engine::SessionHandle,
        observed: mpsc::Sender<(u64, usize)>,
    }

    impl Wake for ReadOnWake {
        fn wake(self: Arc<Self>) {
            self.observed
                .send((
                    self.handle.snapshot().seq,
                    self.engine.list_sessions().len(),
                ))
                .unwrap();
        }
    }

    let (tx, rx) = mpsc::channel();
    let worker = std::thread::spawn(move || {
        let (engine, model) = setup_burst_engine(0, None, 4, 4);
        let engine = Arc::new(engine);
        let (handle, _) = engine
            .create_session(CreateSessionParams::new(model.clone()))
            .unwrap();
        let mut sub = handle.subscribe(None).unwrap();
        let waker = Waker::from(Arc::new(ReadOnWake {
            engine: Arc::clone(&engine),
            handle: handle.clone(),
            observed: tx,
        }));
        let mut ctx = Context::from_waker(&waker);
        let mut first = Box::pin(sub.recv());
        assert!(first.as_mut().poll(&mut ctx).is_pending());
        handle.set_model(model).unwrap();
        assert!(first.as_mut().poll(&mut ctx).is_ready());
        drop(first);
        let mut last = Box::pin(sub.recv());
        assert!(last.as_mut().poll(&mut ctx).is_pending());
        tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap()
            .block_on(engine.close_session(handle.id()))
            .unwrap();
    });
    let timeout = Duration::from_secs(5);
    assert_eq!(
        rx.recv_timeout(timeout).expect("model change wake stalled"),
        (1, 1)
    );
    assert_eq!(
        rx.recv_timeout(timeout)
            .expect("session close wake stalled"),
        (2, 0)
    );
    worker.join().unwrap();
}
