use std::collections::VecDeque;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use mewmal_engine::{
    ApiFormat, AssistantPart, CancellationToken, CompletionOutput, CompletionRequest,
    CompletionSink, CompletionStatus, ContentPart, CreateSessionParams, Engine, EngineError,
    ErrorCode, EventEnvelope, EventSubscription, LlmProvider, Message, ModelId, ModelRef,
    ModelSpec, ProviderId, SessionEvent, SessionId, SessionState, SubscriptionClosedReason,
    SubscriptionItem, TurnStatus, Usage, async_trait,
};
use serde_json::json;
use tokio::sync::Notify;

type TurnHandler = Box<
    dyn FnOnce(
            CompletionRequest,
            &dyn CompletionSink,
            CancellationToken,
        )
            -> Pin<Box<dyn Future<Output = Result<CompletionOutput, EngineError>> + Send + '_>>
        + Send,
>;

struct ScriptedProvider {
    handlers: Mutex<VecDeque<TurnHandler>>,
}

impl ScriptedProvider {
    fn new() -> Self {
        Self {
            handlers: Mutex::new(VecDeque::new()),
        }
    }

    fn push_async<F>(&self, f: F)
    where
        F: for<'a> FnOnce(
                CompletionRequest,
                &'a dyn CompletionSink,
                CancellationToken,
            ) -> Pin<
                Box<dyn Future<Output = Result<CompletionOutput, EngineError>> + Send + 'a>,
            > + Send
            + 'static,
    {
        self.handlers.lock().unwrap().push_back(Box::new(f));
    }

    fn push_sync<F>(&self, f: F)
    where
        F: FnOnce(
                CompletionRequest,
                &dyn CompletionSink,
                CancellationToken,
            ) -> Result<CompletionOutput, EngineError>
            + Send
            + 'static,
    {
        self.push_async(move |req, sink, cancel| Box::pin(async move { f(req, sink, cancel) }));
    }
}

#[async_trait]
impl LlmProvider for ScriptedProvider {
    async fn complete(
        &self,
        request: CompletionRequest,
        sink: &dyn CompletionSink,
        cancel: CancellationToken,
    ) -> Result<CompletionOutput, EngineError> {
        let handler = self
            .handlers
            .lock()
            .unwrap()
            .pop_front()
            .expect("scripted provider ran out of handlers");
        handler(request, sink, cancel).await
    }
}

fn model_ref(provider: &str, model: &str) -> ModelRef {
    ModelRef::new(
        ProviderId::new(provider).unwrap(),
        ModelId::new(model).unwrap(),
    )
}

fn spec(provider: &str, model: &str, api_format: ApiFormat, max_output_tokens: u32) -> ModelSpec {
    ModelSpec {
        provider_id: ProviderId::new(provider).unwrap(),
        model_id: ModelId::new(model).unwrap(),
        display_name: format!("{provider}/{model}"),
        api_format,
        max_output_tokens,
    }
}

async fn next_event(sub: &mut EventSubscription) -> EventEnvelope {
    match sub.recv().await {
        Some(SubscriptionItem::Event(env)) => env,
        other => panic!("expected event, got {other:?}"),
    }
}

#[tokio::test]
async fn multi_turn_chat_incomplete_status_and_cumulative_usage() {
    let provider = Arc::new(ScriptedProvider::new());
    let model = model_ref("provider-a", "model-alpha");
    let engine = Engine::builder()
        .provider(
            model.provider_id.clone(),
            Arc::clone(&provider) as Arc<dyn LlmProvider>,
        )
        .model(spec(
            "provider-a",
            "model-alpha",
            ApiFormat::OpenAiResponses,
            2_048,
        ))
        .build()
        .unwrap();

    let unknown = model_ref("provider-a", "missing");
    assert_eq!(
        engine
            .create_session(CreateSessionParams::new(unknown))
            .unwrap_err()
            .code,
        ErrorCode::InvalidInput
    );

    let (handle, initial_snap) = engine
        .create_session(CreateSessionParams::new(model.clone()).with_system_prompt("be concise"))
        .unwrap();
    tokio::time::sleep(std::time::Duration::from_millis(2)).await;
    let (handle_2, _) = engine
        .create_session(CreateSessionParams::new(model.clone()))
        .unwrap();
    assert_eq!(initial_snap.seq, 0);
    assert_eq!(initial_snap.state, SessionState::Idle);
    assert_eq!(initial_snap.system_prompt.as_deref(), Some("be concise"));
    assert!(initial_snap.messages.is_empty());
    assert!(initial_snap.active_turn.is_none());
    assert_eq!(initial_snap.usage, Usage::default());

    let listed = engine.list_sessions();
    assert_eq!(listed.len(), 2);
    assert!(listed[0].session_id < listed[1].session_id);
    assert_eq!(listed[0].session_id, handle.id());
    assert_eq!(listed[1].session_id, handle_2.id());
    engine.close_session(handle_2.id()).await.unwrap();
    assert_eq!(engine.list_sessions().len(), 1);
    assert_eq!(engine.session(handle.id()).unwrap().id(), handle.id());
    assert_eq!(
        engine.session(SessionId::new()).unwrap_err().code,
        ErrorCode::NotFound
    );

    let mut sub = handle.subscribe(Some(initial_snap.seq)).unwrap();

    let usage_1 = Usage {
        input_tokens: 100,
        output_tokens: 40,
        cached_input_tokens: 10,
        cache_write_tokens: 5,
        reasoning_tokens: 12,
    };
    provider.push_sync(move |_req, sink, _cancel| {
        sink.emit_reasoning_delta("plan ".to_owned());
        sink.emit_text_delta("hello ".to_owned());
        sink.emit_text_delta("world".to_owned());
        Ok(CompletionOutput {
            status: CompletionStatus::Completed,
            parts: vec![
                AssistantPart::Reasoning {
                    text: "plan ".to_owned(),
                    provider_state: None,
                },
                AssistantPart::Text {
                    text: "hello world".to_owned(),
                },
            ],
            usage: Some(usage_1),
        })
    });

    let raw_user_text = "  preserve leading and trailing whitespace  ";
    let turn_1 = handle
        .send_message(vec![ContentPart::text(raw_user_text)])
        .await
        .unwrap();

    let e1 = next_event(&mut sub).await;
    assert_eq!(e1.seq, 1);
    match e1.event {
        SessionEvent::TurnStarted {
            turn_id,
            model: started_model,
            user_message,
        } => {
            assert_eq!(turn_id, turn_1);
            assert_eq!(started_model, model);
            assert_eq!(user_message.parts, vec![ContentPart::text(raw_user_text)]);
        }
        other => panic!("expected TurnStarted first, got {other:?}"),
    }

    let e2 = next_event(&mut sub).await;
    assert_eq!(e2.seq, 2);
    assert_eq!(
        e2.event,
        SessionEvent::ReasoningDelta {
            turn_id: turn_1,
            delta: "plan ".to_owned(),
        }
    );

    let e3 = next_event(&mut sub).await;
    assert_eq!(e3.seq, 3);
    assert_eq!(
        e3.event,
        SessionEvent::TextDelta {
            turn_id: turn_1,
            delta: "hello ".to_owned(),
        }
    );

    let e4 = next_event(&mut sub).await;
    assert_eq!(e4.seq, 4);
    assert_eq!(
        e4.event,
        SessionEvent::TextDelta {
            turn_id: turn_1,
            delta: "world".to_owned(),
        }
    );

    let e5 = next_event(&mut sub).await;
    assert_eq!(e5.seq, 5);
    match e5.event {
        SessionEvent::TurnCompleted { turn_id, message } => {
            assert_eq!(turn_id, turn_1);
            assert_eq!(message.status, TurnStatus::Completed);
            assert_eq!(message.usage, Some(usage_1));
        }
        other => panic!("expected TurnCompleted, got {other:?}"),
    }

    let usage_2 = Usage {
        input_tokens: 150,
        output_tokens: 60,
        cached_input_tokens: 40,
        cache_write_tokens: 0,
        reasoning_tokens: 8,
    };
    provider.push_sync(move |req, sink, _cancel| {
        assert_eq!(req.system_prompt.as_deref(), Some("be concise"));
        assert_eq!(req.max_output_tokens, 2_048);
        assert_eq!(req.messages.len(), 3);
        sink.emit_text_delta("truncated".to_owned());
        Ok(CompletionOutput {
            status: CompletionStatus::Incomplete,
            parts: vec![AssistantPart::Text {
                text: "truncated".to_owned(),
            }],
            usage: Some(usage_2),
        })
    });

    let turn_2 = handle
        .send_message(vec![ContentPart::text("continue")])
        .await
        .unwrap();

    loop {
        let env = next_event(&mut sub).await;
        if let SessionEvent::TurnCompleted { turn_id, message } = env.event {
            assert_eq!(turn_id, turn_2);
            assert_eq!(message.status, TurnStatus::Incomplete);
            break;
        }
    }

    let final_snap = handle.snapshot();
    assert_eq!(final_snap.state, SessionState::Idle);
    assert_eq!(final_snap.messages.len(), 4);
    assert_eq!(
        final_snap.usage,
        Usage {
            input_tokens: 250,
            output_tokens: 100,
            cached_input_tokens: 50,
            cache_write_tokens: 5,
            reasoning_tokens: 20,
        }
    );
}

#[tokio::test]
async fn mid_turn_snapshot_resume_has_no_gaps_or_duplicates() {
    let provider = Arc::new(ScriptedProvider::new());
    let model = model_ref("provider-a", "model-alpha");
    let engine = Engine::builder()
        .provider(
            model.provider_id.clone(),
            Arc::clone(&provider) as Arc<dyn LlmProvider>,
        )
        .model(spec(
            "provider-a",
            "model-alpha",
            ApiFormat::OpenAiResponses,
            512,
        ))
        .build()
        .unwrap();

    let (handle, _) = engine
        .create_session(CreateSessionParams::new(model.clone()))
        .unwrap();

    let first_half_sent = Arc::new(Notify::new());
    let allow_second_half = Arc::new(Notify::new());
    let first_half_sent_tx = Arc::clone(&first_half_sent);
    let allow_second_half_rx = Arc::clone(&allow_second_half);

    provider.push_async(move |_req, sink, _cancel| {
        Box::pin(async move {
            sink.emit_reasoning_delta("th".to_owned());
            sink.emit_text_delta("hel".to_owned());
            first_half_sent_tx.notify_one();
            allow_second_half_rx.notified().await;
            sink.emit_reasoning_delta("ink".to_owned());
            sink.emit_text_delta("lo!".to_owned());
            Ok(CompletionOutput {
                status: CompletionStatus::Completed,
                parts: vec![
                    AssistantPart::Reasoning {
                        text: "think".to_owned(),
                        provider_state: None,
                    },
                    AssistantPart::Text {
                        text: "hello!".to_owned(),
                    },
                ],
                usage: None,
            })
        })
    });

    let turn_id = handle
        .send_message(vec![ContentPart::text("hi")])
        .await
        .unwrap();
    first_half_sent.notified().await;

    let mid_snap = handle.snapshot();
    assert_eq!(mid_snap.state, SessionState::Running { turn_id });
    let active = mid_snap.active_turn.expect("active turn must be present");
    assert_eq!(active.turn_id, turn_id);
    assert_eq!(active.model, model);
    assert_eq!(active.text, "hel");
    assert_eq!(active.reasoning, "th");

    let mut resumed = handle.subscribe(Some(mid_snap.seq)).unwrap();
    allow_second_half.notify_one();

    let mut text = active.text;
    let mut reasoning = active.reasoning;
    let mut last_seq = mid_snap.seq;

    loop {
        let env = next_event(&mut resumed).await;
        assert_eq!(env.seq, last_seq + 1);
        last_seq = env.seq;
        match env.event {
            SessionEvent::TextDelta { delta, .. } => text.push_str(&delta),
            SessionEvent::ReasoningDelta { delta, .. } => reasoning.push_str(&delta),
            SessionEvent::TurnCompleted { .. } => break,
            other => panic!("unexpected resumed event: {other:?}"),
        }
    }

    assert_eq!(text, "hello!");
    assert_eq!(reasoning, "think");
}

#[tokio::test]
async fn state_machine_conflicts_cancellation_failures_and_panic_recovery() {
    let provider = Arc::new(ScriptedProvider::new());
    let model_1 = model_ref("provider-a", "model-1");
    let model_2 = model_ref("provider-a", "model-2");
    let engine = Engine::builder()
        .provider(
            model_1.provider_id.clone(),
            Arc::clone(&provider) as Arc<dyn LlmProvider>,
        )
        .model(spec(
            "provider-a",
            "model-1",
            ApiFormat::OpenAiResponses,
            512,
        ))
        .model(spec(
            "provider-a",
            "model-2",
            ApiFormat::OpenAiChatCompletions,
            512,
        ))
        .build()
        .unwrap();

    let (handle, _) = engine
        .create_session(CreateSessionParams::new(model_1.clone()))
        .unwrap();

    assert!(!handle.cancel_turn().unwrap());
    let empty_err = handle.send_message(vec![]).await.unwrap_err();
    assert_eq!(empty_err.code, ErrorCode::InvalidInput);
    assert_eq!(empty_err.details.get("field"), Some(&json!("parts")));

    let blank_err = handle
        .send_message(vec![ContentPart::text("   \n\t  ")])
        .await
        .unwrap_err();
    assert_eq!(blank_err.code, ErrorCode::InvalidInput);
    assert_eq!(blank_err.details.get("field"), Some(&json!("parts")));

    assert_eq!(
        handle
            .set_model(model_ref("provider-a", "unknown"))
            .unwrap_err()
            .code,
        ErrorCode::InvalidInput
    );
    assert_eq!(handle.snapshot().seq, 0);
    assert!(handle.snapshot().messages.is_empty());

    let mut sub = handle.subscribe(Some(0)).unwrap();

    let started = Arc::new(Notify::new());
    let started_tx = Arc::clone(&started);
    provider.push_async(move |_req, sink, cancel| {
        Box::pin(async move {
            sink.emit_reasoning_delta("r1".to_owned());
            sink.emit_text_delta("part-1 ".to_owned());
            sink.emit_text_delta("part-2".to_owned());
            started_tx.notify_one();
            cancel.cancelled().await;
            Err(EngineError::cancelled("cancelled by caller"))
        })
    });

    let turn_1 = handle
        .send_message(vec![ContentPart::text("cancel me")])
        .await
        .unwrap();
    started.notified().await;

    assert_eq!(
        handle
            .send_message(vec![ContentPart::text("overlap")])
            .await
            .unwrap_err()
            .code,
        ErrorCode::Conflict
    );
    assert_eq!(
        handle.set_model(model_2.clone()).unwrap_err().code,
        ErrorCode::Conflict
    );
    assert!(handle.cancel_turn().unwrap());

    loop {
        let env = next_event(&mut sub).await;
        if let SessionEvent::TurnCancelled {
            turn_id,
            partial_message,
        } = env.event
        {
            assert_eq!(turn_id, turn_1);
            let partial = partial_message.expect("partial message expected");
            assert_eq!(partial.status, TurnStatus::Cancelled);
            assert_eq!(
                partial.parts,
                vec![
                    AssistantPart::Reasoning {
                        text: "r1".to_owned(),
                        provider_state: None,
                    },
                    AssistantPart::Text {
                        text: "part-1 part-2".to_owned(),
                    },
                ]
            );
            break;
        }
    }
    assert_eq!(handle.snapshot().state, SessionState::Idle);
    assert_eq!(handle.snapshot().messages.len(), 2);

    let started_2 = Arc::new(Notify::new());
    let started_2_tx = Arc::clone(&started_2);
    provider.push_async(move |_req, _sink, cancel| {
        Box::pin(async move {
            started_2_tx.notify_one();
            cancel.cancelled().await;
            Err(EngineError::cancelled("cancelled immediately"))
        })
    });

    let turn_2 = handle
        .send_message(vec![ContentPart::text("cancel empty")])
        .await
        .unwrap();
    started_2.notified().await;
    assert!(handle.cancel_turn().unwrap());

    loop {
        let env = next_event(&mut sub).await;
        if let SessionEvent::TurnCancelled {
            turn_id,
            partial_message,
        } = env.event
        {
            assert_eq!(turn_id, turn_2);
            assert!(partial_message.is_none());
            break;
        }
    }
    assert_eq!(handle.snapshot().messages.len(), 3);

    provider.push_sync(|_req, sink, _cancel| {
        sink.emit_text_delta("partial before fail".to_owned());
        Err(EngineError::new(ErrorCode::Upstream, "502 bad gateway").with_retryable(true))
    });

    let turn_3 = handle
        .send_message(vec![ContentPart::text("fail")])
        .await
        .unwrap();
    loop {
        let env = next_event(&mut sub).await;
        if let SessionEvent::TurnFailed {
            turn_id,
            error,
            partial_message,
        } = env.event
        {
            assert_eq!(turn_id, turn_3);
            assert_eq!(error.code, ErrorCode::Upstream);
            assert!(error.retryable);
            let partial = partial_message.expect("partial message expected on failure");
            assert_eq!(partial.status, TurnStatus::Failed);
            assert_eq!(
                partial.parts,
                vec![AssistantPart::Text {
                    text: "partial before fail".to_owned(),
                }]
            );
            break;
        }
    }
    assert_eq!(handle.snapshot().state, SessionState::Idle);
    let messages_before_empty_fail = handle.snapshot().messages.len();

    provider.push_sync(|_req, _sink, _cancel| {
        Err(EngineError::new(ErrorCode::RateLimited, "429 too many requests").with_retryable(true))
    });

    let turn_3b = handle
        .send_message(vec![ContentPart::text("fail before delta")])
        .await
        .unwrap();
    loop {
        let env = next_event(&mut sub).await;
        if let SessionEvent::TurnFailed {
            turn_id,
            error,
            partial_message,
        } = env.event
        {
            assert_eq!(turn_id, turn_3b);
            assert_eq!(error.code, ErrorCode::RateLimited);
            assert!(error.retryable);
            assert!(partial_message.is_none());
            break;
        }
    }
    assert_eq!(
        handle.snapshot().messages.len(),
        messages_before_empty_fail + 1
    );

    provider.push_sync(|_req, sink, _cancel| {
        sink.emit_text_delta("before panic".to_owned());
        panic!("simulated provider bug");
    });

    let turn_4 = handle
        .send_message(vec![ContentPart::text("panic")])
        .await
        .unwrap();
    loop {
        let env = next_event(&mut sub).await;
        if let SessionEvent::TurnFailed {
            turn_id,
            error,
            partial_message,
        } = env.event
        {
            assert_eq!(turn_id, turn_4);
            assert_eq!(error.code, ErrorCode::Internal);
            let partial = partial_message.expect("partial before panic must be saved");
            assert_eq!(partial.status, TurnStatus::Failed);
            assert_eq!(
                partial.parts,
                vec![AssistantPart::Text {
                    text: "before panic".to_owned(),
                }]
            );
            break;
        }
    }
    assert_eq!(handle.snapshot().state, SessionState::Idle);

    assert_eq!(handle.set_model(model_2.clone()).unwrap(), model_2);
    let env = next_event(&mut sub).await;
    assert_eq!(
        env.event,
        SessionEvent::ModelChanged {
            previous_model: model_1,
            current_model: model_2,
        }
    );

    provider.push_sync(|_req, sink, _cancel| {
        sink.emit_text_delta("recovered".to_owned());
        Ok(CompletionOutput {
            status: CompletionStatus::Completed,
            parts: vec![AssistantPart::Text {
                text: "recovered".to_owned(),
            }],
            usage: None,
        })
    });
    let turn_5 = handle
        .send_message(vec![ContentPart::text("still alive")])
        .await
        .unwrap();
    loop {
        let env = next_event(&mut sub).await;
        if let SessionEvent::TurnCompleted { turn_id, message } = env.event {
            assert_eq!(turn_id, turn_5);
            assert_eq!(message.status, TurnStatus::Completed);
            break;
        }
    }
}

#[tokio::test]
async fn close_session_awaits_cancelled_provider_and_terminates_handle_and_subscribers() {
    let provider = Arc::new(ScriptedProvider::new());
    let model = model_ref("provider-a", "model-1");
    let engine = Engine::builder()
        .provider(
            model.provider_id.clone(),
            Arc::clone(&provider) as Arc<dyn LlmProvider>,
        )
        .model(spec(
            "provider-a",
            "model-1",
            ApiFormat::OpenAiResponses,
            512,
        ))
        .build()
        .unwrap();

    let (handle, _) = engine
        .create_session(CreateSessionParams::new(model.clone()))
        .unwrap();
    let mut sub = handle.subscribe(Some(0)).unwrap();

    let provider_entered = Arc::new(Notify::new());
    let provider_cleanup_done = Arc::new(AtomicBool::new(false));
    let provider_entered_tx = Arc::clone(&provider_entered);
    let provider_cleanup_flag = Arc::clone(&provider_cleanup_done);

    provider.push_async(move |_req, _sink, cancel| {
        Box::pin(async move {
            provider_entered_tx.notify_one();
            cancel.cancelled().await;
            tokio::time::sleep(std::time::Duration::from_millis(30)).await;
            provider_cleanup_flag.store(true, Ordering::SeqCst);
            Err(EngineError::cancelled("session closed"))
        })
    });

    handle
        .send_message(vec![ContentPart::text("long running")])
        .await
        .unwrap();
    provider_entered.notified().await;

    engine.close_session(handle.id()).await.unwrap();
    assert!(
        provider_cleanup_done.load(Ordering::SeqCst),
        "close_session must await active provider task completion before returning"
    );

    let e1 = next_event(&mut sub).await;
    assert!(matches!(e1.event, SessionEvent::TurnStarted { .. }));
    let e2 = next_event(&mut sub).await;
    assert_eq!(e2.event, SessionEvent::SessionClosed);
    assert_eq!(
        sub.recv().await,
        Some(SubscriptionItem::Closed(
            SubscriptionClosedReason::SessionClosed
        ))
    );
    assert_eq!(sub.recv().await, None);
    assert_eq!(sub.recv().await, None);

    assert!(engine.list_sessions().is_empty());
    assert_eq!(
        engine.session(handle.id()).unwrap_err().code,
        ErrorCode::NotFound
    );
    assert_eq!(
        engine.close_session(handle.id()).await.unwrap_err().code,
        ErrorCode::NotFound
    );

    let closed_snap = handle.snapshot();
    assert_eq!(closed_snap.state, SessionState::Closed);
    assert!(closed_snap.active_turn.is_none());
    assert_eq!(
        handle
            .send_message(vec![ContentPart::text("after close")])
            .await
            .unwrap_err()
            .code,
        ErrorCode::InvalidState
    );
    assert_eq!(
        handle.cancel_turn().unwrap_err().code,
        ErrorCode::InvalidState
    );
    assert_eq!(
        handle.set_model(model).unwrap_err().code,
        ErrorCode::InvalidState
    );
    assert_eq!(
        handle.subscribe(None).unwrap_err().code,
        ErrorCode::InvalidState
    );
}

#[tokio::test]
async fn send_message_commits_running_state_and_user_message_before_provider_runs() {
    let provider = Arc::new(ScriptedProvider::new());
    let model = model_ref("provider-a", "model-1");
    let engine = Engine::builder()
        .provider(
            model.provider_id.clone(),
            Arc::clone(&provider) as Arc<dyn LlmProvider>,
        )
        .model(spec(
            "provider-a",
            "model-1",
            ApiFormat::OpenAiResponses,
            512,
        ))
        .build()
        .unwrap();

    let (handle, _) = engine
        .create_session(CreateSessionParams::new(model.clone()))
        .unwrap();
    let mut sub = handle.subscribe(Some(0)).unwrap();

    let release_provider = Arc::new(Notify::new());
    let release_provider_rx = Arc::clone(&release_provider);
    let submitted_parts = vec![ContentPart::text(""), ContentPart::text("  hi  ")];
    let expected_request_parts = submitted_parts.clone();

    provider.push_async(move |req, _sink, _cancel| {
        Box::pin(async move {
            release_provider_rx.notified().await;
            match req.messages.as_slice() {
                [Message::User(user)] => assert_eq!(user.parts, expected_request_parts),
                other => panic!("expected single user message, got {other:?}"),
            }
            Ok(CompletionOutput {
                status: CompletionStatus::Completed,
                parts: vec![AssistantPart::Text {
                    text: "ack".to_owned(),
                }],
                usage: None,
            })
        })
    });

    let turn_id = handle.send_message(submitted_parts.clone()).await.unwrap();

    let snap = handle.snapshot();
    assert_eq!(snap.state, SessionState::Running { turn_id });
    assert!(snap.seq >= 1);
    let active = snap
        .active_turn
        .expect("active turn must be populated immediately after send_message");
    assert_eq!(active.turn_id, turn_id);
    assert_eq!(active.model, model);
    assert!(active.text.is_empty());
    assert!(active.reasoning.is_empty());
    match snap.messages.as_slice() {
        [Message::User(user)] => assert_eq!(user.parts, submitted_parts),
        other => panic!("expected submitted user message in snapshot, got {other:?}"),
    }

    release_provider.notify_one();

    let e1 = next_event(&mut sub).await;
    assert_eq!(e1.seq, 1);
    assert!(matches!(e1.event, SessionEvent::TurnStarted { turn_id: id, .. } if id == turn_id));

    let e2 = next_event(&mut sub).await;
    assert_eq!(e2.seq, 2);
    assert!(matches!(e2.event, SessionEvent::TurnCompleted { turn_id: id, .. } if id == turn_id));
    assert_eq!(handle.snapshot().state, SessionState::Idle);
}
