use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use mewmal_engine::{
    ApiFormat, AssistantPart, CancellationToken, CompletionOutput, CompletionRequest,
    CompletionSink, CompletionStatus, ContentPart, CreateSessionParams, Engine, EngineError,
    EventSubscription, LlmProvider, Message, ModelId, ModelRef, ModelSpec, ProviderId,
    ProviderState, SessionEvent, SubscriptionItem, async_trait,
};
use serde_json::json;

struct RecordingProvider {
    requests: Mutex<Vec<CompletionRequest>>,
    responses: Mutex<VecDeque<CompletionOutput>>,
}

impl RecordingProvider {
    fn new() -> Self {
        Self {
            requests: Mutex::new(Vec::new()),
            responses: Mutex::new(VecDeque::new()),
        }
    }

    fn push_output(&self, output: CompletionOutput) {
        self.responses.lock().unwrap().push_back(output);
    }

    fn recorded_requests(&self) -> Vec<CompletionRequest> {
        self.requests.lock().unwrap().clone()
    }
}

#[async_trait]
impl LlmProvider for RecordingProvider {
    async fn complete(
        &self,
        request: CompletionRequest,
        _sink: &dyn CompletionSink,
        _cancel: CancellationToken,
    ) -> Result<CompletionOutput, EngineError> {
        self.requests.lock().unwrap().push(request);
        Ok(self
            .responses
            .lock()
            .unwrap()
            .pop_front()
            .expect("recording provider ran out of responses"))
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

async fn wait_for_turn_completed(sub: &mut EventSubscription) {
    while let Some(item) = sub.recv().await {
        if let SubscriptionItem::Event(env) = item
            && matches!(env.event, SessionEvent::TurnCompleted { .. })
        {
            return;
        }
    }
    panic!("subscription ended before TurnCompleted");
}

#[tokio::test]
async fn provider_state_replay_scoping_across_model_and_format_switches() {
    let provider_a = Arc::new(RecordingProvider::new());
    let provider_b = Arc::new(RecordingProvider::new());
    let model_a1 = model_ref("provider-a", "model-1");
    let model_a2 = model_ref("provider-a", "model-2");
    let model_b1 = model_ref("provider-b", "model-1");

    let engine = Engine::builder()
        .provider(
            model_a1.provider_id.clone(),
            Arc::clone(&provider_a) as Arc<dyn LlmProvider>,
        )
        .provider(
            model_b1.provider_id.clone(),
            Arc::clone(&provider_b) as Arc<dyn LlmProvider>,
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
            ApiFormat::OpenAiResponses,
            512,
        ))
        .model(spec(
            "provider-b",
            "model-1",
            ApiFormat::AnthropicMessages,
            512,
        ))
        .build()
        .unwrap();

    let (handle, _) = engine
        .create_session(CreateSessionParams::new(model_a1.clone()))
        .unwrap();
    let mut sub = handle.subscribe(Some(0)).unwrap();

    let responses_state = ProviderState {
        api_format: ApiFormat::OpenAiResponses,
        data: json!({ "encrypted": "blob-1" }),
    };

    provider_a.push_output(CompletionOutput {
        status: CompletionStatus::Completed,
        parts: vec![
            AssistantPart::Reasoning {
                text: "thought-1".to_owned(),
                provider_state: Some(responses_state.clone()),
            },
            AssistantPart::Opaque {
                provider_state: responses_state.clone(),
            },
            AssistantPart::Text {
                text: "answer-1".to_owned(),
            },
        ],
        usage: None,
    });
    handle
        .send_message(vec![ContentPart::text("q1")])
        .await
        .unwrap();
    wait_for_turn_completed(&mut sub).await;

    provider_a.push_output(CompletionOutput {
        status: CompletionStatus::Completed,
        parts: vec![AssistantPart::Opaque {
            provider_state: ProviderState {
                api_format: ApiFormat::OpenAiResponses,
                data: json!({ "encrypted": "blob-2" }),
            },
        }],
        usage: None,
    });
    handle
        .send_message(vec![ContentPart::text("q2")])
        .await
        .unwrap();
    wait_for_turn_completed(&mut sub).await;

    handle.set_model(model_a2).unwrap();
    provider_a.push_output(CompletionOutput {
        status: CompletionStatus::Completed,
        parts: vec![AssistantPart::Text {
            text: "answer-3".to_owned(),
        }],
        usage: None,
    });
    handle
        .send_message(vec![ContentPart::text("q3")])
        .await
        .unwrap();
    wait_for_turn_completed(&mut sub).await;

    handle.set_model(model_b1).unwrap();
    provider_b.push_output(CompletionOutput {
        status: CompletionStatus::Completed,
        parts: vec![AssistantPart::Text {
            text: "answer-4".to_owned(),
        }],
        usage: None,
    });
    handle
        .send_message(vec![ContentPart::text("q4")])
        .await
        .unwrap();
    wait_for_turn_completed(&mut sub).await;

    let reqs_a = provider_a.recorded_requests();
    assert_eq!(reqs_a.len(), 3);

    match &reqs_a[1].messages[1] {
        Message::Assistant(msg) => {
            assert_eq!(msg.parts.len(), 3);
            assert_eq!(
                msg.parts[0],
                AssistantPart::Reasoning {
                    text: "thought-1".to_owned(),
                    provider_state: Some(responses_state.clone()),
                }
            );
            assert_eq!(
                msg.parts[1],
                AssistantPart::Opaque {
                    provider_state: responses_state,
                }
            );
        }
        other => panic!("expected assistant message, got {other:?}"),
    }

    assert_eq!(reqs_a[2].messages.len(), 4);
    match &reqs_a[2].messages[1] {
        Message::Assistant(msg) => {
            assert_eq!(
                msg.parts,
                vec![
                    AssistantPart::Reasoning {
                        text: "thought-1".to_owned(),
                        provider_state: None,
                    },
                    AssistantPart::Text {
                        text: "answer-1".to_owned(),
                    },
                ]
            );
        }
        other => panic!("expected stripped assistant message, got {other:?}"),
    }

    let reqs_b = provider_b.recorded_requests();
    assert_eq!(reqs_b.len(), 1);
    assert_eq!(reqs_b[0].messages.len(), 6);

    let snap = handle.snapshot();
    assert_eq!(snap.messages.len(), 8);
    match &snap.messages[1] {
        Message::Assistant(msg) => assert_eq!(msg.parts.len(), 3),
        other => panic!("expected intact assistant message, got {other:?}"),
    }
    match &snap.messages[3] {
        Message::Assistant(msg) => assert_eq!(msg.parts.len(), 1),
        other => panic!("expected intact opaque assistant message, got {other:?}"),
    }
}

#[tokio::test]
async fn empty_reasoning_and_mismatched_inner_provider_state_projection() {
    let provider = Arc::new(RecordingProvider::new());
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
            ApiFormat::OpenAiResponses,
            512,
        ))
        .build()
        .unwrap();

    let (handle, _) = engine
        .create_session(CreateSessionParams::new(model_1))
        .unwrap();
    let mut sub = handle.subscribe(Some(0)).unwrap();

    let matching_state = ProviderState {
        api_format: ApiFormat::OpenAiResponses,
        data: json!({ "encrypted": "matching-empty-reasoning" }),
    };
    let mismatched_state = ProviderState {
        api_format: ApiFormat::AnthropicMessages,
        data: json!({ "sig": "wrong-format" }),
    };

    provider.push_output(CompletionOutput {
        status: CompletionStatus::Completed,
        parts: vec![
            AssistantPart::Reasoning {
                text: String::new(),
                provider_state: Some(matching_state.clone()),
            },
            AssistantPart::Reasoning {
                text: String::new(),
                provider_state: Some(mismatched_state.clone()),
            },
            AssistantPart::Reasoning {
                text: "kept text".to_owned(),
                provider_state: Some(mismatched_state.clone()),
            },
            AssistantPart::Opaque {
                provider_state: mismatched_state,
            },
            AssistantPart::Text {
                text: "visible".to_owned(),
            },
        ],
        usage: None,
    });
    handle
        .send_message(vec![ContentPart::text("turn 1")])
        .await
        .unwrap();
    wait_for_turn_completed(&mut sub).await;

    provider.push_output(CompletionOutput {
        status: CompletionStatus::Completed,
        parts: vec![AssistantPart::Text {
            text: "reply 2".to_owned(),
        }],
        usage: None,
    });
    handle
        .send_message(vec![ContentPart::text("turn 2")])
        .await
        .unwrap();
    wait_for_turn_completed(&mut sub).await;

    handle.set_model(model_2).unwrap();
    provider.push_output(CompletionOutput {
        status: CompletionStatus::Completed,
        parts: vec![AssistantPart::Text {
            text: "reply 3".to_owned(),
        }],
        usage: None,
    });
    handle
        .send_message(vec![ContentPart::text("turn 3")])
        .await
        .unwrap();
    wait_for_turn_completed(&mut sub).await;

    let reqs = provider.recorded_requests();
    assert_eq!(reqs.len(), 3);

    match &reqs[1].messages[1] {
        Message::Assistant(msg) => {
            assert_eq!(
                msg.parts,
                vec![
                    AssistantPart::Reasoning {
                        text: String::new(),
                        provider_state: Some(matching_state),
                    },
                    AssistantPart::Reasoning {
                        text: "kept text".to_owned(),
                        provider_state: None,
                    },
                    AssistantPart::Text {
                        text: "visible".to_owned(),
                    },
                ]
            );
        }
        other => panic!("expected assistant message on same target, got {other:?}"),
    }

    match &reqs[2].messages[1] {
        Message::Assistant(msg) => {
            assert_eq!(
                msg.parts,
                vec![
                    AssistantPart::Reasoning {
                        text: "kept text".to_owned(),
                        provider_state: None,
                    },
                    AssistantPart::Text {
                        text: "visible".to_owned(),
                    },
                ]
            );
        }
        other => panic!("expected assistant message on switched target, got {other:?}"),
    }

    let snap = handle.snapshot();
    match &snap.messages[1] {
        Message::Assistant(msg) => assert_eq!(msg.parts.len(), 5),
        other => panic!("expected intact stored assistant message, got {other:?}"),
    }
}
