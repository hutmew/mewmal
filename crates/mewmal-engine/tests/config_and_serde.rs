use std::collections::BTreeMap;
use std::str::FromStr;
use std::sync::Arc;
use std::time::Duration;

use mewmal_engine::{
    ActiveTurnSnapshot, ApiFormat, AssistantMessage, AssistantPart, CancellationToken,
    CompletionOutput, CompletionRequest, CompletionSink, CompletionStatus, ContentPart,
    CreateSessionParams, DEFAULT_REPLAY_CAPACITY, DEFAULT_SUBSCRIBER_CAPACITY, Engine, EngineError,
    ErrorCode, EventEnvelope, LlmProvider, Message, ModelId, ModelRef, ModelSpec, ProviderId,
    ProviderState, SessionEvent, SessionId, SessionState, SubscriptionClosedReason,
    SubscriptionItem, TurnId, TurnStatus, Usage, UserMessage, async_trait,
};
use serde_json::{Value, json};

struct NoopProvider;

#[async_trait]
impl LlmProvider for NoopProvider {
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

fn spec(provider: &str, model: &str, api_format: ApiFormat, max_output_tokens: u32) -> ModelSpec {
    ModelSpec {
        provider_id: ProviderId::new(provider).unwrap(),
        model_id: ModelId::new(model).unwrap(),
        display_name: format!("{provider}/{model}"),
        api_format,
        max_output_tokens,
    }
}

#[tokio::test]
async fn documented_default_capacities() {
    assert_eq!(DEFAULT_REPLAY_CAPACITY, 1_024);
    assert_eq!(DEFAULT_SUBSCRIBER_CAPACITY, 256);

    let provider_id = ProviderId::new("provider-a").unwrap();
    let model_spec = spec("provider-a", "model-1", ApiFormat::OpenAiResponses, 100);
    let model = model_spec.model_ref();
    let engine = Engine::builder()
        .provider(provider_id, Arc::new(NoopProvider))
        .model(model_spec)
        .build()
        .unwrap();

    let (handle, _) = engine
        .create_session(CreateSessionParams::new(model.clone()))
        .unwrap();
    let mut unread_sub = handle.subscribe(None).unwrap();

    for _ in 0..DEFAULT_SUBSCRIBER_CAPACITY {
        handle.set_model(model.clone()).unwrap();
    }
    handle.set_model(model.clone()).unwrap();

    let mut received = Vec::new();
    let mut closed_reason = None;
    tokio::time::timeout(Duration::from_secs(5), async {
        while let Some(item) = unread_sub.recv().await {
            match item {
                SubscriptionItem::Event(env) => received.push(env.seq),
                SubscriptionItem::Closed(reason) => {
                    closed_reason = Some(reason);
                    break;
                }
            }
        }
    })
    .await
    .expect("timed out draining lagged default subscriber");

    assert_eq!(
        received,
        (1..=DEFAULT_SUBSCRIBER_CAPACITY as u64).collect::<Vec<_>>()
    );
    assert_eq!(closed_reason, Some(SubscriptionClosedReason::Lagged));

    let emitted_so_far = DEFAULT_SUBSCRIBER_CAPACITY + 1;
    for _ in emitted_so_far..DEFAULT_REPLAY_CAPACITY {
        handle.set_model(model.clone()).unwrap();
    }
    assert_eq!(handle.snapshot().seq, DEFAULT_REPLAY_CAPACITY as u64);
    drop(handle.subscribe(Some(0)).unwrap());

    handle.set_model(model).unwrap();
    let current_seq = DEFAULT_REPLAY_CAPACITY as u64 + 1;
    assert_eq!(handle.snapshot().seq, current_seq);

    let evicted = handle.subscribe(Some(0)).unwrap_err();
    assert_eq!(evicted.code, ErrorCode::InvalidState);
    assert_eq!(evicted.details.get("requested_after_seq"), Some(&json!(0)));
    assert_eq!(evicted.details.get("oldest_available_seq"), Some(&json!(2)));
    assert_eq!(
        evicted.details.get("current_seq"),
        Some(&json!(current_seq))
    );

    let mut oldest_sub = handle.subscribe(Some(1)).unwrap();
    match tokio::time::timeout(Duration::from_secs(5), oldest_sub.recv())
        .await
        .expect("timed out reading first replayed event")
    {
        Some(SubscriptionItem::Event(env)) => assert_eq!(env.seq, 2),
        other => panic!("expected first replayed seq 2, got {other:?}"),
    }
}

#[test]
fn builder_rejects_invalid_configurations() {
    let provider_a = ProviderId::new("provider-a").unwrap();
    let provider_b = ProviderId::new("provider-b").unwrap();

    let err = Engine::builder()
        .model(spec(
            "provider-a",
            "model-1",
            ApiFormat::OpenAiResponses,
            100,
        ))
        .build()
        .unwrap_err();
    assert_eq!(err.code, ErrorCode::InvalidConfiguration);

    let err = Engine::builder()
        .provider(provider_a.clone(), Arc::new(NoopProvider))
        .provider(provider_a.clone(), Arc::new(NoopProvider))
        .model(spec(
            "provider-a",
            "model-1",
            ApiFormat::OpenAiResponses,
            100,
        ))
        .build()
        .unwrap_err();
    assert_eq!(err.code, ErrorCode::InvalidConfiguration);

    let err = Engine::builder()
        .provider(provider_a.clone(), Arc::new(NoopProvider))
        .build()
        .unwrap_err();
    assert_eq!(err.code, ErrorCode::InvalidConfiguration);

    let err = Engine::builder()
        .provider(provider_a.clone(), Arc::new(NoopProvider))
        .model(spec(
            "provider-a",
            "model-1",
            ApiFormat::OpenAiResponses,
            100,
        ))
        .model(spec(
            "provider-a",
            "model-1",
            ApiFormat::OpenAiChatCompletions,
            200,
        ))
        .build()
        .unwrap_err();
    assert_eq!(err.code, ErrorCode::InvalidConfiguration);

    let err = Engine::builder()
        .provider(provider_a.clone(), Arc::new(NoopProvider))
        .model(spec(
            "provider-b",
            "model-1",
            ApiFormat::OpenAiResponses,
            100,
        ))
        .build()
        .unwrap_err();
    assert_eq!(err.code, ErrorCode::InvalidConfiguration);

    let err = Engine::builder()
        .provider(provider_a.clone(), Arc::new(NoopProvider))
        .model(spec("provider-a", "model-1", ApiFormat::OpenAiResponses, 0))
        .build()
        .unwrap_err();
    assert_eq!(err.code, ErrorCode::InvalidConfiguration);

    let err = Engine::builder()
        .provider(provider_a.clone(), Arc::new(NoopProvider))
        .model(spec(
            "provider-a",
            "model-1",
            ApiFormat::OpenAiResponses,
            100,
        ))
        .replay_capacity(0)
        .build()
        .unwrap_err();
    assert_eq!(err.code, ErrorCode::InvalidConfiguration);

    let err = Engine::builder()
        .provider(provider_a.clone(), Arc::new(NoopProvider))
        .model(spec(
            "provider-a",
            "model-1",
            ApiFormat::OpenAiResponses,
            100,
        ))
        .subscriber_capacity(0)
        .build()
        .unwrap_err();
    assert_eq!(err.code, ErrorCode::InvalidConfiguration);
    assert_eq!(
        err.details.get("field"),
        Some(&json!("subscriber_capacity"))
    );

    for oversized in [tokio::sync::Semaphore::MAX_PERMITS + 1, usize::MAX] {
        let err = Engine::builder()
            .provider(provider_a.clone(), Arc::new(NoopProvider))
            .model(spec(
                "provider-a",
                "model-1",
                ApiFormat::OpenAiResponses,
                100,
            ))
            .subscriber_capacity(oversized)
            .build()
            .unwrap_err();
        assert_eq!(err.code, ErrorCode::InvalidConfiguration);
        assert_eq!(
            err.details.get("field"),
            Some(&json!("subscriber_capacity"))
        );
    }

    let s1 = spec(
        "provider-b",
        "shared-model",
        ApiFormat::AnthropicMessages,
        512,
    );
    let s2 = spec(
        "provider-a",
        "shared-model",
        ApiFormat::OpenAiResponses,
        256,
    );
    let s3 = spec(
        "provider-a",
        "second-model",
        ApiFormat::OpenAiChatCompletions,
        128,
    );
    let engine = Engine::builder()
        .provider(provider_a, Arc::new(NoopProvider))
        .provider(provider_b, Arc::new(NoopProvider))
        .models([s1.clone(), s2.clone(), s3.clone()])
        .build()
        .unwrap();
    assert_eq!(engine.list_models(), &[s1, s2, s3]);
}

#[test]
fn identifiers_trim_and_reject_blank_values() {
    assert_eq!(ProviderId::new("  prov-1 \t\n").unwrap().as_str(), "prov-1");
    assert_eq!(ProviderId::try_from(" prov-2 ").unwrap().as_str(), "prov-2");
    assert_eq!(ProviderId::from_str(" prov-3 ").unwrap().as_str(), "prov-3");

    let err = ProviderId::new("   ").unwrap_err();
    assert_eq!(err.code, ErrorCode::InvalidInput);
    assert_eq!(err.details.get("field"), Some(&json!("provider_id")));

    assert_eq!(ModelId::new(" mod-1 ").unwrap().as_str(), "mod-1");
    assert_eq!(
        ModelId::try_from(String::from(" mod-2 ")).unwrap().as_str(),
        "mod-2"
    );
    assert_eq!(ModelId::from_str(" mod-3 ").unwrap().as_str(), "mod-3");

    let err = ModelId::new("").unwrap_err();
    assert_eq!(err.code, ErrorCode::InvalidInput);
    assert_eq!(err.details.get("field"), Some(&json!("model_id")));

    let de_provider: ProviderId = serde_json::from_str(r#""  trimmed-prov  ""#).unwrap();
    assert_eq!(de_provider.as_str(), "trimmed-prov");
    assert_eq!(
        serde_json::to_value(&de_provider).unwrap(),
        json!("trimmed-prov")
    );
    assert!(serde_json::from_str::<ProviderId>(r#""   ""#).is_err());

    let de_model: ModelId = serde_json::from_str(r#""  trimmed-mod  ""#).unwrap();
    assert_eq!(de_model.as_str(), "trimmed-mod");
    assert!(serde_json::from_str::<ModelId>(r#""""#).is_err());

    let session_id = SessionId::new();
    let turn_id = TurnId::new();
    assert_eq!(session_id.as_uuid().get_version_num(), 7);
    assert_eq!(turn_id.as_uuid().get_version_num(), 7);
    let session_json = serde_json::to_string(&session_id).unwrap();
    assert_eq!(
        serde_json::from_str::<SessionId>(&session_json).unwrap(),
        session_id
    );
    let turn_json = serde_json::to_string(&turn_id).unwrap();
    assert_eq!(serde_json::from_str::<TurnId>(&turn_json).unwrap(), turn_id);
}

#[test]
fn api_format_and_error_code_wire_representations_match_spec() {
    assert_eq!(
        serde_json::to_value(ApiFormat::OpenAiResponses).unwrap(),
        json!("openai_responses")
    );
    assert_eq!(
        serde_json::to_value(ApiFormat::OpenAiChatCompletions).unwrap(),
        json!("openai_chat_completions")
    );
    assert_eq!(
        serde_json::to_value(ApiFormat::AnthropicMessages).unwrap(),
        json!("anthropic_messages")
    );
    assert_eq!(
        serde_json::from_value::<ApiFormat>(json!("openai_responses")).unwrap(),
        ApiFormat::OpenAiResponses
    );

    let codes = [
        (ErrorCode::InvalidInput, "invalid_input"),
        (ErrorCode::InvalidConfiguration, "invalid_configuration"),
        (ErrorCode::NotFound, "not_found"),
        (ErrorCode::Conflict, "conflict"),
        (ErrorCode::InvalidState, "invalid_state"),
        (ErrorCode::Authentication, "authentication"),
        (ErrorCode::RateLimited, "rate_limited"),
        (ErrorCode::Upstream, "upstream"),
        (ErrorCode::Protocol, "protocol"),
        (ErrorCode::Cancelled, "cancelled"),
        (ErrorCode::Internal, "internal"),
    ];
    for (code, expected) in codes {
        assert_eq!(serde_json::to_value(code).unwrap(), json!(expected));
        assert_eq!(
            serde_json::from_value::<ErrorCode>(json!(expected)).unwrap(),
            code
        );
        assert_eq!(code.to_string(), expected);
    }

    let err = EngineError::conflict("turn already running")
        .with_retryable(false)
        .with_detail("field", "state");
    let err_json = serde_json::to_value(&err).unwrap();
    assert_eq!(
        err_json,
        json!({
            "code": "conflict",
            "retryable": false,
            "message": "turn already running",
            "details": { "field": "state" },
        })
    );
    assert_eq!(
        serde_json::from_value::<EngineError>(err_json).unwrap(),
        err
    );

    let empty_err = EngineError::not_found("missing");
    assert_eq!(empty_err.details, BTreeMap::new());
    assert_eq!(
        serde_json::to_value(&empty_err).unwrap()["details"],
        json!({})
    );
}

#[test]
fn tagged_domain_enums_serialize_and_round_trip() {
    let model = ModelRef::new(
        ProviderId::new("prov-a").unwrap(),
        ModelId::new("mod-a").unwrap(),
    );
    let session_id = SessionId::new();
    let turn_id = TurnId::new();

    let delta_env = EventEnvelope {
        seq: 2,
        timestamp_ms: 1_796_870_400_000,
        session_id,
        event: SessionEvent::TextDelta {
            turn_id,
            delta: "Hello".to_owned(),
        },
    };
    let delta_json = serde_json::to_value(&delta_env).unwrap();
    assert_eq!(
        delta_json,
        json!({
            "seq": 2,
            "timestamp_ms": 1_796_870_400_000_i64,
            "session_id": session_id.to_string(),
            "event": {
                "type": "text_delta",
                "turn_id": turn_id.to_string(),
                "delta": "Hello",
            }
        })
    );
    assert_eq!(
        serde_json::from_value::<EventEnvelope>(delta_json).unwrap(),
        delta_env
    );

    let reasoning_without_state = AssistantPart::Reasoning {
        text: "thinking".to_owned(),
        provider_state: None,
    };
    let reasoning_json = serde_json::to_value(&reasoning_without_state).unwrap();
    assert_eq!(
        reasoning_json,
        json!({ "type": "reasoning", "text": "thinking" })
    );
    assert!(reasoning_json.get("provider_state").is_none());

    let opaque = AssistantPart::Opaque {
        provider_state: ProviderState {
            api_format: ApiFormat::OpenAiResponses,
            data: json!({ "encrypted": "abc" }),
        },
    };
    assert_eq!(
        serde_json::from_value::<AssistantPart>(serde_json::to_value(&opaque).unwrap()).unwrap(),
        opaque
    );

    let user_msg = Message::User(UserMessage {
        parts: vec![ContentPart::text("  keep spaces  ")],
        created_at_ms: 100,
    });
    let user_json = serde_json::to_value(&user_msg).unwrap();
    assert_eq!(user_json["type"], json!("user"));
    assert_eq!(
        serde_json::from_value::<Message>(user_json).unwrap(),
        user_msg
    );

    let assistant_msg = Message::Assistant(AssistantMessage {
        turn_id,
        model: model.clone(),
        api_format: ApiFormat::AnthropicMessages,
        parts: vec![
            AssistantPart::Text {
                text: "done".to_owned(),
            },
            reasoning_without_state,
            opaque,
        ],
        status: TurnStatus::Incomplete,
        usage: Some(Usage {
            input_tokens: 100,
            output_tokens: 50,
            cached_input_tokens: 20,
            cache_write_tokens: 10,
            reasoning_tokens: 15,
        }),
        created_at_ms: 200,
    });
    let assistant_json = serde_json::to_value(&assistant_msg).unwrap();
    assert_eq!(assistant_json["type"], json!("assistant"));
    assert_eq!(assistant_json["status"], json!("incomplete"));
    assert_eq!(
        serde_json::from_value::<Message>(assistant_json).unwrap(),
        assistant_msg
    );

    assert_eq!(
        serde_json::to_value(SessionState::Idle).unwrap(),
        json!({ "type": "idle" })
    );
    assert_eq!(
        serde_json::to_value(SessionState::Running { turn_id }).unwrap(),
        json!({ "type": "running", "turn_id": turn_id.to_string() })
    );
    assert_eq!(
        serde_json::to_value(SessionState::Closed).unwrap(),
        json!({ "type": "closed" })
    );

    assert_eq!(
        serde_json::to_value(SubscriptionClosedReason::Lagged).unwrap(),
        json!("lagged")
    );
    assert_eq!(
        serde_json::to_value(SubscriptionClosedReason::SessionClosed).unwrap(),
        json!("session_closed")
    );
    assert_eq!(
        serde_json::to_value(CompletionStatus::Completed).unwrap(),
        json!("completed")
    );
    assert_eq!(
        serde_json::to_value(CompletionStatus::Incomplete).unwrap(),
        json!("incomplete")
    );

    let active = ActiveTurnSnapshot {
        turn_id,
        model,
        text: "partial".to_owned(),
        reasoning: "step".to_owned(),
    };
    let active_json: Value = serde_json::to_value(&active).unwrap();
    assert_eq!(
        serde_json::from_value::<ActiveTurnSnapshot>(active_json).unwrap(),
        active
    );
}

#[test]
fn usage_invariants() {
    let valid = Usage {
        input_tokens: 100,
        output_tokens: 40,
        cached_input_tokens: 60,
        cache_write_tokens: 40,
        reasoning_tokens: 40,
    };
    assert!(valid.is_valid());

    let bad_input = Usage {
        input_tokens: 99,
        output_tokens: 40,
        cached_input_tokens: 60,
        cache_write_tokens: 40,
        reasoning_tokens: 10,
    };
    assert!(!bad_input.is_valid());

    let overflow_cache = Usage {
        input_tokens: u64::MAX,
        output_tokens: 10,
        cached_input_tokens: u64::MAX,
        cache_write_tokens: 1,
        reasoning_tokens: 0,
    };
    assert!(!overflow_cache.is_valid());

    let bad_output = Usage {
        input_tokens: 10,
        output_tokens: 5,
        cached_input_tokens: 0,
        cache_write_tokens: 0,
        reasoning_tokens: 6,
    };
    assert!(!bad_output.is_valid());

    let mut total = Usage::default();
    total.accumulate(valid);
    total.accumulate(Usage {
        input_tokens: u64::MAX,
        output_tokens: 10,
        cached_input_tokens: 5,
        cache_write_tokens: 1,
        reasoning_tokens: 2,
    });
    assert_eq!(total.input_tokens, u64::MAX);
    assert_eq!(total.output_tokens, 50);
    assert_eq!(total.cached_input_tokens, 65);
    assert_eq!(total.cache_write_tokens, 41);
    assert_eq!(total.reasoning_tokens, 42);
    assert!(total.is_valid());

    let mut saturated_full = Usage {
        input_tokens: u64::MAX,
        output_tokens: 0,
        cached_input_tokens: u64::MAX,
        cache_write_tokens: 0,
        reasoning_tokens: 0,
    };
    saturated_full.accumulate(Usage {
        input_tokens: 1,
        output_tokens: 0,
        cached_input_tokens: 0,
        cache_write_tokens: 1,
        reasoning_tokens: 0,
    });
    assert!(saturated_full.is_valid());
    assert_eq!(saturated_full.input_tokens, u64::MAX);
    assert_eq!(saturated_full.cached_input_tokens, u64::MAX);
    assert_eq!(saturated_full.cache_write_tokens, 0);

    let mut saturated_partial = Usage {
        input_tokens: u64::MAX - 10,
        output_tokens: 0,
        cached_input_tokens: u64::MAX - 10,
        cache_write_tokens: 0,
        reasoning_tokens: 0,
    };
    saturated_partial.accumulate(Usage {
        input_tokens: 20,
        output_tokens: 0,
        cached_input_tokens: 0,
        cache_write_tokens: 20,
        reasoning_tokens: 0,
    });
    assert!(saturated_partial.is_valid());
    assert_eq!(saturated_partial.input_tokens, u64::MAX);
    assert_eq!(saturated_partial.cached_input_tokens, u64::MAX - 10);
    assert_eq!(saturated_partial.cache_write_tokens, 10);

    let mut saturated_output = Usage {
        input_tokens: 0,
        output_tokens: u64::MAX - 5,
        cached_input_tokens: 0,
        cache_write_tokens: 0,
        reasoning_tokens: u64::MAX - 5,
    };
    saturated_output.accumulate(Usage {
        input_tokens: 0,
        output_tokens: 10,
        cached_input_tokens: 0,
        cache_write_tokens: 0,
        reasoning_tokens: 10,
    });
    assert!(saturated_output.is_valid());
    assert_eq!(saturated_output.output_tokens, u64::MAX);
    assert_eq!(saturated_output.reasoning_tokens, u64::MAX);

    let mut clamped_reasoning = Usage {
        input_tokens: 0,
        output_tokens: 10,
        cached_input_tokens: 0,
        cache_write_tokens: 0,
        reasoning_tokens: 10,
    };
    clamped_reasoning.accumulate(Usage {
        input_tokens: 0,
        output_tokens: 5,
        cached_input_tokens: 0,
        cache_write_tokens: 0,
        reasoning_tokens: 20,
    });
    assert!(clamped_reasoning.is_valid());
    assert_eq!(clamped_reasoning.output_tokens, 15);
    assert_eq!(clamped_reasoning.reasoning_tokens, 15);
}
