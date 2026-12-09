use std::path::PathBuf;
use std::pin::Pin;

use futures_core::Stream;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::EngineError;
use crate::id::{CallId, ConnectionId, ExecutionId, InteractionId, ProviderId, SessionId, TurnId};
use crate::interaction::{InteractionRequest, InteractionResponse};
use crate::model::{ModelSelection, Usage};
use crate::record::{
    AssistantResponse, CompactionRecord, Record, ResponseStatus, SessionHeader, SessionMetadata,
    ShellExecution, ToolCall, ToolExecution,
};

pub type BoxEventStream = Pin<Box<dyn Stream<Item = EventEnvelope> + Send>>;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GenerationPhase {
    Waiting,
    Reasoning,
    Responding,
    PreparingTools,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TurnFinishReason {
    Completed,
    Interrupted,
    Failed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProcessOrigin {
    Agent,
    User,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProcessStatus {
    Running,
    Succeeded,
    Failed,
    Stopped,
    TimedOut,
    Unknown,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProcessSnapshot {
    pub execution_id: ExecutionId,
    pub origin: ProcessOrigin,
    pub command: String,
    pub cwd: PathBuf,
    pub status: ProcessStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exit_code: Option<i32>,
    pub started_at_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finished_at_ms: Option<u64>,
    pub output_preview: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub full_log_path: Option<PathBuf>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuthFlowStart {
    pub provider_id: ProviderId,
    pub auth_url: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub user_code: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "stage", rename_all = "snake_case")]
pub enum AuthFlowEvent {
    Started {
        provider_id: ProviderId,
    },
    Completed {
        provider_id: ProviderId,
        connection_id: ConnectionId,
    },
    Failed {
        provider_id: ProviderId,
        error: EngineError,
    },
    Cancelled {
        provider_id: ProviderId,
    },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum EngineEvent {
    TurnStarted {
        turn_id: TurnId,
    },
    TurnFinished {
        turn_id: TurnId,
        reason: TurnFinishReason,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        error: Option<EngineError>,
    },
    AttemptStarted {
        turn_id: TurnId,
        attempt: u32,
    },
    PhaseChanged {
        turn_id: TurnId,
        attempt: u32,
        phase: GenerationPhase,
    },
    TextDelta {
        turn_id: TurnId,
        attempt: u32,
        delta: String,
    },
    ReasoningSummaryDelta {
        turn_id: TurnId,
        attempt: u32,
        delta: String,
    },
    ToolCallStarted {
        turn_id: TurnId,
        attempt: u32,
        call: ToolCall,
    },
    ToolArgumentsDelta {
        turn_id: TurnId,
        attempt: u32,
        call_id: CallId,
        delta: String,
    },
    AttemptFinished {
        response: Box<AssistantResponse>,
    },
    Retrying {
        turn_id: TurnId,
        attempt: u32,
        max_retries: u32,
        retry_after_ms: u64,
        error: EngineError,
    },
    ToolPrepared {
        turn_id: TurnId,
        call: ToolCall,
    },
    ToolOutput {
        turn_id: TurnId,
        call_id: CallId,
        output: String,
    },
    ToolFinished {
        execution: Box<ToolExecution>,
    },
    InteractionRequested {
        request: InteractionRequest,
    },
    InteractionResolved {
        id: InteractionId,
        response: InteractionResponse,
    },
    InteractionCancelled {
        id: InteractionId,
    },
    SteerQueued {
        turn_id: TurnId,
        queued_count: usize,
    },
    SteerApplied {
        turn_id: TurnId,
    },
    CompactionStarted {
        automatic: bool,
    },
    CompactionCompleted {
        record: CompactionRecord,
    },
    CompactionFailed {
        automatic: bool,
        error: EngineError,
    },
    Rewound {
        generation: u64,
        record_count: usize,
    },
    ProcessUpdated {
        snapshot: ProcessSnapshot,
    },
    ShellOutput {
        execution_id: ExecutionId,
        output: String,
    },
    ShellFinished {
        execution: ShellExecution,
    },
    ChildSessionSpawned {
        parent_session_id: SessionId,
        child_session_id: SessionId,
        name: String,
    },
    RecordAppended {
        record: Box<Record>,
    },
    MetadataUpdated {
        metadata: SessionMetadata,
    },
    SelectionChanged {
        selection: ModelSelection,
    },
    AuthFlow(AuthFlowEvent),
    Warning {
        error: EngineError,
    },
    Extension {
        kind: String,
        payload: Value,
    },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EventEnvelope {
    pub seq: u64,
    pub timestamp_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<SessionId>,
    pub event: EngineEvent,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SessionSnapshot {
    pub header: SessionHeader,
    pub metadata: SessionMetadata,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selection: Option<ModelSelection>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_prompt: Option<String>,
    #[serde(default)]
    pub read_only: bool,
    pub seq: u64,
    pub generation: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_turn: Option<TurnId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_response_status: Option<ResponseStatus>,
    pub pending_interactions: Vec<InteractionRequest>,
    pub active_processes: Vec<ProcessSnapshot>,
    pub total_usage: Usage,
    pub estimated_context_tokens: u64,
    pub records: Vec<Record>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn event_envelopes_preserve_seq_and_nested_tagged_variants() {
        let envelopes = [
            EventEnvelope {
                seq: 1,
                timestamp_ms: 100,
                session_id: Some(SessionId::new()),
                event: EngineEvent::TextDelta {
                    turn_id: TurnId::new(),
                    attempt: 1,
                    delta: "hello".into(),
                },
            },
            EventEnvelope {
                seq: 2,
                timestamp_ms: 101,
                session_id: None,
                event: EngineEvent::AuthFlow(AuthFlowEvent::Started {
                    provider_id: ProviderId::parse("synthetic-oauth").unwrap(),
                }),
            },
            EventEnvelope {
                seq: 3,
                timestamp_ms: 102,
                session_id: Some(SessionId::new()),
                event: EngineEvent::InteractionCancelled {
                    id: InteractionId::new(),
                },
            },
            EventEnvelope {
                seq: 4,
                timestamp_ms: 103,
                session_id: Some(SessionId::new()),
                event: EngineEvent::TurnFinished {
                    turn_id: TurnId::new(),
                    reason: TurnFinishReason::Completed,
                    error: None,
                },
            },
        ];

        for envelope in envelopes {
            let encoded = serde_json::to_string(&envelope).unwrap();
            let decoded: EventEnvelope = serde_json::from_str(&encoded).unwrap();
            assert_eq!(decoded, envelope);
        }
    }

    #[test]
    fn session_snapshot_round_trips_config_fields_and_defaults_when_omitted() {
        let snapshot = SessionSnapshot {
            header: SessionHeader {
                id: SessionId::new(),
                cwd: PathBuf::from("/workspace"),
                parent_session_id: None,
                created_at_ms: 10,
                version: crate::record::RECORD_FORMAT_VERSION,
            },
            metadata: SessionMetadata::default(),
            selection: None,
            system_prompt: Some("plan mode".into()),
            read_only: true,
            seq: 3,
            generation: 1,
            active_turn: None,
            last_response_status: None,
            pending_interactions: Vec::new(),
            active_processes: Vec::new(),
            total_usage: Usage::default(),
            estimated_context_tokens: 0,
            records: Vec::new(),
        };

        let encoded = serde_json::to_string(&snapshot).unwrap();
        let decoded: SessionSnapshot = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, snapshot);

        let mut value = serde_json::to_value(&snapshot).unwrap();
        let obj = value.as_object_mut().unwrap();
        obj.remove("system_prompt");
        obj.remove("read_only");
        let legacy: SessionSnapshot = serde_json::from_value(value).unwrap();
        assert_eq!(legacy.system_prompt, None);
        assert!(!legacy.read_only);
    }

    #[test]
    fn auth_flow_start_round_trips_with_and_without_user_code() {
        let with_code = AuthFlowStart {
            provider_id: ProviderId::parse("synthetic-oauth").unwrap(),
            auth_url: "https://auth.example.test/authorize".into(),
            user_code: Some("ABCD-1234".into()),
        };
        let encoded = serde_json::to_value(&with_code).unwrap();
        assert_eq!(encoded["user_code"], "ABCD-1234");
        let decoded: AuthFlowStart = serde_json::from_value(encoded).unwrap();
        assert_eq!(decoded, with_code);

        let without_code = AuthFlowStart {
            provider_id: ProviderId::parse("synthetic-oauth").unwrap(),
            auth_url: "https://auth.example.test/authorize".into(),
            user_code: None,
        };
        let encoded = serde_json::to_value(&without_code).unwrap();
        assert!(encoded.get("user_code").is_none());
        let decoded: AuthFlowStart = serde_json::from_value(encoded).unwrap();
        assert_eq!(decoded, without_code);
    }
}
