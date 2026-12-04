use std::path::PathBuf;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::content::ContentPart;
use crate::id::{CallId, CompactionId, ExecutionId, SessionId, TurnId};
use crate::model::{ApiFormat, ModelSelection, Usage};

pub const RECORD_FORMAT_VERSION: u32 = 1;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionHeader {
    pub id: SessionId,
    pub cwd: PathBuf,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_session_id: Option<SessionId>,
    pub created_at_ms: u64,
    pub version: u32,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum SelectionPatch {
    #[default]
    Unchanged,
    Set {
        selection: ModelSelection,
    },
    Clear,
}

impl SelectionPatch {
    pub fn is_unchanged(&self) -> bool {
        matches!(self, Self::Unchanged)
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SessionConfigChange {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_prompt: Option<String>,
    #[serde(default, skip_serializing_if = "SelectionPatch::is_unchanged")]
    pub selection: SelectionPatch,
    #[serde(default)]
    pub read_only: bool,
    pub created_at_ms: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SelectionChange {
    pub selection: ModelSelection,
    pub created_at_ms: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstructionDiscovery {
    pub directories: Vec<PathBuf>,
    pub created_at_ms: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct UserMessage {
    pub turn_id: TurnId,
    pub parts: Vec<ContentPart>,
    pub created_at_ms: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResponseStatus {
    Completed,
    Interrupted,
    Incomplete,
    Failed,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ProviderState {
    pub format: ApiFormat,
    pub data: Value,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: CallId,
    pub name: String,
    pub arguments: Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider_state: Option<ProviderState>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolStatus {
    Succeeded,
    Failed,
    Denied,
    Interrupted,
    TimedOut,
    RunningBackground,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ToolResult {
    pub call_id: CallId,
    pub tool_name: String,
    pub status: ToolStatus,
    pub content: Vec<ContentPart>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metadata: Option<Value>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AssistantPart {
    Text {
        text: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        provider_state: Option<ProviderState>,
    },
    Reasoning {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        summary: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        provider_state: Option<ProviderState>,
    },
    ToolCall(ToolCall),
    Opaque {
        provider_state: ProviderState,
    },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AssistantResponse {
    pub turn_id: TurnId,
    pub attempt: u32,
    pub selection: ModelSelection,
    pub api_format: ApiFormat,
    pub parts: Vec<AssistantPart>,
    pub status: ResponseStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effective_service_tier: Option<String>,
    pub created_at_ms: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ToolExecution {
    pub turn_id: TurnId,
    pub call: ToolCall,
    pub result: ToolResult,
    pub created_at_ms: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ProcessNotification {
    pub turn_id: TurnId,
    pub execution_id: ExecutionId,
    pub call: ToolCall,
    pub result: ToolResult,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub unmanaged: bool,
    pub created_at_ms: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShellExecution {
    pub execution_id: ExecutionId,
    pub command: String,
    pub cwd: PathBuf,
    pub include_in_context: bool,
    pub status: ToolStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exit_code: Option<i32>,
    pub output_preview: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub full_log_path: Option<PathBuf>,
    pub duration_ms: u64,
    pub created_at_ms: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ApprovalAudit {
    pub turn_id: TurnId,
    pub call_id: CallId,
    pub tool_name: String,
    pub policy_name: String,
    pub approved: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    pub evidence: Map<String, Value>,
    pub created_at_ms: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompactionBoundary {
    pub covered_record_count: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fingerprint: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompactionRecord {
    pub id: CompactionId,
    pub summary: String,
    pub boundary: CompactionBoundary,
    pub wait_duration_ms: u64,
    pub completed_in_background: bool,
    pub created_at_ms: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UsageArchive {
    pub usage: Usage,
    pub compaction_usage: Usage,
    pub cost_usd: f64,
    pub cost_partly_unknown: bool,
    pub created_at_ms: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RewindRecord {
    pub generation: u64,
    pub created_at_ms: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", content = "data", rename_all = "snake_case")]
pub enum Record {
    Session(SessionHeader),
    Config(SessionConfigChange),
    Selection(SelectionChange),
    Instructions(InstructionDiscovery),
    User(UserMessage),
    Assistant(AssistantResponse),
    Tool(ToolExecution),
    Process(ProcessNotification),
    Shell(ShellExecution),
    Approval(ApprovalAudit),
    CompactionAttempt(AssistantResponse),
    Compaction(CompactionRecord),
    UsageArchive(UsageArchive),
    Rewind(RewindRecord),
    Extension {
        kind: String,
        payload: Value,
        created_at_ms: u64,
    },
}

impl Record {
    pub fn created_at_ms(&self) -> u64 {
        match self {
            Self::Session(record) => record.created_at_ms,
            Self::Config(record) => record.created_at_ms,
            Self::Selection(record) => record.created_at_ms,
            Self::Instructions(record) => record.created_at_ms,
            Self::User(record) => record.created_at_ms,
            Self::Assistant(record) => record.created_at_ms,
            Self::Tool(record) => record.created_at_ms,
            Self::Process(record) => record.created_at_ms,
            Self::Shell(record) => record.created_at_ms,
            Self::Approval(record) => record.created_at_ms,
            Self::CompactionAttempt(record) => record.created_at_ms,
            Self::Compaction(record) => record.created_at_ms,
            Self::UsageArchive(record) => record.created_at_ms,
            Self::Rewind(record) => record.created_at_ms,
            Self::Extension { created_at_ms, .. } => *created_at_ms,
        }
    }

    pub fn is_model_visible(&self) -> bool {
        match self {
            Self::User(_)
            | Self::Tool(_)
            | Self::Process(_)
            | Self::Compaction(_)
            | Self::Rewind(_) => true,
            Self::Assistant(response) => {
                matches!(
                    response.status,
                    ResponseStatus::Completed | ResponseStatus::Incomplete
                )
            }
            Self::Shell(shell) => shell.include_in_context,
            Self::Session(_)
            | Self::Config(_)
            | Self::Selection(_)
            | Self::Instructions(_)
            | Self::Approval(_)
            | Self::CompactionAttempt(_)
            | Self::UsageArchive(_)
            | Self::Extension { .. } => false,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SessionMetadata {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    pub updated_at_ms: u64,
    pub message_count: usize,
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    pub extra: Map<String, Value>,
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::id::{ConnectionId, ModelId};
    use crate::model::RequestOptions;

    fn sample_selection() -> ModelSelection {
        ModelSelection {
            connection_id: ConnectionId::parse("conn-a").unwrap(),
            model_id: ModelId::parse("model-a").unwrap(),
            options: RequestOptions::default(),
        }
    }

    #[test]
    fn opaque_provider_state_with_empty_visible_text_survives_round_trip() {
        let state = ProviderState {
            format: ApiFormat::GeminiInteractions,
            data: json!({"thought_signature": "opaque-sig-bytes", "step": 3}),
        };
        let record = Record::Assistant(AssistantResponse {
            turn_id: TurnId::new(),
            attempt: 1,
            selection: sample_selection(),
            api_format: ApiFormat::GeminiInteractions,
            parts: vec![
                AssistantPart::Reasoning {
                    summary: None,
                    provider_state: Some(state.clone()),
                },
                AssistantPart::Opaque {
                    provider_state: state.clone(),
                },
            ],
            status: ResponseStatus::Completed,
            reason: None,
            usage: None,
            effective_service_tier: None,
            created_at_ms: 1000,
        });

        let encoded = serde_json::to_string(&record).unwrap();
        let decoded: Record = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, record);
    }

    #[test]
    fn model_visibility_excludes_no_context_shells_failed_attempts_and_audits() {
        let context_shell = Record::Shell(ShellExecution {
            execution_id: ExecutionId::parse("exec-1").unwrap(),
            command: "echo hi".into(),
            cwd: PathBuf::from("/workspace"),
            include_in_context: true,
            status: ToolStatus::Succeeded,
            exit_code: Some(0),
            output_preview: "hi\n".into(),
            full_log_path: None,
            duration_ms: 5,
            created_at_ms: 10,
        });
        let hidden_shell = Record::Shell(ShellExecution {
            include_in_context: false,
            ..match context_shell.clone() {
                Record::Shell(shell) => shell,
                _ => unreachable!(),
            }
        });
        let failed_response = Record::Assistant(AssistantResponse {
            turn_id: TurnId::new(),
            attempt: 1,
            selection: sample_selection(),
            api_format: ApiFormat::Responses,
            parts: vec![],
            status: ResponseStatus::Failed,
            reason: Some("network error".into()),
            usage: None,
            effective_service_tier: None,
            created_at_ms: 20,
        });
        let completed_response = Record::Assistant(AssistantResponse {
            status: ResponseStatus::Completed,
            ..match failed_response.clone() {
                Record::Assistant(response) => response,
                _ => unreachable!(),
            }
        });
        let audit = Record::Approval(ApprovalAudit {
            turn_id: TurnId::new(),
            call_id: CallId::parse("call-1").unwrap(),
            tool_name: "Bash".into(),
            policy_name: "manual".into(),
            approved: true,
            reason: None,
            evidence: Map::new(),
            created_at_ms: 30,
        });

        assert!(context_shell.is_model_visible());
        assert!(!hidden_shell.is_model_visible());
        assert!(completed_response.is_model_visible());
        assert!(!failed_response.is_model_visible());
        assert!(!audit.is_model_visible());

        let config = Record::Config(SessionConfigChange {
            system_prompt: Some("plan mode only".into()),
            selection: SelectionPatch::Set {
                selection: sample_selection(),
            },
            read_only: true,
            created_at_ms: 40,
        });
        assert!(!config.is_model_visible());
        assert_eq!(config.created_at_ms(), 40);
        let encoded = serde_json::to_string(&config).unwrap();
        let decoded: Record = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, config);

        let unchanged = Record::Config(SessionConfigChange {
            system_prompt: None,
            selection: SelectionPatch::Unchanged,
            read_only: true,
            created_at_ms: 41,
        });
        let unchanged_json: Value = serde_json::to_value(&unchanged).unwrap();
        assert!(unchanged_json["data"].get("selection").is_none());
        let decoded_unchanged: Record = serde_json::from_value(unchanged_json).unwrap();
        assert_eq!(decoded_unchanged, unchanged);

        let cleared = Record::Config(SessionConfigChange {
            system_prompt: None,
            selection: SelectionPatch::Clear,
            read_only: false,
            created_at_ms: 42,
        });
        let cleared_json = serde_json::to_string(&cleared).unwrap();
        let decoded_cleared: Record = serde_json::from_str(&cleared_json).unwrap();
        assert_eq!(decoded_cleared, cleared);
    }
}
