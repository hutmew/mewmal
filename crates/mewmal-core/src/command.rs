use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::content::ContentPart;
use crate::error::{EngineError, ErrorCode, Result};
use crate::id::{ExecutionId, InteractionId, ProviderId, SessionId, TurnId};
use crate::interaction::InteractionResponse;
use crate::model::ModelSelection;
use crate::ports::auth::OAuthMethod;

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SessionConfig {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_prompt: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selection: Option<ModelSelection>,
    #[serde(default)]
    pub read_only: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CreateSessionRequest {
    pub cwd: PathBuf,
    #[serde(default)]
    pub config: SessionConfig,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurnInput {
    pub parts: Vec<ContentPart>,
}

impl TurnInput {
    pub fn text(text: impl Into<String>) -> Self {
        Self {
            parts: vec![ContentPart::Text { text: text.into() }],
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self.parts.is_empty() {
            return Err(EngineError::new(
                ErrorCode::InvalidInput,
                "turn input must contain at least one content part",
            ));
        }
        let has_meaningful_content = self.parts.iter().any(|part| match part {
            ContentPart::Text { text } => !text.trim().is_empty(),
            ContentPart::Image { .. } | ContentPart::File(_) => true,
        });
        if !has_meaningful_content {
            return Err(EngineError::new(
                ErrorCode::InvalidInput,
                "turn input must not contain only blank text",
            ));
        }
        for part in &self.parts {
            match part {
                ContentPart::Text { .. } => {}
                ContentPart::Image {
                    image: crate::content::ImageAvailability::Available(data),
                    ..
                } => data.validate()?,
                ContentPart::Image {
                    image: crate::content::ImageAvailability::Unavailable { .. },
                    ..
                } => {
                    return Err(EngineError::new(
                        ErrorCode::InvalidInput,
                        "new turn input must not submit unavailable images",
                    ));
                }
                ContentPart::File(file) => file.validate()?,
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "target", rename_all = "snake_case")]
pub enum RewindTarget {
    BeforeTurn { turn_id: TurnId },
    RecordCount { count: usize },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShellCommandRequest {
    pub command: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cwd: Option<PathBuf>,
    pub include_in_context: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_ms: Option<u64>,
}

impl ShellCommandRequest {
    pub fn validate(&self) -> Result<()> {
        if self.command.trim().is_empty() {
            return Err(EngineError::new(
                ErrorCode::InvalidInput,
                "shell command must not be blank",
            ));
        }
        if matches!(self.timeout_ms, Some(0)) {
            return Err(EngineError::new(
                ErrorCode::InvalidInput,
                "shell command timeout_ms must be positive",
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "command", rename_all = "snake_case")]
pub enum EngineCommand {
    CreateSession(CreateSessionRequest),
    ResumeSession {
        session_id: SessionId,
    },
    ForkSession {
        source_session_id: SessionId,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cwd: Option<PathBuf>,
        #[serde(default)]
        config: SessionConfig,
    },
    CloseSession {
        session_id: SessionId,
    },
    SubmitTurn {
        session_id: SessionId,
        input: TurnInput,
    },
    Steer {
        session_id: SessionId,
        input: TurnInput,
    },
    Interrupt {
        session_id: SessionId,
    },
    ReplyInteraction {
        session_id: SessionId,
        interaction_id: InteractionId,
        response: InteractionResponse,
    },
    Rewind {
        session_id: SessionId,
        target: RewindTarget,
    },
    Compact {
        session_id: SessionId,
    },
    Configure {
        session_id: SessionId,
        config: SessionConfig,
    },
    ExecShell {
        session_id: SessionId,
        request: ShellCommandRequest,
    },
    StopProcess {
        session_id: SessionId,
        execution_id: ExecutionId,
    },
    StartAuthFlow {
        provider_id: ProviderId,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        method: Option<OAuthMethod>,
    },
    CancelAuthFlow {
        provider_id: ProviderId,
    },
    Logout {
        provider_id: ProviderId,
    },
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::content::ImageAvailability;

    #[test]
    fn turn_input_rejects_empty_blank_and_unavailable_image_submissions() {
        assert_eq!(
            TurnInput { parts: vec![] }.validate().unwrap_err().code,
            ErrorCode::InvalidInput
        );
        assert_eq!(
            TurnInput::text("   \n\t ").validate().unwrap_err().code,
            ErrorCode::InvalidInput
        );
        let unavailable = TurnInput {
            parts: vec![ContentPart::Image {
                label_range: None,
                image: ImageAvailability::Unavailable {
                    reason: "corrupted".into(),
                },
            }],
        };
        assert_eq!(
            unavailable.validate().unwrap_err().code,
            ErrorCode::InvalidInput
        );
        assert!(TurnInput::text("hello").validate().is_ok());
    }

    #[test]
    fn shell_command_request_rejects_blank_command_and_zero_timeout() {
        let blank = ShellCommandRequest {
            command: "   ".into(),
            cwd: None,
            include_in_context: true,
            timeout_ms: None,
        };
        assert_eq!(blank.validate().unwrap_err().code, ErrorCode::InvalidInput);

        let zero_timeout = ShellCommandRequest {
            command: "echo ok".into(),
            cwd: None,
            include_in_context: false,
            timeout_ms: Some(0),
        };
        assert_eq!(
            zero_timeout.validate().unwrap_err().code,
            ErrorCode::InvalidInput
        );
    }

    #[test]
    fn start_auth_flow_preserves_optional_method_and_defaults_when_omitted() {
        let explicit = EngineCommand::StartAuthFlow {
            provider_id: ProviderId::parse("synthetic-oauth").unwrap(),
            method: Some(OAuthMethod::DeviceCode),
        };
        let encoded = serde_json::to_string(&explicit).unwrap();
        let decoded: EngineCommand = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, explicit);

        let without_method: EngineCommand = serde_json::from_str(
            r#"{"command":"start_auth_flow","provider_id":"synthetic-oauth"}"#,
        )
        .unwrap();
        assert_eq!(
            without_method,
            EngineCommand::StartAuthFlow {
                provider_id: ProviderId::parse("synthetic-oauth").unwrap(),
                method: None,
            }
        );

        let logout = EngineCommand::Logout {
            provider_id: ProviderId::parse("synthetic-oauth").unwrap(),
        };
        let encoded_logout = serde_json::to_string(&logout).unwrap();
        assert_eq!(
            serde_json::from_str::<EngineCommand>(&encoded_logout).unwrap(),
            logout
        );
    }
}
