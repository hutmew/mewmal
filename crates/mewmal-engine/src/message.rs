use serde::{Deserialize, Serialize};

use crate::error::EngineError;
use crate::id::{ModelRef, TurnId};
use crate::model::{ApiFormat, Usage};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentPart {
    Text { text: String },
}

impl ContentPart {
    pub fn text(text: impl Into<String>) -> Self {
        Self::Text { text: text.into() }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProviderState {
    pub api_format: ApiFormat,
    pub data: serde_json::Value,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AssistantPart {
    Text {
        text: String,
    },
    Reasoning {
        text: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        provider_state: Option<ProviderState>,
    },
    Opaque {
        provider_state: ProviderState,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TurnStatus {
    Completed,
    Incomplete,
    Cancelled,
    Failed,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct UserMessage {
    pub parts: Vec<ContentPart>,
    pub created_at_ms: i64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AssistantMessage {
    pub turn_id: TurnId,
    pub model: ModelRef,
    pub api_format: ApiFormat,
    pub parts: Vec<AssistantPart>,
    pub status: TurnStatus,
    pub usage: Option<Usage>,
    pub created_at_ms: i64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Message {
    User(UserMessage),
    Assistant(AssistantMessage),
}

pub(crate) fn validate_user_parts(parts: &[ContentPart]) -> Result<(), EngineError> {
    let has_non_empty_text = parts.iter().any(|part| match part {
        ContentPart::Text { text } => !text.trim().is_empty(),
    });
    if !has_non_empty_text {
        return Err(EngineError::invalid_input(
            "user message must contain at least one non-empty text part",
        )
        .with_detail("field", "parts"));
    }
    Ok(())
}

pub(crate) fn project_messages_for_request(
    messages: &[Message],
    target_model: &ModelRef,
    target_api_format: ApiFormat,
) -> Vec<Message> {
    let mut projected = Vec::with_capacity(messages.len());

    for message in messages {
        match message {
            Message::User(user) => projected.push(Message::User(user.clone())),
            Message::Assistant(assistant) => {
                let same_target =
                    assistant.model == *target_model && assistant.api_format == target_api_format;
                let mut parts = Vec::with_capacity(assistant.parts.len());

                for part in &assistant.parts {
                    match part {
                        AssistantPart::Text { text } => {
                            parts.push(AssistantPart::Text { text: text.clone() });
                        }
                        AssistantPart::Reasoning {
                            text,
                            provider_state,
                        } => {
                            let scoped_state = if same_target {
                                provider_state
                                    .as_ref()
                                    .filter(|ps| ps.api_format == target_api_format)
                                    .cloned()
                            } else {
                                None
                            };
                            if !text.is_empty() || scoped_state.is_some() {
                                parts.push(AssistantPart::Reasoning {
                                    text: text.clone(),
                                    provider_state: scoped_state,
                                });
                            }
                        }
                        AssistantPart::Opaque { provider_state } => {
                            if same_target && provider_state.api_format == target_api_format {
                                parts.push(AssistantPart::Opaque {
                                    provider_state: provider_state.clone(),
                                });
                            }
                        }
                    }
                }

                if !parts.is_empty() {
                    let mut next = assistant.clone();
                    next.parts = parts;
                    projected.push(Message::Assistant(next));
                }
            }
        }
    }

    projected
}
