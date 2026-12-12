use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use tokio_util::sync::CancellationToken;

use crate::error::EngineError;
use crate::id::{ModelId, ProviderId};
use crate::message::{AssistantPart, Message};
use crate::model::{ApiFormat, Usage};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CompletionStatus {
    Completed,
    Incomplete,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompletionRequest {
    pub provider_id: ProviderId,
    pub api_format: ApiFormat,
    pub model_id: ModelId,
    pub max_output_tokens: u32,
    pub system_prompt: Option<String>,
    pub messages: Vec<Message>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompletionOutput {
    pub status: CompletionStatus,
    pub parts: Vec<AssistantPart>,
    pub usage: Option<Usage>,
}

pub trait CompletionSink: Send + Sync {
    fn emit_text_delta(&self, delta: String);
    fn emit_reasoning_delta(&self, delta: String);
}

#[async_trait]
pub trait LlmProvider: Send + Sync {
    async fn complete(
        &self,
        request: CompletionRequest,
        sink: &dyn CompletionSink,
        cancel: CancellationToken,
    ) -> Result<CompletionOutput, EngineError>;
}
