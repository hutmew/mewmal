use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use tokio_util::sync::CancellationToken;

use crate::content::ContentPart;
use crate::error::Result;
use crate::event::GenerationPhase;
use crate::id::{CallId, ModelId};
use crate::model::{ApiFormat, ReasoningMethod, RequestOptions, Usage};
use crate::ports::tool::ToolDefinition;
use crate::record::{AssistantPart, ResponseStatus, ToolCall, ToolResult};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    User,
    Assistant,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum InputPart {
    Content(ContentPart),
    Assistant(AssistantPart),
    ToolResult(ToolResult),
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct InputMessage {
    pub role: Role,
    pub parts: Vec<InputPart>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RequestPurpose {
    Conversation,
    Compaction { max_output_tokens: u64 },
    Title,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PreparedRequest {
    pub format: ApiFormat,
    pub model: ModelId,
    pub system_prompt: String,
    pub messages: Vec<InputMessage>,
    pub tools: Vec<ToolDefinition>,
    pub reasoning_method: ReasoningMethod,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_limit: Option<u64>,
    pub options: RequestOptions,
    pub purpose: RequestPurpose,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum GenerationStreamEvent {
    PhaseChanged(GenerationPhase),
    TextDelta(String),
    ReasoningSummaryDelta(String),
    ToolCallStarted(ToolCall),
    ToolArgumentsDelta { call_id: CallId, delta: String },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GenerationOutcome {
    pub parts: Vec<AssistantPart>,
    pub status: ResponseStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effective_service_tier: Option<String>,
}

pub trait GenerationSink: Send + Sync {
    fn emit(&self, event: GenerationStreamEvent);
}

#[async_trait]
pub trait ApiAdapter: Send + Sync {
    fn format(&self) -> ApiFormat;

    async fn generate(
        &self,
        request: &PreparedRequest,
        sink: &dyn GenerationSink,
        cancel: CancellationToken,
    ) -> Result<GenerationOutcome>;
}
