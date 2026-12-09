use std::path::PathBuf;
use std::sync::Arc;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio_util::sync::CancellationToken;

use crate::content::ContentPart;
use crate::error::Result;
use crate::id::{CallId, SessionId, TurnId};
use crate::interaction::{AskUserOutcome, AskUserPrompt, ToolApprovalPreview};
use crate::ports::execution::ExecutionEnvironment;
use crate::record::{ToolCall, ToolStatus};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ToolDefinition {
    pub name: String,
    pub description: String,
    pub parameters: Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strict: Option<bool>,
    #[serde(default)]
    pub read_only: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ResourceLock(String);

impl ResourceLock {
    pub fn new(key: impl Into<String>) -> Self {
        Self(key.into())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

#[derive(Clone)]
pub struct ToolContext {
    pub session_id: SessionId,
    pub turn_id: TurnId,
    pub cwd: PathBuf,
    pub read_only: bool,
    pub env: Arc<dyn ExecutionEnvironment>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PreparedToolCall {
    pub call: ToolCall,
    pub read_only: bool,
    pub requires_approval: bool,
    pub preview: ToolApprovalPreview,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub locks: Vec<ResourceLock>,
    pub validated_input: Value,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ToolExecutionOutput {
    pub status: ToolStatus,
    pub content: Vec<ContentPart>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metadata: Option<Value>,
}

#[async_trait]
pub trait ToolExecutionSink: Send + Sync {
    fn emit_output(&self, call_id: &CallId, chunk: String);

    async fn ask_user(&self, prompt: AskUserPrompt) -> Result<AskUserOutcome>;

    async fn request_custom(&self, name: String, payload: Value) -> Result<Value>;
}

#[async_trait]
pub trait Tool: Send + Sync {
    fn definition(&self) -> ToolDefinition;

    async fn prepare(&self, call: &ToolCall, ctx: &ToolContext) -> Result<PreparedToolCall>;

    async fn execute(
        &self,
        prepared: PreparedToolCall,
        ctx: &ToolContext,
        sink: &dyn ToolExecutionSink,
        cancel: CancellationToken,
    ) -> Result<ToolExecutionOutput>;
}

#[async_trait]
pub trait ToolProvider: Send + Sync {
    fn name(&self) -> &str;

    async fn definitions(&self, ctx: &ToolContext) -> Result<Vec<ToolDefinition>>;

    async fn instructions(&self, ctx: &ToolContext) -> Result<Option<String>>;

    async fn resolve(&self, tool_name: &str, ctx: &ToolContext) -> Result<Option<Arc<dyn Tool>>>;
}
