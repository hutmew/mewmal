use std::sync::Arc;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use tokio_util::sync::CancellationToken;

use crate::error::Result;
use crate::id::{SessionId, TurnId};
use crate::ports::tool::PreparedToolCall;
use crate::record::Record;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApprovalMode {
    #[default]
    Manual,
    Auto,
    Never,
}

#[derive(Clone, Debug)]
pub struct ApprovalContext {
    pub session_id: SessionId,
    pub turn_id: TurnId,
    pub prepared: PreparedToolCall,
    pub project_instructions: Arc<str>,
    pub history: Arc<[Record]>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "decision", rename_all = "snake_case")]
pub enum ApprovalDecision {
    Allow {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reason: Option<String>,
        #[serde(default, skip_serializing_if = "Map::is_empty")]
        evidence: Map<String, Value>,
    },
    Deny {
        reason: String,
        #[serde(default, skip_serializing_if = "Map::is_empty")]
        evidence: Map<String, Value>,
    },
    AskInteraction,
}

#[async_trait]
pub trait ApprovalPolicy: Send + Sync {
    fn name(&self) -> &str;

    async fn evaluate(
        &self,
        ctx: &ApprovalContext,
        cancel: CancellationToken,
    ) -> Result<ApprovalDecision>;
}
