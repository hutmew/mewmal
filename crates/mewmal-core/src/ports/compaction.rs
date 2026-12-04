use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use tokio_util::sync::CancellationToken;

use crate::error::Result;
use crate::id::SessionId;
use crate::model::{ModelSelection, Usage};
use crate::record::{CompactionBoundary, Record};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum CompactionPlan {
    None,
    PrepareBackground { boundary: CompactionBoundary },
    CompactNow { boundary: CompactionBoundary },
}

#[derive(Clone, Debug)]
pub struct CompactionInput {
    pub session_id: SessionId,
    pub selection: ModelSelection,
    pub system_prompt: String,
    pub instructions: String,
    pub records: Vec<Record>,
    pub boundary: CompactionBoundary,
    pub max_summary_tokens: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CompactionResult {
    pub summary: String,
    pub boundary: CompactionBoundary,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
    pub wait_duration_ms: u64,
    pub completed_in_background: bool,
}

#[async_trait]
pub trait CompactionStrategy: Send + Sync {
    fn name(&self) -> &str;

    fn plan(
        &self,
        records: &[Record],
        estimated_tokens: u64,
        context_limit: Option<u64>,
    ) -> CompactionPlan;

    async fn compact(
        &self,
        input: CompactionInput,
        cancel: CancellationToken,
    ) -> Result<CompactionResult>;
}
