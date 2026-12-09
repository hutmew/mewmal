use std::path::PathBuf;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use crate::error::{EngineError, Result};
use crate::id::SessionId;
use crate::model::ModelSelection;
use crate::record::{Record, SessionHeader, SessionMetadata};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SessionSummary {
    pub id: SessionId,
    pub cwd: PathBuf,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_session_id: Option<SessionId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selection: Option<ModelSelection>,
    pub message_count: usize,
    pub created_at_ms: u64,
    pub updated_at_ms: u64,
    #[serde(default)]
    pub skipped_lines: usize,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionFilter {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cwd: Option<PathBuf>,
    #[serde(default)]
    pub include_children: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limit: Option<usize>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StoredSession {
    pub header: SessionHeader,
    pub metadata: SessionMetadata,
    pub records: Vec<Record>,
    #[serde(default)]
    pub skipped_lines: usize,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ReplacementResult {
    pub replaced: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metadata_warning: Option<EngineError>,
}

#[async_trait]
pub trait SessionWriter: Send + Sync {
    fn header(&self) -> &SessionHeader;

    fn metadata(&self) -> &SessionMetadata;

    fn records(&self) -> &[Record];

    async fn append(&mut self, record: Record) -> Result<()>;

    async fn replace(
        &mut self,
        records: Vec<Record>,
        metadata: SessionMetadata,
    ) -> Result<ReplacementResult>;

    async fn update_metadata(&mut self, metadata: SessionMetadata) -> Result<()>;

    async fn flush(&mut self) -> Result<()>;
}

#[async_trait]
pub trait SessionStore: Send + Sync {
    async fn create(
        &self,
        header: SessionHeader,
        initial_records: Vec<Record>,
        metadata: SessionMetadata,
    ) -> Result<Box<dyn SessionWriter>>;

    async fn open(&self, session_id: SessionId) -> Result<Box<dyn SessionWriter>>;

    async fn list(&self, filter: SessionFilter) -> Result<Vec<SessionSummary>>;

    async fn delete(&self, session_id: SessionId) -> Result<bool>;
}
