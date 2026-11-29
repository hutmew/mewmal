use std::path::{Path, PathBuf};

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use crate::error::Result;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "scope", rename_all = "snake_case")]
pub enum InstructionScope {
    Global,
    Directory { directory: PathBuf },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstructionEntry {
    pub source: PathBuf,
    pub scope: InstructionScope,
    pub content: String,
}

#[async_trait]
pub trait InstructionProvider: Send + Sync {
    async fn load_initial(&self, cwd: &Path) -> Result<Vec<InstructionEntry>>;

    async fn discover_for_path(
        &self,
        cwd: &Path,
        accessed_path: &Path,
    ) -> Result<Vec<InstructionEntry>>;
}
