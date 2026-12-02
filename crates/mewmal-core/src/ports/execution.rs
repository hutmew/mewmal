use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::pin::Pin;

use async_trait::async_trait;
use futures_core::Stream;
use serde::{Deserialize, Serialize};
use tokio_util::sync::CancellationToken;

use crate::error::Result;

pub type BoxOutputStream = Pin<Box<dyn Stream<Item = CommandOutputChunk> + Send>>;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileMetadata {
    pub is_dir: bool,
    pub is_file: bool,
    pub len: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DirEntry {
    pub name: String,
    pub path: PathBuf,
    pub is_dir: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutputStreamKind {
    Stdout,
    Stderr,
    Combined,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommandOutputChunk {
    pub stream: OutputStreamKind,
    pub bytes: Vec<u8>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommandSpec {
    pub program: String,
    #[serde(default)]
    pub args: Vec<String>,
    pub cwd: PathBuf,
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    #[serde(default = "default_inherit_env")]
    pub inherit_env: bool,
}

const fn default_inherit_env() -> bool {
    true
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExecExitStatus {
    pub code: Option<i32>,
    pub interrupted: bool,
    pub timed_out: bool,
}

impl ExecExitStatus {
    pub const fn success(self) -> bool {
        matches!(self.code, Some(0)) && !self.interrupted && !self.timed_out
    }
}

#[async_trait]
pub trait FileSystem: Send + Sync {
    async fn read_bytes(&self, path: &Path) -> Result<Vec<u8>>;

    async fn write_bytes(&self, path: &Path, bytes: &[u8]) -> Result<()>;

    async fn metadata(&self, path: &Path) -> Result<FileMetadata>;

    async fn read_dir(&self, path: &Path) -> Result<Vec<DirEntry>>;

    async fn create_dir_all(&self, path: &Path) -> Result<()>;

    async fn canonicalize(&self, path: &Path) -> Result<PathBuf>;
}

#[async_trait]
pub trait CommandHandle: Send + Sync {
    fn output(&mut self) -> Option<BoxOutputStream>;

    async fn wait(&mut self) -> Result<ExecExitStatus>;

    async fn kill(&mut self) -> Result<()>;
}

#[async_trait]
pub trait CommandRunner: Send + Sync {
    async fn spawn(
        &self,
        spec: CommandSpec,
        cancel: CancellationToken,
    ) -> Result<Box<dyn CommandHandle>>;
}

pub trait ExecutionEnvironment: Send + Sync {
    fn kind(&self) -> &str;

    fn fs(&self) -> &dyn FileSystem;

    fn commands(&self) -> &dyn CommandRunner;
}
