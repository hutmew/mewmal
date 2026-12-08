use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use mewmal_core::{
    ApiFormat, ConnectionId, EngineError, ErrorCode, ModelSelection, ProviderId, Result,
    ports::{
        ApprovalContext, ApprovalDecision, ApprovalPolicy, CommandHandle, CommandRunner,
        CommandSpec, DirEntry, ExecutionEnvironment, FileMetadata, FileSystem,
    },
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio_util::sync::CancellationToken;

pub trait Clock: Send + Sync {
    fn now_ms(&self) -> u64;
}

#[derive(Clone, Copy, Debug, Default)]
pub struct SystemClock;

impl Clock for SystemClock {
    fn now_ms(&self) -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| u64::try_from(duration.as_millis()).unwrap_or(u64::MAX))
            .unwrap_or(0)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetryPolicy {
    pub max_retries: u32,
    pub initial_backoff_ms: u64,
    pub max_backoff_ms: u64,
}

impl Default for RetryPolicy {
    fn default() -> Self {
        Self {
            max_retries: 2,
            initial_backoff_ms: 100,
            max_backoff_ms: 2_000,
        }
    }
}

impl RetryPolicy {
    pub fn validate(&self) -> Result<()> {
        if self.max_retries > 0 && self.max_backoff_ms < self.initial_backoff_ms {
            return Err(EngineError::new(
                ErrorCode::InvalidConfiguration,
                "retry max_backoff_ms must not be smaller than initial_backoff_ms",
            )
            .with_detail("initial_backoff_ms", self.initial_backoff_ms)
            .with_detail("max_backoff_ms", self.max_backoff_ms));
        }
        Ok(())
    }

    pub fn backoff_ms(&self, attempt: u32, error: &EngineError) -> u64 {
        let hinted = extract_retry_after_ms(error);
        let shift = attempt.saturating_sub(1).min(63);
        let exponential = self.initial_backoff_ms.saturating_mul(1u64 << shift);
        hinted.unwrap_or(exponential).min(self.max_backoff_ms)
    }
}

fn extract_retry_after_ms(error: &EngineError) -> Option<u64> {
    if let Some(ms) = error
        .details
        .get("retry_after_ms")
        .and_then(parse_non_neg_ms)
    {
        return Some(ms);
    }
    error
        .details
        .get("retry_after_secs")
        .and_then(parse_non_neg_secs_as_ms)
}

fn parse_non_neg_ms(value: &Value) -> Option<u64> {
    if let Some(ms) = value.as_u64() {
        return Some(ms);
    }
    let float = value.as_f64()?;
    if !float.is_finite() || float < 0.0 {
        return None;
    }
    Some(float.min(u64::MAX as f64) as u64)
}

fn parse_non_neg_secs_as_ms(value: &Value) -> Option<u64> {
    if let Some(secs) = value.as_u64() {
        return Some(secs.saturating_mul(1_000));
    }
    let float = value.as_f64()?;
    if !float.is_finite() || float < 0.0 {
        return None;
    }
    let millis = float * 1_000.0;
    if !millis.is_finite() {
        return Some(u64::MAX);
    }
    Some(millis.min(u64::MAX as f64) as u64)
}

pub const DEFAULT_MAX_SUMMARY_TOKENS: u64 = 30_000;

fn default_max_summary_tokens() -> u64 {
    DEFAULT_MAX_SUMMARY_TOKENS
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EngineConfig {
    #[serde(default)]
    pub retry: RetryPolicy,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_turn_steps: Option<usize>,
    pub event_buffer_capacity: usize,
    #[serde(default = "default_max_summary_tokens")]
    pub max_summary_tokens: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_selection: Option<ModelSelection>,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            retry: RetryPolicy::default(),
            max_turn_steps: None,
            event_buffer_capacity: 1_024,
            max_summary_tokens: DEFAULT_MAX_SUMMARY_TOKENS,
            default_selection: None,
        }
    }
}

impl EngineConfig {
    pub fn validate(&self) -> Result<()> {
        self.retry.validate()?;
        if self.max_turn_steps == Some(0) {
            return Err(EngineError::new(
                ErrorCode::InvalidConfiguration,
                "max_turn_steps must be positive",
            )
            .with_detail("field", "max_turn_steps"));
        }
        if self.event_buffer_capacity == 0 {
            return Err(EngineError::new(
                ErrorCode::InvalidConfiguration,
                "event_buffer_capacity must be positive",
            )
            .with_detail("field", "event_buffer_capacity"));
        }
        if self.event_buffer_capacity > tokio::sync::Semaphore::MAX_PERMITS {
            return Err(EngineError::new(
                ErrorCode::InvalidConfiguration,
                "event_buffer_capacity exceeds supported maximum",
            )
            .with_detail("field", "event_buffer_capacity")
            .with_detail("max", tokio::sync::Semaphore::MAX_PERMITS));
        }
        if self.max_summary_tokens == 0 {
            return Err(EngineError::new(
                ErrorCode::InvalidConfiguration,
                "max_summary_tokens must be positive",
            )
            .with_detail("field", "max_summary_tokens"));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConnectionProfile {
    pub id: ConnectionId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider_id: Option<ProviderId>,
    #[serde(default)]
    pub default_api_format: ApiFormat,
    #[serde(default)]
    pub auto_api_format: bool,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ManualApprovalPolicy;

#[async_trait]
impl ApprovalPolicy for ManualApprovalPolicy {
    fn name(&self) -> &str {
        "manual"
    }

    async fn evaluate(
        &self,
        _ctx: &ApprovalContext,
        _cancel: CancellationToken,
    ) -> Result<ApprovalDecision> {
        Ok(ApprovalDecision::AskInteraction)
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct NoopExecutionEnvironment;

struct NoopFileSystem;
struct NoopCommandRunner;

static NOOP_FS: NoopFileSystem = NoopFileSystem;
static NOOP_COMMANDS: NoopCommandRunner = NoopCommandRunner;

fn unsupported_env(capability: &str) -> EngineError {
    EngineError::new(
        ErrorCode::UnsupportedCapability,
        format!("noop execution environment does not support {capability}"),
    )
    .with_detail("capability", capability)
}

#[async_trait]
impl FileSystem for NoopFileSystem {
    async fn read_bytes(&self, _path: &Path) -> Result<Vec<u8>> {
        Err(unsupported_env("filesystem"))
    }

    async fn write_bytes(&self, _path: &Path, _bytes: &[u8]) -> Result<()> {
        Err(unsupported_env("filesystem"))
    }

    async fn metadata(&self, _path: &Path) -> Result<FileMetadata> {
        Err(unsupported_env("filesystem"))
    }

    async fn read_dir(&self, _path: &Path) -> Result<Vec<DirEntry>> {
        Err(unsupported_env("filesystem"))
    }

    async fn create_dir_all(&self, _path: &Path) -> Result<()> {
        Err(unsupported_env("filesystem"))
    }

    async fn canonicalize(&self, _path: &Path) -> Result<PathBuf> {
        Err(unsupported_env("filesystem"))
    }
}

#[async_trait]
impl CommandRunner for NoopCommandRunner {
    async fn spawn(
        &self,
        _spec: CommandSpec,
        _cancel: CancellationToken,
    ) -> Result<Box<dyn CommandHandle>> {
        Err(unsupported_env("command_runner"))
    }
}

impl ExecutionEnvironment for NoopExecutionEnvironment {
    fn kind(&self) -> &str {
        "noop"
    }

    fn fs(&self) -> &dyn FileSystem {
        &NOOP_FS
    }

    fn commands(&self) -> &dyn CommandRunner {
        &NOOP_COMMANDS
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retry_policy_backoff_honors_hints_and_caps_at_max() {
        let policy = RetryPolicy {
            max_retries: 3,
            initial_backoff_ms: 100,
            max_backoff_ms: 1_500,
        };
        let plain = EngineError::new(ErrorCode::RateLimited, "limit").retryable(true);
        assert_eq!(policy.backoff_ms(1, &plain), 100);
        assert_eq!(policy.backoff_ms(2, &plain), 200);
        assert_eq!(policy.backoff_ms(3, &plain), 400);
        assert_eq!(policy.backoff_ms(10, &plain), 1_500);

        let with_ms = plain.clone().with_detail("retry_after_ms", 350);
        assert_eq!(policy.backoff_ms(1, &with_ms), 350);

        let with_secs = plain.clone().with_detail("retry_after_secs", 1);
        assert_eq!(policy.backoff_ms(1, &with_secs), 1_000);

        let with_large_secs = plain.with_detail("retry_after_secs", 60);
        assert_eq!(policy.backoff_ms(1, &with_large_secs), 1_500);
    }

    #[test]
    fn engine_config_rejects_zero_limits_and_inverted_backoff() {
        let default_cfg = EngineConfig::default();
        assert_eq!(default_cfg.max_turn_steps, None);
        assert!(default_cfg.validate().is_ok());

        let zero_steps = EngineConfig {
            max_turn_steps: Some(0),
            ..Default::default()
        };
        assert_eq!(
            zero_steps.validate().unwrap_err().code,
            ErrorCode::InvalidConfiguration
        );

        let zero_buffer = EngineConfig {
            event_buffer_capacity: 0,
            ..Default::default()
        };
        assert_eq!(
            zero_buffer.validate().unwrap_err().code,
            ErrorCode::InvalidConfiguration
        );

        let zero_summary = EngineConfig {
            max_summary_tokens: 0,
            ..Default::default()
        };
        assert_eq!(
            zero_summary.validate().unwrap_err().code,
            ErrorCode::InvalidConfiguration
        );

        let deserialized: EngineConfig = serde_json::from_value(serde_json::json!({
            "max_turn_steps": 16,
            "event_buffer_capacity": 64
        }))
        .unwrap();
        assert_eq!(deserialized.max_turn_steps, Some(16));
        assert_eq!(deserialized.max_summary_tokens, DEFAULT_MAX_SUMMARY_TOKENS);
        assert!(deserialized.validate().is_ok());

        let deserialized_unlimited: EngineConfig = serde_json::from_value(serde_json::json!({
            "event_buffer_capacity": 64
        }))
        .unwrap();
        assert_eq!(deserialized_unlimited.max_turn_steps, None);
        assert!(deserialized_unlimited.validate().is_ok());

        let inverted_backoff = EngineConfig {
            retry: RetryPolicy {
                max_retries: 1,
                initial_backoff_ms: 500,
                max_backoff_ms: 100,
            },
            ..Default::default()
        };
        assert_eq!(
            inverted_backoff.validate().unwrap_err().code,
            ErrorCode::InvalidConfiguration
        );
    }

    #[test]
    fn engine_config_enforces_event_buffer_capacity_upper_bound() {
        let max_supported = EngineConfig {
            event_buffer_capacity: tokio::sync::Semaphore::MAX_PERMITS,
            ..Default::default()
        };
        assert!(max_supported.validate().is_ok());

        for oversized in [tokio::sync::Semaphore::MAX_PERMITS + 1, usize::MAX] {
            let cfg = EngineConfig {
                event_buffer_capacity: oversized,
                ..Default::default()
            };
            let err = cfg.validate().unwrap_err();
            assert_eq!(err.code, ErrorCode::InvalidConfiguration);
            assert_eq!(
                err.details.get("field"),
                Some(&serde_json::json!("event_buffer_capacity"))
            );
        }
    }
}
