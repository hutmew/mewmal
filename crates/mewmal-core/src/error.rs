use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use thiserror::Error;

pub type Result<T> = std::result::Result<T, EngineError>;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ErrorCode {
    InvalidInput,
    InvalidConfiguration,
    NotFound,
    Conflict,
    SessionLocked,
    InvalidState,
    AuthRequired,
    AuthFailed,
    PermissionDenied,
    RateLimited,
    QuotaExceeded,
    ContextExceeded,
    UnsupportedCapability,
    ProviderUnavailable,
    ProtocolError,
    ToolFailed,
    ToolDenied,
    Timeout,
    Cancelled,
    StorageFailure,
    Internal,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, Error)]
#[error("[{code:?}] {message}")]
pub struct EngineError {
    pub code: ErrorCode,
    pub retryable: bool,
    pub message: String,
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    pub details: Map<String, Value>,
}

impl EngineError {
    pub fn new(code: ErrorCode, message: impl Into<String>) -> Self {
        Self {
            code,
            retryable: false,
            message: message.into(),
            details: Map::new(),
        }
    }

    pub fn retryable(mut self, retryable: bool) -> Self {
        self.retryable = retryable;
        self
    }

    pub fn with_detail(mut self, key: impl Into<String>, value: impl Into<Value>) -> Self {
        self.details.insert(key.into(), value.into());
        self
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn structured_error_round_trips_with_code_retryable_and_details() {
        let error = EngineError::new(ErrorCode::RateLimited, "upstream rate limit reached")
            .retryable(true)
            .with_detail("retry_after_secs", 12)
            .with_detail("provider", "synthetic");

        let value = serde_json::to_value(&error).unwrap();
        assert_eq!(value["code"], json!("rate_limited"));
        assert_eq!(value["retryable"], json!(true));
        assert_eq!(value["details"]["retry_after_secs"], json!(12));

        let restored: EngineError = serde_json::from_value(value).unwrap();
        assert_eq!(restored, error);
    }

    #[test]
    fn empty_details_are_omitted_in_serialization() {
        let error = EngineError::new(ErrorCode::Cancelled, "turn interrupted");
        let value = serde_json::to_value(&error).unwrap();
        assert!(value.get("details").is_none());
    }
}
