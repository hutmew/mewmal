use std::fmt;

use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::error::{EngineError, ErrorCode, Result};

macro_rules! uuid_id {
    ($name:ident) => {
        #[derive(
            Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
        )]
        #[serde(transparent)]
        pub struct $name(Uuid);

        impl $name {
            pub fn new() -> Self {
                Self(Uuid::now_v7())
            }

            pub const fn from_uuid(uuid: Uuid) -> Self {
                Self(uuid)
            }

            pub const fn as_uuid(self) -> Uuid {
                self.0
            }
        }

        impl Default for $name {
            fn default() -> Self {
                Self::new()
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                self.0.fmt(f)
            }
        }

        impl From<Uuid> for $name {
            fn from(value: Uuid) -> Self {
                Self(value)
            }
        }

        impl From<$name> for Uuid {
            fn from(value: $name) -> Self {
                value.0
            }
        }
    };
}

macro_rules! string_id {
    ($name:ident, $field:literal) => {
        #[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
        #[serde(transparent)]
        pub struct $name(String);

        impl $name {
            pub fn parse(value: impl Into<String>) -> Result<Self> {
                let raw = value.into();
                let trimmed = raw.trim();
                if trimmed.is_empty() {
                    return Err(EngineError::new(
                        ErrorCode::InvalidInput,
                        concat!($field, " must not be empty"),
                    )
                    .with_detail("field", $field));
                }
                if trimmed.len() != raw.len() {
                    return Err(EngineError::new(
                        ErrorCode::InvalidInput,
                        concat!($field, " must not have leading or trailing whitespace"),
                    )
                    .with_detail("field", $field));
                }
                Ok(Self(raw))
            }

            pub fn as_str(&self) -> &str {
                &self.0
            }

            pub fn into_inner(self) -> String {
                self.0
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(&self.0)
            }
        }

        impl AsRef<str> for $name {
            fn as_ref(&self) -> &str {
                &self.0
            }
        }

        impl TryFrom<String> for $name {
            type Error = EngineError;

            fn try_from(value: String) -> Result<Self> {
                Self::parse(value)
            }
        }

        impl TryFrom<&str> for $name {
            type Error = EngineError;

            fn try_from(value: &str) -> Result<Self> {
                Self::parse(value)
            }
        }

        impl<'de> Deserialize<'de> for $name {
            fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
            where
                D: serde::Deserializer<'de>,
            {
                let raw = String::deserialize(deserializer)?;
                Self::parse(raw).map_err(serde::de::Error::custom)
            }
        }
    };
}

uuid_id!(SessionId);
uuid_id!(TurnId);
uuid_id!(InteractionId);
uuid_id!(CompactionId);

string_id!(ProviderId, "provider_id");
string_id!(ConnectionId, "connection_id");
string_id!(ModelId, "model_id");
string_id!(CallId, "call_id");
string_id!(ExecutionId, "execution_id");
string_id!(QuestionId, "question_id");
string_id!(OptionId, "option_id");

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn string_ids_reject_empty_and_padded_values() {
        for invalid in ["", " ", "\t\n", " leading", "trailing "] {
            assert_eq!(
                ProviderId::parse(invalid).unwrap_err().code,
                ErrorCode::InvalidInput
            );
            assert_eq!(
                ConnectionId::parse(invalid).unwrap_err().code,
                ErrorCode::InvalidInput
            );
            assert_eq!(
                ModelId::parse(invalid).unwrap_err().code,
                ErrorCode::InvalidInput
            );
            assert_eq!(
                CallId::parse(invalid).unwrap_err().code,
                ErrorCode::InvalidInput
            );
            assert_eq!(
                ExecutionId::parse(invalid).unwrap_err().code,
                ErrorCode::InvalidInput
            );
            assert_eq!(
                QuestionId::parse(invalid).unwrap_err().code,
                ErrorCode::InvalidInput
            );
            assert_eq!(
                OptionId::parse(invalid).unwrap_err().code,
                ErrorCode::InvalidInput
            );
        }
    }

    #[test]
    fn string_ids_enforce_invariants_during_deserialization() {
        assert!(serde_json::from_str::<ModelId>(r#""""#).is_err());
        assert!(serde_json::from_str::<ModelId>(r#""  ""#).is_err());
        assert!(serde_json::from_str::<ModelId>(r#"" padded ""#).is_err());

        let parsed: ModelId = serde_json::from_str(r#""synthetic/model-a""#).unwrap();
        assert_eq!(parsed.as_str(), "synthetic/model-a");
        assert_eq!(
            serde_json::to_string(&parsed).unwrap(),
            r#""synthetic/model-a""#
        );
    }

    #[test]
    fn uuid_ids_round_trip_without_loss() {
        let id = SessionId::new();
        let serialized = serde_json::to_string(&id).unwrap();
        let restored: SessionId = serde_json::from_str(&serialized).unwrap();
        assert_eq!(restored, id);
    }
}
