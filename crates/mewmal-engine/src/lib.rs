//! In-process Rust API for the Mewmal AI agent engine.

mod error;
mod id;
mod message;
mod model;

pub use error::{EngineError, ErrorCode};
pub use id::{ModelId, ModelRef, ProviderId, SessionId, TurnId};
pub use message::{
    AssistantMessage, AssistantPart, ContentPart, Message, ProviderState, TurnStatus, UserMessage,
};
pub use model::{ApiFormat, ModelSpec, Usage};
