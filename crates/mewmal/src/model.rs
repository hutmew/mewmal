use std::fmt;

use futures_util::stream::BoxStream;

pub trait Model: Send + Sync {
    /// Defer I/O to the stream. Success requires an explicit `Completed` event.
    /// The caller may drop the stream at any point to interrupt the request.
    fn stream(&self, request: ModelRequest) -> ModelStream;
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelRequest {
    pub messages: Vec<Message>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Message {
    User(String),
    Assistant(String),
}

pub type ModelStream = BoxStream<'static, Result<ModelEvent, ModelError>>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelEvent {
    TextDelta(String),
    Completed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelError {
    RequestFailed,
    UnexpectedEof,
}

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::RequestFailed => "model request failed",
            Self::UnexpectedEof => "model stream ended before completion",
        })
    }
}

impl std::error::Error for ModelError {}
