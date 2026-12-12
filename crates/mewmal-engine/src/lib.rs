//! In-process Rust API for the Mewmal AI agent engine.
//!
//! # Embedding example
//!
//! ```
//! use std::sync::Arc;
//!
//! use mewmal_engine::{
//!     ApiFormat, AssistantPart, CancellationToken, CompletionOutput, CompletionRequest,
//!     CompletionSink, CompletionStatus, ContentPart, CreateSessionParams, Engine, EngineError,
//!     LlmProvider, ModelId, ModelRef, ModelSpec, ProviderId, SessionEvent, SubscriptionItem,
//!     async_trait,
//! };
//!
//! struct EchoProvider;
//!
//! #[async_trait]
//! impl LlmProvider for EchoProvider {
//!     async fn complete(
//!         &self,
//!         request: CompletionRequest,
//!         sink: &dyn CompletionSink,
//!         _cancel: CancellationToken,
//!     ) -> Result<CompletionOutput, EngineError> {
//!         let reply = format!("echo: {}", request.messages.len());
//!         sink.emit_text_delta(reply.clone());
//!         Ok(CompletionOutput {
//!             status: CompletionStatus::Completed,
//!             parts: vec![AssistantPart::Text { text: reply }],
//!             usage: None,
//!         })
//!     }
//! }
//!
//! # #[tokio::main]
//! # async fn main() -> Result<(), EngineError> {
//! let provider_id = ProviderId::new("test-provider")?;
//! let model_id = ModelId::new("test-model")?;
//! let model_ref = ModelRef::new(provider_id.clone(), model_id.clone());
//!
//! let engine = Engine::builder()
//!     .provider(provider_id.clone(), Arc::new(EchoProvider))
//!     .model(ModelSpec {
//!         provider_id,
//!         model_id,
//!         display_name: "Test Model".to_owned(),
//!         api_format: ApiFormat::OpenAiResponses,
//!         max_output_tokens: 1_024,
//!     })
//!     .build()?;
//!
//! let (handle, snapshot) = engine.create_session(CreateSessionParams::new(model_ref))?;
//! let mut sub = handle.subscribe(Some(snapshot.seq))?;
//! let turn_id = handle.send_message(vec![ContentPart::text("hello")]).await?;
//!
//! let mut completed = false;
//! while let Some(item) = sub.recv().await {
//!     if let SubscriptionItem::Event(env) = item
//!         && let SessionEvent::TurnCompleted { turn_id: done, .. } = env.event
//!     {
//!         assert_eq!(done, turn_id);
//!         completed = true;
//!         break;
//!     }
//! }
//! assert!(completed);
//!
//! engine.close_session(handle.id()).await?;
//! # Ok(())
//! # }
//! ```

mod engine;
mod error;
mod event;
mod id;
mod message;
mod model;
mod provider;
mod session;

pub use async_trait::async_trait;
pub use engine::{DEFAULT_REPLAY_CAPACITY, DEFAULT_SUBSCRIBER_CAPACITY, Engine, EngineBuilder};
pub use error::{EngineError, ErrorCode};
pub use event::{
    ActiveTurnSnapshot, EventEnvelope, EventSubscription, SessionEvent, SessionState,
    SubscriptionClosedReason, SubscriptionItem,
};
pub use id::{ModelId, ModelRef, ProviderId, SessionId, TurnId};
pub use message::{
    AssistantMessage, AssistantPart, ContentPart, Message, ProviderState, TurnStatus, UserMessage,
};
pub use model::{ApiFormat, ModelSpec, Usage};
pub use provider::{
    CompletionOutput, CompletionRequest, CompletionSink, CompletionStatus, LlmProvider,
};
pub use session::{CreateSessionParams, SessionHandle, SessionSnapshot, SessionSummary};
pub use tokio_util::sync::CancellationToken;
