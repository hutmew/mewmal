use std::path::PathBuf;
use std::sync::Arc;

use async_trait::async_trait;

use crate::command::{
    CreateSessionRequest, RewindTarget, SessionConfig, ShellCommandRequest, TurnInput,
};
use crate::error::Result;
use crate::event::{AuthFlowStart, BoxEventStream, ProcessSnapshot, SessionSnapshot};
use crate::id::{ExecutionId, InteractionId, ProviderId, SessionId, TurnId};
use crate::interaction::InteractionResponse;
use crate::ports::auth::OAuthMethod;
use crate::ports::store::{SessionFilter, SessionSummary};

#[async_trait]
pub trait Engine: Send + Sync {
    async fn subscribe(&self, after_seq: Option<u64>) -> Result<BoxEventStream>;

    async fn create_session(&self, request: CreateSessionRequest)
    -> Result<Arc<dyn SessionHandle>>;

    async fn resume_session(&self, session_id: SessionId) -> Result<Arc<dyn SessionHandle>>;

    async fn get_session(&self, session_id: SessionId) -> Result<Arc<dyn SessionHandle>>;

    async fn fork_session(
        &self,
        source_session_id: SessionId,
        cwd: Option<PathBuf>,
        config: SessionConfig,
    ) -> Result<Arc<dyn SessionHandle>>;

    async fn list_sessions(&self, filter: SessionFilter) -> Result<Vec<SessionSummary>>;

    async fn close_session(&self, session_id: SessionId) -> Result<()>;

    async fn start_auth_flow(
        &self,
        provider_id: &ProviderId,
        method: Option<OAuthMethod>,
    ) -> Result<AuthFlowStart>;

    async fn cancel_auth_flow(&self, provider_id: &ProviderId) -> Result<()>;

    async fn logout(&self, provider_id: &ProviderId) -> Result<()>;
}

#[async_trait]
pub trait SessionHandle: Send + Sync {
    fn id(&self) -> SessionId;

    async fn snapshot(&self) -> Result<SessionSnapshot>;

    async fn subscribe(&self, after_seq: Option<u64>) -> Result<BoxEventStream>;

    async fn submit_turn(&self, input: TurnInput) -> Result<TurnId>;

    async fn steer(&self, input: TurnInput) -> Result<()>;

    async fn interrupt(&self) -> Result<()>;

    async fn reply_interaction(
        &self,
        interaction_id: InteractionId,
        response: InteractionResponse,
    ) -> Result<()>;

    async fn rewind(&self, target: RewindTarget) -> Result<()>;

    async fn compact(&self) -> Result<()>;

    async fn configure(&self, config: SessionConfig) -> Result<()>;

    async fn exec_shell(&self, request: ShellCommandRequest) -> Result<ExecutionId>;

    async fn list_processes(&self) -> Result<Vec<ProcessSnapshot>>;

    async fn stop_process(&self, execution_id: &ExecutionId) -> Result<()>;
}
