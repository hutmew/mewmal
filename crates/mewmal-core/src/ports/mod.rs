pub mod api;
pub mod approval;
pub mod auth;
pub mod catalog;
pub mod compaction;
pub mod engine;
pub mod execution;
pub mod instructions;
pub mod observer;
pub mod store;
pub mod tool;

pub use api::{
    ApiAdapter, GenerationOutcome, GenerationSink, GenerationStreamEvent, InputMessage, InputPart,
    PreparedRequest, RequestPurpose, Role,
};
pub use approval::{ApprovalContext, ApprovalDecision, ApprovalMode, ApprovalPolicy};
pub use auth::{
    AuthHeader, AuthIdentity, Credential, CredentialStore, OAuthCredentials, OAuthFlowHandle,
    OAuthMethod, OAuthProvider,
};
pub use catalog::{CatalogModel, CatalogProvider, ModelCatalogSource, ModelQuery, ResolvedModel};
pub use compaction::{CompactionInput, CompactionPlan, CompactionResult, CompactionStrategy};
pub use engine::{Engine, SessionHandle};
pub use execution::{
    BoxOutputStream, CommandHandle, CommandOutputChunk, CommandRunner, CommandSpec, DirEntry,
    ExecExitStatus, ExecutionEnvironment, FileMetadata, FileSystem, OutputStreamKind,
};
pub use instructions::{InstructionEntry, InstructionProvider, InstructionScope};
pub use observer::SessionObserver;
pub use store::{
    ReplacementResult, SessionFilter, SessionStore, SessionSummary, SessionWriter, StoredSession,
};
pub use tool::{
    PreparedToolCall, ResourceLock, Tool, ToolContext, ToolDefinition, ToolExecutionOutput,
    ToolExecutionSink, ToolProvider,
};

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;

    fn assert_dyn_port<T: ?Sized + Send + Sync>() {}

    #[test]
    fn all_extension_and_engine_ports_are_dyn_compatible_and_thread_safe() {
        assert_dyn_port::<dyn Engine>();
        assert_dyn_port::<dyn SessionHandle>();
        assert_dyn_port::<dyn ExecutionEnvironment>();
        assert_dyn_port::<dyn FileSystem>();
        assert_dyn_port::<dyn CommandRunner>();
        assert_dyn_port::<dyn CommandHandle>();
        assert_dyn_port::<dyn Tool>();
        assert_dyn_port::<dyn ToolProvider>();
        assert_dyn_port::<dyn ToolExecutionSink>();
        assert_dyn_port::<dyn ApprovalPolicy>();
        assert_dyn_port::<dyn ApiAdapter>();
        assert_dyn_port::<dyn GenerationSink>();
        assert_dyn_port::<dyn OAuthProvider>();
        assert_dyn_port::<dyn OAuthFlowHandle>();
        assert_dyn_port::<dyn CredentialStore>();
        assert_dyn_port::<dyn SessionStore>();
        assert_dyn_port::<dyn SessionWriter>();
        assert_dyn_port::<dyn ModelCatalogSource>();
        assert_dyn_port::<dyn InstructionProvider>();
        assert_dyn_port::<dyn CompactionStrategy>();
        assert_dyn_port::<dyn SessionObserver>();

        let _: Vec<Arc<dyn ToolProvider>> = Vec::new();
        let _: Vec<Arc<dyn ApiAdapter>> = Vec::new();
        let _: Vec<Arc<dyn OAuthProvider>> = Vec::new();
        let _: Vec<Arc<dyn SessionObserver>> = Vec::new();
    }
}
