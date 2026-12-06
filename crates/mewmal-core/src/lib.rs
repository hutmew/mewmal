pub mod command;
pub mod content;
pub mod error;
pub mod event;
pub mod id;
pub mod interaction;
pub mod model;
pub mod ports;
pub mod record;

pub use command::{
    CreateSessionRequest, EngineCommand, RewindTarget, SessionConfig, ShellCommandRequest,
    TurnInput,
};
pub use content::{ContentPart, FileAttachment, ImageAvailability, ImageData, TextRange};
pub use error::{EngineError, ErrorCode, Result};
pub use event::{
    AuthFlowEvent, AuthFlowStart, BoxEventStream, EngineEvent, EventEnvelope, GenerationPhase,
    ProcessSnapshot, ProcessStatus, SessionSnapshot, TurnFinishReason,
};
pub use id::{
    CallId, CompactionId, ConnectionId, ExecutionId, InteractionId, ModelId, OptionId, ProviderId,
    QuestionId, SessionId, TurnId,
};
pub use interaction::{
    AskUserAnswer, AskUserOption, AskUserOutcome, AskUserPrompt, AskUserQuestion, InteractionKind,
    InteractionRequest, InteractionResponse, ToolApprovalDecision, ToolApprovalPreview,
};
pub use model::{
    ApiFormat, ImageInputSupport, ModelCapabilities, ModelCost, ModelRate, ModelSelection,
    ProviderOptions, ReasoningBudget, ReasoningMethod, ReasoningSpec, RequestOptions, Usage,
};
pub use record::{
    ApprovalAudit, AssistantPart, AssistantResponse, CompactionBoundary, CompactionRecord,
    ProcessNotification, ProviderState, Record, ResponseStatus, RewindRecord, SelectionChange,
    SelectionPatch, SessionConfigChange, SessionHeader, SessionMetadata, ShellExecution, ToolCall,
    ToolExecution, ToolResult, ToolStatus, UsageArchive, UserMessage,
};
