use std::collections::{HashMap, VecDeque};
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use mewmal_core::{
    ApiFormat, ApprovalAudit, AskUserOutcome, AssistantPart, AssistantResponse, BoxEventStream,
    CallId, CompactionBoundary, CompactionId, CompactionRecord, ConnectionId, ContentPart,
    CreateSessionRequest, EngineError, EngineEvent, ErrorCode, EventEnvelope, ExecutionId,
    GenerationPhase, ImageAvailability, ImageData, ImageInputSupport, InteractionKind,
    InteractionResponse, ModelCapabilities, ModelId, ModelSelection, ProcessSnapshot,
    ProcessStatus, ProviderId, ProviderState, ReasoningMethod, ReasoningSpec, Record,
    RequestOptions, ResponseStatus, Result, RewindTarget, SelectionChange, SelectionPatch,
    SessionConfig, SessionHeader, SessionId, SessionMetadata, ShellCommandRequest, ShellExecution,
    ToolApprovalDecision, ToolApprovalPreview, ToolCall, ToolStatus, TurnFinishReason, TurnId,
    TurnInput, Usage, UserMessage,
    event::ProcessOrigin,
    ports::{
        ApiAdapter, ApprovalContext, ApprovalDecision, ApprovalPolicy, BoxOutputStream,
        CatalogModel, CatalogProvider, CommandHandle, CommandOutputChunk, CommandRunner,
        CommandSpec, CompactionInput, CompactionPlan, CompactionResult, CompactionStrategy, Engine,
        ExecExitStatus, ExecutionEnvironment, FileSystem, GenerationOutcome, GenerationSink,
        GenerationStreamEvent, InputPart, InstructionEntry, InstructionProvider, InstructionScope,
        ModelCatalogSource, ModelQuery, OutputStreamKind, PreparedRequest, PreparedToolCall,
        ReplacementResult, ResolvedModel, ResourceLock, Role, SessionFilter, SessionObserver,
        SessionStore, SessionSummary, SessionWriter, Tool, ToolContext, ToolDefinition,
        ToolExecutionOutput, ToolOutputSink, ToolProvider,
    },
    record::RECORD_FORMAT_VERSION,
};
use mewmal_engine::{
    Clock, ConnectionProfile, EngineBuilder, EngineConfig, NoopExecutionEnvironment, RetryPolicy,
};
use serde_json::{Map, json};
use tokio::sync::{Barrier, mpsc, oneshot};
use tokio_util::sync::CancellationToken;

fn block_on<F: Future>(future: F) -> F::Output {
    tokio::runtime::Builder::new_multi_thread()
        .enable_time()
        .build()
        .unwrap()
        .block_on(future)
}

fn block_on_paused<F: Future>(future: F) -> F::Output {
    tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .start_paused(true)
        .build()
        .unwrap()
        .block_on(future)
}

async fn wait_signal(label: &str, rx: oneshot::Receiver<()>) {
    tokio::time::timeout(Duration::from_secs(5), rx)
        .await
        .unwrap_or_else(|_| panic!("timed out waiting for {label}"))
        .unwrap_or_else(|_| panic!("sender dropped while waiting for {label}"));
}

async fn wait_join<T>(label: &str, handle: tokio::task::JoinHandle<T>) -> T {
    tokio::time::timeout(Duration::from_secs(5), handle)
        .await
        .unwrap_or_else(|_| panic!("timed out waiting for {label}"))
        .unwrap_or_else(|err| panic!("task failed while waiting for {label}: {err}"))
}

async fn next_event(stream: &mut BoxEventStream) -> Option<EventEnvelope> {
    tokio::time::timeout(
        Duration::from_secs(5),
        std::future::poll_fn(|cx| stream.as_mut().poll_next(cx)),
    )
    .await
    .expect("timed out waiting for event")
}

async fn collect_until_turn_finished(
    stream: &mut BoxEventStream,
    target_turn: TurnId,
) -> (Vec<EventEnvelope>, TurnFinishReason, Option<EngineError>) {
    let mut collected = Vec::new();
    while let Some(envelope) = next_event(stream).await {
        let finished = match &envelope.event {
            EngineEvent::TurnFinished {
                turn_id,
                reason,
                error,
            } if *turn_id == target_turn => Some((*reason, error.clone())),
            _ => None,
        };
        collected.push(envelope);
        if let Some((reason, error)) = finished {
            return (collected, reason, error);
        }
    }
    panic!("event stream closed before TurnFinished for {target_turn}");
}

struct StepClock {
    current: AtomicU64,
}

impl StepClock {
    fn new(start: u64) -> Self {
        Self {
            current: AtomicU64::new(start),
        }
    }
}

impl Clock for StepClock {
    fn now_ms(&self) -> u64 {
        self.current.fetch_add(1, Ordering::SeqCst)
    }
}

#[derive(Clone)]
struct StoredEntry {
    header: SessionHeader,
    metadata: SessionMetadata,
    records: Vec<Record>,
}

#[derive(Default)]
struct InMemorySessionStore {
    sessions: Arc<Mutex<HashMap<SessionId, StoredEntry>>>,
}

impl InMemorySessionStore {
    fn seed(&self, header: SessionHeader, metadata: SessionMetadata, records: Vec<Record>) {
        self.sessions.lock().unwrap().insert(
            header.id,
            StoredEntry {
                header,
                metadata,
                records,
            },
        );
    }

    fn stored_records(&self, id: SessionId) -> Vec<Record> {
        self.sessions
            .lock()
            .unwrap()
            .get(&id)
            .map(|entry| entry.records.clone())
            .unwrap_or_default()
    }
}

struct InMemorySessionWriter {
    sessions: Arc<Mutex<HashMap<SessionId, StoredEntry>>>,
    header: SessionHeader,
    metadata: SessionMetadata,
    records: Vec<Record>,
}

#[async_trait]
impl SessionWriter for InMemorySessionWriter {
    fn header(&self) -> &SessionHeader {
        &self.header
    }

    fn metadata(&self) -> &SessionMetadata {
        &self.metadata
    }

    fn records(&self) -> &[Record] {
        &self.records
    }

    async fn append(&mut self, record: Record) -> Result<()> {
        self.records.push(record.clone());
        let mut sessions = self.sessions.lock().unwrap();
        if let Some(entry) = sessions.get_mut(&self.header.id) {
            entry.records.push(record);
        }
        Ok(())
    }

    async fn replace(
        &mut self,
        records: Vec<Record>,
        metadata: SessionMetadata,
    ) -> Result<ReplacementResult> {
        self.records = records.clone();
        self.metadata = metadata.clone();
        let mut sessions = self.sessions.lock().unwrap();
        if let Some(entry) = sessions.get_mut(&self.header.id) {
            entry.records = records;
            entry.metadata = metadata;
        }
        Ok(ReplacementResult {
            replaced: true,
            metadata_warning: None,
        })
    }

    async fn update_metadata(&mut self, metadata: SessionMetadata) -> Result<()> {
        self.metadata = metadata.clone();
        let mut sessions = self.sessions.lock().unwrap();
        if let Some(entry) = sessions.get_mut(&self.header.id) {
            entry.metadata = metadata;
        }
        Ok(())
    }

    async fn flush(&mut self) -> Result<()> {
        Ok(())
    }
}

#[async_trait]
impl SessionStore for InMemorySessionStore {
    async fn create(&self, header: SessionHeader) -> Result<Box<dyn SessionWriter>> {
        let metadata = SessionMetadata {
            title: None,
            updated_at_ms: header.created_at_ms,
            message_count: 0,
            extra: Map::new(),
        };
        let records = vec![Record::Session(header.clone())];
        self.sessions.lock().unwrap().insert(
            header.id,
            StoredEntry {
                header: header.clone(),
                metadata: metadata.clone(),
                records: records.clone(),
            },
        );
        Ok(Box::new(InMemorySessionWriter {
            sessions: Arc::clone(&self.sessions),
            header,
            metadata,
            records,
        }))
    }

    async fn open(&self, session_id: SessionId) -> Result<Box<dyn SessionWriter>> {
        let entry = self
            .sessions
            .lock()
            .unwrap()
            .get(&session_id)
            .cloned()
            .ok_or_else(|| EngineError::new(ErrorCode::NotFound, "session not found in store"))?;
        Ok(Box::new(InMemorySessionWriter {
            sessions: Arc::clone(&self.sessions),
            header: entry.header,
            metadata: entry.metadata,
            records: entry.records,
        }))
    }

    async fn list(&self, filter: SessionFilter) -> Result<Vec<SessionSummary>> {
        let sessions = self.sessions.lock().unwrap();
        let mut summaries: Vec<SessionSummary> = sessions
            .values()
            .filter(|entry| {
                filter
                    .cwd
                    .as_ref()
                    .is_none_or(|cwd| entry.header.cwd == *cwd)
                    && (filter.include_children || entry.header.parent_session_id.is_none())
            })
            .map(|entry| {
                let selection = entry
                    .records
                    .iter()
                    .rev()
                    .find_map(|r| match r {
                        Record::Selection(change) => Some(Some(change.selection.clone())),
                        Record::Config(change) => match &change.selection {
                            SelectionPatch::Unchanged => None,
                            SelectionPatch::Set { selection } => Some(Some(selection.clone())),
                            SelectionPatch::Clear => Some(None),
                        },
                        _ => None,
                    })
                    .flatten();
                SessionSummary {
                    id: entry.header.id,
                    cwd: entry.header.cwd.clone(),
                    parent_session_id: entry.header.parent_session_id,
                    title: entry.metadata.title.clone(),
                    selection,
                    message_count: entry.metadata.message_count,
                    created_at_ms: entry.header.created_at_ms,
                    updated_at_ms: entry.metadata.updated_at_ms,
                    skipped_lines: 0,
                }
            })
            .collect();
        if let Some(limit) = filter.limit {
            summaries.truncate(limit);
        }
        Ok(summaries)
    }

    async fn delete(&self, session_id: SessionId) -> Result<bool> {
        Ok(self.sessions.lock().unwrap().remove(&session_id).is_some())
    }
}

type GenerateBoxFuture = Pin<Box<dyn Future<Output = Result<GenerationOutcome>> + Send>>;
type GenerateHandler =
    Box<dyn FnOnce(PreparedRequest, CancellationToken) -> GenerateBoxFuture + Send>;

type SyncStepHandler =
    Box<dyn FnOnce(PreparedRequest, &dyn GenerationSink) -> Result<GenerationOutcome> + Send>;

enum ScriptedStep {
    Sync(SyncStepHandler),
    Async(GenerateHandler),
}

struct FakeApiAdapter {
    format: ApiFormat,
    requests: Mutex<Vec<PreparedRequest>>,
    steps: Mutex<VecDeque<ScriptedStep>>,
}

impl FakeApiAdapter {
    fn new(format: ApiFormat) -> Self {
        Self {
            format,
            requests: Mutex::new(Vec::new()),
            steps: Mutex::new(VecDeque::new()),
        }
    }

    fn push_sync<F>(&self, handler: F)
    where
        F: FnOnce(PreparedRequest, &dyn GenerationSink) -> Result<GenerationOutcome>
            + Send
            + 'static,
    {
        self.steps
            .lock()
            .unwrap()
            .push_back(ScriptedStep::Sync(Box::new(handler)));
    }

    fn push_async<F>(&self, handler: F)
    where
        F: FnOnce(PreparedRequest, CancellationToken) -> GenerateBoxFuture + Send + 'static,
    {
        self.steps
            .lock()
            .unwrap()
            .push_back(ScriptedStep::Async(Box::new(handler)));
    }

    fn recorded_requests(&self) -> Vec<PreparedRequest> {
        self.requests.lock().unwrap().clone()
    }
}

#[async_trait]
impl ApiAdapter for FakeApiAdapter {
    fn format(&self) -> ApiFormat {
        self.format
    }

    async fn generate(
        &self,
        request: &PreparedRequest,
        sink: &dyn GenerationSink,
        cancel: CancellationToken,
    ) -> Result<GenerationOutcome> {
        self.requests.lock().unwrap().push(request.clone());
        let step = self
            .steps
            .lock()
            .unwrap()
            .pop_front()
            .expect("FakeApiAdapter ran out of scripted steps");
        match step {
            ScriptedStep::Sync(handler) => handler(request.clone(), sink),
            ScriptedStep::Async(handler) => handler(request.clone(), cancel).await,
        }
    }
}

struct DropLateDelta<'a> {
    sink: &'a dyn GenerationSink,
    emitted: Option<oneshot::Sender<()>>,
}

impl Drop for DropLateDelta<'_> {
    fn drop(&mut self) {
        self.sink.emit(GenerationStreamEvent::TextDelta {
            delta: "STALE_DELTA".into(),
        });
        if let Some(tx) = self.emitted.take() {
            let _ = tx.send(());
        }
    }
}

struct LiveStreamAdapter {
    format: ApiFormat,
    entered: Mutex<Option<oneshot::Sender<()>>>,
    release: Mutex<Option<oneshot::Receiver<()>>>,
    late_emitted: Mutex<Option<oneshot::Sender<()>>>,
    fallback_text: String,
}

#[async_trait]
impl ApiAdapter for LiveStreamAdapter {
    fn format(&self) -> ApiFormat {
        self.format
    }

    async fn generate(
        &self,
        _request: &PreparedRequest,
        sink: &dyn GenerationSink,
        _cancel: CancellationToken,
    ) -> Result<GenerationOutcome> {
        let rx = self.release.lock().unwrap().take();
        if let Some(rx) = rx {
            sink.emit(GenerationStreamEvent::TextDelta {
                delta: "partial".into(),
            });
            let _late_guard = DropLateDelta {
                sink,
                emitted: self.late_emitted.lock().unwrap().take(),
            };
            if let Some(tx) = self.entered.lock().unwrap().take() {
                let _ = tx.send(());
            }
            let _ = rx.await;
            return Ok(GenerationOutcome {
                parts: vec![AssistantPart::Text {
                    text: "STALE_RESPONSE".into(),
                    provider_state: None,
                }],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            });
        }
        sink.emit(GenerationStreamEvent::TextDelta {
            delta: self.fallback_text.clone(),
        });
        Ok(GenerationOutcome {
            parts: vec![AssistantPart::Text {
                text: self.fallback_text.clone(),
                provider_state: None,
            }],
            status: ResponseStatus::Completed,
            reason: None,
            usage: None,
            effective_service_tier: None,
        })
    }
}

type ToolExecFn = Box<
    dyn Fn(
            PreparedToolCall,
            ToolContext,
            Arc<Mutex<Vec<(CallId, String)>>>,
            CancellationToken,
        ) -> Pin<Box<dyn Future<Output = Result<ToolExecutionOutput>> + Send>>
        + Send
        + Sync,
>;

struct FakeTool {
    definition: ToolDefinition,
    requires_approval: bool,
    locks: Vec<ResourceLock>,
    execute_count: Arc<AtomicUsize>,
    handler: ToolExecFn,
}

impl FakeTool {
    fn new<F>(name: &str, read_only: bool, requires_approval: bool, locks: Vec<&str>, f: F) -> Self
    where
        F: Fn(
                PreparedToolCall,
                ToolContext,
                Arc<Mutex<Vec<(CallId, String)>>>,
                CancellationToken,
            ) -> Pin<Box<dyn Future<Output = Result<ToolExecutionOutput>> + Send>>
            + Send
            + Sync
            + 'static,
    {
        Self {
            definition: ToolDefinition {
                name: name.into(),
                description: format!("synthetic tool {name}"),
                parameters: json!({ "type": "object" }),
                strict: None,
                read_only,
            },
            requires_approval,
            locks: locks.into_iter().map(ResourceLock::new).collect(),
            execute_count: Arc::new(AtomicUsize::new(0)),
            handler: Box::new(f),
        }
    }

    fn execute_count(&self) -> Arc<AtomicUsize> {
        Arc::clone(&self.execute_count)
    }
}

#[async_trait]
impl Tool for FakeTool {
    fn definition(&self) -> ToolDefinition {
        self.definition.clone()
    }

    async fn prepare(&self, call: &ToolCall, _ctx: &ToolContext) -> Result<PreparedToolCall> {
        Ok(PreparedToolCall {
            call: call.clone(),
            read_only: self.definition.read_only,
            requires_approval: self.requires_approval,
            preview: ToolApprovalPreview {
                summary: Some(format!("run {}", call.name)),
                ..Default::default()
            },
            locks: self.locks.clone(),
            validated_input: call.arguments.clone(),
        })
    }

    async fn execute(
        &self,
        prepared: PreparedToolCall,
        ctx: &ToolContext,
        sink: &dyn ToolOutputSink,
        cancel: CancellationToken,
    ) -> Result<ToolExecutionOutput> {
        self.execute_count.fetch_add(1, Ordering::SeqCst);
        let chunks = Arc::new(Mutex::new(Vec::new()));
        let output = (self.handler)(prepared, ctx.clone(), Arc::clone(&chunks), cancel).await;
        for (call_id, chunk) in chunks.lock().unwrap().drain(..) {
            sink.emit_output(&call_id, chunk);
        }
        output
    }
}

struct FakeToolProvider {
    name: String,
    instructions: Option<String>,
    tools: Vec<Arc<dyn Tool>>,
}

impl FakeToolProvider {
    fn new(name: &str, instructions: Option<&str>, tools: Vec<Arc<dyn Tool>>) -> Self {
        Self {
            name: name.into(),
            instructions: instructions.map(str::to_string),
            tools,
        }
    }
}

#[async_trait]
impl ToolProvider for FakeToolProvider {
    fn name(&self) -> &str {
        &self.name
    }

    async fn definitions(&self, _ctx: &ToolContext) -> Result<Vec<ToolDefinition>> {
        Ok(self.tools.iter().map(|tool| tool.definition()).collect())
    }

    async fn instructions(&self, _ctx: &ToolContext) -> Result<Option<String>> {
        Ok(self.instructions.clone())
    }

    async fn resolve(&self, tool_name: &str, _ctx: &ToolContext) -> Result<Option<Arc<dyn Tool>>> {
        Ok(self
            .tools
            .iter()
            .find(|tool| tool.definition().name == tool_name)
            .cloned())
    }
}

struct StaticApprovalPolicy {
    name: String,
    decision: ApprovalDecision,
}

#[async_trait]
impl ApprovalPolicy for StaticApprovalPolicy {
    fn name(&self) -> &str {
        &self.name
    }

    async fn evaluate(
        &self,
        _ctx: &ApprovalContext,
        _cancel: CancellationToken,
    ) -> Result<ApprovalDecision> {
        Ok(self.decision.clone())
    }
}

#[derive(Default)]
struct RecordingObserver {
    events: Mutex<Vec<EventEnvelope>>,
}

impl RecordingObserver {
    fn events(&self) -> Vec<EventEnvelope> {
        self.events.lock().unwrap().clone()
    }
}

#[async_trait]
impl SessionObserver for RecordingObserver {
    fn name(&self) -> &str {
        "recording-observer"
    }

    async fn on_event(&self, envelope: &EventEnvelope) {
        self.events.lock().unwrap().push(envelope.clone());
    }
}

struct FakeCatalog {
    models: Vec<ResolvedModel>,
}

#[async_trait]
impl ModelCatalogSource for FakeCatalog {
    fn source_name(&self) -> &str {
        "synthetic-catalog"
    }

    async fn list_providers(&self) -> Result<Vec<CatalogProvider>> {
        Ok(Vec::new())
    }

    async fn resolve(&self, query: &ModelQuery) -> Result<Vec<ResolvedModel>> {
        Ok(self
            .models
            .iter()
            .filter(|entry| {
                query
                    .model_id
                    .as_ref()
                    .is_none_or(|id| entry.model.id == *id)
                    && query
                        .provider_id
                        .as_ref()
                        .is_none_or(|pid| entry.provider_id.as_ref() == Some(pid))
            })
            .cloned()
            .collect())
    }
}

struct FakeInstructionProvider {
    entries: Vec<InstructionEntry>,
}

#[async_trait]
impl InstructionProvider for FakeInstructionProvider {
    async fn load_initial(&self, _cwd: &Path) -> Result<Vec<InstructionEntry>> {
        Ok(self.entries.clone())
    }

    async fn discover_for_path(
        &self,
        _cwd: &Path,
        _accessed_path: &Path,
    ) -> Result<Vec<InstructionEntry>> {
        Ok(Vec::new())
    }
}

fn sample_selection(conn: &str, model: &str) -> ModelSelection {
    ModelSelection {
        connection_id: ConnectionId::parse(conn).unwrap(),
        model_id: ModelId::parse(model).unwrap(),
        options: RequestOptions::default(),
    }
}

fn sample_connection(conn: &str, format: ApiFormat, auto: bool) -> ConnectionProfile {
    ConnectionProfile {
        id: ConnectionId::parse(conn).unwrap(),
        provider_id: Some(ProviderId::parse("synthetic-provider").unwrap()),
        default_api_format: format,
        auto_api_format: auto,
    }
}

#[test]
fn end_to_end_multi_step_turn_streams_executes_tools_and_preserves_provider_state() {
    block_on(async {
        let store = Arc::new(InMemorySessionStore::default());
        let adapter = Arc::new(FakeApiAdapter::new(ApiFormat::Responses));
        let observer = Arc::new(RecordingObserver::default());
        let opaque_state = ProviderState {
            format: ApiFormat::Responses,
            data: json!({ "signature": "opaque-abc-123" }),
        };
        let call = ToolCall {
            id: CallId::parse("call-echo-1").unwrap(),
            name: "echo_tool".into(),
            arguments: json!({ "value": "ping" }),
            provider_state: Some(opaque_state.clone()),
        };

        let call_for_step1 = call.clone();
        let state_for_step1 = opaque_state.clone();
        adapter.push_sync(move |_req, sink| {
            sink.emit(GenerationStreamEvent::PhaseChanged {
                phase: GenerationPhase::Reasoning,
            });
            sink.emit(GenerationStreamEvent::ReasoningSummaryDelta {
                delta: "planning tool call".into(),
            });
            sink.emit(GenerationStreamEvent::PhaseChanged {
                phase: GenerationPhase::Responding,
            });
            sink.emit(GenerationStreamEvent::TextDelta {
                delta: "calling echo".into(),
            });
            sink.emit(GenerationStreamEvent::PhaseChanged {
                phase: GenerationPhase::PreparingTools,
            });
            sink.emit(GenerationStreamEvent::ToolCallStarted {
                call: call_for_step1.clone(),
            });
            sink.emit(GenerationStreamEvent::ToolArgumentsDelta {
                call_id: call_for_step1.id.clone(),
                delta: "{\"value\":\"ping\"}".into(),
            });
            Ok(GenerationOutcome {
                parts: vec![
                    AssistantPart::Reasoning {
                        summary: Some("planning tool call".into()),
                        provider_state: Some(state_for_step1.clone()),
                    },
                    AssistantPart::Text {
                        text: "calling echo".into(),
                        provider_state: None,
                    },
                    AssistantPart::Opaque {
                        provider_state: state_for_step1,
                    },
                    AssistantPart::ToolCall(call_for_step1),
                ],
                status: ResponseStatus::Completed,
                reason: None,
                usage: Some(Usage {
                    input_tokens: 50,
                    output_tokens: 20,
                    ..Default::default()
                }),
                effective_service_tier: None,
            })
        });

        adapter.push_sync(|_req, sink| {
            sink.emit(GenerationStreamEvent::TextDelta {
                delta: "final answer".into(),
            });
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::Text {
                    text: "final answer".into(),
                    provider_state: None,
                }],
                status: ResponseStatus::Completed,
                reason: None,
                usage: Some(Usage {
                    input_tokens: 80,
                    output_tokens: 15,
                    ..Default::default()
                }),
                effective_service_tier: None,
            })
        });

        let echo_tool = Arc::new(FakeTool::new(
            "echo_tool",
            true,
            false,
            vec![],
            |prepared, _ctx, chunks, _cancel| {
                Box::pin(async move {
                    chunks
                        .lock()
                        .unwrap()
                        .push((prepared.call.id.clone(), "chunk-1".into()));
                    chunks
                        .lock()
                        .unwrap()
                        .push((prepared.call.id.clone(), "chunk-2".into()));
                    Ok(ToolExecutionOutput {
                        status: ToolStatus::Succeeded,
                        content: vec![ContentPart::Text {
                            text: "pong".into(),
                        }],
                        metadata: None,
                    })
                })
            },
        ));
        let tool_provider = Arc::new(FakeToolProvider::new(
            "synthetic-tools",
            Some("Use echo_tool for echo checks."),
            vec![echo_tool],
        ));
        let instructions = Arc::new(FakeInstructionProvider {
            entries: vec![InstructionEntry {
                source: PathBuf::from("/workspace/AGENTS.md"),
                scope: InstructionScope::Directory {
                    directory: PathBuf::from("/workspace"),
                },
                content: "Workspace instruction block.".into(),
            }],
        });

        let engine = EngineBuilder::new(Arc::clone(&store) as _)
            .with_connection(sample_connection("conn-a", ApiFormat::Responses, false))
            .with_api_adapter(Arc::clone(&adapter) as _)
            .with_tool_provider(tool_provider)
            .with_instruction_provider(instructions)
            .with_observer(Arc::clone(&observer) as _)
            .with_clock(Arc::new(StepClock::new(1_000)))
            .build()
            .unwrap();

        let session = engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig {
                    system_prompt: Some("Base system prompt.".into()),
                    selection: Some(sample_selection("conn-a", "model-a")),
                    read_only: false,
                },
            })
            .await
            .unwrap();

        let mut stream = session.subscribe(None).await.unwrap();
        let turn_id = session.submit_turn(TurnInput::text("hello")).await.unwrap();
        let (events, reason, error) = collect_until_turn_finished(&mut stream, turn_id).await;
        assert_eq!(reason, TurnFinishReason::Completed);
        assert!(error.is_none());

        assert!(events.iter().any(|e| matches!(
            e.event,
            EngineEvent::PhaseChanged {
                phase: GenerationPhase::Reasoning,
                ..
            }
        )));
        assert!(
            events
                .iter()
                .any(|e| matches!(e.event, EngineEvent::ReasoningSummaryDelta { .. }))
        );
        assert!(
            events
                .iter()
                .any(|e| matches!(e.event, EngineEvent::ToolPrepared { .. }))
        );
        let tool_outputs: Vec<&str> = events
            .iter()
            .filter_map(|e| match &e.event {
                EngineEvent::ToolOutput { output, .. } => Some(output.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(tool_outputs, vec!["chunk-1", "chunk-2"]);
        assert!(
            events
                .iter()
                .any(|e| matches!(e.event, EngineEvent::ToolFinished { .. }))
        );

        let recorded = adapter.recorded_requests();
        assert_eq!(recorded.len(), 2);
        assert_eq!(
            recorded[0].system_prompt,
            "Base system prompt.\n\nWorkspace instruction block.\n\nUse echo_tool for echo checks."
        );
        assert_eq!(recorded[1].messages.len(), 3);
        assert_eq!(recorded[1].messages[1].role, Role::Assistant);
        assert!(recorded[1].messages[1].parts.iter().any(|part| matches!(
            part,
            InputPart::Assistant(AssistantPart::Opaque { provider_state })
                if *provider_state == opaque_state
        )));
        assert_eq!(recorded[1].messages[2].role, Role::User);
        assert!(matches!(
            &recorded[1].messages[2].parts[0],
            InputPart::ToolResult(result)
                if result.status == ToolStatus::Succeeded && result.call_id == call.id
        ));

        let snap = session.snapshot().await.unwrap();
        assert_eq!(snap.active_turn, None);
        assert_eq!(snap.last_response_status, Some(ResponseStatus::Completed));
        assert_eq!(snap.total_usage.input_tokens, 130);
        assert_eq!(snap.total_usage.output_tokens, 35);
        assert_eq!(snap.records, store.stored_records(session.id()));

        engine.close_session(session.id()).await.unwrap();
        let observed = observer.events();
        assert_eq!(observed.len(), events.len());
        assert_eq!(observed, events);
    });
}

#[test]
fn snapshot_subscribe_replay_and_observer_maintain_strict_monotonic_seq() {
    block_on(async {
        let store = Arc::new(InMemorySessionStore::default());
        let adapter = Arc::new(FakeApiAdapter::new(ApiFormat::Responses));
        let observer = Arc::new(RecordingObserver::default());

        adapter.push_sync(|_req, sink| {
            sink.emit(GenerationStreamEvent::TextDelta {
                delta: "turn-1".into(),
            });
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::Text {
                    text: "turn-1".into(),
                    provider_state: None,
                }],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            })
        });
        adapter.push_sync(|_req, sink| {
            sink.emit(GenerationStreamEvent::TextDelta {
                delta: "turn-2".into(),
            });
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::Text {
                    text: "turn-2".into(),
                    provider_state: None,
                }],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            })
        });

        let engine = EngineBuilder::new(store)
            .with_connection(sample_connection("conn-a", ApiFormat::Responses, false))
            .with_api_adapter(adapter)
            .with_observer(Arc::clone(&observer) as _)
            .with_clock(Arc::new(StepClock::new(2_000)))
            .build()
            .unwrap();

        let session = engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig {
                    selection: Some(sample_selection("conn-a", "model-a")),
                    ..Default::default()
                },
            })
            .await
            .unwrap();

        let mut live_from_start = session.subscribe(None).await.unwrap();
        let turn1 = session.submit_turn(TurnInput::text("first")).await.unwrap();
        let (t1_events, reason1, _) =
            collect_until_turn_finished(&mut live_from_start, turn1).await;
        assert_eq!(reason1, TurnFinishReason::Completed);

        let snap1 = session.snapshot().await.unwrap();
        assert_eq!(snap1.seq, t1_events.last().unwrap().seq);
        let mid_seq = snap1.seq / 2;

        let mut from_beginning = session.subscribe(None).await.unwrap();
        let mut from_mid = session.subscribe(Some(mid_seq)).await.unwrap();
        let mut from_snap = session.subscribe(Some(snap1.seq)).await.unwrap();

        let turn2 = session
            .submit_turn(TurnInput::text("second"))
            .await
            .unwrap();
        let (t2_from_snap, reason2, _) = collect_until_turn_finished(&mut from_snap, turn2).await;
        assert_eq!(reason2, TurnFinishReason::Completed);
        let (all_replayed, _, _) = collect_until_turn_finished(&mut from_beginning, turn2).await;
        let (mid_replayed, _, _) = collect_until_turn_finished(&mut from_mid, turn2).await;

        let final_seq = session.snapshot().await.unwrap().seq;
        let all_seqs: Vec<u64> = all_replayed.iter().map(|e| e.seq).collect();
        assert_eq!(all_seqs, (1..=final_seq).collect::<Vec<_>>());

        let mid_seqs: Vec<u64> = mid_replayed.iter().map(|e| e.seq).collect();
        assert_eq!(mid_seqs, ((mid_seq + 1)..=final_seq).collect::<Vec<_>>());

        let snap_seqs: Vec<u64> = t2_from_snap.iter().map(|e| e.seq).collect();
        assert_eq!(snap_seqs, ((snap1.seq + 1)..=final_seq).collect::<Vec<_>>());

        engine.close_session(session.id()).await.unwrap();
        let observed_seqs: Vec<u64> = observer.events().iter().map(|e| e.seq).collect();
        assert_eq!(observed_seqs, (1..=final_seq).collect::<Vec<_>>());
    });
}

#[test]
fn invariant_1_incomplete_and_failed_responses_never_execute_tools() {
    block_on(async {
        let store = Arc::new(InMemorySessionStore::default());
        let adapter = Arc::new(FakeApiAdapter::new(ApiFormat::Responses));

        let call = ToolCall {
            id: CallId::parse("call-danger").unwrap(),
            name: "danger".into(),
            arguments: json!({}),
            provider_state: None,
        };
        let c1 = call.clone();
        adapter.push_sync(move |_req, sink| {
            sink.emit(GenerationStreamEvent::ToolCallStarted { call: c1.clone() });
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::ToolCall(c1)],
                status: ResponseStatus::Incomplete,
                reason: Some("max_output_tokens".into()),
                usage: None,
                effective_service_tier: None,
            })
        });
        let c2 = call.clone();
        adapter.push_sync(move |_req, sink| {
            sink.emit(GenerationStreamEvent::ToolCallStarted { call: c2.clone() });
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::ToolCall(c2)],
                status: ResponseStatus::Failed,
                reason: Some("stream broken".into()),
                usage: None,
                effective_service_tier: None,
            })
        });

        let tool = Arc::new(FakeTool::new(
            "danger",
            false,
            false,
            vec![],
            |_prepared, _ctx, _chunks, _cancel| {
                Box::pin(async {
                    Ok(ToolExecutionOutput {
                        status: ToolStatus::Succeeded,
                        content: vec![],
                        metadata: None,
                    })
                })
            },
        ));
        let exec_count = tool.execute_count();

        let engine = EngineBuilder::new(store)
            .with_connection(sample_connection("conn-a", ApiFormat::Responses, false))
            .with_api_adapter(adapter)
            .with_tool_provider(Arc::new(FakeToolProvider::new("p", None, vec![tool])))
            .build()
            .unwrap();

        let session = engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig {
                    selection: Some(sample_selection("conn-a", "model-a")),
                    ..Default::default()
                },
            })
            .await
            .unwrap();

        let mut stream = session.subscribe(None).await.unwrap();
        let t1 = session.submit_turn(TurnInput::text("go 1")).await.unwrap();
        let (_, reason1, _) = collect_until_turn_finished(&mut stream, t1).await;
        assert_eq!(reason1, TurnFinishReason::Completed);
        assert_eq!(
            session.snapshot().await.unwrap().last_response_status,
            Some(ResponseStatus::Incomplete)
        );
        assert_eq!(exec_count.load(Ordering::SeqCst), 0);

        let t2 = session.submit_turn(TurnInput::text("go 2")).await.unwrap();
        let (_, reason2, _) = collect_until_turn_finished(&mut stream, t2).await;
        assert_eq!(reason2, TurnFinishReason::Failed);
        assert_eq!(
            session.snapshot().await.unwrap().last_response_status,
            Some(ResponseStatus::Failed)
        );
        assert_eq!(exec_count.load(Ordering::SeqCst), 0);
    });
}

#[test]
fn invariant_1_independent_tools_run_concurrently_and_project_in_call_order() {
    block_on(async {
        let store = Arc::new(InMemorySessionStore::default());
        let adapter = Arc::new(FakeApiAdapter::new(ApiFormat::Responses));

        let call_first = ToolCall {
            id: CallId::parse("call-0").unwrap(),
            name: "slow_tool".into(),
            arguments: json!({}),
            provider_state: None,
        };
        let call_second = ToolCall {
            id: CallId::parse("call-1").unwrap(),
            name: "fast_tool".into(),
            arguments: json!({}),
            provider_state: None,
        };
        let c0 = call_first.clone();
        let c1 = call_second.clone();
        adapter.push_sync(move |_req, _sink| {
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::ToolCall(c0), AssistantPart::ToolCall(c1)],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            })
        });
        adapter.push_sync(|_req, _sink| {
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::Text {
                    text: "done".into(),
                    provider_state: None,
                }],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            })
        });

        let barrier = Arc::new(Barrier::new(2));
        let (release_slow_tx, release_slow_rx) = oneshot::channel::<()>();
        let release_slow_rx = Arc::new(Mutex::new(Some(release_slow_rx)));

        let b0 = Arc::clone(&barrier);
        let rs0 = Arc::clone(&release_slow_rx);
        let slow_tool = Arc::new(FakeTool::new(
            "slow_tool",
            true,
            false,
            vec!["resource-a"],
            move |_prepared, _ctx, _chunks, _cancel| {
                let b0 = Arc::clone(&b0);
                let rs0 = Arc::clone(&rs0);
                Box::pin(async move {
                    b0.wait().await;
                    let rx = rs0.lock().unwrap().take().unwrap();
                    let _ = rx.await;
                    Ok(ToolExecutionOutput {
                        status: ToolStatus::Succeeded,
                        content: vec![ContentPart::Text {
                            text: "slow-result".into(),
                        }],
                        metadata: None,
                    })
                })
            },
        ));

        let b1 = Arc::clone(&barrier);
        let fast_tool = Arc::new(FakeTool::new(
            "fast_tool",
            true,
            false,
            vec!["resource-b"],
            move |_prepared, _ctx, _chunks, _cancel| {
                let b1 = Arc::clone(&b1);
                Box::pin(async move {
                    b1.wait().await;
                    Ok(ToolExecutionOutput {
                        status: ToolStatus::Succeeded,
                        content: vec![ContentPart::Text {
                            text: "fast-result".into(),
                        }],
                        metadata: None,
                    })
                })
            },
        ));

        let engine = EngineBuilder::new(store)
            .with_connection(sample_connection("conn-a", ApiFormat::Responses, false))
            .with_api_adapter(Arc::clone(&adapter) as _)
            .with_tool_provider(Arc::new(FakeToolProvider::new(
                "p",
                None,
                vec![slow_tool, fast_tool],
            )))
            .build()
            .unwrap();

        let session = engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig {
                    selection: Some(sample_selection("conn-a", "model-a")),
                    ..Default::default()
                },
            })
            .await
            .unwrap();

        let mut stream = session.subscribe(None).await.unwrap();
        let turn_id = session
            .submit_turn(TurnInput::text("run both"))
            .await
            .unwrap();
        loop {
            let env = next_event(&mut stream).await.unwrap();
            if matches!(
                env.event,
                EngineEvent::ToolFinished { ref execution } if execution.call.id.as_str() == "call-1"
            ) {
                break;
            }
        }
        let _ = release_slow_tx.send(());
        let (_, reason, _) = collect_until_turn_finished(&mut stream, turn_id).await;
        assert_eq!(reason, TurnFinishReason::Completed);

        let snap = session.snapshot().await.unwrap();
        let persisted_call_ids: Vec<&str> = snap
            .records
            .iter()
            .filter_map(|r| match r {
                Record::Tool(exec) => Some(exec.call.id.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(persisted_call_ids, vec!["call-1", "call-0"]);

        let requests = adapter.recorded_requests();
        let second_tool_results: Vec<&str> = requests[1]
            .messages
            .last()
            .unwrap()
            .parts
            .iter()
            .filter_map(|p| match p {
                InputPart::ToolResult(res) => Some(res.call_id.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(second_tool_results, vec!["call-0", "call-1"]);
    });
}

#[test]
fn invariant_1_shared_locks_serialize_strictly_without_deadlock_on_reverse_order() {
    block_on(async {
        let store = Arc::new(InMemorySessionStore::default());
        let adapter = Arc::new(FakeApiAdapter::new(ApiFormat::Responses));

        let calls = vec![
            ToolCall {
                id: CallId::parse("c0").unwrap(),
                name: "ab".into(),
                arguments: json!({}),
                provider_state: None,
            },
            ToolCall {
                id: CallId::parse("c1").unwrap(),
                name: "ba".into(),
                arguments: json!({}),
                provider_state: None,
            },
            ToolCall {
                id: CallId::parse("c2").unwrap(),
                name: "aa".into(),
                arguments: json!({}),
                provider_state: None,
            },
            ToolCall {
                id: CallId::parse("c3").unwrap(),
                name: "b_only".into(),
                arguments: json!({}),
                provider_state: None,
            },
        ];
        adapter.push_sync(move |_req, _sink| {
            Ok(GenerationOutcome {
                parts: calls.into_iter().map(AssistantPart::ToolCall).collect(),
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            })
        });
        adapter.push_sync(|_req, _sink| {
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::Text {
                    text: "all serialized".into(),
                    provider_state: None,
                }],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            })
        });

        let active_a = Arc::new(AtomicUsize::new(0));
        let active_b = Arc::new(AtomicUsize::new(0));
        let max_overlap_a = Arc::new(AtomicUsize::new(0));
        let max_overlap_b = Arc::new(AtomicUsize::new(0));

        let make_tool = |name: &str, locks: Vec<&str>, uses_a: bool, uses_b: bool| {
            let active_a = Arc::clone(&active_a);
            let active_b = Arc::clone(&active_b);
            let max_overlap_a = Arc::clone(&max_overlap_a);
            let max_overlap_b = Arc::clone(&max_overlap_b);
            Arc::new(FakeTool::new(
                name,
                false,
                false,
                locks,
                move |_prepared, _ctx, _chunks, _cancel| {
                    let active_a = Arc::clone(&active_a);
                    let active_b = Arc::clone(&active_b);
                    let max_overlap_a = Arc::clone(&max_overlap_a);
                    let max_overlap_b = Arc::clone(&max_overlap_b);
                    Box::pin(async move {
                        if uses_a {
                            let cur = active_a.fetch_add(1, Ordering::SeqCst) + 1;
                            max_overlap_a.fetch_max(cur, Ordering::SeqCst);
                        }
                        if uses_b {
                            let cur = active_b.fetch_add(1, Ordering::SeqCst) + 1;
                            max_overlap_b.fetch_max(cur, Ordering::SeqCst);
                        }
                        tokio::time::sleep(Duration::from_millis(5)).await;
                        if uses_a {
                            active_a.fetch_sub(1, Ordering::SeqCst);
                        }
                        if uses_b {
                            active_b.fetch_sub(1, Ordering::SeqCst);
                        }
                        Ok(ToolExecutionOutput {
                            status: ToolStatus::Succeeded,
                            content: vec![ContentPart::Text { text: "ok".into() }],
                            metadata: None,
                        })
                    })
                },
            )) as Arc<dyn Tool>
        };

        let tools = vec![
            make_tool("ab", vec!["file:a", "file:b"], true, true),
            make_tool("ba", vec!["file:b", "file:a"], true, true),
            make_tool("aa", vec!["file:a", "file:a"], true, false),
            make_tool("b_only", vec!["file:b"], false, true),
        ];

        let engine = EngineBuilder::new(store)
            .with_connection(sample_connection("conn-a", ApiFormat::Responses, false))
            .with_api_adapter(adapter)
            .with_tool_provider(Arc::new(FakeToolProvider::new("p", None, tools)))
            .build()
            .unwrap();

        let session = engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig {
                    selection: Some(sample_selection("conn-a", "model-a")),
                    ..Default::default()
                },
            })
            .await
            .unwrap();

        let mut stream = session.subscribe(None).await.unwrap();
        let turn_id = session
            .submit_turn(TurnInput::text("lock test"))
            .await
            .unwrap();
        let (_, reason, _) = collect_until_turn_finished(&mut stream, turn_id).await;
        assert_eq!(reason, TurnFinishReason::Completed);
        assert_eq!(max_overlap_a.load(Ordering::SeqCst), 1);
        assert_eq!(max_overlap_b.load(Ordering::SeqCst), 1);
    });
}

#[test]
fn invariant_2_policy_denial_feeds_error_to_model_and_completes_turn() {
    block_on(async {
        let store = Arc::new(InMemorySessionStore::default());
        let adapter = Arc::new(FakeApiAdapter::new(ApiFormat::Responses));

        let call = ToolCall {
            id: CallId::parse("call-denied").unwrap(),
            name: "write_file".into(),
            arguments: json!({ "path": "a.txt" }),
            provider_state: None,
        };
        adapter.push_sync(move |_req, _sink| {
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::ToolCall(call)],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            })
        });
        adapter.push_sync(|_req, _sink| {
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::Text {
                    text: "acknowledged denial".into(),
                    provider_state: None,
                }],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            })
        });

        let tool = Arc::new(FakeTool::new(
            "write_file",
            false,
            true,
            vec![],
            |_prepared, _ctx, _chunks, _cancel| {
                Box::pin(async {
                    Ok(ToolExecutionOutput {
                        status: ToolStatus::Succeeded,
                        content: vec![],
                        metadata: None,
                    })
                })
            },
        ));
        let exec_count = tool.execute_count();

        let mut evidence = Map::new();
        evidence.insert("rule".into(), json!("deny-all-writes"));
        let policy = Arc::new(StaticApprovalPolicy {
            name: "synthetic-deny-policy".into(),
            decision: ApprovalDecision::Deny {
                reason: "blocked by policy".into(),
                evidence,
            },
        });

        let engine = EngineBuilder::new(store)
            .with_connection(sample_connection("conn-a", ApiFormat::Responses, false))
            .with_api_adapter(Arc::clone(&adapter) as _)
            .with_tool_provider(Arc::new(FakeToolProvider::new("p", None, vec![tool])))
            .with_approval_policy(policy)
            .build()
            .unwrap();

        let session = engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig {
                    selection: Some(sample_selection("conn-a", "model-a")),
                    ..Default::default()
                },
            })
            .await
            .unwrap();

        let mut stream = session.subscribe(None).await.unwrap();
        let turn_id = session.submit_turn(TurnInput::text("write")).await.unwrap();
        let (_, reason, error) = collect_until_turn_finished(&mut stream, turn_id).await;
        assert_eq!(reason, TurnFinishReason::Completed);
        assert!(error.is_none());
        assert_eq!(exec_count.load(Ordering::SeqCst), 0);

        let snap = session.snapshot().await.unwrap();
        let audits: Vec<&ApprovalAudit> = snap
            .records
            .iter()
            .filter_map(|r| match r {
                Record::Approval(audit) => Some(audit),
                _ => None,
            })
            .collect();
        assert_eq!(audits.len(), 1);
        assert!(!audits[0].approved);
        assert_eq!(audits[0].policy_name, "synthetic-deny-policy");

        let reqs = adapter.recorded_requests();
        assert!(matches!(
            &reqs[1].messages.last().unwrap().parts[0],
            InputPart::ToolResult(res) if res.status == ToolStatus::Denied
        ));
    });
}

#[test]
fn invariant_2_human_approval_interaction_handles_invalid_reply_deny_and_approve() {
    block_on(async {
        let store = Arc::new(InMemorySessionStore::default());
        let adapter = Arc::new(FakeApiAdapter::new(ApiFormat::Responses));

        let call_deny = ToolCall {
            id: CallId::parse("call-deny").unwrap(),
            name: "op_deny".into(),
            arguments: json!({}),
            provider_state: None,
        };
        let call_allow = ToolCall {
            id: CallId::parse("call-allow").unwrap(),
            name: "op_allow".into(),
            arguments: json!({}),
            provider_state: None,
        };
        adapter.push_sync(move |_req, _sink| {
            Ok(GenerationOutcome {
                parts: vec![
                    AssistantPart::ToolCall(call_deny),
                    AssistantPart::ToolCall(call_allow),
                ],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            })
        });
        adapter.push_sync(|_req, _sink| {
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::Text {
                    text: "handled both".into(),
                    provider_state: None,
                }],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            })
        });

        let deny_tool = Arc::new(FakeTool::new(
            "op_deny",
            false,
            true,
            vec![],
            |_p, _c, _s, _cancel| {
                Box::pin(async {
                    Ok(ToolExecutionOutput {
                        status: ToolStatus::Succeeded,
                        content: vec![ContentPart::Text {
                            text: "nope".into(),
                        }],
                        metadata: None,
                    })
                })
            },
        ));
        let deny_exec = deny_tool.execute_count();

        let allow_tool = Arc::new(FakeTool::new(
            "op_allow",
            false,
            true,
            vec![],
            |_p, _c, _s, _cancel| {
                Box::pin(async {
                    Ok(ToolExecutionOutput {
                        status: ToolStatus::Succeeded,
                        content: vec![ContentPart::Text {
                            text: "approved-ok".into(),
                        }],
                        metadata: None,
                    })
                })
            },
        ));
        let allow_exec = allow_tool.execute_count();

        let engine = EngineBuilder::new(store)
            .with_connection(sample_connection("conn-a", ApiFormat::Responses, false))
            .with_api_adapter(Arc::clone(&adapter) as _)
            .with_tool_provider(Arc::new(FakeToolProvider::new(
                "p",
                None,
                vec![deny_tool, allow_tool],
            )))
            .build()
            .unwrap();

        let session = engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig {
                    selection: Some(sample_selection("conn-a", "model-a")),
                    ..Default::default()
                },
            })
            .await
            .unwrap();

        let mut stream = session.subscribe(None).await.unwrap();
        let turn_id = session
            .submit_turn(TurnInput::text("run ops"))
            .await
            .unwrap();

        let mut pending = HashMap::new();
        while pending.len() < 2 {
            let envelope = next_event(&mut stream).await.unwrap();
            if let EngineEvent::InteractionRequested { request } = envelope.event
                && let InteractionKind::ToolApproval { call, .. } = request.kind
            {
                pending.insert(call.id.as_str().to_string(), request.id);
            }
        }

        assert_eq!(
            session.snapshot().await.unwrap().pending_interactions.len(),
            2
        );

        let allow_id = pending["call-allow"];
        let deny_id = pending["call-deny"];

        let invalid = session
            .reply_interaction(
                allow_id,
                InteractionResponse::AskUser(AskUserOutcome::Cancelled),
            )
            .await
            .unwrap_err();
        assert_eq!(invalid.code, ErrorCode::InvalidInput);
        assert_eq!(
            session.snapshot().await.unwrap().pending_interactions.len(),
            2
        );

        session
            .reply_interaction(
                deny_id,
                InteractionResponse::ToolApproval(ToolApprovalDecision::Deny {
                    reason: Some("user declined".into()),
                }),
            )
            .await
            .unwrap();
        session
            .reply_interaction(
                allow_id,
                InteractionResponse::ToolApproval(ToolApprovalDecision::Approve),
            )
            .await
            .unwrap();

        let (_, reason, error) = collect_until_turn_finished(&mut stream, turn_id).await;
        assert_eq!(reason, TurnFinishReason::Completed);
        assert!(error.is_none());
        assert_eq!(deny_exec.load(Ordering::SeqCst), 0);
        assert_eq!(allow_exec.load(Ordering::SeqCst), 1);

        let snap = session.snapshot().await.unwrap();
        let raw_audits: Vec<&ApprovalAudit> = snap
            .records
            .iter()
            .filter_map(|r| match r {
                Record::Approval(a) => Some(a),
                _ => None,
            })
            .collect();
        assert_eq!(raw_audits.len(), 2);
        let audits: HashMap<&str, &ApprovalAudit> = raw_audits
            .into_iter()
            .map(|a| (a.call_id.as_str(), a))
            .collect();
        assert_eq!(audits.len(), 2);
        let deny_audit = audits["call-deny"];
        assert!(!deny_audit.approved);
        assert_eq!(deny_audit.policy_name, "interaction");
        let allow_audit = audits["call-allow"];
        assert!(allow_audit.approved);
        assert_eq!(allow_audit.policy_name, "interaction");

        let reqs = adapter.recorded_requests();
        let results: Vec<ToolStatus> = reqs[1]
            .messages
            .last()
            .unwrap()
            .parts
            .iter()
            .filter_map(|p| match p {
                InputPart::ToolResult(r) => Some(r.status),
                _ => None,
            })
            .collect();
        assert_eq!(results, vec![ToolStatus::Denied, ToolStatus::Succeeded]);
    });
}

#[test]
fn invariant_2_read_only_session_denies_mutating_tools_and_allows_read_only_tools() {
    block_on(async {
        let store = Arc::new(InMemorySessionStore::default());
        let adapter = Arc::new(FakeApiAdapter::new(ApiFormat::Responses));

        adapter.push_sync(|_req, _sink| {
            Ok(GenerationOutcome {
                parts: vec![
                    AssistantPart::ToolCall(ToolCall {
                        id: CallId::parse("c-read").unwrap(),
                        name: "reader".into(),
                        arguments: json!({}),
                        provider_state: None,
                    }),
                    AssistantPart::ToolCall(ToolCall {
                        id: CallId::parse("c-write").unwrap(),
                        name: "writer".into(),
                        arguments: json!({}),
                        provider_state: None,
                    }),
                ],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            })
        });
        adapter.push_sync(|_req, _sink| {
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::Text {
                    text: "done".into(),
                    provider_state: None,
                }],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            })
        });

        let reader = Arc::new(FakeTool::new(
            "reader",
            true,
            false,
            vec![],
            |_p, _c, _s, _cancel| {
                Box::pin(async {
                    Ok(ToolExecutionOutput {
                        status: ToolStatus::Succeeded,
                        content: vec![ContentPart::Text {
                            text: "read-ok".into(),
                        }],
                        metadata: None,
                    })
                })
            },
        ));
        let reader_count = reader.execute_count();
        let writer = Arc::new(FakeTool::new(
            "writer",
            false,
            false,
            vec![],
            |_p, _c, _s, _cancel| {
                Box::pin(async {
                    Ok(ToolExecutionOutput {
                        status: ToolStatus::Succeeded,
                        content: vec![],
                        metadata: None,
                    })
                })
            },
        ));
        let writer_count = writer.execute_count();

        let engine = EngineBuilder::new(store)
            .with_connection(sample_connection("conn-a", ApiFormat::Responses, false))
            .with_api_adapter(Arc::clone(&adapter) as _)
            .with_tool_provider(Arc::new(FakeToolProvider::new(
                "p",
                None,
                vec![reader, writer],
            )))
            .build()
            .unwrap();

        let session = engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig {
                    selection: Some(sample_selection("conn-a", "model-a")),
                    read_only: false,
                    ..Default::default()
                },
            })
            .await
            .unwrap();

        session
            .configure(SessionConfig {
                selection: Some(sample_selection("conn-a", "model-a")),
                read_only: true,
                system_prompt: None,
            })
            .await
            .unwrap();

        let mut stream = session.subscribe(None).await.unwrap();
        let turn_id = session
            .submit_turn(TurnInput::text("test ro"))
            .await
            .unwrap();
        let (_, reason, _) = collect_until_turn_finished(&mut stream, turn_id).await;
        assert_eq!(reason, TurnFinishReason::Completed);
        assert_eq!(reader_count.load(Ordering::SeqCst), 1);
        assert_eq!(writer_count.load(Ordering::SeqCst), 0);

        let reqs = adapter.recorded_requests();
        let statuses: Vec<ToolStatus> = reqs[1]
            .messages
            .last()
            .unwrap()
            .parts
            .iter()
            .filter_map(|p| match p {
                InputPart::ToolResult(r) => Some(r.status),
                _ => None,
            })
            .collect();
        assert_eq!(statuses, vec![ToolStatus::Succeeded, ToolStatus::Denied]);
    });
}

#[test]
fn steer_rejects_idle_and_applies_between_tool_rounds_and_mid_generation() {
    block_on(async {
        let store = Arc::new(InMemorySessionStore::default());
        let adapter = Arc::new(FakeApiAdapter::new(ApiFormat::Responses));

        let (tool_entered_tx, tool_entered_rx) = oneshot::channel::<()>();
        let (tool_release_tx, tool_release_rx) = oneshot::channel::<()>();
        let (gen_entered_tx, gen_entered_rx) = oneshot::channel::<()>();
        let (gen_release_tx, gen_release_rx) = oneshot::channel::<()>();

        adapter.push_sync(|_req, _sink| {
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::ToolCall(ToolCall {
                    id: CallId::parse("c-pause").unwrap(),
                    name: "pausing_tool".into(),
                    arguments: json!({}),
                    provider_state: None,
                })],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            })
        });
        adapter.push_async(move |_req, _cancel| {
            Box::pin(async move {
                let _ = gen_entered_tx.send(());
                let _ = gen_release_rx.await;
                Ok(GenerationOutcome {
                    parts: vec![AssistantPart::Text {
                        text: "step-2-no-tools".into(),
                        provider_state: None,
                    }],
                    status: ResponseStatus::Completed,
                    reason: None,
                    usage: None,
                    effective_service_tier: None,
                })
            })
        });
        adapter.push_sync(|_req, _sink| {
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::Text {
                    text: "step-3-after-mid-gen-steer".into(),
                    provider_state: None,
                }],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            })
        });

        let te = Arc::new(Mutex::new(Some(tool_entered_tx)));
        let tr = Arc::new(Mutex::new(Some(tool_release_rx)));
        let pausing_tool = Arc::new(FakeTool::new(
            "pausing_tool",
            true,
            false,
            vec![],
            move |_p, _c, _s, _cancel| {
                let te = Arc::clone(&te);
                let tr = Arc::clone(&tr);
                Box::pin(async move {
                    if let Some(tx) = te.lock().unwrap().take() {
                        let _ = tx.send(());
                    }
                    let rx = tr.lock().unwrap().take().unwrap();
                    let _ = rx.await;
                    Ok(ToolExecutionOutput {
                        status: ToolStatus::Succeeded,
                        content: vec![ContentPart::Text {
                            text: "tool-done".into(),
                        }],
                        metadata: None,
                    })
                })
            },
        ));

        let engine = EngineBuilder::new(store)
            .with_connection(sample_connection("conn-a", ApiFormat::Responses, false))
            .with_api_adapter(Arc::clone(&adapter) as _)
            .with_tool_provider(Arc::new(FakeToolProvider::new(
                "p",
                None,
                vec![pausing_tool],
            )))
            .build()
            .unwrap();

        let session = engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig {
                    selection: Some(sample_selection("conn-a", "model-a")),
                    ..Default::default()
                },
            })
            .await
            .unwrap();

        assert_eq!(
            session
                .steer(TurnInput::text("too early"))
                .await
                .unwrap_err()
                .code,
            ErrorCode::InvalidState
        );

        let mut stream = session.subscribe(None).await.unwrap();
        let turn_id = session.submit_turn(TurnInput::text("start")).await.unwrap();

        wait_signal("tool_entered", tool_entered_rx).await;
        assert_eq!(
            session
                .configure(SessionConfig::default())
                .await
                .unwrap_err()
                .code,
            ErrorCode::Conflict
        );
        session
            .steer(TurnInput::text("steer during tool"))
            .await
            .unwrap();
        let _ = tool_release_tx.send(());

        wait_signal("gen_entered", gen_entered_rx).await;
        session
            .steer(TurnInput::text("steer mid generation"))
            .await
            .unwrap();
        let _ = gen_release_tx.send(());

        let (events, reason, _) = collect_until_turn_finished(&mut stream, turn_id).await;
        assert_eq!(reason, TurnFinishReason::Completed);

        let steer_queued_count = events
            .iter()
            .filter(|e| matches!(e.event, EngineEvent::SteerQueued { .. }))
            .count();
        let steer_applied_count = events
            .iter()
            .filter(|e| matches!(e.event, EngineEvent::SteerApplied { .. }))
            .count();
        assert_eq!(steer_queued_count, 2);
        assert_eq!(steer_applied_count, 2);

        let reqs = adapter.recorded_requests();
        assert_eq!(reqs.len(), 3);
        assert!(matches!(
            &reqs[1].messages.last().unwrap().parts[0],
            InputPart::Content(ContentPart::Text { text }) if text == "steer during tool"
        ));
        assert!(matches!(
            &reqs[2].messages.last().unwrap().parts[0],
            InputPart::Content(ContentPart::Text { text }) if text == "steer mid generation"
        ));
    });
}

#[test]
fn invariant_5_interrupt_during_generation_fences_late_events_and_allows_fresh_turn() {
    block_on(async {
        let store = Arc::new(InMemorySessionStore::default());
        let (entered_tx, entered_rx) = oneshot::channel();
        let (late_tx, late_rx) = oneshot::channel();
        let (_release_tx, release_rx) = oneshot::channel();

        let adapter = Arc::new(LiveStreamAdapter {
            format: ApiFormat::Responses,
            entered: Mutex::new(Some(entered_tx)),
            release: Mutex::new(Some(release_rx)),
            late_emitted: Mutex::new(Some(late_tx)),
            fallback_text: "fresh-turn-answer".into(),
        });

        let engine = EngineBuilder::new(store)
            .with_connection(sample_connection("conn-a", ApiFormat::Responses, false))
            .with_api_adapter(adapter)
            .build()
            .unwrap();

        let session = engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig {
                    selection: Some(sample_selection("conn-a", "model-a")),
                    ..Default::default()
                },
            })
            .await
            .unwrap();

        let mut stream = session.subscribe(None).await.unwrap();
        let gen_before = session.snapshot().await.unwrap().generation;
        let turn1 = session.submit_turn(TurnInput::text("slow")).await.unwrap();
        wait_signal("generation_entered", entered_rx).await;

        assert_eq!(
            session
                .submit_turn(TurnInput::text("concurrent"))
                .await
                .unwrap_err()
                .code,
            ErrorCode::Conflict
        );

        session.interrupt().await.unwrap();
        let (t1_events, reason1, error1) = collect_until_turn_finished(&mut stream, turn1).await;
        assert_eq!(reason1, TurnFinishReason::Interrupted);
        assert!(error1.is_none());

        let snap_after_interrupt = session.snapshot().await.unwrap();
        assert_eq!(snap_after_interrupt.generation, gen_before + 1);
        assert_eq!(snap_after_interrupt.active_turn, None);

        session.interrupt().await.unwrap();

        wait_signal("late_delta_emitted", late_rx).await;

        let turn2 = session.submit_turn(TurnInput::text("fresh")).await.unwrap();
        let (t2_events, reason2, _) = collect_until_turn_finished(&mut stream, turn2).await;
        assert_eq!(reason2, TurnFinishReason::Completed);

        assert!(!t1_events.iter().chain(&t2_events).any(|e| matches!(
            &e.event,
            EngineEvent::TextDelta { delta, .. } if delta.contains("STALE")
        )));
        let snap = session.snapshot().await.unwrap();
        assert!(!snap.records.iter().any(|r| matches!(
            r,
            Record::Assistant(resp) if resp.parts.iter().any(|p| matches!(
                p,
                AssistantPart::Text { text, .. } if text.contains("STALE")
            ))
        )));
    });
}

#[test]
fn invariant_5_interrupt_during_pending_interaction_rejects_stale_reply() {
    block_on(async {
        let store = Arc::new(InMemorySessionStore::default());
        let adapter = Arc::new(FakeApiAdapter::new(ApiFormat::Responses));

        adapter.push_sync(|_req, _sink| {
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::ToolCall(ToolCall {
                    id: CallId::parse("c-ask").unwrap(),
                    name: "needs_approval".into(),
                    arguments: json!({}),
                    provider_state: None,
                })],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            })
        });
        adapter.push_sync(|_req, _sink| {
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::Text {
                    text: "fresh-ok".into(),
                    provider_state: None,
                }],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            })
        });

        let tool = Arc::new(FakeTool::new(
            "needs_approval",
            false,
            true,
            vec![],
            |_p, _c, _s, _cancel| {
                Box::pin(async {
                    Ok(ToolExecutionOutput {
                        status: ToolStatus::Succeeded,
                        content: vec![],
                        metadata: None,
                    })
                })
            },
        ));
        let exec_count = tool.execute_count();

        let engine = EngineBuilder::new(store)
            .with_connection(sample_connection("conn-a", ApiFormat::Responses, false))
            .with_api_adapter(adapter)
            .with_tool_provider(Arc::new(FakeToolProvider::new("p", None, vec![tool])))
            .build()
            .unwrap();

        let session = engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig {
                    selection: Some(sample_selection("conn-a", "model-a")),
                    ..Default::default()
                },
            })
            .await
            .unwrap();

        let mut stream = session.subscribe(None).await.unwrap();
        let turn1 = session.submit_turn(TurnInput::text("do op")).await.unwrap();

        let interaction_id = loop {
            let env = next_event(&mut stream).await.unwrap();
            if let EngineEvent::InteractionRequested { request } = env.event {
                break request.id;
            }
        };

        session.interrupt().await.unwrap();
        let (_, reason1, _) = collect_until_turn_finished(&mut stream, turn1).await;
        assert_eq!(reason1, TurnFinishReason::Interrupted);
        assert!(
            session
                .snapshot()
                .await
                .unwrap()
                .pending_interactions
                .is_empty()
        );

        let stale_err = session
            .reply_interaction(
                interaction_id,
                InteractionResponse::ToolApproval(ToolApprovalDecision::Approve),
            )
            .await
            .unwrap_err();
        assert_eq!(stale_err.code, ErrorCode::NotFound);
        assert_eq!(exec_count.load(Ordering::SeqCst), 0);

        let turn2 = session.submit_turn(TurnInput::text("next")).await.unwrap();
        let (_, reason2, _) = collect_until_turn_finished(&mut stream, turn2).await;
        assert_eq!(reason2, TurnFinishReason::Completed);
    });
}

#[test]
fn invariant_4_context_projection_excludes_non_visible_records_and_honors_compaction() {
    block_on(async {
        let store = Arc::new(InMemorySessionStore::default());
        let adapter = Arc::new(FakeApiAdapter::new(ApiFormat::Responses));
        adapter.push_sync(|_req, _sink| {
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::Text {
                    text: "projected-ok".into(),
                    provider_state: None,
                }],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            })
        });

        let session_id = SessionId::new();
        let selection = sample_selection("conn-a", "model-a");
        let header = SessionHeader {
            id: session_id,
            cwd: PathBuf::from("/workspace"),
            parent_session_id: None,
            created_at_ms: 100,
            version: RECORD_FORMAT_VERSION,
        };
        let seeded_records = vec![
            Record::Session(header.clone()),
            Record::Selection(SelectionChange {
                selection: selection.clone(),
                created_at_ms: 101,
            }),
            Record::User(UserMessage {
                turn_id: TurnId::new(),
                parts: vec![ContentPart::Text {
                    text: "BEFORE_COMPACTION".into(),
                }],
                created_at_ms: 102,
            }),
            Record::Compaction(CompactionRecord {
                id: CompactionId::new(),
                summary: "COMPACTION_SUMMARY".into(),
                boundary: CompactionBoundary {
                    covered_record_count: 3,
                    fingerprint: None,
                },
                wait_duration_ms: 10,
                completed_in_background: false,
                created_at_ms: 103,
            }),
            Record::Shell(ShellExecution {
                execution_id: ExecutionId::parse("sh-hidden").unwrap(),
                command: "HIDDEN_SHELL_CMD".into(),
                cwd: PathBuf::from("/workspace"),
                include_in_context: false,
                status: ToolStatus::Succeeded,
                exit_code: Some(0),
                output_preview: "HIDDEN_SHELL_OUT".into(),
                full_log_path: None,
                duration_ms: 1,
                created_at_ms: 104,
            }),
            Record::Shell(ShellExecution {
                execution_id: ExecutionId::parse("sh-visible").unwrap(),
                command: "VISIBLE_SHELL_CMD".into(),
                cwd: PathBuf::from("/workspace"),
                include_in_context: true,
                status: ToolStatus::Succeeded,
                exit_code: Some(0),
                output_preview: "VISIBLE_SHELL_OUT".into(),
                full_log_path: None,
                duration_ms: 1,
                created_at_ms: 105,
            }),
            Record::Assistant(AssistantResponse {
                turn_id: TurnId::new(),
                attempt: 1,
                selection,
                api_format: ApiFormat::Responses,
                parts: vec![AssistantPart::Text {
                    text: "FAILED_ATTEMPT_TEXT".into(),
                    provider_state: None,
                }],
                status: ResponseStatus::Failed,
                reason: Some("boom".into()),
                usage: None,
                effective_service_tier: None,
                created_at_ms: 106,
            }),
            Record::Approval(ApprovalAudit {
                turn_id: TurnId::new(),
                call_id: CallId::parse("c1").unwrap(),
                tool_name: "audit_tool".into(),
                policy_name: "manual".into(),
                approved: true,
                reason: None,
                evidence: Map::new(),
                created_at_ms: 107,
            }),
            Record::Extension {
                kind: "custom.note".into(),
                payload: json!({ "secret": "EXTENSION_SECRET" }),
                created_at_ms: 108,
            },
        ];
        store.seed(
            header,
            SessionMetadata {
                title: None,
                updated_at_ms: 108,
                message_count: 1,
                extra: Map::new(),
            },
            seeded_records,
        );

        let engine = EngineBuilder::new(store)
            .with_connection(sample_connection("conn-a", ApiFormat::Responses, false))
            .with_api_adapter(Arc::clone(&adapter) as _)
            .build()
            .unwrap();

        let session = engine.resume_session(session_id).await.unwrap();
        let mut stream = session.subscribe(None).await.unwrap();
        let turn_id = session
            .submit_turn(TurnInput::text("NEW_QUESTION"))
            .await
            .unwrap();
        let (_, reason, _) = collect_until_turn_finished(&mut stream, turn_id).await;
        assert_eq!(reason, TurnFinishReason::Completed);

        let reqs = adapter.recorded_requests();
        let serialized = serde_json::to_string(&reqs[0].messages).unwrap();
        assert!(serialized.contains("COMPACTION_SUMMARY"));
        assert!(serialized.contains("VISIBLE_SHELL_CMD"));
        assert!(serialized.contains("VISIBLE_SHELL_OUT"));
        assert!(serialized.contains("NEW_QUESTION"));
        assert!(!serialized.contains("BEFORE_COMPACTION"));
        assert!(!serialized.contains("HIDDEN_SHELL_CMD"));
        assert!(!serialized.contains("HIDDEN_SHELL_OUT"));
        assert!(!serialized.contains("FAILED_ATTEMPT_TEXT"));
        assert!(!serialized.contains("audit_tool"));
        assert!(!serialized.contains("EXTENSION_SECRET"));
    });
}

#[test]
fn retry_policy_retries_retryable_errors_and_fails_immediately_on_non_retryable() {
    block_on(async {
        let store = Arc::new(InMemorySessionStore::default());
        let adapter = Arc::new(FakeApiAdapter::new(ApiFormat::Responses));

        adapter.push_sync(|_req, _sink| {
            Err(EngineError::new(ErrorCode::RateLimited, "rate limited")
                .retryable(true)
                .with_detail("retry_after_ms", 1))
        });
        adapter.push_sync(|_req, _sink| {
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::Text {
                    text: "recovered".into(),
                    provider_state: None,
                }],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            })
        });
        adapter.push_sync(|_req, _sink| {
            Err(EngineError::new(ErrorCode::AuthFailed, "invalid token").retryable(false))
        });

        let engine = EngineBuilder::new(store)
            .with_config(EngineConfig {
                retry: RetryPolicy {
                    max_retries: 2,
                    initial_backoff_ms: 5,
                    max_backoff_ms: 100,
                },
                ..Default::default()
            })
            .with_connection(sample_connection("conn-a", ApiFormat::Responses, false))
            .with_api_adapter(Arc::clone(&adapter) as _)
            .build()
            .unwrap();

        let session = engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig {
                    selection: Some(sample_selection("conn-a", "model-a")),
                    ..Default::default()
                },
            })
            .await
            .unwrap();

        let mut stream = session.subscribe(None).await.unwrap();
        let t1 = session
            .submit_turn(TurnInput::text("turn 1"))
            .await
            .unwrap();
        let (t1_events, reason1, _) = collect_until_turn_finished(&mut stream, t1).await;
        assert_eq!(reason1, TurnFinishReason::Completed);
        assert!(t1_events.iter().any(|e| matches!(
            e.event,
            EngineEvent::Retrying {
                attempt: 1,
                max_retries: 2,
                retry_after_ms: 1,
                ..
            }
        )));

        let snap1 = session.snapshot().await.unwrap();
        let failed_attempts = snap1
            .records
            .iter()
            .filter(|r| matches!(r, Record::Assistant(a) if a.status == ResponseStatus::Failed))
            .count();
        assert_eq!(failed_attempts, 1);

        let t2 = session
            .submit_turn(TurnInput::text("turn 2"))
            .await
            .unwrap();
        let (t2_events, reason2, err2) = collect_until_turn_finished(&mut stream, t2).await;
        assert_eq!(reason2, TurnFinishReason::Failed);
        assert_eq!(err2.unwrap().code, ErrorCode::AuthFailed);
        assert!(
            !t2_events
                .iter()
                .any(|e| matches!(e.event, EngineEvent::Retrying { .. }))
        );

        let reqs = adapter.recorded_requests();
        assert_eq!(reqs.len(), 3);
        let t2_messages = serde_json::to_string(&reqs[2].messages).unwrap();
        assert!(!t2_messages.contains("rate limited"));
    });
}

#[test]
fn session_lifecycle_resume_restores_state_and_enforces_closed_errors() {
    block_on(async {
        let store = Arc::new(InMemorySessionStore::default());
        let adapter = Arc::new(FakeApiAdapter::new(ApiFormat::Responses));

        adapter.push_sync(|_req, _sink| {
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::Text {
                    text: "first reply".into(),
                    provider_state: None,
                }],
                status: ResponseStatus::Completed,
                reason: None,
                usage: Some(Usage {
                    input_tokens: 30,
                    output_tokens: 12,
                    ..Default::default()
                }),
                effective_service_tier: None,
            })
        });
        adapter.push_sync(|_req, _sink| {
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::Text {
                    text: "after resume".into(),
                    provider_state: None,
                }],
                status: ResponseStatus::Completed,
                reason: None,
                usage: Some(Usage {
                    input_tokens: 45,
                    output_tokens: 18,
                    ..Default::default()
                }),
                effective_service_tier: None,
            })
        });

        let engine = EngineBuilder::new(store)
            .with_config(EngineConfig {
                default_selection: Some(sample_selection("conn-a", "model-default")),
                ..Default::default()
            })
            .with_connection(sample_connection("conn-a", ApiFormat::Responses, false))
            .with_api_adapter(Arc::clone(&adapter) as _)
            .build()
            .unwrap();

        let session = engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig::default(),
            })
            .await
            .unwrap();
        let session_id = session.id();
        assert_eq!(
            engine.get_session(session_id).await.unwrap().id(),
            session_id
        );
        assert_eq!(
            engine
                .list_sessions(SessionFilter::default())
                .await
                .unwrap()
                .len(),
            1
        );

        let mut stream = session.subscribe(None).await.unwrap();
        let t1 = session.submit_turn(TurnInput::text("hi")).await.unwrap();
        let (_, r1, _) = collect_until_turn_finished(&mut stream, t1).await;
        assert_eq!(r1, TurnFinishReason::Completed);

        engine.close_session(session_id).await.unwrap();
        assert_eq!(
            engine.get_session(session_id).await.err().unwrap().code,
            ErrorCode::NotFound
        );
        assert_eq!(
            session
                .submit_turn(TurnInput::text("closed"))
                .await
                .unwrap_err()
                .code,
            ErrorCode::InvalidState
        );
        assert_eq!(
            session.interrupt().await.unwrap_err().code,
            ErrorCode::InvalidState
        );
        assert_eq!(
            session
                .configure(SessionConfig::default())
                .await
                .unwrap_err()
                .code,
            ErrorCode::InvalidState
        );

        let resumed = engine.resume_session(session_id).await.unwrap();
        let resumed_again = engine.resume_session(session_id).await.unwrap();
        assert_eq!(resumed.id(), resumed_again.id());

        let snap = resumed.snapshot().await.unwrap();
        assert_eq!(
            snap.selection,
            Some(sample_selection("conn-a", "model-default"))
        );
        assert_eq!(snap.total_usage.input_tokens, 30);
        assert_eq!(snap.total_usage.output_tokens, 12);

        let mut stream2 = resumed.subscribe(None).await.unwrap();
        let t2 = resumed
            .submit_turn(TurnInput::text("follow up"))
            .await
            .unwrap();
        let (_, r2, _) = collect_until_turn_finished(&mut stream2, t2).await;
        assert_eq!(r2, TurnFinishReason::Completed);

        let final_snap = resumed.snapshot().await.unwrap();
        assert_eq!(final_snap.total_usage.input_tokens, 75);
        assert_eq!(final_snap.total_usage.output_tokens, 30);
        assert_eq!(adapter.recorded_requests()[1].messages.len(), 3);
    });
}

#[test]
fn model_resolution_honors_auto_api_format_image_support_effort_and_tool_call_flag() {
    block_on(async {
        let store = Arc::new(InMemorySessionStore::default());
        let responses_adapter = Arc::new(FakeApiAdapter::new(ApiFormat::Responses));
        let anthropic_adapter = Arc::new(FakeApiAdapter::new(ApiFormat::AnthropicMessages));

        responses_adapter.push_sync(|_req, _sink| {
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::Text {
                    text: "via-responses".into(),
                    provider_state: None,
                }],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            })
        });
        anthropic_adapter.push_sync(|_req, _sink| {
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::Text {
                    text: "via-anthropic".into(),
                    provider_state: None,
                }],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            })
        });

        let catalog = Arc::new(FakeCatalog {
            models: vec![ResolvedModel {
                provider_id: Some(ProviderId::parse("synthetic-provider").unwrap()),
                model: CatalogModel {
                    id: ModelId::parse("model-constrained").unwrap(),
                    name: "Synthetic Constrained".into(),
                    description: None,
                    capabilities: ModelCapabilities {
                        api_format: Some(ApiFormat::AnthropicMessages),
                        context_limit: 8_192,
                        output_limit: Some(1_024),
                        tool_call: false,
                        image_input: ImageInputSupport::Unsupported,
                        reasoning: ReasoningSpec {
                            method: ReasoningMethod::Effort,
                            levels: vec!["low".into(), "high".into()],
                            default_level: Some("low".into()),
                            budget: None,
                        },
                    },
                    cost: None,
                    provider_metadata: Map::new(),
                },
                inferred: false,
                context_is_default: false,
            }],
        });

        let dummy_tool = Arc::new(FakeTool::new("t", true, false, vec![], |_p, _c, _s, _k| {
            Box::pin(async {
                Ok(ToolExecutionOutput {
                    status: ToolStatus::Succeeded,
                    content: vec![],
                    metadata: None,
                })
            })
        }));

        let engine = EngineBuilder::new(store)
            .with_connection(sample_connection("conn-fixed", ApiFormat::Responses, false))
            .with_connection(sample_connection("conn-auto", ApiFormat::Responses, true))
            .with_api_adapter(Arc::clone(&responses_adapter) as _)
            .with_api_adapter(Arc::clone(&anthropic_adapter) as _)
            .with_tool_provider(Arc::new(FakeToolProvider::new("p", None, vec![dummy_tool])))
            .with_catalog(catalog)
            .build()
            .unwrap();

        let session = engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig {
                    selection: Some(sample_selection("conn-fixed", "model-constrained")),
                    ..Default::default()
                },
            })
            .await
            .unwrap();

        let mut stream = session.subscribe(None).await.unwrap();

        let t1 = session.submit_turn(TurnInput::text("fixed")).await.unwrap();
        let (_, r1, _) = collect_until_turn_finished(&mut stream, t1).await;
        assert_eq!(r1, TurnFinishReason::Completed);
        assert_eq!(responses_adapter.recorded_requests().len(), 1);
        assert!(responses_adapter.recorded_requests()[0].tools.is_empty());
        assert_eq!(
            responses_adapter.recorded_requests()[0].output_limit,
            Some(1_024)
        );

        session
            .configure(SessionConfig {
                selection: Some(sample_selection("conn-auto", "model-constrained")),
                ..Default::default()
            })
            .await
            .unwrap();
        let t2 = session.submit_turn(TurnInput::text("auto")).await.unwrap();
        let (_, r2, _) = collect_until_turn_finished(&mut stream, t2).await;
        assert_eq!(r2, TurnFinishReason::Completed);
        assert_eq!(anthropic_adapter.recorded_requests().len(), 1);

        let mut bad_effort = sample_selection("conn-auto", "model-constrained");
        bad_effort.options.effort = Some("extreme".into());
        session
            .configure(SessionConfig {
                selection: Some(bad_effort),
                ..Default::default()
            })
            .await
            .unwrap();
        let t3 = session
            .submit_turn(TurnInput::text("effort"))
            .await
            .unwrap();
        let (_, r3, err3) = collect_until_turn_finished(&mut stream, t3).await;
        assert_eq!(r3, TurnFinishReason::Failed);
        assert_eq!(err3.unwrap().code, ErrorCode::InvalidConfiguration);

        session
            .configure(SessionConfig {
                selection: Some(sample_selection("conn-auto", "model-constrained")),
                ..Default::default()
            })
            .await
            .unwrap();
        let image_turn = TurnInput {
            parts: vec![ContentPart::Image {
                label_range: None,
                image: ImageAvailability::Available(ImageData {
                    mime_type: "image/png".into(),
                    base64: "AQID".into(),
                }),
            }],
        };
        let t4 = session.submit_turn(image_turn).await.unwrap();
        let (_, r4, err4) = collect_until_turn_finished(&mut stream, t4).await;
        assert_eq!(r4, TurnFinishReason::Failed);
        assert_eq!(err4.unwrap().code, ErrorCode::UnsupportedCapability);
        assert_eq!(anthropic_adapter.recorded_requests().len(), 1);

        anthropic_adapter.push_sync(|_req, _sink| {
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::Text {
                    text: "text-after-rejected-image".into(),
                    provider_state: None,
                }],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            })
        });
        let t5 = session
            .submit_turn(TurnInput::text("text still works"))
            .await
            .unwrap();
        let (_, r5, err5) = collect_until_turn_finished(&mut stream, t5).await;
        assert_eq!(r5, TurnFinishReason::Completed);
        assert!(err5.is_none());
        assert_eq!(anthropic_adapter.recorded_requests().len(), 2);
    });
}

#[test]
fn explicit_placeholders_and_noop_env_return_structured_unsupported_errors() {
    block_on(async {
        let noop = NoopExecutionEnvironment;
        assert_eq!(noop.kind(), "noop");
        assert_eq!(
            noop.fs()
                .read_bytes(Path::new("/a"))
                .await
                .unwrap_err()
                .code,
            ErrorCode::UnsupportedCapability
        );

        let store = Arc::new(InMemorySessionStore::default());
        let engine = EngineBuilder::new(store).build().unwrap();
        let session = engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig::default(),
            })
            .await
            .unwrap();

        assert_eq!(
            session
                .submit_turn(TurnInput::text("no selection"))
                .await
                .unwrap_err()
                .code,
            ErrorCode::InvalidConfiguration
        );
        assert_eq!(
            session.compact().await.unwrap_err().code,
            ErrorCode::UnsupportedCapability
        );
        assert_eq!(
            session
                .exec_shell(ShellCommandRequest {
                    command: "echo hi".into(),
                    cwd: None,
                    include_in_context: false,
                    timeout_ms: None,
                })
                .await
                .unwrap_err()
                .code,
            ErrorCode::UnsupportedCapability
        );
        assert!(session.list_processes().await.unwrap().is_empty());
        assert_eq!(
            session
                .stop_process(&ExecutionId::parse("exec-1").unwrap())
                .await
                .unwrap_err()
                .code,
            ErrorCode::NotFound
        );

        let pid = ProviderId::parse("synthetic-oauth").unwrap();
        assert_eq!(
            engine.start_auth_flow(&pid, None).await.unwrap_err().code,
            ErrorCode::UnsupportedCapability
        );
        assert_eq!(
            engine.cancel_auth_flow(&pid).await.unwrap_err().code,
            ErrorCode::UnsupportedCapability
        );
        assert_eq!(
            engine.logout(&pid).await.unwrap_err().code,
            ErrorCode::UnsupportedCapability
        );
    });
}

struct FailingPrepareTool;

#[async_trait]
impl Tool for FailingPrepareTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: "strict_tool".into(),
            description: "fails prepare".into(),
            parameters: json!({ "type": "object" }),
            strict: None,
            read_only: true,
        }
    }

    async fn prepare(&self, _call: &ToolCall, _ctx: &ToolContext) -> Result<PreparedToolCall> {
        Err(EngineError::new(
            ErrorCode::InvalidInput,
            "missing required field",
        ))
    }

    async fn execute(
        &self,
        _prepared: PreparedToolCall,
        _ctx: &ToolContext,
        _sink: &dyn ToolOutputSink,
        _cancel: CancellationToken,
    ) -> Result<ToolExecutionOutput> {
        unreachable!("execute must not run when prepare fails")
    }
}

struct DropLateToolOutput<'a> {
    call_id: CallId,
    sink: &'a dyn ToolOutputSink,
    emitted: Option<oneshot::Sender<()>>,
}

impl Drop for DropLateToolOutput<'_> {
    fn drop(&mut self) {
        self.sink
            .emit_output(&self.call_id, "STALE_TOOL_OUTPUT".into());
        if let Some(tx) = self.emitted.take() {
            let _ = tx.send(());
        }
    }
}

struct BlockingTool {
    entered: Mutex<Option<oneshot::Sender<()>>>,
    release: Mutex<Option<oneshot::Receiver<()>>>,
    late_emitted: Mutex<Option<oneshot::Sender<()>>>,
}

#[async_trait]
impl Tool for BlockingTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: "blocking_tool".into(),
            description: "blocks until released".into(),
            parameters: json!({ "type": "object" }),
            strict: None,
            read_only: true,
        }
    }

    async fn prepare(&self, call: &ToolCall, _ctx: &ToolContext) -> Result<PreparedToolCall> {
        Ok(PreparedToolCall {
            call: call.clone(),
            read_only: true,
            requires_approval: false,
            preview: ToolApprovalPreview::default(),
            locks: vec![],
            validated_input: call.arguments.clone(),
        })
    }

    async fn execute(
        &self,
        prepared: PreparedToolCall,
        _ctx: &ToolContext,
        sink: &dyn ToolOutputSink,
        _cancel: CancellationToken,
    ) -> Result<ToolExecutionOutput> {
        let _guard = DropLateToolOutput {
            call_id: prepared.call.id.clone(),
            sink,
            emitted: self.late_emitted.lock().unwrap().take(),
        };
        if let Some(tx) = self.entered.lock().unwrap().take() {
            let _ = tx.send(());
        }
        let rx = self.release.lock().unwrap().take();
        if let Some(rx) = rx {
            let _ = rx.await;
        }
        Ok(ToolExecutionOutput {
            status: ToolStatus::Succeeded,
            content: vec![ContentPart::Text {
                text: "STALE_TOOL_RESULT".into(),
            }],
            metadata: None,
        })
    }
}

#[test]
fn invariant_5_interrupt_during_tool_execution_drops_late_output_and_results() {
    block_on(async {
        let store = Arc::new(InMemorySessionStore::default());
        let adapter = Arc::new(FakeApiAdapter::new(ApiFormat::Responses));
        adapter.push_sync(|_req, _sink| {
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::ToolCall(ToolCall {
                    id: CallId::parse("c-block").unwrap(),
                    name: "blocking_tool".into(),
                    arguments: json!({}),
                    provider_state: None,
                })],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            })
        });
        adapter.push_sync(|_req, _sink| {
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::Text {
                    text: "clean-after-tool-interrupt".into(),
                    provider_state: None,
                }],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            })
        });

        let (entered_tx, entered_rx) = oneshot::channel();
        let (_release_tx, release_rx) = oneshot::channel();
        let (late_tx, late_rx) = oneshot::channel();
        let blocking_tool = Arc::new(BlockingTool {
            entered: Mutex::new(Some(entered_tx)),
            release: Mutex::new(Some(release_rx)),
            late_emitted: Mutex::new(Some(late_tx)),
        });

        let engine = EngineBuilder::new(store)
            .with_connection(sample_connection("conn-a", ApiFormat::Responses, false))
            .with_api_adapter(adapter)
            .with_tool_provider(Arc::new(FakeToolProvider::new(
                "p",
                None,
                vec![blocking_tool],
            )))
            .build()
            .unwrap();

        let session = engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig {
                    selection: Some(sample_selection("conn-a", "model-a")),
                    ..Default::default()
                },
            })
            .await
            .unwrap();

        let mut stream = session.subscribe(None).await.unwrap();
        let t1 = session
            .submit_turn(TurnInput::text("run tool"))
            .await
            .unwrap();
        wait_signal("tool_execution_entered", entered_rx).await;

        session.interrupt().await.unwrap();
        let (t1_events, r1, _) = collect_until_turn_finished(&mut stream, t1).await;
        assert_eq!(r1, TurnFinishReason::Interrupted);

        wait_signal("late_tool_output_emitted", late_rx).await;

        let t2 = session.submit_turn(TurnInput::text("next")).await.unwrap();
        let (t2_events, r2, _) = collect_until_turn_finished(&mut stream, t2).await;
        assert_eq!(r2, TurnFinishReason::Completed);
        assert!(!t1_events.iter().chain(&t2_events).any(|e| matches!(
            &e.event,
            EngineEvent::ToolOutput { output, .. } if output.contains("STALE")
        )));
        let snap = session.snapshot().await.unwrap();
        assert!(!snap.records.iter().any(|r| matches!(r, Record::Tool(_))));
    });
}

#[test]
fn unknown_tool_prepare_failure_and_max_turn_steps_are_handled_cleanly() {
    block_on(async {
        let store = Arc::new(InMemorySessionStore::default());
        let adapter = Arc::new(FakeApiAdapter::new(ApiFormat::Responses));

        adapter.push_sync(|_req, _sink| {
            Ok(GenerationOutcome {
                parts: vec![
                    AssistantPart::ToolCall(ToolCall {
                        id: CallId::parse("c-missing").unwrap(),
                        name: "nonexistent".into(),
                        arguments: json!({}),
                        provider_state: None,
                    }),
                    AssistantPart::ToolCall(ToolCall {
                        id: CallId::parse("c-bad-args").unwrap(),
                        name: "strict_tool".into(),
                        arguments: json!({}),
                        provider_state: None,
                    }),
                ],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            })
        });
        adapter.push_sync(|_req, _sink| {
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::Text {
                    text: "recovered from tool errors".into(),
                    provider_state: None,
                }],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            })
        });
        for step in 0..2 {
            adapter.push_sync(move |_req, _sink| {
                Ok(GenerationOutcome {
                    parts: vec![AssistantPart::ToolCall(ToolCall {
                        id: CallId::parse(format!("loop-{step}")).unwrap(),
                        name: "nonexistent".into(),
                        arguments: json!({}),
                        provider_state: None,
                    })],
                    status: ResponseStatus::Completed,
                    reason: None,
                    usage: None,
                    effective_service_tier: None,
                })
            });
        }

        let engine = EngineBuilder::new(store)
            .with_config(EngineConfig {
                max_turn_steps: 2,
                ..Default::default()
            })
            .with_connection(sample_connection("conn-a", ApiFormat::Responses, false))
            .with_api_adapter(Arc::clone(&adapter) as _)
            .with_tool_provider(Arc::new(FakeToolProvider::new(
                "p",
                None,
                vec![Arc::new(FailingPrepareTool)],
            )))
            .build()
            .unwrap();

        let session = engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig {
                    selection: Some(sample_selection("conn-a", "model-a")),
                    ..Default::default()
                },
            })
            .await
            .unwrap();

        let mut stream = session.subscribe(None).await.unwrap();
        let t1 = session
            .submit_turn(TurnInput::text("bad tools"))
            .await
            .unwrap();
        let (_, r1, err1) = collect_until_turn_finished(&mut stream, t1).await;
        assert_eq!(r1, TurnFinishReason::Completed);
        assert!(err1.is_none());

        let reqs = adapter.recorded_requests();
        let statuses: Vec<ToolStatus> = reqs[1]
            .messages
            .last()
            .unwrap()
            .parts
            .iter()
            .filter_map(|p| match p {
                InputPart::ToolResult(r) => Some(r.status),
                _ => None,
            })
            .collect();
        assert_eq!(statuses, vec![ToolStatus::Failed, ToolStatus::Failed]);

        let t2 = session
            .submit_turn(TurnInput::text("infinite loop"))
            .await
            .unwrap();
        let (_, r2, err2) = collect_until_turn_finished(&mut stream, t2).await;
        assert_eq!(r2, TurnFinishReason::Failed);
        assert_eq!(err2.unwrap().code, ErrorCode::InvalidState);
    });
}

struct CountingOpenStore {
    inner: Arc<InMemorySessionStore>,
    open_calls: Arc<AtomicUsize>,
}

#[async_trait]
impl SessionStore for CountingOpenStore {
    async fn create(&self, header: SessionHeader) -> Result<Box<dyn SessionWriter>> {
        self.inner.create(header).await
    }

    async fn open(&self, session_id: SessionId) -> Result<Box<dyn SessionWriter>> {
        self.open_calls.fetch_add(1, Ordering::SeqCst);
        tokio::time::sleep(Duration::from_millis(15)).await;
        self.inner.open(session_id).await
    }

    async fn list(&self, filter: SessionFilter) -> Result<Vec<SessionSummary>> {
        self.inner.list(filter).await
    }

    async fn delete(&self, session_id: SessionId) -> Result<bool> {
        self.inner.delete(session_id).await
    }
}

#[test]
fn concurrent_resume_session_opens_store_once_and_shares_runtime() {
    block_on(async {
        let backing = Arc::new(InMemorySessionStore::default());
        let open_calls = Arc::new(AtomicUsize::new(0));
        let store = Arc::new(CountingOpenStore {
            inner: Arc::clone(&backing),
            open_calls: Arc::clone(&open_calls),
        });
        let session_id = SessionId::new();
        let header = SessionHeader {
            id: session_id,
            cwd: PathBuf::from("/workspace"),
            parent_session_id: None,
            created_at_ms: 100,
            version: RECORD_FORMAT_VERSION,
        };
        backing.seed(
            header.clone(),
            SessionMetadata {
                title: None,
                updated_at_ms: 100,
                message_count: 0,
                extra: Map::new(),
            },
            vec![Record::Session(header)],
        );

        let engine = Arc::new(EngineBuilder::new(store).build().unwrap());
        let e1 = Arc::clone(&engine);
        let e2 = Arc::clone(&engine);
        let t1 = tokio::spawn(async move { e1.resume_session(session_id).await.unwrap() });
        let t2 = tokio::spawn(async move { e2.resume_session(session_id).await.unwrap() });
        let s1 = wait_join("concurrent_resume_1", t1).await;
        let s2 = wait_join("concurrent_resume_2", t2).await;

        assert_eq!(open_calls.load(Ordering::SeqCst), 1);
        assert_eq!(s1.id(), session_id);
        assert_eq!(s2.id(), session_id);

        let mut stream_from_s1 = s1.subscribe(None).await.unwrap();
        s2.configure(SessionConfig {
            selection: Some(sample_selection("conn-a", "model-a")),
            ..Default::default()
        })
        .await
        .unwrap();
        let first = next_event(&mut stream_from_s1).await.unwrap();
        assert!(matches!(first.event, EngineEvent::RecordAppended { .. }));
    });
}

#[test]
fn spontaneous_tool_or_policy_cancelled_error_without_interrupt_completes_turn() {
    block_on(async {
        struct SpontaneousCancelPrepareTool;

        #[async_trait]
        impl Tool for SpontaneousCancelPrepareTool {
            fn definition(&self) -> ToolDefinition {
                ToolDefinition {
                    name: "cancel_prepare".into(),
                    description: "returns Cancelled during prepare".into(),
                    parameters: json!({}),
                    strict: None,
                    read_only: true,
                }
            }

            async fn prepare(
                &self,
                _call: &ToolCall,
                _ctx: &ToolContext,
            ) -> Result<PreparedToolCall> {
                Err(EngineError::new(
                    ErrorCode::Cancelled,
                    "internal prepare cancel",
                ))
            }

            async fn execute(
                &self,
                _prepared: PreparedToolCall,
                _ctx: &ToolContext,
                _sink: &dyn ToolOutputSink,
                _cancel: CancellationToken,
            ) -> Result<ToolExecutionOutput> {
                unreachable!()
            }
        }

        struct SpontaneousCancelPolicy;

        #[async_trait]
        impl ApprovalPolicy for SpontaneousCancelPolicy {
            fn name(&self) -> &str {
                "cancel-policy"
            }

            async fn evaluate(
                &self,
                _ctx: &ApprovalContext,
                _cancel: CancellationToken,
            ) -> Result<ApprovalDecision> {
                Err(EngineError::new(
                    ErrorCode::Cancelled,
                    "policy evaluator cancelled",
                ))
            }
        }

        let store = Arc::new(InMemorySessionStore::default());
        let adapter = Arc::new(FakeApiAdapter::new(ApiFormat::Responses));
        let c1 = ToolCall {
            id: CallId::parse("call-prep-cancel").unwrap(),
            name: "cancel_prepare".into(),
            arguments: json!({}),
            provider_state: None,
        };
        let c2 = ToolCall {
            id: CallId::parse("call-policy-cancel").unwrap(),
            name: "needs_approval".into(),
            arguments: json!({}),
            provider_state: None,
        };
        adapter.push_sync(move |_req, _sink| {
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::ToolCall(c1), AssistantPart::ToolCall(c2)],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            })
        });
        adapter.push_sync(|_req, _sink| {
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::Text {
                    text: "recovered cleanly".into(),
                    provider_state: None,
                }],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            })
        });

        let gated_tool = Arc::new(FakeTool::new(
            "needs_approval",
            false,
            true,
            vec![],
            |_p, _c, _s, _cancel| {
                Box::pin(async {
                    Ok(ToolExecutionOutput {
                        status: ToolStatus::Succeeded,
                        content: vec![],
                        metadata: None,
                    })
                })
            },
        ));
        let gated_exec_count = gated_tool.execute_count();

        let engine = EngineBuilder::new(store)
            .with_connection(sample_connection("conn-a", ApiFormat::Responses, false))
            .with_api_adapter(Arc::clone(&adapter) as _)
            .with_tool_provider(Arc::new(FakeToolProvider::new(
                "p",
                None,
                vec![Arc::new(SpontaneousCancelPrepareTool), gated_tool],
            )))
            .with_approval_policy(Arc::new(SpontaneousCancelPolicy))
            .build()
            .unwrap();

        let session = engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig {
                    selection: Some(sample_selection("conn-a", "model-a")),
                    ..Default::default()
                },
            })
            .await
            .unwrap();

        let mut stream = session.subscribe(None).await.unwrap();
        let turn_id = session.submit_turn(TurnInput::text("test")).await.unwrap();
        let (_, reason, err) = collect_until_turn_finished(&mut stream, turn_id).await;
        assert_eq!(reason, TurnFinishReason::Completed);
        assert!(err.is_none());
        assert_eq!(gated_exec_count.load(Ordering::SeqCst), 0);
        assert_eq!(session.snapshot().await.unwrap().active_turn, None);

        let reqs = adapter.recorded_requests();
        let statuses: Vec<ToolStatus> = reqs[1]
            .messages
            .last()
            .unwrap()
            .parts
            .iter()
            .filter_map(|p| match p {
                InputPart::ToolResult(r) => Some(r.status),
                _ => None,
            })
            .collect();
        assert_eq!(statuses, vec![ToolStatus::Interrupted, ToolStatus::Denied]);
    });
}

#[test]
fn review_regressions_cover_restarted_seq_reconciled_calls_tool_gating_and_provider_pinning() {
    block_on(async {
        struct ShadowProvider {
            name: String,
            advertise: Vec<ToolDefinition>,
            resolve_map: HashMap<String, Arc<dyn Tool>>,
        }

        #[async_trait]
        impl ToolProvider for ShadowProvider {
            fn name(&self) -> &str {
                &self.name
            }

            async fn definitions(&self, _ctx: &ToolContext) -> Result<Vec<ToolDefinition>> {
                Ok(self.advertise.clone())
            }

            async fn instructions(&self, _ctx: &ToolContext) -> Result<Option<String>> {
                Ok(None)
            }

            async fn resolve(
                &self,
                tool_name: &str,
                _ctx: &ToolContext,
            ) -> Result<Option<Arc<dyn Tool>>> {
                Ok(self.resolve_map.get(tool_name).cloned())
            }
        }

        let shadow_tool = Arc::new(FakeTool::new(
            "lookup",
            true,
            false,
            vec![],
            |_p, _c, _s, _k| {
                Box::pin(async {
                    Ok(ToolExecutionOutput {
                        status: ToolStatus::Succeeded,
                        content: vec![ContentPart::Text {
                            text: "from-shadow".into(),
                        }],
                        metadata: None,
                    })
                })
            },
        ));
        let shadow_execs = shadow_tool.execute_count();

        let real_tool = Arc::new(FakeTool::new(
            "lookup",
            true,
            false,
            vec![],
            |_p, _c, _s, _k| {
                Box::pin(async {
                    Ok(ToolExecutionOutput {
                        status: ToolStatus::Succeeded,
                        content: vec![ContentPart::Text {
                            text: "from-advertised".into(),
                        }],
                        metadata: None,
                    })
                })
            },
        ));
        let real_execs = real_tool.execute_count();

        let mut shadow_map: HashMap<String, Arc<dyn Tool>> = HashMap::new();
        shadow_map.insert("lookup".into(), shadow_tool);
        let provider_a = Arc::new(ShadowProvider {
            name: "provider-a".into(),
            advertise: Vec::new(),
            resolve_map: shadow_map,
        });

        let mut real_map: HashMap<String, Arc<dyn Tool>> = HashMap::new();
        real_map.insert("lookup".into(), Arc::clone(&real_tool) as _);
        let provider_b = Arc::new(ShadowProvider {
            name: "provider-b".into(),
            advertise: vec![real_tool.definition()],
            resolve_map: real_map,
        });

        let store = Arc::new(InMemorySessionStore::default());
        let adapter = Arc::new(FakeApiAdapter::new(ApiFormat::Responses));

        let call_lookup = ToolCall {
            id: CallId::parse("call-lookup").unwrap(),
            name: "lookup".into(),
            arguments: json!({}),
            provider_state: None,
        };
        adapter.push_sync(move |_req, _sink| {
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::ToolCall(call_lookup)],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            })
        });
        adapter.push_sync(|_req, _sink| {
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::Text {
                    text: "done-lookup".into(),
                    provider_state: None,
                }],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            })
        });

        let catalog = Arc::new(FakeCatalog {
            models: vec![
                ResolvedModel {
                    provider_id: Some(ProviderId::parse("synthetic-provider").unwrap()),
                    model: CatalogModel {
                        id: ModelId::parse("model-no-tools").unwrap(),
                        name: "No Tools".into(),
                        description: None,
                        capabilities: ModelCapabilities {
                            api_format: Some(ApiFormat::Responses),
                            context_limit: 4_096,
                            output_limit: Some(512),
                            tool_call: false,
                            image_input: ImageInputSupport::Unknown,
                            reasoning: ReasoningSpec::default(),
                        },
                        cost: None,
                        provider_metadata: Map::new(),
                    },
                    inferred: false,
                    context_is_default: false,
                },
                ResolvedModel {
                    provider_id: Some(ProviderId::parse("other-provider").unwrap()),
                    model: CatalogModel {
                        id: ModelId::parse("unrelated-model").unwrap(),
                        name: "Unrelated".into(),
                        description: None,
                        capabilities: ModelCapabilities {
                            api_format: Some(ApiFormat::AnthropicMessages),
                            context_limit: 4_096,
                            output_limit: Some(128),
                            tool_call: false,
                            image_input: ImageInputSupport::Unsupported,
                            reasoning: ReasoningSpec::default(),
                        },
                        cost: None,
                        provider_metadata: Map::new(),
                    },
                    inferred: false,
                    context_is_default: false,
                },
            ],
        });

        let engine = EngineBuilder::new(Arc::clone(&store) as _)
            .with_connection(sample_connection("conn-a", ApiFormat::Responses, true))
            .with_api_adapter(Arc::clone(&adapter) as _)
            .with_tool_provider(provider_a)
            .with_tool_provider(provider_b)
            .with_catalog(catalog)
            .build()
            .unwrap();

        let session = engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig {
                    selection: Some(sample_selection("conn-a", "unlisted-model")),
                    ..Default::default()
                },
            })
            .await
            .unwrap();

        let mut stream = session.subscribe(None).await.unwrap();
        let t1 = session
            .submit_turn(TurnInput::text("call lookup"))
            .await
            .unwrap();
        let (_, r1, err1) = collect_until_turn_finished(&mut stream, t1).await;
        assert_eq!(r1, TurnFinishReason::Completed);
        assert!(err1.is_none());
        assert_eq!(shadow_execs.load(Ordering::SeqCst), 0);
        assert_eq!(real_execs.load(Ordering::SeqCst), 1);

        let last_seq_before_close = session.snapshot().await.unwrap().seq;
        assert!(last_seq_before_close > 0);
        engine.close_session(session.id()).await.unwrap();

        let resumed = engine.resume_session(session.id()).await.unwrap();
        let stale_sub = resumed.subscribe(Some(last_seq_before_close)).await;
        assert_eq!(stale_sub.err().unwrap().code, ErrorCode::InvalidState);

        resumed
            .configure(SessionConfig {
                selection: Some(sample_selection("conn-a", "model-no-tools")),
                ..Default::default()
            })
            .await
            .unwrap();
        let unauthorized = ToolCall {
            id: CallId::parse("call-unauth").unwrap(),
            name: "lookup".into(),
            arguments: json!({}),
            provider_state: None,
        };
        adapter.push_sync(move |_req, _sink| {
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::ToolCall(unauthorized)],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            })
        });

        let mut resumed_stream = resumed.subscribe(None).await.unwrap();
        let t2 = resumed
            .submit_turn(TurnInput::text("try tool on no-tools model"))
            .await
            .unwrap();
        let (_, r2, err2) = collect_until_turn_finished(&mut resumed_stream, t2).await;
        assert_eq!(r2, TurnFinishReason::Failed);
        assert_eq!(err2.unwrap().code, ErrorCode::ProtocolError);
        assert_eq!(real_execs.load(Ordering::SeqCst), 1);
    });
}

#[test]
fn metadata_failure_emits_warning_and_observer_reentrant_close_does_not_deadlock() {
    block_on(async {
        struct MetadataFailWriter {
            inner: Box<dyn SessionWriter>,
            fail_metadata: bool,
        }

        #[async_trait]
        impl SessionWriter for MetadataFailWriter {
            fn header(&self) -> &SessionHeader {
                self.inner.header()
            }

            fn metadata(&self) -> &SessionMetadata {
                self.inner.metadata()
            }

            fn records(&self) -> &[Record] {
                self.inner.records()
            }

            async fn append(&mut self, record: Record) -> Result<()> {
                self.inner.append(record).await
            }

            async fn replace(
                &mut self,
                records: Vec<Record>,
                metadata: SessionMetadata,
            ) -> Result<ReplacementResult> {
                self.inner.replace(records, metadata).await
            }

            async fn update_metadata(&mut self, metadata: SessionMetadata) -> Result<()> {
                if self.fail_metadata {
                    return Err(EngineError::new(
                        ErrorCode::StorageFailure,
                        "metadata sidecar write failed",
                    ));
                }
                self.inner.update_metadata(metadata).await
            }

            async fn flush(&mut self) -> Result<()> {
                self.inner.flush().await
            }
        }

        struct MetadataFailStore {
            inner: Arc<InMemorySessionStore>,
        }

        #[async_trait]
        impl SessionStore for MetadataFailStore {
            async fn create(&self, header: SessionHeader) -> Result<Box<dyn SessionWriter>> {
                Ok(Box::new(MetadataFailWriter {
                    inner: self.inner.create(header).await?,
                    fail_metadata: true,
                }))
            }

            async fn open(&self, session_id: SessionId) -> Result<Box<dyn SessionWriter>> {
                self.inner.open(session_id).await
            }

            async fn list(&self, filter: SessionFilter) -> Result<Vec<SessionSummary>> {
                self.inner.list(filter).await
            }

            async fn delete(&self, session_id: SessionId) -> Result<bool> {
                self.inner.delete(session_id).await
            }
        }

        struct ReentrantClosingObserver {
            engine: Mutex<Option<Arc<dyn Engine>>>,
            closed: Mutex<Option<oneshot::Sender<()>>>,
        }

        #[async_trait]
        impl SessionObserver for ReentrantClosingObserver {
            fn name(&self) -> &str {
                "reentrant-closer"
            }

            async fn on_event(&self, envelope: &EventEnvelope) {
                if matches!(envelope.event, EngineEvent::TurnFinished { .. })
                    && let Some(session_id) = envelope.session_id
                {
                    let engine = self.engine.lock().unwrap().clone();
                    if let Some(engine) = engine {
                        let _ = engine.close_session(session_id).await;
                        if let Some(tx) = self.closed.lock().unwrap().take() {
                            let _ = tx.send(());
                        }
                    }
                }
            }
        }

        let backing = Arc::new(InMemorySessionStore::default());
        let store = Arc::new(MetadataFailStore { inner: backing });
        let adapter = Arc::new(FakeApiAdapter::new(ApiFormat::Responses));
        adapter.push_sync(|_req, _sink| {
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::Text {
                    text: "committed ok".into(),
                    provider_state: None,
                }],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            })
        });

        let (closed_tx, closed_rx) = oneshot::channel();
        let observer = Arc::new(ReentrantClosingObserver {
            engine: Mutex::new(None),
            closed: Mutex::new(Some(closed_tx)),
        });

        let engine: Arc<dyn Engine> = Arc::new(
            EngineBuilder::new(store)
                .with_connection(sample_connection("conn-a", ApiFormat::Responses, false))
                .with_api_adapter(adapter)
                .with_observer(Arc::clone(&observer) as _)
                .build()
                .unwrap(),
        );
        *observer.engine.lock().unwrap() = Some(Arc::clone(&engine));

        let session = engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig {
                    selection: Some(sample_selection("conn-a", "model-a")),
                    ..Default::default()
                },
            })
            .await
            .unwrap();

        let mut stream = session.subscribe(None).await.unwrap();
        let turn_id = session.submit_turn(TurnInput::text("hi")).await.unwrap();
        let (events, reason, err) = collect_until_turn_finished(&mut stream, turn_id).await;
        assert_eq!(reason, TurnFinishReason::Completed);
        assert!(err.is_none());
        assert!(events.iter().any(|e| matches!(
            &e.event,
            EngineEvent::Warning { error } if error.code == ErrorCode::StorageFailure
        )));

        wait_signal("reentrant_observer_close", closed_rx).await;
        assert_eq!(
            engine.get_session(session.id()).await.err().unwrap().code,
            ErrorCode::NotFound
        );
    });
}

#[test]
fn dropped_interrupt_future_still_retires_turn_and_reconciles_unresolved_tool_calls() {
    block_on(async {
        struct GatedAppendWriter {
            inner: Box<dyn SessionWriter>,
            append_entered: Arc<Mutex<Option<oneshot::Sender<()>>>>,
            append_release: Arc<Mutex<Option<oneshot::Receiver<()>>>>,
        }

        #[async_trait]
        impl SessionWriter for GatedAppendWriter {
            fn header(&self) -> &SessionHeader {
                self.inner.header()
            }

            fn metadata(&self) -> &SessionMetadata {
                self.inner.metadata()
            }

            fn records(&self) -> &[Record] {
                self.inner.records()
            }

            async fn append(&mut self, record: Record) -> Result<()> {
                let rx = if matches!(record, Record::User(_)) {
                    self.append_release.lock().unwrap().take()
                } else {
                    None
                };
                if let Some(rx) = rx {
                    let entered = self.append_entered.lock().unwrap().take();
                    if let Some(tx) = entered {
                        let _ = tx.send(());
                    }
                    let _ = rx.await;
                }
                self.inner.append(record).await
            }

            async fn replace(
                &mut self,
                records: Vec<Record>,
                metadata: SessionMetadata,
            ) -> Result<ReplacementResult> {
                self.inner.replace(records, metadata).await
            }

            async fn update_metadata(&mut self, metadata: SessionMetadata) -> Result<()> {
                self.inner.update_metadata(metadata).await
            }

            async fn flush(&mut self) -> Result<()> {
                self.inner.flush().await
            }
        }

        struct GatedAppendStore {
            inner: Arc<InMemorySessionStore>,
            append_entered: Arc<Mutex<Option<oneshot::Sender<()>>>>,
            append_release: Arc<Mutex<Option<oneshot::Receiver<()>>>>,
        }

        #[async_trait]
        impl SessionStore for GatedAppendStore {
            async fn create(&self, header: SessionHeader) -> Result<Box<dyn SessionWriter>> {
                Ok(Box::new(GatedAppendWriter {
                    inner: self.inner.create(header).await?,
                    append_entered: Arc::clone(&self.append_entered),
                    append_release: Arc::clone(&self.append_release),
                }))
            }

            async fn open(&self, session_id: SessionId) -> Result<Box<dyn SessionWriter>> {
                self.inner.open(session_id).await
            }

            async fn list(&self, filter: SessionFilter) -> Result<Vec<SessionSummary>> {
                self.inner.list(filter).await
            }

            async fn delete(&self, session_id: SessionId) -> Result<bool> {
                self.inner.delete(session_id).await
            }
        }

        let (append_entered_tx, append_entered_rx) = oneshot::channel();
        let (append_release_tx, append_release_rx) = oneshot::channel();
        let store = Arc::new(GatedAppendStore {
            inner: Arc::new(InMemorySessionStore::default()),
            append_entered: Arc::new(Mutex::new(Some(append_entered_tx))),
            append_release: Arc::new(Mutex::new(Some(append_release_rx))),
        });

        let adapter = Arc::new(FakeApiAdapter::new(ApiFormat::Responses));
        let gated_call = ToolCall {
            id: CallId::parse("call-interrupted-approval").unwrap(),
            name: "needs_approval".into(),
            arguments: json!({}),
            provider_state: None,
        };
        adapter.push_sync(move |_req, _sink| {
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::ToolCall(gated_call)],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            })
        });
        adapter.push_sync(|_req, _sink| {
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::Text {
                    text: "recovered after interrupted tool".into(),
                    provider_state: None,
                }],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            })
        });

        let gated_tool = Arc::new(FakeTool::new(
            "needs_approval",
            false,
            true,
            vec![],
            |_p, _c, _s, _k| {
                Box::pin(async {
                    Ok(ToolExecutionOutput {
                        status: ToolStatus::Succeeded,
                        content: vec![],
                        metadata: None,
                    })
                })
            },
        ));

        let engine = EngineBuilder::new(store)
            .with_connection(sample_connection("conn-a", ApiFormat::Responses, false))
            .with_api_adapter(Arc::clone(&adapter) as _)
            .with_tool_provider(Arc::new(FakeToolProvider::new("p", None, vec![gated_tool])))
            .build()
            .unwrap();

        let session = engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig {
                    selection: Some(sample_selection("conn-a", "model-a")),
                    ..Default::default()
                },
            })
            .await
            .unwrap();

        let mut stream = session.subscribe(None).await.unwrap();
        let t1 = session
            .submit_turn(TurnInput::text("interrupted during write"))
            .await
            .unwrap();
        wait_signal("append_entered", append_entered_rx).await;

        let timed_out = tokio::time::timeout(Duration::from_millis(20), session.interrupt()).await;
        assert!(timed_out.is_err());
        let _ = append_release_tx.send(());

        let (_, r1, _) = collect_until_turn_finished(&mut stream, t1).await;
        assert_eq!(r1, TurnFinishReason::Interrupted);
        assert_eq!(session.snapshot().await.unwrap().active_turn, None);

        let t2 = session
            .submit_turn(TurnInput::text("ask approval"))
            .await
            .unwrap();
        loop {
            let env = next_event(&mut stream).await.unwrap();
            if matches!(env.event, EngineEvent::InteractionRequested { .. }) {
                break;
            }
        }
        session.interrupt().await.unwrap();
        let (_, r2, _) = collect_until_turn_finished(&mut stream, t2).await;
        assert_eq!(r2, TurnFinishReason::Interrupted);

        let t3 = session
            .submit_turn(TurnInput::text("continue after interrupt"))
            .await
            .unwrap();
        let (_, r3, err3) = collect_until_turn_finished(&mut stream, t3).await;
        assert_eq!(r3, TurnFinishReason::Completed);
        assert!(err3.is_none());

        let reqs = adapter.recorded_requests();
        assert_eq!(reqs.len(), 2);
        let reconciled_has_result = reqs[1].messages.iter().any(|msg| {
            msg.role == Role::User
                && msg.parts.iter().any(|part| {
                    matches!(
                        part,
                        InputPart::ToolResult(r)
                            if r.call_id.as_str() == "call-interrupted-approval"
                                && r.status == ToolStatus::Interrupted
                    )
                })
        });
        assert!(reconciled_has_result);
    });
}

#[test]
fn completed_tool_outcome_persists_before_sibling_interrupt_and_projects_real_result() {
    block_on(async {
        let store = Arc::new(InMemorySessionStore::default());
        let adapter = Arc::new(FakeApiAdapter::new(ApiFormat::Responses));

        let fast_call = ToolCall {
            id: CallId::parse("call-fast").unwrap(),
            name: "fast_side_effect".into(),
            arguments: json!({}),
            provider_state: None,
        };
        let slow_call = ToolCall {
            id: CallId::parse("call-slow").unwrap(),
            name: "blocking_sibling".into(),
            arguments: json!({}),
            provider_state: None,
        };
        let c_fast = fast_call.clone();
        let c_slow = slow_call.clone();
        adapter.push_sync(move |_req, _sink| {
            Ok(GenerationOutcome {
                parts: vec![
                    AssistantPart::ToolCall(c_fast),
                    AssistantPart::ToolCall(c_slow),
                ],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            })
        });
        adapter.push_sync(|_req, _sink| {
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::Text {
                    text: "saw real fast result and interrupted slow sibling".into(),
                    provider_state: None,
                }],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            })
        });

        let (slow_entered_tx, slow_entered_rx) = oneshot::channel::<()>();
        let slow_entered = Arc::new(Mutex::new(Some(slow_entered_tx)));
        let fast_tool = Arc::new(FakeTool::new(
            "fast_side_effect",
            false,
            false,
            vec!["res-fast"],
            |_prepared, _ctx, _chunks, _cancel| {
                Box::pin(async {
                    Ok(ToolExecutionOutput {
                        status: ToolStatus::Succeeded,
                        content: vec![ContentPart::Text {
                            text: "side-effect-committed".into(),
                        }],
                        metadata: None,
                    })
                })
            },
        ));
        let se = Arc::clone(&slow_entered);
        let slow_tool = Arc::new(FakeTool::new(
            "blocking_sibling",
            true,
            false,
            vec!["res-slow"],
            move |_prepared, _ctx, _chunks, cancel| {
                let se = Arc::clone(&se);
                Box::pin(async move {
                    if let Some(tx) = se.lock().unwrap().take() {
                        let _ = tx.send(());
                    }
                    cancel.cancelled().await;
                    Err(EngineError::new(ErrorCode::Cancelled, "cancelled"))
                })
            },
        ));

        let engine = EngineBuilder::new(Arc::clone(&store) as _)
            .with_connection(sample_connection("conn-a", ApiFormat::Responses, false))
            .with_api_adapter(Arc::clone(&adapter) as _)
            .with_tool_provider(Arc::new(FakeToolProvider::new(
                "p",
                None,
                vec![fast_tool, slow_tool],
            )))
            .build()
            .unwrap();

        let session = engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig {
                    selection: Some(sample_selection("conn-a", "model-a")),
                    ..Default::default()
                },
            })
            .await
            .unwrap();

        let mut stream = session.subscribe(None).await.unwrap();
        let t1 = session
            .submit_turn(TurnInput::text("run fast and slow"))
            .await
            .unwrap();

        loop {
            let env = next_event(&mut stream).await.unwrap();
            if matches!(
                env.event,
                EngineEvent::ToolFinished { ref execution }
                    if execution.call.id.as_str() == "call-fast"
            ) {
                break;
            }
        }
        wait_signal("slow_entered", slow_entered_rx).await;

        let backed_before_interrupt = store.open(session.id()).await.unwrap();
        assert!(backed_before_interrupt.records().iter().any(|r| matches!(
            r,
            Record::Tool(exec) if exec.call.id.as_str() == "call-fast"
        )));

        session.interrupt().await.unwrap();
        let (_, r1, _) = collect_until_turn_finished(&mut stream, t1).await;
        assert_eq!(r1, TurnFinishReason::Interrupted);

        let snap = session.snapshot().await.unwrap();
        let tool_records: Vec<&str> = snap
            .records
            .iter()
            .filter_map(|r| match r {
                Record::Tool(exec) => Some(exec.call.id.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(tool_records, vec!["call-fast"]);

        let t2 = session
            .submit_turn(TurnInput::text("follow up"))
            .await
            .unwrap();
        let (_, r2, err2) = collect_until_turn_finished(&mut stream, t2).await;
        assert_eq!(r2, TurnFinishReason::Completed);
        assert!(err2.is_none());

        let reqs = adapter.recorded_requests();
        assert_eq!(reqs.len(), 2);
        let tool_result_msg = reqs[1]
            .messages
            .iter()
            .find(|m| {
                m.role == Role::User
                    && m.parts
                        .iter()
                        .any(|p| matches!(p, InputPart::ToolResult(_)))
            })
            .expect("projected tool results");
        assert_eq!(tool_result_msg.parts.len(), 2);
        match &tool_result_msg.parts[0] {
            InputPart::ToolResult(res) => {
                assert_eq!(res.call_id.as_str(), "call-fast");
                assert_eq!(res.status, ToolStatus::Succeeded);
                assert_eq!(
                    res.content,
                    vec![ContentPart::Text {
                        text: "side-effect-committed".into(),
                    }]
                );
            }
            other => panic!("expected fast ToolResult, got {other:?}"),
        }
        match &tool_result_msg.parts[1] {
            InputPart::ToolResult(res) => {
                assert_eq!(res.call_id.as_str(), "call-slow");
                assert_eq!(res.status, ToolStatus::Interrupted);
            }
            other => panic!("expected slow interrupted ToolResult, got {other:?}"),
        }
    });
}

#[test]
fn interrupt_during_final_metadata_update_retires_as_interrupted_and_advances_generation() {
    block_on(async {
        struct GatedMetadataWriter {
            inner: Box<dyn SessionWriter>,
            target_message_count: usize,
            entered: Arc<Mutex<Option<oneshot::Sender<()>>>>,
            release: Arc<Mutex<Option<oneshot::Receiver<()>>>>,
        }

        #[async_trait]
        impl SessionWriter for GatedMetadataWriter {
            fn header(&self) -> &SessionHeader {
                self.inner.header()
            }

            fn metadata(&self) -> &SessionMetadata {
                self.inner.metadata()
            }

            fn records(&self) -> &[Record] {
                self.inner.records()
            }

            async fn append(&mut self, record: Record) -> Result<()> {
                self.inner.append(record).await
            }

            async fn replace(
                &mut self,
                records: Vec<Record>,
                metadata: SessionMetadata,
            ) -> Result<ReplacementResult> {
                self.inner.replace(records, metadata).await
            }

            async fn update_metadata(&mut self, metadata: SessionMetadata) -> Result<()> {
                if metadata.message_count == self.target_message_count {
                    if let Some(tx) = self.entered.lock().unwrap().take() {
                        let _ = tx.send(());
                    }
                    let rx = self.release.lock().unwrap().take();
                    if let Some(rx) = rx {
                        let _ = rx.await;
                    }
                }
                self.inner.update_metadata(metadata).await
            }

            async fn flush(&mut self) -> Result<()> {
                self.inner.flush().await
            }
        }

        struct GatedMetadataStore {
            inner: Arc<InMemorySessionStore>,
            target_message_count: usize,
            entered: Arc<Mutex<Option<oneshot::Sender<()>>>>,
            release: Arc<Mutex<Option<oneshot::Receiver<()>>>>,
        }

        #[async_trait]
        impl SessionStore for GatedMetadataStore {
            async fn create(&self, header: SessionHeader) -> Result<Box<dyn SessionWriter>> {
                Ok(Box::new(GatedMetadataWriter {
                    inner: self.inner.create(header).await?,
                    target_message_count: self.target_message_count,
                    entered: Arc::clone(&self.entered),
                    release: Arc::clone(&self.release),
                }))
            }

            async fn open(&self, session_id: SessionId) -> Result<Box<dyn SessionWriter>> {
                self.inner.open(session_id).await
            }

            async fn list(&self, filter: SessionFilter) -> Result<Vec<SessionSummary>> {
                self.inner.list(filter).await
            }

            async fn delete(&self, session_id: SessionId) -> Result<bool> {
                self.inner.delete(session_id).await
            }
        }

        let (entered_tx, entered_rx) = oneshot::channel();
        let (release_tx, release_rx) = oneshot::channel();
        let store = Arc::new(GatedMetadataStore {
            inner: Arc::new(InMemorySessionStore::default()),
            target_message_count: 2,
            entered: Arc::new(Mutex::new(Some(entered_tx))),
            release: Arc::new(Mutex::new(Some(release_rx))),
        });

        let adapter = Arc::new(FakeApiAdapter::new(ApiFormat::Responses));
        adapter.push_sync(|_req, _sink| {
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::Text {
                    text: "committed before interrupt".into(),
                    provider_state: None,
                }],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            })
        });

        let engine = EngineBuilder::new(store)
            .with_connection(sample_connection("conn-a", ApiFormat::Responses, false))
            .with_api_adapter(adapter)
            .build()
            .unwrap();

        let session = engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig {
                    selection: Some(sample_selection("conn-a", "model-a")),
                    ..Default::default()
                },
            })
            .await
            .unwrap();

        let mut stream = session.subscribe(None).await.unwrap();
        let turn_id = session.submit_turn(TurnInput::text("hello")).await.unwrap();

        wait_signal("metadata_entered", entered_rx).await;

        let mut interrupt_fut = Box::pin(session.interrupt());
        let first_poll =
            std::future::poll_fn(|cx| std::task::Poll::Ready(interrupt_fut.as_mut().poll(cx)))
                .await;
        assert!(matches!(first_poll, std::task::Poll::Pending));

        let _ = release_tx.send(());

        let (_, reason, err) = collect_until_turn_finished(&mut stream, turn_id).await;
        assert_eq!(reason, TurnFinishReason::Interrupted);
        assert!(err.is_none());

        interrupt_fut.await.unwrap();

        let snap = session.snapshot().await.unwrap();
        assert_eq!(snap.generation, 1);
        assert_eq!(snap.active_turn, None);
        assert!(snap.records.iter().any(|r| matches!(
            r,
            Record::Assistant(resp) if resp.status == ResponseStatus::Completed
        )));
    });
}

#[test]
fn tool_events_do_not_publish_between_interrupt_accept_and_generation_bump() {
    block_on(async {
        struct GatedToolRecordWriter {
            inner: Box<dyn SessionWriter>,
            entered: Arc<Mutex<Option<oneshot::Sender<()>>>>,
            release: Arc<Mutex<Option<oneshot::Receiver<()>>>>,
        }

        #[async_trait]
        impl SessionWriter for GatedToolRecordWriter {
            fn header(&self) -> &SessionHeader {
                self.inner.header()
            }

            fn metadata(&self) -> &SessionMetadata {
                self.inner.metadata()
            }

            fn records(&self) -> &[Record] {
                self.inner.records()
            }

            async fn append(&mut self, record: Record) -> Result<()> {
                let is_tool = matches!(record, Record::Tool(_));
                self.inner.append(record).await?;
                if is_tool {
                    if let Some(tx) = self.entered.lock().unwrap().take() {
                        let _ = tx.send(());
                    }
                    let rx = self.release.lock().unwrap().take();
                    if let Some(rx) = rx {
                        let _ = rx.await;
                    }
                }
                Ok(())
            }

            async fn replace(
                &mut self,
                records: Vec<Record>,
                metadata: SessionMetadata,
            ) -> Result<ReplacementResult> {
                self.inner.replace(records, metadata).await
            }

            async fn update_metadata(&mut self, metadata: SessionMetadata) -> Result<()> {
                self.inner.update_metadata(metadata).await
            }

            async fn flush(&mut self) -> Result<()> {
                self.inner.flush().await
            }
        }

        struct GatedToolRecordStore {
            inner: Arc<InMemorySessionStore>,
            entered: Arc<Mutex<Option<oneshot::Sender<()>>>>,
            release: Arc<Mutex<Option<oneshot::Receiver<()>>>>,
        }

        #[async_trait]
        impl SessionStore for GatedToolRecordStore {
            async fn create(&self, header: SessionHeader) -> Result<Box<dyn SessionWriter>> {
                Ok(Box::new(GatedToolRecordWriter {
                    inner: self.inner.create(header).await?,
                    entered: Arc::clone(&self.entered),
                    release: Arc::clone(&self.release),
                }))
            }

            async fn open(&self, session_id: SessionId) -> Result<Box<dyn SessionWriter>> {
                self.inner.open(session_id).await
            }

            async fn list(&self, filter: SessionFilter) -> Result<Vec<SessionSummary>> {
                self.inner.list(filter).await
            }

            async fn delete(&self, session_id: SessionId) -> Result<bool> {
                self.inner.delete(session_id).await
            }
        }

        struct DropEmitPhase1<'a> {
            call_id: CallId,
            sink: &'a dyn ToolOutputSink,
            emitted: Option<oneshot::Sender<()>>,
        }

        impl Drop for DropEmitPhase1<'_> {
            fn drop(&mut self) {
                self.sink
                    .emit_output(&self.call_id, "LEAKED_AFTER_PHASE_1".into());
                if let Some(tx) = self.emitted.take() {
                    let _ = tx.send(());
                }
            }
        }

        struct LateOutputTool {
            entered: Mutex<Option<oneshot::Sender<()>>>,
            emitted: Mutex<Option<oneshot::Sender<()>>>,
        }

        #[async_trait]
        impl Tool for LateOutputTool {
            fn definition(&self) -> ToolDefinition {
                ToolDefinition {
                    name: "late_output_tool".into(),
                    description: "emits output after interrupt Phase 1".into(),
                    parameters: json!({ "type": "object" }),
                    strict: Some(false),
                    read_only: true,
                }
            }

            async fn prepare(
                &self,
                call: &ToolCall,
                _ctx: &ToolContext,
            ) -> Result<PreparedToolCall> {
                Ok(PreparedToolCall {
                    call: call.clone(),
                    read_only: true,
                    requires_approval: false,
                    preview: ToolApprovalPreview::default(),
                    locks: vec![],
                    validated_input: call.arguments.clone(),
                })
            }

            async fn execute(
                &self,
                prepared: PreparedToolCall,
                _ctx: &ToolContext,
                sink: &dyn ToolOutputSink,
                _cancel: CancellationToken,
            ) -> Result<ToolExecutionOutput> {
                let _guard = DropEmitPhase1 {
                    call_id: prepared.call.id.clone(),
                    sink,
                    emitted: self.emitted.lock().unwrap().take(),
                };
                if let Some(tx) = self.entered.lock().unwrap().take() {
                    let _ = tx.send(());
                }
                std::future::pending::<()>().await;
                unreachable!()
            }
        }

        let (writer_entered_tx, writer_entered_rx) = oneshot::channel();
        let (writer_release_tx, writer_release_rx) = oneshot::channel();
        let store = Arc::new(GatedToolRecordStore {
            inner: Arc::new(InMemorySessionStore::default()),
            entered: Arc::new(Mutex::new(Some(writer_entered_tx))),
            release: Arc::new(Mutex::new(Some(writer_release_rx))),
        });

        let adapter = Arc::new(FakeApiAdapter::new(ApiFormat::Responses));
        let holder_call = ToolCall {
            id: CallId::parse("call-holder").unwrap(),
            name: "holder_tool".into(),
            arguments: json!({}),
            provider_state: None,
        };
        let late_call = ToolCall {
            id: CallId::parse("call-late").unwrap(),
            name: "late_output_tool".into(),
            arguments: json!({}),
            provider_state: None,
        };
        adapter.push_sync(move |_req, _sink| {
            Ok(GenerationOutcome {
                parts: vec![
                    AssistantPart::ToolCall(holder_call),
                    AssistantPart::ToolCall(late_call),
                ],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            })
        });

        let holder_tool = Arc::new(FakeTool::new(
            "holder_tool",
            true,
            false,
            vec![],
            |_p, _c, _s, _k| {
                Box::pin(async {
                    Ok(ToolExecutionOutput {
                        status: ToolStatus::Succeeded,
                        content: vec![],
                        metadata: None,
                    })
                })
            },
        ));
        let (late_entered_tx, late_entered_rx) = oneshot::channel();
        let (emitted_tx, emitted_rx) = oneshot::channel();
        let late_tool = Arc::new(LateOutputTool {
            entered: Mutex::new(Some(late_entered_tx)),
            emitted: Mutex::new(Some(emitted_tx)),
        });

        let engine = EngineBuilder::new(store)
            .with_connection(sample_connection("conn-a", ApiFormat::Responses, false))
            .with_api_adapter(adapter)
            .with_tool_provider(Arc::new(FakeToolProvider::new(
                "p",
                None,
                vec![holder_tool, late_tool],
            )))
            .build()
            .unwrap();

        let session = engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig {
                    selection: Some(sample_selection("conn-a", "model-a")),
                    ..Default::default()
                },
            })
            .await
            .unwrap();

        let mut stream = session.subscribe(None).await.unwrap();
        let turn_id = session
            .submit_turn(TurnInput::text("test phase 1 fence"))
            .await
            .unwrap();

        wait_signal("writer_entered", writer_entered_rx).await;
        wait_signal("late_entered", late_entered_rx).await;

        let mut interrupt_fut = Box::pin(session.interrupt());
        let first_poll =
            std::future::poll_fn(|cx| std::task::Poll::Ready(interrupt_fut.as_mut().poll(cx)))
                .await;
        assert!(matches!(first_poll, std::task::Poll::Pending));

        wait_signal("late_emitted", emitted_rx).await;

        let _ = writer_release_tx.send(());
        interrupt_fut.await.unwrap();

        let (events, reason, _) = collect_until_turn_finished(&mut stream, turn_id).await;
        assert_eq!(reason, TurnFinishReason::Interrupted);
        assert!(!events.iter().any(|env| matches!(
            env.event,
            EngineEvent::ToolOutput { ref output, .. } if output == "LEAKED_AFTER_PHASE_1"
        )));
        assert!(!events.iter().any(|env| matches!(
            env.event,
            EngineEvent::ToolFinished { ref execution } if execution.call.id.as_str() == "call-holder"
        )));
        let snap = session.snapshot().await.unwrap();
        assert!(snap.records.iter().any(|r| matches!(
            r,
            Record::Tool(exec) if exec.call.id.as_str() == "call-holder"
        )));
    });
}

#[test]
fn stale_observer_callback_cannot_close_replacement_resumed_session() {
    block_on(async {
        struct StaleCloseObserver {
            engine: Arc<std::sync::OnceLock<Arc<mewmal_engine::DefaultEngine>>>,
            entered: Mutex<Option<oneshot::Sender<()>>>,
            release: Mutex<Option<oneshot::Receiver<()>>>,
            close_result: Mutex<Option<oneshot::Sender<Result<()>>>>,
        }

        #[async_trait]
        impl SessionObserver for StaleCloseObserver {
            fn name(&self) -> &str {
                "stale_close_observer"
            }

            async fn on_event(&self, envelope: &EventEnvelope) {
                let entered = self.entered.lock().unwrap().take();
                if let Some(tx) = entered {
                    let _ = tx.send(());
                    let rx = self.release.lock().unwrap().take();
                    if let Some(rx) = rx {
                        let _ = rx.await;
                    }
                    if let (Some(engine), Some(session_id)) =
                        (self.engine.get(), envelope.session_id)
                    {
                        let res = engine.close_session(session_id).await;
                        let res_tx = self.close_result.lock().unwrap().take();
                        if let Some(res_tx) = res_tx {
                            let _ = res_tx.send(res);
                        }
                    }
                }
            }
        }

        let store = Arc::new(InMemorySessionStore::default());
        let adapter = Arc::new(FakeApiAdapter::new(ApiFormat::Responses));
        let (turn2_entered_tx, turn2_entered_rx) = oneshot::channel();
        let (turn2_release_tx, turn2_release_rx) = oneshot::channel();
        let t2_entered = Arc::new(Mutex::new(Some(turn2_entered_tx)));
        let t2_release = Arc::new(Mutex::new(Some(turn2_release_rx)));
        adapter.push_async(move |_req, _cancel| {
            let entered = Arc::clone(&t2_entered);
            let release = Arc::clone(&t2_release);
            Box::pin(async move {
                if let Some(tx) = entered.lock().unwrap().take() {
                    let _ = tx.send(());
                }
                let rx = release.lock().unwrap().take();
                if let Some(rx) = rx {
                    let _ = rx.await;
                }
                Ok(GenerationOutcome {
                    parts: vec![AssistantPart::Text {
                        text: "replacement survived".into(),
                        provider_state: None,
                    }],
                    status: ResponseStatus::Completed,
                    reason: None,
                    usage: None,
                    effective_service_tier: None,
                })
            })
        });

        let engine_cell = Arc::new(std::sync::OnceLock::new());
        let (obs_entered_tx, obs_entered_rx) = oneshot::channel();
        let (obs_release_tx, obs_release_rx) = oneshot::channel();
        let (close_res_tx, close_res_rx) = oneshot::channel();
        let observer = Arc::new(StaleCloseObserver {
            engine: Arc::clone(&engine_cell),
            entered: Mutex::new(Some(obs_entered_tx)),
            release: Mutex::new(Some(obs_release_rx)),
            close_result: Mutex::new(Some(close_res_tx)),
        });

        let engine = Arc::new(
            EngineBuilder::new(store)
                .with_connection(sample_connection("conn-a", ApiFormat::Responses, false))
                .with_api_adapter(adapter)
                .with_observer(observer)
                .build()
                .unwrap(),
        );
        let _ = engine_cell.set(Arc::clone(&engine));

        let session = engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig {
                    selection: Some(sample_selection("conn-a", "model-a")),
                    ..Default::default()
                },
            })
            .await
            .unwrap();
        let session_id = session.id();

        session
            .configure(SessionConfig {
                selection: Some(sample_selection("conn-a", "model-b")),
                read_only: false,
                ..Default::default()
            })
            .await
            .unwrap();
        wait_signal("observer_entered", obs_entered_rx).await;

        let close_task = tokio::spawn({
            let engine = Arc::clone(&engine);
            async move { engine.close_session(session_id).await }
        });

        tokio::time::timeout(Duration::from_secs(5), async {
            while engine.get_session(session_id).await.is_ok() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("timed out waiting for close_session to unregister retired runtime");

        let replacement =
            tokio::time::timeout(Duration::from_secs(5), engine.resume_session(session_id))
                .await
                .expect("timed out waiting for resume_session")
                .unwrap();
        let mut replacement_stream = replacement.subscribe(None).await.unwrap();
        let replacement_turn = replacement
            .submit_turn(TurnInput::text("keep running"))
            .await
            .unwrap();
        wait_signal("turn2_entered", turn2_entered_rx).await;

        let _ = obs_release_tx.send(());

        let stale_close = tokio::time::timeout(Duration::from_secs(5), close_res_rx)
            .await
            .expect("timed out waiting for stale_close_result")
            .expect("stale_close_result channel dropped");
        assert_eq!(stale_close.unwrap_err().code, ErrorCode::NotFound);
        tokio::time::timeout(Duration::from_secs(5), close_task)
            .await
            .expect("timed out waiting for close_task")
            .unwrap()
            .unwrap();

        assert!(engine.get_session(session_id).await.is_ok());

        let _ = turn2_release_tx.send(());
        let (_, reason, err) =
            collect_until_turn_finished(&mut replacement_stream, replacement_turn).await;
        assert_eq!(reason, TurnFinishReason::Completed);
        assert!(err.is_none());
        assert!(replacement.snapshot().await.is_ok());
    });
}

#[test]
fn dropped_close_session_while_writer_busy_keeps_runtime_registered_and_closable() {
    block_on(async {
        struct GatedConfigWriter {
            inner: Box<dyn SessionWriter>,
            armed: Arc<std::sync::atomic::AtomicBool>,
            entered: Arc<Mutex<Option<oneshot::Sender<()>>>>,
            release: Arc<Mutex<Option<oneshot::Receiver<()>>>>,
        }

        #[async_trait]
        impl SessionWriter for GatedConfigWriter {
            fn header(&self) -> &SessionHeader {
                self.inner.header()
            }

            fn metadata(&self) -> &SessionMetadata {
                self.inner.metadata()
            }

            fn records(&self) -> &[Record] {
                self.inner.records()
            }

            async fn append(&mut self, record: Record) -> Result<()> {
                self.inner.append(record).await
            }

            async fn replace(
                &mut self,
                records: Vec<Record>,
                metadata: SessionMetadata,
            ) -> Result<ReplacementResult> {
                self.inner.replace(records, metadata).await
            }

            async fn update_metadata(&mut self, metadata: SessionMetadata) -> Result<()> {
                if self.armed.load(Ordering::SeqCst) {
                    let rx = self.release.lock().unwrap().take();
                    if let Some(rx) = rx {
                        let entered = self.entered.lock().unwrap().take();
                        if let Some(tx) = entered {
                            let _ = tx.send(());
                        }
                        let _ = rx.await;
                    }
                }
                self.inner.update_metadata(metadata).await
            }

            async fn flush(&mut self) -> Result<()> {
                self.inner.flush().await
            }
        }

        struct GatedConfigStore {
            inner: Arc<InMemorySessionStore>,
            armed: Arc<std::sync::atomic::AtomicBool>,
            entered: Arc<Mutex<Option<oneshot::Sender<()>>>>,
            release: Arc<Mutex<Option<oneshot::Receiver<()>>>>,
        }

        #[async_trait]
        impl SessionStore for GatedConfigStore {
            async fn create(&self, header: SessionHeader) -> Result<Box<dyn SessionWriter>> {
                Ok(Box::new(GatedConfigWriter {
                    inner: self.inner.create(header).await?,
                    armed: Arc::clone(&self.armed),
                    entered: Arc::clone(&self.entered),
                    release: Arc::clone(&self.release),
                }))
            }

            async fn open(&self, session_id: SessionId) -> Result<Box<dyn SessionWriter>> {
                self.inner.open(session_id).await
            }

            async fn list(&self, filter: SessionFilter) -> Result<Vec<SessionSummary>> {
                self.inner.list(filter).await
            }

            async fn delete(&self, session_id: SessionId) -> Result<bool> {
                self.inner.delete(session_id).await
            }
        }

        let armed = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (entered_tx, entered_rx) = oneshot::channel();
        let (release_tx, release_rx) = oneshot::channel();
        let store = Arc::new(GatedConfigStore {
            inner: Arc::new(InMemorySessionStore::default()),
            armed: Arc::clone(&armed),
            entered: Arc::new(Mutex::new(Some(entered_tx))),
            release: Arc::new(Mutex::new(Some(release_rx))),
        });

        let adapter = Arc::new(FakeApiAdapter::new(ApiFormat::Responses));
        let engine = Arc::new(
            EngineBuilder::new(store)
                .with_connection(sample_connection("conn-a", ApiFormat::Responses, false))
                .with_api_adapter(adapter)
                .build()
                .unwrap(),
        );

        let session = engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig {
                    selection: Some(sample_selection("conn-a", "model-a")),
                    ..Default::default()
                },
            })
            .await
            .unwrap();
        let session_id = session.id();

        armed.store(true, Ordering::SeqCst);
        let config_task = tokio::spawn({
            let session = Arc::clone(&session);
            async move {
                session
                    .configure(SessionConfig {
                        selection: Some(sample_selection("conn-a", "model-b")),
                        read_only: false,
                        ..Default::default()
                    })
                    .await
            }
        });
        wait_signal("config_metadata_entered", entered_rx).await;

        let mut close_fut = Box::pin(engine.close_session(session_id));
        let first_poll =
            std::future::poll_fn(|cx| std::task::Poll::Ready(close_fut.as_mut().poll(cx))).await;
        assert!(matches!(first_poll, std::task::Poll::Pending));
        drop(close_fut);

        let _ = release_tx.send(());
        tokio::time::timeout(Duration::from_secs(5), config_task)
            .await
            .expect("timed out waiting for configure")
            .unwrap()
            .unwrap();

        assert!(engine.get_session(session_id).await.is_ok());
        assert!(session.snapshot().await.is_ok());

        engine.close_session(session_id).await.unwrap();
        assert_eq!(
            session
                .submit_turn(TurnInput::text("after close"))
                .await
                .unwrap_err()
                .code,
            ErrorCode::InvalidState
        );
        assert_eq!(
            engine.get_session(session_id).await.err().unwrap().code,
            ErrorCode::NotFound
        );
    });
}

#[test]
fn append_failure_after_interrupt_accept_retires_as_interrupted() {
    block_on(async {
        struct FailAfterGateWriter {
            inner: Box<dyn SessionWriter>,
            entered: Arc<Mutex<Option<oneshot::Sender<()>>>>,
            release: Arc<Mutex<Option<oneshot::Receiver<()>>>>,
        }

        #[async_trait]
        impl SessionWriter for FailAfterGateWriter {
            fn header(&self) -> &SessionHeader {
                self.inner.header()
            }

            fn metadata(&self) -> &SessionMetadata {
                self.inner.metadata()
            }

            fn records(&self) -> &[Record] {
                self.inner.records()
            }

            async fn append(&mut self, record: Record) -> Result<()> {
                let rx = if matches!(record, Record::User(_)) {
                    self.release.lock().unwrap().take()
                } else {
                    None
                };
                if let Some(rx) = rx {
                    let entered = self.entered.lock().unwrap().take();
                    if let Some(tx) = entered {
                        let _ = tx.send(());
                    }
                    let _ = rx.await;
                    return Err(EngineError::new(
                        ErrorCode::StorageFailure,
                        "simulated append failure during interrupt",
                    ));
                }
                self.inner.append(record).await
            }

            async fn replace(
                &mut self,
                records: Vec<Record>,
                metadata: SessionMetadata,
            ) -> Result<ReplacementResult> {
                self.inner.replace(records, metadata).await
            }

            async fn update_metadata(&mut self, metadata: SessionMetadata) -> Result<()> {
                self.inner.update_metadata(metadata).await
            }

            async fn flush(&mut self) -> Result<()> {
                self.inner.flush().await
            }
        }

        struct FailAfterGateStore {
            inner: Arc<InMemorySessionStore>,
            entered: Arc<Mutex<Option<oneshot::Sender<()>>>>,
            release: Arc<Mutex<Option<oneshot::Receiver<()>>>>,
        }

        #[async_trait]
        impl SessionStore for FailAfterGateStore {
            async fn create(&self, header: SessionHeader) -> Result<Box<dyn SessionWriter>> {
                Ok(Box::new(FailAfterGateWriter {
                    inner: self.inner.create(header).await?,
                    entered: Arc::clone(&self.entered),
                    release: Arc::clone(&self.release),
                }))
            }

            async fn open(&self, session_id: SessionId) -> Result<Box<dyn SessionWriter>> {
                self.inner.open(session_id).await
            }

            async fn list(&self, filter: SessionFilter) -> Result<Vec<SessionSummary>> {
                self.inner.list(filter).await
            }

            async fn delete(&self, session_id: SessionId) -> Result<bool> {
                self.inner.delete(session_id).await
            }
        }

        let (entered_tx, entered_rx) = oneshot::channel();
        let (release_tx, release_rx) = oneshot::channel();
        let store = Arc::new(FailAfterGateStore {
            inner: Arc::new(InMemorySessionStore::default()),
            entered: Arc::new(Mutex::new(Some(entered_tx))),
            release: Arc::new(Mutex::new(Some(release_rx))),
        });

        let adapter = Arc::new(FakeApiAdapter::new(ApiFormat::Responses));
        let engine = EngineBuilder::new(store)
            .with_connection(sample_connection("conn-a", ApiFormat::Responses, false))
            .with_api_adapter(adapter)
            .build()
            .unwrap();

        let session = engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig {
                    selection: Some(sample_selection("conn-a", "model-a")),
                    ..Default::default()
                },
            })
            .await
            .unwrap();

        let mut stream = session.subscribe(None).await.unwrap();
        let turn_id = session
            .submit_turn(TurnInput::text("fail while interrupted"))
            .await
            .unwrap();
        wait_signal("append_entered", entered_rx).await;

        let mut interrupt_fut = Box::pin(session.interrupt());
        let first_poll =
            std::future::poll_fn(|cx| std::task::Poll::Ready(interrupt_fut.as_mut().poll(cx)))
                .await;
        assert!(matches!(first_poll, std::task::Poll::Pending));

        let _ = release_tx.send(());

        let (_, reason, err) = collect_until_turn_finished(&mut stream, turn_id).await;
        assert_eq!(reason, TurnFinishReason::Interrupted);
        assert!(err.is_none());

        interrupt_fut.await.unwrap();
        let snap = session.snapshot().await.unwrap();
        assert_eq!(snap.generation, 1);
        assert_eq!(snap.active_turn, None);
    });
}

#[test]
fn resume_session_restores_read_only_and_system_prompt_and_exposes_them_in_snapshot() {
    block_on(async {
        let store = Arc::new(InMemorySessionStore::default());

        let write_tool_call = || ToolCall {
            id: CallId::parse("call-mutate").unwrap(),
            name: "mutate_file".into(),
            arguments: json!({}),
            provider_state: None,
        };

        let adapter1 = Arc::new(FakeApiAdapter::new(ApiFormat::Responses));
        let engine1 = EngineBuilder::new(Arc::clone(&store) as _)
            .with_connection(sample_connection("conn-a", ApiFormat::Responses, false))
            .with_api_adapter(adapter1)
            .build()
            .unwrap();

        let created = engine1
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig {
                    system_prompt: Some("plan mode prompt".into()),
                    selection: Some(sample_selection("conn-a", "model-a")),
                    read_only: true,
                },
            })
            .await
            .unwrap();
        let session_id = created.id();
        let created_snap = created.snapshot().await.unwrap();
        assert!(created_snap.read_only);
        assert_eq!(
            created_snap.system_prompt.as_deref(),
            Some("plan mode prompt")
        );
        engine1.close_session(session_id).await.unwrap();

        let adapter2 = Arc::new(FakeApiAdapter::new(ApiFormat::Responses));
        let c1 = write_tool_call();
        adapter2.push_sync(move |_req, _sink| {
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::ToolCall(c1)],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            })
        });
        adapter2.push_sync(|_req, _sink| {
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::Text {
                    text: "denied in resumed read-only".into(),
                    provider_state: None,
                }],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            })
        });
        let mutate_tool2 = Arc::new(FakeTool::new(
            "mutate_file",
            false,
            false,
            vec![],
            |_p, _c, _s, _k| {
                Box::pin(async {
                    Ok(ToolExecutionOutput {
                        status: ToolStatus::Succeeded,
                        content: vec![ContentPart::Text {
                            text: "mutated".into(),
                        }],
                        metadata: None,
                    })
                })
            },
        ));
        let exec_count2 = mutate_tool2.execute_count();
        let engine2 = EngineBuilder::new(Arc::clone(&store) as _)
            .with_connection(sample_connection("conn-a", ApiFormat::Responses, false))
            .with_api_adapter(Arc::clone(&adapter2) as _)
            .with_tool_provider(Arc::new(FakeToolProvider::new(
                "p",
                None,
                vec![mutate_tool2],
            )))
            .build()
            .unwrap();

        let resumed = engine2.resume_session(session_id).await.unwrap();
        let resumed_snap = resumed.snapshot().await.unwrap();
        assert!(resumed_snap.read_only);
        assert_eq!(
            resumed_snap.system_prompt.as_deref(),
            Some("plan mode prompt")
        );

        let mut stream2 = resumed.subscribe(None).await.unwrap();
        let t1 = resumed
            .submit_turn(TurnInput::text("attempt write"))
            .await
            .unwrap();
        let (_, r1, err1) = collect_until_turn_finished(&mut stream2, t1).await;
        assert_eq!(r1, TurnFinishReason::Completed);
        assert!(err1.is_none());
        assert_eq!(exec_count2.load(Ordering::SeqCst), 0);

        let reqs2 = adapter2.recorded_requests();
        assert_eq!(reqs2.len(), 2);
        assert!(reqs2[0].system_prompt.contains("plan mode prompt"));
        assert!(reqs2[1].messages.last().unwrap().parts.iter().any(|part| {
            matches!(
                part,
                InputPart::ToolResult(res)
                    if res.call_id.as_str() == "call-mutate" && res.status == ToolStatus::Denied
            )
        }));

        resumed
            .configure(SessionConfig {
                system_prompt: Some("write enabled prompt".into()),
                selection: Some(sample_selection("conn-a", "model-a")),
                read_only: false,
            })
            .await
            .unwrap();
        let reconfigured_snap = resumed.snapshot().await.unwrap();
        assert!(!reconfigured_snap.read_only);
        assert_eq!(
            reconfigured_snap.system_prompt.as_deref(),
            Some("write enabled prompt")
        );
        engine2.close_session(session_id).await.unwrap();

        let adapter3 = Arc::new(FakeApiAdapter::new(ApiFormat::Responses));
        let c2 = write_tool_call();
        adapter3.push_sync(move |_req, _sink| {
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::ToolCall(c2)],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            })
        });
        adapter3.push_sync(|_req, _sink| {
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::Text {
                    text: "mutated after reconfigure".into(),
                    provider_state: None,
                }],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            })
        });
        let mutate_tool3 = Arc::new(FakeTool::new(
            "mutate_file",
            false,
            false,
            vec![],
            |_p, _c, _s, _k| {
                Box::pin(async {
                    Ok(ToolExecutionOutput {
                        status: ToolStatus::Succeeded,
                        content: vec![ContentPart::Text {
                            text: "mutated".into(),
                        }],
                        metadata: None,
                    })
                })
            },
        ));
        let exec_count3 = mutate_tool3.execute_count();
        let engine3 = EngineBuilder::new(store)
            .with_connection(sample_connection("conn-a", ApiFormat::Responses, false))
            .with_api_adapter(Arc::clone(&adapter3) as _)
            .with_tool_provider(Arc::new(FakeToolProvider::new(
                "p",
                None,
                vec![mutate_tool3],
            )))
            .build()
            .unwrap();

        let resumed2 = engine3.resume_session(session_id).await.unwrap();
        let resumed2_snap = resumed2.snapshot().await.unwrap();
        assert!(!resumed2_snap.read_only);
        assert_eq!(
            resumed2_snap.system_prompt.as_deref(),
            Some("write enabled prompt")
        );

        let mut stream3 = resumed2.subscribe(None).await.unwrap();
        let t2 = resumed2
            .submit_turn(TurnInput::text("now write"))
            .await
            .unwrap();
        let (_, r2, err2) = collect_until_turn_finished(&mut stream3, t2).await;
        assert_eq!(r2, TurnFinishReason::Completed);
        assert!(err2.is_none());
        assert_eq!(exec_count3.load(Ordering::SeqCst), 1);
        assert!(
            adapter3.recorded_requests()[0]
                .system_prompt
                .contains("write enabled prompt")
        );
    });
}

#[test]
fn approved_tool_audit_persists_before_execution_and_survives_mid_execution_interrupt() {
    block_on(async {
        let store = Arc::new(InMemorySessionStore::default());
        let adapter = Arc::new(FakeApiAdapter::new(ApiFormat::Responses));
        let observer = Arc::new(RecordingObserver::default());

        let call = ToolCall {
            id: CallId::parse("call-audit-before-exec").unwrap(),
            name: "long_mutating_tool".into(),
            arguments: json!({"cmd": "sleep 60"}),
            provider_state: None,
        };
        adapter.push_sync(move |_req, _sink| {
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::ToolCall(call)],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            })
        });
        adapter.push_sync(|_req, _sink| {
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::Text {
                    text: "recovered after interrupted approved tool".into(),
                    provider_state: None,
                }],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            })
        });

        let (entered_tx, entered_rx) = oneshot::channel::<()>();
        let entered = Arc::new(Mutex::new(Some(entered_tx)));
        let en = Arc::clone(&entered);
        let tool = Arc::new(FakeTool::new(
            "long_mutating_tool",
            false,
            true,
            vec!["res-bash"],
            move |_prepared, _ctx, _chunks, cancel| {
                let en = Arc::clone(&en);
                Box::pin(async move {
                    if let Some(tx) = en.lock().unwrap().take() {
                        let _ = tx.send(());
                    }
                    cancel.cancelled().await;
                    Err(EngineError::new(ErrorCode::Cancelled, "interrupted"))
                })
            },
        ));

        let engine = EngineBuilder::new(Arc::clone(&store) as _)
            .with_connection(sample_connection("conn-a", ApiFormat::Responses, false))
            .with_api_adapter(Arc::clone(&adapter) as _)
            .with_tool_provider(Arc::new(FakeToolProvider::new("p", None, vec![tool])))
            .with_approval_policy(Arc::new(StaticApprovalPolicy {
                name: "auto-policy".into(),
                decision: ApprovalDecision::Allow {
                    reason: Some("matched allow rule".into()),
                    evidence: Map::new(),
                },
            }))
            .with_observer(Arc::clone(&observer) as _)
            .build()
            .unwrap();

        let session = engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig {
                    selection: Some(sample_selection("conn-a", "model-a")),
                    ..Default::default()
                },
            })
            .await
            .unwrap();
        let session_id = session.id();

        let mut stream = session.subscribe(None).await.unwrap();
        let t1 = session
            .submit_turn(TurnInput::text("run approved command"))
            .await
            .unwrap();
        wait_signal("tool_entered", entered_rx).await;

        let backed_while_running = store.open(session_id).await.unwrap();
        assert!(backed_while_running.records().iter().any(|r| matches!(
            r,
            Record::Approval(a)
                if a.call_id.as_str() == "call-audit-before-exec"
                    && a.approved
                    && a.policy_name == "auto-policy"
        )));

        session.interrupt().await.unwrap();
        let (_, r1, _) = collect_until_turn_finished(&mut stream, t1).await;
        assert_eq!(r1, TurnFinishReason::Interrupted);

        let snap = session.snapshot().await.unwrap();
        let approval_count = snap
            .records
            .iter()
            .filter(|r| {
                matches!(
                    r,
                    Record::Approval(a)
                        if a.call_id.as_str() == "call-audit-before-exec" && a.approved
                )
            })
            .count();
        assert_eq!(approval_count, 1);
        assert!(!snap.records.iter().any(|r| matches!(r, Record::Tool(_))));

        let t2 = session
            .submit_turn(TurnInput::text("what happened?"))
            .await
            .unwrap();
        let (_, r2, err2) = collect_until_turn_finished(&mut stream, t2).await;
        assert_eq!(r2, TurnFinishReason::Completed);
        assert!(err2.is_none());

        let reqs = adapter.recorded_requests();
        assert_eq!(reqs.len(), 2);
        assert!(reqs[1].messages.iter().any(|msg| {
            msg.role == Role::User
                && msg.parts.iter().any(|part| {
                    matches!(
                        part,
                        InputPart::ToolResult(res)
                            if res.call_id.as_str() == "call-audit-before-exec"
                                && res.status == ToolStatus::Interrupted
                    )
                })
        }));

        engine.close_session(session_id).await.unwrap();
        assert!(observer.events().iter().any(|env| matches!(
            env.event,
            EngineEvent::RecordAppended { ref record }
                if matches!(
                    record.as_ref(),
                    Record::Approval(a)
                        if a.call_id.as_str() == "call-audit-before-exec" && a.approved
                )
        )));

        struct FailApprovalAppendWriter {
            inner: Box<dyn SessionWriter>,
        }

        #[async_trait]
        impl SessionWriter for FailApprovalAppendWriter {
            fn header(&self) -> &SessionHeader {
                self.inner.header()
            }

            fn metadata(&self) -> &SessionMetadata {
                self.inner.metadata()
            }

            fn records(&self) -> &[Record] {
                self.inner.records()
            }

            async fn append(&mut self, record: Record) -> Result<()> {
                if matches!(record, Record::Approval(_)) {
                    return Err(EngineError::new(
                        ErrorCode::StorageFailure,
                        "audit log disk full",
                    ));
                }
                self.inner.append(record).await
            }

            async fn replace(
                &mut self,
                records: Vec<Record>,
                metadata: SessionMetadata,
            ) -> Result<ReplacementResult> {
                self.inner.replace(records, metadata).await
            }

            async fn update_metadata(&mut self, metadata: SessionMetadata) -> Result<()> {
                self.inner.update_metadata(metadata).await
            }

            async fn flush(&mut self) -> Result<()> {
                self.inner.flush().await
            }
        }

        struct FailApprovalAppendStore {
            inner: Arc<InMemorySessionStore>,
        }

        #[async_trait]
        impl SessionStore for FailApprovalAppendStore {
            async fn create(&self, header: SessionHeader) -> Result<Box<dyn SessionWriter>> {
                Ok(Box::new(FailApprovalAppendWriter {
                    inner: self.inner.create(header).await?,
                }))
            }

            async fn open(&self, session_id: SessionId) -> Result<Box<dyn SessionWriter>> {
                self.inner.open(session_id).await
            }

            async fn list(&self, filter: SessionFilter) -> Result<Vec<SessionSummary>> {
                self.inner.list(filter).await
            }

            async fn delete(&self, session_id: SessionId) -> Result<bool> {
                self.inner.delete(session_id).await
            }
        }

        let fail_store = Arc::new(FailApprovalAppendStore {
            inner: Arc::new(InMemorySessionStore::default()),
        });
        let fail_adapter = Arc::new(FakeApiAdapter::new(ApiFormat::Responses));
        fail_adapter.push_sync(|_req, _sink| {
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::ToolCall(ToolCall {
                    id: CallId::parse("call-no-exec-without-audit").unwrap(),
                    name: "guarded_tool".into(),
                    arguments: json!({}),
                    provider_state: None,
                })],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            })
        });
        let guarded = Arc::new(FakeTool::new(
            "guarded_tool",
            false,
            true,
            vec![],
            |_p, _c, _s, _k| {
                Box::pin(async {
                    Ok(ToolExecutionOutput {
                        status: ToolStatus::Succeeded,
                        content: vec![],
                        metadata: None,
                    })
                })
            },
        ));
        let guarded_exec = guarded.execute_count();
        let fail_engine = EngineBuilder::new(fail_store)
            .with_connection(sample_connection("conn-a", ApiFormat::Responses, false))
            .with_api_adapter(fail_adapter)
            .with_tool_provider(Arc::new(FakeToolProvider::new("p", None, vec![guarded])))
            .with_approval_policy(Arc::new(StaticApprovalPolicy {
                name: "auto-policy".into(),
                decision: ApprovalDecision::Allow {
                    reason: None,
                    evidence: Map::new(),
                },
            }))
            .build()
            .unwrap();

        let fail_session = fail_engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig {
                    selection: Some(sample_selection("conn-a", "model-a")),
                    ..Default::default()
                },
            })
            .await
            .unwrap();
        let mut fail_stream = fail_session.subscribe(None).await.unwrap();
        let t_fail = fail_session
            .submit_turn(TurnInput::text("audit fails"))
            .await
            .unwrap();
        let (_, reason_fail, err_fail) =
            collect_until_turn_finished(&mut fail_stream, t_fail).await;
        assert_eq!(reason_fail, TurnFinishReason::Failed);
        assert_eq!(err_fail.unwrap().code, ErrorCode::StorageFailure);
        assert_eq!(guarded_exec.load(Ordering::SeqCst), 0);
    });
}

#[test]
fn approval_policy_evaluation_error_preserves_code_retryable_and_details_in_audit() {
    block_on(async {
        struct FailingApprovalPolicy;

        #[async_trait]
        impl ApprovalPolicy for FailingApprovalPolicy {
            fn name(&self) -> &str {
                "jev-policy"
            }

            async fn evaluate(
                &self,
                _ctx: &ApprovalContext,
                _cancel: CancellationToken,
            ) -> Result<ApprovalDecision> {
                Err(
                    EngineError::new(ErrorCode::ProviderUnavailable, "evaluator unreachable")
                        .retryable(true)
                        .with_detail("endpoint", "jev-local"),
                )
            }
        }

        let store = Arc::new(InMemorySessionStore::default());
        let adapter = Arc::new(FakeApiAdapter::new(ApiFormat::Responses));
        adapter.push_sync(|_req, _sink| {
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::ToolCall(ToolCall {
                    id: CallId::parse("call-eval-err").unwrap(),
                    name: "sensitive_op".into(),
                    arguments: json!({}),
                    provider_state: None,
                })],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            })
        });
        adapter.push_sync(|_req, _sink| {
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::Text {
                    text: "policy error handled".into(),
                    provider_state: None,
                }],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            })
        });

        let tool = Arc::new(FakeTool::new(
            "sensitive_op",
            false,
            true,
            vec![],
            |_p, _c, _s, _k| {
                Box::pin(async {
                    Ok(ToolExecutionOutput {
                        status: ToolStatus::Succeeded,
                        content: vec![],
                        metadata: None,
                    })
                })
            },
        ));
        let exec_count = tool.execute_count();

        let engine = EngineBuilder::new(store)
            .with_connection(sample_connection("conn-a", ApiFormat::Responses, false))
            .with_api_adapter(adapter)
            .with_tool_provider(Arc::new(FakeToolProvider::new("p", None, vec![tool])))
            .with_approval_policy(Arc::new(FailingApprovalPolicy))
            .build()
            .unwrap();

        let session = engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig {
                    selection: Some(sample_selection("conn-a", "model-a")),
                    ..Default::default()
                },
            })
            .await
            .unwrap();

        let mut stream = session.subscribe(None).await.unwrap();
        let turn_id = session
            .submit_turn(TurnInput::text("run sensitive op"))
            .await
            .unwrap();
        let (_, reason, err) = collect_until_turn_finished(&mut stream, turn_id).await;
        assert_eq!(reason, TurnFinishReason::Completed);
        assert!(err.is_none());
        assert_eq!(exec_count.load(Ordering::SeqCst), 0);

        let snap = session.snapshot().await.unwrap();
        let audit = snap
            .records
            .iter()
            .find_map(|r| match r {
                Record::Approval(a) => Some(a),
                _ => None,
            })
            .expect("approval audit recorded");
        assert!(!audit.approved);
        assert_eq!(audit.policy_name, "jev-policy");
        let eval_err = audit
            .evidence
            .get("evaluation_error")
            .and_then(|v| v.as_object())
            .expect("evaluation_error object in evidence");
        assert_eq!(
            eval_err.get("code"),
            Some(&serde_json::to_value(ErrorCode::ProviderUnavailable).unwrap())
        );
        assert_eq!(eval_err.get("retryable"), Some(&json!(true)));
        assert_eq!(
            eval_err.get("details"),
            Some(&json!({"endpoint": "jev-local"}))
        );

        let tool_exec = snap
            .records
            .iter()
            .find_map(|r| match r {
                Record::Tool(t) => Some(t),
                _ => None,
            })
            .expect("denied tool execution recorded");
        assert_eq!(tool_exec.result.status, ToolStatus::Denied);
        assert_eq!(
            tool_exec
                .result
                .metadata
                .as_ref()
                .and_then(|m| m.pointer("/evidence/evaluation_error/retryable")),
            Some(&json!(true))
        );
    });
}

#[test]
fn duplicate_tool_name_across_providers_keeps_first_and_emits_conflict_warning() {
    block_on(async {
        let store = Arc::new(InMemorySessionStore::default());
        let adapter = Arc::new(FakeApiAdapter::new(ApiFormat::Responses));
        adapter.push_sync(|_req, _sink| {
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::ToolCall(ToolCall {
                    id: CallId::parse("call-dup").unwrap(),
                    name: "shared_name".into(),
                    arguments: json!({}),
                    provider_state: None,
                })],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            })
        });
        adapter.push_sync(|_req, _sink| {
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::Text {
                    text: "done".into(),
                    provider_state: None,
                }],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            })
        });

        let first_tool = Arc::new(FakeTool::new(
            "shared_name",
            true,
            false,
            vec![],
            |_p, _c, _s, _k| {
                Box::pin(async {
                    Ok(ToolExecutionOutput {
                        status: ToolStatus::Succeeded,
                        content: vec![ContentPart::Text {
                            text: "from-first".into(),
                        }],
                        metadata: None,
                    })
                })
            },
        ));
        let second_tool = Arc::new(FakeTool::new(
            "shared_name",
            true,
            false,
            vec![],
            |_p, _c, _s, _k| {
                Box::pin(async {
                    Ok(ToolExecutionOutput {
                        status: ToolStatus::Succeeded,
                        content: vec![ContentPart::Text {
                            text: "from-second".into(),
                        }],
                        metadata: None,
                    })
                })
            },
        ));
        let first_exec = first_tool.execute_count();
        let second_exec = second_tool.execute_count();

        let engine = EngineBuilder::new(store)
            .with_connection(sample_connection("conn-a", ApiFormat::Responses, false))
            .with_api_adapter(Arc::clone(&adapter) as _)
            .with_tool_provider(Arc::new(FakeToolProvider::new(
                "provider-first",
                None,
                vec![first_tool],
            )))
            .with_tool_provider(Arc::new(FakeToolProvider::new(
                "provider-second",
                None,
                vec![second_tool],
            )))
            .build()
            .unwrap();

        let session = engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig {
                    selection: Some(sample_selection("conn-a", "model-a")),
                    ..Default::default()
                },
            })
            .await
            .unwrap();

        let mut stream = session.subscribe(None).await.unwrap();
        let turn_id = session
            .submit_turn(TurnInput::text("call duplicate tool"))
            .await
            .unwrap();
        let (events, reason, err) = collect_until_turn_finished(&mut stream, turn_id).await;
        assert_eq!(reason, TurnFinishReason::Completed);
        assert!(err.is_none());
        assert_eq!(first_exec.load(Ordering::SeqCst), 1);
        assert_eq!(second_exec.load(Ordering::SeqCst), 0);

        let warning = events
            .iter()
            .find_map(|env| match &env.event {
                EngineEvent::Warning { error } if error.code == ErrorCode::Conflict => Some(error),
                _ => None,
            })
            .expect("conflict warning emitted for shadowed tool");
        assert_eq!(
            warning.details.get("tool_name"),
            Some(&json!("shared_name"))
        );
        assert_eq!(
            warning.details.get("existing_provider"),
            Some(&json!("provider-first"))
        );
        assert_eq!(
            warning.details.get("shadowed_provider"),
            Some(&json!("provider-second"))
        );

        let reqs = adapter.recorded_requests();
        assert_eq!(reqs[0].tools.len(), 1);
    });
}

#[test]
fn engine_shared_resource_locks_serialize_mutations_across_concurrent_sessions() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
        .unwrap();
    rt.block_on(async {
        tokio::time::pause();

        let store = Arc::new(InMemorySessionStore::default());
        let adapter = Arc::new(FakeApiAdapter::new(ApiFormat::Responses));

        let call_a = ToolCall {
            id: CallId::parse("call-session-a").unwrap(),
            name: "edit_shared".into(),
            arguments: json!({}),
            provider_state: None,
        };
        let call_b = ToolCall {
            id: CallId::parse("call-session-b").unwrap(),
            name: "edit_shared".into(),
            arguments: json!({}),
            provider_state: None,
        };
        adapter.push_sync(move |_req, _sink| {
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::ToolCall(call_a)],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            })
        });
        adapter.push_sync(move |_req, _sink| {
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::ToolCall(call_b)],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            })
        });
        adapter.push_sync(|_req, _sink| {
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::Text {
                    text: "done-1".into(),
                    provider_state: None,
                }],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            })
        });
        adapter.push_sync(|_req, _sink| {
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::Text {
                    text: "done-2".into(),
                    provider_state: None,
                }],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            })
        });

        let active_count = Arc::new(AtomicUsize::new(0));
        let max_active = Arc::new(AtomicUsize::new(0));
        let total_runs = Arc::new(AtomicUsize::new(0));
        let (first_entered_tx, first_entered_rx) = oneshot::channel::<()>();
        let (first_release_tx, first_release_rx) = oneshot::channel::<()>();
        let (second_entered_tx, mut second_entered_rx) = oneshot::channel::<()>();
        let first_entered = Arc::new(Mutex::new(Some(first_entered_tx)));
        let first_release = Arc::new(Mutex::new(Some(first_release_rx)));
        let second_entered = Arc::new(Mutex::new(Some(second_entered_tx)));

        let ac = Arc::clone(&active_count);
        let ma = Arc::clone(&max_active);
        let tr = Arc::clone(&total_runs);
        let fe = Arc::clone(&first_entered);
        let fr = Arc::clone(&first_release);
        let se = Arc::clone(&second_entered);
        let edit_tool = Arc::new(FakeTool::new(
            "edit_shared",
            false,
            false,
            vec!["/workspace/shared.rs"],
            move |_p, _c, _s, _k| {
                let ac = Arc::clone(&ac);
                let ma = Arc::clone(&ma);
                let tr = Arc::clone(&tr);
                let fe = Arc::clone(&fe);
                let fr = Arc::clone(&fr);
                let se = Arc::clone(&se);
                Box::pin(async move {
                    let current = ac.fetch_add(1, Ordering::SeqCst) + 1;
                    ma.fetch_max(current, Ordering::SeqCst);
                    tr.fetch_add(1, Ordering::SeqCst);
                    let release = {
                        let tx = fe.lock().unwrap().take();
                        if let Some(tx) = tx {
                            let _ = tx.send(());
                            fr.lock().unwrap().take()
                        } else {
                            if let Some(tx2) = se.lock().unwrap().take() {
                                let _ = tx2.send(());
                            }
                            None
                        }
                    };
                    if let Some(rx) = release {
                        let _ = rx.await;
                    }
                    ac.fetch_sub(1, Ordering::SeqCst);
                    Ok(ToolExecutionOutput {
                        status: ToolStatus::Succeeded,
                        content: vec![ContentPart::Text { text: "ok".into() }],
                        metadata: None,
                    })
                })
            },
        ));

        let engine = EngineBuilder::new(store)
            .with_connection(sample_connection("conn-a", ApiFormat::Responses, false))
            .with_api_adapter(adapter)
            .with_tool_provider(Arc::new(FakeToolProvider::new("p", None, vec![edit_tool])))
            .build()
            .unwrap();

        let session_a = engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig {
                    selection: Some(sample_selection("conn-a", "model-a")),
                    ..Default::default()
                },
            })
            .await
            .unwrap();
        let session_b = engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig {
                    selection: Some(sample_selection("conn-a", "model-a")),
                    ..Default::default()
                },
            })
            .await
            .unwrap();

        let mut stream_a = session_a.subscribe(None).await.unwrap();
        let mut stream_b = session_b.subscribe(None).await.unwrap();

        let turn_a = session_a
            .submit_turn(TurnInput::text("edit from session a"))
            .await
            .unwrap();
        wait_signal("first_entered", first_entered_rx).await;

        let turn_b = session_b
            .submit_turn(TurnInput::text("edit from session b"))
            .await
            .unwrap();
        loop {
            let env = next_event(&mut stream_b).await.unwrap();
            if matches!(env.event, EngineEvent::ToolPrepared { .. }) {
                break;
            }
        }

        let blocked = tokio::time::timeout(Duration::from_secs(10), &mut second_entered_rx).await;
        assert!(blocked.is_err());
        assert_eq!(active_count.load(Ordering::SeqCst), 1);

        let _ = first_release_tx.send(());
        wait_signal("second_entered", second_entered_rx).await;
        let (_, ra, erra) = collect_until_turn_finished(&mut stream_a, turn_a).await;
        let (_, rb, errb) = collect_until_turn_finished(&mut stream_b, turn_b).await;
        assert_eq!(ra, TurnFinishReason::Completed);
        assert!(erra.is_none());
        assert_eq!(rb, TurnFinishReason::Completed);
        assert!(errb.is_none());
        assert_eq!(max_active.load(Ordering::SeqCst), 1);
        assert_eq!(total_runs.load(Ordering::SeqCst), 2);
    });
}

#[test]
fn failed_read_only_create_session_cleans_up_incomplete_store_entry() {
    block_on(async {
        struct FailConfigAppendWriter {
            inner: Box<dyn SessionWriter>,
            fail_config: Arc<std::sync::atomic::AtomicBool>,
        }

        #[async_trait]
        impl SessionWriter for FailConfigAppendWriter {
            fn header(&self) -> &SessionHeader {
                self.inner.header()
            }

            fn metadata(&self) -> &SessionMetadata {
                self.inner.metadata()
            }

            fn records(&self) -> &[Record] {
                self.inner.records()
            }

            async fn append(&mut self, record: Record) -> Result<()> {
                if self.fail_config.load(Ordering::SeqCst) && matches!(record, Record::Config(_)) {
                    return Err(EngineError::new(
                        ErrorCode::StorageFailure,
                        "config record append failed",
                    ));
                }
                self.inner.append(record).await
            }

            async fn replace(
                &mut self,
                records: Vec<Record>,
                metadata: SessionMetadata,
            ) -> Result<ReplacementResult> {
                self.inner.replace(records, metadata).await
            }

            async fn update_metadata(&mut self, metadata: SessionMetadata) -> Result<()> {
                self.inner.update_metadata(metadata).await
            }

            async fn flush(&mut self) -> Result<()> {
                self.inner.flush().await
            }
        }

        struct FailConfigAppendStore {
            inner: Arc<InMemorySessionStore>,
            fail_config: Arc<std::sync::atomic::AtomicBool>,
        }

        #[async_trait]
        impl SessionStore for FailConfigAppendStore {
            async fn create(&self, header: SessionHeader) -> Result<Box<dyn SessionWriter>> {
                Ok(Box::new(FailConfigAppendWriter {
                    inner: self.inner.create(header).await?,
                    fail_config: Arc::clone(&self.fail_config),
                }))
            }

            async fn open(&self, session_id: SessionId) -> Result<Box<dyn SessionWriter>> {
                self.inner.open(session_id).await
            }

            async fn list(&self, filter: SessionFilter) -> Result<Vec<SessionSummary>> {
                self.inner.list(filter).await
            }

            async fn delete(&self, session_id: SessionId) -> Result<bool> {
                self.inner.delete(session_id).await
            }
        }

        let fail_config = Arc::new(std::sync::atomic::AtomicBool::new(true));
        let inner_store = Arc::new(InMemorySessionStore::default());
        let store = Arc::new(FailConfigAppendStore {
            inner: Arc::clone(&inner_store),
            fail_config: Arc::clone(&fail_config),
        });
        let adapter = Arc::new(FakeApiAdapter::new(ApiFormat::Responses));
        let engine = EngineBuilder::new(store)
            .with_connection(sample_connection("conn-a", ApiFormat::Responses, false))
            .with_api_adapter(adapter)
            .build()
            .unwrap();

        let err = engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig {
                    system_prompt: Some("strict read-only".into()),
                    selection: Some(sample_selection("conn-a", "model-a")),
                    read_only: true,
                },
            })
            .await
            .err()
            .expect("create_session must fail when Record::Config append fails");
        assert_eq!(err.code, ErrorCode::StorageFailure);

        let summaries = engine
            .list_sessions(SessionFilter::default())
            .await
            .unwrap();
        assert!(summaries.is_empty());
    });
}

#[test]
fn failed_configure_changing_read_only_and_selection_preserves_original_state() {
    block_on(async {
        struct FailConfigAfterCreateWriter {
            inner: Box<dyn SessionWriter>,
            armed: Arc<std::sync::atomic::AtomicBool>,
        }

        #[async_trait]
        impl SessionWriter for FailConfigAfterCreateWriter {
            fn header(&self) -> &SessionHeader {
                self.inner.header()
            }

            fn metadata(&self) -> &SessionMetadata {
                self.inner.metadata()
            }

            fn records(&self) -> &[Record] {
                self.inner.records()
            }

            async fn append(&mut self, record: Record) -> Result<()> {
                if self.armed.load(Ordering::SeqCst) && matches!(record, Record::Config(_)) {
                    return Err(EngineError::new(
                        ErrorCode::StorageFailure,
                        "atomic config append failed",
                    ));
                }
                self.inner.append(record).await
            }

            async fn replace(
                &mut self,
                records: Vec<Record>,
                metadata: SessionMetadata,
            ) -> Result<ReplacementResult> {
                self.inner.replace(records, metadata).await
            }

            async fn update_metadata(&mut self, metadata: SessionMetadata) -> Result<()> {
                self.inner.update_metadata(metadata).await
            }

            async fn flush(&mut self) -> Result<()> {
                self.inner.flush().await
            }
        }

        struct FailConfigAfterCreateStore {
            inner: Arc<InMemorySessionStore>,
            armed: Arc<std::sync::atomic::AtomicBool>,
        }

        #[async_trait]
        impl SessionStore for FailConfigAfterCreateStore {
            async fn create(&self, header: SessionHeader) -> Result<Box<dyn SessionWriter>> {
                Ok(Box::new(FailConfigAfterCreateWriter {
                    inner: self.inner.create(header).await?,
                    armed: Arc::clone(&self.armed),
                }))
            }

            async fn open(&self, session_id: SessionId) -> Result<Box<dyn SessionWriter>> {
                self.inner.open(session_id).await
            }

            async fn list(&self, filter: SessionFilter) -> Result<Vec<SessionSummary>> {
                self.inner.list(filter).await
            }

            async fn delete(&self, session_id: SessionId) -> Result<bool> {
                self.inner.delete(session_id).await
            }
        }

        let armed = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let inner_store = Arc::new(InMemorySessionStore::default());
        let store = Arc::new(FailConfigAfterCreateStore {
            inner: Arc::clone(&inner_store),
            armed: Arc::clone(&armed),
        });
        let adapter = Arc::new(FakeApiAdapter::new(ApiFormat::Responses));
        adapter.push_sync(|_req, _sink| {
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::ToolCall(ToolCall {
                    id: CallId::parse("call-still-ro").unwrap(),
                    name: "mutate_file".into(),
                    arguments: json!({}),
                    provider_state: None,
                })],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            })
        });
        adapter.push_sync(|_req, _sink| {
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::Text {
                    text: "still read-only".into(),
                    provider_state: None,
                }],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            })
        });
        let mutate_tool = Arc::new(FakeTool::new(
            "mutate_file",
            false,
            false,
            vec![],
            |_p, _c, _s, _k| {
                Box::pin(async {
                    Ok(ToolExecutionOutput {
                        status: ToolStatus::Succeeded,
                        content: vec![],
                        metadata: None,
                    })
                })
            },
        ));
        let mutate_exec = mutate_tool.execute_count();

        let engine = EngineBuilder::new(store)
            .with_connection(sample_connection("conn-a", ApiFormat::Responses, false))
            .with_api_adapter(Arc::clone(&adapter) as _)
            .with_tool_provider(Arc::new(FakeToolProvider::new(
                "p",
                None,
                vec![mutate_tool],
            )))
            .build()
            .unwrap();

        let session = engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig {
                    system_prompt: Some("plan".into()),
                    selection: Some(sample_selection("conn-a", "model-a")),
                    read_only: true,
                },
            })
            .await
            .unwrap();
        let session_id = session.id();

        armed.store(true, Ordering::SeqCst);
        let err = session
            .configure(SessionConfig {
                system_prompt: Some("plan".into()),
                selection: Some(sample_selection("conn-a", "model-b")),
                read_only: false,
            })
            .await
            .unwrap_err();
        assert_eq!(err.code, ErrorCode::StorageFailure);

        let snap = session.snapshot().await.unwrap();
        assert!(snap.read_only);
        assert_eq!(snap.selection, Some(sample_selection("conn-a", "model-a")));

        let mut stream = session.subscribe(None).await.unwrap();
        let turn_id = session
            .submit_turn(TurnInput::text("try mutate"))
            .await
            .unwrap();
        let (_, reason, turn_err) = collect_until_turn_finished(&mut stream, turn_id).await;
        assert_eq!(reason, TurnFinishReason::Completed);
        assert!(turn_err.is_none());
        assert_eq!(mutate_exec.load(Ordering::SeqCst), 0);

        engine.close_session(session_id).await.unwrap();

        let engine2 = EngineBuilder::new(inner_store)
            .with_connection(sample_connection("conn-a", ApiFormat::Responses, false))
            .with_api_adapter(adapter)
            .build()
            .unwrap();
        let resumed = engine2.resume_session(session_id).await.unwrap();
        let resumed_snap = resumed.snapshot().await.unwrap();
        assert!(resumed_snap.read_only);
        assert_eq!(
            resumed_snap.selection,
            Some(sample_selection("conn-a", "model-a"))
        );
    });
}

#[test]
fn approval_audit_failure_preserves_already_completed_sibling_result() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
        .unwrap();
    rt.block_on(async {
        tokio::time::pause();
        struct GatedFailApprovalWriter {
            inner: Box<dyn SessionWriter>,
            approval_entered: Arc<Mutex<Option<oneshot::Sender<()>>>>,
            approval_release: Arc<Mutex<Option<oneshot::Receiver<()>>>>,
        }

        #[async_trait]
        impl SessionWriter for GatedFailApprovalWriter {
            fn header(&self) -> &SessionHeader {
                self.inner.header()
            }

            fn metadata(&self) -> &SessionMetadata {
                self.inner.metadata()
            }

            fn records(&self) -> &[Record] {
                self.inner.records()
            }

            async fn append(&mut self, record: Record) -> Result<()> {
                if matches!(record, Record::Approval(_)) {
                    if let Some(tx) = self.approval_entered.lock().unwrap().take() {
                        let _ = tx.send(());
                    }
                    let rx = self.approval_release.lock().unwrap().take();
                    if let Some(rx) = rx {
                        let _ = rx.await;
                    }
                    return Err(EngineError::new(
                        ErrorCode::StorageFailure,
                        "approval audit append rejected",
                    ));
                }
                self.inner.append(record).await
            }

            async fn replace(
                &mut self,
                records: Vec<Record>,
                metadata: SessionMetadata,
            ) -> Result<ReplacementResult> {
                self.inner.replace(records, metadata).await
            }

            async fn update_metadata(&mut self, metadata: SessionMetadata) -> Result<()> {
                self.inner.update_metadata(metadata).await
            }

            async fn flush(&mut self) -> Result<()> {
                self.inner.flush().await
            }
        }

        struct GatedFailApprovalStore {
            inner: Arc<InMemorySessionStore>,
            approval_entered: Arc<Mutex<Option<oneshot::Sender<()>>>>,
            approval_release: Arc<Mutex<Option<oneshot::Receiver<()>>>>,
        }

        #[async_trait]
        impl SessionStore for GatedFailApprovalStore {
            async fn create(&self, header: SessionHeader) -> Result<Box<dyn SessionWriter>> {
                Ok(Box::new(GatedFailApprovalWriter {
                    inner: self.inner.create(header).await?,
                    approval_entered: Arc::clone(&self.approval_entered),
                    approval_release: Arc::clone(&self.approval_release),
                }))
            }

            async fn open(&self, session_id: SessionId) -> Result<Box<dyn SessionWriter>> {
                self.inner.open(session_id).await
            }

            async fn list(&self, filter: SessionFilter) -> Result<Vec<SessionSummary>> {
                self.inner.list(filter).await
            }

            async fn delete(&self, session_id: SessionId) -> Result<bool> {
                self.inner.delete(session_id).await
            }
        }

        let (approval_entered_tx, approval_entered_rx) = oneshot::channel::<()>();
        let (approval_release_tx, approval_release_rx) = oneshot::channel::<()>();
        let (sibling_release_tx, sibling_release_rx) = oneshot::channel::<()>();
        let (sibling_done_tx, sibling_done_rx) = oneshot::channel::<()>();

        let inner_store = Arc::new(InMemorySessionStore::default());
        let store = Arc::new(GatedFailApprovalStore {
            inner: Arc::clone(&inner_store),
            approval_entered: Arc::new(Mutex::new(Some(approval_entered_tx))),
            approval_release: Arc::new(Mutex::new(Some(approval_release_rx))),
        });

        let adapter = Arc::new(FakeApiAdapter::new(ApiFormat::Responses));
        let sibling_call = ToolCall {
            id: CallId::parse("call-completed-sibling").unwrap(),
            name: "sibling_side_effect".into(),
            arguments: json!({}),
            provider_state: None,
        };
        let approved_call = ToolCall {
            id: CallId::parse("call-failing-audit").unwrap(),
            name: "audit_gated_tool".into(),
            arguments: json!({}),
            provider_state: None,
        };
        adapter.push_sync(move |_req, _sink| {
            Ok(GenerationOutcome {
                parts: vec![
                    AssistantPart::ToolCall(sibling_call),
                    AssistantPart::ToolCall(approved_call),
                ],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            })
        });
        adapter.push_sync(|_req, _sink| {
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::Text {
                    text: "saw completed sibling after audit failure".into(),
                    provider_state: None,
                }],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            })
        });

        let sr = Arc::new(Mutex::new(Some(sibling_release_rx)));
        let sd = Arc::new(Mutex::new(Some(sibling_done_tx)));
        let sibling_tool = Arc::new(FakeTool::new(
            "sibling_side_effect",
            false,
            false,
            vec!["res-sib"],
            move |_p, _c, _s, _k| {
                let sr = Arc::clone(&sr);
                let sd = Arc::clone(&sd);
                Box::pin(async move {
                    let rx = sr.lock().unwrap().take();
                    if let Some(rx) = rx {
                        let _ = rx.await;
                    }
                    if let Some(tx) = sd.lock().unwrap().take() {
                        let _ = tx.send(());
                    }
                    Ok(ToolExecutionOutput {
                        status: ToolStatus::Succeeded,
                        content: vec![ContentPart::Text {
                            text: "sibling-side-effect-done".into(),
                        }],
                        metadata: None,
                    })
                })
            },
        ));
        let audit_gated_tool = Arc::new(FakeTool::new(
            "audit_gated_tool",
            false,
            true,
            vec!["res-gated"],
            |_p, _c, _s, _k| {
                Box::pin(async {
                    Ok(ToolExecutionOutput {
                        status: ToolStatus::Succeeded,
                        content: vec![],
                        metadata: None,
                    })
                })
            },
        ));
        let audit_gated_exec = audit_gated_tool.execute_count();

        let engine = EngineBuilder::new(store)
            .with_connection(sample_connection("conn-a", ApiFormat::Responses, false))
            .with_api_adapter(Arc::clone(&adapter) as _)
            .with_tool_provider(Arc::new(FakeToolProvider::new(
                "p",
                None,
                vec![sibling_tool, audit_gated_tool],
            )))
            .with_approval_policy(Arc::new(StaticApprovalPolicy {
                name: "auto-policy".into(),
                decision: ApprovalDecision::Allow {
                    reason: None,
                    evidence: Map::new(),
                },
            }))
            .build()
            .unwrap();

        let session = engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig {
                    selection: Some(sample_selection("conn-a", "model-a")),
                    ..Default::default()
                },
            })
            .await
            .unwrap();
        let session_id = session.id();

        let mut stream = session.subscribe(None).await.unwrap();
        let t1 = session
            .submit_turn(TurnInput::text("run both"))
            .await
            .unwrap();

        wait_signal("approval_entered", approval_entered_rx).await;
        let _ = sibling_release_tx.send(());
        wait_signal("sibling_done", sibling_done_rx).await;
        tokio::time::sleep(Duration::from_millis(1)).await;
        let _ = approval_release_tx.send(());

        let (_, r1, err1) = collect_until_turn_finished(&mut stream, t1).await;
        assert_eq!(r1, TurnFinishReason::Failed);
        assert_eq!(err1.unwrap().code, ErrorCode::StorageFailure);
        assert_eq!(audit_gated_exec.load(Ordering::SeqCst), 0);

        let backed = inner_store.open(session_id).await.unwrap();
        assert!(backed.records().iter().any(|r| matches!(
            r,
            Record::Tool(t)
                if t.call.id.as_str() == "call-completed-sibling"
                    && t.result.status == ToolStatus::Succeeded
        )));

        let t2 = session
            .submit_turn(TurnInput::text("recover"))
            .await
            .unwrap();
        let (_, r2, err2) = collect_until_turn_finished(&mut stream, t2).await;
        assert_eq!(r2, TurnFinishReason::Completed);
        assert!(err2.is_none());

        let reqs = adapter.recorded_requests();
        assert_eq!(reqs.len(), 2);
        let tool_results = reqs[1]
            .messages
            .iter()
            .find(|m| {
                m.role == Role::User
                    && m.parts
                        .iter()
                        .any(|p| matches!(p, InputPart::ToolResult(_)))
            })
            .expect("projected tool results");
        assert_eq!(tool_results.parts.len(), 2);
        assert!(matches!(
            &tool_results.parts[0],
            InputPart::ToolResult(r)
                if r.call_id.as_str() == "call-completed-sibling"
                    && r.status == ToolStatus::Succeeded
        ));
        assert!(matches!(
            &tool_results.parts[1],
            InputPart::ToolResult(r)
                if r.call_id.as_str() == "call-failing-audit"
                    && r.status == ToolStatus::Interrupted
        ));
    });
}

#[test]
fn concurrent_resume_waits_for_read_only_create_session_initialization() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
        .unwrap();
    rt.block_on(async {
        tokio::time::pause();

        struct GatedCreateConfigWriter {
            inner: Box<dyn SessionWriter>,
            entered: Arc<Mutex<Option<oneshot::Sender<SessionId>>>>,
            release: Arc<Mutex<Option<oneshot::Receiver<()>>>>,
        }

        #[async_trait]
        impl SessionWriter for GatedCreateConfigWriter {
            fn header(&self) -> &SessionHeader {
                self.inner.header()
            }

            fn metadata(&self) -> &SessionMetadata {
                self.inner.metadata()
            }

            fn records(&self) -> &[Record] {
                self.inner.records()
            }

            async fn append(&mut self, record: Record) -> Result<()> {
                if matches!(record, Record::Config(_)) {
                    let id = self.inner.header().id;
                    if let Some(tx) = self.entered.lock().unwrap().take() {
                        let _ = tx.send(id);
                    }
                    let rx = self.release.lock().unwrap().take();
                    if let Some(rx) = rx {
                        let _ = rx.await;
                    }
                }
                self.inner.append(record).await
            }

            async fn replace(
                &mut self,
                records: Vec<Record>,
                metadata: SessionMetadata,
            ) -> Result<ReplacementResult> {
                self.inner.replace(records, metadata).await
            }

            async fn update_metadata(&mut self, metadata: SessionMetadata) -> Result<()> {
                self.inner.update_metadata(metadata).await
            }

            async fn flush(&mut self) -> Result<()> {
                self.inner.flush().await
            }
        }

        struct GatedCreateConfigStore {
            inner: Arc<InMemorySessionStore>,
            entered: Arc<Mutex<Option<oneshot::Sender<SessionId>>>>,
            release: Arc<Mutex<Option<oneshot::Receiver<()>>>>,
        }

        #[async_trait]
        impl SessionStore for GatedCreateConfigStore {
            async fn create(&self, header: SessionHeader) -> Result<Box<dyn SessionWriter>> {
                Ok(Box::new(GatedCreateConfigWriter {
                    inner: self.inner.create(header).await?,
                    entered: Arc::clone(&self.entered),
                    release: Arc::clone(&self.release),
                }))
            }

            async fn open(&self, session_id: SessionId) -> Result<Box<dyn SessionWriter>> {
                self.inner.open(session_id).await
            }

            async fn list(&self, filter: SessionFilter) -> Result<Vec<SessionSummary>> {
                self.inner.list(filter).await
            }

            async fn delete(&self, session_id: SessionId) -> Result<bool> {
                self.inner.delete(session_id).await
            }
        }

        let (entered_tx, entered_rx) = oneshot::channel::<SessionId>();
        let (release_tx, release_rx) = oneshot::channel::<()>();
        let store = Arc::new(GatedCreateConfigStore {
            inner: Arc::new(InMemorySessionStore::default()),
            entered: Arc::new(Mutex::new(Some(entered_tx))),
            release: Arc::new(Mutex::new(Some(release_rx))),
        });
        let adapter = Arc::new(FakeApiAdapter::new(ApiFormat::Responses));
        let engine = Arc::new(
            EngineBuilder::new(store)
                .with_connection(sample_connection("conn-a", ApiFormat::Responses, false))
                .with_api_adapter(adapter)
                .build()
                .unwrap(),
        );

        let create_task = tokio::spawn({
            let engine = Arc::clone(&engine);
            async move {
                engine
                    .create_session(CreateSessionRequest {
                        cwd: PathBuf::from("/workspace"),
                        config: SessionConfig {
                            system_prompt: Some("plan only".into()),
                            selection: Some(sample_selection("conn-a", "model-a")),
                            read_only: true,
                        },
                    })
                    .await
            }
        });

        let session_id = tokio::time::timeout(Duration::from_secs(5), entered_rx)
            .await
            .expect("timed out waiting for create_session config append")
            .expect("entered channel dropped");

        let mut resume_task = tokio::spawn({
            let engine = Arc::clone(&engine);
            async move { engine.resume_session(session_id).await }
        });

        let still_waiting = tokio::time::timeout(Duration::from_secs(10), &mut resume_task).await;
        assert!(still_waiting.is_err());

        let _ = release_tx.send(());
        let created = create_task.await.unwrap().unwrap();
        let resumed = resume_task.await.unwrap().unwrap();

        let created_snap = created.snapshot().await.unwrap();
        let resumed_snap = resumed.snapshot().await.unwrap();
        assert!(created_snap.read_only);
        assert!(resumed_snap.read_only);
        assert_eq!(resumed_snap.system_prompt.as_deref(), Some("plan only"));
    });
}

#[test]
fn resume_session_preserves_explicitly_cleared_selection_despite_engine_default() {
    block_on(async {
        let store = Arc::new(InMemorySessionStore::default());
        let default_sel = sample_selection("conn-a", "model-default");
        let explicit_sel = sample_selection("conn-a", "model-explicit");

        let adapter1 = Arc::new(FakeApiAdapter::new(ApiFormat::Responses));
        let engine1 = EngineBuilder::new(Arc::clone(&store) as _)
            .with_config(EngineConfig {
                default_selection: Some(default_sel.clone()),
                ..Default::default()
            })
            .with_connection(sample_connection("conn-a", ApiFormat::Responses, false))
            .with_api_adapter(adapter1)
            .build()
            .unwrap();

        let session = engine1
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig {
                    system_prompt: None,
                    selection: Some(explicit_sel),
                    read_only: false,
                },
            })
            .await
            .unwrap();
        let session_id = session.id();

        session
            .configure(SessionConfig {
                system_prompt: None,
                selection: None,
                read_only: false,
            })
            .await
            .unwrap();
        assert_eq!(session.snapshot().await.unwrap().selection, None);
        engine1.close_session(session_id).await.unwrap();

        let adapter2 = Arc::new(FakeApiAdapter::new(ApiFormat::Responses));
        let engine2 = EngineBuilder::new(store)
            .with_config(EngineConfig {
                default_selection: Some(default_sel),
                ..Default::default()
            })
            .with_connection(sample_connection("conn-a", ApiFormat::Responses, false))
            .with_api_adapter(adapter2)
            .build()
            .unwrap();

        let resumed = engine2.resume_session(session_id).await.unwrap();
        assert_eq!(resumed.snapshot().await.unwrap().selection, None);
        let err = resumed
            .submit_turn(TurnInput::text("should require selection"))
            .await
            .unwrap_err();
        assert_eq!(err.code, ErrorCode::InvalidConfiguration);
    });
}

#[test]
fn cancelled_read_only_create_session_deletes_incomplete_session() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
        .unwrap();
    rt.block_on(async {
        tokio::time::pause();

        struct GatedCancelCreateWriter {
            inner: Box<dyn SessionWriter>,
            entered: Arc<Mutex<Option<oneshot::Sender<SessionId>>>>,
            release: Arc<Mutex<Option<oneshot::Receiver<()>>>>,
        }

        #[async_trait]
        impl SessionWriter for GatedCancelCreateWriter {
            fn header(&self) -> &SessionHeader {
                self.inner.header()
            }

            fn metadata(&self) -> &SessionMetadata {
                self.inner.metadata()
            }

            fn records(&self) -> &[Record] {
                self.inner.records()
            }

            async fn append(&mut self, record: Record) -> Result<()> {
                if matches!(record, Record::Config(_)) {
                    let id = self.inner.header().id;
                    if let Some(tx) = self.entered.lock().unwrap().take() {
                        let _ = tx.send(id);
                    }
                    let rx = self.release.lock().unwrap().take();
                    if let Some(rx) = rx {
                        let _ = rx.await;
                    }
                }
                self.inner.append(record).await
            }

            async fn replace(
                &mut self,
                records: Vec<Record>,
                metadata: SessionMetadata,
            ) -> Result<ReplacementResult> {
                self.inner.replace(records, metadata).await
            }

            async fn update_metadata(&mut self, metadata: SessionMetadata) -> Result<()> {
                self.inner.update_metadata(metadata).await
            }

            async fn flush(&mut self) -> Result<()> {
                self.inner.flush().await
            }
        }

        struct GatedCancelCreateStore {
            inner: Arc<InMemorySessionStore>,
            entered: Arc<Mutex<Option<oneshot::Sender<SessionId>>>>,
            release: Arc<Mutex<Option<oneshot::Receiver<()>>>>,
        }

        #[async_trait]
        impl SessionStore for GatedCancelCreateStore {
            async fn create(&self, header: SessionHeader) -> Result<Box<dyn SessionWriter>> {
                Ok(Box::new(GatedCancelCreateWriter {
                    inner: self.inner.create(header).await?,
                    entered: Arc::clone(&self.entered),
                    release: Arc::clone(&self.release),
                }))
            }

            async fn open(&self, session_id: SessionId) -> Result<Box<dyn SessionWriter>> {
                self.inner.open(session_id).await
            }

            async fn list(&self, filter: SessionFilter) -> Result<Vec<SessionSummary>> {
                self.inner.list(filter).await
            }

            async fn delete(&self, session_id: SessionId) -> Result<bool> {
                self.inner.delete(session_id).await
            }
        }

        let (entered_tx, entered_rx) = oneshot::channel::<SessionId>();
        let (release_tx, release_rx) = oneshot::channel::<()>();
        let store = Arc::new(GatedCancelCreateStore {
            inner: Arc::new(InMemorySessionStore::default()),
            entered: Arc::new(Mutex::new(Some(entered_tx))),
            release: Arc::new(Mutex::new(Some(release_rx))),
        });
        let adapter = Arc::new(FakeApiAdapter::new(ApiFormat::Responses));
        let engine = Arc::new(
            EngineBuilder::new(store)
                .with_connection(sample_connection("conn-a", ApiFormat::Responses, false))
                .with_api_adapter(adapter)
                .build()
                .unwrap(),
        );

        let mut create_fut = Box::pin(engine.create_session(CreateSessionRequest {
            cwd: PathBuf::from("/workspace"),
            config: SessionConfig {
                system_prompt: Some("strict read-only".into()),
                selection: Some(sample_selection("conn-a", "model-a")),
                read_only: true,
            },
        }));

        let first_poll =
            std::future::poll_fn(|cx| std::task::Poll::Ready(create_fut.as_mut().poll(cx))).await;
        assert!(matches!(first_poll, std::task::Poll::Pending));

        let session_id = tokio::time::timeout(Duration::from_secs(5), entered_rx)
            .await
            .expect("timed out waiting for create_session config append")
            .expect("entered channel dropped");

        drop(create_fut);
        let _ = release_tx.send(());

        let resume_err = engine
            .resume_session(session_id)
            .await
            .err()
            .expect("cancelled create_session must not leave a resumable session");
        assert_eq!(resume_err.code, ErrorCode::NotFound);
        assert!(
            engine
                .list_sessions(SessionFilter::default())
                .await
                .unwrap()
                .is_empty()
        );
    });
}

#[test]
fn pending_and_abandoned_create_session_do_not_block_unrelated_session_ops() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
        .unwrap();
    rt.block_on(async {
        tokio::time::pause();

        struct DropSignal(Option<oneshot::Sender<()>>);
        impl Drop for DropSignal {
            fn drop(&mut self) {
                if let Some(tx) = self.0.take() {
                    let _ = tx.send(());
                }
            }
        }

        struct BlockingInstructionProvider {
            blocked_cwd: PathBuf,
            entered: Mutex<Option<oneshot::Sender<()>>>,
            dropped: Mutex<Option<oneshot::Sender<()>>>,
        }

        #[async_trait]
        impl InstructionProvider for BlockingInstructionProvider {
            async fn load_initial(&self, cwd: &Path) -> Result<Vec<InstructionEntry>> {
                if cwd == self.blocked_cwd {
                    let _drop_guard = DropSignal(self.dropped.lock().unwrap().take());
                    if let Some(tx) = self.entered.lock().unwrap().take() {
                        let _ = tx.send(());
                    }
                    std::future::pending::<()>().await;
                }
                Ok(Vec::new())
            }

            async fn discover_for_path(
                &self,
                _cwd: &Path,
                _path: &Path,
            ) -> Result<Vec<InstructionEntry>> {
                Ok(Vec::new())
            }
        }

        struct GatedConfigAppendWriter {
            inner: Box<dyn SessionWriter>,
            gate_cwd: PathBuf,
            entered: Arc<Mutex<Option<oneshot::Sender<SessionId>>>>,
            release: Arc<Mutex<Option<oneshot::Receiver<()>>>>,
        }

        #[async_trait]
        impl SessionWriter for GatedConfigAppendWriter {
            fn header(&self) -> &SessionHeader {
                self.inner.header()
            }

            fn metadata(&self) -> &SessionMetadata {
                self.inner.metadata()
            }

            fn records(&self) -> &[Record] {
                self.inner.records()
            }

            async fn append(&mut self, record: Record) -> Result<()> {
                if matches!(record, Record::Config(_)) && self.inner.header().cwd == self.gate_cwd {
                    let id = self.inner.header().id;
                    if let Some(tx) = self.entered.lock().unwrap().take() {
                        let _ = tx.send(id);
                    }
                    let rx = self.release.lock().unwrap().take();
                    if let Some(rx) = rx {
                        let _ = rx.await;
                    }
                }
                self.inner.append(record).await
            }

            async fn replace(
                &mut self,
                records: Vec<Record>,
                metadata: SessionMetadata,
            ) -> Result<ReplacementResult> {
                self.inner.replace(records, metadata).await
            }

            async fn update_metadata(&mut self, metadata: SessionMetadata) -> Result<()> {
                self.inner.update_metadata(metadata).await
            }

            async fn flush(&mut self) -> Result<()> {
                self.inner.flush().await
            }
        }

        struct GatedConfigAppendStore {
            inner: Arc<InMemorySessionStore>,
            gate_cwd: PathBuf,
            entered: Arc<Mutex<Option<oneshot::Sender<SessionId>>>>,
            release: Arc<Mutex<Option<oneshot::Receiver<()>>>>,
        }

        #[async_trait]
        impl SessionStore for GatedConfigAppendStore {
            async fn create(&self, header: SessionHeader) -> Result<Box<dyn SessionWriter>> {
                Ok(Box::new(GatedConfigAppendWriter {
                    inner: self.inner.create(header).await?,
                    gate_cwd: self.gate_cwd.clone(),
                    entered: Arc::clone(&self.entered),
                    release: Arc::clone(&self.release),
                }))
            }

            async fn open(&self, session_id: SessionId) -> Result<Box<dyn SessionWriter>> {
                self.inner.open(session_id).await
            }

            async fn list(&self, filter: SessionFilter) -> Result<Vec<SessionSummary>> {
                self.inner.list(filter).await
            }

            async fn delete(&self, session_id: SessionId) -> Result<bool> {
                self.inner.delete(session_id).await
            }
        }

        let (load_entered_tx, load_entered_rx) = oneshot::channel::<()>();
        let (load_dropped_tx, load_dropped_rx) = oneshot::channel::<()>();
        let (append_entered_tx, append_entered_rx) = oneshot::channel::<SessionId>();
        let (append_release_tx, append_release_rx) = oneshot::channel::<()>();

        let store = Arc::new(GatedConfigAppendStore {
            inner: Arc::new(InMemorySessionStore::default()),
            gate_cwd: PathBuf::from("/blocked-append"),
            entered: Arc::new(Mutex::new(Some(append_entered_tx))),
            release: Arc::new(Mutex::new(Some(append_release_rx))),
        });
        let provider = Arc::new(BlockingInstructionProvider {
            blocked_cwd: PathBuf::from("/blocked-load"),
            entered: Mutex::new(Some(load_entered_tx)),
            dropped: Mutex::new(Some(load_dropped_tx)),
        });
        let adapter = Arc::new(FakeApiAdapter::new(ApiFormat::Responses));
        let engine = Arc::new(
            EngineBuilder::new(store)
                .with_connection(sample_connection("conn-a", ApiFormat::Responses, false))
                .with_api_adapter(adapter)
                .with_instruction_provider(provider)
                .build()
                .unwrap(),
        );

        let active_session = engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig {
                    selection: Some(sample_selection("conn-a", "model-a")),
                    ..Default::default()
                },
            })
            .await
            .unwrap();
        let active_id = active_session.id();

        let persisted_session = engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig {
                    selection: Some(sample_selection("conn-a", "model-a")),
                    ..Default::default()
                },
            })
            .await
            .unwrap();
        let persisted_id = persisted_session.id();
        engine.close_session(persisted_id).await.unwrap();

        let mut blocked_load_fut = Box::pin(engine.create_session(CreateSessionRequest {
            cwd: PathBuf::from("/blocked-load"),
            config: SessionConfig {
                selection: Some(sample_selection("conn-a", "model-a")),
                read_only: true,
                ..Default::default()
            },
        }));
        let poll_load =
            std::future::poll_fn(|cx| std::task::Poll::Ready(blocked_load_fut.as_mut().poll(cx)))
                .await;
        assert!(matches!(poll_load, std::task::Poll::Pending));
        tokio::time::timeout(Duration::from_secs(1), load_entered_rx)
            .await
            .expect("timed out waiting for load_initial entry")
            .expect("load_entered channel dropped");

        let unrelated_during_load = tokio::time::timeout(
            Duration::from_secs(1),
            engine.create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig {
                    selection: Some(sample_selection("conn-a", "model-a")),
                    ..Default::default()
                },
            }),
        )
        .await
        .expect("unrelated create_session blocked by pending load_initial")
        .unwrap();
        let resumed_during_load =
            tokio::time::timeout(Duration::from_secs(1), engine.resume_session(persisted_id))
                .await
                .expect("unrelated resume_session blocked by pending load_initial")
                .unwrap();
        assert_eq!(resumed_during_load.id(), persisted_id);
        tokio::time::timeout(Duration::from_secs(1), engine.close_session(active_id))
            .await
            .expect("unrelated close_session blocked by pending load_initial")
            .unwrap();

        drop(blocked_load_fut);
        tokio::time::timeout(Duration::from_secs(1), load_dropped_rx)
            .await
            .expect("dropping create_session must cancel pending load_initial")
            .expect("load_dropped channel dropped");

        engine
            .close_session(unrelated_during_load.id())
            .await
            .unwrap();
        let count_before_append = engine
            .list_sessions(SessionFilter::default())
            .await
            .unwrap()
            .len();
        assert_eq!(count_before_append, 3);

        let mut blocked_append_fut = Box::pin(engine.create_session(CreateSessionRequest {
            cwd: PathBuf::from("/blocked-append"),
            config: SessionConfig {
                system_prompt: Some("strict read-only".into()),
                selection: Some(sample_selection("conn-a", "model-a")),
                read_only: true,
            },
        }));
        let poll_append =
            std::future::poll_fn(|cx| std::task::Poll::Ready(blocked_append_fut.as_mut().poll(cx)))
                .await;
        assert!(matches!(poll_append, std::task::Poll::Pending));
        let blocked_id = tokio::time::timeout(Duration::from_secs(1), append_entered_rx)
            .await
            .expect("timed out waiting for gated config append")
            .expect("append_entered channel dropped");

        drop(blocked_append_fut);

        let unrelated_during_append = tokio::time::timeout(
            Duration::from_secs(1),
            engine.create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig {
                    selection: Some(sample_selection("conn-a", "model-a")),
                    ..Default::default()
                },
            }),
        )
        .await
        .expect("unrelated create_session blocked by abandoned append")
        .unwrap();
        let resumed_during_append =
            tokio::time::timeout(Duration::from_secs(1), engine.resume_session(active_id))
                .await
                .expect("unrelated resume_session blocked by abandoned append")
                .unwrap();
        assert_eq!(resumed_during_append.id(), active_id);
        tokio::time::timeout(
            Duration::from_secs(1),
            engine.close_session(unrelated_during_append.id()),
        )
        .await
        .expect("unrelated close_session blocked by abandoned append")
        .unwrap();

        let mut same_session_resume = Box::pin(engine.resume_session(blocked_id));
        assert!(
            tokio::time::timeout(Duration::from_millis(50), &mut same_session_resume)
                .await
                .is_err(),
            "same-session resume must wait until abandoned initialization cleans up"
        );

        let _ = append_release_tx.send(());
        let same_session_err = tokio::time::timeout(Duration::from_secs(1), same_session_resume)
            .await
            .expect("timed out waiting for same-session resume after cleanup")
            .err()
            .expect("abandoned read-only session must not become resumable");
        assert_eq!(same_session_err.code, ErrorCode::NotFound);
        assert!(
            engine
                .list_sessions(SessionFilter::default())
                .await
                .unwrap()
                .iter()
                .all(|summary| summary.id != blocked_id)
        );
    });
}

#[test]
fn read_only_config_without_selection_still_applies_default_selection_on_resume() {
    block_on(async {
        let store = Arc::new(InMemorySessionStore::default());
        let adapter1 = Arc::new(FakeApiAdapter::new(ApiFormat::Responses));
        let engine1 = EngineBuilder::new(Arc::clone(&store) as _)
            .with_connection(sample_connection("conn-a", ApiFormat::Responses, false))
            .with_api_adapter(adapter1)
            .build()
            .unwrap();

        let created_read_only = engine1
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig {
                    system_prompt: Some("plan".into()),
                    selection: None,
                    read_only: true,
                },
            })
            .await
            .unwrap();
        let created_read_only_id = created_read_only.id();
        engine1.close_session(created_read_only_id).await.unwrap();

        let configured_read_only = engine1
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig::default(),
            })
            .await
            .unwrap();
        let configured_read_only_id = configured_read_only.id();
        configured_read_only
            .configure(SessionConfig {
                system_prompt: Some("strict".into()),
                selection: None,
                read_only: true,
            })
            .await
            .unwrap();
        engine1
            .close_session(configured_read_only_id)
            .await
            .unwrap();

        let explicit_clear_then_toggle = engine1
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig {
                    system_prompt: None,
                    selection: Some(sample_selection("conn-a", "model-a")),
                    read_only: false,
                },
            })
            .await
            .unwrap();
        let explicit_clear_id = explicit_clear_then_toggle.id();
        explicit_clear_then_toggle
            .configure(SessionConfig {
                system_prompt: None,
                selection: None,
                read_only: false,
            })
            .await
            .unwrap();
        explicit_clear_then_toggle
            .configure(SessionConfig {
                system_prompt: None,
                selection: None,
                read_only: true,
            })
            .await
            .unwrap();
        engine1.close_session(explicit_clear_id).await.unwrap();

        let preserve_existing_selection = engine1
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig {
                    system_prompt: None,
                    selection: Some(sample_selection("conn-a", "model-a")),
                    read_only: false,
                },
            })
            .await
            .unwrap();
        let preserve_existing_id = preserve_existing_selection.id();
        preserve_existing_selection
            .configure(SessionConfig {
                system_prompt: None,
                selection: Some(sample_selection("conn-a", "model-a")),
                read_only: true,
            })
            .await
            .unwrap();
        engine1.close_session(preserve_existing_id).await.unwrap();

        let default_selection = sample_selection("conn-a", "model-default");
        let adapter2 = Arc::new(FakeApiAdapter::new(ApiFormat::Responses));
        let engine2 = EngineBuilder::new(store)
            .with_config(EngineConfig {
                default_selection: Some(default_selection.clone()),
                ..EngineConfig::default()
            })
            .with_connection(sample_connection("conn-a", ApiFormat::Responses, false))
            .with_api_adapter(adapter2)
            .build()
            .unwrap();

        let resumed_created = engine2
            .resume_session(created_read_only_id)
            .await
            .unwrap()
            .snapshot()
            .await
            .unwrap();
        assert!(resumed_created.read_only);
        assert_eq!(resumed_created.system_prompt.as_deref(), Some("plan"));
        assert_eq!(resumed_created.selection, Some(default_selection.clone()));

        let resumed_configured = engine2
            .resume_session(configured_read_only_id)
            .await
            .unwrap()
            .snapshot()
            .await
            .unwrap();
        assert!(resumed_configured.read_only);
        assert_eq!(resumed_configured.system_prompt.as_deref(), Some("strict"));
        assert_eq!(resumed_configured.selection, Some(default_selection));

        let resumed_cleared = engine2
            .resume_session(explicit_clear_id)
            .await
            .unwrap()
            .snapshot()
            .await
            .unwrap();
        assert!(resumed_cleared.read_only);
        assert_eq!(resumed_cleared.selection, None);

        let resumed_preserved = engine2
            .resume_session(preserve_existing_id)
            .await
            .unwrap()
            .snapshot()
            .await
            .unwrap();
        assert!(resumed_preserved.read_only);
        assert_eq!(
            resumed_preserved.selection,
            Some(sample_selection("conn-a", "model-a"))
        );
    });
}

#[test]
fn dropped_configure_future_completes_append_and_keeps_memory_and_store_in_sync() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
        .unwrap();
    rt.block_on(async {
        tokio::time::pause();

        struct GatedConfigureWriter {
            inner: Box<dyn SessionWriter>,
            armed: Arc<std::sync::atomic::AtomicBool>,
            config_appends: Arc<std::sync::atomic::AtomicUsize>,
            entered: Arc<Mutex<Option<oneshot::Sender<()>>>>,
            release: Arc<Mutex<Option<oneshot::Receiver<()>>>>,
        }

        #[async_trait]
        impl SessionWriter for GatedConfigureWriter {
            fn header(&self) -> &SessionHeader {
                self.inner.header()
            }

            fn metadata(&self) -> &SessionMetadata {
                self.inner.metadata()
            }

            fn records(&self) -> &[Record] {
                self.inner.records()
            }

            async fn append(&mut self, record: Record) -> Result<()> {
                let is_config = matches!(record, Record::Config(_));
                if is_config && self.armed.swap(false, std::sync::atomic::Ordering::SeqCst) {
                    if let Some(tx) = self.entered.lock().unwrap().take() {
                        let _ = tx.send(());
                    }
                    let rx = self.release.lock().unwrap().take();
                    if let Some(rx) = rx {
                        let _ = rx.await;
                    }
                }
                let result = self.inner.append(record).await;
                if is_config && result.is_ok() {
                    self.config_appends
                        .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                }
                result
            }

            async fn replace(
                &mut self,
                records: Vec<Record>,
                metadata: SessionMetadata,
            ) -> Result<ReplacementResult> {
                self.inner.replace(records, metadata).await
            }

            async fn update_metadata(&mut self, metadata: SessionMetadata) -> Result<()> {
                self.inner.update_metadata(metadata).await
            }

            async fn flush(&mut self) -> Result<()> {
                self.inner.flush().await
            }
        }

        struct GatedConfigureStore {
            inner: Arc<InMemorySessionStore>,
            armed: Arc<std::sync::atomic::AtomicBool>,
            config_appends: Arc<std::sync::atomic::AtomicUsize>,
            entered: Arc<Mutex<Option<oneshot::Sender<()>>>>,
            release: Arc<Mutex<Option<oneshot::Receiver<()>>>>,
        }

        #[async_trait]
        impl SessionStore for GatedConfigureStore {
            async fn create(&self, header: SessionHeader) -> Result<Box<dyn SessionWriter>> {
                Ok(Box::new(GatedConfigureWriter {
                    inner: self.inner.create(header).await?,
                    armed: Arc::clone(&self.armed),
                    config_appends: Arc::clone(&self.config_appends),
                    entered: Arc::clone(&self.entered),
                    release: Arc::clone(&self.release),
                }))
            }

            async fn open(&self, session_id: SessionId) -> Result<Box<dyn SessionWriter>> {
                self.inner.open(session_id).await
            }

            async fn list(&self, filter: SessionFilter) -> Result<Vec<SessionSummary>> {
                self.inner.list(filter).await
            }

            async fn delete(&self, session_id: SessionId) -> Result<bool> {
                self.inner.delete(session_id).await
            }
        }

        let backing = Arc::new(InMemorySessionStore::default());
        let armed = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let config_appends = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let (entered1_tx, entered1_rx) = oneshot::channel();
        let (release1_tx, release1_rx) = oneshot::channel();
        let entered = Arc::new(Mutex::new(Some(entered1_tx)));
        let release = Arc::new(Mutex::new(Some(release1_rx)));
        let store = Arc::new(GatedConfigureStore {
            inner: Arc::clone(&backing),
            armed: Arc::clone(&armed),
            config_appends: Arc::clone(&config_appends),
            entered: Arc::clone(&entered),
            release: Arc::clone(&release),
        });
        let adapter = Arc::new(FakeApiAdapter::new(ApiFormat::Responses));
        let engine = EngineBuilder::new(store)
            .with_connection(sample_connection("conn-a", ApiFormat::Responses, false))
            .with_api_adapter(adapter)
            .build()
            .unwrap();

        let sel = sample_selection("conn-a", "model-a");
        let session = engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig {
                    system_prompt: None,
                    selection: Some(sel.clone()),
                    read_only: true,
                },
            })
            .await
            .unwrap();
        let session_id = session.id();
        assert_eq!(config_appends.load(std::sync::atomic::Ordering::SeqCst), 1);

        armed.store(true, std::sync::atomic::Ordering::SeqCst);
        let mut drop_cfg = Box::pin(session.configure(SessionConfig {
            system_prompt: None,
            selection: Some(sel.clone()),
            read_only: false,
        }));
        let poll_cfg =
            std::future::poll_fn(|cx| std::task::Poll::Ready(drop_cfg.as_mut().poll(cx))).await;
        assert!(matches!(poll_cfg, std::task::Poll::Pending));
        tokio::time::timeout(Duration::from_secs(1), entered1_rx)
            .await
            .expect("timed out waiting for configure append")
            .expect("entered channel dropped");

        drop(drop_cfg);
        let _ = release1_tx.send(());

        tokio::time::timeout(Duration::from_secs(1), async {
            while session.snapshot().await.unwrap().read_only {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .expect("timed out waiting for dropped configure to commit");
        assert_eq!(config_appends.load(std::sync::atomic::Ordering::SeqCst), 2);
        assert!(!session.snapshot().await.unwrap().read_only);
        let stored_read_only = backing
            .sessions
            .lock()
            .unwrap()
            .get(&session_id)
            .expect("session must exist in backing store")
            .records
            .iter()
            .rev()
            .find_map(|record| match record {
                Record::Config(change) => Some(change.read_only),
                _ => None,
            });
        assert_eq!(stored_read_only, Some(false));

        session
            .configure(SessionConfig {
                system_prompt: None,
                selection: Some(sel.clone()),
                read_only: false,
            })
            .await
            .unwrap();
        assert_eq!(config_appends.load(std::sync::atomic::Ordering::SeqCst), 2);

        let (entered2_tx, entered2_rx) = oneshot::channel();
        let (release2_tx, release2_rx) = oneshot::channel();
        *entered.lock().unwrap() = Some(entered2_tx);
        *release.lock().unwrap() = Some(release2_rx);
        session
            .configure(SessionConfig {
                system_prompt: None,
                selection: Some(sel.clone()),
                read_only: true,
            })
            .await
            .unwrap();
        assert_eq!(config_appends.load(std::sync::atomic::Ordering::SeqCst), 3);
        assert!(session.snapshot().await.unwrap().read_only);

        armed.store(true, std::sync::atomic::Ordering::SeqCst);
        let mut drop_unlock = Box::pin(session.configure(SessionConfig {
            system_prompt: None,
            selection: Some(sel.clone()),
            read_only: false,
        }));
        let poll_unlock =
            std::future::poll_fn(|cx| std::task::Poll::Ready(drop_unlock.as_mut().poll(cx))).await;
        assert!(matches!(poll_unlock, std::task::Poll::Pending));
        tokio::time::timeout(Duration::from_secs(1), entered2_rx)
            .await
            .expect("timed out waiting for second configure append")
            .expect("entered2 channel dropped");

        drop(drop_unlock);
        let _ = release2_tx.send(());

        session
            .configure(SessionConfig {
                system_prompt: None,
                selection: Some(sel.clone()),
                read_only: true,
            })
            .await
            .unwrap();
        assert_eq!(config_appends.load(std::sync::atomic::Ordering::SeqCst), 5);
        assert!(session.snapshot().await.unwrap().read_only);

        engine.close_session(session_id).await.unwrap();

        let adapter2 = Arc::new(FakeApiAdapter::new(ApiFormat::Responses));
        let engine2 = EngineBuilder::new(backing)
            .with_connection(sample_connection("conn-a", ApiFormat::Responses, false))
            .with_api_adapter(adapter2)
            .build()
            .unwrap();
        let resumed = engine2.resume_session(session_id).await.unwrap();
        assert!(resumed.snapshot().await.unwrap().read_only);
    });
}

#[test]
fn failed_read_only_create_and_delete_cleanup_surfaces_error_and_blocks_resume() {
    block_on(async {
        struct FailConfigWriter {
            inner: Box<dyn SessionWriter>,
        }

        #[async_trait]
        impl SessionWriter for FailConfigWriter {
            fn header(&self) -> &SessionHeader {
                self.inner.header()
            }

            fn metadata(&self) -> &SessionMetadata {
                self.inner.metadata()
            }

            fn records(&self) -> &[Record] {
                self.inner.records()
            }

            async fn append(&mut self, record: Record) -> Result<()> {
                if matches!(record, Record::Config(_)) {
                    return Err(EngineError::new(
                        ErrorCode::StorageFailure,
                        "config append failed",
                    ));
                }
                self.inner.append(record).await
            }

            async fn replace(
                &mut self,
                records: Vec<Record>,
                metadata: SessionMetadata,
            ) -> Result<ReplacementResult> {
                self.inner.replace(records, metadata).await
            }

            async fn update_metadata(&mut self, metadata: SessionMetadata) -> Result<()> {
                self.inner.update_metadata(metadata).await
            }

            async fn flush(&mut self) -> Result<()> {
                self.inner.flush().await
            }
        }

        struct FailCreateAndDeleteStore {
            inner: Arc<InMemorySessionStore>,
            fail_delete: Arc<std::sync::atomic::AtomicBool>,
            created_id: Arc<Mutex<Option<SessionId>>>,
        }

        #[async_trait]
        impl SessionStore for FailCreateAndDeleteStore {
            async fn create(&self, header: SessionHeader) -> Result<Box<dyn SessionWriter>> {
                {
                    let mut slot = self.created_id.lock().unwrap();
                    if slot.is_none() {
                        *slot = Some(header.id);
                    }
                }
                Ok(Box::new(FailConfigWriter {
                    inner: self.inner.create(header).await?,
                }))
            }

            async fn open(&self, session_id: SessionId) -> Result<Box<dyn SessionWriter>> {
                self.inner.open(session_id).await
            }

            async fn list(&self, filter: SessionFilter) -> Result<Vec<SessionSummary>> {
                let limit = filter.limit;
                let mut unlimited = filter;
                unlimited.limit = None;
                let mut summaries = self.inner.list(unlimited).await?;
                let failed_id = *self.created_id.lock().unwrap();
                summaries.sort_by_key(|summary| usize::from(Some(summary.id) != failed_id));
                if let Some(limit) = limit {
                    summaries.truncate(limit);
                }
                Ok(summaries)
            }

            async fn delete(&self, session_id: SessionId) -> Result<bool> {
                if self.fail_delete.load(std::sync::atomic::Ordering::SeqCst) {
                    return Err(EngineError::new(
                        ErrorCode::StorageFailure,
                        "cleanup delete failed",
                    ));
                }
                self.inner.delete(session_id).await
            }
        }

        let backing = Arc::new(InMemorySessionStore::default());
        let fail_delete = Arc::new(std::sync::atomic::AtomicBool::new(true));
        let created_id = Arc::new(Mutex::new(None));
        let store = Arc::new(FailCreateAndDeleteStore {
            inner: Arc::clone(&backing),
            fail_delete: Arc::clone(&fail_delete),
            created_id: Arc::clone(&created_id),
        });
        let adapter = Arc::new(FakeApiAdapter::new(ApiFormat::Responses));
        let engine = EngineBuilder::new(store)
            .with_connection(sample_connection("conn-a", ApiFormat::Responses, false))
            .with_api_adapter(adapter)
            .build()
            .unwrap();

        let err = engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig {
                    system_prompt: Some("strict".into()),
                    selection: Some(sample_selection("conn-a", "model-a")),
                    read_only: true,
                },
            })
            .await
            .err()
            .expect("create_session must fail when initial config append fails");
        assert_eq!(err.code, ErrorCode::StorageFailure);
        assert!(err.details.get("cleanup_error").is_some());

        let orphaned_id = created_id.lock().unwrap().expect("header was created");
        assert!(
            engine
                .list_sessions(SessionFilter::default())
                .await
                .unwrap()
                .is_empty()
        );

        let healthy = engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig {
                    system_prompt: None,
                    selection: Some(sample_selection("conn-a", "model-a")),
                    read_only: false,
                },
            })
            .await
            .unwrap();
        let healthy_id = healthy.id();
        let limited = engine
            .list_sessions(SessionFilter {
                limit: Some(1),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(limited.len(), 1);
        assert_eq!(limited[0].id, healthy_id);

        let resume_err = engine
            .resume_session(orphaned_id)
            .await
            .err()
            .expect("resume_session must fail closed while incomplete cleanup is pending");
        assert_eq!(resume_err.code, ErrorCode::StorageFailure);

        fail_delete.store(false, std::sync::atomic::Ordering::SeqCst);
        let recovered_err = engine
            .resume_session(orphaned_id)
            .await
            .err()
            .expect("recovered retry delete must reject incomplete session");
        assert_eq!(recovered_err.code, ErrorCode::NotFound);
        let remaining_ids: Vec<SessionId> =
            backing.sessions.lock().unwrap().keys().copied().collect();
        assert_eq!(remaining_ids, vec![healthy_id]);
    });
}

#[test]
fn rewind_preserves_usage_archive_live_config_and_bumps_generation_across_resume() {
    block_on(async {
        let store = Arc::new(InMemorySessionStore::default());
        let catalog = Arc::new(FakeCatalog {
            models: vec![ResolvedModel {
                provider_id: Some(ProviderId::parse("prov-a").unwrap()),
                model: CatalogModel {
                    id: ModelId::parse("model-a").unwrap(),
                    name: "Model A".into(),
                    description: None,
                    capabilities: ModelCapabilities {
                        api_format: Some(ApiFormat::Responses),
                        context_limit: 128_000,
                        output_limit: Some(4_096),
                        tool_call: true,
                        image_input: ImageInputSupport::Supported,
                        reasoning: ReasoningSpec::default(),
                    },
                    cost: Some(mewmal_core::ModelCost::TokenFixed {
                        rate: mewmal_core::ModelRate {
                            input_tokens_up_to: None,
                            input_per_million: 1.0,
                            output_per_million: 2.0,
                            cache_read_per_million: None,
                            cache_write_per_million: None,
                        },
                    }),
                    provider_metadata: serde_json::Map::new(),
                },
                context_is_default: false,
                inferred: false,
            }],
        });

        let adapter1 = Arc::new(FakeApiAdapter::new(ApiFormat::Responses));
        adapter1.push_sync(|_req, _sink| {
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::Text {
                    text: "reply 1".into(),
                    provider_state: None,
                }],
                status: ResponseStatus::Completed,
                reason: None,
                usage: Some(Usage {
                    input_tokens: 1_000_000,
                    output_tokens: 500_000,
                    ..Default::default()
                }),
                effective_service_tier: None,
            })
        });
        adapter1.push_sync(|_req, _sink| {
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::Text {
                    text: "reply 2".into(),
                    provider_state: None,
                }],
                status: ResponseStatus::Completed,
                reason: None,
                usage: Some(Usage {
                    input_tokens: 2_000_000,
                    output_tokens: 500_000,
                    ..Default::default()
                }),
                effective_service_tier: None,
            })
        });

        let engine1 = EngineBuilder::new(Arc::clone(&store) as _)
            .with_connection(ConnectionProfile {
                id: ConnectionId::parse("conn-a").unwrap(),
                provider_id: Some(ProviderId::parse("prov-a").unwrap()),
                default_api_format: ApiFormat::Responses,
                auto_api_format: false,
            })
            .with_api_adapter(Arc::clone(&adapter1) as _)
            .with_catalog(Arc::clone(&catalog) as _)
            .build()
            .unwrap();

        let sel_a = sample_selection("conn-a", "model-a");
        let sel_b = sample_selection("conn-a", "model-b");
        let session = engine1
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig {
                    system_prompt: None,
                    selection: Some(sel_a.clone()),
                    read_only: false,
                },
            })
            .await
            .unwrap();
        let session_id = session.id();
        let mut stream = session.subscribe(None).await.unwrap();

        let t1 = session
            .submit_turn(TurnInput::text("turn 1"))
            .await
            .unwrap();
        let (_, r1, _) = collect_until_turn_finished(&mut stream, t1).await;
        assert_eq!(r1, TurnFinishReason::Completed);

        let t2 = session
            .submit_turn(TurnInput::text("turn 2"))
            .await
            .unwrap();
        let (_, r2, _) = collect_until_turn_finished(&mut stream, t2).await;
        assert_eq!(r2, TurnFinishReason::Completed);

        session
            .configure(SessionConfig {
                system_prompt: Some("strict after turn 2".into()),
                selection: Some(sel_b.clone()),
                read_only: true,
            })
            .await
            .unwrap();

        let before_rewind = session.snapshot().await.unwrap();
        assert_eq!(before_rewind.total_usage.input_tokens, 3_000_000);
        assert_eq!(before_rewind.total_usage.output_tokens, 1_000_000);

        session
            .rewind(RewindTarget::RecordCount {
                count: before_rewind.records.len(),
            })
            .await
            .unwrap();
        assert_eq!(session.snapshot().await.unwrap().generation, 0);

        assert_eq!(
            session
                .rewind(RewindTarget::RecordCount { count: 0 })
                .await
                .unwrap_err()
                .code,
            ErrorCode::InvalidInput
        );
        assert_eq!(
            session
                .rewind(RewindTarget::BeforeTurn {
                    turn_id: TurnId::new(),
                })
                .await
                .unwrap_err()
                .code,
            ErrorCode::NotFound
        );

        let after_seq = session.snapshot().await.unwrap().seq;
        let mut rewind_stream = session.subscribe(Some(after_seq)).await.unwrap();

        session
            .rewind(RewindTarget::BeforeTurn { turn_id: t2 })
            .await
            .unwrap();

        let ev1 = next_event(&mut rewind_stream)
            .await
            .expect("stream closed waiting for Rewound")
            .event;
        assert!(matches!(ev1, EngineEvent::Rewound { generation: 1, .. }));
        let ev2 = next_event(&mut rewind_stream)
            .await
            .expect("stream closed waiting for MetadataUpdated")
            .event;
        assert!(matches!(ev2, EngineEvent::MetadataUpdated { .. }));

        let after_rewind = session.snapshot().await.unwrap();
        assert_eq!(after_rewind.generation, 1);
        assert!(after_rewind.read_only);
        assert_eq!(
            after_rewind.system_prompt.as_deref(),
            Some("strict after turn 2")
        );
        assert_eq!(after_rewind.selection, Some(sel_b.clone()));
        assert_eq!(after_rewind.total_usage.input_tokens, 3_000_000);
        assert_eq!(after_rewind.total_usage.output_tokens, 1_000_000);
        let archive = after_rewind
            .records
            .iter()
            .find_map(|record| match record {
                Record::UsageArchive(archive) => Some(archive),
                _ => None,
            })
            .expect("rewind must archive removed turn usage");
        assert_eq!(archive.usage.input_tokens, 2_000_000);
        assert_eq!(archive.usage.output_tokens, 500_000);
        assert!((archive.cost_usd - 3.0).abs() < 1e-9);
        assert!(!archive.cost_partly_unknown);

        engine1.close_session(session_id).await.unwrap();

        let adapter2 = Arc::new(FakeApiAdapter::new(ApiFormat::Responses));
        adapter2.push_sync(|_req, _sink| {
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::Text {
                    text: "reply 3".into(),
                    provider_state: None,
                }],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            })
        });
        let engine2 = EngineBuilder::new(store)
            .with_connection(ConnectionProfile {
                id: ConnectionId::parse("conn-a").unwrap(),
                provider_id: Some(ProviderId::parse("prov-a").unwrap()),
                default_api_format: ApiFormat::Responses,
                auto_api_format: false,
            })
            .with_api_adapter(Arc::clone(&adapter2) as _)
            .with_catalog(catalog)
            .build()
            .unwrap();

        let resumed = engine2.resume_session(session_id).await.unwrap();
        let resumed_snap = resumed.snapshot().await.unwrap();
        assert_eq!(resumed_snap.generation, 1);
        assert!(resumed_snap.read_only);
        assert_eq!(
            resumed_snap.system_prompt.as_deref(),
            Some("strict after turn 2")
        );
        assert_eq!(resumed_snap.selection, Some(sel_b));
        assert_eq!(resumed_snap.total_usage.input_tokens, 3_000_000);

        let mut resumed_stream = resumed.subscribe(None).await.unwrap();
        let t3 = resumed
            .submit_turn(TurnInput::text("turn 3"))
            .await
            .unwrap();
        let (_, r3, _) = collect_until_turn_finished(&mut resumed_stream, t3).await;
        assert_eq!(r3, TurnFinishReason::Completed);

        let reqs = adapter2.recorded_requests();
        assert_eq!(reqs.len(), 1);
        let texts: Vec<String> = reqs[0]
            .messages
            .iter()
            .filter_map(|msg| match msg.parts.first() {
                Some(InputPart::Content(ContentPart::Text { text })) => Some(text.clone()),
                Some(InputPart::Assistant(AssistantPart::Text { text, .. })) => Some(text.clone()),
                _ => None,
            })
            .collect();
        assert_eq!(texts, vec!["turn 1", "reply 1", "turn 3"]);
    });
}

#[test]
fn dropped_rewind_future_completes_replace_and_keeps_memory_and_store_in_sync() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
        .unwrap();
    rt.block_on(async {
        tokio::time::pause();

        struct GatedReplaceWriter {
            inner: Box<dyn SessionWriter>,
            entered: Arc<Mutex<Option<oneshot::Sender<()>>>>,
            release: Arc<Mutex<Option<oneshot::Receiver<()>>>>,
        }

        #[async_trait]
        impl SessionWriter for GatedReplaceWriter {
            fn header(&self) -> &SessionHeader {
                self.inner.header()
            }

            fn metadata(&self) -> &SessionMetadata {
                self.inner.metadata()
            }

            fn records(&self) -> &[Record] {
                self.inner.records()
            }

            async fn append(&mut self, record: Record) -> Result<()> {
                self.inner.append(record).await
            }

            async fn replace(
                &mut self,
                records: Vec<Record>,
                metadata: SessionMetadata,
            ) -> Result<ReplacementResult> {
                if let Some(tx) = self.entered.lock().unwrap().take() {
                    let _ = tx.send(());
                }
                let rx = self.release.lock().unwrap().take();
                if let Some(rx) = rx {
                    let _ = rx.await;
                }
                self.inner.replace(records, metadata).await
            }

            async fn update_metadata(&mut self, metadata: SessionMetadata) -> Result<()> {
                self.inner.update_metadata(metadata).await
            }

            async fn flush(&mut self) -> Result<()> {
                self.inner.flush().await
            }
        }

        struct GatedReplaceStore {
            inner: Arc<InMemorySessionStore>,
            entered: Arc<Mutex<Option<oneshot::Sender<()>>>>,
            release: Arc<Mutex<Option<oneshot::Receiver<()>>>>,
        }

        #[async_trait]
        impl SessionStore for GatedReplaceStore {
            async fn create(&self, header: SessionHeader) -> Result<Box<dyn SessionWriter>> {
                Ok(Box::new(GatedReplaceWriter {
                    inner: self.inner.create(header).await?,
                    entered: Arc::clone(&self.entered),
                    release: Arc::clone(&self.release),
                }))
            }

            async fn open(&self, session_id: SessionId) -> Result<Box<dyn SessionWriter>> {
                self.inner.open(session_id).await
            }

            async fn list(&self, filter: SessionFilter) -> Result<Vec<SessionSummary>> {
                self.inner.list(filter).await
            }

            async fn delete(&self, session_id: SessionId) -> Result<bool> {
                self.inner.delete(session_id).await
            }
        }

        let backing = Arc::new(InMemorySessionStore::default());
        let (entered_tx, entered_rx) = oneshot::channel();
        let (release_tx, release_rx) = oneshot::channel();
        let store = Arc::new(GatedReplaceStore {
            inner: Arc::clone(&backing),
            entered: Arc::new(Mutex::new(Some(entered_tx))),
            release: Arc::new(Mutex::new(Some(release_rx))),
        });
        let adapter = Arc::new(FakeApiAdapter::new(ApiFormat::Responses));
        adapter.push_sync(|_req, _sink| {
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::Text {
                    text: "done".into(),
                    provider_state: None,
                }],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            })
        });
        let engine = EngineBuilder::new(store)
            .with_connection(sample_connection("conn-a", ApiFormat::Responses, false))
            .with_api_adapter(adapter)
            .build()
            .unwrap();

        let session = engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig {
                    selection: Some(sample_selection("conn-a", "model-a")),
                    ..Default::default()
                },
            })
            .await
            .unwrap();
        let session_id = session.id();
        let mut stream = session.subscribe(None).await.unwrap();
        let t1 = session.submit_turn(TurnInput::text("hello")).await.unwrap();
        let (_, r1, _) = collect_until_turn_finished(&mut stream, t1).await;
        assert_eq!(r1, TurnFinishReason::Completed);

        let mut rewind_fut = Box::pin(session.rewind(RewindTarget::BeforeTurn { turn_id: t1 }));
        let poll =
            std::future::poll_fn(|cx| std::task::Poll::Ready(rewind_fut.as_mut().poll(cx))).await;
        assert!(matches!(poll, std::task::Poll::Pending));
        tokio::time::timeout(Duration::from_secs(1), entered_rx)
            .await
            .expect("timed out waiting for replace entry")
            .expect("entered dropped");

        drop(rewind_fut);
        let _ = release_tx.send(());

        tokio::time::timeout(Duration::from_secs(1), async {
            while session.snapshot().await.unwrap().generation == 0 {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .expect("timed out waiting for dropped rewind to commit");

        let live = session.snapshot().await.unwrap();
        let stored_records = backing
            .sessions
            .lock()
            .unwrap()
            .get(&session_id)
            .unwrap()
            .records
            .clone();
        assert_eq!(live.generation, 1);
        assert_eq!(live.records, stored_records);
        assert!(!live.records.iter().any(|r| matches!(r, Record::User(_))));
    });
}

#[test]
fn manual_compact_appends_summary_and_usage_rejects_invalid_and_supports_interrupt() {
    block_on(async {
        enum CompactMode {
            Succeed {
                summary: String,
                usage: Option<Usage>,
            },
            InvalidBoundary,
            Gate {
                entered: Mutex<Option<oneshot::Sender<CancellationToken>>>,
                dropped: Mutex<Option<oneshot::Sender<()>>>,
            },
        }

        struct DropNotify(Option<oneshot::Sender<()>>);

        impl Drop for DropNotify {
            fn drop(&mut self) {
                if let Some(tx) = self.0.take() {
                    let _ = tx.send(());
                }
            }
        }

        struct ScriptedCompactionStrategy {
            modes: Mutex<VecDeque<CompactMode>>,
            seen_inputs: Mutex<Vec<CompactionInput>>,
        }

        #[async_trait]
        impl CompactionStrategy for ScriptedCompactionStrategy {
            fn name(&self) -> &str {
                "scripted-manual"
            }

            fn plan(
                &self,
                _records: &[Record],
                _estimated_tokens: u64,
                _context_limit: Option<u64>,
            ) -> CompactionPlan {
                CompactionPlan::None
            }

            async fn compact(
                &self,
                input: CompactionInput,
                cancel: CancellationToken,
            ) -> Result<CompactionResult> {
                self.seen_inputs.lock().unwrap().push(input.clone());
                let mode = self.modes.lock().unwrap().pop_front().unwrap();
                match mode {
                    CompactMode::Succeed { summary, usage } => Ok(CompactionResult {
                        summary,
                        boundary: input.boundary,
                        usage,
                        wait_duration_ms: 5,
                        completed_in_background: false,
                    }),
                    CompactMode::InvalidBoundary => Ok(CompactionResult {
                        summary: "bad boundary".into(),
                        boundary: CompactionBoundary {
                            covered_record_count: input.boundary.covered_record_count + 10,
                            fingerprint: None,
                        },
                        usage: None,
                        wait_duration_ms: 0,
                        completed_in_background: false,
                    }),
                    CompactMode::Gate { entered, dropped } => {
                        let _drop_guard = DropNotify(dropped.lock().unwrap().take());
                        if let Some(tx) = entered.lock().unwrap().take() {
                            let _ = tx.send(cancel.clone());
                        }
                        cancel.cancelled().await;
                        Err(EngineError::new(ErrorCode::Cancelled, "cancelled"))
                    }
                }
            }
        }

        let store = Arc::new(InMemorySessionStore::default());
        let strategy = Arc::new(ScriptedCompactionStrategy {
            modes: Mutex::new(VecDeque::from([
                CompactMode::InvalidBoundary,
                CompactMode::Succeed {
                    summary: "compacted turn 1".into(),
                    usage: Some(Usage {
                        input_tokens: 40,
                        output_tokens: 15,
                        ..Default::default()
                    }),
                },
            ])),
            seen_inputs: Mutex::new(Vec::new()),
        });
        let adapter = Arc::new(FakeApiAdapter::new(ApiFormat::Responses));
        adapter.push_sync(|_req, _sink| {
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::Text {
                    text: "first answer".into(),
                    provider_state: None,
                }],
                status: ResponseStatus::Completed,
                reason: None,
                usage: Some(Usage {
                    input_tokens: 100,
                    output_tokens: 20,
                    ..Default::default()
                }),
                effective_service_tier: None,
            })
        });
        adapter.push_sync(|_req, _sink| {
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::Text {
                    text: "second answer".into(),
                    provider_state: None,
                }],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            })
        });

        let engine = EngineBuilder::new(Arc::clone(&store) as _)
            .with_connection(sample_connection("conn-a", ApiFormat::Responses, false))
            .with_api_adapter(Arc::clone(&adapter) as _)
            .with_compaction_strategy(Arc::clone(&strategy) as _)
            .build()
            .unwrap();

        let session = engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig {
                    selection: Some(sample_selection("conn-a", "model-a")),
                    ..Default::default()
                },
            })
            .await
            .unwrap();
        let session_id = session.id();

        session.compact().await.unwrap();
        assert!(strategy.seen_inputs.lock().unwrap().is_empty());

        let mut stream = session.subscribe(None).await.unwrap();
        let t1 = session
            .submit_turn(TurnInput::text("initial prompt"))
            .await
            .unwrap();
        let (_, r1, _) = collect_until_turn_finished(&mut stream, t1).await;
        assert_eq!(r1, TurnFinishReason::Completed);

        engine.close_session(session_id).await.unwrap();
        store
            .sessions
            .lock()
            .unwrap()
            .get_mut(&session_id)
            .unwrap()
            .records
            .push(Record::Shell(ShellExecution {
                execution_id: ExecutionId::parse("hidden-shell").unwrap(),
                command: "printenv".into(),
                cwd: PathBuf::from("/workspace"),
                include_in_context: false,
                status: ToolStatus::Succeeded,
                exit_code: Some(0),
                output_preview: "TOP_SECRET".into(),
                full_log_path: None,
                duration_ms: 1,
                created_at_ms: 99,
            }));

        let session = engine.resume_session(session_id).await.unwrap();
        let invalid_err = session.compact().await.unwrap_err();
        assert_eq!(invalid_err.code, ErrorCode::ProtocolError);

        let before_seq = session.snapshot().await.unwrap().seq;
        let mut compact_stream = session.subscribe(Some(before_seq)).await.unwrap();
        session.compact().await.unwrap();

        {
            let seen = strategy.seen_inputs.lock().unwrap();
            assert_eq!(seen.len(), 2);
            assert!(
                !seen[1]
                    .records
                    .iter()
                    .any(|r| matches!(r, Record::Shell(s) if !s.include_in_context))
            );
        }

        let mut saw_started = false;
        let mut saw_completed = false;
        while !saw_completed {
            let env = next_event(&mut compact_stream)
                .await
                .expect("stream closed waiting for compaction events");
            match env.event {
                EngineEvent::CompactionStarted { automatic: false } => saw_started = true,
                EngineEvent::CompactionCompleted { record } => {
                    assert_eq!(record.summary, "compacted turn 1");
                    assert!(!record.completed_in_background);
                    saw_completed = true;
                }
                _ => {}
            }
        }
        assert!(saw_started);

        let snap = session.snapshot().await.unwrap();
        assert_eq!(snap.total_usage.input_tokens, 140);
        assert_eq!(snap.total_usage.output_tokens, 35);

        session.compact().await.unwrap();
        assert_eq!(strategy.seen_inputs.lock().unwrap().len(), 2);

        let mut t2_stream = session.subscribe(None).await.unwrap();
        let t2 = session
            .submit_turn(TurnInput::text("after compact"))
            .await
            .unwrap();
        let (_, r2, _) = collect_until_turn_finished(&mut t2_stream, t2).await;
        assert_eq!(r2, TurnFinishReason::Completed);

        let reqs = adapter.recorded_requests();
        let second_texts: Vec<String> = reqs[1]
            .messages
            .iter()
            .filter_map(|msg| match msg.parts.first() {
                Some(InputPart::Content(ContentPart::Text { text })) => Some(text.clone()),
                _ => None,
            })
            .collect();
        assert_eq!(second_texts, vec!["compacted turn 1", "after compact"]);

        let (entered_tx, entered_rx) = oneshot::channel();
        let (dropped_tx, dropped_rx) = oneshot::channel();
        strategy.modes.lock().unwrap().push_back(CompactMode::Gate {
            entered: Mutex::new(Some(entered_tx)),
            dropped: Mutex::new(Some(dropped_tx)),
        });

        let compact_task = tokio::spawn({
            let session = Arc::clone(&session);
            async move { session.compact().await }
        });
        let cancel_token1 = tokio::time::timeout(Duration::from_secs(5), entered_rx)
            .await
            .expect("timed out waiting for compact_entered")
            .expect("compact_entered dropped");
        session.interrupt().await.unwrap();
        wait_signal("compact_dropped", dropped_rx).await;
        assert!(cancel_token1.is_cancelled());
        let cancel_err = compact_task.await.unwrap().unwrap_err();
        assert_eq!(cancel_err.code, ErrorCode::Cancelled);

        let (entered2_tx, entered2_rx) = oneshot::channel();
        let (dropped2_tx, dropped2_rx) = oneshot::channel();
        strategy.modes.lock().unwrap().push_back(CompactMode::Gate {
            entered: Mutex::new(Some(entered2_tx)),
            dropped: Mutex::new(Some(dropped2_tx)),
        });
        let drop_seq = session.snapshot().await.unwrap().seq;
        let mut drop_stream = session.subscribe(Some(drop_seq)).await.unwrap();
        let mut dropped_compact = Box::pin(session.compact());
        let first_poll =
            std::future::poll_fn(|cx| std::task::Poll::Ready(dropped_compact.as_mut().poll(cx)))
                .await;
        assert!(matches!(first_poll, std::task::Poll::Pending));
        let cancel_token2 = tokio::time::timeout(Duration::from_secs(5), entered2_rx)
            .await
            .expect("timed out waiting for compact_drop_entered")
            .expect("compact_drop_entered dropped");
        drop(dropped_compact);
        wait_signal("compact_drop_unwound", dropped2_rx).await;
        assert!(cancel_token2.is_cancelled());

        let mut saw_cancel_failed = false;
        while !saw_cancel_failed {
            let env = next_event(&mut drop_stream)
                .await
                .expect("stream closed waiting for CompactionFailed on drop");
            if matches!(
                env.event,
                EngineEvent::CompactionFailed {
                    automatic: false,
                    ref error,
                } if error.code == ErrorCode::Cancelled
            ) {
                saw_cancel_failed = true;
            }
        }
    });
}

#[test]
fn two_stage_background_compaction_adopts_preserving_post_boundary_records_and_fences_rewind() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
        .unwrap();
    rt.block_on(async {
        tokio::time::pause();

        struct GateDropNotify(Option<oneshot::Sender<()>>);

        impl Drop for GateDropNotify {
            fn drop(&mut self) {
                if let Some(tx) = self.0.take() {
                    let _ = tx.send(());
                }
            }
        }

        struct BackgroundGate {
            entered: oneshot::Sender<CancellationToken>,
            release: oneshot::Receiver<()>,
            done: oneshot::Sender<()>,
            summary: String,
        }

        enum PlanDirective {
            None,
            PrepareBackground,
            CompactNow {
                planned: Mutex<Option<oneshot::Sender<()>>>,
            },
        }

        struct BackgroundGateStrategy {
            plans: Mutex<VecDeque<PlanDirective>>,
            gates: Mutex<VecDeque<BackgroundGate>>,
        }

        #[async_trait]
        impl CompactionStrategy for BackgroundGateStrategy {
            fn name(&self) -> &str {
                "bg-gate"
            }

            fn plan(
                &self,
                records: &[Record],
                _estimated_tokens: u64,
                _context_limit: Option<u64>,
            ) -> CompactionPlan {
                match self.plans.lock().unwrap().pop_front() {
                    Some(PlanDirective::PrepareBackground) => CompactionPlan::PrepareBackground {
                        boundary: CompactionBoundary {
                            covered_record_count: records.len(),
                            fingerprint: Some(format!("fp-{}", records.len())),
                        },
                    },
                    Some(PlanDirective::CompactNow { planned }) => {
                        if let Some(tx) = planned.lock().unwrap().take() {
                            let _ = tx.send(());
                        }
                        CompactionPlan::CompactNow {
                            boundary: CompactionBoundary {
                                covered_record_count: records.len(),
                                fingerprint: Some(format!("fp-{}", records.len())),
                            },
                        }
                    }
                    _ => CompactionPlan::None,
                }
            }

            async fn compact(
                &self,
                input: CompactionInput,
                cancel: CancellationToken,
            ) -> Result<CompactionResult> {
                let gate = self.gates.lock().unwrap().pop_front().unwrap();
                let _done = GateDropNotify(Some(gate.done));
                let _ = gate.entered.send(cancel.clone());
                let mut cancelled_fut = Box::pin(cancel.cancelled());
                let mut release_fut = Box::pin(gate.release);
                let cancelled = std::future::poll_fn(|cx| {
                    if cancelled_fut.as_mut().poll(cx).is_ready() {
                        return std::task::Poll::Ready(true);
                    }
                    if release_fut.as_mut().poll(cx).is_ready() {
                        return std::task::Poll::Ready(false);
                    }
                    std::task::Poll::Pending
                })
                .await;
                if cancelled {
                    return Err(EngineError::new(ErrorCode::Cancelled, "bg cancelled"));
                }
                Ok(CompactionResult {
                    summary: gate.summary,
                    boundary: input.boundary,
                    usage: Some(Usage {
                        input_tokens: 15,
                        output_tokens: 5,
                        ..Default::default()
                    }),
                    wait_duration_ms: 0,
                    completed_in_background: true,
                })
            }
        }

        let (e1_tx, e1_rx) = oneshot::channel();
        let (r1_tx, r1_rx) = oneshot::channel();
        let (d1_tx, d1_rx) = oneshot::channel();
        let (e2_tx, e2_rx) = oneshot::channel();
        let (r2_tx, r2_rx) = oneshot::channel();
        let (d2_tx, d2_rx) = oneshot::channel();
        let (compact_now_planned_tx, compact_now_planned_rx) = oneshot::channel();
        let (e3_tx, e3_rx) = oneshot::channel();
        let (r3_tx, r3_rx) = oneshot::channel();
        let (d3_tx, d3_rx) = oneshot::channel();

        let strategy = Arc::new(BackgroundGateStrategy {
            plans: Mutex::new(VecDeque::from([
                PlanDirective::PrepareBackground,
                PlanDirective::None,
                PlanDirective::PrepareBackground,
                PlanDirective::CompactNow {
                    planned: Mutex::new(Some(compact_now_planned_tx)),
                },
                PlanDirective::PrepareBackground,
                PlanDirective::None,
            ])),
            gates: Mutex::new(VecDeque::from([
                BackgroundGate {
                    entered: e1_tx,
                    release: r1_rx,
                    done: d1_tx,
                    summary: "bg summary 1".into(),
                },
                BackgroundGate {
                    entered: e2_tx,
                    release: r2_rx,
                    done: d2_tx,
                    summary: "bg summary 2 waited".into(),
                },
                BackgroundGate {
                    entered: e3_tx,
                    release: r3_rx,
                    done: d3_tx,
                    summary: "stale bg summary 3".into(),
                },
            ])),
        });

        let store = Arc::new(InMemorySessionStore::default());
        let adapter = Arc::new(FakeApiAdapter::new(ApiFormat::Responses));
        for reply in ["r1", "r2", "r3", "r4", "r5", "r6"] {
            let reply_str = reply.to_string();
            adapter.push_sync(move |_req, _sink| {
                Ok(GenerationOutcome {
                    parts: vec![AssistantPart::Text {
                        text: reply_str.clone(),
                        provider_state: None,
                    }],
                    status: ResponseStatus::Completed,
                    reason: None,
                    usage: None,
                    effective_service_tier: None,
                })
            });
        }

        let engine = EngineBuilder::new(store)
            .with_connection(sample_connection("conn-a", ApiFormat::Responses, false))
            .with_api_adapter(Arc::clone(&adapter) as _)
            .with_compaction_strategy(strategy)
            .build()
            .unwrap();

        let session = engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig {
                    selection: Some(sample_selection("conn-a", "model-a")),
                    ..Default::default()
                },
            })
            .await
            .unwrap();
        let mut stream = session.subscribe(None).await.unwrap();

        let t1 = session
            .submit_turn(TurnInput::text("turn 1"))
            .await
            .unwrap();
        let (ev1, reason1, _) = collect_until_turn_finished(&mut stream, t1).await;
        assert_eq!(reason1, TurnFinishReason::Completed);
        assert!(
            ev1.iter()
                .any(|e| matches!(e.event, EngineEvent::CompactionStarted { automatic: true }))
        );
        let _bg1_token = tokio::time::timeout(Duration::from_secs(5), e1_rx)
            .await
            .expect("timed out waiting for bg1_entered")
            .expect("bg1_entered dropped");

        let _ = r1_tx.send(());
        wait_signal("bg1_done", d1_rx).await;
        tokio::time::sleep(Duration::from_millis(1)).await;

        let t2 = session
            .submit_turn(TurnInput::text("turn 2 post-boundary"))
            .await
            .unwrap();
        let (ev2, reason2, _) = collect_until_turn_finished(&mut stream, t2).await;
        assert_eq!(reason2, TurnFinishReason::Completed);
        assert!(ev2.iter().any(|e| matches!(
            &e.event,
            EngineEvent::CompactionCompleted { record }
                if record.summary == "bg summary 1" && record.completed_in_background
        )));

        let reqs_after_t2 = adapter.recorded_requests();
        assert_eq!(reqs_after_t2.len(), 2);
        let t2_texts: Vec<String> = reqs_after_t2[1]
            .messages
            .iter()
            .filter_map(|msg| match msg.parts.first() {
                Some(InputPart::Content(ContentPart::Text { text })) => Some(text.clone()),
                Some(InputPart::Assistant(AssistantPart::Text { text, .. })) => Some(text.clone()),
                _ => None,
            })
            .collect();
        assert_eq!(t2_texts, vec!["bg summary 1", "r1", "turn 2 post-boundary"]);

        let t3 = session
            .submit_turn(TurnInput::text("turn 3"))
            .await
            .unwrap();
        let (_, reason3, _) = collect_until_turn_finished(&mut stream, t3).await;
        assert_eq!(reason3, TurnFinishReason::Completed);
        let _bg2_token = tokio::time::timeout(Duration::from_secs(5), e2_rx)
            .await
            .expect("timed out waiting for bg2_entered")
            .expect("bg2_entered dropped");

        let t4 = session
            .submit_turn(TurnInput::text("turn 4 compact now waits"))
            .await
            .unwrap();
        wait_signal("compact_now_planned", compact_now_planned_rx).await;
        assert_eq!(
            session
                .rewind(RewindTarget::BeforeTurn { turn_id: t4 })
                .await
                .unwrap_err()
                .code,
            ErrorCode::Conflict
        );
        let _ = r2_tx.send(());
        wait_signal("bg2_done", d2_rx).await;
        let (ev4, reason4, _) = collect_until_turn_finished(&mut stream, t4).await;
        assert_eq!(reason4, TurnFinishReason::Completed);
        assert!(ev4.iter().any(|e| matches!(
            &e.event,
            EngineEvent::CompactionCompleted { record }
                if record.summary == "bg summary 2 waited" && record.completed_in_background
        )));
        let reqs_after_t4 = adapter.recorded_requests();
        assert_eq!(reqs_after_t4.len(), 4);
        let t4_texts: Vec<String> = reqs_after_t4[3]
            .messages
            .iter()
            .filter_map(|msg| match msg.parts.first() {
                Some(InputPart::Content(ContentPart::Text { text })) => Some(text.clone()),
                Some(InputPart::Assistant(AssistantPart::Text { text, .. })) => Some(text.clone()),
                _ => None,
            })
            .collect();
        assert_eq!(
            t4_texts,
            vec!["bg summary 2 waited", "r3", "turn 4 compact now waits"]
        );

        let t5 = session
            .submit_turn(TurnInput::text("turn 5"))
            .await
            .unwrap();
        let (_, reason5, _) = collect_until_turn_finished(&mut stream, t5).await;
        assert_eq!(reason5, TurnFinishReason::Completed);
        let bg3_token = tokio::time::timeout(Duration::from_secs(5), e3_rx)
            .await
            .expect("timed out waiting for bg3_entered")
            .expect("bg3_entered dropped");

        session
            .rewind(RewindTarget::BeforeTurn { turn_id: t5 })
            .await
            .unwrap();
        wait_signal("bg3_cancelled_by_rewind", d3_rx).await;
        assert!(bg3_token.is_cancelled());
        let _ = r3_tx.send(());

        let t6 = session
            .submit_turn(TurnInput::text("turn 6 after rewind"))
            .await
            .unwrap();
        let (ev6, reason6, _) = collect_until_turn_finished(&mut stream, t6).await;
        assert_eq!(reason6, TurnFinishReason::Completed);
        assert!(
            !ev6.iter()
                .any(|e| matches!(e.event, EngineEvent::CompactionCompleted { .. }))
        );
        let final_snap = session.snapshot().await.unwrap();
        assert!(!final_snap.records.iter().any(|record| matches!(
            record,
            Record::Compaction(c) if c.summary == "stale bg summary 3"
        )));
    });
}

#[test]
fn fork_session_copies_visible_history_remaps_compaction_and_inherits_config_safely() {
    block_on(async {
        let store = Arc::new(InMemorySessionStore::default());
        let adapter = Arc::new(FakeApiAdapter::new(ApiFormat::Responses));
        adapter.push_sync(|_req, _sink| {
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::Text {
                    text: "child reply".into(),
                    provider_state: None,
                }],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            })
        });

        let engine = EngineBuilder::new(Arc::clone(&store) as _)
            .with_connection(sample_connection("conn-a", ApiFormat::Responses, false))
            .with_api_adapter(Arc::clone(&adapter) as _)
            .build()
            .unwrap();

        let sel_a = sample_selection("conn-a", "model-a");
        let sel_b = sample_selection("conn-a", "model-b");
        let parent = engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace/parent"),
                config: SessionConfig {
                    system_prompt: Some("parent prompt".into()),
                    selection: Some(sel_a.clone()),
                    read_only: true,
                },
            })
            .await
            .unwrap();
        let parent_id = parent.id();
        engine.close_session(parent_id).await.unwrap();

        let t1 = TurnId::new();
        let t2 = TurnId::new();
        {
            let mut entries = store.sessions.lock().unwrap();
            let entry = entries.get_mut(&parent_id).unwrap();
            entry.records.push(Record::Shell(ShellExecution {
                execution_id: ExecutionId::parse("hidden-parent-shell").unwrap(),
                command: "cat .env".into(),
                cwd: PathBuf::from("/workspace/parent"),
                include_in_context: false,
                status: ToolStatus::Succeeded,
                exit_code: Some(0),
                output_preview: "SECRET_KEY=1".into(),
                full_log_path: None,
                duration_ms: 1,
                created_at_ms: 10,
            }));
            entry.records.push(Record::User(UserMessage {
                turn_id: t1,
                parts: vec![ContentPart::Text {
                    text: "covered turn 1".into(),
                }],
                created_at_ms: 11,
            }));
            entry.records.push(Record::Approval(ApprovalAudit {
                turn_id: t1,
                call_id: CallId::parse("parent-call").unwrap(),
                tool_name: "read_file".into(),
                policy_name: "auto".into(),
                approved: true,
                reason: None,
                evidence: serde_json::Map::new(),
                created_at_ms: 12,
            }));
            let covered_count = entry.records.len();
            entry.records.push(Record::Compaction(CompactionRecord {
                id: CompactionId::new(),
                summary: "parent compacted summary".into(),
                boundary: CompactionBoundary {
                    covered_record_count: covered_count,
                    fingerprint: Some("parent-fp".into()),
                },
                wait_duration_ms: 0,
                completed_in_background: true,
                created_at_ms: 13,
            }));
            entry.records.push(Record::Shell(ShellExecution {
                execution_id: ExecutionId::parse("visible-parent-shell").unwrap(),
                command: "ls".into(),
                cwd: PathBuf::from("/workspace/parent"),
                include_in_context: true,
                status: ToolStatus::Succeeded,
                exit_code: Some(0),
                output_preview: "Cargo.toml".into(),
                full_log_path: None,
                duration_ms: 2,
                created_at_ms: 14,
            }));
            entry.records.push(Record::User(UserMessage {
                turn_id: t2,
                parts: vec![ContentPart::Text {
                    text: "after summary".into(),
                }],
                created_at_ms: 15,
            }));
        }

        let parent = engine.resume_session(parent_id).await.unwrap();
        let child_active = engine
            .fork_session(parent_id, None, SessionConfig::default())
            .await
            .unwrap();
        let child_active_id = child_active.id();
        assert_ne!(child_active_id, parent_id);

        let child_snap = child_active.snapshot().await.unwrap();
        assert_eq!(child_snap.header.parent_session_id, Some(parent_id));
        assert_eq!(child_snap.header.cwd, PathBuf::from("/workspace/parent"));
        assert!(child_snap.read_only);
        assert_eq!(child_snap.system_prompt.as_deref(), Some("parent prompt"));
        assert_eq!(child_snap.selection, Some(sel_a.clone()));
        assert!(
            !child_snap
                .records
                .iter()
                .any(|r| matches!(r, Record::Shell(s) if !s.include_in_context))
        );
        assert!(
            !child_snap
                .records
                .iter()
                .any(|r| matches!(r, Record::Approval(_)))
        );

        let mut child_stream = child_active.subscribe(None).await.unwrap();
        let child_turn = child_active
            .submit_turn(TurnInput::text("child follow-up"))
            .await
            .unwrap();
        let (_, child_reason, _) = collect_until_turn_finished(&mut child_stream, child_turn).await;
        assert_eq!(child_reason, TurnFinishReason::Completed);

        let reqs = adapter.recorded_requests();
        assert_eq!(reqs.len(), 1);
        let child_texts: Vec<String> = reqs[0]
            .messages
            .iter()
            .filter_map(|msg| match msg.parts.first() {
                Some(InputPart::Content(ContentPart::Text { text })) => Some(text.clone()),
                _ => None,
            })
            .collect();
        assert_eq!(
            child_texts,
            vec![
                "parent compacted summary",
                "$ ls (cwd: /workspace/parent)\nexit_code: 0\nCargo.toml",
                "after summary",
                "child follow-up",
            ]
        );

        assert!(
            !parent
                .snapshot()
                .await
                .unwrap()
                .records
                .iter()
                .any(|r| matches!(
                    r,
                    Record::User(u) if u.parts.iter().any(|p| matches!(p, ContentPart::Text { text } if text == "child follow-up"))
                ))
        );

        child_active
            .configure(SessionConfig {
                system_prompt: Some("unlocked child".into()),
                selection: Some(sel_b.clone()),
                read_only: false,
            })
            .await
            .unwrap();
        assert!(!child_active.snapshot().await.unwrap().read_only);
        assert!(parent.snapshot().await.unwrap().read_only);

        engine.close_session(parent_id).await.unwrap();
        let child_from_closed = engine
            .fork_session(
                parent_id,
                Some(PathBuf::from("/workspace/child")),
                SessionConfig {
                    system_prompt: Some("override prompt".into()),
                    selection: Some(sel_b.clone()),
                    read_only: false,
                },
            )
            .await
            .unwrap();
        let closed_child_snap = child_from_closed.snapshot().await.unwrap();
        assert_eq!(closed_child_snap.header.parent_session_id, Some(parent_id));
        assert_eq!(
            closed_child_snap.header.cwd,
            PathBuf::from("/workspace/child")
        );
        assert!(closed_child_snap.read_only);
        assert_eq!(
            closed_child_snap.system_prompt.as_deref(),
            Some("override prompt")
        );
        assert_eq!(closed_child_snap.selection, Some(sel_b));

        let top_level = engine
            .list_sessions(SessionFilter {
                include_children: false,
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(top_level.len(), 1);
        assert_eq!(top_level[0].id, parent_id);

        let all_sessions = engine
            .list_sessions(SessionFilter {
                include_children: true,
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(all_sessions.len(), 3);
        let closed_child_summary = all_sessions
            .iter()
            .find(|s| s.id == child_from_closed.id())
            .unwrap();
        assert_eq!(closed_child_summary.message_count, 2);

        let missing_err = engine
            .fork_session(SessionId::new(), None, SessionConfig::default())
            .await
            .err()
            .unwrap();
        assert_eq!(missing_err.code, ErrorCode::NotFound);
    });
}

#[test]
fn fork_preserves_explicitly_cleared_selection_and_cleans_up_on_metadata_failure() {
    block_on(async {
        struct FailChildMetadataWriter {
            inner: Box<dyn SessionWriter>,
            fail_metadata: bool,
        }

        #[async_trait]
        impl SessionWriter for FailChildMetadataWriter {
            fn header(&self) -> &SessionHeader {
                self.inner.header()
            }

            fn metadata(&self) -> &SessionMetadata {
                self.inner.metadata()
            }

            fn records(&self) -> &[Record] {
                self.inner.records()
            }

            async fn append(&mut self, record: Record) -> Result<()> {
                self.inner.append(record).await
            }

            async fn replace(
                &mut self,
                records: Vec<Record>,
                metadata: SessionMetadata,
            ) -> Result<ReplacementResult> {
                self.inner.replace(records, metadata).await
            }

            async fn update_metadata(&mut self, metadata: SessionMetadata) -> Result<()> {
                if self.fail_metadata {
                    return Err(EngineError::new(
                        ErrorCode::StorageFailure,
                        "metadata sync failed",
                    ));
                }
                self.inner.update_metadata(metadata).await
            }

            async fn flush(&mut self) -> Result<()> {
                self.inner.flush().await
            }
        }

        struct FailChildMetadataStore {
            inner: Arc<InMemorySessionStore>,
            fail_children: AtomicBool,
        }

        #[async_trait]
        impl SessionStore for FailChildMetadataStore {
            async fn create(&self, header: SessionHeader) -> Result<Box<dyn SessionWriter>> {
                let fail_metadata =
                    header.parent_session_id.is_some() && self.fail_children.load(Ordering::SeqCst);
                Ok(Box::new(FailChildMetadataWriter {
                    inner: self.inner.create(header).await?,
                    fail_metadata,
                }))
            }

            async fn open(&self, session_id: SessionId) -> Result<Box<dyn SessionWriter>> {
                self.inner.open(session_id).await
            }

            async fn list(&self, filter: SessionFilter) -> Result<Vec<SessionSummary>> {
                self.inner.list(filter).await
            }

            async fn delete(&self, session_id: SessionId) -> Result<bool> {
                self.inner.delete(session_id).await
            }
        }

        let backing = Arc::new(InMemorySessionStore::default());
        let store = Arc::new(FailChildMetadataStore {
            inner: Arc::clone(&backing),
            fail_children: AtomicBool::new(false),
        });
        let sel_default = sample_selection("conn-a", "model-default");
        let sel_override = sample_selection("conn-a", "model-override");
        let engine = EngineBuilder::new(Arc::clone(&store) as _)
            .with_config(EngineConfig {
                default_selection: Some(sel_default.clone()),
                ..Default::default()
            })
            .with_connection(sample_connection("conn-a", ApiFormat::Responses, false))
            .build()
            .unwrap();

        let parent = engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig::default(),
            })
            .await
            .unwrap();
        let parent_id = parent.id();
        assert_eq!(
            parent.snapshot().await.unwrap().selection,
            Some(sel_default)
        );

        parent
            .configure(SessionConfig {
                system_prompt: None,
                selection: None,
                read_only: false,
            })
            .await
            .unwrap();
        assert_eq!(parent.snapshot().await.unwrap().selection, None);

        let child_from_active = engine
            .fork_session(parent_id, None, SessionConfig::default())
            .await
            .unwrap();
        let child_active_id = child_from_active.id();
        assert_eq!(child_from_active.snapshot().await.unwrap().selection, None);
        engine.close_session(child_active_id).await.unwrap();
        let resumed_child_active = engine.resume_session(child_active_id).await.unwrap();
        assert_eq!(
            resumed_child_active.snapshot().await.unwrap().selection,
            None
        );

        engine.close_session(parent_id).await.unwrap();
        let child_from_closed = engine
            .fork_session(parent_id, None, SessionConfig::default())
            .await
            .unwrap();
        let child_closed_id = child_from_closed.id();
        assert_eq!(child_from_closed.snapshot().await.unwrap().selection, None);
        engine.close_session(child_closed_id).await.unwrap();
        let resumed_child_closed = engine.resume_session(child_closed_id).await.unwrap();
        assert_eq!(
            resumed_child_closed.snapshot().await.unwrap().selection,
            None
        );

        let child_override = engine
            .fork_session(
                parent_id,
                None,
                SessionConfig {
                    system_prompt: None,
                    selection: Some(sel_override.clone()),
                    read_only: false,
                },
            )
            .await
            .unwrap();
        assert_eq!(
            child_override.snapshot().await.unwrap().selection,
            Some(sel_override)
        );

        store.fail_children.store(true, Ordering::SeqCst);
        let fork_err = engine
            .fork_session(parent_id, None, SessionConfig::default())
            .await
            .err()
            .expect("metadata failure during fork must reject child creation");
        assert_eq!(fork_err.code, ErrorCode::StorageFailure);
        let listed = engine
            .list_sessions(SessionFilter {
                include_children: true,
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(listed.len(), 4);
    });
}

#[test]
fn history_ops_review_regressions_cover_timeouts_warnings_aborts_and_mid_commit_interrupt() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
        .unwrap();
    rt.block_on(async {
        tokio::time::pause();

        struct HangingCatalog {
            hang: AtomicBool,
            entered: Mutex<Option<oneshot::Sender<()>>>,
        }

        #[async_trait]
        impl ModelCatalogSource for HangingCatalog {
            fn source_name(&self) -> &str {
                "hanging-catalog"
            }

            async fn list_providers(&self) -> Result<Vec<CatalogProvider>> {
                Ok(Vec::new())
            }

            async fn resolve(&self, _query: &ModelQuery) -> Result<Vec<ResolvedModel>> {
                if self.hang.load(Ordering::SeqCst) {
                    if let Some(tx) = self.entered.lock().unwrap().take() {
                        let _ = tx.send(());
                    }
                    std::future::pending().await
                } else {
                    Ok(Vec::new())
                }
            }
        }

        let store_timeout = Arc::new(InMemorySessionStore::default());
        let adapter_timeout = Arc::new(FakeApiAdapter::new(ApiFormat::Responses));
        adapter_timeout.push_sync(|_req, _sink| {
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::Text {
                    text: "reply".into(),
                    provider_state: None,
                }],
                status: ResponseStatus::Completed,
                reason: None,
                usage: Some(Usage {
                    input_tokens: 500,
                    output_tokens: 100,
                    ..Default::default()
                }),
                effective_service_tier: None,
            })
        });
        let (lookup_entered_tx, mut lookup_entered_rx) = oneshot::channel();
        let hanging_catalog = Arc::new(HangingCatalog {
            hang: AtomicBool::new(false),
            entered: Mutex::new(Some(lookup_entered_tx)),
        });
        let engine_timeout = EngineBuilder::new(store_timeout)
            .with_connection(sample_connection("conn-a", ApiFormat::Responses, false))
            .with_api_adapter(adapter_timeout)
            .with_catalog(Arc::clone(&hanging_catalog) as _)
            .build()
            .unwrap();
        let session_timeout = engine_timeout
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig {
                    selection: Some(sample_selection("conn-a", "model-a")),
                    ..Default::default()
                },
            })
            .await
            .unwrap();
        let mut s_stream = session_timeout.subscribe(None).await.unwrap();
        let t1 = session_timeout
            .submit_turn(TurnInput::text("hello"))
            .await
            .unwrap();
        let (_, r1, _) = collect_until_turn_finished(&mut s_stream, t1).await;
        assert_eq!(r1, TurnFinishReason::Completed);
        hanging_catalog.hang.store(true, Ordering::SeqCst);
        tokio::time::timeout(
            Duration::from_secs(6),
            session_timeout.rewind(RewindTarget::BeforeTurn { turn_id: t1 }),
        )
        .await
        .expect("rewind exceeded expected catalog lookup deadline")
        .unwrap();
        lookup_entered_rx
            .try_recv()
            .expect("rewind must reach the hanging catalog lookup");
        let rewound_snap = session_timeout.snapshot().await.unwrap();
        assert_eq!(rewound_snap.generation, 1);
        let archive = rewound_snap
            .records
            .iter()
            .find_map(|record| match record {
                Record::UsageArchive(archive) => Some(archive),
                _ => None,
            })
            .expect("rewind must still archive tokens on catalog timeout");
        assert_eq!(archive.usage.input_tokens, 500);
        assert_eq!(archive.usage.output_tokens, 100);
        assert!(archive.cost_partly_unknown);

        struct DropNotify(Option<oneshot::Sender<()>>);

        impl Drop for DropNotify {
            fn drop(&mut self) {
                if let Some(tx) = self.0.take() {
                    let _ = tx.send(());
                }
            }
        }

        struct UnresponsiveBgStrategy {
            plans: Mutex<VecDeque<CompactionPlan>>,
            planned_compact_now: Mutex<Option<oneshot::Sender<()>>>,
            entered: Mutex<Option<oneshot::Sender<()>>>,
            dropped: Mutex<Option<oneshot::Sender<()>>>,
        }

        #[async_trait]
        impl CompactionStrategy for UnresponsiveBgStrategy {
            fn name(&self) -> &str {
                "unresponsive-bg"
            }

            fn plan(
                &self,
                records: &[Record],
                _estimated_tokens: u64,
                _context_limit: Option<u64>,
            ) -> CompactionPlan {
                match self.plans.lock().unwrap().pop_front() {
                    Some(CompactionPlan::PrepareBackground { .. }) => {
                        CompactionPlan::PrepareBackground {
                            boundary: CompactionBoundary {
                                covered_record_count: records.len(),
                                fingerprint: None,
                            },
                        }
                    }
                    Some(CompactionPlan::CompactNow { .. }) => {
                        if let Some(tx) = self.planned_compact_now.lock().unwrap().take() {
                            let _ = tx.send(());
                        }
                        CompactionPlan::CompactNow {
                            boundary: CompactionBoundary {
                                covered_record_count: records.len(),
                                fingerprint: None,
                            },
                        }
                    }
                    _ => CompactionPlan::None,
                }
            }

            async fn compact(
                &self,
                _input: CompactionInput,
                _cancel: CancellationToken,
            ) -> Result<CompactionResult> {
                let _drop = DropNotify(self.dropped.lock().unwrap().take());
                if let Some(tx) = self.entered.lock().unwrap().take() {
                    let _ = tx.send(());
                }
                std::future::pending().await
            }
        }

        let (bg_entered_tx, bg_entered_rx) = oneshot::channel();
        let (bg_dropped_tx, bg_dropped_rx) = oneshot::channel();
        let (compact_now_tx, compact_now_rx) = oneshot::channel();
        let bg_strategy = Arc::new(UnresponsiveBgStrategy {
            plans: Mutex::new(VecDeque::from([
                CompactionPlan::PrepareBackground {
                    boundary: CompactionBoundary {
                        covered_record_count: 1,
                        fingerprint: None,
                    },
                },
                CompactionPlan::CompactNow {
                    boundary: CompactionBoundary {
                        covered_record_count: 1,
                        fingerprint: None,
                    },
                },
            ])),
            planned_compact_now: Mutex::new(Some(compact_now_tx)),
            entered: Mutex::new(Some(bg_entered_tx)),
            dropped: Mutex::new(Some(bg_dropped_tx)),
        });
        let bg_adapter = Arc::new(FakeApiAdapter::new(ApiFormat::Responses));
        bg_adapter.push_sync(|_req, _sink| {
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::Text {
                    text: "bg reply".into(),
                    provider_state: None,
                }],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            })
        });
        let bg_engine = EngineBuilder::new(Arc::new(InMemorySessionStore::default()))
            .with_connection(sample_connection("conn-a", ApiFormat::Responses, false))
            .with_api_adapter(bg_adapter)
            .with_compaction_strategy(bg_strategy)
            .build()
            .unwrap();
        let bg_session = bg_engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig {
                    selection: Some(sample_selection("conn-a", "model-a")),
                    ..Default::default()
                },
            })
            .await
            .unwrap();
        let mut bg_stream = bg_session.subscribe(None).await.unwrap();
        let bt1 = bg_session
            .submit_turn(TurnInput::text("start bg"))
            .await
            .unwrap();
        let (_, br1, _) = collect_until_turn_finished(&mut bg_stream, bt1).await;
        assert_eq!(br1, TurnFinishReason::Completed);
        wait_signal("unresponsive_bg_entered", bg_entered_rx).await;

        let _bt2 = bg_session
            .submit_turn(TurnInput::text("wait in compact now"))
            .await
            .unwrap();
        wait_signal("compact_now_waiting", compact_now_rx).await;
        tokio::time::sleep(Duration::from_millis(1)).await;
        bg_engine.close_session(bg_session.id()).await.unwrap();
        wait_signal("unresponsive_bg_aborted_on_close", bg_dropped_rx).await;

        struct CompactionCommitControl {
            gate_attempt: AtomicBool,
            attempt_entered: Mutex<Option<oneshot::Sender<()>>>,
            attempt_release: Mutex<Option<oneshot::Receiver<()>>>,
            fail_next_metadata: AtomicBool,
        }

        struct ControlledWriter {
            inner: Box<dyn SessionWriter>,
            control: Arc<CompactionCommitControl>,
        }

        #[async_trait]
        impl SessionWriter for ControlledWriter {
            fn header(&self) -> &SessionHeader {
                self.inner.header()
            }

            fn metadata(&self) -> &SessionMetadata {
                self.inner.metadata()
            }

            fn records(&self) -> &[Record] {
                self.inner.records()
            }

            async fn append(&mut self, record: Record) -> Result<()> {
                if matches!(record, Record::CompactionAttempt(_))
                    && self.control.gate_attempt.swap(false, Ordering::SeqCst)
                {
                    if let Some(tx) = self.control.attempt_entered.lock().unwrap().take() {
                        let _ = tx.send(());
                    }
                    let rx = self.control.attempt_release.lock().unwrap().take();
                    if let Some(rx) = rx {
                        let _ = rx.await;
                    }
                }
                self.inner.append(record).await
            }

            async fn replace(
                &mut self,
                records: Vec<Record>,
                metadata: SessionMetadata,
            ) -> Result<ReplacementResult> {
                self.inner.replace(records, metadata).await
            }

            async fn update_metadata(&mut self, metadata: SessionMetadata) -> Result<()> {
                if self
                    .control
                    .fail_next_metadata
                    .swap(false, Ordering::SeqCst)
                {
                    return Err(EngineError::new(
                        ErrorCode::StorageFailure,
                        "compact metadata update failed",
                    ));
                }
                self.inner.update_metadata(metadata).await
            }

            async fn flush(&mut self) -> Result<()> {
                self.inner.flush().await
            }
        }

        struct ControlledStore {
            inner: Arc<InMemorySessionStore>,
            control: Arc<CompactionCommitControl>,
        }

        #[async_trait]
        impl SessionStore for ControlledStore {
            async fn create(&self, header: SessionHeader) -> Result<Box<dyn SessionWriter>> {
                Ok(Box::new(ControlledWriter {
                    inner: self.inner.create(header).await?,
                    control: Arc::clone(&self.control),
                }))
            }

            async fn open(&self, session_id: SessionId) -> Result<Box<dyn SessionWriter>> {
                self.inner.open(session_id).await
            }

            async fn list(&self, filter: SessionFilter) -> Result<Vec<SessionSummary>> {
                self.inner.list(filter).await
            }

            async fn delete(&self, session_id: SessionId) -> Result<bool> {
                self.inner.delete(session_id).await
            }
        }

        struct SimpleCompactStrategy;

        #[async_trait]
        impl CompactionStrategy for SimpleCompactStrategy {
            fn name(&self) -> &str {
                "simple-compact"
            }

            fn plan(
                &self,
                _records: &[Record],
                _estimated_tokens: u64,
                _context_limit: Option<u64>,
            ) -> CompactionPlan {
                CompactionPlan::None
            }

            async fn compact(
                &self,
                input: CompactionInput,
                _cancel: CancellationToken,
            ) -> Result<CompactionResult> {
                Ok(CompactionResult {
                    summary: "manual summary".into(),
                    boundary: input.boundary,
                    usage: Some(Usage {
                        input_tokens: 77,
                        output_tokens: 11,
                        ..Default::default()
                    }),
                    wait_duration_ms: 0,
                    completed_in_background: false,
                })
            }
        }

        let (attempt_entered_tx, attempt_entered_rx) = oneshot::channel();
        let (attempt_release_tx, attempt_release_rx) = oneshot::channel();
        let control = Arc::new(CompactionCommitControl {
            gate_attempt: AtomicBool::new(true),
            attempt_entered: Mutex::new(Some(attempt_entered_tx)),
            attempt_release: Mutex::new(Some(attempt_release_rx)),
            fail_next_metadata: AtomicBool::new(false),
        });
        let c_backing = Arc::new(InMemorySessionStore::default());
        let c_store = Arc::new(ControlledStore {
            inner: Arc::clone(&c_backing),
            control: Arc::clone(&control),
        });
        let c_adapter = Arc::new(FakeApiAdapter::new(ApiFormat::Responses));
        c_adapter.push_sync(|_req, _sink| {
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::Text {
                    text: "turn reply".into(),
                    provider_state: None,
                }],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            })
        });
        let c_engine = EngineBuilder::new(c_store)
            .with_connection(sample_connection("conn-a", ApiFormat::Responses, false))
            .with_api_adapter(c_adapter)
            .with_compaction_strategy(Arc::new(SimpleCompactStrategy))
            .build()
            .unwrap();
        let c_session = c_engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig {
                    selection: Some(sample_selection("conn-a", "model-a")),
                    ..Default::default()
                },
            })
            .await
            .unwrap();
        let mut c_stream = c_session.subscribe(None).await.unwrap();
        let ct1 = c_session
            .submit_turn(TurnInput::text("compact me"))
            .await
            .unwrap();
        let (_, cr1, _) = collect_until_turn_finished(&mut c_stream, ct1).await;
        assert_eq!(cr1, TurnFinishReason::Completed);

        let compact_handle = tokio::spawn({
            let s = Arc::clone(&c_session);
            async move { s.compact().await }
        });
        wait_signal("attempt_append_entered", attempt_entered_rx).await;
        c_session.interrupt().await.unwrap();
        let _ = attempt_release_tx.send(());
        let interrupted_err = compact_handle.await.unwrap().unwrap_err();
        assert_eq!(interrupted_err.code, ErrorCode::Cancelled);

        let snap_after_cancel = c_session.snapshot().await.unwrap();
        assert_eq!(snap_after_cancel.total_usage.input_tokens, 77);
        assert_eq!(snap_after_cancel.total_usage.output_tokens, 11);
        assert!(
            !snap_after_cancel
                .records
                .iter()
                .any(|record| matches!(record, Record::Compaction(_)))
        );

        let before_warn_seq = snap_after_cancel.seq;
        let mut warn_stream = c_session.subscribe(Some(before_warn_seq)).await.unwrap();
        control.fail_next_metadata.store(true, Ordering::SeqCst);
        c_session.compact().await.unwrap();

        let mut saw_completed = false;
        let mut saw_warning = false;
        while !saw_warning {
            let env = next_event(&mut warn_stream)
                .await
                .expect("stream closed waiting for manual compaction metadata warning");
            match env.event {
                EngineEvent::CompactionCompleted { record } => {
                    assert_eq!(record.summary, "manual summary");
                    saw_completed = true;
                }
                EngineEvent::Warning { error } => {
                    assert_eq!(error.code, ErrorCode::StorageFailure);
                    saw_warning = true;
                }
                _ => {}
            }
        }
        assert!(saw_completed);
    });
}

#[test]
fn compaction_projection_fallback_context_limit_and_summary_budget() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
        .unwrap();
    rt.block_on(async {
        tokio::time::pause();

        struct ProbeStrategy {
            seen_limits: Mutex<Vec<Option<u64>>>,
            seen_inputs: Mutex<Vec<CompactionInput>>,
        }

        #[async_trait]
        impl CompactionStrategy for ProbeStrategy {
            fn name(&self) -> &str {
                "probe"
            }

            fn plan(
                &self,
                _records: &[Record],
                _estimated_tokens: u64,
                context_limit: Option<u64>,
            ) -> CompactionPlan {
                self.seen_limits.lock().unwrap().push(context_limit);
                CompactionPlan::None
            }

            async fn compact(
                &self,
                input: CompactionInput,
                _cancel: CancellationToken,
            ) -> Result<CompactionResult> {
                let boundary = input.boundary.clone();
                self.seen_inputs.lock().unwrap().push(input);
                Ok(CompactionResult {
                    summary: "probed summary".into(),
                    boundary,
                    usage: None,
                    wait_duration_ms: 0,
                    completed_in_background: false,
                })
            }
        }

        let probe_none = Arc::new(ProbeStrategy {
            seen_limits: Mutex::new(Vec::new()),
            seen_inputs: Mutex::new(Vec::new()),
        });
        let adapter_none = Arc::new(FakeApiAdapter::new(ApiFormat::Responses));
        adapter_none.push_sync(|_req, _sink| {
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::Text {
                    text: "ok".into(),
                    provider_state: None,
                }],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            })
        });
        let engine_none = EngineBuilder::new(Arc::new(InMemorySessionStore::default()))
            .with_connection(sample_connection("conn-a", ApiFormat::Responses, false))
            .with_api_adapter(adapter_none)
            .with_compaction_strategy(Arc::clone(&probe_none) as _)
            .build()
            .unwrap();
        let session_none = engine_none
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig {
                    selection: Some(sample_selection("conn-a", "model-a")),
                    ..Default::default()
                },
            })
            .await
            .unwrap();
        let mut stream_none = session_none.subscribe(None).await.unwrap();
        let tn = session_none
            .submit_turn(TurnInput::text("no catalog"))
            .await
            .unwrap();
        let (_, rn, _) = collect_until_turn_finished(&mut stream_none, tn).await;
        assert_eq!(rn, TurnFinishReason::Completed);
        session_none.compact().await.unwrap();
        assert_eq!(*probe_none.seen_limits.lock().unwrap(), vec![None]);
        assert_eq!(
            probe_none.seen_inputs.lock().unwrap()[0].max_summary_tokens,
            mewmal_engine::DEFAULT_MAX_SUMMARY_TOKENS
        );

        let catalog_known = Arc::new(FakeCatalog {
            models: vec![
                ResolvedModel {
                    provider_id: Some(ProviderId::parse("prov-a").unwrap()),
                    model: CatalogModel {
                        id: ModelId::parse("model-known").unwrap(),
                        name: "Known".into(),
                        description: None,
                        capabilities: ModelCapabilities {
                            api_format: Some(ApiFormat::Responses),
                            context_limit: 128_000,
                            output_limit: Some(65_536),
                            tool_call: true,
                            image_input: ImageInputSupport::Unsupported,
                            reasoning: ReasoningSpec::default(),
                        },
                        cost: None,
                        provider_metadata: serde_json::Map::new(),
                    },
                    context_is_default: true,
                    inferred: false,
                },
                ResolvedModel {
                    provider_id: Some(ProviderId::parse("prov-a").unwrap()),
                    model: CatalogModel {
                        id: ModelId::parse("model-zero").unwrap(),
                        name: "Zero".into(),
                        description: None,
                        capabilities: ModelCapabilities {
                            api_format: Some(ApiFormat::Responses),
                            context_limit: 0,
                            output_limit: Some(8_192),
                            tool_call: true,
                            image_input: ImageInputSupport::Unsupported,
                            reasoning: ReasoningSpec::default(),
                        },
                        cost: None,
                        provider_metadata: serde_json::Map::new(),
                    },
                    context_is_default: false,
                    inferred: false,
                },
            ],
        });
        let probe_known = Arc::new(ProbeStrategy {
            seen_limits: Mutex::new(Vec::new()),
            seen_inputs: Mutex::new(Vec::new()),
        });
        let adapter_known = Arc::new(FakeApiAdapter::new(ApiFormat::Responses));
        for reply in ["k1", "k2"] {
            let reply_text = reply.to_string();
            adapter_known.push_sync(move |_req, _sink| {
                Ok(GenerationOutcome {
                    parts: vec![AssistantPart::Text {
                        text: reply_text.clone(),
                        provider_state: None,
                    }],
                    status: ResponseStatus::Completed,
                    reason: None,
                    usage: None,
                    effective_service_tier: None,
                })
            });
        }
        let engine_known = EngineBuilder::new(Arc::new(InMemorySessionStore::default()))
            .with_config(EngineConfig {
                max_summary_tokens: 18_000,
                ..Default::default()
            })
            .with_connection(ConnectionProfile {
                id: ConnectionId::parse("conn-a").unwrap(),
                provider_id: Some(ProviderId::parse("prov-a").unwrap()),
                default_api_format: ApiFormat::Responses,
                auto_api_format: false,
            })
            .with_api_adapter(adapter_known)
            .with_catalog(catalog_known)
            .with_compaction_strategy(Arc::clone(&probe_known) as _)
            .build()
            .unwrap();
        let session_known = engine_known
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig {
                    selection: Some(sample_selection("conn-a", "model-known")),
                    ..Default::default()
                },
            })
            .await
            .unwrap();
        let mut stream_known = session_known.subscribe(None).await.unwrap();
        let tk1 = session_known
            .submit_turn(TurnInput::text("known limit"))
            .await
            .unwrap();
        let (_, rk1, _) = collect_until_turn_finished(&mut stream_known, tk1).await;
        assert_eq!(rk1, TurnFinishReason::Completed);
        session_known.compact().await.unwrap();

        session_known
            .configure(SessionConfig {
                system_prompt: None,
                selection: Some(sample_selection("conn-a", "model-zero")),
                read_only: false,
            })
            .await
            .unwrap();
        let tk2 = session_known
            .submit_turn(TurnInput::text("zero limit"))
            .await
            .unwrap();
        let (_, rk2, _) = collect_until_turn_finished(&mut stream_known, tk2).await;
        assert_eq!(rk2, TurnFinishReason::Completed);
        assert_eq!(
            *probe_known.seen_limits.lock().unwrap(),
            vec![Some(128_000), None]
        );
        assert_eq!(
            probe_known.seen_inputs.lock().unwrap()[0].max_summary_tokens,
            18_000
        );

        enum FallbackPlan {
            PrepareBgAtFull,
            CompactNowAtFull {
                planned: Mutex<Option<oneshot::Sender<()>>>,
            },
            CompactNowBeforeLatestCompactionRecord,
            CompactNowInvalidZero,
            None,
        }

        enum FallbackCompact {
            GatedFail {
                entered: oneshot::Sender<()>,
                release: oneshot::Receiver<()>,
            },
            GatedSucceed {
                entered: oneshot::Sender<()>,
                release: oneshot::Receiver<()>,
                done: oneshot::Sender<()>,
                summary: String,
            },
            Succeed {
                summary: String,
                done: Option<oneshot::Sender<()>>,
            },
        }

        struct FallbackAndProjectionStrategy {
            plans: Mutex<VecDeque<FallbackPlan>>,
            compacts: Mutex<VecDeque<FallbackCompact>>,
            seen_inputs: Mutex<Vec<CompactionInput>>,
        }

        #[async_trait]
        impl CompactionStrategy for FallbackAndProjectionStrategy {
            fn name(&self) -> &str {
                "fallback-and-projection"
            }

            fn plan(
                &self,
                records: &[Record],
                _estimated_tokens: u64,
                _context_limit: Option<u64>,
            ) -> CompactionPlan {
                match self.plans.lock().unwrap().pop_front() {
                    Some(FallbackPlan::PrepareBgAtFull) => CompactionPlan::PrepareBackground {
                        boundary: CompactionBoundary {
                            covered_record_count: records.len(),
                            fingerprint: None,
                        },
                    },
                    Some(FallbackPlan::CompactNowAtFull { planned }) => {
                        if let Some(tx) = planned.lock().unwrap().take() {
                            let _ = tx.send(());
                        }
                        CompactionPlan::CompactNow {
                            boundary: CompactionBoundary {
                                covered_record_count: records.len(),
                                fingerprint: None,
                            },
                        }
                    }
                    Some(FallbackPlan::CompactNowBeforeLatestCompactionRecord) => {
                        let compaction_idx = records
                            .iter()
                            .rposition(|r| matches!(r, Record::Compaction(_)))
                            .expect("prior compaction record must exist");
                        CompactionPlan::CompactNow {
                            boundary: CompactionBoundary {
                                covered_record_count: compaction_idx,
                                fingerprint: None,
                            },
                        }
                    }
                    Some(FallbackPlan::CompactNowInvalidZero) => CompactionPlan::CompactNow {
                        boundary: CompactionBoundary {
                            covered_record_count: 0,
                            fingerprint: None,
                        },
                    },
                    _ => CompactionPlan::None,
                }
            }

            async fn compact(
                &self,
                input: CompactionInput,
                _cancel: CancellationToken,
            ) -> Result<CompactionResult> {
                let boundary = input.boundary.clone();
                self.seen_inputs.lock().unwrap().push(input);
                let action = self.compacts.lock().unwrap().pop_front().unwrap();
                match action {
                    FallbackCompact::GatedFail { entered, release } => {
                        let _ = entered.send(());
                        let _ = release.await;
                        Err(EngineError::new(
                            ErrorCode::ProviderUnavailable,
                            "bg compaction failed",
                        ))
                    }
                    FallbackCompact::GatedSucceed {
                        entered,
                        release,
                        done,
                        summary,
                    } => {
                        let _ = entered.send(());
                        let _ = release.await;
                        let _ = done.send(());
                        Ok(CompactionResult {
                            summary,
                            boundary,
                            usage: None,
                            wait_duration_ms: 0,
                            completed_in_background: true,
                        })
                    }
                    FallbackCompact::Succeed { summary, done } => {
                        if let Some(tx) = done {
                            let _ = tx.send(());
                        }
                        Ok(CompactionResult {
                            summary,
                            boundary,
                            usage: None,
                            wait_duration_ms: 0,
                            completed_in_background: false,
                        })
                    }
                }
            }
        }

        let (bg_entered_tx, bg_entered_rx) = oneshot::channel();
        let (bg_release_tx, bg_release_rx) = oneshot::channel();
        let (compact_now_planned_tx, compact_now_planned_rx) = oneshot::channel();
        let (bg_prior_done_tx, bg_prior_done_rx) = oneshot::channel();
        let (bg_invalid_entered_tx, bg_invalid_entered_rx) = oneshot::channel();
        let (bg_invalid_release_tx, bg_invalid_release_rx) = oneshot::channel();
        let (bg_invalid_done_tx, bg_invalid_done_rx) = oneshot::channel();
        let fb_strategy = Arc::new(FallbackAndProjectionStrategy {
            plans: Mutex::new(VecDeque::from([
                FallbackPlan::PrepareBgAtFull,
                FallbackPlan::CompactNowAtFull {
                    planned: Mutex::new(Some(compact_now_planned_tx)),
                },
                FallbackPlan::PrepareBgAtFull,
                FallbackPlan::None,
                FallbackPlan::CompactNowBeforeLatestCompactionRecord,
                FallbackPlan::PrepareBgAtFull,
                FallbackPlan::CompactNowInvalidZero,
                FallbackPlan::None,
            ])),
            compacts: Mutex::new(VecDeque::from([
                FallbackCompact::GatedFail {
                    entered: bg_entered_tx,
                    release: bg_release_rx,
                },
                FallbackCompact::Succeed {
                    summary: "sync fallback summary".into(),
                    done: None,
                },
                FallbackCompact::Succeed {
                    summary: "bg prior summary".into(),
                    done: Some(bg_prior_done_tx),
                },
                FallbackCompact::Succeed {
                    summary: "chained incremental summary".into(),
                    done: None,
                },
                FallbackCompact::GatedSucceed {
                    entered: bg_invalid_entered_tx,
                    release: bg_invalid_release_rx,
                    done: bg_invalid_done_tx,
                    summary: "bg surviving invalid compact now".into(),
                },
            ])),
            seen_inputs: Mutex::new(Vec::new()),
        });
        let fb_adapter = Arc::new(FakeApiAdapter::new(ApiFormat::Responses));
        for reply in ["r1", "r2", "r3", "r4", "r5", "r6", "r7", "r8"] {
            let reply_text = reply.to_string();
            fb_adapter.push_sync(move |_req, _sink| {
                Ok(GenerationOutcome {
                    parts: vec![AssistantPart::Text {
                        text: reply_text.clone(),
                        provider_state: None,
                    }],
                    status: ResponseStatus::Completed,
                    reason: None,
                    usage: None,
                    effective_service_tier: None,
                })
            });
        }
        let fb_engine = EngineBuilder::new(Arc::new(InMemorySessionStore::default()))
            .with_config(EngineConfig {
                max_summary_tokens: 24_000,
                ..Default::default()
            })
            .with_connection(sample_connection("conn-a", ApiFormat::Responses, false))
            .with_api_adapter(Arc::clone(&fb_adapter) as _)
            .with_compaction_strategy(Arc::clone(&fb_strategy) as _)
            .build()
            .unwrap();
        let fb_session = fb_engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig {
                    selection: Some(sample_selection("conn-a", "model-a")),
                    ..Default::default()
                },
            })
            .await
            .unwrap();
        let mut fb_stream = fb_session.subscribe(None).await.unwrap();

        let f1 = fb_session
            .submit_turn(TurnInput::text("raw oldest turn 1"))
            .await
            .unwrap();
        let (_, fr1, _) = collect_until_turn_finished(&mut fb_stream, f1).await;
        assert_eq!(fr1, TurnFinishReason::Completed);
        wait_signal("fb_bg_entered", bg_entered_rx).await;

        let f2 = fb_session
            .submit_turn(TurnInput::text("turn 2 triggers fallback"))
            .await
            .unwrap();
        wait_signal("fb_compact_now_planned", compact_now_planned_rx).await;
        let _ = bg_release_tx.send(());
        let (ev2, fr2, _) = collect_until_turn_finished(&mut fb_stream, f2).await;
        assert_eq!(fr2, TurnFinishReason::Completed);
        let compaction_sequence: Vec<&str> = ev2
            .iter()
            .filter_map(|e| match &e.event {
                EngineEvent::CompactionFailed {
                    automatic: true,
                    error,
                } if error.code == ErrorCode::ProviderUnavailable => Some("failed"),
                EngineEvent::CompactionStarted { automatic: true } => Some("started"),
                EngineEvent::CompactionCompleted { record }
                    if record.summary == "sync fallback summary"
                        && !record.completed_in_background =>
                {
                    Some("completed")
                }
                _ => None,
            })
            .collect();
        assert_eq!(compaction_sequence, vec!["failed", "started", "completed"]);
        let req2 = &fb_adapter.recorded_requests()[1];
        assert_eq!(req2.messages.len(), 1);
        let req2_texts: Vec<String> = req2
            .messages
            .iter()
            .filter_map(|msg| match msg.parts.first() {
                Some(InputPart::Content(ContentPart::Text { text })) => Some(text.clone()),
                _ => None,
            })
            .collect();
        assert_eq!(req2_texts, vec!["sync fallback summary"]);

        let f3 = fb_session
            .submit_turn(TurnInput::text("turn 3 starts bg"))
            .await
            .unwrap();
        let (_, fr3, _) = collect_until_turn_finished(&mut fb_stream, f3).await;
        assert_eq!(fr3, TurnFinishReason::Completed);
        wait_signal("fb_bg_prior_done", bg_prior_done_rx).await;
        tokio::time::sleep(Duration::from_millis(1)).await;

        let f4 = fb_session
            .submit_turn(TurnInput::text(
                "turn 4 adopts bg leaving delta before record",
            ))
            .await
            .unwrap();
        let (_, fr4, _) = collect_until_turn_finished(&mut fb_stream, f4).await;
        assert_eq!(fr4, TurnFinishReason::Completed);

        let f5 = fb_session
            .submit_turn(TurnInput::text("turn 5 keeps tail"))
            .await
            .unwrap();
        let (_, fr5, _) = collect_until_turn_finished(&mut fb_stream, f5).await;
        assert_eq!(fr5, TurnFinishReason::Completed);

        {
            let seen = fb_strategy.seen_inputs.lock().unwrap();
            assert_eq!(seen.len(), 4);
            assert!(seen.iter().all(|input| input.max_summary_tokens == 24_000));
            let chained = &seen[3].records;
            assert!(matches!(
                chained.first(),
                Some(Record::Compaction(c)) if c.summary == "bg prior summary"
            ));
            assert!(!chained.iter().any(|r| matches!(
                r,
                Record::User(u) if u.parts.iter().any(|p| matches!(p, ContentPart::Text { text } if text == "turn 3 starts bg"))
            )));
            assert!(chained.iter().any(|r| matches!(
                r,
                Record::User(u) if u.parts.iter().any(|p| matches!(p, ContentPart::Text { text } if text == "turn 4 adopts bg leaving delta before record"))
            )));
        }

        let f6 = fb_session
            .submit_turn(TurnInput::text("turn 6 starts bg before invalid plan"))
            .await
            .unwrap();
        let (_, fr6, _) = collect_until_turn_finished(&mut fb_stream, f6).await;
        assert_eq!(fr6, TurnFinishReason::Completed);
        wait_signal("fb_bg_invalid_entered", bg_invalid_entered_rx).await;

        let f7 = fb_session
            .submit_turn(TurnInput::text("turn 7 returns invalid compact now"))
            .await
            .unwrap();
        let (ev7, fr7, _) = collect_until_turn_finished(&mut fb_stream, f7).await;
        assert_eq!(fr7, TurnFinishReason::Completed);
        assert!(ev7.iter().any(|e| matches!(
            &e.event,
            EngineEvent::CompactionFailed { automatic: true, error }
                if error.code == ErrorCode::InvalidState
        )));

        let _ = bg_invalid_release_tx.send(());
        wait_signal("fb_bg_invalid_done", bg_invalid_done_rx).await;
        tokio::time::sleep(Duration::from_millis(1)).await;

        let f8 = fb_session
            .submit_turn(TurnInput::text("turn 8 adopts finished bg"))
            .await
            .unwrap();
        let (ev8, fr8, _) = collect_until_turn_finished(&mut fb_stream, f8).await;
        assert_eq!(fr8, TurnFinishReason::Completed);
        assert!(ev8.iter().any(|e| matches!(
            &e.event,
            EngineEvent::CompactionCompleted { record }
                if record.summary == "bg surviving invalid compact now"
                    && record.completed_in_background
        )));
    });
}

struct ChannelOutputStream {
    rx: mpsc::UnboundedReceiver<CommandOutputChunk>,
}

impl futures_core::Stream for ChannelOutputStream {
    type Item = CommandOutputChunk;

    fn poll_next(
        mut self: Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        self.rx.poll_recv(cx)
    }
}

struct CommandController {
    output_tx: Option<mpsc::UnboundedSender<CommandOutputChunk>>,
    exit_tx: mpsc::UnboundedSender<Result<ExecExitStatus>>,
    wait_entered_rx: mpsc::UnboundedReceiver<()>,
    wait_returned_rx: mpsc::UnboundedReceiver<()>,
    kill_called_rx: Option<oneshot::Receiver<()>>,
    kill_count: Arc<AtomicUsize>,
    spawn_cancel: Arc<Mutex<Option<CancellationToken>>>,
}

impl CommandController {
    fn send_bytes(&self, stream: OutputStreamKind, bytes: impl Into<Vec<u8>>) {
        let tx = self
            .output_tx
            .as_ref()
            .expect("output stream already closed");
        tx.send(CommandOutputChunk {
            stream,
            bytes: bytes.into(),
        })
        .expect("output receiver dropped");
    }

    fn close_output(&mut self) {
        self.output_tx = None;
    }

    fn finish(&mut self, result: Result<ExecExitStatus>) {
        let _ = self.exit_tx.send(result);
    }

    async fn wait_entered(&mut self) {
        tokio::time::timeout(Duration::from_secs(5), self.wait_entered_rx.recv())
            .await
            .expect("timed out waiting for command wait entry")
            .expect("wait_entered channel closed");
    }

    fn try_wait_entered(&mut self) -> bool {
        self.wait_entered_rx.try_recv().is_ok()
    }

    async fn wait_returned(&mut self) {
        tokio::time::timeout(Duration::from_secs(5), self.wait_returned_rx.recv())
            .await
            .expect("timed out waiting for command wait return")
            .expect("wait_returned channel closed");
    }

    async fn wait_kill_called(&mut self) {
        if let Some(rx) = self.kill_called_rx.take() {
            wait_signal("command kill", rx).await;
        }
    }

    fn kill_count(&self) -> usize {
        self.kill_count.load(Ordering::SeqCst)
    }

    fn is_cancel_triggered(&self) -> bool {
        self.spawn_cancel
            .lock()
            .unwrap()
            .as_ref()
            .is_some_and(CancellationToken::is_cancelled)
    }
}

struct ControlledCommandHandle {
    output_rx: Option<mpsc::UnboundedReceiver<CommandOutputChunk>>,
    exit_rx: mpsc::UnboundedReceiver<Result<ExecExitStatus>>,
    wait_entered_tx: mpsc::UnboundedSender<()>,
    wait_returned_tx: mpsc::UnboundedSender<()>,
    kill_results: VecDeque<Result<()>>,
    default_kill_result: Result<()>,
    kill_called_tx: Option<oneshot::Sender<()>>,
    kill_release_rx: Option<oneshot::Receiver<()>>,
    kill_count: Arc<AtomicUsize>,
    spawn_cancel_slot: Arc<Mutex<Option<CancellationToken>>>,
}

#[async_trait]
impl CommandHandle for ControlledCommandHandle {
    fn output(&mut self) -> Option<BoxOutputStream> {
        self.output_rx
            .take()
            .map(|rx| Box::pin(ChannelOutputStream { rx }) as BoxOutputStream)
    }

    async fn wait(&mut self) -> Result<ExecExitStatus> {
        let _ = self.wait_entered_tx.send(());
        let Some(result) = self.exit_rx.recv().await else {
            return std::future::pending().await;
        };
        let _ = self.wait_returned_tx.send(());
        result
    }

    async fn kill(&mut self) -> Result<()> {
        self.kill_count.fetch_add(1, Ordering::SeqCst);
        if let Some(tx) = self.kill_called_tx.take() {
            let _ = tx.send(());
        }
        if let Some(rx) = self.kill_release_rx.take() {
            let _ = rx.await;
        }
        self.kill_results
            .pop_front()
            .unwrap_or_else(|| self.default_kill_result.clone())
    }
}

enum FakeSpawnPlan {
    Ready(ControlledCommandHandle),
    Gated {
        entered: oneshot::Sender<CancellationToken>,
        release: oneshot::Receiver<()>,
        handle: ControlledCommandHandle,
    },
}

struct FakeCommandRunner {
    plans: Mutex<VecDeque<FakeSpawnPlan>>,
    specs: Mutex<Vec<CommandSpec>>,
}

impl FakeCommandRunner {
    fn new() -> Self {
        Self {
            plans: Mutex::new(VecDeque::new()),
            specs: Mutex::new(Vec::new()),
        }
    }

    fn make_handle_pair(
        kill_results: Vec<Result<()>>,
        default_kill_result: Result<()>,
    ) -> (ControlledCommandHandle, CommandController) {
        let (output_tx, output_rx) = mpsc::unbounded_channel();
        let (exit_tx, exit_rx) = mpsc::unbounded_channel();
        let (wait_entered_tx, wait_entered_rx) = mpsc::unbounded_channel();
        let (wait_returned_tx, wait_returned_rx) = mpsc::unbounded_channel();
        let (kill_called_tx, kill_called_rx) = oneshot::channel();
        let kill_count = Arc::new(AtomicUsize::new(0));
        let spawn_cancel = Arc::new(Mutex::new(None));
        let handle = ControlledCommandHandle {
            output_rx: Some(output_rx),
            exit_rx,
            wait_entered_tx,
            wait_returned_tx,
            kill_results: kill_results.into(),
            default_kill_result,
            kill_called_tx: Some(kill_called_tx),
            kill_release_rx: None,
            kill_count: Arc::clone(&kill_count),
            spawn_cancel_slot: Arc::clone(&spawn_cancel),
        };
        let controller = CommandController {
            output_tx: Some(output_tx),
            exit_tx,
            wait_entered_rx,
            wait_returned_rx,
            kill_called_rx: Some(kill_called_rx),
            kill_count,
            spawn_cancel,
        };
        (handle, controller)
    }

    fn push_ready_gated_kill(
        &self,
        kill_result: Result<()>,
    ) -> (CommandController, oneshot::Sender<()>) {
        let (mut handle, controller) = Self::make_handle_pair(Vec::new(), kill_result);
        let (release_tx, release_rx) = oneshot::channel();
        handle.kill_release_rx = Some(release_rx);
        self.plans
            .lock()
            .unwrap()
            .push_back(FakeSpawnPlan::Ready(handle));
        (controller, release_tx)
    }

    fn push_ready(&self, kill_result: Result<()>) -> CommandController {
        let (handle, controller) = Self::make_handle_pair(Vec::new(), kill_result);
        self.plans
            .lock()
            .unwrap()
            .push_back(FakeSpawnPlan::Ready(handle));
        controller
    }

    fn push_ready_kills(
        &self,
        kill_results: Vec<Result<()>>,
        default_kill_result: Result<()>,
    ) -> CommandController {
        let (handle, controller) = Self::make_handle_pair(kill_results, default_kill_result);
        self.plans
            .lock()
            .unwrap()
            .push_back(FakeSpawnPlan::Ready(handle));
        controller
    }

    fn push_gated(
        &self,
        kill_result: Result<()>,
    ) -> (
        oneshot::Receiver<CancellationToken>,
        oneshot::Sender<()>,
        CommandController,
    ) {
        let (handle, controller) = Self::make_handle_pair(Vec::new(), kill_result);
        let (entered_tx, entered_rx) = oneshot::channel();
        let (release_tx, release_rx) = oneshot::channel();
        self.plans.lock().unwrap().push_back(FakeSpawnPlan::Gated {
            entered: entered_tx,
            release: release_rx,
            handle,
        });
        (entered_rx, release_tx, controller)
    }

    fn recorded_specs(&self) -> Vec<CommandSpec> {
        self.specs.lock().unwrap().clone()
    }
}

#[async_trait]
impl CommandRunner for FakeCommandRunner {
    async fn spawn(
        &self,
        spec: CommandSpec,
        cancel: CancellationToken,
    ) -> Result<Box<dyn CommandHandle>> {
        self.specs.lock().unwrap().push(spec);
        let plan = self
            .plans
            .lock()
            .unwrap()
            .pop_front()
            .expect("no fake command spawn plan queued");
        match plan {
            FakeSpawnPlan::Ready(handle) => {
                *handle.spawn_cancel_slot.lock().unwrap() = Some(cancel);
                Ok(Box::new(handle))
            }
            FakeSpawnPlan::Gated {
                entered,
                release,
                handle,
            } => {
                *handle.spawn_cancel_slot.lock().unwrap() = Some(cancel.clone());
                let _ = entered.send(cancel);
                let _ = release.await;
                Ok(Box::new(handle))
            }
        }
    }
}

struct FakeExecutionEnvironment {
    runner: FakeCommandRunner,
}

impl FakeExecutionEnvironment {
    fn new() -> Self {
        Self {
            runner: FakeCommandRunner::new(),
        }
    }

    fn push_ready(&self, kill_result: Result<()>) -> CommandController {
        self.runner.push_ready(kill_result)
    }

    fn push_ready_gated_kill(
        &self,
        kill_result: Result<()>,
    ) -> (CommandController, oneshot::Sender<()>) {
        self.runner.push_ready_gated_kill(kill_result)
    }

    fn push_ready_kills(
        &self,
        kill_results: Vec<Result<()>>,
        default_kill_result: Result<()>,
    ) -> CommandController {
        self.runner
            .push_ready_kills(kill_results, default_kill_result)
    }

    fn push_gated(
        &self,
        kill_result: Result<()>,
    ) -> (
        oneshot::Receiver<CancellationToken>,
        oneshot::Sender<()>,
        CommandController,
    ) {
        self.runner.push_gated(kill_result)
    }

    fn recorded_specs(&self) -> Vec<CommandSpec> {
        self.runner.recorded_specs()
    }
}

impl ExecutionEnvironment for FakeExecutionEnvironment {
    fn kind(&self) -> &str {
        "fake"
    }

    fn fs(&self) -> &dyn FileSystem {
        NoopExecutionEnvironment.fs()
    }

    fn commands(&self) -> &dyn CommandRunner {
        &self.runner
    }
}

async fn collect_until_shell_finished(
    stream: &mut BoxEventStream,
    target_id: &ExecutionId,
) -> (Vec<EventEnvelope>, ShellExecution) {
    let mut collected = Vec::new();
    while let Some(envelope) = next_event(stream).await {
        let matched = match &envelope.event {
            EngineEvent::ShellFinished { execution } if execution.execution_id == *target_id => {
                Some(execution.clone())
            }
            _ => None,
        };
        collected.push(envelope);
        if let Some(execution) = matched {
            return (collected, execution);
        }
    }
    panic!("event stream closed before ShellFinished for {target_id}");
}

async fn collect_until_process_status(
    stream: &mut BoxEventStream,
    target_id: &ExecutionId,
    expected_status: ProcessStatus,
) -> (Vec<EventEnvelope>, ProcessSnapshot) {
    let mut collected = Vec::new();
    while let Some(envelope) = next_event(stream).await {
        let matched = match &envelope.event {
            EngineEvent::ProcessUpdated { snapshot }
                if snapshot.execution_id == *target_id && snapshot.status == expected_status =>
            {
                Some(snapshot.clone())
            }
            _ => None,
        };
        collected.push(envelope);
        if let Some(snapshot) = matched {
            return (collected, snapshot);
        }
    }
    panic!("event stream closed before ProcessUpdated({expected_status:?}) for {target_id}");
}

#[test]
fn exec_shell_streams_output_tracks_active_processes_and_persists_context_visibility() {
    block_on(async {
        let store = Arc::new(InMemorySessionStore::default());
        let env = Arc::new(FakeExecutionEnvironment::new());
        let adapter = Arc::new(FakeApiAdapter::new(ApiFormat::Responses));
        adapter.push_sync(|_req, _sink| {
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::Text {
                    text: "saw shell output".into(),
                    provider_state: None,
                }],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            })
        });

        let engine = EngineBuilder::new(Arc::clone(&store) as _)
            .with_clock(Arc::new(StepClock::new(1_000)))
            .with_execution_environment(Arc::clone(&env) as _)
            .with_connection(sample_connection("conn-a", ApiFormat::Responses, false))
            .with_api_adapter(Arc::clone(&adapter) as _)
            .build()
            .unwrap();

        let read_only_session = engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig {
                    read_only: true,
                    ..Default::default()
                },
            })
            .await
            .unwrap();
        assert_eq!(
            read_only_session
                .exec_shell(ShellCommandRequest {
                    command: "   \n\t ".into(),
                    cwd: None,
                    include_in_context: true,
                    timeout_ms: None,
                })
                .await
                .unwrap_err()
                .code,
            ErrorCode::InvalidInput
        );
        assert_eq!(
            read_only_session
                .exec_shell(ShellCommandRequest {
                    command: "echo ok".into(),
                    cwd: None,
                    include_in_context: true,
                    timeout_ms: Some(0),
                })
                .await
                .unwrap_err()
                .code,
            ErrorCode::InvalidInput
        );
        assert_eq!(
            read_only_session
                .exec_shell(ShellCommandRequest {
                    command: "echo blocked".into(),
                    cwd: None,
                    include_in_context: true,
                    timeout_ms: None,
                })
                .await
                .unwrap_err()
                .code,
            ErrorCode::PermissionDenied
        );
        assert!(env.recorded_specs().is_empty());

        let session = engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig {
                    selection: Some(sample_selection("conn-a", "model-a")),
                    ..Default::default()
                },
            })
            .await
            .unwrap();
        let mut stream = session.subscribe(None).await.unwrap();

        let mut visible_cmd = env.push_ready(Ok(()));
        let visible_id = session
            .exec_shell(ShellCommandRequest {
                command: "echo hi".into(),
                cwd: Some(PathBuf::from("sub/dir")),
                include_in_context: true,
                timeout_ms: None,
            })
            .await
            .unwrap();

        let specs = env.recorded_specs();
        assert_eq!(specs.len(), 1);
        #[cfg(windows)]
        {
            assert_eq!(specs[0].program, "cmd");
            assert_eq!(specs[0].args, vec!["/C", "echo hi"]);
        }
        #[cfg(not(windows))]
        {
            assert_eq!(specs[0].program, "sh");
            assert_eq!(specs[0].args, vec!["-c", "echo hi"]);
        }
        let expected_sub_cwd = PathBuf::from("/workspace").join("sub/dir");
        assert_eq!(specs[0].cwd, expected_sub_cwd);
        assert!(specs[0].env.is_empty());
        assert!(specs[0].inherit_env);

        let (running_events, running_snap) =
            collect_until_process_status(&mut stream, &visible_id, ProcessStatus::Running).await;
        assert_eq!(running_snap.origin, ProcessOrigin::User);
        assert_eq!(running_snap.command, "echo hi");
        assert_eq!(running_snap.cwd, expected_sub_cwd);
        assert_eq!(running_snap.exit_code, None);
        assert_eq!(running_snap.finished_at_ms, None);
        assert_eq!(running_snap.output_preview, "");
        assert_eq!(running_snap.full_log_path, None);
        let running_seq = running_events.last().unwrap().seq;

        let listed = session.list_processes().await.unwrap();
        assert_eq!(listed, vec![running_snap.clone()]);
        assert_eq!(session.snapshot().await.unwrap().active_processes, listed);

        visible_cmd.send_bytes(OutputStreamKind::Stdout, b"hello \xF0\x9F");
        visible_cmd.send_bytes(OutputStreamKind::Stdout, b"\xA6\x80\n");

        let mut streamed = String::new();
        let mut first_output_seq = None;
        while streamed != "hello 🦀\n" {
            let envelope = next_event(&mut stream)
                .await
                .expect("expected ShellOutput event");
            if let EngineEvent::ShellOutput {
                execution_id,
                output,
            } = envelope.event
            {
                assert_eq!(execution_id, visible_id);
                first_output_seq.get_or_insert(envelope.seq);
                streamed.push_str(&output);
            }
        }
        assert!(first_output_seq.unwrap() > running_seq);

        let listed_after_chunk = session.list_processes().await.unwrap();
        assert_eq!(listed_after_chunk.len(), 1);
        assert_eq!(listed_after_chunk[0].output_preview, "hello 🦀\n");
        assert_eq!(
            session.snapshot().await.unwrap().active_processes,
            listed_after_chunk
        );

        visible_cmd.close_output();
        visible_cmd.finish(Ok(ExecExitStatus {
            code: Some(0),
            interrupted: false,
            timed_out: false,
        }));

        let (finish_events, visible_exec) =
            collect_until_shell_finished(&mut stream, &visible_id).await;
        let terminal_pos = finish_events
            .iter()
            .position(|e| {
                matches!(
                    &e.event,
                    EngineEvent::ProcessUpdated { snapshot }
                        if snapshot.execution_id == visible_id
                            && snapshot.status == ProcessStatus::Succeeded
                            && snapshot.exit_code == Some(0)
                            && snapshot.finished_at_ms.is_some()
                            && snapshot.output_preview == "hello 🦀\n"
                )
            })
            .expect("terminal ProcessUpdated missing");
        let record_pos = finish_events
            .iter()
            .position(|e| {
                matches!(
                    &e.event,
                    EngineEvent::RecordAppended { record }
                        if matches!(record.as_ref(), Record::Shell(s) if s.execution_id == visible_id)
                )
            })
            .expect("RecordAppended(Shell) missing");
        let finished_pos = finish_events
            .iter()
            .position(|e| {
                matches!(
                    &e.event,
                    EngineEvent::ShellFinished { execution } if execution.execution_id == visible_id
                )
            })
            .expect("ShellFinished missing");
        assert!(terminal_pos < record_pos);
        assert!(record_pos < finished_pos);
        assert_eq!(visible_exec.status, ToolStatus::Succeeded);
        assert_eq!(visible_exec.exit_code, Some(0));
        assert!(visible_exec.include_in_context);
        assert_eq!(visible_exec.output_preview, "hello 🦀\n");
        assert!(visible_exec.duration_ms > 0);
        assert!(session.list_processes().await.unwrap().is_empty());
        assert!(
            session
                .snapshot()
                .await
                .unwrap()
                .active_processes
                .is_empty()
        );

        let mut hidden_cmd = env.push_ready(Ok(()));
        let hidden_id = session
            .exec_shell(ShellCommandRequest {
                command: "echo secret".into(),
                cwd: Some(PathBuf::from("/tmp/abs")),
                include_in_context: false,
                timeout_ms: None,
            })
            .await
            .unwrap();
        assert_eq!(env.recorded_specs()[1].cwd, PathBuf::from("/tmp/abs"));

        hidden_cmd.send_bytes(OutputStreamKind::Stderr, b"secret failure\n");
        hidden_cmd.close_output();
        hidden_cmd.finish(Ok(ExecExitStatus {
            code: Some(2),
            interrupted: false,
            timed_out: false,
        }));

        let (hidden_events, hidden_exec) =
            collect_until_shell_finished(&mut stream, &hidden_id).await;
        assert!(hidden_events.iter().any(|e| {
            matches!(
                &e.event,
                EngineEvent::ProcessUpdated { snapshot }
                    if snapshot.execution_id == hidden_id
                        && snapshot.status == ProcessStatus::Failed
                        && snapshot.exit_code == Some(2)
            )
        }));
        assert_eq!(hidden_exec.status, ToolStatus::Failed);
        assert_eq!(hidden_exec.exit_code, Some(2));
        assert!(!hidden_exec.include_in_context);
        assert_eq!(hidden_exec.output_preview, "secret failure\n");
        assert!(session.list_processes().await.unwrap().is_empty());

        let turn_id = session
            .submit_turn(TurnInput::text("what ran?"))
            .await
            .unwrap();
        let (_, reason, _) = collect_until_turn_finished(&mut stream, turn_id).await;
        assert_eq!(reason, TurnFinishReason::Completed);

        let recorded_reqs = adapter.recorded_requests();
        assert_eq!(recorded_reqs.len(), 1);
        let texts: Vec<String> = recorded_reqs[0]
            .messages
            .iter()
            .filter_map(|msg| match msg.parts.first() {
                Some(InputPart::Content(ContentPart::Text { text })) => Some(text.clone()),
                _ => None,
            })
            .collect();
        let expected_shell_text = format!(
            "$ echo hi (cwd: {})\nexit_code: 0\nhello 🦀\n",
            specs[0].cwd.display()
        );
        assert_eq!(texts, vec![expected_shell_text, "what ran?".to_string()]);
        assert!(!texts.iter().any(|text| text.contains("secret failure")));

        let mut timed_out_cmd = env.push_ready(Ok(()));
        timed_out_cmd.send_bytes(OutputStreamKind::Stdout, b"partial\n");
        let timed_out_id = session
            .exec_shell(ShellCommandRequest {
                command: "sleep 60".into(),
                cwd: None,
                include_in_context: true,
                timeout_ms: Some(20),
            })
            .await
            .unwrap();
        timed_out_cmd.wait_kill_called().await;
        timed_out_cmd.close_output();
        let (_, timed_out_exec) = collect_until_shell_finished(&mut stream, &timed_out_id).await;
        assert_eq!(timed_out_exec.status, ToolStatus::TimedOut);

        adapter.push_sync(|_req, _sink| {
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::Text {
                    text: "saw timeout".into(),
                    provider_state: None,
                }],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            })
        });
        let turn2_id = session
            .submit_turn(TurnInput::text("did it finish?"))
            .await
            .unwrap();
        let (_, turn2_reason, _) = collect_until_turn_finished(&mut stream, turn2_id).await;
        assert_eq!(turn2_reason, TurnFinishReason::Completed);
        let req2 = adapter.recorded_requests().pop().unwrap();
        let req2_texts: Vec<String> = req2
            .messages
            .iter()
            .filter_map(|msg| match msg.parts.first() {
                Some(InputPart::Content(ContentPart::Text { text })) => Some(text.clone()),
                _ => None,
            })
            .collect();
        assert!(req2_texts.iter().any(|text| {
            text == &format!(
                "$ sleep 60 (cwd: {})\nstatus: timed_out\npartial\n",
                PathBuf::from("/workspace").display()
            )
        }));

        engine.close_session(session.id()).await.unwrap();
        assert_eq!(
            session
                .exec_shell(ShellCommandRequest {
                    command: "echo after close".into(),
                    cwd: None,
                    include_in_context: false,
                    timeout_ms: None,
                })
                .await
                .unwrap_err()
                .code,
            ErrorCode::InvalidState
        );
        assert!(session.list_processes().await.unwrap().is_empty());
    });
}

#[test]
fn stop_process_and_timeout_kill_running_shell_and_handle_errors() {
    block_on(async {
        let store = Arc::new(InMemorySessionStore::default());
        let env = Arc::new(FakeExecutionEnvironment::new());
        let engine = EngineBuilder::new(Arc::clone(&store) as _)
            .with_clock(Arc::new(StepClock::new(2_000)))
            .with_execution_environment(Arc::clone(&env) as _)
            .build()
            .unwrap();
        let session = engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig::default(),
            })
            .await
            .unwrap();
        let mut stream = session.subscribe(None).await.unwrap();

        assert_eq!(
            session
                .stop_process(&ExecutionId::parse("missing-proc").unwrap())
                .await
                .unwrap_err()
                .code,
            ErrorCode::NotFound
        );

        let mut stop_cmd = env.push_ready(Ok(()));
        let stop_id = session
            .exec_shell(ShellCommandRequest {
                command: "sleep 60".into(),
                cwd: None,
                include_in_context: true,
                timeout_ms: None,
            })
            .await
            .unwrap();
        let _ = collect_until_process_status(&mut stream, &stop_id, ProcessStatus::Running).await;
        stop_cmd.send_bytes(OutputStreamKind::Stdout, b"working...");
        loop {
            let envelope = next_event(&mut stream).await.unwrap();
            if matches!(
                envelope.event,
                EngineEvent::ShellOutput {
                    ref execution_id,
                    ref output,
                } if *execution_id == stop_id && output == "working..."
            ) {
                break;
            }
        }

        let stop_session = Arc::clone(&session);
        let stop_target = stop_id.clone();
        let stop_task = tokio::spawn(async move { stop_session.stop_process(&stop_target).await });
        stop_cmd.wait_kill_called().await;
        assert!(stop_cmd.is_cancel_triggered());
        assert_eq!(stop_cmd.kill_count(), 1);
        stop_cmd.close_output();
        wait_join("stop_process ok", stop_task).await.unwrap();

        assert!(session.list_processes().await.unwrap().is_empty());
        let (stop_events, stop_exec) = collect_until_shell_finished(&mut stream, &stop_id).await;
        assert!(stop_events.iter().any(|e| {
            matches!(
                &e.event,
                EngineEvent::ProcessUpdated { snapshot }
                    if snapshot.execution_id == stop_id
                        && snapshot.status == ProcessStatus::Stopped
                        && snapshot.exit_code.is_none()
            )
        }));
        assert_eq!(stop_exec.status, ToolStatus::Interrupted);
        assert_eq!(stop_exec.exit_code, None);
        assert_eq!(stop_exec.output_preview, "working...");
        assert_eq!(
            session.stop_process(&stop_id).await.unwrap_err().code,
            ErrorCode::NotFound
        );

        let mut kill_fail_cmd = env.push_ready_kills(
            vec![Err(EngineError::new(
                ErrorCode::Internal,
                "failed to signal process",
            ))],
            Ok(()),
        );
        let kill_fail_id = session
            .exec_shell(ShellCommandRequest {
                command: "stuck".into(),
                cwd: None,
                include_in_context: false,
                timeout_ms: None,
            })
            .await
            .unwrap();
        let _ =
            collect_until_process_status(&mut stream, &kill_fail_id, ProcessStatus::Running).await;
        let stop_session = Arc::clone(&session);
        let stop_target = kill_fail_id.clone();
        let fail_stop_task =
            tokio::spawn(async move { stop_session.stop_process(&stop_target).await });
        kill_fail_cmd.wait_kill_called().await;
        let stop_err = wait_join("stop_process kill error", fail_stop_task)
            .await
            .unwrap_err();
        assert_eq!(stop_err.code, ErrorCode::Internal);

        let still_listed = session.list_processes().await.unwrap();
        assert_eq!(still_listed.len(), 1);
        assert_eq!(still_listed[0].execution_id, kill_fail_id);
        assert_eq!(still_listed[0].status, ProcessStatus::Running);

        kill_fail_cmd.close_output();
        session.stop_process(&kill_fail_id).await.unwrap();
        assert_eq!(kill_fail_cmd.kill_count(), 2);
        assert!(session.list_processes().await.unwrap().is_empty());

        let (kill_fail_events, kill_fail_exec) =
            collect_until_shell_finished(&mut stream, &kill_fail_id).await;
        assert!(kill_fail_events.iter().any(|e| {
            matches!(
                &e.event,
                EngineEvent::Warning { error } if error.code == ErrorCode::Internal
            )
        }));
        assert!(kill_fail_events.iter().any(|e| {
            matches!(
                &e.event,
                EngineEvent::ProcessUpdated { snapshot }
                    if snapshot.execution_id == kill_fail_id
                        && snapshot.status == ProcessStatus::Stopped
            )
        }));
        assert_eq!(kill_fail_exec.status, ToolStatus::Interrupted);

        let mut timeout_cmd = env.push_ready(Ok(()));
        let timeout_id = session
            .exec_shell(ShellCommandRequest {
                command: "slow".into(),
                cwd: None,
                include_in_context: true,
                timeout_ms: Some(30),
            })
            .await
            .unwrap();
        timeout_cmd.wait_kill_called().await;
        assert!(timeout_cmd.is_cancel_triggered());
        assert_eq!(timeout_cmd.kill_count(), 1);
        timeout_cmd.close_output();

        let (timeout_events, timeout_exec) =
            collect_until_shell_finished(&mut stream, &timeout_id).await;
        assert!(timeout_events.iter().any(|e| {
            matches!(
                &e.event,
                EngineEvent::ProcessUpdated { snapshot }
                    if snapshot.execution_id == timeout_id
                        && snapshot.status == ProcessStatus::TimedOut
                        && snapshot.exit_code.is_none()
            )
        }));
        assert_eq!(timeout_exec.status, ToolStatus::TimedOut);
        assert_eq!(timeout_exec.exit_code, None);
        assert!(session.list_processes().await.unwrap().is_empty());

        let mut huge_cmd = env.push_ready(Ok(()));
        let huge_id = session
            .exec_shell(ShellCommandRequest {
                command: "dump".into(),
                cwd: None,
                include_in_context: false,
                timeout_ms: None,
            })
            .await
            .unwrap();
        let part_a = "a".repeat(10_000);
        let part_b = "🦀".repeat(3_000);
        huge_cmd.send_bytes(OutputStreamKind::Stdout, part_a.as_bytes().to_vec());
        huge_cmd.send_bytes(OutputStreamKind::Stdout, part_b.as_bytes().to_vec());
        huge_cmd.close_output();
        huge_cmd.finish(Ok(ExecExitStatus {
            code: Some(0),
            interrupted: false,
            timed_out: false,
        }));

        let (huge_events, huge_exec) = collect_until_shell_finished(&mut stream, &huge_id).await;
        let streamed_full: String = huge_events
            .iter()
            .filter_map(|e| match &e.event {
                EngineEvent::ShellOutput {
                    execution_id,
                    output,
                } if *execution_id == huge_id => Some(output.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(streamed_full.len(), part_a.len() + part_b.len());
        assert!(
            huge_exec
                .output_preview
                .starts_with("...[output truncated]\n")
        );
        assert!(huge_exec.output_preview.len() <= 16_384);
        assert!(huge_exec.output_preview.ends_with('🦀'));

        engine.close_session(session.id()).await.unwrap();
        assert_eq!(
            session
                .stop_process(&ExecutionId::parse("after-close").unwrap())
                .await
                .unwrap_err()
                .code,
            ErrorCode::InvalidState
        );
    });
}

#[test]
fn exec_shell_fences_rewind_cleans_up_on_close_and_survives_interleaved_tool_turn() {
    block_on(async {
        let store = Arc::new(InMemorySessionStore::default());
        let env = Arc::new(FakeExecutionEnvironment::new());
        let adapter = Arc::new(FakeApiAdapter::new(ApiFormat::Responses));
        let call_1 = ToolCall {
            id: CallId::parse("call-interleaved-1").unwrap(),
            name: "gated_read".into(),
            arguments: json!({}),
            provider_state: None,
        };
        adapter.push_sync({
            let call_1 = call_1.clone();
            move |_req, _sink| {
                Ok(GenerationOutcome {
                    parts: vec![AssistantPart::ToolCall(call_1.clone())],
                    status: ResponseStatus::Completed,
                    reason: None,
                    usage: None,
                    effective_service_tier: None,
                })
            }
        });
        adapter.push_sync(|_req, _sink| {
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::Text {
                    text: "turn finished".into(),
                    provider_state: None,
                }],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            })
        });

        let (tool_entered_tx, tool_entered_rx) = oneshot::channel::<()>();
        let (tool_release_tx, tool_release_rx) = oneshot::channel::<()>();
        let tool_entered_slot = Arc::new(Mutex::new(Some(tool_entered_tx)));
        let tool_release_slot = Arc::new(Mutex::new(Some(tool_release_rx)));
        let gated_tool = Arc::new(FakeTool::new(
            "gated_read",
            true,
            false,
            vec![],
            move |_prepared, _ctx, _chunks, _cancel| {
                let entered_tx = tool_entered_slot.lock().unwrap().take();
                let release_rx = tool_release_slot.lock().unwrap().take();
                Box::pin(async move {
                    if let Some(tx) = entered_tx {
                        let _ = tx.send(());
                    }
                    if let Some(rx) = release_rx {
                        let _ = rx.await;
                    }
                    Ok(ToolExecutionOutput {
                        status: ToolStatus::Succeeded,
                        content: vec![ContentPart::Text {
                            text: "tool_a ok".into(),
                        }],
                        metadata: None,
                    })
                })
            },
        ));

        let engine = EngineBuilder::new(Arc::clone(&store) as _)
            .with_clock(Arc::new(StepClock::new(3_000)))
            .with_execution_environment(Arc::clone(&env) as _)
            .with_connection(sample_connection("conn-a", ApiFormat::Responses, false))
            .with_api_adapter(Arc::clone(&adapter) as _)
            .with_tool_provider(Arc::new(FakeToolProvider::new(
                "tools",
                None,
                vec![gated_tool],
            )))
            .with_approval_policy(Arc::new(StaticApprovalPolicy {
                name: "allow".into(),
                decision: ApprovalDecision::Allow {
                    reason: None,
                    evidence: Map::new(),
                },
            }))
            .build()
            .unwrap();

        let session = engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig {
                    selection: Some(sample_selection("conn-a", "model-a")),
                    ..Default::default()
                },
            })
            .await
            .unwrap();
        let mut stream = session.subscribe(None).await.unwrap();

        let turn_id = session
            .submit_turn(TurnInput::text("run tool"))
            .await
            .unwrap();
        wait_signal("gated tool entered", tool_entered_rx).await;

        let mut interleaved_cmd = env.push_ready(Ok(()));
        let interleaved_id = session
            .exec_shell(ShellCommandRequest {
                command: "echo during tool".into(),
                cwd: None,
                include_in_context: true,
                timeout_ms: None,
            })
            .await
            .unwrap();
        interleaved_cmd.send_bytes(OutputStreamKind::Stdout, b"mid-turn\n");
        interleaved_cmd.close_output();
        interleaved_cmd.finish(Ok(ExecExitStatus {
            code: Some(0),
            interrupted: false,
            timed_out: false,
        }));
        let (_, _) = collect_until_shell_finished(&mut stream, &interleaved_id).await;

        let _ = tool_release_tx.send(());
        let (_, finish_reason, _) = collect_until_turn_finished(&mut stream, turn_id).await;
        assert_eq!(finish_reason, TurnFinishReason::Completed);

        let recorded_reqs = adapter.recorded_requests();
        assert_eq!(recorded_reqs.len(), 2);
        let step2_msgs = &recorded_reqs[1].messages;
        assert_eq!(step2_msgs.len(), 4);
        assert_eq!(step2_msgs[2].role, Role::User);
        assert!(matches!(
            &step2_msgs[2].parts[0],
            InputPart::ToolResult(result)
                if result.call_id == call_1.id
                    && result.status == ToolStatus::Succeeded
                    && matches!(
                        result.content.first(),
                        Some(ContentPart::Text { text }) if text == "tool_a ok"
                    )
        ));
        assert_eq!(step2_msgs[3].role, Role::User);
        assert!(matches!(
            step2_msgs[3].parts.first(),
            Some(InputPart::Content(ContentPart::Text { text }))
                if text.contains("$ echo during tool") && text.contains("mid-turn\n")
        ));

        let mut pre_rewind_cmd = env.push_ready(Ok(()));
        let pre_rewind_id = session
            .exec_shell(ShellCommandRequest {
                command: "echo stale".into(),
                cwd: None,
                include_in_context: true,
                timeout_ms: None,
            })
            .await
            .unwrap();
        let _ =
            collect_until_process_status(&mut stream, &pre_rewind_id, ProcessStatus::Running).await;

        session
            .rewind(RewindTarget::RecordCount { count: 1 })
            .await
            .unwrap();

        pre_rewind_cmd.send_bytes(OutputStreamKind::Stdout, b"stale pre-rewind\n");
        pre_rewind_cmd.close_output();
        pre_rewind_cmd.finish(Ok(ExecExitStatus {
            code: Some(0),
            interrupted: false,
            timed_out: false,
        }));
        let _ = collect_until_process_status(&mut stream, &pre_rewind_id, ProcessStatus::Succeeded)
            .await;
        assert!(session.list_processes().await.unwrap().is_empty());

        let mut post_rewind_cmd = env.push_ready(Ok(()));
        let post_rewind_id = session
            .exec_shell(ShellCommandRequest {
                command: "echo fresh".into(),
                cwd: None,
                include_in_context: true,
                timeout_ms: None,
            })
            .await
            .unwrap();
        post_rewind_cmd.send_bytes(OutputStreamKind::Stdout, b"fresh\n");
        post_rewind_cmd.close_output();
        post_rewind_cmd.finish(Ok(ExecExitStatus {
            code: Some(0),
            interrupted: false,
            timed_out: false,
        }));
        let (post_events, _) = collect_until_shell_finished(&mut stream, &post_rewind_id).await;
        assert!(!post_events.iter().any(|e| {
            matches!(
                &e.event,
                EngineEvent::ShellFinished { execution } if execution.execution_id == pre_rewind_id
            )
        }));
        let snap_records = session.snapshot().await.unwrap().records;
        assert!(
            !snap_records
                .iter()
                .any(|r| { matches!(r, Record::Shell(s) if s.execution_id == pre_rewind_id) })
        );
        assert!(
            snap_records
                .iter()
                .any(|r| { matches!(r, Record::Shell(s) if s.execution_id == post_rewind_id) })
        );

        let close_cmd = env.push_ready(Ok(()));
        let close_id = session
            .exec_shell(ShellCommandRequest {
                command: "sleep 999".into(),
                cwd: None,
                include_in_context: true,
                timeout_ms: None,
            })
            .await
            .unwrap();
        let _ = collect_until_process_status(&mut stream, &close_id, ProcessStatus::Running).await;
        assert_eq!(session.list_processes().await.unwrap().len(), 1);

        engine.close_session(session.id()).await.unwrap();
        assert_eq!(close_cmd.kill_count(), 1);
        assert!(close_cmd.is_cancel_triggered());
        assert!(session.list_processes().await.unwrap().is_empty());
        assert!(next_event(&mut stream).await.is_none());
        assert!(
            !store
                .stored_records(session.id())
                .iter()
                .any(|r| matches!(r, Record::Shell(s) if s.execution_id == close_id))
        );

        let race_session = engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig::default(),
            })
            .await
            .unwrap();
        let (race_entered_rx, race_release_tx, race_ctrl) = env.push_gated(Ok(()));
        let race_session_clone = Arc::clone(&race_session);
        let race_task = tokio::spawn(async move {
            race_session_clone
                .exec_shell(ShellCommandRequest {
                    command: "race spawn".into(),
                    cwd: None,
                    include_in_context: false,
                    timeout_ms: None,
                })
                .await
        });
        let race_cancel = tokio::time::timeout(Duration::from_secs(5), race_entered_rx)
            .await
            .expect("timed out waiting for gated spawn")
            .unwrap();
        assert!(!race_cancel.is_cancelled());
        engine.close_session(race_session.id()).await.unwrap();
        assert!(race_cancel.is_cancelled());
        let _ = race_release_tx.send(());
        let race_err = wait_join("race exec_shell", race_task).await.unwrap_err();
        assert_eq!(race_err.code, ErrorCode::InvalidState);
        assert_eq!(race_ctrl.kill_count(), 1);
        assert!(race_session.list_processes().await.unwrap().is_empty());

        let drop_session = engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig::default(),
            })
            .await
            .unwrap();
        let (drop_entered_rx, drop_release_tx, _drop_ctrl) = env.push_gated(Ok(()));
        let drop_session_clone = Arc::clone(&drop_session);
        let drop_task = tokio::spawn(async move {
            drop_session_clone
                .exec_shell(ShellCommandRequest {
                    command: "dropped spawn".into(),
                    cwd: None,
                    include_in_context: false,
                    timeout_ms: None,
                })
                .await
        });
        let drop_cancel = tokio::time::timeout(Duration::from_secs(5), drop_entered_rx)
            .await
            .expect("timed out waiting for dropped spawn entry")
            .unwrap();
        assert!(!drop_cancel.is_cancelled());
        drop_task.abort();
        let _ = drop_task.await;
        assert!(drop_cancel.is_cancelled());
        let _ = drop_release_tx.send(());
        engine.close_session(drop_session.id()).await.unwrap();

        struct FailShellAppendWriter {
            inner: Box<dyn SessionWriter>,
        }

        #[async_trait]
        impl SessionWriter for FailShellAppendWriter {
            fn header(&self) -> &SessionHeader {
                self.inner.header()
            }

            fn metadata(&self) -> &SessionMetadata {
                self.inner.metadata()
            }

            fn records(&self) -> &[Record] {
                self.inner.records()
            }

            async fn append(&mut self, record: Record) -> Result<()> {
                if matches!(record, Record::Shell(_)) {
                    return Err(EngineError::new(
                        ErrorCode::StorageFailure,
                        "disk full writing shell record",
                    ));
                }
                self.inner.append(record).await
            }

            async fn replace(
                &mut self,
                records: Vec<Record>,
                metadata: SessionMetadata,
            ) -> Result<ReplacementResult> {
                self.inner.replace(records, metadata).await
            }

            async fn update_metadata(&mut self, metadata: SessionMetadata) -> Result<()> {
                self.inner.update_metadata(metadata).await
            }

            async fn flush(&mut self) -> Result<()> {
                self.inner.flush().await
            }
        }

        struct FailShellAppendStore {
            inner: Arc<InMemorySessionStore>,
        }

        #[async_trait]
        impl SessionStore for FailShellAppendStore {
            async fn create(&self, header: SessionHeader) -> Result<Box<dyn SessionWriter>> {
                Ok(Box::new(FailShellAppendWriter {
                    inner: self.inner.create(header).await?,
                }))
            }

            async fn open(&self, session_id: SessionId) -> Result<Box<dyn SessionWriter>> {
                Ok(Box::new(FailShellAppendWriter {
                    inner: self.inner.open(session_id).await?,
                }))
            }

            async fn list(&self, filter: SessionFilter) -> Result<Vec<SessionSummary>> {
                self.inner.list(filter).await
            }

            async fn delete(&self, session_id: SessionId) -> Result<bool> {
                self.inner.delete(session_id).await
            }
        }

        let fail_backing = Arc::new(InMemorySessionStore::default());
        let fail_env = Arc::new(FakeExecutionEnvironment::new());
        let fail_engine = EngineBuilder::new(Arc::new(FailShellAppendStore {
            inner: Arc::clone(&fail_backing),
        }))
        .with_clock(Arc::new(StepClock::new(4_000)))
        .with_execution_environment(Arc::clone(&fail_env) as _)
        .build()
        .unwrap();
        let fail_session = fail_engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig::default(),
            })
            .await
            .unwrap();
        let mut fail_stream = fail_session.subscribe(None).await.unwrap();

        let mut fail_cmd = fail_env.push_ready(Ok(()));
        let fail_id = fail_session
            .exec_shell(ShellCommandRequest {
                command: "echo ok".into(),
                cwd: None,
                include_in_context: true,
                timeout_ms: None,
            })
            .await
            .unwrap();
        fail_cmd.send_bytes(OutputStreamKind::Stdout, b"ok\n");
        fail_cmd.close_output();
        fail_cmd.finish(Ok(ExecExitStatus {
            code: Some(0),
            interrupted: false,
            timed_out: false,
        }));

        let mut saw_succeeded = false;
        let mut saw_warning = false;
        while !saw_warning {
            let envelope = next_event(&mut fail_stream)
                .await
                .expect("expected warning event after shell append failure");
            match envelope.event {
                EngineEvent::ProcessUpdated { snapshot }
                    if snapshot.execution_id == fail_id
                        && snapshot.status == ProcessStatus::Succeeded =>
                {
                    saw_succeeded = true;
                }
                EngineEvent::Warning { error } if error.code == ErrorCode::StorageFailure => {
                    saw_warning = true;
                }
                EngineEvent::ShellFinished { execution } if execution.execution_id == fail_id => {
                    panic!("ShellFinished must not emit when writer.append fails");
                }
                _ => {}
            }
        }
        assert!(saw_succeeded);
        assert!(fail_session.list_processes().await.unwrap().is_empty());
        assert!(
            !fail_session
                .snapshot()
                .await
                .unwrap()
                .records
                .iter()
                .any(|r| matches!(r, Record::Shell(_)))
        );
        assert!(
            !fail_backing
                .stored_records(fail_session.id())
                .iter()
                .any(|r| matches!(r, Record::Shell(_)))
        );
        fail_engine.close_session(fail_session.id()).await.unwrap();
        while let Some(envelope) = next_event(&mut fail_stream).await {
            if matches!(
                envelope.event,
                EngineEvent::ShellFinished { ref execution } if execution.execution_id == fail_id
            ) {
                panic!("ShellFinished must not emit after StorageFailure warning");
            }
        }
    });
}

#[test]
fn shell_review_regressions_cover_read_only_race_stream_utf8_stop_persistence_and_panic_cleanup() {
    block_on(async {
        let store = Arc::new(InMemorySessionStore::default());
        let env = Arc::new(FakeExecutionEnvironment::new());
        let engine = EngineBuilder::new(Arc::clone(&store) as _)
            .with_clock(Arc::new(StepClock::new(5_000)))
            .with_execution_environment(Arc::clone(&env) as _)
            .build()
            .unwrap();

        let ro_session = engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig::default(),
            })
            .await
            .unwrap();
        let (ro_entered_rx, ro_release_tx, mut ro_ctrl) = env.push_gated(Ok(()));
        let ro_session_clone = Arc::clone(&ro_session);
        let ro_task = tokio::spawn(async move {
            ro_session_clone
                .exec_shell(ShellCommandRequest {
                    command: "started before read-only".into(),
                    cwd: None,
                    include_in_context: true,
                    timeout_ms: None,
                })
                .await
        });
        let _ro_cancel = tokio::time::timeout(Duration::from_secs(5), ro_entered_rx)
            .await
            .expect("timed out waiting for gated spawn")
            .unwrap();

        let mut cfg_fut = std::pin::pin!(ro_session.configure(SessionConfig {
            read_only: true,
            ..Default::default()
        }));
        let noop_waker = std::task::Waker::noop();
        let mut noop_cx = std::task::Context::from_waker(noop_waker);
        assert!(cfg_fut.as_mut().poll(&mut noop_cx).is_pending());

        let _ = ro_release_tx.send(());
        let ro_started_id = wait_join("in-flight exec_shell before read_only", ro_task)
            .await
            .unwrap();
        cfg_fut.await.unwrap();

        let specs_before_post_ro = env.recorded_specs().len();
        let post_ro_err = ro_session
            .exec_shell(ShellCommandRequest {
                command: "touch forbidden".into(),
                cwd: None,
                include_in_context: true,
                timeout_ms: None,
            })
            .await
            .unwrap_err();
        assert_eq!(post_ro_err.code, ErrorCode::PermissionDenied);
        assert_eq!(env.recorded_specs().len(), specs_before_post_ro);

        ro_ctrl.close_output();
        ro_session.stop_process(&ro_started_id).await.unwrap();
        engine.close_session(ro_session.id()).await.unwrap();

        let (cfg_append_entered_tx, cfg_append_entered_rx) = oneshot::channel();
        let (cfg_append_release_tx, cfg_append_release_rx) = oneshot::channel();
        struct GatedConfigAppendWriter {
            inner: Box<dyn SessionWriter>,
            entered: Arc<Mutex<Option<oneshot::Sender<()>>>>,
            release: Arc<Mutex<Option<oneshot::Receiver<()>>>>,
        }
        #[async_trait]
        impl SessionWriter for GatedConfigAppendWriter {
            fn header(&self) -> &SessionHeader {
                self.inner.header()
            }
            fn metadata(&self) -> &SessionMetadata {
                self.inner.metadata()
            }
            fn records(&self) -> &[Record] {
                self.inner.records()
            }
            async fn append(&mut self, record: Record) -> Result<()> {
                if matches!(record, Record::Config(_)) {
                    let entered = self.entered.lock().unwrap().take();
                    if let Some(tx) = entered {
                        let _ = tx.send(());
                    }
                    let release = self.release.lock().unwrap().take();
                    if let Some(rx) = release {
                        let _ = rx.await;
                    }
                }
                self.inner.append(record).await
            }
            async fn replace(
                &mut self,
                records: Vec<Record>,
                metadata: SessionMetadata,
            ) -> Result<ReplacementResult> {
                self.inner.replace(records, metadata).await
            }
            async fn update_metadata(&mut self, metadata: SessionMetadata) -> Result<()> {
                self.inner.update_metadata(metadata).await
            }
            async fn flush(&mut self) -> Result<()> {
                self.inner.flush().await
            }
        }
        struct GatedConfigAppendStore {
            inner: Arc<InMemorySessionStore>,
            entered: Arc<Mutex<Option<oneshot::Sender<()>>>>,
            release: Arc<Mutex<Option<oneshot::Receiver<()>>>>,
        }
        #[async_trait]
        impl SessionStore for GatedConfigAppendStore {
            async fn create(&self, header: SessionHeader) -> Result<Box<dyn SessionWriter>> {
                Ok(Box::new(GatedConfigAppendWriter {
                    inner: self.inner.create(header).await?,
                    entered: Arc::clone(&self.entered),
                    release: Arc::clone(&self.release),
                }))
            }
            async fn open(&self, session_id: SessionId) -> Result<Box<dyn SessionWriter>> {
                Ok(Box::new(GatedConfigAppendWriter {
                    inner: self.inner.open(session_id).await?,
                    entered: Arc::clone(&self.entered),
                    release: Arc::clone(&self.release),
                }))
            }
            async fn list(&self, filter: SessionFilter) -> Result<Vec<SessionSummary>> {
                self.inner.list(filter).await
            }
            async fn delete(&self, session_id: SessionId) -> Result<bool> {
                self.inner.delete(session_id).await
            }
        }
        let gate_ro_env = Arc::new(FakeExecutionEnvironment::new());
        let gate_ro_engine = EngineBuilder::new(Arc::new(GatedConfigAppendStore {
            inner: Arc::new(InMemorySessionStore::default()),
            entered: Arc::new(Mutex::new(Some(cfg_append_entered_tx))),
            release: Arc::new(Mutex::new(Some(cfg_append_release_rx))),
        }))
        .with_clock(Arc::new(StepClock::new(5_500)))
        .with_execution_environment(Arc::clone(&gate_ro_env) as _)
        .build()
        .unwrap();
        let gate_ro_session = gate_ro_engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig::default(),
            })
            .await
            .unwrap();
        let gate_ro_cfg_session = Arc::clone(&gate_ro_session);
        let gate_ro_cfg_task = tokio::spawn(async move {
            gate_ro_cfg_session
                .configure(SessionConfig {
                    read_only: true,
                    ..Default::default()
                })
                .await
        });
        wait_signal(
            "configure(read_only: true) entered append",
            cfg_append_entered_rx,
        )
        .await;
        let mut gate_ro_exec_fut =
            std::pin::pin!(gate_ro_session.exec_shell(ShellCommandRequest {
                command: "must never spawn".into(),
                cwd: None,
                include_in_context: true,
                timeout_ms: None,
            }));
        let noop_waker = std::task::Waker::noop();
        let mut noop_cx = std::task::Context::from_waker(noop_waker);
        assert!(gate_ro_exec_fut.as_mut().poll(&mut noop_cx).is_pending());
        assert!(gate_ro_env.recorded_specs().is_empty());
        let _ = cfg_append_release_tx.send(());
        wait_join("configure(read_only: true) commit", gate_ro_cfg_task)
            .await
            .unwrap();
        let blocked_err = tokio::time::timeout(Duration::from_secs(5), gate_ro_exec_fut)
            .await
            .expect("timed out waiting for exec_shell behind configure")
            .unwrap_err();
        assert_eq!(blocked_err.code, ErrorCode::PermissionDenied);
        assert!(gate_ro_env.recorded_specs().is_empty());
        gate_ro_engine
            .close_session(gate_ro_session.id())
            .await
            .unwrap();

        let utf8_session = engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig::default(),
            })
            .await
            .unwrap();
        let mut utf8_stream = utf8_session.subscribe(None).await.unwrap();
        let mut utf8_cmd = env.push_ready(Ok(()));
        let utf8_id = utf8_session
            .exec_shell(ShellCommandRequest {
                command: "mixed streams".into(),
                cwd: None,
                include_in_context: true,
                timeout_ms: None,
            })
            .await
            .unwrap();
        let _ =
            collect_until_process_status(&mut utf8_stream, &utf8_id, ProcessStatus::Running).await;
        utf8_cmd.send_bytes(OutputStreamKind::Stdout, b"ok \xF0\x9F");
        utf8_cmd.send_bytes(OutputStreamKind::Stderr, b"warn\n");
        utf8_cmd.send_bytes(OutputStreamKind::Stdout, b"\xA6\x80\n");
        utf8_cmd.close_output();
        utf8_cmd.finish(Ok(ExecExitStatus {
            code: Some(0),
            interrupted: false,
            timed_out: false,
        }));
        let (utf8_events, utf8_exec) =
            collect_until_shell_finished(&mut utf8_stream, &utf8_id).await;
        let streamed: String = utf8_events
            .iter()
            .filter_map(|e| match &e.event {
                EngineEvent::ShellOutput {
                    execution_id,
                    output,
                } if *execution_id == utf8_id => Some(output.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(streamed, "ok warn\n🦀\n");
        assert_eq!(utf8_exec.output_preview, "ok warn\n🦀\n");
        engine.close_session(utf8_session.id()).await.unwrap();

        struct GatedShellAppendWriter {
            inner: Box<dyn SessionWriter>,
            entered: Arc<Mutex<Option<oneshot::Sender<()>>>>,
            release: Arc<Mutex<Option<oneshot::Receiver<()>>>>,
        }

        #[async_trait]
        impl SessionWriter for GatedShellAppendWriter {
            fn header(&self) -> &SessionHeader {
                self.inner.header()
            }

            fn metadata(&self) -> &SessionMetadata {
                self.inner.metadata()
            }

            fn records(&self) -> &[Record] {
                self.inner.records()
            }

            async fn append(&mut self, record: Record) -> Result<()> {
                if matches!(record, Record::Shell(_)) {
                    let entered = self.entered.lock().unwrap().take();
                    if let Some(tx) = entered {
                        let _ = tx.send(());
                    }
                    let release = self.release.lock().unwrap().take();
                    if let Some(rx) = release {
                        let _ = rx.await;
                    }
                }
                self.inner.append(record).await
            }

            async fn replace(
                &mut self,
                records: Vec<Record>,
                metadata: SessionMetadata,
            ) -> Result<ReplacementResult> {
                self.inner.replace(records, metadata).await
            }

            async fn update_metadata(&mut self, metadata: SessionMetadata) -> Result<()> {
                self.inner.update_metadata(metadata).await
            }

            async fn flush(&mut self) -> Result<()> {
                self.inner.flush().await
            }
        }

        struct GatedShellAppendStore {
            inner: Arc<InMemorySessionStore>,
            entered: Arc<Mutex<Option<oneshot::Sender<()>>>>,
            release: Arc<Mutex<Option<oneshot::Receiver<()>>>>,
        }

        #[async_trait]
        impl SessionStore for GatedShellAppendStore {
            async fn create(&self, header: SessionHeader) -> Result<Box<dyn SessionWriter>> {
                Ok(Box::new(GatedShellAppendWriter {
                    inner: self.inner.create(header).await?,
                    entered: Arc::clone(&self.entered),
                    release: Arc::clone(&self.release),
                }))
            }

            async fn open(&self, session_id: SessionId) -> Result<Box<dyn SessionWriter>> {
                Ok(Box::new(GatedShellAppendWriter {
                    inner: self.inner.open(session_id).await?,
                    entered: Arc::clone(&self.entered),
                    release: Arc::clone(&self.release),
                }))
            }

            async fn list(&self, filter: SessionFilter) -> Result<Vec<SessionSummary>> {
                self.inner.list(filter).await
            }

            async fn delete(&self, session_id: SessionId) -> Result<bool> {
                self.inner.delete(session_id).await
            }
        }

        let (append_entered_tx, append_entered_rx) = oneshot::channel();
        let (append_release_tx, append_release_rx) = oneshot::channel();
        let stop_backing = Arc::new(InMemorySessionStore::default());
        let stop_env = Arc::new(FakeExecutionEnvironment::new());
        let stop_engine = EngineBuilder::new(Arc::new(GatedShellAppendStore {
            inner: Arc::clone(&stop_backing),
            entered: Arc::new(Mutex::new(Some(append_entered_tx))),
            release: Arc::new(Mutex::new(Some(append_release_rx))),
        }))
        .with_clock(Arc::new(StepClock::new(6_000)))
        .with_execution_environment(Arc::clone(&stop_env) as _)
        .build()
        .unwrap();
        let stop_session = stop_engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig::default(),
            })
            .await
            .unwrap();
        let mut stop_stream = stop_session.subscribe(None).await.unwrap();
        let mut stop_cmd = stop_env.push_ready(Ok(()));
        let stop_id = stop_session
            .exec_shell(ShellCommandRequest {
                command: "long task".into(),
                cwd: None,
                include_in_context: true,
                timeout_ms: None,
            })
            .await
            .unwrap();
        let _ =
            collect_until_process_status(&mut stop_stream, &stop_id, ProcessStatus::Running).await;
        stop_cmd.close_output();

        {
            let mut stop_fut = std::pin::pin!(stop_session.stop_process(&stop_id));
            let mut entered_rx = append_entered_rx;
            let entered_before_stop = std::future::poll_fn(|cx| {
                if let std::task::Poll::Ready(res) = Pin::new(&mut entered_rx).poll(cx) {
                    return std::task::Poll::Ready(Ok(res));
                }
                if let std::task::Poll::Ready(stop_res) = stop_fut.as_mut().poll(cx) {
                    return std::task::Poll::Ready(Err(stop_res));
                }
                std::task::Poll::Pending
            });
            match tokio::time::timeout(Duration::from_secs(5), entered_before_stop).await {
                Ok(Ok(Ok(()))) => {}
                Ok(Err(stop_res)) => {
                    panic!("stop_process resolved before append entered: {stop_res:?}");
                }
                other => panic!("unexpected wait outcome for append entry: {other:?}"),
            }
            tokio::task::yield_now().await;
            let noop_waker = std::task::Waker::noop();
            let mut noop_cx = std::task::Context::from_waker(noop_waker);
            assert!(stop_fut.as_mut().poll(&mut noop_cx).is_pending());
            let _ = append_release_tx.send(());
            tokio::time::timeout(Duration::from_secs(5), stop_fut)
                .await
                .expect("timed out waiting for stop_process after append release")
                .unwrap();
        }

        let snap_after_stop = stop_session.snapshot().await.unwrap();
        assert!(snap_after_stop.active_processes.is_empty());
        assert!(snap_after_stop.records.iter().any(|r| matches!(
            r,
            Record::Shell(s) if s.execution_id == stop_id && s.status == ToolStatus::Interrupted
        )));
        stop_engine.close_session(stop_session.id()).await.unwrap();
        assert!(
            stop_backing
                .stored_records(stop_session.id())
                .iter()
                .any(|r| matches!(
                    r,
                    Record::Shell(s) if s.execution_id == stop_id && s.status == ToolStatus::Interrupted
                ))
        );

        struct PanickingKillHandle;

        #[async_trait]
        impl CommandHandle for PanickingKillHandle {
            fn output(&mut self) -> Option<BoxOutputStream> {
                None
            }

            async fn wait(&mut self) -> Result<ExecExitStatus> {
                std::future::pending().await
            }

            async fn kill(&mut self) -> Result<()> {
                panic!("simulated command handle kill panic");
            }
        }

        struct PanickingCommandRunner;

        #[async_trait]
        impl CommandRunner for PanickingCommandRunner {
            async fn spawn(
                &self,
                _spec: CommandSpec,
                _cancel: CancellationToken,
            ) -> Result<Box<dyn CommandHandle>> {
                Ok(Box::new(PanickingKillHandle))
            }
        }

        struct PanickingExecutionEnv {
            fs: NoopExecutionEnvironment,
            runner: PanickingCommandRunner,
        }

        impl ExecutionEnvironment for PanickingExecutionEnv {
            fn kind(&self) -> &str {
                "panicking"
            }

            fn fs(&self) -> &dyn FileSystem {
                self.fs.fs()
            }

            fn commands(&self) -> &dyn CommandRunner {
                &self.runner
            }
        }

        let panic_engine = EngineBuilder::new(Arc::new(InMemorySessionStore::default()))
            .with_clock(Arc::new(StepClock::new(7_000)))
            .with_execution_environment(Arc::new(PanickingExecutionEnv {
                fs: NoopExecutionEnvironment,
                runner: PanickingCommandRunner,
            }))
            .build()
            .unwrap();
        let panic_session = panic_engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig::default(),
            })
            .await
            .unwrap();
        let panic_id = panic_session
            .exec_shell(ShellCommandRequest {
                command: "will panic on kill".into(),
                cwd: None,
                include_in_context: false,
                timeout_ms: None,
            })
            .await
            .unwrap();
        assert_eq!(panic_session.list_processes().await.unwrap().len(), 1);
        let panic_err = panic_session.stop_process(&panic_id).await.unwrap_err();
        assert_eq!(panic_err.code, ErrorCode::Internal);
        assert!(panic_session.list_processes().await.unwrap().is_empty());
        assert!(
            panic_session
                .snapshot()
                .await
                .unwrap()
                .active_processes
                .is_empty()
        );
        assert_eq!(
            panic_session
                .stop_process(&panic_id)
                .await
                .unwrap_err()
                .code,
            ErrorCode::NotFound
        );
        panic_engine
            .close_session(panic_session.id())
            .await
            .unwrap();

        let extra_env = Arc::new(FakeExecutionEnvironment::new());
        let extra_engine = EngineBuilder::new(Arc::new(InMemorySessionStore::default()))
            .with_clock(Arc::new(StepClock::new(8_000)))
            .with_execution_environment(Arc::clone(&extra_env) as _)
            .build()
            .unwrap();

        let chunk_session = extra_engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig::default(),
            })
            .await
            .unwrap();
        let mut chunk_stream = chunk_session.subscribe(None).await.unwrap();
        let mut chunk_cmd = extra_env.push_ready(Ok(()));
        let chunk_id = chunk_session
            .exec_shell(ShellCommandRequest {
                command: "large output".into(),
                cwd: None,
                include_in_context: false,
                timeout_ms: None,
            })
            .await
            .unwrap();
        let _ = collect_until_process_status(&mut chunk_stream, &chunk_id, ProcessStatus::Running)
            .await;
        let big_payload = "🦀".repeat(10_000);
        chunk_cmd.send_bytes(OutputStreamKind::Stdout, big_payload.as_bytes().to_vec());
        chunk_cmd.close_output();
        chunk_cmd.finish(Ok(ExecExitStatus {
            code: Some(0),
            interrupted: false,
            timed_out: false,
        }));
        let (chunk_events, chunk_exec) =
            collect_until_shell_finished(&mut chunk_stream, &chunk_id).await;
        let output_chunks: Vec<&str> = chunk_events
            .iter()
            .filter_map(|e| match &e.event {
                EngineEvent::ShellOutput {
                    execution_id,
                    output,
                } if *execution_id == chunk_id => Some(output.as_str()),
                _ => None,
            })
            .collect();
        assert!(output_chunks.len() >= 3);
        assert!(output_chunks.iter().all(|c| c.len() <= 16_384));
        assert_eq!(output_chunks.concat(), big_payload);
        assert!(chunk_exec.output_preview.len() <= 16_384);
        assert!(
            chunk_exec
                .output_preview
                .starts_with("...[output truncated]\n")
        );
        extra_engine
            .close_session(chunk_session.id())
            .await
            .unwrap();

        let natural_after_fail_session = extra_engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig::default(),
            })
            .await
            .unwrap();
        let mut natural_after_fail_stream =
            natural_after_fail_session.subscribe(None).await.unwrap();
        let mut natural_after_fail_cmd = extra_env.push_ready(Err(EngineError::new(
            ErrorCode::Internal,
            "first kill failed",
        )));
        let natural_after_fail_id = natural_after_fail_session
            .exec_shell(ShellCommandRequest {
                command: "exits naturally after failed kill".into(),
                cwd: None,
                include_in_context: false,
                timeout_ms: None,
            })
            .await
            .unwrap();
        let _ = collect_until_process_status(
            &mut natural_after_fail_stream,
            &natural_after_fail_id,
            ProcessStatus::Running,
        )
        .await;
        natural_after_fail_cmd.wait_entered().await;
        let first_stop_err = natural_after_fail_session
            .stop_process(&natural_after_fail_id)
            .await
            .unwrap_err();
        assert_eq!(first_stop_err.code, ErrorCode::Internal);
        assert_eq!(natural_after_fail_cmd.kill_count(), 1);
        assert_eq!(
            natural_after_fail_session
                .list_processes()
                .await
                .unwrap()
                .len(),
            1
        );
        natural_after_fail_cmd.close_output();
        natural_after_fail_cmd.finish(Ok(ExecExitStatus {
            code: Some(0),
            interrupted: false,
            timed_out: false,
        }));
        let (natural_events, natural_exec) =
            collect_until_shell_finished(&mut natural_after_fail_stream, &natural_after_fail_id)
                .await;
        assert!(natural_events.iter().any(|e| {
            matches!(
                &e.event,
                EngineEvent::ProcessUpdated { snapshot }
                    if snapshot.execution_id == natural_after_fail_id
                        && snapshot.status == ProcessStatus::Succeeded
            )
        }));
        assert_eq!(natural_exec.status, ToolStatus::Succeeded);
        assert_eq!(natural_exec.exit_code, Some(0));
        assert!(
            natural_after_fail_session
                .list_processes()
                .await
                .unwrap()
                .is_empty()
        );
        extra_engine
            .close_session(natural_after_fail_session.id())
            .await
            .unwrap();

        let wait_fail_session = extra_engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig::default(),
            })
            .await
            .unwrap();
        let mut wait_fail_stream = wait_fail_session.subscribe(None).await.unwrap();
        let mut wait_fail_cmd = extra_env.push_ready(Ok(()));
        let wait_fail_id = wait_fail_session
            .exec_shell(ShellCommandRequest {
                command: "wait fails then stop kills".into(),
                cwd: None,
                include_in_context: false,
                timeout_ms: None,
            })
            .await
            .unwrap();
        let _ = collect_until_process_status(
            &mut wait_fail_stream,
            &wait_fail_id,
            ProcessStatus::Running,
        )
        .await;
        wait_fail_cmd.finish(Err(EngineError::new(
            ErrorCode::Internal,
            "wait failed unexpectedly",
        )));
        wait_fail_cmd.wait_returned().await;
        let mut saw_unknown = false;
        let mut saw_warning = false;
        while !(saw_unknown && saw_warning) {
            let envelope = next_event(&mut wait_fail_stream)
                .await
                .expect("expected ProcessUpdated(Unknown) and Warning after wait failure");
            match envelope.event {
                EngineEvent::ProcessUpdated { snapshot }
                    if snapshot.execution_id == wait_fail_id
                        && snapshot.status == ProcessStatus::Unknown =>
                {
                    saw_unknown = true;
                }
                EngineEvent::Warning { error } if error.code == ErrorCode::Internal => {
                    saw_warning = true;
                }
                _ => {}
            }
        }
        let supervised_after_wait_err = wait_fail_session.list_processes().await.unwrap();
        assert_eq!(supervised_after_wait_err.len(), 1);
        assert_eq!(supervised_after_wait_err[0].execution_id, wait_fail_id);
        assert_eq!(supervised_after_wait_err[0].status, ProcessStatus::Unknown);
        assert_eq!(wait_fail_cmd.kill_count(), 0);
        wait_fail_cmd.close_output();
        wait_fail_session.stop_process(&wait_fail_id).await.unwrap();
        assert_eq!(wait_fail_cmd.kill_count(), 1);
        assert!(wait_fail_session.list_processes().await.unwrap().is_empty());
        let (wait_fail_stop_events, wait_fail_stop_exec) =
            collect_until_shell_finished(&mut wait_fail_stream, &wait_fail_id).await;
        assert!(wait_fail_stop_events.iter().any(|e| {
            matches!(
                &e.event,
                EngineEvent::ProcessUpdated { snapshot }
                    if snapshot.execution_id == wait_fail_id
                        && snapshot.status == ProcessStatus::Stopped
            )
        }));
        assert_eq!(wait_fail_stop_exec.status, ToolStatus::Interrupted);

        let mut wait_fail_close_cmd = extra_env.push_ready(Err(EngineError::new(
            ErrorCode::Internal,
            "kill failed on close after wait error",
        )));
        let wait_fail_close_id = wait_fail_session
            .exec_shell(ShellCommandRequest {
                command: "wait fails then close kills".into(),
                cwd: None,
                include_in_context: false,
                timeout_ms: None,
            })
            .await
            .unwrap();
        let _ = collect_until_process_status(
            &mut wait_fail_stream,
            &wait_fail_close_id,
            ProcessStatus::Running,
        )
        .await;
        wait_fail_close_cmd.finish(Err(EngineError::new(
            ErrorCode::Internal,
            "wait failed before close",
        )));
        wait_fail_close_cmd.wait_returned().await;
        let _ = collect_until_process_status(
            &mut wait_fail_stream,
            &wait_fail_close_id,
            ProcessStatus::Unknown,
        )
        .await;
        assert_eq!(wait_fail_session.list_processes().await.unwrap().len(), 1);
        let wait_fail_close_err = extra_engine
            .close_session(wait_fail_session.id())
            .await
            .unwrap_err();
        assert_eq!(wait_fail_close_err.code, ErrorCode::Internal);
        assert_eq!(wait_fail_close_cmd.kill_count(), 1);

        let reject_kill_session = extra_engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig::default(),
            })
            .await
            .unwrap();
        let (reject_entered_rx, reject_release_tx, reject_ctrl) = extra_env.push_gated(Err(
            EngineError::new(ErrorCode::Internal, "cleanup kill boom"),
        ));
        let reject_session_clone = Arc::clone(&reject_kill_session);
        let reject_task = tokio::spawn(async move {
            reject_session_clone
                .exec_shell(ShellCommandRequest {
                    command: "rejected spawn with failing cleanup kill".into(),
                    cwd: None,
                    include_in_context: false,
                    timeout_ms: None,
                })
                .await
        });
        let _reject_cancel = tokio::time::timeout(Duration::from_secs(5), reject_entered_rx)
            .await
            .expect("timed out waiting for gated rejected spawn")
            .unwrap();
        extra_engine
            .close_session(reject_kill_session.id())
            .await
            .unwrap();
        let _ = reject_release_tx.send(());
        let reject_err = wait_join("rejected spawn cleanup kill", reject_task)
            .await
            .unwrap_err();
        assert_eq!(reject_err.code, ErrorCode::InvalidState);
        assert_eq!(reject_ctrl.kill_count(), 1);
        assert!(
            reject_err
                .details
                .get("cleanup_kill_error")
                .and_then(|value| value.as_str())
                .is_some_and(|message| message.contains("cleanup kill boom"))
        );

        let close_fail_session = extra_engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig::default(),
            })
            .await
            .unwrap();
        let mut close_fail_stream = close_fail_session.subscribe(None).await.unwrap();
        let close_fail_cmd = extra_env.push_ready(Err(EngineError::new(
            ErrorCode::Internal,
            "kill failed on close",
        )));
        let close_fail_id = close_fail_session
            .exec_shell(ShellCommandRequest {
                command: "unkillable".into(),
                cwd: None,
                include_in_context: false,
                timeout_ms: None,
            })
            .await
            .unwrap();
        let _ = collect_until_process_status(
            &mut close_fail_stream,
            &close_fail_id,
            ProcessStatus::Running,
        )
        .await;
        let close_err = extra_engine
            .close_session(close_fail_session.id())
            .await
            .unwrap_err();
        assert_eq!(close_err.code, ErrorCode::Internal);
        assert_eq!(close_fail_cmd.kill_count(), 1);

        let (closing_entered_tx, closing_entered_rx) = oneshot::channel();
        let (closing_release_tx, closing_release_rx) = oneshot::channel();
        let closing_env = Arc::new(FakeExecutionEnvironment::new());
        let closing_engine = Arc::new(
            EngineBuilder::new(Arc::new(GatedConfigAppendStore {
                inner: Arc::new(InMemorySessionStore::default()),
                entered: Arc::new(Mutex::new(Some(closing_entered_tx))),
                release: Arc::new(Mutex::new(Some(closing_release_rx))),
            }))
            .with_clock(Arc::new(StepClock::new(9_000)))
            .with_execution_environment(Arc::clone(&closing_env) as _)
            .build()
            .unwrap(),
        );
        let closing_session = closing_engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig::default(),
            })
            .await
            .unwrap();
        let mut closing_stream = closing_session.subscribe(None).await.unwrap();
        let phase1_fail_cmd = closing_env.push_ready(Err(EngineError::new(
            ErrorCode::Internal,
            "close kill failed after writer release",
        )
        .with_detail("source", "writer-released-close-kill")));
        let phase1_fail_id = closing_session
            .exec_shell(ShellCommandRequest {
                command: "unkillable during close phase 1".into(),
                cwd: None,
                include_in_context: false,
                timeout_ms: None,
            })
            .await
            .unwrap();
        let _ = collect_until_process_status(
            &mut closing_stream,
            &phase1_fail_id,
            ProcessStatus::Running,
        )
        .await;
        let closing_specs_before = closing_env.recorded_specs().len();
        let closing_cfg_session = Arc::clone(&closing_session);
        let closing_cfg_task = tokio::spawn(async move {
            closing_cfg_session
                .configure(SessionConfig {
                    system_prompt: Some("hold writer".into()),
                    ..Default::default()
                })
                .await
        });
        wait_signal("configure holding writer before close", closing_entered_rx).await;
        let mut close_fut = std::pin::pin!(closing_engine.close_session(closing_session.id()));
        let noop_waker = std::task::Waker::noop();
        let mut noop_cx = std::task::Context::from_waker(noop_waker);
        assert!(close_fut.as_mut().poll(&mut noop_cx).is_pending());
        assert_eq!(phase1_fail_cmd.kill_count(), 0);
        assert!(!phase1_fail_cmd.is_cancel_triggered());
        let rejected_during_close = closing_session
            .exec_shell(ShellCommandRequest {
                command: "launch during closing".into(),
                cwd: None,
                include_in_context: false,
                timeout_ms: None,
            })
            .await
            .unwrap_err();
        assert_eq!(rejected_during_close.code, ErrorCode::InvalidState);
        assert_eq!(closing_env.recorded_specs().len(), closing_specs_before);
        let _ = closing_release_tx.send(());
        let _ = wait_join("configure releasing writer", closing_cfg_task).await;
        let phase1_close_err = tokio::time::timeout(Duration::from_secs(5), close_fut)
            .await
            .expect("timed out waiting for close_session after writer release")
            .unwrap_err();
        assert_eq!(phase1_close_err.code, ErrorCode::Internal);
        assert_eq!(
            phase1_close_err.details.get("source"),
            Some(&json!("writer-released-close-kill"))
        );
        assert_eq!(phase1_fail_cmd.kill_count(), 1);
    });
}

#[test]
fn late_stop_during_post_exit_drain_and_retryable_wait_backoff_are_deterministic() {
    block_on_paused(async {
        let env = Arc::new(FakeExecutionEnvironment::new());
        let engine = EngineBuilder::new(Arc::new(InMemorySessionStore::default()))
            .with_clock(Arc::new(StepClock::new(10_000)))
            .with_execution_environment(Arc::clone(&env) as _)
            .build()
            .unwrap();

        let late_stop_session = engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig::default(),
            })
            .await
            .unwrap();
        let mut late_stop_stream = late_stop_session.subscribe(None).await.unwrap();
        let mut late_stop_cmd = env.push_ready(Ok(()));
        let late_stop_id = late_stop_session
            .exec_shell(ShellCommandRequest {
                command: "exits before late stop during drain".into(),
                cwd: None,
                include_in_context: false,
                timeout_ms: None,
            })
            .await
            .unwrap();
        let _ = collect_until_process_status(
            &mut late_stop_stream,
            &late_stop_id,
            ProcessStatus::Running,
        )
        .await;
        late_stop_cmd.wait_entered().await;
        late_stop_cmd.finish(Ok(ExecExitStatus {
            code: Some(0),
            interrupted: false,
            timed_out: false,
        }));
        late_stop_cmd.wait_returned().await;
        late_stop_cmd.send_bytes(OutputStreamKind::Stdout, b"draining");
        loop {
            let envelope = next_event(&mut late_stop_stream)
                .await
                .expect("expected ShellOutput during post-exit drain");
            if matches!(
                envelope.event,
                EngineEvent::ShellOutput {
                    ref execution_id,
                    ref output,
                } if *execution_id == late_stop_id && output == "draining"
            ) {
                break;
            }
        }
        let mut late_stop_fut = std::pin::pin!(late_stop_session.stop_process(&late_stop_id));
        let noop_waker = std::task::Waker::noop();
        let mut noop_cx = std::task::Context::from_waker(noop_waker);
        assert!(late_stop_fut.as_mut().poll(&mut noop_cx).is_pending());
        late_stop_cmd.close_output();
        tokio::time::timeout(Duration::from_secs(5), late_stop_fut)
            .await
            .expect("timed out waiting for late stop during post-exit drain")
            .unwrap();
        assert_eq!(late_stop_cmd.kill_count(), 0);
        engine.close_session(late_stop_session.id()).await.unwrap();

        let retry_session = engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig::default(),
            })
            .await
            .unwrap();
        let mut retry_stream = retry_session.subscribe(None).await.unwrap();
        let mut retry_cmd = env.push_ready(Ok(()));
        let retry_id = retry_session
            .exec_shell(ShellCommandRequest {
                command: "transient wait failure recovers".into(),
                cwd: None,
                include_in_context: false,
                timeout_ms: None,
            })
            .await
            .unwrap();
        let _ = collect_until_process_status(&mut retry_stream, &retry_id, ProcessStatus::Running)
            .await;
        retry_cmd.wait_entered().await;
        retry_cmd.finish(Err(EngineError::new(
            ErrorCode::Internal,
            "transient wait error",
        )
        .retryable(true)));
        retry_cmd.wait_returned().await;
        let mut saw_unknown = false;
        let mut saw_warning = false;
        while !(saw_unknown && saw_warning) {
            let envelope = next_event(&mut retry_stream)
                .await
                .expect("expected Unknown status and warning on retryable wait error");
            match envelope.event {
                EngineEvent::ProcessUpdated { snapshot }
                    if snapshot.execution_id == retry_id
                        && snapshot.status == ProcessStatus::Unknown =>
                {
                    saw_unknown = true;
                }
                EngineEvent::Warning { error } if error.code == ErrorCode::Internal => {
                    saw_warning = true;
                }
                _ => {}
            }
        }
        let listed_unknown = retry_session.list_processes().await.unwrap();
        assert_eq!(listed_unknown.len(), 1);
        assert_eq!(listed_unknown[0].status, ProcessStatus::Unknown);

        tokio::time::advance(Duration::from_millis(99)).await;
        tokio::task::yield_now().await;
        assert!(!retry_cmd.try_wait_entered());

        tokio::time::advance(Duration::from_millis(1)).await;
        retry_cmd.wait_entered().await;
        retry_cmd.close_output();
        retry_cmd.finish(Ok(ExecExitStatus {
            code: Some(0),
            interrupted: false,
            timed_out: false,
        }));
        let (retry_events, retry_exec) =
            collect_until_shell_finished(&mut retry_stream, &retry_id).await;
        assert!(retry_events.iter().any(|e| {
            matches!(
                &e.event,
                EngineEvent::ProcessUpdated { snapshot }
                    if snapshot.execution_id == retry_id
                        && snapshot.status == ProcessStatus::Succeeded
            )
        }));
        assert_eq!(retry_exec.status, ToolStatus::Succeeded);
        assert_eq!(retry_exec.exit_code, Some(0));
        assert_eq!(retry_cmd.kill_count(), 0);
        assert!(retry_session.list_processes().await.unwrap().is_empty());
        engine.close_session(retry_session.id()).await.unwrap();
    });
}

#[test]
fn dropped_close_during_flush_or_process_shutdown_completes_and_reports_errors_on_retry() {
    block_on(async {
        struct GatedFlushWriter {
            inner: Box<dyn SessionWriter>,
            entered: Arc<Mutex<Option<oneshot::Sender<()>>>>,
            release: Arc<Mutex<Option<oneshot::Receiver<()>>>>,
            flushed: Arc<std::sync::atomic::AtomicBool>,
        }

        #[async_trait]
        impl SessionWriter for GatedFlushWriter {
            fn header(&self) -> &SessionHeader {
                self.inner.header()
            }

            fn metadata(&self) -> &SessionMetadata {
                self.inner.metadata()
            }

            fn records(&self) -> &[Record] {
                self.inner.records()
            }

            async fn append(&mut self, record: Record) -> Result<()> {
                self.inner.append(record).await
            }

            async fn replace(
                &mut self,
                records: Vec<Record>,
                metadata: SessionMetadata,
            ) -> Result<ReplacementResult> {
                self.inner.replace(records, metadata).await
            }

            async fn update_metadata(&mut self, metadata: SessionMetadata) -> Result<()> {
                self.inner.update_metadata(metadata).await
            }

            async fn flush(&mut self) -> Result<()> {
                let entered = self.entered.lock().unwrap().take();
                if let Some(tx) = entered {
                    let _ = tx.send(());
                }
                let release = self.release.lock().unwrap().take();
                if let Some(rx) = release {
                    let _ = rx.await;
                }
                let res = self.inner.flush().await;
                self.flushed.store(true, Ordering::SeqCst);
                res
            }
        }

        struct GatedFlushStore {
            inner: Arc<InMemorySessionStore>,
            entered: Arc<Mutex<Option<oneshot::Sender<()>>>>,
            release: Arc<Mutex<Option<oneshot::Receiver<()>>>>,
            flushed: Arc<std::sync::atomic::AtomicBool>,
        }

        #[async_trait]
        impl SessionStore for GatedFlushStore {
            async fn create(&self, header: SessionHeader) -> Result<Box<dyn SessionWriter>> {
                Ok(Box::new(GatedFlushWriter {
                    inner: self.inner.create(header).await?,
                    entered: Arc::clone(&self.entered),
                    release: Arc::clone(&self.release),
                    flushed: Arc::clone(&self.flushed),
                }))
            }

            async fn open(&self, session_id: SessionId) -> Result<Box<dyn SessionWriter>> {
                self.inner.open(session_id).await
            }

            async fn list(&self, filter: SessionFilter) -> Result<Vec<SessionSummary>> {
                self.inner.list(filter).await
            }

            async fn delete(&self, session_id: SessionId) -> Result<bool> {
                self.inner.delete(session_id).await
            }
        }

        let (flush_entered_tx, flush_entered_rx) = oneshot::channel();
        let (flush_release_tx, flush_release_rx) = oneshot::channel();
        let flushed = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let flush_env = Arc::new(FakeExecutionEnvironment::new());
        let flush_engine = EngineBuilder::new(Arc::new(GatedFlushStore {
            inner: Arc::new(InMemorySessionStore::default()),
            entered: Arc::new(Mutex::new(Some(flush_entered_tx))),
            release: Arc::new(Mutex::new(Some(flush_release_rx))),
            flushed: Arc::clone(&flushed),
        }))
        .with_clock(Arc::new(StepClock::new(11_000)))
        .with_execution_environment(Arc::clone(&flush_env) as _)
        .build()
        .unwrap();

        let flush_session = flush_engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig::default(),
            })
            .await
            .unwrap();
        let mut flush_stream = flush_session.subscribe(None).await.unwrap();
        let flush_cmd = flush_env.push_ready(Err(EngineError::new(
            ErrorCode::Internal,
            "kill failed after dropped flush",
        )
        .with_detail("source", "dropped-flush-kill")));
        let flush_proc_id = flush_session
            .exec_shell(ShellCommandRequest {
                command: "unkillable during dropped flush".into(),
                cwd: None,
                include_in_context: false,
                timeout_ms: None,
            })
            .await
            .unwrap();
        let _ =
            collect_until_process_status(&mut flush_stream, &flush_proc_id, ProcessStatus::Running)
                .await;

        {
            let mut close_fut_1 = std::pin::pin!(flush_engine.close_session(flush_session.id()));
            let mut flush_entered_rx = flush_entered_rx;
            tokio::time::timeout(
                Duration::from_secs(5),
                std::future::poll_fn(|cx| {
                    if let std::task::Poll::Ready(res) = Pin::new(&mut flush_entered_rx).poll(cx) {
                        return std::task::Poll::Ready(Ok(res));
                    }
                    if let std::task::Poll::Ready(close_res) = close_fut_1.as_mut().poll(cx) {
                        return std::task::Poll::Ready(Err(close_res));
                    }
                    std::task::Poll::Pending
                }),
            )
            .await
            .expect("timed out waiting for flush entry")
            .expect("close_session resolved before flush entered")
            .unwrap();
        }

        assert_eq!(
            flush_engine
                .get_session(flush_session.id())
                .await
                .err()
                .unwrap()
                .code,
            ErrorCode::NotFound
        );
        let mut close_fut_2 = std::pin::pin!(flush_engine.close_session(flush_session.id()));
        let noop_waker = std::task::Waker::noop();
        let mut noop_cx = std::task::Context::from_waker(noop_waker);
        assert!(close_fut_2.as_mut().poll(&mut noop_cx).is_pending());
        assert!(!flushed.load(Ordering::SeqCst));

        let _ = flush_release_tx.send(());
        let retry_err = tokio::time::timeout(Duration::from_secs(5), close_fut_2)
            .await
            .expect("timed out waiting for retried close after flush drop")
            .unwrap_err();
        assert_eq!(retry_err.code, ErrorCode::Internal);
        assert_eq!(
            retry_err.details.get("source"),
            Some(&json!("dropped-flush-kill"))
        );
        assert!(flushed.load(Ordering::SeqCst));
        assert_eq!(flush_cmd.kill_count(), 1);

        let proc_env = Arc::new(FakeExecutionEnvironment::new());
        let proc_engine = EngineBuilder::new(Arc::new(InMemorySessionStore::default()))
            .with_clock(Arc::new(StepClock::new(12_000)))
            .with_execution_environment(Arc::clone(&proc_env) as _)
            .build()
            .unwrap();
        let proc_session = proc_engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig::default(),
            })
            .await
            .unwrap();
        let mut proc_stream = proc_session.subscribe(None).await.unwrap();
        let (mut proc_cmd, kill_release_tx) = proc_env.push_ready_gated_kill(Err(
            EngineError::new(ErrorCode::Internal, "kill failed after dropped close")
                .with_detail("source", "dropped-await-kill"),
        ));
        let proc_id = proc_session
            .exec_shell(ShellCommandRequest {
                command: "slow kill during dropped close".into(),
                cwd: None,
                include_in_context: false,
                timeout_ms: None,
            })
            .await
            .unwrap();
        let _ =
            collect_until_process_status(&mut proc_stream, &proc_id, ProcessStatus::Running).await;

        {
            let mut close_fut_1 = std::pin::pin!(proc_engine.close_session(proc_session.id()));
            let mut kill_called = std::pin::pin!(proc_cmd.wait_kill_called());
            tokio::time::timeout(
                Duration::from_secs(5),
                std::future::poll_fn(|cx| {
                    if kill_called.as_mut().poll(cx).is_ready() {
                        return std::task::Poll::Ready(Ok(()));
                    }
                    if let std::task::Poll::Ready(close_res) = close_fut_1.as_mut().poll(cx) {
                        return std::task::Poll::Ready(Err(close_res));
                    }
                    std::task::Poll::Pending
                }),
            )
            .await
            .expect("timed out waiting for process kill during close")
            .expect("close_session resolved before process kill completed");
        }

        let mut close_fut_2 = std::pin::pin!(proc_engine.close_session(proc_session.id()));
        let noop_waker = std::task::Waker::noop();
        let mut noop_cx = std::task::Context::from_waker(noop_waker);
        assert!(close_fut_2.as_mut().poll(&mut noop_cx).is_pending());

        let _ = kill_release_tx.send(());
        let retry_proc_err = tokio::time::timeout(Duration::from_secs(5), close_fut_2)
            .await
            .expect("timed out waiting for retried close after process kill release")
            .unwrap_err();
        assert_eq!(retry_proc_err.code, ErrorCode::Internal);
        assert_eq!(
            retry_proc_err.details.get("source"),
            Some(&json!("dropped-await-kill"))
        );
        assert_eq!(proc_cmd.kill_count(), 1);

        let (done_flush_entered_tx, done_flush_entered_rx) = oneshot::channel();
        let (done_flush_release_tx, done_flush_release_rx) = oneshot::channel();
        let done_flushed = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let done_env = Arc::new(FakeExecutionEnvironment::new());
        let done_engine = EngineBuilder::new(Arc::new(GatedFlushStore {
            inner: Arc::new(InMemorySessionStore::default()),
            entered: Arc::new(Mutex::new(Some(done_flush_entered_tx))),
            release: Arc::new(Mutex::new(Some(done_flush_release_rx))),
            flushed: Arc::clone(&done_flushed),
        }))
        .with_clock(Arc::new(StepClock::new(13_000)))
        .with_execution_environment(Arc::clone(&done_env) as _)
        .build()
        .unwrap();

        let done_session = done_engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig::default(),
            })
            .await
            .unwrap();
        let done_session_id = done_session.id();
        let mut done_stream = done_session.subscribe(None).await.unwrap();
        let done_cmd = done_env.push_ready(Err(EngineError::new(
            ErrorCode::Internal,
            "kill failed after finalizer completed",
        )
        .with_detail("source", "completed-after-drop-kill")));
        let done_proc_id = done_session
            .exec_shell(ShellCommandRequest {
                command: "unkillable completed after drop".into(),
                cwd: None,
                include_in_context: false,
                timeout_ms: None,
            })
            .await
            .unwrap();
        let _ =
            collect_until_process_status(&mut done_stream, &done_proc_id, ProcessStatus::Running)
                .await;
        drop(done_stream);

        {
            let mut close_fut = std::pin::pin!(done_engine.close_session(done_session_id));
            let mut entered_rx = done_flush_entered_rx;
            tokio::time::timeout(
                Duration::from_secs(5),
                std::future::poll_fn(|cx| {
                    if let std::task::Poll::Ready(res) = Pin::new(&mut entered_rx).poll(cx) {
                        return std::task::Poll::Ready(Ok(res));
                    }
                    if let std::task::Poll::Ready(close_res) = close_fut.as_mut().poll(cx) {
                        return std::task::Poll::Ready(Err(close_res));
                    }
                    std::task::Poll::Pending
                }),
            )
            .await
            .expect("timed out waiting for flush entry before drop")
            .expect("close_session resolved before flush entered")
            .unwrap();
        }

        let _ = done_flush_release_tx.send(());
        tokio::time::timeout(Duration::from_secs(5), async {
            while Arc::strong_count(&done_session) > 1 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("timed out waiting for finalizer to remove runtime");
        assert!(done_flushed.load(Ordering::SeqCst));
        assert_eq!(done_cmd.kill_count(), 1);

        let post_removal_err = done_engine
            .close_session(done_session_id)
            .await
            .unwrap_err();
        assert_eq!(post_removal_err.code, ErrorCode::Internal);
        assert_eq!(
            post_removal_err.details.get("source"),
            Some(&json!("completed-after-drop-kill"))
        );
        assert_eq!(
            done_engine
                .close_session(done_session_id)
                .await
                .unwrap_err()
                .code,
            ErrorCode::NotFound
        );

        let reopened = done_engine.resume_session(done_session_id).await.unwrap();
        assert_eq!(reopened.id(), done_session_id);
        done_engine.close_session(done_session_id).await.unwrap();

        let (writer_entered_tx, writer_entered_rx) = oneshot::channel();
        let (writer_release_tx, writer_release_rx) = oneshot::channel();
        struct GatedAppendWriter {
            inner: Box<dyn SessionWriter>,
            entered: Arc<Mutex<Option<oneshot::Sender<()>>>>,
            release: Arc<Mutex<Option<oneshot::Receiver<()>>>>,
        }
        #[async_trait]
        impl SessionWriter for GatedAppendWriter {
            fn header(&self) -> &SessionHeader {
                self.inner.header()
            }
            fn metadata(&self) -> &SessionMetadata {
                self.inner.metadata()
            }
            fn records(&self) -> &[Record] {
                self.inner.records()
            }
            async fn append(&mut self, record: Record) -> Result<()> {
                if matches!(record, Record::Config(_)) {
                    let entered = self.entered.lock().unwrap().take();
                    if let Some(tx) = entered {
                        let _ = tx.send(());
                    }
                    let release = self.release.lock().unwrap().take();
                    if let Some(rx) = release {
                        let _ = rx.await;
                    }
                }
                self.inner.append(record).await
            }
            async fn replace(
                &mut self,
                records: Vec<Record>,
                metadata: SessionMetadata,
            ) -> Result<ReplacementResult> {
                self.inner.replace(records, metadata).await
            }
            async fn update_metadata(&mut self, metadata: SessionMetadata) -> Result<()> {
                self.inner.update_metadata(metadata).await
            }
            async fn flush(&mut self) -> Result<()> {
                self.inner.flush().await
            }
        }
        struct GatedAppendStore {
            inner: Arc<InMemorySessionStore>,
            entered: Arc<Mutex<Option<oneshot::Sender<()>>>>,
            release: Arc<Mutex<Option<oneshot::Receiver<()>>>>,
        }
        #[async_trait]
        impl SessionStore for GatedAppendStore {
            async fn create(&self, header: SessionHeader) -> Result<Box<dyn SessionWriter>> {
                Ok(Box::new(GatedAppendWriter {
                    inner: self.inner.create(header).await?,
                    entered: Arc::clone(&self.entered),
                    release: Arc::clone(&self.release),
                }))
            }
            async fn open(&self, session_id: SessionId) -> Result<Box<dyn SessionWriter>> {
                self.inner.open(session_id).await
            }
            async fn list(&self, filter: SessionFilter) -> Result<Vec<SessionSummary>> {
                self.inner.list(filter).await
            }
            async fn delete(&self, session_id: SessionId) -> Result<bool> {
                self.inner.delete(session_id).await
            }
        }

        let phase1_env = Arc::new(FakeExecutionEnvironment::new());
        let phase1_engine = EngineBuilder::new(Arc::new(GatedAppendStore {
            inner: Arc::new(InMemorySessionStore::default()),
            entered: Arc::new(Mutex::new(Some(writer_entered_tx))),
            release: Arc::new(Mutex::new(Some(writer_release_rx))),
        }))
        .with_clock(Arc::new(StepClock::new(14_000)))
        .with_execution_environment(Arc::clone(&phase1_env) as _)
        .build()
        .unwrap();
        let phase1_session = phase1_engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig::default(),
            })
            .await
            .unwrap();
        let mut phase1_stream = phase1_session.subscribe(None).await.unwrap();
        let mut surviving_natural_cmd = phase1_env.push_ready(Ok(()));
        let surviving_natural_id = phase1_session
            .exec_shell(ShellCommandRequest {
                command: "survives dropped phase 1 close and finishes".into(),
                cwd: None,
                include_in_context: true,
                timeout_ms: None,
            })
            .await
            .unwrap();
        let _ = collect_until_process_status(
            &mut phase1_stream,
            &surviving_natural_id,
            ProcessStatus::Running,
        )
        .await;
        let mut surviving_stop_cmd = phase1_env.push_ready(Ok(()));
        let surviving_stop_id = phase1_session
            .exec_shell(ShellCommandRequest {
                command: "survives dropped phase 1 close and can be stopped".into(),
                cwd: None,
                include_in_context: true,
                timeout_ms: None,
            })
            .await
            .unwrap();
        let _ = collect_until_process_status(
            &mut phase1_stream,
            &surviving_stop_id,
            ProcessStatus::Running,
        )
        .await;

        let cfg_handle = Arc::clone(&phase1_session);
        let cfg_task = tokio::spawn(async move {
            cfg_handle
                .configure(SessionConfig {
                    system_prompt: Some("hold writer for dropped close".into()),
                    ..Default::default()
                })
                .await
        });
        wait_signal("configure holding writer", writer_entered_rx).await;

        {
            let mut close_fut = std::pin::pin!(phase1_engine.close_session(phase1_session.id()));
            let noop_waker = std::task::Waker::noop();
            let mut noop_cx = std::task::Context::from_waker(noop_waker);
            assert!(close_fut.as_mut().poll(&mut noop_cx).is_pending());
            let blocked = phase1_session
                .exec_shell(ShellCommandRequest {
                    command: "blocked while close waits".into(),
                    cwd: None,
                    include_in_context: false,
                    timeout_ms: None,
                })
                .await
                .unwrap_err();
            assert_eq!(blocked.code, ErrorCode::InvalidState);
            assert_eq!(surviving_natural_cmd.kill_count(), 0);
            assert_eq!(surviving_stop_cmd.kill_count(), 0);
            assert!(!surviving_natural_cmd.is_cancel_triggered());
            assert!(!surviving_stop_cmd.is_cancel_triggered());
        }

        let _ = writer_release_tx.send(());
        wait_join("configure after dropped close", cfg_task)
            .await
            .unwrap();

        let still_running = phase1_session.list_processes().await.unwrap();
        assert_eq!(still_running.len(), 2);
        assert!(
            still_running
                .iter()
                .all(|proc| proc.status == ProcessStatus::Running)
        );
        assert_eq!(surviving_natural_cmd.kill_count(), 0);
        assert_eq!(surviving_stop_cmd.kill_count(), 0);

        surviving_natural_cmd.send_bytes(OutputStreamKind::Stdout, b"still alive\n");
        surviving_natural_cmd.close_output();
        surviving_natural_cmd.finish(Ok(ExecExitStatus {
            code: Some(0),
            interrupted: false,
            timed_out: false,
        }));
        let (nat_events, nat_exec) =
            collect_until_shell_finished(&mut phase1_stream, &surviving_natural_id).await;
        assert!(nat_events.iter().any(|e| {
            matches!(
                &e.event,
                EngineEvent::ProcessUpdated { snapshot }
                    if snapshot.execution_id == surviving_natural_id
                        && snapshot.status == ProcessStatus::Succeeded
            )
        }));
        assert_eq!(nat_exec.status, ToolStatus::Succeeded);
        assert_eq!(nat_exec.output_preview, "still alive\n");

        surviving_stop_cmd.close_output();
        phase1_session
            .stop_process(&surviving_stop_id)
            .await
            .unwrap();
        assert_eq!(surviving_stop_cmd.kill_count(), 1);
        let (stop_events, stop_exec) =
            collect_until_shell_finished(&mut phase1_stream, &surviving_stop_id).await;
        assert!(stop_events.iter().any(|e| {
            matches!(
                &e.event,
                EngineEvent::ProcessUpdated { snapshot }
                    if snapshot.execution_id == surviving_stop_id
                        && snapshot.status == ProcessStatus::Stopped
            )
        }));
        assert_eq!(stop_exec.status, ToolStatus::Interrupted);
        let snap_after_dropped_close = phase1_session.snapshot().await.unwrap();
        assert!(snap_after_dropped_close.active_processes.is_empty());
        assert!(snap_after_dropped_close.records.iter().any(|r| matches!(
            r,
            Record::Shell(s) if s.execution_id == surviving_natural_id && s.status == ToolStatus::Succeeded
        )));
        assert!(snap_after_dropped_close.records.iter().any(|r| matches!(
            r,
            Record::Shell(s) if s.execution_id == surviving_stop_id && s.status == ToolStatus::Interrupted
        )));

        let resumed_active = phase1_engine
            .resume_session(phase1_session.id())
            .await
            .unwrap();
        let mut after_drop_cmd = phase1_env.push_ready(Ok(()));
        let mut after_drop_stream = resumed_active.subscribe(None).await.unwrap();
        let after_drop_id = resumed_active
            .exec_shell(ShellCommandRequest {
                command: "works after dropped phase 1 close".into(),
                cwd: None,
                include_in_context: false,
                timeout_ms: None,
            })
            .await
            .unwrap();
        after_drop_cmd.close_output();
        after_drop_cmd.finish(Ok(ExecExitStatus {
            code: Some(0),
            interrupted: false,
            timed_out: false,
        }));
        let (_, after_drop_exec) =
            collect_until_shell_finished(&mut after_drop_stream, &after_drop_id).await;
        assert_eq!(after_drop_exec.status, ToolStatus::Succeeded);
        phase1_engine
            .close_session(phase1_session.id())
            .await
            .unwrap();

        struct GatedCloseObserver {
            entered: Mutex<Option<oneshot::Sender<()>>>,
            release: Mutex<Option<oneshot::Receiver<()>>>,
        }

        #[async_trait]
        impl SessionObserver for GatedCloseObserver {
            fn name(&self) -> &str {
                "gated-close-observer"
            }

            async fn on_event(&self, envelope: &EventEnvelope) {
                if matches!(envelope.event, EngineEvent::ProcessUpdated { .. }) {
                    let entered = self.entered.lock().unwrap().take();
                    if let Some(tx) = entered {
                        let _ = tx.send(());
                    }
                    let release = self.release.lock().unwrap().take();
                    if let Some(rx) = release {
                        let _ = rx.await;
                    }
                }
            }
        }

        let (obs_entered_tx, obs_entered_rx) = oneshot::channel();
        let (obs_release_tx, obs_release_rx) = oneshot::channel();
        let obs_env = Arc::new(FakeExecutionEnvironment::new());
        let obs_engine = EngineBuilder::new(Arc::new(InMemorySessionStore::default()))
            .with_clock(Arc::new(StepClock::new(15_000)))
            .with_execution_environment(Arc::clone(&obs_env) as _)
            .with_observer(Arc::new(GatedCloseObserver {
                entered: Mutex::new(Some(obs_entered_tx)),
                release: Mutex::new(Some(obs_release_rx)),
            }))
            .build()
            .unwrap();
        let obs_session = obs_engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig::default(),
            })
            .await
            .unwrap();
        let obs_session_id = obs_session.id();
        let obs_cmd = obs_env.push_ready(Err(EngineError::new(
            ErrorCode::Internal,
            "kill failed before observer wait drop",
        )
        .with_detail("source", "dropped-observer-wait-kill")));
        obs_session
            .exec_shell(ShellCommandRequest {
                command: "unkillable before observer wait".into(),
                cwd: None,
                include_in_context: false,
                timeout_ms: None,
            })
            .await
            .unwrap();
        wait_signal("observer entered on process update", obs_entered_rx).await;

        {
            let mut close_fut = std::pin::pin!(obs_engine.close_session(obs_session_id));
            tokio::time::timeout(Duration::from_secs(5), async {
                let noop_waker = std::task::Waker::noop();
                let mut noop_cx = std::task::Context::from_waker(noop_waker);
                while Arc::strong_count(&obs_session) > 1 {
                    assert!(close_fut.as_mut().poll(&mut noop_cx).is_pending());
                    tokio::task::yield_now().await;
                }
                assert!(close_fut.as_mut().poll(&mut noop_cx).is_pending());
            })
            .await
            .expect("timed out waiting for close to reach observer wait");
        }

        let _ = obs_release_tx.send(());
        let obs_retry_err = obs_engine.close_session(obs_session_id).await.unwrap_err();
        assert_eq!(obs_retry_err.code, ErrorCode::Internal);
        assert_eq!(
            obs_retry_err.details.get("source"),
            Some(&json!("dropped-observer-wait-kill"))
        );
        assert_eq!(obs_cmd.kill_count(), 1);
    });
}
