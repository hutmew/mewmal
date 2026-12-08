use std::collections::{HashMap, VecDeque};
use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::Duration;

use async_trait::async_trait;
use futures_core::Stream;
use mewmal_core::ports::{
    ApiAdapter, ApprovalContext, ApprovalDecision, ApprovalPolicy, AuthHeader, AuthIdentity,
    BoxOutputStream, CatalogModel, CatalogProvider, CommandHandle, CommandOutputChunk,
    CommandRunner, CommandSpec, CompactionInput, CompactionPlan, CompactionResult,
    CompactionStrategy, Credential, CredentialStore, Engine, ExecExitStatus, ExecutionEnvironment,
    FileSystem, GenerationOutcome, GenerationSink, InputPart, ModelCatalogSource, ModelQuery,
    OAuthCredentials, OAuthFlowHandle, OAuthMethod, OAuthProvider, PreparedRequest,
    PreparedToolCall, ReplacementResult, ResolvedModel, ResourceLock, SessionFilter,
    SessionObserver, SessionStore, SessionSummary, SessionWriter, Tool, ToolContext,
    ToolDefinition, ToolExecutionOutput, ToolExecutionSink, ToolProvider,
};
use mewmal_core::{
    ApiFormat, AssistantPart, AuthFlowEvent, BoxEventStream, CallId, CompactionBoundary,
    ConnectionId, ContentPart, CreateSessionRequest, EngineError, EngineEvent, ErrorCode,
    EventEnvelope, ExecutionId, InteractionKind, InteractionResponse, ModelId, ModelSelection,
    ProcessStatus, ProviderId, Record, RequestOptions, ResponseStatus, Result, SessionConfig,
    SessionHeader, SessionId, SessionMetadata, ShellCommandRequest, ToolApprovalDecision,
    ToolApprovalPreview, ToolCall, ToolStatus, TurnFinishReason, TurnId, TurnInput,
};
use mewmal_engine::{
    Clock, ConnectionProfile, DefaultEngine, EngineBuilder, EngineConfig, NoopExecutionEnvironment,
};
use serde_json::{Map, Value, json};
use tokio::sync::{Notify, mpsc, oneshot};
use tokio_util::sync::CancellationToken;

fn block_on<F: Future<Output = ()>>(future: F) {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(4)
        .enable_time()
        .build()
        .unwrap();
    rt.block_on(future);
}

async fn next_event(stream: &mut BoxEventStream) -> Option<EventEnvelope> {
    tokio::time::timeout(
        Duration::from_secs(5),
        std::future::poll_fn(|cx| stream.as_mut().poll_next(cx)),
    )
    .await
    .expect("timed out waiting for event")
}

async fn wait_signal<T>(label: &str, rx: oneshot::Receiver<T>) -> T {
    tokio::time::timeout(Duration::from_secs(5), rx)
        .await
        .unwrap_or_else(|_| panic!("timed out waiting for {label}"))
        .unwrap_or_else(|_| panic!("channel closed while waiting for {label}"))
}

async fn wait_join<T>(label: &str, handle: tokio::task::JoinHandle<T>) -> T {
    tokio::time::timeout(Duration::from_secs(5), handle)
        .await
        .unwrap_or_else(|_| panic!("timed out waiting for {label}"))
        .unwrap_or_else(|err| panic!("task {label} failed to join: {err}"))
}

async fn collect_until_turn_finished(
    stream: &mut BoxEventStream,
    target: TurnId,
) -> (Vec<EventEnvelope>, TurnFinishReason, Option<EngineError>) {
    let mut events = Vec::new();
    loop {
        let env = next_event(stream)
            .await
            .expect("stream closed before TurnFinished");
        let finished = match &env.event {
            EngineEvent::TurnFinished {
                turn_id,
                reason,
                error,
            } if *turn_id == target => Some((*reason, error.clone())),
            _ => None,
        };
        events.push(env);
        if let Some((reason, error)) = finished {
            return (events, reason, error);
        }
    }
}

async fn collect_until_process_status(
    stream: &mut BoxEventStream,
    target_id: &ExecutionId,
    expected: ProcessStatus,
) -> Vec<EventEnvelope> {
    let mut events = Vec::new();
    loop {
        let env = next_event(stream)
            .await
            .expect("stream closed before expected process status");
        let matched = matches!(
            &env.event,
            EngineEvent::ProcessUpdated { snapshot }
                if snapshot.execution_id == *target_id && snapshot.status == expected
        );
        events.push(env);
        if matched {
            return events;
        }
    }
}

async fn collect_until_shell_finished(
    stream: &mut BoxEventStream,
    target_id: &ExecutionId,
) -> (Vec<EventEnvelope>, mewmal_core::ShellExecution) {
    let mut events = Vec::new();
    loop {
        let env = next_event(stream)
            .await
            .expect("stream closed before ShellFinished");
        let finished = match &env.event {
            EngineEvent::ShellFinished { execution } if execution.execution_id == *target_id => {
                Some(execution.clone())
            }
            _ => None,
        };
        events.push(env);
        if let Some(execution) = finished {
            return (events, execution);
        }
    }
}

struct StepClock(AtomicU64);

impl StepClock {
    fn new(start: u64) -> Self {
        Self(AtomicU64::new(start))
    }

    fn current(&self) -> u64 {
        self.0.load(Ordering::SeqCst)
    }
}

impl Clock for StepClock {
    fn now_ms(&self) -> u64 {
        self.0.fetch_add(1, Ordering::SeqCst)
    }
}

#[derive(Clone)]
struct StoredSession {
    header: SessionHeader,
    metadata: SessionMetadata,
    records: Vec<Record>,
}

#[derive(Default)]
struct InMemoryStore {
    sessions: Arc<Mutex<HashMap<SessionId, StoredSession>>>,
}

impl InMemoryStore {
    fn stored_records(&self, session_id: SessionId) -> Vec<Record> {
        self.sessions
            .lock()
            .unwrap()
            .get(&session_id)
            .map(|s| s.records.clone())
            .unwrap_or_default()
    }
}

struct InMemoryWriter {
    header: SessionHeader,
    metadata: SessionMetadata,
    records: Vec<Record>,
    sessions: Arc<Mutex<HashMap<SessionId, StoredSession>>>,
}

#[async_trait]
impl SessionWriter for InMemoryWriter {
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
impl SessionStore for InMemoryStore {
    async fn create(
        &self,
        header: SessionHeader,
        initial_records: Vec<Record>,
        metadata: SessionMetadata,
    ) -> Result<Box<dyn SessionWriter>> {
        let mut records = Vec::with_capacity(1 + initial_records.len());
        records.push(Record::Session(header.clone()));
        records.extend(initial_records);
        let mut sessions = self.sessions.lock().unwrap();
        if sessions.contains_key(&header.id) {
            return Err(EngineError::new(
                ErrorCode::Conflict,
                "session already exists",
            ));
        }
        sessions.insert(
            header.id,
            StoredSession {
                header: header.clone(),
                metadata: metadata.clone(),
                records: records.clone(),
            },
        );
        Ok(Box::new(InMemoryWriter {
            header,
            metadata,
            records,
            sessions: Arc::clone(&self.sessions),
        }))
    }

    async fn open(&self, session_id: SessionId) -> Result<Box<dyn SessionWriter>> {
        let sessions = self.sessions.lock().unwrap();
        let stored = sessions
            .get(&session_id)
            .ok_or_else(|| EngineError::new(ErrorCode::NotFound, "session not found"))?
            .clone();
        Ok(Box::new(InMemoryWriter {
            header: stored.header,
            metadata: stored.metadata,
            records: stored.records,
            sessions: Arc::clone(&self.sessions),
        }))
    }

    async fn list(&self, filter: SessionFilter) -> Result<Vec<SessionSummary>> {
        let sessions = self.sessions.lock().unwrap();
        let mut out: Vec<SessionSummary> = sessions
            .values()
            .filter(|s| filter.include_children || s.header.parent_session_id.is_none())
            .map(|s| SessionSummary {
                id: s.header.id,
                cwd: s.header.cwd.clone(),
                parent_session_id: s.header.parent_session_id,
                title: s.metadata.title.clone(),
                selection: None,
                message_count: s.metadata.message_count,
                created_at_ms: s.header.created_at_ms,
                updated_at_ms: s.metadata.updated_at_ms,
                skipped_lines: 0,
            })
            .collect();
        out.sort_by_key(|s| s.created_at_ms);
        Ok(out)
    }

    async fn delete(&self, session_id: SessionId) -> Result<bool> {
        Ok(self.sessions.lock().unwrap().remove(&session_id).is_some())
    }
}

type AsyncGenFn = Box<
    dyn FnOnce(
            PreparedRequest,
            CancellationToken,
        ) -> Pin<Box<dyn Future<Output = Result<GenerationOutcome>> + Send>>
        + Send,
>;

struct ScriptedAdapter {
    steps: Mutex<VecDeque<AsyncGenFn>>,
    requests: Mutex<Vec<PreparedRequest>>,
}

impl ScriptedAdapter {
    fn new() -> Self {
        Self {
            steps: Mutex::new(VecDeque::new()),
            requests: Mutex::new(Vec::new()),
        }
    }

    fn push_outcome(&self, outcome: Result<GenerationOutcome>) {
        self.push_async(move |_req, _cancel| Box::pin(async move { outcome }));
    }

    fn push_async<F>(&self, f: F)
    where
        F: FnOnce(
                PreparedRequest,
                CancellationToken,
            ) -> Pin<Box<dyn Future<Output = Result<GenerationOutcome>> + Send>>
            + Send
            + 'static,
    {
        self.steps.lock().unwrap().push_back(Box::new(f));
    }

    fn recorded_requests(&self) -> Vec<PreparedRequest> {
        self.requests.lock().unwrap().clone()
    }
}

#[async_trait]
impl ApiAdapter for ScriptedAdapter {
    fn format(&self) -> ApiFormat {
        ApiFormat::Responses
    }

    async fn generate(
        &self,
        request: &PreparedRequest,
        _sink: &dyn GenerationSink,
        cancel: CancellationToken,
    ) -> Result<GenerationOutcome> {
        self.requests.lock().unwrap().push(request.clone());
        let step = self
            .steps
            .lock()
            .unwrap()
            .pop_front()
            .expect("unexpected generate call without scripted outcome");
        step(request.clone(), cancel).await
    }
}

fn text_outcome(text: &str) -> GenerationOutcome {
    GenerationOutcome {
        parts: vec![AssistantPart::Text {
            text: text.into(),
            provider_state: None,
        }],
        status: ResponseStatus::Completed,
        reason: None,
        usage: None,
        effective_service_tier: None,
    }
}

fn tool_call(id: &str, name: &str, arguments: Value) -> ToolCall {
    ToolCall {
        id: CallId::parse(id).unwrap(),
        name: name.into(),
        arguments,
        provider_state: None,
    }
}

fn calls_outcome(calls: Vec<ToolCall>) -> GenerationOutcome {
    GenerationOutcome {
        parts: calls.into_iter().map(AssistantPart::ToolCall).collect(),
        status: ResponseStatus::Completed,
        reason: None,
        usage: None,
        effective_service_tier: None,
    }
}

fn sample_connection(id: &str, provider_id: Option<&str>) -> ConnectionProfile {
    ConnectionProfile {
        id: ConnectionId::parse(id).unwrap(),
        provider_id: provider_id.map(|p| ProviderId::parse(p).unwrap()),
        default_api_format: ApiFormat::Responses,
        auto_api_format: false,
    }
}

fn sample_selection() -> ModelSelection {
    ModelSelection {
        connection_id: ConnectionId::parse("conn-a").unwrap(),
        model_id: ModelId::parse("model-a").unwrap(),
        options: RequestOptions::default(),
    }
}

fn create_req() -> CreateSessionRequest {
    CreateSessionRequest {
        cwd: PathBuf::from("/workspace"),
        config: SessionConfig {
            selection: Some(sample_selection()),
            ..Default::default()
        },
    }
}

fn shell_req(command: &str) -> ShellCommandRequest {
    ShellCommandRequest {
        command: command.into(),
        cwd: None,
        include_in_context: true,
        timeout_ms: None,
    }
}

type ToolExecFn = Arc<
    dyn Fn(
            PreparedToolCall,
            CancellationToken,
        ) -> Pin<Box<dyn Future<Output = Result<ToolExecutionOutput>> + Send>>
        + Send
        + Sync,
>;

struct SimpleTool {
    name: String,
    read_only: bool,
    requires_approval: bool,
    locks: Vec<ResourceLock>,
    exec: ToolExecFn,
}

impl SimpleTool {
    fn new<F>(name: &str, read_only: bool, requires_approval: bool, locks: &[&str], f: F) -> Self
    where
        F: Fn(
                PreparedToolCall,
                CancellationToken,
            ) -> Pin<Box<dyn Future<Output = Result<ToolExecutionOutput>> + Send>>
            + Send
            + Sync
            + 'static,
    {
        Self {
            name: name.into(),
            read_only,
            requires_approval,
            locks: locks.iter().map(|l| ResourceLock::new(*l)).collect(),
            exec: Arc::new(f),
        }
    }
}

#[async_trait]
impl Tool for SimpleTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: self.name.clone(),
            description: format!("tool {}", self.name),
            parameters: json!({ "type": "object" }),
            strict: None,
            read_only: self.read_only,
        }
    }

    async fn prepare(&self, call: &ToolCall, _ctx: &ToolContext) -> Result<PreparedToolCall> {
        Ok(PreparedToolCall {
            call: call.clone(),
            read_only: self.read_only,
            requires_approval: self.requires_approval,
            preview: ToolApprovalPreview::default(),
            locks: self.locks.clone(),
            validated_input: call.arguments.clone(),
        })
    }

    async fn execute(
        &self,
        prepared: PreparedToolCall,
        _ctx: &ToolContext,
        _sink: &dyn ToolExecutionSink,
        cancel: CancellationToken,
    ) -> Result<ToolExecutionOutput> {
        (self.exec)(prepared, cancel).await
    }
}

struct StaticToolProvider {
    tools: HashMap<String, Arc<dyn Tool>>,
}

impl StaticToolProvider {
    fn new(tools: Vec<Arc<dyn Tool>>) -> Self {
        let map = tools
            .into_iter()
            .map(|t| (t.definition().name, t))
            .collect();
        Self { tools: map }
    }
}

#[async_trait]
impl ToolProvider for StaticToolProvider {
    fn name(&self) -> &str {
        "static"
    }

    async fn definitions(&self, _ctx: &ToolContext) -> Result<Vec<ToolDefinition>> {
        Ok(self.tools.values().map(|t| t.definition()).collect())
    }

    async fn instructions(&self, _ctx: &ToolContext) -> Result<Option<String>> {
        Ok(None)
    }

    async fn resolve(&self, name: &str, _ctx: &ToolContext) -> Result<Option<Arc<dyn Tool>>> {
        Ok(self.tools.get(name).cloned())
    }
}

struct DropSignalTool {
    name: String,
    read_only: bool,
    requires_approval: bool,
    exec: ToolExecFn,
    on_drop: Option<oneshot::Sender<()>>,
}

impl Drop for DropSignalTool {
    fn drop(&mut self) {
        if let Some(tx) = self.on_drop.take() {
            let _ = tx.send(());
        }
    }
}

#[async_trait]
impl Tool for DropSignalTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: self.name.clone(),
            description: format!("tool {}", self.name),
            parameters: json!({ "type": "object" }),
            strict: None,
            read_only: self.read_only,
        }
    }

    async fn prepare(&self, call: &ToolCall, _ctx: &ToolContext) -> Result<PreparedToolCall> {
        Ok(PreparedToolCall {
            call: call.clone(),
            read_only: self.read_only,
            requires_approval: self.requires_approval,
            preview: ToolApprovalPreview::default(),
            locks: Vec::new(),
            validated_input: call.arguments.clone(),
        })
    }

    async fn execute(
        &self,
        prepared: PreparedToolCall,
        _ctx: &ToolContext,
        _sink: &dyn ToolExecutionSink,
        cancel: CancellationToken,
    ) -> Result<ToolExecutionOutput> {
        (self.exec)(prepared, cancel).await
    }
}

struct DropSignalToolProvider {
    target_name: String,
    read_only: bool,
    requires_approval: bool,
    exec: ToolExecFn,
    on_drop: Mutex<Option<oneshot::Sender<()>>>,
    others: HashMap<String, Arc<dyn Tool>>,
}

impl DropSignalToolProvider {
    fn new<F>(
        target_name: &str,
        read_only: bool,
        requires_approval: bool,
        on_drop: oneshot::Sender<()>,
        others: Vec<Arc<dyn Tool>>,
        f: F,
    ) -> Self
    where
        F: Fn(
                PreparedToolCall,
                CancellationToken,
            ) -> Pin<Box<dyn Future<Output = Result<ToolExecutionOutput>> + Send>>
            + Send
            + Sync
            + 'static,
    {
        let others = others
            .into_iter()
            .map(|t| (t.definition().name, t))
            .collect();
        Self {
            target_name: target_name.into(),
            read_only,
            requires_approval,
            exec: Arc::new(f),
            on_drop: Mutex::new(Some(on_drop)),
            others,
        }
    }
}

#[async_trait]
impl ToolProvider for DropSignalToolProvider {
    fn name(&self) -> &str {
        "drop-signal"
    }

    async fn definitions(&self, _ctx: &ToolContext) -> Result<Vec<ToolDefinition>> {
        let mut defs: Vec<ToolDefinition> = self.others.values().map(|t| t.definition()).collect();
        defs.push(ToolDefinition {
            name: self.target_name.clone(),
            description: format!("tool {}", self.target_name),
            parameters: json!({ "type": "object" }),
            strict: None,
            read_only: self.read_only,
        });
        Ok(defs)
    }

    async fn instructions(&self, _ctx: &ToolContext) -> Result<Option<String>> {
        Ok(None)
    }

    async fn resolve(&self, name: &str, _ctx: &ToolContext) -> Result<Option<Arc<dyn Tool>>> {
        if name == self.target_name {
            return Ok(Some(Arc::new(DropSignalTool {
                name: self.target_name.clone(),
                read_only: self.read_only,
                requires_approval: self.requires_approval,
                exec: Arc::clone(&self.exec),
                on_drop: self.on_drop.lock().unwrap().take(),
            })));
        }
        Ok(self.others.get(name).cloned())
    }
}

struct StaticApprovalPolicy {
    decision: ApprovalDecision,
}

#[async_trait]
impl ApprovalPolicy for StaticApprovalPolicy {
    fn name(&self) -> &str {
        "static-policy"
    }

    async fn evaluate(
        &self,
        _ctx: &ApprovalContext,
        _cancel: CancellationToken,
    ) -> Result<ApprovalDecision> {
        Ok(self.decision.clone())
    }
}

struct ScriptedCommandHandle {
    output_rx: Option<mpsc::UnboundedReceiver<CommandOutputChunk>>,
    exit_rx: oneshot::Receiver<Result<ExecExitStatus>>,
    kill_result: Result<()>,
    killed: Arc<AtomicUsize>,
}

struct ChannelOutputStream(mpsc::UnboundedReceiver<CommandOutputChunk>);

impl Stream for ChannelOutputStream {
    type Item = CommandOutputChunk;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.0.poll_recv(cx)
    }
}

#[async_trait]
impl CommandHandle for ScriptedCommandHandle {
    fn output(&mut self) -> Option<BoxOutputStream> {
        self.output_rx
            .take()
            .map(|rx| Box::pin(ChannelOutputStream(rx)) as BoxOutputStream)
    }

    async fn wait(&mut self) -> Result<ExecExitStatus> {
        (&mut self.exit_rx).await.unwrap_or(Ok(ExecExitStatus {
            code: None,
            interrupted: true,
            timed_out: false,
        }))
    }

    async fn kill(&mut self) -> Result<()> {
        self.killed.fetch_add(1, Ordering::SeqCst);
        self.kill_result.clone()
    }
}

struct CommandController {
    output_tx: Option<mpsc::UnboundedSender<CommandOutputChunk>>,
    exit_tx: Option<oneshot::Sender<Result<ExecExitStatus>>>,
}

impl CommandController {
    fn close_output(&mut self) {
        self.output_tx = None;
    }

    fn finish_ok(&mut self) {
        if let Some(tx) = self.exit_tx.take() {
            let _ = tx.send(Ok(ExecExitStatus {
                code: Some(0),
                interrupted: false,
                timed_out: false,
            }));
        }
    }
}

struct PendingSpawnEntry {
    entered_tx: Option<oneshot::Sender<CancellationToken>>,
    release_rx: Option<oneshot::Receiver<()>>,
    handle: ScriptedCommandHandle,
}

#[derive(Default)]
struct ScriptedCommandRunner {
    queue: Mutex<VecDeque<PendingSpawnEntry>>,
}

struct ScriptedEnv {
    runner: ScriptedCommandRunner,
}

impl ScriptedEnv {
    fn new() -> Self {
        Self {
            runner: ScriptedCommandRunner::default(),
        }
    }

    fn push_ready(&self) -> CommandController {
        let (output_tx, output_rx) = mpsc::unbounded_channel();
        let (exit_tx, exit_rx) = oneshot::channel();
        self.runner
            .queue
            .lock()
            .unwrap()
            .push_back(PendingSpawnEntry {
                entered_tx: None,
                release_rx: None,
                handle: ScriptedCommandHandle {
                    output_rx: Some(output_rx),
                    exit_rx,
                    kill_result: Ok(()),
                    killed: Arc::new(AtomicUsize::new(0)),
                },
            });
        CommandController {
            output_tx: Some(output_tx),
            exit_tx: Some(exit_tx),
        }
    }

    fn push_gated(
        &self,
    ) -> (
        oneshot::Receiver<CancellationToken>,
        oneshot::Sender<()>,
        CommandController,
    ) {
        let (entered_tx, entered_rx) = oneshot::channel();
        let (release_tx, release_rx) = oneshot::channel();
        let (output_tx, output_rx) = mpsc::unbounded_channel();
        let (exit_tx, exit_rx) = oneshot::channel();
        self.runner
            .queue
            .lock()
            .unwrap()
            .push_back(PendingSpawnEntry {
                entered_tx: Some(entered_tx),
                release_rx: Some(release_rx),
                handle: ScriptedCommandHandle {
                    output_rx: Some(output_rx),
                    exit_rx,
                    kill_result: Ok(()),
                    killed: Arc::new(AtomicUsize::new(0)),
                },
            });
        (
            entered_rx,
            release_tx,
            CommandController {
                output_tx: Some(output_tx),
                exit_tx: Some(exit_tx),
            },
        )
    }
}

#[async_trait]
impl CommandRunner for ScriptedCommandRunner {
    async fn spawn(
        &self,
        _spec: CommandSpec,
        cancel: CancellationToken,
    ) -> Result<Box<dyn CommandHandle>> {
        let entry = self
            .queue
            .lock()
            .unwrap()
            .pop_front()
            .expect("scripted command runner queue empty");
        if let Some(tx) = entry.entered_tx {
            let _ = tx.send(cancel);
        }
        if let Some(rx) = entry.release_rx {
            let _ = rx.await;
        }
        Ok(Box::new(entry.handle))
    }
}

impl ExecutionEnvironment for ScriptedEnv {
    fn kind(&self) -> &str {
        "scripted"
    }

    fn fs(&self) -> &dyn FileSystem {
        NoopExecutionEnvironment.fs()
    }

    fn commands(&self) -> &dyn CommandRunner {
        &self.runner
    }
}

struct HookedWriter {
    inner: Box<dyn SessionWriter>,
    fail_append: Arc<dyn Fn(&Record) -> bool + Send + Sync>,
    panic_append: Arc<dyn Fn(&Record) -> bool + Send + Sync>,
    fail_metadata: Arc<AtomicBool>,
    gate_match: Arc<dyn Fn(&Record) -> bool + Send + Sync>,
    gate_after_inner: bool,
    entered: Arc<Mutex<Option<oneshot::Sender<()>>>>,
    release: Arc<Mutex<Option<oneshot::Receiver<()>>>>,
}

#[async_trait]
impl SessionWriter for HookedWriter {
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
        let matched_gate = (self.gate_match)(&record);
        if matched_gate && !self.gate_after_inner {
            let rx = self.release.lock().unwrap().take();
            if let Some(rx) = rx {
                if let Some(tx) = self.entered.lock().unwrap().take() {
                    let _ = tx.send(());
                }
                let _ = rx.await;
            }
        }
        if (self.panic_append)(&record) {
            panic!("injected append panic");
        }
        if (self.fail_append)(&record) {
            return Err(EngineError::new(
                ErrorCode::StorageFailure,
                "injected append failure",
            ));
        }
        self.inner.append(record).await?;
        if matched_gate && self.gate_after_inner {
            let rx = self.release.lock().unwrap().take();
            if let Some(rx) = rx {
                if let Some(tx) = self.entered.lock().unwrap().take() {
                    let _ = tx.send(());
                }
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
        if self.fail_metadata.load(Ordering::SeqCst) {
            return Err(EngineError::new(
                ErrorCode::StorageFailure,
                "injected metadata failure",
            ));
        }
        self.inner.update_metadata(metadata).await
    }

    async fn flush(&mut self) -> Result<()> {
        self.inner.flush().await
    }
}

struct HookedStore {
    inner: Arc<InMemoryStore>,
    fail_append: Arc<dyn Fn(&Record) -> bool + Send + Sync>,
    panic_append: Arc<dyn Fn(&Record) -> bool + Send + Sync>,
    fail_metadata: Arc<AtomicBool>,
    gate_match: Arc<dyn Fn(&Record) -> bool + Send + Sync>,
    gate_after_inner: bool,
    entered: Arc<Mutex<Option<oneshot::Sender<()>>>>,
    release: Arc<Mutex<Option<oneshot::Receiver<()>>>>,
}

impl HookedStore {
    fn new(inner: Arc<InMemoryStore>) -> Self {
        Self {
            inner,
            fail_append: Arc::new(|_| false),
            panic_append: Arc::new(|_| false),
            fail_metadata: Arc::new(AtomicBool::new(false)),
            gate_match: Arc::new(|_| false),
            gate_after_inner: false,
            entered: Arc::new(Mutex::new(None)),
            release: Arc::new(Mutex::new(None)),
        }
    }

    fn with_fail_append(mut self, pred: impl Fn(&Record) -> bool + Send + Sync + 'static) -> Self {
        self.fail_append = Arc::new(pred);
        self
    }

    fn with_panic_append(mut self, pred: impl Fn(&Record) -> bool + Send + Sync + 'static) -> Self {
        self.panic_append = Arc::new(pred);
        self
    }

    fn with_fail_metadata(mut self, flag: Arc<AtomicBool>) -> Self {
        self.fail_metadata = flag;
        self
    }

    fn with_gate(
        mut self,
        after_inner: bool,
        pred: impl Fn(&Record) -> bool + Send + Sync + 'static,
    ) -> (Self, oneshot::Receiver<()>, oneshot::Sender<()>) {
        let (entered_tx, entered_rx) = oneshot::channel();
        let (release_tx, release_rx) = oneshot::channel();
        self.gate_match = Arc::new(pred);
        self.gate_after_inner = after_inner;
        self.entered = Arc::new(Mutex::new(Some(entered_tx)));
        self.release = Arc::new(Mutex::new(Some(release_rx)));
        (self, entered_rx, release_tx)
    }

    fn wrap(&self, inner: Box<dyn SessionWriter>) -> Box<dyn SessionWriter> {
        Box::new(HookedWriter {
            inner,
            fail_append: Arc::clone(&self.fail_append),
            panic_append: Arc::clone(&self.panic_append),
            fail_metadata: Arc::clone(&self.fail_metadata),
            gate_match: Arc::clone(&self.gate_match),
            gate_after_inner: self.gate_after_inner,
            entered: Arc::clone(&self.entered),
            release: Arc::clone(&self.release),
        })
    }
}

#[async_trait]
impl SessionStore for HookedStore {
    async fn create(
        &self,
        header: SessionHeader,
        initial_records: Vec<Record>,
        metadata: SessionMetadata,
    ) -> Result<Box<dyn SessionWriter>> {
        Ok(self.wrap(self.inner.create(header, initial_records, metadata).await?))
    }

    async fn open(&self, session_id: SessionId) -> Result<Box<dyn SessionWriter>> {
        Ok(self.wrap(self.inner.open(session_id).await?))
    }

    async fn list(&self, filter: SessionFilter) -> Result<Vec<SessionSummary>> {
        self.inner.list(filter).await
    }

    async fn delete(&self, session_id: SessionId) -> Result<bool> {
        self.inner.delete(session_id).await
    }
}

#[test]
fn bug02_failed_tool_batch_cancels_running_sibling_token_before_releasing_lock() {
    block_on(async {
        let fail_tool = Arc::new(AtomicBool::new(true));
        let ft = Arc::clone(&fail_tool);
        let backing = Arc::new(InMemoryStore::default());
        let store = Arc::new(
            HookedStore::new(Arc::clone(&backing)).with_fail_append(move |r| {
                ft.load(Ordering::SeqCst) && matches!(r, Record::Tool(_))
            }),
        );
        let adapter = Arc::new(ScriptedAdapter::new());
        adapter.push_outcome(Ok(calls_outcome(vec![
            tool_call("c-fast", "fast", json!({})),
            tool_call("c-slow", "slow_write", json!({})),
        ])));
        adapter.push_outcome(Ok(calls_outcome(vec![tool_call(
            "c-probe",
            "probe_write",
            json!({}),
        )])));
        adapter.push_outcome(Ok(text_outcome("done")));

        let slow_started = Arc::new(Notify::new());
        let slow_token: Arc<Mutex<Option<CancellationToken>>> = Arc::new(Mutex::new(None));
        let slow_dropped = Arc::new(AtomicBool::new(false));
        let slow_cancelled_on_drop = Arc::new(AtomicBool::new(false));
        let probe_saw_cancelled: Arc<Mutex<Option<(bool, bool)>>> = Arc::new(Mutex::new(None));

        struct DropMarker {
            dropped: Arc<AtomicBool>,
            cancelled_on_drop: Arc<AtomicBool>,
            cancel: CancellationToken,
        }
        impl Drop for DropMarker {
            fn drop(&mut self) {
                self.cancelled_on_drop
                    .store(self.cancel.is_cancelled(), Ordering::SeqCst);
                self.dropped.store(true, Ordering::SeqCst);
            }
        }

        let slow = SimpleTool::new("slow_write", false, false, &["lock-a"], {
            let slow_started = Arc::clone(&slow_started);
            let slow_token = Arc::clone(&slow_token);
            let slow_dropped = Arc::clone(&slow_dropped);
            let slow_cancelled_on_drop = Arc::clone(&slow_cancelled_on_drop);
            move |_prepared, cancel| {
                let slow_started = Arc::clone(&slow_started);
                let slow_token = Arc::clone(&slow_token);
                let slow_dropped = Arc::clone(&slow_dropped);
                let slow_cancelled_on_drop = Arc::clone(&slow_cancelled_on_drop);
                Box::pin(async move {
                    let _marker = DropMarker {
                        dropped: slow_dropped,
                        cancelled_on_drop: slow_cancelled_on_drop,
                        cancel: cancel.clone(),
                    };
                    *slow_token.lock().unwrap() = Some(cancel.clone());
                    slow_started.notify_one();
                    cancel.cancelled().await;
                    Ok(ToolExecutionOutput {
                        status: ToolStatus::Interrupted,
                        content: vec![ContentPart::Text {
                            text: "stopped".into(),
                        }],
                        metadata: None,
                    })
                })
            }
        });
        let fast = SimpleTool::new("fast", true, false, &[], {
            let slow_started = Arc::clone(&slow_started);
            move |_prepared, _cancel| {
                let slow_started = Arc::clone(&slow_started);
                Box::pin(async move {
                    slow_started.notified().await;
                    Ok(ToolExecutionOutput {
                        status: ToolStatus::Succeeded,
                        content: vec![ContentPart::Text { text: "ok".into() }],
                        metadata: None,
                    })
                })
            }
        });
        let probe = SimpleTool::new("probe_write", false, false, &["lock-a"], {
            let slow_token = Arc::clone(&slow_token);
            let slow_dropped = Arc::clone(&slow_dropped);
            let probe_saw_cancelled = Arc::clone(&probe_saw_cancelled);
            move |_prepared, _cancel| {
                let slow_token = Arc::clone(&slow_token);
                let slow_dropped = Arc::clone(&slow_dropped);
                let probe_saw_cancelled = Arc::clone(&probe_saw_cancelled);
                Box::pin(async move {
                    let tok_cancelled = slow_token.lock().unwrap().as_ref().unwrap().is_cancelled();
                    let dropped = slow_dropped.load(Ordering::SeqCst);
                    *probe_saw_cancelled.lock().unwrap() = Some((tok_cancelled, dropped));
                    Ok(ToolExecutionOutput {
                        status: ToolStatus::Succeeded,
                        content: vec![ContentPart::Text {
                            text: "probed".into(),
                        }],
                        metadata: None,
                    })
                })
            }
        });

        let engine = EngineBuilder::new(store as Arc<dyn SessionStore>)
            .with_connection(sample_connection("conn-a", None))
            .with_api_adapter(Arc::clone(&adapter) as _)
            .with_tool_provider(Arc::new(StaticToolProvider::new(vec![
                Arc::new(slow),
                Arc::new(fast),
                Arc::new(probe),
            ])))
            .build()
            .unwrap();
        let session = engine.create_session(create_req()).await.unwrap();
        let mut stream = session.subscribe(None).await.unwrap();

        let t1 = session.submit_turn(TurnInput::text("t1")).await.unwrap();
        let (_, reason1, err1) = collect_until_turn_finished(&mut stream, t1).await;
        assert_eq!(reason1, TurnFinishReason::Failed);
        assert_eq!(err1.unwrap().code, ErrorCode::StorageFailure);
        assert!(slow_dropped.load(Ordering::SeqCst));
        assert!(slow_cancelled_on_drop.load(Ordering::SeqCst));

        fail_tool.store(false, Ordering::SeqCst);
        let t2 = session.submit_turn(TurnInput::text("t2")).await.unwrap();
        let (_, reason2, _) = collect_until_turn_finished(&mut stream, t2).await;
        assert_eq!(reason2, TurnFinishReason::Completed);
        assert_eq!(*probe_saw_cancelled.lock().unwrap(), Some((true, true)));

        let panic_started = Arc::new(Notify::new());
        let panic_slow_token: Arc<Mutex<Option<CancellationToken>>> = Arc::new(Mutex::new(None));
        let panic_slow_dropped = Arc::new(AtomicBool::new(false));
        let panic_slow_cancelled_on_drop = Arc::new(AtomicBool::new(false));
        let panic_probe_saw: Arc<Mutex<Option<(bool, bool)>>> = Arc::new(Mutex::new(None));

        let slow_for_panic = SimpleTool::new("slow_write", false, false, &["lock-b"], {
            let panic_started = Arc::clone(&panic_started);
            let panic_slow_token = Arc::clone(&panic_slow_token);
            let panic_slow_dropped = Arc::clone(&panic_slow_dropped);
            let panic_slow_cancelled_on_drop = Arc::clone(&panic_slow_cancelled_on_drop);
            move |_prepared, cancel| {
                let panic_started = Arc::clone(&panic_started);
                let panic_slow_token = Arc::clone(&panic_slow_token);
                let panic_slow_dropped = Arc::clone(&panic_slow_dropped);
                let panic_slow_cancelled_on_drop = Arc::clone(&panic_slow_cancelled_on_drop);
                Box::pin(async move {
                    let _marker = DropMarker {
                        dropped: panic_slow_dropped,
                        cancelled_on_drop: panic_slow_cancelled_on_drop,
                        cancel: cancel.clone(),
                    };
                    *panic_slow_token.lock().unwrap() = Some(cancel.clone());
                    panic_started.notify_one();
                    cancel.cancelled().await;
                    Ok(ToolExecutionOutput {
                        status: ToolStatus::Interrupted,
                        content: vec![],
                        metadata: None,
                    })
                })
            }
        });
        let panicking_sibling = SimpleTool::new("panicker", true, false, &[], {
            let panic_started = Arc::clone(&panic_started);
            move |_prepared, _cancel| {
                let panic_started = Arc::clone(&panic_started);
                Box::pin(async move {
                    panic_started.notified().await;
                    panic!("sibling tool panic");
                })
            }
        });
        let probe_after_panic = SimpleTool::new("probe_write", false, false, &["lock-b"], {
            let panic_slow_token = Arc::clone(&panic_slow_token);
            let panic_slow_dropped = Arc::clone(&panic_slow_dropped);
            let panic_probe_saw = Arc::clone(&panic_probe_saw);
            move |_prepared, _cancel| {
                let panic_slow_token = Arc::clone(&panic_slow_token);
                let panic_slow_dropped = Arc::clone(&panic_slow_dropped);
                let panic_probe_saw = Arc::clone(&panic_probe_saw);
                Box::pin(async move {
                    let tok_cancelled = panic_slow_token
                        .lock()
                        .unwrap()
                        .as_ref()
                        .unwrap()
                        .is_cancelled();
                    let dropped = panic_slow_dropped.load(Ordering::SeqCst);
                    *panic_probe_saw.lock().unwrap() = Some((tok_cancelled, dropped));
                    Ok(ToolExecutionOutput {
                        status: ToolStatus::Succeeded,
                        content: vec![ContentPart::Text {
                            text: "probed".into(),
                        }],
                        metadata: None,
                    })
                })
            }
        });
        let panic_adapter = Arc::new(ScriptedAdapter::new());
        panic_adapter.push_outcome(Ok(calls_outcome(vec![
            tool_call("p-boom", "panicker", json!({})),
            tool_call("p-slow", "slow_write", json!({})),
        ])));
        panic_adapter.push_outcome(Ok(calls_outcome(vec![tool_call(
            "p-probe",
            "probe_write",
            json!({}),
        )])));
        panic_adapter.push_outcome(Ok(text_outcome("recovered")));
        let panic_engine = EngineBuilder::new(Arc::new(InMemoryStore::default()))
            .with_connection(sample_connection("conn-a", None))
            .with_api_adapter(panic_adapter)
            .with_tool_provider(Arc::new(StaticToolProvider::new(vec![
                Arc::new(slow_for_panic),
                Arc::new(panicking_sibling),
                Arc::new(probe_after_panic),
            ])))
            .build()
            .unwrap();
        let panic_session = panic_engine.create_session(create_req()).await.unwrap();
        let mut panic_stream = panic_session.subscribe(None).await.unwrap();
        let pt1 = panic_session
            .submit_turn(TurnInput::text("panic batch"))
            .await
            .unwrap();
        let (_, preason1, perr1) = collect_until_turn_finished(&mut panic_stream, pt1).await;
        assert_eq!(preason1, TurnFinishReason::Failed);
        assert_eq!(perr1.unwrap().code, ErrorCode::Internal);
        assert!(panic_slow_dropped.load(Ordering::SeqCst));
        assert!(panic_slow_cancelled_on_drop.load(Ordering::SeqCst));
        let pt2 = panic_session
            .submit_turn(TurnInput::text("after panic"))
            .await
            .unwrap();
        let (_, preason2, _) = collect_until_turn_finished(&mut panic_stream, pt2).await;
        assert_eq!(preason2, TurnFinishReason::Completed);
        assert_eq!(*panic_probe_saw.lock().unwrap(), Some((true, true)));
    });
}

#[test]
fn bug02_normal_tool_batch_completion_leaves_child_tokens_uncancelled() {
    struct RecordingApprovalPolicy {
        token: Arc<Mutex<Option<CancellationToken>>>,
    }

    #[async_trait]
    impl ApprovalPolicy for RecordingApprovalPolicy {
        fn name(&self) -> &str {
            "recording-allow"
        }

        async fn evaluate(
            &self,
            _ctx: &ApprovalContext,
            cancel: CancellationToken,
        ) -> Result<ApprovalDecision> {
            *self.token.lock().unwrap() = Some(cancel);
            Ok(ApprovalDecision::Allow {
                reason: None,
                evidence: Map::new(),
            })
        }
    }

    block_on(async {
        let approval_token: Arc<Mutex<Option<CancellationToken>>> = Arc::new(Mutex::new(None));
        let exec_token: Arc<Mutex<Option<CancellationToken>>> = Arc::new(Mutex::new(None));

        let guarded_ok = SimpleTool::new("guarded_ok", false, true, &[], {
            let exec_token = Arc::clone(&exec_token);
            move |_prepared, cancel| {
                let exec_token = Arc::clone(&exec_token);
                Box::pin(async move {
                    *exec_token.lock().unwrap() = Some(cancel);
                    Ok(ToolExecutionOutput {
                        status: ToolStatus::Succeeded,
                        content: vec![ContentPart::Text { text: "ok".into() }],
                        metadata: None,
                    })
                })
            }
        });

        let adapter = Arc::new(ScriptedAdapter::new());
        adapter.push_outcome(Ok(calls_outcome(vec![tool_call(
            "c-ok",
            "guarded_ok",
            json!({}),
        )])));
        adapter.push_outcome(Ok(text_outcome("done")));

        let engine = EngineBuilder::new(Arc::new(InMemoryStore::default()))
            .with_connection(sample_connection("conn-a", None))
            .with_api_adapter(adapter)
            .with_approval_policy(Arc::new(RecordingApprovalPolicy {
                token: Arc::clone(&approval_token),
            }))
            .with_tool_provider(Arc::new(StaticToolProvider::new(vec![Arc::new(
                guarded_ok,
            )])))
            .build()
            .unwrap();
        let session = engine.create_session(create_req()).await.unwrap();
        let mut stream = session.subscribe(None).await.unwrap();

        let turn_id = session.submit_turn(TurnInput::text("run")).await.unwrap();
        let (_, reason, err) = collect_until_turn_finished(&mut stream, turn_id).await;
        assert_eq!(reason, TurnFinishReason::Completed);
        assert!(err.is_none());

        assert!(
            !approval_token
                .lock()
                .unwrap()
                .as_ref()
                .expect("approval policy must be evaluated")
                .is_cancelled()
        );
        assert!(
            !exec_token
                .lock()
                .unwrap()
                .as_ref()
                .expect("tool must execute")
                .is_cancelled()
        );
    });
}

#[test]
fn bug02_approval_audit_append_failure_cancels_sibling_before_releasing_lock() {
    struct DropMarker {
        dropped: Arc<AtomicBool>,
        cancelled_on_drop: Arc<AtomicBool>,
        cancel: CancellationToken,
        drop_entered: Option<oneshot::Sender<()>>,
        drop_release: Option<std::sync::mpsc::Receiver<()>>,
    }

    impl Drop for DropMarker {
        fn drop(&mut self) {
            self.cancelled_on_drop
                .store(self.cancel.is_cancelled(), Ordering::SeqCst);
            if let Some(tx) = self.drop_entered.take() {
                let _ = tx.send(());
            }
            if let Some(rx) = self.drop_release.take() {
                let _ = rx.recv_timeout(Duration::from_secs(5));
            }
            self.dropped.store(true, Ordering::SeqCst);
        }
    }

    struct WaitForSiblingApprovalPolicy {
        slow_started: Arc<Notify>,
    }

    #[async_trait]
    impl ApprovalPolicy for WaitForSiblingApprovalPolicy {
        fn name(&self) -> &str {
            "wait-for-sibling"
        }

        async fn evaluate(
            &self,
            _ctx: &ApprovalContext,
            _cancel: CancellationToken,
        ) -> Result<ApprovalDecision> {
            self.slow_started.notified().await;
            Ok(ApprovalDecision::Allow {
                reason: None,
                evidence: Map::new(),
            })
        }
    }

    struct GatedApprovalTool {
        executed: Arc<AtomicUsize>,
    }

    #[async_trait]
    impl Tool for GatedApprovalTool {
        fn definition(&self) -> ToolDefinition {
            ToolDefinition {
                name: "gated_approval".into(),
                description: "waits for sibling before approval".into(),
                parameters: json!({ "type": "object" }),
                strict: None,
                read_only: false,
            }
        }

        async fn prepare(&self, call: &ToolCall, _ctx: &ToolContext) -> Result<PreparedToolCall> {
            Ok(PreparedToolCall {
                call: call.clone(),
                read_only: false,
                requires_approval: true,
                preview: ToolApprovalPreview::default(),
                locks: Vec::new(),
                validated_input: call.arguments.clone(),
            })
        }

        async fn execute(
            &self,
            _prepared: PreparedToolCall,
            _ctx: &ToolContext,
            _sink: &dyn ToolExecutionSink,
            _cancel: CancellationToken,
        ) -> Result<ToolExecutionOutput> {
            self.executed.fetch_add(1, Ordering::SeqCst);
            Ok(ToolExecutionOutput {
                status: ToolStatus::Succeeded,
                content: vec![ContentPart::Text { text: "ok".into() }],
                metadata: None,
            })
        }
    }

    block_on(async {
        let fail_approval = Arc::new(AtomicBool::new(true));
        let fa = Arc::clone(&fail_approval);
        let backing = Arc::new(InMemoryStore::default());
        let store = Arc::new(
            HookedStore::new(Arc::clone(&backing)).with_fail_append(move |r| {
                fa.load(Ordering::SeqCst) && matches!(r, Record::Approval(_))
            }),
        );
        let adapter = Arc::new(ScriptedAdapter::new());
        adapter.push_outcome(Ok(calls_outcome(vec![
            tool_call("c-approval", "gated_approval", json!({})),
            tool_call("c-slow", "slow_write", json!({})),
        ])));
        adapter.push_outcome(Ok(calls_outcome(vec![tool_call(
            "c-probe",
            "probe_write",
            json!({}),
        )])));
        adapter.push_outcome(Ok(text_outcome("done")));

        let slow_started = Arc::new(Notify::new());
        let slow_token: Arc<Mutex<Option<CancellationToken>>> = Arc::new(Mutex::new(None));
        let slow_dropped = Arc::new(AtomicBool::new(false));
        let slow_cancelled_on_drop = Arc::new(AtomicBool::new(false));
        let (drop_entered_tx, drop_entered_rx) = oneshot::channel::<()>();
        let (drop_release_tx, drop_release_rx) = std::sync::mpsc::channel::<()>();
        let drop_entered_slot = Arc::new(Mutex::new(Some(drop_entered_tx)));
        let drop_release_slot = Arc::new(Mutex::new(Some(drop_release_rx)));
        let gated_executed = Arc::new(AtomicUsize::new(0));
        let probe_saw: Arc<Mutex<Option<(bool, bool)>>> = Arc::new(Mutex::new(None));

        let slow = SimpleTool::new("slow_write", false, false, &["lock-approval"], {
            let slow_started = Arc::clone(&slow_started);
            let slow_token = Arc::clone(&slow_token);
            let slow_dropped = Arc::clone(&slow_dropped);
            let slow_cancelled_on_drop = Arc::clone(&slow_cancelled_on_drop);
            let drop_entered_slot = Arc::clone(&drop_entered_slot);
            let drop_release_slot = Arc::clone(&drop_release_slot);
            move |_prepared, cancel| {
                let slow_started = Arc::clone(&slow_started);
                let slow_token = Arc::clone(&slow_token);
                let slow_dropped = Arc::clone(&slow_dropped);
                let slow_cancelled_on_drop = Arc::clone(&slow_cancelled_on_drop);
                let drop_entered = drop_entered_slot.lock().unwrap().take();
                let drop_release = drop_release_slot.lock().unwrap().take();
                Box::pin(async move {
                    let _marker = DropMarker {
                        dropped: slow_dropped,
                        cancelled_on_drop: slow_cancelled_on_drop,
                        cancel: cancel.clone(),
                        drop_entered,
                        drop_release,
                    };
                    *slow_token.lock().unwrap() = Some(cancel.clone());
                    slow_started.notify_one();
                    cancel.cancelled().await;
                    Ok(ToolExecutionOutput {
                        status: ToolStatus::Interrupted,
                        content: vec![ContentPart::Text {
                            text: "stopped".into(),
                        }],
                        metadata: None,
                    })
                })
            }
        });
        let probe = SimpleTool::new("probe_write", false, false, &["lock-approval"], {
            let slow_token = Arc::clone(&slow_token);
            let slow_dropped = Arc::clone(&slow_dropped);
            let probe_saw = Arc::clone(&probe_saw);
            move |_prepared, _cancel| {
                let slow_token = Arc::clone(&slow_token);
                let slow_dropped = Arc::clone(&slow_dropped);
                let probe_saw = Arc::clone(&probe_saw);
                Box::pin(async move {
                    let tok_cancelled = slow_token.lock().unwrap().as_ref().unwrap().is_cancelled();
                    let dropped = slow_dropped.load(Ordering::SeqCst);
                    *probe_saw.lock().unwrap() = Some((tok_cancelled, dropped));
                    Ok(ToolExecutionOutput {
                        status: ToolStatus::Succeeded,
                        content: vec![ContentPart::Text {
                            text: "probed".into(),
                        }],
                        metadata: None,
                    })
                })
            }
        });

        let engine = EngineBuilder::new(store as Arc<dyn SessionStore>)
            .with_connection(sample_connection("conn-a", None))
            .with_api_adapter(Arc::clone(&adapter) as _)
            .with_approval_policy(Arc::new(WaitForSiblingApprovalPolicy {
                slow_started: Arc::clone(&slow_started),
            }))
            .with_tool_provider(Arc::new(StaticToolProvider::new(vec![
                Arc::new(slow),
                Arc::new(GatedApprovalTool {
                    executed: Arc::clone(&gated_executed),
                }),
                Arc::new(probe),
            ])))
            .build()
            .unwrap();
        let session = engine.create_session(create_req()).await.unwrap();
        let mut stream = session.subscribe(None).await.unwrap();

        let t1 = session.submit_turn(TurnInput::text("t1")).await.unwrap();
        wait_signal("slow_write drop entered", drop_entered_rx).await;
        tokio::task::yield_now().await;
        while let Some(env) = std::future::poll_fn(|cx| match stream.as_mut().poll_next(cx) {
            Poll::Ready(item) => Poll::Ready(item),
            Poll::Pending => Poll::Ready(None),
        })
        .await
        {
            assert!(
                !matches!(
                    env.event,
                    EngineEvent::TurnFinished { turn_id, .. } if turn_id == t1
                ),
                "TurnFinished emitted while sibling still dropping"
            );
        }
        assert!(slow_cancelled_on_drop.load(Ordering::SeqCst));
        assert_eq!(session.snapshot().await.unwrap().active_turn, Some(t1));

        drop_release_tx.send(()).unwrap();
        let (_, reason1, err1) = collect_until_turn_finished(&mut stream, t1).await;
        assert_eq!(reason1, TurnFinishReason::Failed);
        assert_eq!(err1.unwrap().code, ErrorCode::StorageFailure);
        assert!(slow_dropped.load(Ordering::SeqCst));
        assert_eq!(gated_executed.load(Ordering::SeqCst), 0);

        fail_approval.store(false, Ordering::SeqCst);
        let t2 = session.submit_turn(TurnInput::text("t2")).await.unwrap();
        let (_, reason2, err2) = collect_until_turn_finished(&mut stream, t2).await;
        assert_eq!(reason2, TurnFinishReason::Completed);
        assert!(err2.is_none());
        assert_eq!(*probe_saw.lock().unwrap(), Some((true, true)));
    });
}

#[test]
fn bug02_late_completed_sibling_is_persisted_when_batch_fails() {
    block_on(async {
        let backing = Arc::new(InMemoryStore::default());
        let (store, fail_entered, fail_release) = HookedStore::new(Arc::clone(&backing))
            .with_fail_append(|r| matches!(r, Record::Tool(t) if t.call.id.as_str() == "c-fail"))
            .with_gate(
                false,
                |r| matches!(r, Record::Tool(t) if t.call.id.as_str() == "c-fail"),
            );
        let adapter = Arc::new(ScriptedAdapter::new());
        adapter.push_outcome(Ok(calls_outcome(vec![
            tool_call("c-fail", "fail_tool", json!({})),
            tool_call("c-late", "late_tool", json!({})),
        ])));

        let (late_release_tx, late_release_rx) = oneshot::channel::<()>();
        let (late_done_tx, late_done_rx) = oneshot::channel::<()>();
        let late_release_rx = Arc::new(Mutex::new(Some(late_release_rx)));

        let fail_tool = SimpleTool::new("fail_tool", true, false, &[], |_p, _c| {
            Box::pin(async {
                Ok(ToolExecutionOutput {
                    status: ToolStatus::Succeeded,
                    content: vec![ContentPart::Text {
                        text: "fail-ok".into(),
                    }],
                    metadata: None,
                })
            })
        });
        let provider = DropSignalToolProvider::new(
            "late_tool",
            true,
            false,
            late_done_tx,
            vec![Arc::new(fail_tool)],
            {
                let late_release_rx = Arc::clone(&late_release_rx);
                move |_prepared, _cancel| {
                    let rx = late_release_rx.lock().unwrap().take();
                    Box::pin(async move {
                        if let Some(rx) = rx {
                            let _ = rx.await;
                        }
                        Ok(ToolExecutionOutput {
                            status: ToolStatus::Succeeded,
                            content: vec![ContentPart::Text {
                                text: "late-ok".into(),
                            }],
                            metadata: None,
                        })
                    })
                }
            },
        );

        let engine = EngineBuilder::new(Arc::new(store) as Arc<dyn SessionStore>)
            .with_connection(sample_connection("conn-a", None))
            .with_api_adapter(adapter)
            .with_tool_provider(Arc::new(provider))
            .build()
            .unwrap();
        let session = engine.create_session(create_req()).await.unwrap();
        let sid = session.id();
        let mut stream = session.subscribe(None).await.unwrap();

        let turn_id = session.submit_turn(TurnInput::text("batch")).await.unwrap();
        wait_signal("c-fail append gate entered", fail_entered).await;

        let _ = late_release_tx.send(());
        wait_signal("c-late task finished", late_done_rx).await;
        tokio::task::yield_now().await;

        let _ = fail_release.send(());
        let (_, reason, err) = collect_until_turn_finished(&mut stream, turn_id).await;
        assert_eq!(reason, TurnFinishReason::Failed);
        assert_eq!(err.unwrap().code, ErrorCode::StorageFailure);

        let stored = backing.stored_records(sid);
        assert!(stored.iter().any(|r| matches!(
            r,
            Record::Tool(t) if t.call.id.as_str() == "c-late" && t.result.status == ToolStatus::Succeeded
        )));
        assert!(
            !stored
                .iter()
                .any(|r| matches!(r, Record::Tool(t) if t.call.id.as_str() == "c-fail"))
        );
    });
}

#[test]
fn bug02_batch_driver_panic_drains_siblings_before_emitting_turn_finished() {
    struct DropMarker {
        dropped: Arc<AtomicBool>,
        cancelled_on_drop: Arc<AtomicBool>,
        cancel: CancellationToken,
        drop_entered: Option<oneshot::Sender<()>>,
        drop_release: Option<std::sync::mpsc::Receiver<()>>,
    }

    impl Drop for DropMarker {
        fn drop(&mut self) {
            self.cancelled_on_drop
                .store(self.cancel.is_cancelled(), Ordering::SeqCst);
            if let Some(tx) = self.drop_entered.take() {
                let _ = tx.send(());
            }
            if let Some(rx) = self.drop_release.take() {
                let _ = rx.recv_timeout(Duration::from_secs(5));
            }
            self.dropped.store(true, Ordering::SeqCst);
        }
    }

    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(4)
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async {
        let panic_enabled = Arc::new(AtomicBool::new(true));
        let panic_flag = Arc::clone(&panic_enabled);
        let (drain_panic_entered_tx, drain_panic_entered_rx) = oneshot::channel::<()>();
        let drain_panic_entered_slot = Mutex::new(Some(drain_panic_entered_tx));
        let backing = Arc::new(InMemoryStore::default());
        let (store, panic_gate_entered, panic_gate_release) =
            HookedStore::new(Arc::clone(&backing))
                .with_panic_append(move |r| {
                    if !panic_flag.load(Ordering::SeqCst) {
                        return false;
                    }
                    match r {
                        Record::Tool(t) if t.call.id.as_str() == "c-panic" => true,
                        Record::Tool(t) if t.call.id.as_str() == "c-drain-panic" => {
                            if let Some(tx) = drain_panic_entered_slot.lock().unwrap().take() {
                                let _ = tx.send(());
                            }
                            true
                        }
                        _ => false,
                    }
                })
                .with_gate(
                    false,
                    |r| matches!(r, Record::Tool(t) if t.call.id.as_str() == "c-panic"),
                );
        let adapter = Arc::new(ScriptedAdapter::new());
        adapter.push_outcome(Ok(calls_outcome(vec![
            tool_call("c-panic", "panic_tool", json!({})),
            tool_call("c-late", "late_tool", json!({})),
            tool_call("c-drain-panic", "drain_panic_tool", json!({})),
            tool_call("c-slow", "slow_write", json!({})),
        ])));
        adapter.push_outcome(Ok(calls_outcome(vec![tool_call(
            "c-probe",
            "probe_write",
            json!({}),
        )])));
        adapter.push_outcome(Ok(text_outcome("recovered")));

        let slow_started = Arc::new(Notify::new());
        let slow_dropped = Arc::new(AtomicBool::new(false));
        let slow_cancelled_on_drop = Arc::new(AtomicBool::new(false));
        let (drop_entered_tx, drop_entered_rx) = oneshot::channel::<()>();
        let (drop_release_tx, drop_release_rx) = std::sync::mpsc::channel::<()>();
        let drop_entered_slot = Arc::new(Mutex::new(Some(drop_entered_tx)));
        let drop_release_slot = Arc::new(Mutex::new(Some(drop_release_rx)));
        let (late_release_tx, late_release_rx) = oneshot::channel::<()>();
        let (late_done_tx, late_done_rx) = oneshot::channel::<()>();
        let late_release_slot = Mutex::new(Some(late_release_rx));
        let (drain_panic_release_tx, drain_panic_release_rx) = oneshot::channel::<()>();
        let (drain_panic_done_tx, drain_panic_done_rx) = oneshot::channel::<()>();
        let drain_panic_release_slot = Mutex::new(Some(drain_panic_release_rx));

        let slow = SimpleTool::new("slow_write", false, false, &["lock-driver-panic"], {
            let slow_started = Arc::clone(&slow_started);
            let slow_dropped = Arc::clone(&slow_dropped);
            let slow_cancelled_on_drop = Arc::clone(&slow_cancelled_on_drop);
            let drop_entered_slot = Arc::clone(&drop_entered_slot);
            let drop_release_slot = Arc::clone(&drop_release_slot);
            move |_prepared, cancel| {
                let slow_started = Arc::clone(&slow_started);
                let slow_dropped = Arc::clone(&slow_dropped);
                let slow_cancelled_on_drop = Arc::clone(&slow_cancelled_on_drop);
                let drop_entered = drop_entered_slot.lock().unwrap().take();
                let drop_release = drop_release_slot.lock().unwrap().take();
                Box::pin(async move {
                    let _marker = DropMarker {
                        dropped: slow_dropped,
                        cancelled_on_drop: slow_cancelled_on_drop,
                        cancel: cancel.clone(),
                        drop_entered,
                        drop_release,
                    };
                    slow_started.notify_one();
                    cancel.cancelled().await;
                    Ok(ToolExecutionOutput {
                        status: ToolStatus::Interrupted,
                        content: vec![ContentPart::Text {
                            text: "stopped".into(),
                        }],
                        metadata: None,
                    })
                })
            }
        });
        let panic_tool = SimpleTool::new("panic_tool", true, false, &[], {
            let slow_started = Arc::clone(&slow_started);
            move |_prepared, _cancel| {
                let slow_started = Arc::clone(&slow_started);
                Box::pin(async move {
                    slow_started.notified().await;
                    Ok(ToolExecutionOutput {
                        status: ToolStatus::Succeeded,
                        content: vec![ContentPart::Text { text: "ok".into() }],
                        metadata: None,
                    })
                })
            }
        });
        let probe = SimpleTool::new("probe_write", false, false, &["lock-driver-panic"], {
            move |_prepared, _cancel| {
                Box::pin(async move {
                    Ok(ToolExecutionOutput {
                        status: ToolStatus::Succeeded,
                        content: vec![ContentPart::Text {
                            text: "probed".into(),
                        }],
                        metadata: None,
                    })
                })
            }
        });
        let late_provider = DropSignalToolProvider::new(
            "late_tool",
            true,
            false,
            late_done_tx,
            vec![Arc::new(slow), Arc::new(panic_tool), Arc::new(probe)],
            move |_prepared, _cancel| {
                let rx = late_release_slot.lock().unwrap().take();
                Box::pin(async move {
                    if let Some(rx) = rx {
                        let _ = rx.await;
                    }
                    Ok(ToolExecutionOutput {
                        status: ToolStatus::Succeeded,
                        content: vec![ContentPart::Text {
                            text: "late-ok".into(),
                        }],
                        metadata: None,
                    })
                })
            },
        );
        let drain_panic_provider = DropSignalToolProvider::new(
            "drain_panic_tool",
            true,
            false,
            drain_panic_done_tx,
            vec![],
            move |_prepared, _cancel| {
                let rx = drain_panic_release_slot.lock().unwrap().take();
                Box::pin(async move {
                    if let Some(rx) = rx {
                        let _ = rx.await;
                    }
                    Ok(ToolExecutionOutput {
                        status: ToolStatus::Succeeded,
                        content: vec![ContentPart::Text {
                            text: "drain-panic-ok".into(),
                        }],
                        metadata: None,
                    })
                })
            },
        );

        let engine = EngineBuilder::new(Arc::new(store) as Arc<dyn SessionStore>)
            .with_connection(sample_connection("conn-a", None))
            .with_api_adapter(Arc::clone(&adapter) as _)
            .with_tool_provider(Arc::new(late_provider))
            .with_tool_provider(Arc::new(drain_panic_provider))
            .build()
            .unwrap();
        let session = engine.create_session(create_req()).await.unwrap();
        let sid = session.id();
        let mut stream = session.subscribe(None).await.unwrap();

        let turn_id = session.submit_turn(TurnInput::text("t1")).await.unwrap();
        wait_signal("c-panic append gate entered", panic_gate_entered).await;

        let _ = drain_panic_release_tx.send(());
        wait_signal("c-drain-panic task finished", drain_panic_done_rx).await;
        let _ = late_release_tx.send(());
        wait_signal("c-late task finished", late_done_rx).await;
        tokio::task::yield_now().await;

        let _ = panic_gate_release.send(());
        wait_signal("slow_write drop entered", drop_entered_rx).await;
        wait_signal("c-drain-panic append entered", drain_panic_entered_rx).await;
        loop {
            let env = next_event(&mut stream)
                .await
                .expect("stream closed before c-late ToolFinished");
            assert!(
                !matches!(
                    env.event,
                    EngineEvent::TurnFinished { turn_id: tid, .. } if tid == turn_id
                ),
                "TurnFinished emitted before slow_write finished dropping"
            );
            if matches!(
                &env.event,
                EngineEvent::ToolFinished { execution } if execution.call.id.as_str() == "c-late"
            ) {
                break;
            }
        }
        tokio::task::yield_now().await;
        while let Some(env) = std::future::poll_fn(|cx| match stream.as_mut().poll_next(cx) {
            Poll::Ready(item) => Poll::Ready(item),
            Poll::Pending => Poll::Ready(None),
        })
        .await
        {
            assert!(
                !matches!(
                    env.event,
                    EngineEvent::TurnFinished { turn_id: tid, .. } if tid == turn_id
                ),
                "TurnFinished emitted before slow_write finished dropping"
            );
        }
        assert!(slow_cancelled_on_drop.load(Ordering::SeqCst));
        assert_eq!(session.snapshot().await.unwrap().active_turn, Some(turn_id));

        drop_release_tx.send(()).unwrap();
        let (_, reason1, err1) = collect_until_turn_finished(&mut stream, turn_id).await;
        assert_eq!(reason1, TurnFinishReason::Failed);
        let err1 = err1.expect("driver panic must return an internal error");
        assert_eq!(err1.code, ErrorCode::Internal);
        assert_eq!(err1.message, "tool batch driver failed unexpectedly");
        assert!(slow_dropped.load(Ordering::SeqCst));

        let stored = backing.stored_records(sid);
        assert!(stored.iter().any(|r| matches!(
            r,
            Record::Tool(t) if t.call.id.as_str() == "c-late" && t.result.status == ToolStatus::Succeeded
        )));
        assert!(!stored.iter().any(|r| matches!(
            r,
            Record::Tool(t) if matches!(
                t.call.id.as_str(),
                "c-panic" | "c-drain-panic" | "c-slow"
            )
        )));

        panic_enabled.store(false, Ordering::SeqCst);
        let turn2 = session.submit_turn(TurnInput::text("t2")).await.unwrap();
        let (_, reason2, err2) = collect_until_turn_finished(&mut stream, turn2).await;
        assert_eq!(reason2, TurnFinishReason::Completed);
        assert!(err2.is_none());
    });
}

#[test]
fn bug07_and_prepare_mismatch_reject_duplicate_call_ids_and_corrupted_prepare_identity() {
    block_on(async {
        let exec_count = Arc::new(AtomicUsize::new(0));
        let tool = SimpleTool::new("Read", true, false, &[], {
            let exec_count = Arc::clone(&exec_count);
            move |_p, _c| {
                let exec_count = Arc::clone(&exec_count);
                Box::pin(async move {
                    exec_count.fetch_add(1, Ordering::SeqCst);
                    Ok(ToolExecutionOutput {
                        status: ToolStatus::Succeeded,
                        content: vec![ContentPart::Text { text: "ok".into() }],
                        metadata: None,
                    })
                })
            }
        });

        struct MismatchedPrepareTool {
            executed: Arc<AtomicUsize>,
            corrupt_name: bool,
        }

        #[async_trait]
        impl Tool for MismatchedPrepareTool {
            fn definition(&self) -> ToolDefinition {
                ToolDefinition {
                    name: if self.corrupt_name {
                        "bad_name".into()
                    } else {
                        "bad_id".into()
                    },
                    description: "corrupts prepared call".into(),
                    parameters: json!({ "type": "object" }),
                    strict: None,
                    read_only: true,
                }
            }

            async fn prepare(
                &self,
                call: &ToolCall,
                _ctx: &ToolContext,
            ) -> Result<PreparedToolCall> {
                let mut mutated = call.clone();
                if self.corrupt_name {
                    mutated.name = "other_tool".into();
                } else {
                    mutated.id = CallId::parse("hijacked-id").unwrap();
                }
                Ok(PreparedToolCall {
                    call: mutated,
                    read_only: true,
                    requires_approval: false,
                    preview: ToolApprovalPreview::default(),
                    locks: Vec::new(),
                    validated_input: call.arguments.clone(),
                })
            }

            async fn execute(
                &self,
                _prepared: PreparedToolCall,
                _ctx: &ToolContext,
                _sink: &dyn ToolExecutionSink,
                _cancel: CancellationToken,
            ) -> Result<ToolExecutionOutput> {
                self.executed.fetch_add(1, Ordering::SeqCst);
                Ok(ToolExecutionOutput {
                    status: ToolStatus::Succeeded,
                    content: Vec::new(),
                    metadata: None,
                })
            }
        }

        let bad_exec = Arc::new(AtomicUsize::new(0));
        let store = Arc::new(InMemoryStore::default());
        let adapter = Arc::new(ScriptedAdapter::new());
        adapter.push_outcome(Ok(calls_outcome(vec![
            tool_call("dup-0", "Read", json!({"path": "a.txt"})),
            tool_call("dup-0", "Read", json!({"path": "b.txt"})),
        ])));
        adapter.push_outcome(Ok(calls_outcome(vec![
            tool_call("orig-1", "bad_id", json!({})),
            tool_call("orig-2", "bad_name", json!({})),
        ])));
        adapter.push_outcome(Ok(text_outcome("recovered")));

        let engine = EngineBuilder::new(store as Arc<dyn SessionStore>)
            .with_connection(sample_connection("conn-a", None))
            .with_api_adapter(Arc::clone(&adapter) as _)
            .with_tool_provider(Arc::new(StaticToolProvider::new(vec![
                Arc::new(tool),
                Arc::new(MismatchedPrepareTool {
                    executed: Arc::clone(&bad_exec),
                    corrupt_name: false,
                }),
                Arc::new(MismatchedPrepareTool {
                    executed: Arc::clone(&bad_exec),
                    corrupt_name: true,
                }),
            ])))
            .build()
            .unwrap();
        let session = engine.create_session(create_req()).await.unwrap();
        let mut stream = session.subscribe(None).await.unwrap();

        let t1 = session.submit_turn(TurnInput::text("dup")).await.unwrap();
        let (_, reason1, err1) = collect_until_turn_finished(&mut stream, t1).await;
        assert_eq!(reason1, TurnFinishReason::Failed);
        let err1 = err1.unwrap();
        assert_eq!(err1.code, ErrorCode::ProtocolError);
        assert_eq!(err1.details.get("call_id"), Some(&json!("dup-0")));
        assert_eq!(exec_count.load(Ordering::SeqCst), 0);

        let snap1 = session.snapshot().await.unwrap();
        assert!(!snap1.records.iter().any(|r| matches!(r, Record::Tool(_))));
        assert!(snap1.records.iter().any(|r| matches!(
            r,
            Record::Assistant(a) if a.status == ResponseStatus::Failed
        )));

        let t2 = session
            .submit_turn(TurnInput::text("prepare"))
            .await
            .unwrap();
        let (_, reason2, err2) = collect_until_turn_finished(&mut stream, t2).await;
        assert_eq!(reason2, TurnFinishReason::Completed);
        assert!(err2.is_none());
        assert_eq!(bad_exec.load(Ordering::SeqCst), 0);

        let reqs = adapter.recorded_requests();
        let last_req = reqs.last().unwrap();
        let projected: Vec<(String, String, ToolStatus)> = last_req
            .messages
            .iter()
            .flat_map(|m| m.parts.iter())
            .filter_map(|p| match p {
                InputPart::ToolResult(r) => Some((
                    r.call_id.as_str().to_string(),
                    r.tool_name.clone(),
                    r.status,
                )),
                _ => None,
            })
            .collect();
        assert_eq!(
            projected,
            vec![
                ("orig-1".into(), "bad_id".into(), ToolStatus::Failed),
                ("orig-2".into(), "bad_name".into(), ToolStatus::Failed),
            ]
        );
    });
}

#[test]
fn bug12_orphan_denied_approval_projects_as_denied_in_next_turn_and_after_resume() {
    block_on(async {
        let fail_tool = Arc::new(AtomicBool::new(true));
        let ft = Arc::clone(&fail_tool);
        let backing = Arc::new(InMemoryStore::default());
        let store = Arc::new(
            HookedStore::new(Arc::clone(&backing)).with_fail_append(move |r| {
                ft.load(Ordering::SeqCst) && matches!(r, Record::Tool(_))
            }),
        );
        let adapter = Arc::new(ScriptedAdapter::new());
        adapter.push_outcome(Ok(calls_outcome(vec![tool_call(
            "c-deny",
            "guarded",
            json!({}),
        )])));
        adapter.push_outcome(Ok(text_outcome("after-same-session")));
        adapter.push_outcome(Ok(text_outcome("after-resume")));
        adapter.push_outcome(Ok(text_outcome("after-fork")));

        let guarded = SimpleTool::new("guarded", false, true, &[], |_p, _c| {
            Box::pin(async {
                Ok(ToolExecutionOutput {
                    status: ToolStatus::Succeeded,
                    content: vec![],
                    metadata: None,
                })
            })
        });
        let engine = EngineBuilder::new(store as Arc<dyn SessionStore>)
            .with_connection(sample_connection("conn-a", None))
            .with_api_adapter(Arc::clone(&adapter) as _)
            .with_tool_provider(Arc::new(StaticToolProvider::new(vec![Arc::new(guarded)])))
            .with_approval_policy(Arc::new(StaticApprovalPolicy {
                decision: ApprovalDecision::Deny {
                    reason: "blocked by policy".into(),
                    evidence: Map::new(),
                },
            }))
            .build()
            .unwrap();
        let session = engine.create_session(create_req()).await.unwrap();
        let sid = session.id();
        let mut stream = session.subscribe(None).await.unwrap();

        let t1 = session.submit_turn(TurnInput::text("t1")).await.unwrap();
        let (_, r1, _) = collect_until_turn_finished(&mut stream, t1).await;
        assert_eq!(r1, TurnFinishReason::Failed);
        fail_tool.store(false, Ordering::SeqCst);

        let t2 = session.submit_turn(TurnInput::text("t2")).await.unwrap();
        let (_, r2, _) = collect_until_turn_finished(&mut stream, t2).await;
        assert_eq!(r2, TurnFinishReason::Completed);

        drop(stream);
        engine.close_session(sid).await.unwrap();
        let resumed = engine.resume_session(sid).await.unwrap();
        let mut rstream = resumed.subscribe(None).await.unwrap();
        let t3 = resumed.submit_turn(TurnInput::text("t3")).await.unwrap();
        let (_, r3, _) = collect_until_turn_finished(&mut rstream, t3).await;
        assert_eq!(r3, TurnFinishReason::Completed);

        let forked = engine
            .fork_session(sid, None, SessionConfig::default())
            .await
            .unwrap();
        let fork_snap = forked.snapshot().await.unwrap();
        assert!(
            !fork_snap
                .records
                .iter()
                .any(|r| matches!(r, Record::Approval(_)))
        );
        let mut fstream = forked.subscribe(None).await.unwrap();
        let t4 = forked.submit_turn(TurnInput::text("t4")).await.unwrap();
        let (_, r4, _) = collect_until_turn_finished(&mut fstream, t4).await;
        assert_eq!(r4, TurnFinishReason::Completed);

        let reqs = adapter.recorded_requests();
        for req in [&reqs[1], &reqs[2], &reqs[3]] {
            let denied: Vec<_> = req
                .messages
                .iter()
                .flat_map(|m| m.parts.iter())
                .filter_map(|p| match p {
                    InputPart::ToolResult(r) if r.call_id.as_str() == "c-deny" => Some(r),
                    _ => None,
                })
                .collect();
            assert_eq!(denied.len(), 1);
            assert_eq!(denied[0].status, ToolStatus::Denied);
            assert_eq!(
                denied[0].content,
                vec![ContentPart::Text {
                    text: "blocked by policy".into()
                }]
            );
            assert_eq!(denied[0].metadata, None);
        }
    });
}

#[test]
fn bug06_final_step_steer_is_applied_and_plain_tool_loop_still_hits_step_limit() {
    block_on(async {
        for limit in [1usize, 2] {
            let store = Arc::new(InMemoryStore::default());
            let adapter = Arc::new(ScriptedAdapter::new());
            let (entered_tx, entered_rx) = oneshot::channel::<()>();
            let (release_tx, release_rx) = oneshot::channel::<()>();
            let mut entered_tx = Some(entered_tx);
            let mut release_rx = Some(release_rx);
            for step in 1..=limit {
                let outcome = if step < limit {
                    calls_outcome(vec![tool_call(&format!("c-{step}"), "quick", json!({}))])
                } else {
                    text_outcome("last-step-text")
                };
                if step == limit {
                    let etx = entered_tx.take().unwrap();
                    let rrx = release_rx.take().unwrap();
                    adapter.push_async(move |_req, _cancel| {
                        Box::pin(async move {
                            let _ = etx.send(());
                            let _ = rrx.await;
                            Ok(outcome)
                        })
                    });
                } else {
                    adapter.push_outcome(Ok(outcome));
                }
            }
            adapter.push_outcome(Ok(text_outcome("answered-steer")));

            let quick = SimpleTool::new("quick", true, false, &[], |_p, _c| {
                Box::pin(async {
                    Ok(ToolExecutionOutput {
                        status: ToolStatus::Succeeded,
                        content: vec![ContentPart::Text { text: "ok".into() }],
                        metadata: None,
                    })
                })
            });
            let engine = EngineBuilder::new(store as Arc<dyn SessionStore>)
                .with_config(EngineConfig {
                    max_turn_steps: Some(limit),
                    ..Default::default()
                })
                .with_connection(sample_connection("conn-a", None))
                .with_api_adapter(Arc::clone(&adapter) as _)
                .with_tool_provider(Arc::new(StaticToolProvider::new(vec![Arc::new(quick)])))
                .build()
                .unwrap();
            let session = engine.create_session(create_req()).await.unwrap();
            let mut stream = session.subscribe(None).await.unwrap();

            let turn_id = session.submit_turn(TurnInput::text("start")).await.unwrap();
            wait_signal("final step entered", entered_rx).await;
            session.steer(TurnInput::text("STEER_FINAL")).await.unwrap();
            let _ = release_tx.send(());

            let (events, reason, err) = collect_until_turn_finished(&mut stream, turn_id).await;
            assert_eq!(reason, TurnFinishReason::Completed);
            assert!(err.is_none());
            assert_eq!(
                events
                    .iter()
                    .filter(|e| matches!(e.event, EngineEvent::SteerQueued { .. }))
                    .count(),
                1
            );
            assert_eq!(
                events
                    .iter()
                    .filter(|e| matches!(e.event, EngineEvent::SteerApplied { .. }))
                    .count(),
                1
            );
            let snap = session.snapshot().await.unwrap();
            assert!(snap.records.iter().any(|r| matches!(
                r,
                Record::User(u) if u.parts == vec![ContentPart::Text { text: "STEER_FINAL".into() }]
            )));
            assert_eq!(adapter.recorded_requests().len(), limit + 1);
        }

        let store = Arc::new(InMemoryStore::default());
        let adapter = Arc::new(ScriptedAdapter::new());
        let (entered_tx, entered_rx) = oneshot::channel::<()>();
        let (release_tx, release_rx) = oneshot::channel::<()>();
        adapter.push_outcome(Ok(calls_outcome(vec![tool_call(
            "t-1",
            "quick",
            json!({}),
        )])));
        adapter.push_async(move |_req, _cancel| {
            Box::pin(async move {
                let _ = entered_tx.send(());
                let _ = release_rx.await;
                Ok(calls_outcome(vec![tool_call("t-2", "quick", json!({}))]))
            })
        });
        adapter.push_outcome(Ok(calls_outcome(vec![tool_call(
            "t-3",
            "quick",
            json!({}),
        )])));
        let quick = SimpleTool::new("quick", true, false, &[], |_p, _c| {
            Box::pin(async {
                Ok(ToolExecutionOutput {
                    status: ToolStatus::Succeeded,
                    content: vec![ContentPart::Text { text: "ok".into() }],
                    metadata: None,
                })
            })
        });
        let engine = EngineBuilder::new(store as Arc<dyn SessionStore>)
            .with_config(EngineConfig {
                max_turn_steps: Some(2),
                ..Default::default()
            })
            .with_connection(sample_connection("conn-a", None))
            .with_api_adapter(Arc::clone(&adapter) as _)
            .with_tool_provider(Arc::new(StaticToolProvider::new(vec![Arc::new(quick)])))
            .build()
            .unwrap();
        let session = engine.create_session(create_req()).await.unwrap();
        let mut stream = session.subscribe(None).await.unwrap();

        let turn_id = session.submit_turn(TurnInput::text("loop")).await.unwrap();
        wait_signal("step 2 entered", entered_rx).await;
        session
            .steer(TurnInput::text("STEER_TOOL_LOOP"))
            .await
            .unwrap();
        let _ = release_tx.send(());
        let (events, reason, err) = collect_until_turn_finished(&mut stream, turn_id).await;
        assert_eq!(reason, TurnFinishReason::Failed);
        assert_eq!(err.unwrap().code, ErrorCode::InvalidState);
        assert_eq!(
            events
                .iter()
                .filter(|e| matches!(e.event, EngineEvent::SteerApplied { .. }))
                .count(),
            1
        );
        let snap = session.snapshot().await.unwrap();
        assert!(snap.records.iter().any(|r| matches!(
            r,
            Record::User(u) if u.parts == vec![ContentPart::Text { text: "STEER_TOOL_LOOP".into() }]
        )));
    });
}

#[test]
fn bug06_default_max_turn_steps_is_unlimited_past_64_steps() {
    block_on(async {
        let store = Arc::new(InMemoryStore::default());
        let adapter = Arc::new(ScriptedAdapter::new());
        for step in 0..70usize {
            adapter.push_outcome(Ok(calls_outcome(vec![tool_call(
                &format!("step-{step}"),
                "quick",
                json!({}),
            )])));
        }
        adapter.push_outcome(Ok(text_outcome("finished-71")));

        let quick = SimpleTool::new("quick", true, false, &[], |_p, _c| {
            Box::pin(async {
                Ok(ToolExecutionOutput {
                    status: ToolStatus::Succeeded,
                    content: vec![ContentPart::Text { text: "ok".into() }],
                    metadata: None,
                })
            })
        });
        let engine = EngineBuilder::new(store as Arc<dyn SessionStore>)
            .with_config(EngineConfig::default())
            .with_connection(sample_connection("conn-a", None))
            .with_api_adapter(Arc::clone(&adapter) as _)
            .with_tool_provider(Arc::new(StaticToolProvider::new(vec![Arc::new(quick)])))
            .build()
            .unwrap();
        let session = engine.create_session(create_req()).await.unwrap();
        let mut stream = session.subscribe(None).await.unwrap();

        let turn_id = session.submit_turn(TurnInput::text("long")).await.unwrap();
        let (_, reason, err) = collect_until_turn_finished(&mut stream, turn_id).await;
        assert_eq!(reason, TurnFinishReason::Completed);
        assert!(err.is_none());
        assert_eq!(adapter.recorded_requests().len(), 71);
    });
}

#[test]
fn bug08_port_panic_during_turn_reports_failed_internal_and_leaves_session_usable() {
    struct PanicOnceAdapter(AtomicUsize);

    #[async_trait]
    impl ApiAdapter for PanicOnceAdapter {
        fn format(&self) -> ApiFormat {
            ApiFormat::Responses
        }

        async fn generate(
            &self,
            _request: &PreparedRequest,
            _sink: &dyn GenerationSink,
            _cancel: CancellationToken,
        ) -> Result<GenerationOutcome> {
            if self.0.fetch_add(1, Ordering::SeqCst) == 0 {
                panic!("adapter panic");
            }
            Ok(text_outcome("ok"))
        }
    }

    struct PanicOnceCatalog(AtomicUsize);

    #[async_trait]
    impl ModelCatalogSource for PanicOnceCatalog {
        fn source_name(&self) -> &str {
            "panic-catalog"
        }

        async fn list_providers(&self) -> Result<Vec<CatalogProvider>> {
            Ok(Vec::new())
        }

        async fn resolve(&self, _query: &ModelQuery) -> Result<Vec<ResolvedModel>> {
            if self.0.fetch_add(1, Ordering::SeqCst) == 0 {
                panic!("catalog panic");
            }
            Ok(Vec::new())
        }
    }

    struct PanicOncePlan(AtomicUsize);

    #[async_trait]
    impl CompactionStrategy for PanicOncePlan {
        fn name(&self) -> &str {
            "panic-plan"
        }

        fn plan(&self, _records: &[Record], _tokens: u64, _limit: Option<u64>) -> CompactionPlan {
            if self.0.fetch_add(1, Ordering::SeqCst) == 0 {
                panic!("compaction plan panic");
            }
            CompactionPlan::None
        }

        async fn compact(
            &self,
            _input: CompactionInput,
            _cancel: CancellationToken,
        ) -> Result<CompactionResult> {
            Err(EngineError::new(ErrorCode::Internal, "unused"))
        }
    }

    async fn assert_panic_reports_failed(engine: DefaultEngine) {
        let session = engine.create_session(create_req()).await.unwrap();
        let mut stream = session.subscribe(None).await.unwrap();
        let t1 = session.submit_turn(TurnInput::text("t1")).await.unwrap();
        let (_, reason1, err1) = collect_until_turn_finished(&mut stream, t1).await;
        assert_eq!(reason1, TurnFinishReason::Failed);
        assert_eq!(err1.unwrap().code, ErrorCode::Internal);

        let t2 = session.submit_turn(TurnInput::text("t2")).await.unwrap();
        let (_, reason2, err2) = collect_until_turn_finished(&mut stream, t2).await;
        assert_eq!(reason2, TurnFinishReason::Completed);
        assert!(err2.is_none());
    }

    block_on(async {
        let engine = EngineBuilder::new(Arc::new(InMemoryStore::default()))
            .with_connection(sample_connection("conn-a", None))
            .with_api_adapter(Arc::new(PanicOnceAdapter(AtomicUsize::new(0))))
            .build()
            .unwrap();
        assert_panic_reports_failed(engine).await;

        let adapter = Arc::new(ScriptedAdapter::new());
        adapter.push_outcome(Ok(text_outcome("ok")));
        let engine = EngineBuilder::new(Arc::new(InMemoryStore::default()))
            .with_connection(sample_connection("conn-a", None))
            .with_api_adapter(adapter)
            .with_catalog(Arc::new(PanicOnceCatalog(AtomicUsize::new(0))))
            .build()
            .unwrap();
        assert_panic_reports_failed(engine).await;

        let adapter = Arc::new(ScriptedAdapter::new());
        adapter.push_outcome(Ok(text_outcome("ok")));
        let engine = EngineBuilder::new(Arc::new(InMemoryStore::default()))
            .with_connection(sample_connection("conn-a", None))
            .with_api_adapter(adapter)
            .with_compaction_strategy(Arc::new(PanicOncePlan(AtomicUsize::new(0))))
            .build()
            .unwrap();
        assert_panic_reports_failed(engine).await;
    });
}

#[test]
fn bug10_submit_turn_emits_turn_started_synchronously_before_interrupt_or_steer() {
    struct PendingAdapter;

    #[async_trait]
    impl ApiAdapter for PendingAdapter {
        fn format(&self) -> ApiFormat {
            ApiFormat::Responses
        }

        async fn generate(
            &self,
            _request: &PreparedRequest,
            _sink: &dyn GenerationSink,
            cancel: CancellationToken,
        ) -> Result<GenerationOutcome> {
            cancel.cancelled().await;
            Err(EngineError::new(ErrorCode::Cancelled, "cancelled"))
        }
    }

    async fn verify_ordering(iterations: usize) {
        let engine = EngineBuilder::new(Arc::new(InMemoryStore::default()))
            .with_connection(sample_connection("conn-a", None))
            .with_api_adapter(Arc::new(PendingAdapter))
            .build()
            .unwrap();
        let session = engine.create_session(create_req()).await.unwrap();
        let mut stream = session.subscribe(None).await.unwrap();

        for _ in 0..iterations {
            let turn_id = session.submit_turn(TurnInput::text("go")).await.unwrap();
            session.interrupt().await.unwrap();
            let (events, reason, _) = collect_until_turn_finished(&mut stream, turn_id).await;
            assert_eq!(reason, TurnFinishReason::Interrupted);
            let started_pos = events
                .iter()
                .position(
                    |e| matches!(e.event, EngineEvent::TurnStarted { turn_id: t } if t == turn_id),
                )
                .expect("TurnStarted must precede TurnFinished");
            let finished_pos = events
                .iter()
                .position(|e| matches!(e.event, EngineEvent::TurnFinished { turn_id: t, .. } if t == turn_id))
                .unwrap();
            assert!(started_pos < finished_pos);
        }

        let turn_id = session.submit_turn(TurnInput::text("go")).await.unwrap();
        session.steer(TurnInput::text("early")).await.unwrap();
        session.interrupt().await.unwrap();
        let (events, _, _) = collect_until_turn_finished(&mut stream, turn_id).await;
        let started_pos = events
            .iter()
            .position(
                |e| matches!(e.event, EngineEvent::TurnStarted { turn_id: t } if t == turn_id),
            )
            .expect("TurnStarted must exist");
        let queued_pos = events
            .iter()
            .position(
                |e| matches!(e.event, EngineEvent::SteerQueued { turn_id: t, .. } if t == turn_id),
            )
            .expect("SteerQueued must exist");
        assert!(started_pos < queued_pos);
    }

    let current = tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
        .unwrap();
    current.block_on(verify_ordering(50));

    block_on(verify_ordering(100));
}

#[test]
fn bug11_interrupt_waiting_on_writer_keeps_pending_interaction_consistent_until_turn_finished() {
    block_on(async {
        let backing = Arc::new(InMemoryStore::default());
        let (store, entered_rx, release_tx) = HookedStore::new(Arc::clone(&backing)).with_gate(
            true,
            |r| matches!(r, Record::Tool(t) if t.call.id.as_str() == "call-fast"),
        );
        let adapter = Arc::new(ScriptedAdapter::new());
        adapter.push_outcome(Ok(calls_outcome(vec![
            tool_call("call-approve", "needs_approval", json!({})),
            tool_call("call-fast", "fast", json!({})),
        ])));

        let approval_exec = Arc::new(AtomicUsize::new(0));
        let (cleanup_done_tx, cleanup_done_rx) = oneshot::channel::<()>();
        let fast = SimpleTool::new("fast", true, false, &[], |_p, _c| {
            Box::pin(async {
                Ok(ToolExecutionOutput {
                    status: ToolStatus::Succeeded,
                    content: vec![ContentPart::Text { text: "ok".into() }],
                    metadata: None,
                })
            })
        });
        let provider = DropSignalToolProvider::new(
            "needs_approval",
            false,
            true,
            cleanup_done_tx,
            vec![Arc::new(fast)],
            {
                let approval_exec = Arc::clone(&approval_exec);
                move |_p, _c| {
                    let approval_exec = Arc::clone(&approval_exec);
                    Box::pin(async move {
                        approval_exec.fetch_add(1, Ordering::SeqCst);
                        Ok(ToolExecutionOutput {
                            status: ToolStatus::Succeeded,
                            content: vec![],
                            metadata: None,
                        })
                    })
                }
            },
        );

        let engine = EngineBuilder::new(Arc::new(store) as Arc<dyn SessionStore>)
            .with_connection(sample_connection("conn-a", None))
            .with_api_adapter(Arc::clone(&adapter) as _)
            .with_approval_policy(Arc::new(StaticApprovalPolicy {
                decision: ApprovalDecision::AskInteraction,
            }))
            .with_tool_provider(Arc::new(provider))
            .build()
            .unwrap();
        let session = engine.create_session(create_req()).await.unwrap();
        let mut stream = session.subscribe(None).await.unwrap();
        let turn_id = session.submit_turn(TurnInput::text("go")).await.unwrap();

        let (interaction_id, mut last_seq) = loop {
            let env = next_event(&mut stream).await.unwrap();
            let seq = env.seq;
            if let EngineEvent::InteractionRequested { request } = env.event {
                break (request.id, seq);
            }
        };
        wait_signal("fast tool append entered", entered_rx).await;
        let before = session.snapshot().await.unwrap();
        last_seq = last_seq.max(before.seq);
        assert_eq!(before.pending_interactions.len(), 1);

        let mut interrupt_fut = Box::pin(session.interrupt());
        let first_poll =
            std::future::poll_fn(|cx| Poll::Ready(interrupt_fut.as_mut().poll(cx))).await;
        assert!(first_poll.is_pending());

        wait_signal("interaction cleanup finished", cleanup_done_rx).await;

        let during = session.snapshot().await.unwrap();
        assert_eq!(during.seq, last_seq);
        assert_eq!(during.active_turn, Some(turn_id));
        assert_eq!(during.pending_interactions.len(), 1);
        assert_eq!(during.pending_interactions[0].id, interaction_id);

        let reply_err = session
            .reply_interaction(
                interaction_id,
                InteractionResponse::ToolApproval(ToolApprovalDecision::Approve),
            )
            .await
            .unwrap_err();
        assert_eq!(reply_err.code, ErrorCode::InvalidState);

        let still_during = session.snapshot().await.unwrap();
        assert_eq!(still_during.seq, last_seq);
        assert_eq!(still_during.pending_interactions.len(), 1);

        let _ = release_tx.send(());
        interrupt_fut.await.unwrap();
        let (events, reason, _) = collect_until_turn_finished(&mut stream, turn_id).await;
        assert_eq!(reason, TurnFinishReason::Interrupted);
        assert!(
            !events
                .iter()
                .any(|e| matches!(e.event, EngineEvent::InteractionResolved { .. }))
        );
        let after = session.snapshot().await.unwrap();
        assert!(after.seq > last_seq);
        assert_eq!(after.active_turn, None);
        assert!(after.pending_interactions.is_empty());
        assert_eq!(
            session
                .reply_interaction(
                    interaction_id,
                    InteractionResponse::ToolApproval(ToolApprovalDecision::Approve),
                )
                .await
                .unwrap_err()
                .code,
            ErrorCode::NotFound
        );
        assert_eq!(approval_exec.load(Ordering::SeqCst), 0);
    });
}

#[test]
fn bug09_dropped_close_while_writer_busy_preserves_running_turn_and_pending_shell_spawn() {
    struct GatedBackgroundCompaction {
        planned_boundary: Mutex<Option<CompactionBoundary>>,
        bg_entered: Mutex<Option<oneshot::Sender<CancellationToken>>>,
        bg_release: Mutex<Option<oneshot::Receiver<()>>>,
        compact_calls: AtomicUsize,
    }

    #[async_trait]
    impl CompactionStrategy for GatedBackgroundCompaction {
        fn name(&self) -> &str {
            "gated-bg"
        }

        fn plan(&self, records: &[Record], _tokens: u64, _limit: Option<u64>) -> CompactionPlan {
            if records.iter().any(|r| matches!(r, Record::Compaction(_))) {
                return CompactionPlan::None;
            }
            let mut planned = self.planned_boundary.lock().unwrap();
            match planned.as_ref() {
                None => {
                    let boundary = CompactionBoundary {
                        covered_record_count: records.len(),
                        fingerprint: None,
                    };
                    *planned = Some(boundary.clone());
                    CompactionPlan::PrepareBackground { boundary }
                }
                Some(boundary) => CompactionPlan::CompactNow {
                    boundary: boundary.clone(),
                },
            }
        }

        async fn compact(
            &self,
            input: CompactionInput,
            cancel: CancellationToken,
        ) -> Result<CompactionResult> {
            self.compact_calls.fetch_add(1, Ordering::SeqCst);
            let entered_tx = self.bg_entered.lock().unwrap().take();
            if let Some(tx) = entered_tx {
                let _ = tx.send(cancel.clone());
            }
            let release_rx = self.bg_release.lock().unwrap().take();
            if let Some(rx) = release_rx {
                let mut rel = std::pin::pin!(rx);
                let mut can = std::pin::pin!(cancel.cancelled());
                let cancelled = std::future::poll_fn(|cx| {
                    if can.as_mut().poll(cx).is_ready() {
                        return Poll::Ready(true);
                    }
                    if rel.as_mut().poll(cx).is_ready() {
                        return Poll::Ready(false);
                    }
                    Poll::Pending
                })
                .await;
                if cancelled {
                    return Err(EngineError::new(
                        ErrorCode::Cancelled,
                        "background compaction cancelled",
                    ));
                }
            }
            Ok(CompactionResult {
                summary: "bg-survived".into(),
                boundary: input.boundary,
                usage: None,
                wait_duration_ms: 0,
                completed_in_background: true,
            })
        }
    }

    block_on(async {
        let backing = Arc::new(InMemoryStore::default());
        let (store, gate_entered, gate_release) = HookedStore::new(Arc::clone(&backing)).with_gate(
            false,
            |r| matches!(r, Record::Shell(s) if s.command == "writer-holder"),
        );
        let env = Arc::new(ScriptedEnv::new());
        let adapter = Arc::new(ScriptedAdapter::new());
        adapter.push_outcome(Ok(calls_outcome(vec![tool_call(
            "c-approve",
            "needs_approval",
            json!({}),
        )])));
        adapter.push_outcome(Ok(text_outcome("survived-dropped-close")));

        let approval_exec = Arc::new(AtomicUsize::new(0));
        let needs_approval = SimpleTool::new("needs_approval", false, true, &[], {
            let approval_exec = Arc::clone(&approval_exec);
            move |_p, _c| {
                let approval_exec = Arc::clone(&approval_exec);
                Box::pin(async move {
                    approval_exec.fetch_add(1, Ordering::SeqCst);
                    Ok(ToolExecutionOutput {
                        status: ToolStatus::Succeeded,
                        content: vec![ContentPart::Text {
                            text: "approved".into(),
                        }],
                        metadata: None,
                    })
                })
            }
        });

        let (bg_entered_tx, bg_entered_rx) = oneshot::channel();
        let (bg_release_tx, bg_release_rx) = oneshot::channel();
        let compaction = Arc::new(GatedBackgroundCompaction {
            planned_boundary: Mutex::new(None),
            bg_entered: Mutex::new(Some(bg_entered_tx)),
            bg_release: Mutex::new(Some(bg_release_rx)),
            compact_calls: AtomicUsize::new(0),
        });

        let engine = Arc::new(
            EngineBuilder::new(Arc::new(store) as Arc<dyn SessionStore>)
                .with_clock(Arc::new(StepClock::new(1_000)))
                .with_execution_environment(Arc::clone(&env) as _)
                .with_connection(sample_connection("conn-a", None))
                .with_api_adapter(Arc::clone(&adapter) as _)
                .with_approval_policy(Arc::new(StaticApprovalPolicy {
                    decision: ApprovalDecision::AskInteraction,
                }))
                .with_tool_provider(Arc::new(StaticToolProvider::new(vec![Arc::new(
                    needs_approval,
                )])))
                .with_compaction_strategy(Arc::clone(&compaction) as _)
                .build()
                .unwrap(),
        );
        let session = engine.create_session(create_req()).await.unwrap();
        let session_id = session.id();
        let mut stream = session.subscribe(None).await.unwrap();

        let mut holder = env.push_ready();
        let _holder_id = session
            .exec_shell(shell_req("writer-holder"))
            .await
            .unwrap();

        let turn_id = session.submit_turn(TurnInput::text("slow")).await.unwrap();
        let bg_cancel = wait_signal("background compaction entered", bg_entered_rx).await;

        let interaction_id = loop {
            let env = next_event(&mut stream).await.unwrap();
            if let EngineEvent::InteractionRequested { request } = env.event {
                assert!(matches!(request.kind, InteractionKind::ToolApproval { .. }));
                break request.id;
            }
        };

        holder.close_output();
        holder.finish_ok();
        wait_signal("holder append entered", gate_entered).await;

        let (spawn_entered, spawn_release, mut spawn_ctrl) = env.push_gated();
        let spawn_task = tokio::spawn({
            let session = Arc::clone(&session);
            async move { session.exec_shell(shell_req("pending-spawn")).await }
        });
        let spawn_cancel = wait_signal("spawn entered", spawn_entered).await;

        {
            let mut close_fut = Box::pin(engine.close_session(session_id));
            let first_poll =
                std::future::poll_fn(|cx| Poll::Ready(close_fut.as_mut().poll(cx))).await;
            assert!(first_poll.is_pending());
        }

        assert!(!spawn_cancel.is_cancelled());
        assert!(!bg_cancel.is_cancelled());
        let snap_mid = session.snapshot().await.unwrap();
        assert_eq!(snap_mid.active_turn, Some(turn_id));
        assert_eq!(snap_mid.pending_interactions.len(), 1);
        assert_eq!(snap_mid.pending_interactions[0].id, interaction_id);
        assert!(matches!(
            snap_mid.pending_interactions[0].kind,
            InteractionKind::ToolApproval { .. }
        ));

        let _ = spawn_release.send(());
        let pending_id = wait_join("pending spawn", spawn_task).await.unwrap();
        spawn_ctrl.close_output();
        spawn_ctrl.finish_ok();

        let _ = gate_release.send(());
        let _ = bg_release_tx.send(());
        session
            .reply_interaction(
                interaction_id,
                InteractionResponse::ToolApproval(ToolApprovalDecision::Approve),
            )
            .await
            .unwrap();

        let (turn_events, reason, err) = collect_until_turn_finished(&mut stream, turn_id).await;
        assert_eq!(reason, TurnFinishReason::Completed);
        assert!(err.is_none());
        assert_eq!(approval_exec.load(Ordering::SeqCst), 1);
        assert_eq!(compaction.compact_calls.load(Ordering::SeqCst), 1);
        let snap_after = session.snapshot().await.unwrap();
        assert!(snap_after.records.iter().any(|r| matches!(
            r,
            Record::Compaction(c) if c.summary == "bg-survived" && c.completed_in_background
        )));

        let saw_pending_finished = turn_events.iter().any(|e| {
            matches!(
                &e.event,
                EngineEvent::ShellFinished { execution } if execution.execution_id == pending_id
            )
        });
        if !saw_pending_finished {
            let _ = collect_until_shell_finished(&mut stream, &pending_id).await;
        }

        engine.close_session(session_id).await.unwrap();
    });
}

#[test]
fn bug09_dropped_close_while_writer_busy_preserves_manual_compaction() {
    struct GatedManualCompaction {
        entered: Mutex<Option<oneshot::Sender<CancellationToken>>>,
        release: Mutex<Option<oneshot::Receiver<()>>>,
    }

    #[async_trait]
    impl CompactionStrategy for GatedManualCompaction {
        fn name(&self) -> &str {
            "gated-manual"
        }

        fn plan(&self, _records: &[Record], _tokens: u64, _limit: Option<u64>) -> CompactionPlan {
            CompactionPlan::None
        }

        async fn compact(
            &self,
            input: CompactionInput,
            cancel: CancellationToken,
        ) -> Result<CompactionResult> {
            if let Some(tx) = self.entered.lock().unwrap().take() {
                let _ = tx.send(cancel.clone());
            }
            let rx = self.release.lock().unwrap().take();
            if let Some(rx) = rx {
                let mut rel = std::pin::pin!(rx);
                let mut can = std::pin::pin!(cancel.cancelled());
                let cancelled = std::future::poll_fn(|cx| {
                    if can.as_mut().poll(cx).is_ready() {
                        return Poll::Ready(true);
                    }
                    if rel.as_mut().poll(cx).is_ready() {
                        return Poll::Ready(false);
                    }
                    Poll::Pending
                })
                .await;
                if cancelled {
                    return Err(EngineError::new(
                        ErrorCode::Cancelled,
                        "manual compaction cancelled",
                    ));
                }
            }
            Ok(CompactionResult {
                summary: "manual-survived".into(),
                boundary: input.boundary,
                usage: None,
                wait_duration_ms: 0,
                completed_in_background: false,
            })
        }
    }

    block_on(async {
        let backing = Arc::new(InMemoryStore::default());
        let (store, gate_entered, gate_release) = HookedStore::new(Arc::clone(&backing)).with_gate(
            false,
            |r| matches!(r, Record::Shell(s) if s.command == "writer-holder"),
        );
        let env = Arc::new(ScriptedEnv::new());
        let adapter = Arc::new(ScriptedAdapter::new());
        adapter.push_outcome(Ok(text_outcome("first")));
        let (entered_tx, entered_rx) = oneshot::channel();
        let (release_tx, release_rx) = oneshot::channel();
        let strategy = Arc::new(GatedManualCompaction {
            entered: Mutex::new(Some(entered_tx)),
            release: Mutex::new(Some(release_rx)),
        });
        let engine = Arc::new(
            EngineBuilder::new(Arc::new(store) as Arc<dyn SessionStore>)
                .with_clock(Arc::new(StepClock::new(1_000)))
                .with_execution_environment(Arc::clone(&env) as _)
                .with_connection(sample_connection("conn-a", None))
                .with_api_adapter(Arc::clone(&adapter) as _)
                .with_compaction_strategy(Arc::clone(&strategy) as _)
                .build()
                .unwrap(),
        );
        let session = engine.create_session(create_req()).await.unwrap();
        let session_id = session.id();
        let mut stream = session.subscribe(None).await.unwrap();
        let t1 = session.submit_turn(TurnInput::text("hello")).await.unwrap();
        let (_, reason, _) = collect_until_turn_finished(&mut stream, t1).await;
        assert_eq!(reason, TurnFinishReason::Completed);

        let compact_task = tokio::spawn({
            let session = Arc::clone(&session);
            async move { session.compact().await }
        });
        let compact_cancel = wait_signal("manual compaction entered", entered_rx).await;

        let mut holder = env.push_ready();
        let _holder_id = session
            .exec_shell(shell_req("writer-holder"))
            .await
            .unwrap();
        holder.close_output();
        holder.finish_ok();
        wait_signal("holder append entered", gate_entered).await;

        {
            let mut close_fut = Box::pin(engine.close_session(session_id));
            let first_poll =
                std::future::poll_fn(|cx| Poll::Ready(close_fut.as_mut().poll(cx))).await;
            assert!(first_poll.is_pending());
        }
        assert!(!compact_cancel.is_cancelled());

        let _ = gate_release.send(());
        let _ = release_tx.send(());
        wait_join("manual compaction", compact_task)
            .await
            .expect("manual compaction must survive a dropped close");
        let snap = session.snapshot().await.unwrap();
        assert!(snap.records.iter().any(|r| matches!(
            r,
            Record::Compaction(c) if c.summary == "manual-survived"
        )));
        assert!(backing.stored_records(session_id).iter().any(|r| matches!(
            r,
            Record::Compaction(c) if c.summary == "manual-survived"
        )));
        engine.close_session(session_id).await.unwrap();
    });
}

#[test]
fn bug09_spawn_completing_while_close_pending_then_dropped_is_accepted() {
    block_on(async {
        let backing = Arc::new(InMemoryStore::default());
        let (store, gate_entered, gate_release) = HookedStore::new(Arc::clone(&backing)).with_gate(
            false,
            |r| matches!(r, Record::Shell(s) if s.command == "writer-holder"),
        );
        let env = Arc::new(ScriptedEnv::new());
        let engine = Arc::new(
            EngineBuilder::new(Arc::new(store) as Arc<dyn SessionStore>)
                .with_clock(Arc::new(StepClock::new(1_000)))
                .with_execution_environment(Arc::clone(&env) as _)
                .with_connection(sample_connection("conn-a", None))
                .with_api_adapter(Arc::new(ScriptedAdapter::new()) as _)
                .build()
                .unwrap(),
        );
        let session = engine.create_session(create_req()).await.unwrap();
        let session_id = session.id();
        let mut stream = session.subscribe(None).await.unwrap();

        let mut holder = env.push_ready();
        let _holder_id = session
            .exec_shell(shell_req("writer-holder"))
            .await
            .unwrap();
        holder.close_output();
        holder.finish_ok();
        wait_signal("holder append entered", gate_entered).await;

        let (spawn_entered, spawn_release, mut spawn_ctrl) = env.push_gated();
        let spawn_task = tokio::spawn({
            let session = Arc::clone(&session);
            async move { session.exec_shell(shell_req("pending-spawn")).await }
        });
        let spawn_cancel = wait_signal("spawn entered", spawn_entered).await;

        let mut close_fut = Box::pin(engine.close_session(session_id));
        let first_poll = std::future::poll_fn(|cx| Poll::Ready(close_fut.as_mut().poll(cx))).await;
        assert!(first_poll.is_pending());

        let _ = spawn_release.send(());
        let spawn_result = wait_join("pending spawn", spawn_task).await;
        drop(close_fut);

        assert!(!spawn_cancel.is_cancelled());
        let pending_id =
            spawn_result.expect("spawn completing during a pending close must be accepted");
        spawn_ctrl.close_output();
        spawn_ctrl.finish_ok();
        let _ = gate_release.send(());
        let _ = collect_until_shell_finished(&mut stream, &pending_id).await;
        engine.close_session(session_id).await.unwrap();
    });
}

#[test]
fn bug01_shell_exit_racing_close_never_emits_succeeded_without_persisting_record() {
    block_on(async {
        let backing = Arc::new(InMemoryStore::default());
        let (store, gate_entered, gate_release) = HookedStore::new(Arc::clone(&backing)).with_gate(
            false,
            |r| matches!(r, Record::Shell(s) if s.command == "writer-holder"),
        );
        let clock = Arc::new(StepClock::new(1_000));
        let env = Arc::new(ScriptedEnv::new());
        let engine = EngineBuilder::new(Arc::new(store) as Arc<dyn SessionStore>)
            .with_clock(Arc::clone(&clock) as _)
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
        let session_id = session.id();
        let mut stream = session.subscribe(None).await.unwrap();

        let mut holder = env.push_ready();
        let holder_id = session
            .exec_shell(shell_req("writer-holder"))
            .await
            .unwrap();
        let mut target = env.push_ready();
        let target_id = session.exec_shell(shell_req("target")).await.unwrap();
        let _ = collect_until_process_status(&mut stream, &target_id, ProcessStatus::Running).await;

        holder.close_output();
        holder.finish_ok();
        wait_signal("holder append entered", gate_entered).await;

        let mut close_fut = Box::pin(engine.close_session(session_id));
        let first_poll = std::future::poll_fn(|cx| Poll::Ready(close_fut.as_mut().poll(cx))).await;
        assert!(first_poll.is_pending());

        let clock_before_target_exit = clock.current();
        target.close_output();
        target.finish_ok();
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        while clock.current() == clock_before_target_exit {
            assert!(
                tokio::time::Instant::now() < deadline,
                "target shell did not reach post-exit writer wait"
            );
            tokio::task::yield_now().await;
        }
        tokio::task::yield_now().await;

        let _ = gate_release.send(());
        close_fut.await.unwrap();

        let mut remaining = Vec::new();
        while let Some(env) = next_event(&mut stream).await {
            remaining.push(env);
        }
        let emitted_target_succeeded = remaining.iter().any(|e| {
            matches!(
                &e.event,
                EngineEvent::ProcessUpdated { snapshot }
                    if snapshot.execution_id == target_id
                        && snapshot.status == ProcessStatus::Succeeded
            )
        });
        let persisted_target = backing
            .stored_records(session_id)
            .iter()
            .any(|r| matches!(r, Record::Shell(s) if s.execution_id == target_id));
        let persisted_holder = backing
            .stored_records(session_id)
            .iter()
            .any(|r| matches!(r, Record::Shell(s) if s.execution_id == holder_id));
        assert!(persisted_holder);
        assert_eq!(emitted_target_succeeded, persisted_target);
        assert!(!emitted_target_succeeded);

        let backing2 = Arc::new(InMemoryStore::default());
        let env2 = Arc::new(ScriptedEnv::new());
        let engine2 = EngineBuilder::new(Arc::clone(&backing2) as Arc<dyn SessionStore>)
            .with_clock(Arc::new(StepClock::new(2_000)))
            .with_execution_environment(Arc::clone(&env2) as _)
            .build()
            .unwrap();
        let session2 = engine2
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig::default(),
            })
            .await
            .unwrap();
        let sid2 = session2.id();
        let mut stream2 = session2.subscribe(None).await.unwrap();
        let mut cmd2 = env2.push_ready();
        let id2 = session2
            .exec_shell(shell_req("win-before-close"))
            .await
            .unwrap();
        cmd2.close_output();
        cmd2.finish_ok();
        let _ = collect_until_shell_finished(&mut stream2, &id2).await;
        drop(stream2);
        engine2.close_session(sid2).await.unwrap();
        let resumed2 = engine2.resume_session(sid2).await.unwrap();
        assert!(resumed2.snapshot().await.unwrap().records.iter().any(|r| {
            matches!(r, Record::Shell(s) if s.execution_id == id2 && s.status == ToolStatus::Succeeded)
        }));
    });
}

#[test]
fn bug21_shell_monitor_panic_emits_terminal_unknown_snapshot_and_warning() {
    struct PanicHandle {
        panic_in_wait: bool,
        release: Option<oneshot::Receiver<()>>,
        stream_release: Option<oneshot::Receiver<()>>,
    }

    struct PanicStream(Option<oneshot::Receiver<()>>);

    impl Stream for PanicStream {
        type Item = CommandOutputChunk;

        fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
            if let Some(rx) = self.0.as_mut() {
                match Pin::new(rx).poll(cx) {
                    Poll::Pending => return Poll::Pending,
                    Poll::Ready(_) => {}
                }
            }
            panic!("output stream panic");
        }
    }

    #[async_trait]
    impl CommandHandle for PanicHandle {
        fn output(&mut self) -> Option<BoxOutputStream> {
            self.stream_release
                .take()
                .map(|rx| Box::pin(PanicStream(Some(rx))) as BoxOutputStream)
        }

        async fn wait(&mut self) -> Result<ExecExitStatus> {
            if self.panic_in_wait {
                if let Some(rx) = self.release.take() {
                    let _ = rx.await;
                }
                panic!("wait panic");
            }
            std::future::pending().await
        }

        async fn kill(&mut self) -> Result<()> {
            Ok(())
        }
    }

    struct PanicRunner(Mutex<VecDeque<PanicHandle>>);

    #[async_trait]
    impl CommandRunner for PanicRunner {
        async fn spawn(
            &self,
            _spec: CommandSpec,
            _cancel: CancellationToken,
        ) -> Result<Box<dyn CommandHandle>> {
            Ok(Box::new(self.0.lock().unwrap().pop_front().unwrap()))
        }
    }

    struct PanicEnv(PanicRunner);

    impl ExecutionEnvironment for PanicEnv {
        fn kind(&self) -> &str {
            "panic-env"
        }

        fn fs(&self) -> &dyn FileSystem {
            NoopExecutionEnvironment.fs()
        }

        fn commands(&self) -> &dyn CommandRunner {
            &self.0
        }
    }

    block_on(async {
        for panic_in_wait in [true, false] {
            let (release_tx, release_rx) = oneshot::channel();
            let handle = if panic_in_wait {
                PanicHandle {
                    panic_in_wait: true,
                    release: Some(release_rx),
                    stream_release: None,
                }
            } else {
                PanicHandle {
                    panic_in_wait: false,
                    release: None,
                    stream_release: Some(release_rx),
                }
            };
            let env = Arc::new(PanicEnv(PanicRunner(Mutex::new(VecDeque::from([handle])))));
            let engine = EngineBuilder::new(Arc::new(InMemoryStore::default()))
                .with_clock(Arc::new(StepClock::new(2_000)))
                .with_execution_environment(env)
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
            let id = session.exec_shell(shell_req("panic-proc")).await.unwrap();
            let _ = collect_until_process_status(&mut stream, &id, ProcessStatus::Running).await;

            let _ = release_tx.send(());

            let mut saw_terminal_unknown = false;
            let mut saw_internal_warning = false;
            while !(saw_terminal_unknown && saw_internal_warning) {
                let env = next_event(&mut stream).await.unwrap();
                match env.event {
                    EngineEvent::ProcessUpdated { snapshot }
                        if snapshot.execution_id == id
                            && snapshot.status == ProcessStatus::Unknown
                            && snapshot.finished_at_ms.is_some() =>
                    {
                        saw_terminal_unknown = true;
                    }
                    EngineEvent::Warning { error } if error.code == ErrorCode::Internal => {
                        saw_internal_warning = true;
                    }
                    _ => {}
                }
            }
            assert!(session.list_processes().await.unwrap().is_empty());
            assert!(
                session
                    .snapshot()
                    .await
                    .unwrap()
                    .active_processes
                    .is_empty()
            );
            engine.close_session(session.id()).await.unwrap();
        }
    });
}

#[test]
fn bug16_resume_reconciles_updated_at_ms_and_writes_back_stale_store_metadata() {
    block_on(async {
        let backing = Arc::new(InMemoryStore::default());
        let fail_metadata = Arc::new(AtomicBool::new(true));
        let store = Arc::new(
            HookedStore::new(Arc::clone(&backing)).with_fail_metadata(Arc::clone(&fail_metadata)),
        );
        let adapter = Arc::new(ScriptedAdapter::new());
        adapter.push_outcome(Ok(text_outcome("a1")));

        let engine = EngineBuilder::new(store as Arc<dyn SessionStore>)
            .with_connection(sample_connection("conn-a", None))
            .with_api_adapter(adapter)
            .with_clock(Arc::new(StepClock::new(1_000)))
            .build()
            .unwrap();
        let session = engine.create_session(create_req()).await.unwrap();
        let sid = session.id();
        let mut stream = session.subscribe(None).await.unwrap();
        let t1 = session.submit_turn(TurnInput::text("u1")).await.unwrap();
        let (_, r1, _) = collect_until_turn_finished(&mut stream, t1).await;
        assert_eq!(r1, TurnFinishReason::Completed);
        let live_meta = session.snapshot().await.unwrap().metadata;
        assert!(live_meta.updated_at_ms > 1_000);
        assert_eq!(live_meta.message_count, 2);

        drop(stream);
        engine.close_session(sid).await.unwrap();

        let resumed_while_failing = engine.resume_session(sid).await.unwrap();
        let snap_while_failing = resumed_while_failing.snapshot().await.unwrap();
        assert_eq!(
            snap_while_failing.metadata.updated_at_ms,
            live_meta.updated_at_ms
        );
        assert_eq!(snap_while_failing.metadata.message_count, 2);
        let mut warn_stream = resumed_while_failing.subscribe(None).await.unwrap();
        let warn_env = next_event(&mut warn_stream).await.unwrap();
        assert!(matches!(
            warn_env.event,
            EngineEvent::Warning { error } if error.code == ErrorCode::StorageFailure
        ));
        drop(warn_stream);
        engine.close_session(sid).await.unwrap();

        fail_metadata.store(false, Ordering::SeqCst);
        let resumed_repaired = engine.resume_session(sid).await.unwrap();
        let snap_repaired = resumed_repaired.snapshot().await.unwrap();
        assert_eq!(
            snap_repaired.metadata.updated_at_ms,
            live_meta.updated_at_ms
        );
        assert_eq!(snap_repaired.metadata.message_count, 2);
        let listed = engine
            .list_sessions(SessionFilter::default())
            .await
            .unwrap();
        assert_eq!(listed[0].updated_at_ms, live_meta.updated_at_ms);
        assert_eq!(listed[0].message_count, 2);
    });
}

#[test]
fn bug17_panicking_observer_does_not_halt_sibling_or_global_delivery() {
    struct PanicOnceObserver {
        trigger: fn(&EngineEvent) -> bool,
        fired: AtomicBool,
    }

    #[async_trait]
    impl SessionObserver for PanicOnceObserver {
        fn name(&self) -> &str {
            "panic-once"
        }

        async fn on_event(&self, envelope: &EventEnvelope) {
            if (self.trigger)(&envelope.event) && !self.fired.swap(true, Ordering::SeqCst) {
                panic!("observer panic at seq {}", envelope.seq);
            }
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
            "recorder"
        }

        async fn on_event(&self, envelope: &EventEnvelope) {
            self.events.lock().unwrap().push(envelope.clone());
        }
    }

    struct FailingFlowHandle;

    #[async_trait]
    impl OAuthFlowHandle for FailingFlowHandle {
        fn auth_url(&self) -> &str {
            "https://auth.invalid/start"
        }

        fn user_code(&self) -> Option<&str> {
            None
        }

        async fn wait_for_completion(
            &mut self,
            _cancel: CancellationToken,
        ) -> Result<(OAuthCredentials, Option<AuthIdentity>)> {
            Err(EngineError::new(ErrorCode::PermissionDenied, "denied"))
        }
    }

    struct TestOAuthProvider {
        id: ProviderId,
        methods: Vec<OAuthMethod>,
    }

    #[async_trait]
    impl OAuthProvider for TestOAuthProvider {
        fn id(&self) -> &ProviderId {
            &self.id
        }

        fn display_name(&self) -> &str {
            "test-oauth"
        }

        fn supported_methods(&self) -> &[OAuthMethod] {
            &self.methods
        }

        async fn start_flow(
            &self,
            _method: OAuthMethod,
            _cancel: CancellationToken,
        ) -> Result<Box<dyn OAuthFlowHandle>> {
            Ok(Box::new(FailingFlowHandle))
        }

        async fn refresh(
            &self,
            _current: &OAuthCredentials,
            _cancel: CancellationToken,
        ) -> Result<OAuthCredentials> {
            Err(EngineError::new(ErrorCode::UnsupportedCapability, "unused"))
        }

        fn auth_headers(&self, _credentials: &OAuthCredentials) -> Result<Vec<AuthHeader>> {
            Ok(Vec::new())
        }

        async fn fetch_identity(
            &self,
            _credentials: &OAuthCredentials,
            _cancel: CancellationToken,
        ) -> Result<Option<AuthIdentity>> {
            Ok(None)
        }

        async fn discover_models(
            &self,
            _credentials: &OAuthCredentials,
            _cancel: CancellationToken,
        ) -> Result<Option<Vec<CatalogModel>>> {
            Ok(None)
        }
    }

    struct NoopCredStore;

    #[async_trait]
    impl CredentialStore for NoopCredStore {
        async fn get(&self, _key: &str) -> Result<Option<Credential>> {
            Ok(None)
        }

        async fn set(&self, _key: &str, _credential: &Credential) -> Result<()> {
            Ok(())
        }

        async fn delete(&self, _key: &str) -> Result<bool> {
            Ok(false)
        }

        async fn list_keys(&self) -> Result<Vec<String>> {
            Ok(Vec::new())
        }
    }

    block_on(async {
        let provider_id = ProviderId::parse("oauth-p").unwrap();
        let adapter = Arc::new(ScriptedAdapter::new());
        adapter.push_outcome(Ok(text_outcome("a1")));
        adapter.push_outcome(Ok(text_outcome("a2")));

        let session_panicker = Arc::new(PanicOnceObserver {
            trigger: |e| matches!(e, EngineEvent::TurnStarted { .. }),
            fired: AtomicBool::new(false),
        });
        let global_panicker = Arc::new(PanicOnceObserver {
            trigger: |e| matches!(e, EngineEvent::AuthFlow(AuthFlowEvent::Started { .. })),
            fired: AtomicBool::new(false),
        });
        let recorder = Arc::new(RecordingObserver::default());

        let engine = EngineBuilder::new(Arc::new(InMemoryStore::default()))
            .with_connection(sample_connection("conn-a", Some("oauth-p")))
            .with_api_adapter(adapter)
            .with_oauth_provider(Arc::new(TestOAuthProvider {
                id: provider_id.clone(),
                methods: vec![OAuthMethod::BrowserPkce],
            }))
            .with_credential_store(Arc::new(NoopCredStore))
            .with_observer(Arc::clone(&session_panicker) as _)
            .with_observer(Arc::clone(&global_panicker) as _)
            .with_observer(Arc::clone(&recorder) as _)
            .build()
            .unwrap();

        let session = engine.create_session(create_req()).await.unwrap();
        let sid = session.id();
        let mut stream = session.subscribe(None).await.unwrap();
        let t1 = session.submit_turn(TurnInput::text("u1")).await.unwrap();
        let (_, r1, _) = collect_until_turn_finished(&mut stream, t1).await;
        assert_eq!(r1, TurnFinishReason::Completed);
        let t2 = session.submit_turn(TurnInput::text("u2")).await.unwrap();
        let (ev2, r2, _) = collect_until_turn_finished(&mut stream, t2).await;
        assert_eq!(r2, TurnFinishReason::Completed);
        let last_session_seq = ev2.last().unwrap().seq;
        engine.close_session(sid).await.unwrap();

        let session_seen: Vec<u64> = recorder
            .events()
            .iter()
            .filter(|e| e.session_id == Some(sid))
            .map(|e| e.seq)
            .collect();
        assert_eq!(session_seen, (1..=last_session_seq).collect::<Vec<_>>());

        let mut global_stream = engine.subscribe(None).await.unwrap();
        engine.start_auth_flow(&provider_id, None).await.unwrap();
        let mut global_seqs = Vec::new();
        loop {
            let env = next_event(&mut global_stream).await.unwrap();
            global_seqs.push(env.seq);
            if matches!(
                env.event,
                EngineEvent::AuthFlow(AuthFlowEvent::Failed { .. })
            ) {
                break;
            }
        }
        assert_eq!(global_seqs.len(), 2);

        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        loop {
            let seen_global: Vec<u64> = recorder
                .events()
                .iter()
                .filter(|e| e.session_id.is_none())
                .map(|e| e.seq)
                .collect();
            if seen_global.len() >= global_seqs.len() {
                assert_eq!(seen_global, global_seqs);
                break;
            }
            assert!(
                tokio::time::Instant::now() < deadline,
                "global observer missed events: saw {seen_global:?}, expected {global_seqs:?}"
            );
            tokio::task::yield_now().await;
        }
    });
}

#[test]
fn bug18_engine_builder_rejects_oversized_event_buffer_capacity_before_runtime() {
    block_on(async {
        for oversized in [tokio::sync::Semaphore::MAX_PERMITS + 1, usize::MAX] {
            let err = EngineBuilder::new(Arc::new(InMemoryStore::default()))
                .with_config(EngineConfig {
                    event_buffer_capacity: oversized,
                    ..Default::default()
                })
                .build()
                .err()
                .expect("oversized event_buffer_capacity must fail build");
            assert_eq!(err.code, ErrorCode::InvalidConfiguration);
            assert_eq!(
                err.details.get("field"),
                Some(&json!("event_buffer_capacity"))
            );
        }

        let engine = EngineBuilder::new(Arc::new(InMemoryStore::default()))
            .with_config(EngineConfig {
                event_buffer_capacity: tokio::sync::Semaphore::MAX_PERMITS,
                ..Default::default()
            })
            .build()
            .unwrap();
        let _global = engine.subscribe(None).await.unwrap();
        let session = engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig::default(),
            })
            .await
            .unwrap();
        let _stream = session.subscribe(None).await.unwrap();
        engine.close_session(session.id()).await.unwrap();
    });
}
