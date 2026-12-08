use std::collections::{HashMap, HashSet, VecDeque};
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use mewmal_core::{
    ApiFormat, AssistantPart, CallId, ConnectionId, ContentPart, CreateSessionRequest, EngineError,
    EngineEvent, ErrorCode, InteractionKind, InteractionResponse, ModelId, Record, RequestOptions,
    ResponseStatus, Result, SessionConfig, SessionHeader, SessionId, SessionMetadata,
    ShellCommandRequest, ToolApprovalDecision, ToolApprovalPreview, ToolCall, ToolStatus,
    TurnFinishReason, TurnInput,
    ports::{
        ApiAdapter, ApprovalContext, ApprovalDecision, ApprovalPolicy, BoxOutputStream,
        CommandHandle, CommandRunner, CommandSpec, CompactionInput, CompactionPlan,
        CompactionResult, CompactionStrategy, DirEntry, Engine, ExecExitStatus,
        ExecutionEnvironment, FileMetadata, FileSystem, GenerationOutcome, GenerationSink,
        InputPart, InstructionEntry, InstructionProvider, InstructionScope, PreparedRequest,
        PreparedToolCall, ReplacementResult, SessionFilter, SessionStore, SessionSummary,
        SessionWriter, Tool, ToolContext, ToolDefinition, ToolExecutionOutput, ToolOutputSink,
        ToolProvider,
    },
};
use mewmal_engine::{Clock, ConnectionProfile, EngineBuilder};
use serde_json::{Map, json};
use tokio::sync::{Barrier, oneshot};
use tokio_util::sync::CancellationToken;

fn block_on<F: Future>(future: F) -> F::Output {
    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(future)
}

struct StepClock(AtomicU64);

impl StepClock {
    fn new(start: u64) -> Self {
        Self(AtomicU64::new(start))
    }
}

impl Clock for StepClock {
    fn now_ms(&self) -> u64 {
        self.0.fetch_add(1, Ordering::SeqCst)
    }
}

fn sample_connection(id: &str) -> ConnectionProfile {
    ConnectionProfile {
        id: ConnectionId::parse(id).unwrap(),
        provider_id: None,
        default_api_format: ApiFormat::Responses,
        auto_api_format: false,
    }
}

fn sample_selection(conn: &str, model: &str) -> mewmal_core::ModelSelection {
    mewmal_core::ModelSelection {
        connection_id: ConnectionId::parse(conn).unwrap(),
        model_id: ModelId::parse(model).unwrap(),
        options: RequestOptions::default(),
    }
}

#[derive(Clone)]
struct StoredEntry {
    header: SessionHeader,
    metadata: SessionMetadata,
    records: Vec<Record>,
}

struct ExclusiveLockStore {
    sessions: Arc<Mutex<HashMap<SessionId, StoredEntry>>>,
    locked: Arc<Mutex<HashSet<SessionId>>>,
    writer_drops: Arc<AtomicUsize>,
    create_calls: Arc<AtomicUsize>,
    append_calls: Arc<AtomicUsize>,
    metadata_calls: Arc<AtomicUsize>,
    fail_create: Arc<AtomicBool>,
    fail_delete: Arc<AtomicBool>,
    fail_flush: Arc<AtomicBool>,
    panic_flush: Arc<AtomicBool>,
    fail_tool_append: Arc<AtomicBool>,
    create_gate_entered: Arc<Mutex<Option<oneshot::Sender<SessionId>>>>,
    create_gate_release: Arc<Mutex<Option<oneshot::Receiver<()>>>>,
    delete_attempted: Arc<Mutex<Option<oneshot::Sender<()>>>>,
}

impl Default for ExclusiveLockStore {
    fn default() -> Self {
        Self {
            sessions: Arc::new(Mutex::new(HashMap::new())),
            locked: Arc::new(Mutex::new(HashSet::new())),
            writer_drops: Arc::new(AtomicUsize::new(0)),
            create_calls: Arc::new(AtomicUsize::new(0)),
            append_calls: Arc::new(AtomicUsize::new(0)),
            metadata_calls: Arc::new(AtomicUsize::new(0)),
            fail_create: Arc::new(AtomicBool::new(false)),
            fail_delete: Arc::new(AtomicBool::new(false)),
            fail_flush: Arc::new(AtomicBool::new(false)),
            panic_flush: Arc::new(AtomicBool::new(false)),
            fail_tool_append: Arc::new(AtomicBool::new(false)),
            create_gate_entered: Arc::new(Mutex::new(None)),
            create_gate_release: Arc::new(Mutex::new(None)),
            delete_attempted: Arc::new(Mutex::new(None)),
        }
    }
}

struct ExclusiveLockWriter {
    sessions: Arc<Mutex<HashMap<SessionId, StoredEntry>>>,
    locked: Arc<Mutex<HashSet<SessionId>>>,
    writer_drops: Arc<AtomicUsize>,
    append_calls: Arc<AtomicUsize>,
    metadata_calls: Arc<AtomicUsize>,
    fail_flush: Arc<AtomicBool>,
    panic_flush: Arc<AtomicBool>,
    fail_tool_append: Arc<AtomicBool>,
    header: SessionHeader,
    metadata: SessionMetadata,
    records: Vec<Record>,
}

impl Drop for ExclusiveLockWriter {
    fn drop(&mut self) {
        self.locked.lock().unwrap().remove(&self.header.id);
        self.writer_drops.fetch_add(1, Ordering::SeqCst);
    }
}

#[async_trait]
impl SessionWriter for ExclusiveLockWriter {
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
        self.append_calls.fetch_add(1, Ordering::SeqCst);
        if self.fail_tool_append.load(Ordering::SeqCst) && matches!(record, Record::Tool(_)) {
            return Err(EngineError::new(
                ErrorCode::StorageFailure,
                "simulated tool append failure",
            ));
        }
        self.records.push(record.clone());
        if let Some(entry) = self.sessions.lock().unwrap().get_mut(&self.header.id) {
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
        if let Some(entry) = self.sessions.lock().unwrap().get_mut(&self.header.id) {
            entry.records = records;
            entry.metadata = metadata;
        }
        Ok(ReplacementResult {
            replaced: true,
            metadata_warning: None,
        })
    }

    async fn update_metadata(&mut self, metadata: SessionMetadata) -> Result<()> {
        self.metadata_calls.fetch_add(1, Ordering::SeqCst);
        self.metadata = metadata.clone();
        if let Some(entry) = self.sessions.lock().unwrap().get_mut(&self.header.id) {
            entry.metadata = metadata;
        }
        Ok(())
    }

    async fn flush(&mut self) -> Result<()> {
        if self.panic_flush.load(Ordering::SeqCst) {
            panic!("simulated flush panic");
        }
        if self.fail_flush.load(Ordering::SeqCst) {
            return Err(EngineError::new(
                ErrorCode::StorageFailure,
                "simulated flush failure",
            ));
        }
        Ok(())
    }
}

#[async_trait]
impl SessionStore for ExclusiveLockStore {
    async fn create(
        &self,
        header: SessionHeader,
        initial_records: Vec<Record>,
        metadata: SessionMetadata,
    ) -> Result<Box<dyn SessionWriter>> {
        self.create_calls.fetch_add(1, Ordering::SeqCst);
        if let Some(tx) = self.create_gate_entered.lock().unwrap().take() {
            let _ = tx.send(header.id);
        }
        let release = self.create_gate_release.lock().unwrap().take();
        if let Some(rx) = release {
            let _ = rx.await;
        }
        if self.fail_create.load(Ordering::SeqCst) {
            return Err(EngineError::new(
                ErrorCode::StorageFailure,
                "atomic create failed",
            ));
        }
        let mut records = Vec::with_capacity(1 + initial_records.len());
        records.push(Record::Session(header.clone()));
        records.extend(initial_records);
        {
            let mut locked = self.locked.lock().unwrap();
            if !locked.insert(header.id) {
                return Err(EngineError::new(
                    ErrorCode::Conflict,
                    "session lock already held",
                ));
            }
        }
        self.sessions.lock().unwrap().insert(
            header.id,
            StoredEntry {
                header: header.clone(),
                metadata: metadata.clone(),
                records: records.clone(),
            },
        );
        Ok(Box::new(ExclusiveLockWriter {
            sessions: Arc::clone(&self.sessions),
            locked: Arc::clone(&self.locked),
            writer_drops: Arc::clone(&self.writer_drops),
            append_calls: Arc::clone(&self.append_calls),
            metadata_calls: Arc::clone(&self.metadata_calls),
            fail_flush: Arc::clone(&self.fail_flush),
            panic_flush: Arc::clone(&self.panic_flush),
            fail_tool_append: Arc::clone(&self.fail_tool_append),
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
            .ok_or_else(|| EngineError::new(ErrorCode::NotFound, "session not found"))?;
        {
            let mut locked = self.locked.lock().unwrap();
            if !locked.insert(session_id) {
                return Err(EngineError::new(
                    ErrorCode::Conflict,
                    "session lock already held",
                ));
            }
        }
        Ok(Box::new(ExclusiveLockWriter {
            sessions: Arc::clone(&self.sessions),
            locked: Arc::clone(&self.locked),
            writer_drops: Arc::clone(&self.writer_drops),
            append_calls: Arc::clone(&self.append_calls),
            metadata_calls: Arc::clone(&self.metadata_calls),
            fail_flush: Arc::clone(&self.fail_flush),
            panic_flush: Arc::clone(&self.panic_flush),
            fail_tool_append: Arc::clone(&self.fail_tool_append),
            header: entry.header,
            metadata: entry.metadata,
            records: entry.records,
        }))
    }

    async fn list(&self, filter: SessionFilter) -> Result<Vec<SessionSummary>> {
        let sessions = self.sessions.lock().unwrap();
        let mut items: Vec<SessionSummary> = sessions
            .values()
            .filter(|entry| {
                if !filter.include_children && entry.header.parent_session_id.is_some() {
                    return false;
                }
                if let Some(cwd) = &filter.cwd
                    && &entry.header.cwd != cwd
                {
                    return false;
                }
                true
            })
            .map(|entry| SessionSummary {
                id: entry.header.id,
                cwd: entry.header.cwd.clone(),
                parent_session_id: entry.header.parent_session_id,
                title: entry.metadata.title.clone(),
                selection: None,
                message_count: entry.metadata.message_count,
                created_at_ms: entry.header.created_at_ms,
                updated_at_ms: entry.metadata.updated_at_ms,
                skipped_lines: 0,
            })
            .collect();
        items.sort_by_key(|s| std::cmp::Reverse(s.updated_at_ms));
        if let Some(limit) = filter.limit {
            items.truncate(limit);
        }
        Ok(items)
    }

    async fn delete(&self, session_id: SessionId) -> Result<bool> {
        if let Some(tx) = self.delete_attempted.lock().unwrap().take() {
            let _ = tx.send(());
        }
        if self.fail_delete.load(Ordering::SeqCst) {
            return Err(EngineError::new(ErrorCode::StorageFailure, "delete failed"));
        }
        if self.locked.lock().unwrap().contains(&session_id) {
            return Err(EngineError::new(
                ErrorCode::Conflict,
                "cannot delete locked session",
            ));
        }
        Ok(self.sessions.lock().unwrap().remove(&session_id).is_some())
    }
}

struct StaticInstructionProvider(PathBuf);

#[async_trait]
impl InstructionProvider for StaticInstructionProvider {
    async fn load_initial(&self, _cwd: &Path) -> Result<Vec<InstructionEntry>> {
        Ok(vec![InstructionEntry {
            scope: InstructionScope::Directory {
                directory: self.0.clone(),
            },
            source: self.0.join("AGENTS.md"),
            content: "follow rules".into(),
        }])
    }

    async fn discover_for_path(&self, _cwd: &Path, _path: &Path) -> Result<Vec<InstructionEntry>> {
        Ok(Vec::new())
    }
}

struct RecordingApiAdapter {
    responses: Mutex<VecDeque<Result<GenerationOutcome>>>,
    requests: Mutex<Vec<PreparedRequest>>,
}

impl RecordingApiAdapter {
    fn new(responses: Vec<Result<GenerationOutcome>>) -> Self {
        Self {
            responses: Mutex::new(responses.into()),
            requests: Mutex::new(Vec::new()),
        }
    }

    fn take_requests(&self) -> Vec<PreparedRequest> {
        std::mem::take(&mut *self.requests.lock().unwrap())
    }
}

#[async_trait]
impl ApiAdapter for RecordingApiAdapter {
    fn format(&self) -> ApiFormat {
        ApiFormat::Responses
    }

    async fn generate(
        &self,
        request: &PreparedRequest,
        _sink: &dyn GenerationSink,
        _cancel: CancellationToken,
    ) -> Result<GenerationOutcome> {
        self.requests.lock().unwrap().push(request.clone());
        self.responses
            .lock()
            .unwrap()
            .pop_front()
            .unwrap_or_else(|| {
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
            })
    }
}

struct StubFileSystem;

#[async_trait]
impl FileSystem for StubFileSystem {
    async fn read_bytes(&self, _path: &Path) -> Result<Vec<u8>> {
        Err(EngineError::new(ErrorCode::UnsupportedCapability, "stub"))
    }

    async fn write_bytes(&self, _path: &Path, _bytes: &[u8]) -> Result<()> {
        Err(EngineError::new(ErrorCode::UnsupportedCapability, "stub"))
    }

    async fn read_dir(&self, _path: &Path) -> Result<Vec<DirEntry>> {
        Err(EngineError::new(ErrorCode::UnsupportedCapability, "stub"))
    }

    async fn create_dir_all(&self, _path: &Path) -> Result<()> {
        Err(EngineError::new(ErrorCode::UnsupportedCapability, "stub"))
    }

    async fn canonicalize(&self, _path: &Path) -> Result<PathBuf> {
        Err(EngineError::new(ErrorCode::UnsupportedCapability, "stub"))
    }

    async fn metadata(&self, _path: &Path) -> Result<FileMetadata> {
        Err(EngineError::new(ErrorCode::UnsupportedCapability, "stub"))
    }
}

struct StubCommandHandle;

#[async_trait]
impl CommandHandle for StubCommandHandle {
    fn output(&mut self) -> Option<BoxOutputStream> {
        None
    }

    async fn wait(&mut self) -> Result<ExecExitStatus> {
        Ok(ExecExitStatus {
            code: Some(0),
            interrupted: false,
            timed_out: false,
        })
    }

    async fn kill(&mut self) -> Result<()> {
        Ok(())
    }
}

struct StubCommandRunner;

#[async_trait]
impl CommandRunner for StubCommandRunner {
    async fn spawn(
        &self,
        _spec: CommandSpec,
        _cancel: CancellationToken,
    ) -> Result<Box<dyn CommandHandle>> {
        Ok(Box::new(StubCommandHandle))
    }
}

struct StubExecEnv {
    fs: StubFileSystem,
    runner: StubCommandRunner,
}

impl Default for StubExecEnv {
    fn default() -> Self {
        Self {
            fs: StubFileSystem,
            runner: StubCommandRunner,
        }
    }
}

impl ExecutionEnvironment for StubExecEnv {
    fn kind(&self) -> &str {
        "stub"
    }

    fn fs(&self) -> &dyn FileSystem {
        &self.fs
    }

    fn commands(&self) -> &dyn CommandRunner {
        &self.runner
    }
}

async fn next_event(
    stream: &mut mewmal_core::BoxEventStream,
) -> Option<mewmal_core::EventEnvelope> {
    tokio::time::timeout(
        Duration::from_secs(5),
        std::future::poll_fn(|cx| stream.as_mut().poll_next(cx)),
    )
    .await
    .expect("timed out waiting for event")
}

async fn wait_turn_finished(
    session: &Arc<dyn mewmal_core::ports::SessionHandle>,
    turn_id: mewmal_core::TurnId,
) -> TurnFinishReason {
    let mut stream = session.subscribe(None).await.unwrap();
    while let Some(env) = next_event(&mut stream).await {
        if let mewmal_core::EngineEvent::TurnFinished {
            turn_id: finished,
            reason,
            ..
        } = env.event
            && finished == turn_id
        {
            return reason;
        }
    }
    panic!("event stream ended before TurnFinished");
}

#[test]
fn bug03_atomic_create_leaves_no_partial_session_for_second_engine_and_preserves_read_only() {
    block_on(async {
        let store = Arc::new(ExclusiveLockStore::default());
        store.fail_create.store(true, Ordering::SeqCst);

        let engine1 = EngineBuilder::new(Arc::clone(&store) as _)
            .with_clock(Arc::new(StepClock::new(1_000)))
            .with_connection(sample_connection("conn-a"))
            .with_instruction_provider(Arc::new(StaticInstructionProvider(PathBuf::from(
                "/workspace",
            ))))
            .with_execution_environment(Arc::new(StubExecEnv::default()))
            .build()
            .unwrap();

        let err = engine1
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
            .expect("create_session must fail when atomic store create fails");
        assert_eq!(err.code, ErrorCode::StorageFailure);
        assert_eq!(store.append_calls.load(Ordering::SeqCst), 0);

        let engine2 = EngineBuilder::new(Arc::clone(&store) as _)
            .with_clock(Arc::new(StepClock::new(2_000)))
            .with_connection(sample_connection("conn-a"))
            .with_execution_environment(Arc::new(StubExecEnv::default()))
            .build()
            .unwrap();
        assert!(
            engine2
                .list_sessions(SessionFilter::default())
                .await
                .unwrap()
                .is_empty()
        );

        store.fail_create.store(false, Ordering::SeqCst);
        store.fail_delete.store(true, Ordering::SeqCst);
        let (entered_tx, entered_rx) = oneshot::channel();
        let (release_tx, release_rx) = oneshot::channel();
        let (delete_tx, delete_rx) = oneshot::channel();
        *store.create_gate_entered.lock().unwrap() = Some(entered_tx);
        *store.create_gate_release.lock().unwrap() = Some(release_rx);
        *store.delete_attempted.lock().unwrap() = Some(delete_tx);

        let mut create_fut: Pin<Box<_>> = Box::pin(engine1.create_session(CreateSessionRequest {
            cwd: PathBuf::from("/workspace"),
            config: SessionConfig {
                system_prompt: Some("strict".into()),
                selection: Some(sample_selection("conn-a", "model-a")),
                read_only: true,
            },
        }));
        let poll =
            std::future::poll_fn(|cx| std::task::Poll::Ready(create_fut.as_mut().poll(cx))).await;
        assert!(matches!(poll, std::task::Poll::Pending));
        let abandoned_id = tokio::time::timeout(Duration::from_secs(5), entered_rx)
            .await
            .unwrap()
            .unwrap();
        drop(create_fut);
        let _ = release_tx.send(());
        tokio::time::timeout(Duration::from_secs(5), delete_rx)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(store.append_calls.load(Ordering::SeqCst), 0);

        let resumed_on_engine2 = engine2.resume_session(abandoned_id).await.unwrap();
        let snap = resumed_on_engine2.snapshot().await.unwrap();
        assert!(snap.read_only);
        assert_eq!(snap.system_prompt.as_deref(), Some("strict"));
        assert_eq!(snap.selection, Some(sample_selection("conn-a", "model-a")));
        let shell_err = resumed_on_engine2
            .exec_shell(ShellCommandRequest {
                command: "echo hi".into(),
                cwd: None,
                include_in_context: false,
                timeout_ms: None,
            })
            .await
            .unwrap_err();
        assert_eq!(shell_err.code, ErrorCode::PermissionDenied);
    });
}

#[test]
fn bug03_atomic_fork_commits_read_only_and_history_in_single_create_and_leaves_no_partial_child() {
    block_on(async {
        let store = Arc::new(ExclusiveLockStore::default());
        let adapter = Arc::new(RecordingApiAdapter::new(vec![Ok(GenerationOutcome {
            parts: vec![AssistantPart::Text {
                text: "parent reply".into(),
                provider_state: None,
            }],
            status: ResponseStatus::Completed,
            reason: None,
            usage: None,
            effective_service_tier: None,
        })]));
        let engine1 = EngineBuilder::new(Arc::clone(&store) as _)
            .with_clock(Arc::new(StepClock::new(1_000)))
            .with_connection(sample_connection("conn-a"))
            .with_api_adapter(adapter)
            .with_execution_environment(Arc::new(StubExecEnv::default()))
            .build()
            .unwrap();

        let parent = engine1
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig {
                    system_prompt: Some("parent strict".into()),
                    selection: Some(sample_selection("conn-a", "model-a")),
                    read_only: true,
                },
            })
            .await
            .unwrap();
        let turn_id = parent.submit_turn(TurnInput::text("hello")).await.unwrap();
        assert_eq!(
            wait_turn_finished(&parent, turn_id).await,
            TurnFinishReason::Completed
        );
        let parent_id = parent.id();

        store.fail_create.store(true, Ordering::SeqCst);
        let fork_err = engine1
            .fork_session(parent_id, None, SessionConfig::default())
            .await
            .err()
            .expect("fork_session must fail when atomic store create fails");
        assert_eq!(fork_err.code, ErrorCode::StorageFailure);

        let engine2 = EngineBuilder::new(Arc::clone(&store) as _)
            .with_clock(Arc::new(StepClock::new(5_000)))
            .with_connection(sample_connection("conn-a"))
            .build()
            .unwrap();
        let listed = engine2
            .list_sessions(SessionFilter {
                include_children: true,
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].id, parent_id);

        store.fail_create.store(false, Ordering::SeqCst);
        let appends_before = store.append_calls.load(Ordering::SeqCst);
        let metadata_before = store.metadata_calls.load(Ordering::SeqCst);
        let child = engine1
            .fork_session(parent_id, None, SessionConfig::default())
            .await
            .unwrap();
        assert_eq!(store.append_calls.load(Ordering::SeqCst), appends_before);
        assert_eq!(store.metadata_calls.load(Ordering::SeqCst), metadata_before);
        let child_snap = child.snapshot().await.unwrap();
        assert!(child_snap.read_only);
        assert_eq!(child_snap.metadata.message_count, 2);
        assert_eq!(child_snap.system_prompt.as_deref(), Some("parent strict"));
    });
}

#[test]
fn bug19_close_session_drops_writer_and_releases_lock_while_handle_is_still_held() {
    block_on(async {
        let store = Arc::new(ExclusiveLockStore::default());
        let engine = EngineBuilder::new(Arc::clone(&store) as _)
            .with_clock(Arc::new(StepClock::new(1_000)))
            .with_connection(sample_connection("conn-a"))
            .build()
            .unwrap();

        let held_handle = engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig {
                    selection: Some(sample_selection("conn-a", "model-a")),
                    ..Default::default()
                },
            })
            .await
            .unwrap();
        let session_id = held_handle.id();
        assert!(store.locked.lock().unwrap().contains(&session_id));

        engine.close_session(session_id).await.unwrap();
        assert_eq!(store.writer_drops.load(Ordering::SeqCst), 1);
        assert!(!store.locked.lock().unwrap().contains(&session_id));

        let resumed = engine.resume_session(session_id).await.unwrap();
        assert_eq!(resumed.id(), session_id);
        let forked = engine
            .fork_session(session_id, None, SessionConfig::default())
            .await
            .unwrap();
        assert_eq!(
            forked.snapshot().await.unwrap().header.parent_session_id,
            Some(session_id)
        );

        store.fail_flush.store(true, Ordering::SeqCst);
        let flush_err = engine.close_session(session_id).await.unwrap_err();
        assert_eq!(flush_err.code, ErrorCode::StorageFailure);
        assert!(!store.locked.lock().unwrap().contains(&session_id));

        store.fail_flush.store(false, Ordering::SeqCst);
        let resumed_after_err = engine.resume_session(session_id).await.unwrap();
        store.panic_flush.store(true, Ordering::SeqCst);
        let panic_err = engine.close_session(session_id).await.unwrap_err();
        assert_eq!(panic_err.code, ErrorCode::Internal);
        assert!(!store.locked.lock().unwrap().contains(&session_id));

        drop(held_handle);
        drop(resumed);
        drop(resumed_after_err);
        drop(forked);
    });
}

struct SimpleApprovalTool {
    name: String,
    requires_approval: bool,
}

#[async_trait]
impl Tool for SimpleApprovalTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: self.name.clone(),
            description: "test tool".into(),
            parameters: json!({"type": "object"}),
            strict: None,
            read_only: false,
        }
    }

    async fn prepare(&self, call: &ToolCall, _ctx: &ToolContext) -> Result<PreparedToolCall> {
        Ok(PreparedToolCall {
            call: call.clone(),
            read_only: false,
            requires_approval: self.requires_approval,
            preview: ToolApprovalPreview::default(),
            locks: Vec::new(),
            validated_input: call.arguments.clone(),
        })
    }

    async fn execute(
        &self,
        _prepared: PreparedToolCall,
        _ctx: &ToolContext,
        _sink: &dyn ToolOutputSink,
        _cancel: CancellationToken,
    ) -> Result<ToolExecutionOutput> {
        Ok(ToolExecutionOutput {
            status: ToolStatus::Succeeded,
            content: vec![ContentPart::Text { text: "ok".into() }],
            metadata: None,
        })
    }
}

struct StaticToolProvider {
    tools: Vec<Arc<dyn Tool>>,
}

#[async_trait]
impl ToolProvider for StaticToolProvider {
    fn name(&self) -> &str {
        "wave2-provider"
    }

    async fn definitions(&self, _ctx: &ToolContext) -> Result<Vec<ToolDefinition>> {
        Ok(self.tools.iter().map(|t| t.definition()).collect())
    }

    async fn instructions(&self, _ctx: &ToolContext) -> Result<Option<String>> {
        Ok(None)
    }

    async fn resolve(&self, tool_name: &str, _ctx: &ToolContext) -> Result<Option<Arc<dyn Tool>>> {
        Ok(self
            .tools
            .iter()
            .find(|t| t.definition().name == tool_name)
            .cloned())
    }
}

#[test]
fn sec2_approval_context_shares_single_history_and_instructions_allocation_across_batch() {
    block_on(async {
        const BATCH_SIZE: usize = 16;

        struct PointerCheckingPolicy {
            barrier: Arc<Barrier>,
            observed_history_ptrs: Mutex<Vec<usize>>,
            observed_instr_ptrs: Mutex<Vec<usize>>,
            observed_history_lens: Mutex<Vec<usize>>,
        }

        #[async_trait]
        impl ApprovalPolicy for PointerCheckingPolicy {
            fn name(&self) -> &str {
                "ptr-check"
            }

            async fn evaluate(
                &self,
                ctx: &ApprovalContext,
                _cancel: CancellationToken,
            ) -> Result<ApprovalDecision> {
                self.observed_history_ptrs
                    .lock()
                    .unwrap()
                    .push(ctx.history.as_ptr() as usize);
                self.observed_instr_ptrs
                    .lock()
                    .unwrap()
                    .push(ctx.project_instructions.as_ptr() as usize);
                self.observed_history_lens
                    .lock()
                    .unwrap()
                    .push(ctx.history.len());
                self.barrier.wait().await;
                Ok(ApprovalDecision::Allow {
                    reason: None,
                    evidence: Map::new(),
                })
            }
        }

        let store = Arc::new(ExclusiveLockStore::default());
        let calls: Vec<AssistantPart> = (0..BATCH_SIZE)
            .map(|i| {
                AssistantPart::ToolCall(ToolCall {
                    id: CallId::parse(format!("call-{i}")).unwrap(),
                    name: "guarded".into(),
                    arguments: json!({"idx": i}),
                    provider_state: None,
                })
            })
            .collect();
        let adapter = Arc::new(RecordingApiAdapter::new(vec![
            Ok(GenerationOutcome {
                parts: calls,
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            }),
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::Text {
                    text: "all approved".into(),
                    provider_state: None,
                }],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            }),
        ]));
        let policy = Arc::new(PointerCheckingPolicy {
            barrier: Arc::new(Barrier::new(BATCH_SIZE)),
            observed_history_ptrs: Mutex::new(Vec::new()),
            observed_instr_ptrs: Mutex::new(Vec::new()),
            observed_history_lens: Mutex::new(Vec::new()),
        });
        let tool = Arc::new(SimpleApprovalTool {
            name: "guarded".into(),
            requires_approval: true,
        });

        let engine = EngineBuilder::new(store)
            .with_clock(Arc::new(StepClock::new(1_000)))
            .with_connection(sample_connection("conn-a"))
            .with_api_adapter(adapter)
            .with_instruction_provider(Arc::new(StaticInstructionProvider(PathBuf::from(
                "/workspace",
            ))))
            .with_tool_provider(Arc::new(StaticToolProvider { tools: vec![tool] }))
            .with_approval_policy(Arc::clone(&policy) as _)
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

        let turn_id = session
            .submit_turn(TurnInput::text("run 16"))
            .await
            .unwrap();
        assert_eq!(
            wait_turn_finished(&session, turn_id).await,
            TurnFinishReason::Completed
        );

        let history_ptrs: HashSet<usize> = policy
            .observed_history_ptrs
            .lock()
            .unwrap()
            .iter()
            .copied()
            .collect();
        let instr_ptrs: HashSet<usize> = policy
            .observed_instr_ptrs
            .lock()
            .unwrap()
            .iter()
            .copied()
            .collect();
        assert_eq!(
            policy.observed_history_ptrs.lock().unwrap().len(),
            BATCH_SIZE
        );
        assert_eq!(history_ptrs.len(), 1);
        assert_eq!(instr_ptrs.len(), 1);
        assert!(
            policy
                .observed_history_lens
                .lock()
                .unwrap()
                .iter()
                .all(|&len| len >= 3)
        );
    });
}

#[test]
fn sec1_denial_isolates_policy_evidence_and_eval_error_from_model_fork_and_compaction() {
    block_on(async {
        struct MixedDenyPolicy;

        #[async_trait]
        impl ApprovalPolicy for MixedDenyPolicy {
            fn name(&self) -> &str {
                "strict-policy"
            }

            async fn evaluate(
                &self,
                ctx: &ApprovalContext,
                _cancel: CancellationToken,
            ) -> Result<ApprovalDecision> {
                match ctx.prepared.call.id.as_str() {
                    "call-policy-deny" => {
                        let mut evidence = Map::new();
                        evidence.insert("rule_id".into(), json!("secret-internal-rule"));
                        evidence.insert("internal_host".into(), json!("10.0.0.9"));
                        Ok(ApprovalDecision::Deny {
                            reason: "blocked by policy".into(),
                            evidence,
                        })
                    }
                    "call-blank-deny" => Ok(ApprovalDecision::Deny {
                        reason: "   ".into(),
                        evidence: Map::new(),
                    }),
                    _ => Err(EngineError::new(
                        ErrorCode::ProviderUnavailable,
                        "http://10.0.0.5:8080/jev connection refused",
                    )
                    .retryable(true)
                    .with_detail("endpoint", "jev-internal")),
                }
            }
        }

        struct CapturingCompactionStrategy {
            armed: AtomicBool,
            captured_records: Mutex<Vec<Record>>,
        }

        #[async_trait]
        impl CompactionStrategy for CapturingCompactionStrategy {
            fn name(&self) -> &str {
                "capture"
            }

            fn plan(
                &self,
                records: &[Record],
                _estimated_tokens: u64,
                _context_limit: Option<u64>,
            ) -> CompactionPlan {
                if !self.armed.load(Ordering::SeqCst) {
                    return CompactionPlan::None;
                }
                CompactionPlan::CompactNow {
                    boundary: mewmal_core::CompactionBoundary {
                        covered_record_count: records.len(),
                        fingerprint: Some("fp-sec1".into()),
                    },
                }
            }

            async fn compact(
                &self,
                input: CompactionInput,
                _cancel: CancellationToken,
            ) -> Result<CompactionResult> {
                *self.captured_records.lock().unwrap() = input.records;
                Ok(CompactionResult {
                    boundary: input.boundary,
                    summary: "compacted summary".into(),
                    usage: None,
                    wait_duration_ms: 0,
                    completed_in_background: false,
                })
            }
        }

        let store = Arc::new(ExclusiveLockStore::default());
        let adapter = Arc::new(RecordingApiAdapter::new(vec![
            Ok(GenerationOutcome {
                parts: vec![
                    AssistantPart::ToolCall(ToolCall {
                        id: CallId::parse("call-policy-deny").unwrap(),
                        name: "guarded".into(),
                        arguments: json!({}),
                        provider_state: None,
                    }),
                    AssistantPart::ToolCall(ToolCall {
                        id: CallId::parse("call-blank-deny").unwrap(),
                        name: "guarded".into(),
                        arguments: json!({}),
                        provider_state: None,
                    }),
                    AssistantPart::ToolCall(ToolCall {
                        id: CallId::parse("call-eval-err").unwrap(),
                        name: "guarded".into(),
                        arguments: json!({}),
                        provider_state: None,
                    }),
                ],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            }),
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::Text {
                    text: "acknowledged".into(),
                    provider_state: None,
                }],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            }),
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::Text {
                    text: "child reply".into(),
                    provider_state: None,
                }],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            }),
        ]));
        let compaction = Arc::new(CapturingCompactionStrategy {
            armed: AtomicBool::new(false),
            captured_records: Mutex::new(Vec::new()),
        });
        let tool = Arc::new(SimpleApprovalTool {
            name: "guarded".into(),
            requires_approval: true,
        });

        let engine = EngineBuilder::new(store)
            .with_clock(Arc::new(StepClock::new(1_000)))
            .with_connection(sample_connection("conn-a"))
            .with_api_adapter(Arc::clone(&adapter) as _)
            .with_tool_provider(Arc::new(StaticToolProvider { tools: vec![tool] }))
            .with_approval_policy(Arc::new(MixedDenyPolicy))
            .with_compaction_strategy(Arc::clone(&compaction) as _)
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

        let turn_id = session
            .submit_turn(TurnInput::text("deny all"))
            .await
            .unwrap();
        assert_eq!(
            wait_turn_finished(&session, turn_id).await,
            TurnFinishReason::Completed
        );

        let snap = session.snapshot().await.unwrap();
        let eval_audit = snap
            .records
            .iter()
            .find_map(|r| match r {
                Record::Approval(a) if a.call_id.as_str() == "call-eval-err" => Some(a),
                _ => None,
            })
            .expect("eval error audit present");
        assert_eq!(
            eval_audit.reason.as_deref(),
            Some("approval policy evaluation failed")
        );
        assert_eq!(
            eval_audit.evidence["evaluation_error"]["message"],
            json!("http://10.0.0.5:8080/jev connection refused")
        );
        assert_eq!(
            eval_audit.evidence["evaluation_error"]["details"],
            json!({"endpoint": "jev-internal"})
        );

        let requests = adapter.take_requests();
        assert_eq!(requests.len(), 2);
        let second_req_json = serde_json::to_string(&requests[1].messages).unwrap();
        assert!(!second_req_json.contains("secret-internal-rule"));
        assert!(!second_req_json.contains("10.0.0.9"));
        assert!(!second_req_json.contains("10.0.0.5"));
        assert!(!second_req_json.contains("jev-internal"));

        let tool_results: Vec<_> = requests[1]
            .messages
            .iter()
            .flat_map(|m| m.parts.iter())
            .filter_map(|p| match p {
                InputPart::ToolResult(tr) => Some(tr),
                _ => None,
            })
            .collect();
        assert_eq!(tool_results.len(), 3);
        for tr in &tool_results {
            assert_eq!(tr.status, ToolStatus::Denied);
            assert_eq!(tr.metadata, None);
        }
        assert_eq!(
            tool_results[0].content,
            vec![ContentPart::Text {
                text: "blocked by policy".into(),
            }]
        );
        assert_eq!(
            tool_results[1].content,
            vec![ContentPart::Text {
                text: "tool execution denied".into(),
            }]
        );
        assert_eq!(
            tool_results[2].content,
            vec![ContentPart::Text {
                text: "approval policy evaluation failed".into(),
            }]
        );

        let child = engine
            .fork_session(session.id(), None, SessionConfig::default())
            .await
            .unwrap();
        let child_turn = child
            .submit_turn(TurnInput::text("follow up"))
            .await
            .unwrap();
        assert_eq!(
            wait_turn_finished(&child, child_turn).await,
            TurnFinishReason::Completed
        );
        let child_reqs = adapter.take_requests();
        let child_req_json = serde_json::to_string(&child_reqs[0].messages).unwrap();
        assert!(!child_req_json.contains("secret-internal-rule"));
        assert!(!child_req_json.contains("10.0.0.5"));
        assert!(!child_req_json.contains("jev-internal"));

        compaction.armed.store(true, Ordering::SeqCst);
        session.compact().await.unwrap();
        let captured = compaction.captured_records.lock().unwrap();
        assert!(captured.iter().any(|r| matches!(r, Record::Tool(_))));
        let compact_json = serde_json::to_string(&*captured).unwrap();
        assert!(!compact_json.contains("secret-internal-rule"));
        assert!(!compact_json.contains("10.0.0.5"));
        assert!(!compact_json.contains("jev-internal"));
    });
}

#[test]
fn sec1_normal_and_orphan_and_fork_user_denial_with_blank_reason_match_exactly() {
    block_on(async {
        let store = Arc::new(ExclusiveLockStore::default());
        let adapter = Arc::new(RecordingApiAdapter::new(vec![
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::ToolCall(ToolCall {
                    id: CallId::parse("call-live-deny").unwrap(),
                    name: "guarded".into(),
                    arguments: json!({}),
                    provider_state: None,
                })],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            }),
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::Text {
                    text: "live ok".into(),
                    provider_state: None,
                }],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            }),
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::ToolCall(ToolCall {
                    id: CallId::parse("call-orphan-deny").unwrap(),
                    name: "guarded".into(),
                    arguments: json!({}),
                    provider_state: None,
                })],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            }),
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::Text {
                    text: "after orphan".into(),
                    provider_state: None,
                }],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            }),
        ]));
        let tool = Arc::new(SimpleApprovalTool {
            name: "guarded".into(),
            requires_approval: true,
        });

        let engine = EngineBuilder::new(Arc::clone(&store) as _)
            .with_clock(Arc::new(StepClock::new(1_000)))
            .with_connection(sample_connection("conn-a"))
            .with_api_adapter(Arc::clone(&adapter) as _)
            .with_tool_provider(Arc::new(StaticToolProvider { tools: vec![tool] }))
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
        let turn1 = session
            .submit_turn(TurnInput::text("turn 1"))
            .await
            .unwrap();
        loop {
            let env = next_event(&mut stream).await.unwrap();
            if let EngineEvent::InteractionRequested { request } = env.event
                && matches!(request.kind, InteractionKind::ToolApproval { .. })
            {
                session
                    .reply_interaction(
                        request.id,
                        InteractionResponse::ToolApproval(ToolApprovalDecision::Deny {
                            reason: None,
                        }),
                    )
                    .await
                    .unwrap();
                break;
            }
        }
        assert_eq!(
            wait_turn_finished(&session, turn1).await,
            TurnFinishReason::Completed
        );

        store.fail_tool_append.store(true, Ordering::SeqCst);
        let turn2 = session
            .submit_turn(TurnInput::text("turn 2"))
            .await
            .unwrap();
        loop {
            let env = next_event(&mut stream).await.unwrap();
            if let EngineEvent::InteractionRequested { request } = env.event
                && matches!(request.kind, InteractionKind::ToolApproval { .. })
            {
                session
                    .reply_interaction(
                        request.id,
                        InteractionResponse::ToolApproval(ToolApprovalDecision::Deny {
                            reason: Some("   ".into()),
                        }),
                    )
                    .await
                    .unwrap();
                break;
            }
        }
        assert_eq!(
            wait_turn_finished(&session, turn2).await,
            TurnFinishReason::Failed
        );

        store.fail_tool_append.store(false, Ordering::SeqCst);
        let turn3 = session
            .submit_turn(TurnInput::text("turn 3"))
            .await
            .unwrap();
        assert_eq!(
            wait_turn_finished(&session, turn3).await,
            TurnFinishReason::Completed
        );

        let requests = adapter.take_requests();
        let final_tool_results: Vec<_> = requests
            .last()
            .unwrap()
            .messages
            .iter()
            .flat_map(|m| m.parts.iter())
            .filter_map(|p| match p {
                InputPart::ToolResult(tr) => Some(tr),
                _ => None,
            })
            .collect();
        assert_eq!(final_tool_results.len(), 2);
        assert_eq!(final_tool_results[0].call_id.as_str(), "call-live-deny");
        assert_eq!(final_tool_results[1].call_id.as_str(), "call-orphan-deny");
        assert_eq!(final_tool_results[0].status, ToolStatus::Denied);
        assert_eq!(final_tool_results[1].status, ToolStatus::Denied);
        assert_eq!(final_tool_results[0].metadata, None);
        assert_eq!(final_tool_results[1].metadata, None);
        assert_eq!(
            final_tool_results[0].content,
            vec![ContentPart::Text {
                text: "tool execution denied by user".into(),
            }]
        );
        assert_eq!(final_tool_results[1].content, final_tool_results[0].content);

        let child = engine
            .fork_session(session.id(), None, SessionConfig::default())
            .await
            .unwrap();
        let child_snap = child.snapshot().await.unwrap();
        let forked_tools: Vec<_> = child_snap
            .records
            .iter()
            .filter_map(|r| match r {
                Record::Tool(t) => Some(&t.result),
                _ => None,
            })
            .collect();
        assert_eq!(forked_tools.len(), 2);
        assert_eq!(forked_tools[0].metadata, None);
        assert_eq!(forked_tools[1].metadata, None);
        assert_eq!(forked_tools[0].content, forked_tools[1].content);
    });
}
