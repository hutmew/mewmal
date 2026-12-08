use std::collections::{HashMap, HashSet, VecDeque};
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use mewmal_core::{
    ApiFormat, AskUserAnswer, AskUserOption, AskUserOutcome, AskUserPrompt, AskUserQuestion,
    AssistantPart, CallId, ConnectionId, ContentPart, CreateSessionRequest, EngineError,
    EngineEvent, ErrorCode, InteractionKind, InteractionResponse, ModelId, OptionId, QuestionId,
    Record, RequestOptions, ResponseStatus, Result, SessionConfig, SessionHeader, SessionId,
    SessionMetadata, ShellCommandRequest, ToolApprovalDecision, ToolApprovalPreview, ToolCall,
    ToolStatus, TurnFinishReason, TurnInput,
    ports::{
        ApiAdapter, ApprovalContext, ApprovalDecision, ApprovalPolicy, BoxOutputStream,
        CommandHandle, CommandRunner, CommandSpec, CompactionInput, CompactionPlan,
        CompactionResult, CompactionStrategy, DirEntry, Engine, ExecExitStatus,
        ExecutionEnvironment, FileMetadata, FileSystem, GenerationOutcome, GenerationSink,
        InputPart, InstructionEntry, InstructionProvider, InstructionScope, PreparedRequest,
        PreparedToolCall, ReplacementResult, ResourceLock, SessionFilter, SessionStore,
        SessionSummary, SessionWriter, Tool, ToolContext, ToolDefinition, ToolExecutionOutput,
        ToolExecutionSink, ToolProvider,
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
    fail_approval_append: Arc<AtomicBool>,
    tool_append_entered: Arc<Mutex<Option<oneshot::Sender<()>>>>,
    tool_append_release: Arc<Mutex<Option<oneshot::Receiver<()>>>>,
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
            fail_approval_append: Arc::new(AtomicBool::new(false)),
            tool_append_entered: Arc::new(Mutex::new(None)),
            tool_append_release: Arc::new(Mutex::new(None)),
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
    fail_approval_append: Arc<AtomicBool>,
    tool_append_entered: Arc<Mutex<Option<oneshot::Sender<()>>>>,
    tool_append_release: Arc<Mutex<Option<oneshot::Receiver<()>>>>,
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
        if matches!(record, Record::Tool(_)) {
            if let Some(tx) = self.tool_append_entered.lock().unwrap().take() {
                let _ = tx.send(());
            }
            let release = self.tool_append_release.lock().unwrap().take();
            if let Some(rx) = release {
                let _ = rx.await;
            }
            if self.fail_tool_append.load(Ordering::SeqCst) {
                return Err(EngineError::new(
                    ErrorCode::StorageFailure,
                    "simulated tool append failure",
                ));
            }
        }
        if self.fail_approval_append.load(Ordering::SeqCst) && matches!(record, Record::Approval(_))
        {
            return Err(EngineError::new(
                ErrorCode::StorageFailure,
                "simulated approval append failure",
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
            fail_approval_append: Arc::clone(&self.fail_approval_append),
            tool_append_entered: Arc::clone(&self.tool_append_entered),
            tool_append_release: Arc::clone(&self.tool_append_release),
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
            fail_approval_append: Arc::clone(&self.fail_approval_append),
            tool_append_entered: Arc::clone(&self.tool_append_entered),
            tool_append_release: Arc::clone(&self.tool_append_release),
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
        _sink: &dyn ToolExecutionSink,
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
                        evidence.insert("evaluation_error".into(), json!(false));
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

type AsyncToolHandler = Box<
    dyn Fn(
            PreparedToolCall,
            &dyn ToolExecutionSink,
            CancellationToken,
        ) -> Pin<Box<dyn Future<Output = Result<ToolExecutionOutput>> + Send + '_>>
        + Send
        + Sync,
>;

struct ScriptedTool {
    name: String,
    requires_approval: bool,
    locks: Vec<ResourceLock>,
    prepare_delay_ms: u64,
    handler: AsyncToolHandler,
}

#[async_trait]
impl Tool for ScriptedTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: self.name.clone(),
            description: "scripted tool".into(),
            parameters: json!({"type": "object"}),
            strict: None,
            read_only: false,
        }
    }

    async fn prepare(&self, call: &ToolCall, _ctx: &ToolContext) -> Result<PreparedToolCall> {
        if self.prepare_delay_ms > 0 {
            tokio::time::sleep(Duration::from_millis(self.prepare_delay_ms)).await;
        }
        Ok(PreparedToolCall {
            call: call.clone(),
            read_only: false,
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
        sink: &dyn ToolExecutionSink,
        cancel: CancellationToken,
    ) -> Result<ToolExecutionOutput> {
        (self.handler)(prepared, sink, cancel).await
    }
}

#[test]
fn bug05_overlapping_locks_execute_in_call_order_under_reverse_approval_inorder_approval_and_slow_prepare()
 {
    block_on(async {
        let log: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let file_state: Arc<Mutex<String>> = Arc::new(Mutex::new(String::new()));
        let (read_done_tx, read_done_rx) = oneshot::channel::<()>();
        let read_done_slot = Arc::new(Mutex::new(Some(read_done_tx)));

        let write_tool = Arc::new(ScriptedTool {
            name: "write_a".into(),
            requires_approval: true,
            locks: vec![ResourceLock::new("/repo/a.txt")],
            prepare_delay_ms: 0,
            handler: Box::new({
                let log = Arc::clone(&log);
                let file_state = Arc::clone(&file_state);
                move |prepared, _sink, _cancel| {
                    let log = Arc::clone(&log);
                    let file_state = Arc::clone(&file_state);
                    Box::pin(async move {
                        log.lock().unwrap().push(prepared.call.id.as_str().into());
                        *file_state.lock().unwrap() = "v1".into();
                        Ok(ToolExecutionOutput {
                            status: ToolStatus::Succeeded,
                            content: vec![ContentPart::Text {
                                text: "wrote v1".into(),
                            }],
                            metadata: None,
                        })
                    })
                }
            }),
        });
        let edit_tool = Arc::new(ScriptedTool {
            name: "edit_a".into(),
            requires_approval: true,
            locks: vec![ResourceLock::new("/repo/a.txt")],
            prepare_delay_ms: 0,
            handler: Box::new({
                let log = Arc::clone(&log);
                let file_state = Arc::clone(&file_state);
                move |prepared, _sink, _cancel| {
                    let log = Arc::clone(&log);
                    let file_state = Arc::clone(&file_state);
                    Box::pin(async move {
                        log.lock().unwrap().push(prepared.call.id.as_str().into());
                        let mut state = file_state.lock().unwrap();
                        if *state != "v1" {
                            return Ok(ToolExecutionOutput {
                                status: ToolStatus::Failed,
                                content: vec![ContentPart::Text {
                                    text: format!("unexpected state: {}", *state),
                                }],
                                metadata: None,
                            });
                        }
                        *state = "v2".into();
                        Ok(ToolExecutionOutput {
                            status: ToolStatus::Succeeded,
                            content: vec![ContentPart::Text {
                                text: "edited to v2".into(),
                            }],
                            metadata: None,
                        })
                    })
                }
            }),
        });
        let unrelated_read = Arc::new(ScriptedTool {
            name: "read_b".into(),
            requires_approval: false,
            locks: Vec::new(),
            prepare_delay_ms: 0,
            handler: Box::new({
                let read_done_slot = Arc::clone(&read_done_slot);
                move |_prepared, _sink, _cancel| {
                    let read_done_slot = Arc::clone(&read_done_slot);
                    Box::pin(async move {
                        if let Some(tx) = read_done_slot.lock().unwrap().take() {
                            let _ = tx.send(());
                        }
                        Ok(ToolExecutionOutput {
                            status: ToolStatus::Succeeded,
                            content: vec![ContentPart::Text {
                                text: "read b".into(),
                            }],
                            metadata: None,
                        })
                    })
                }
            }),
        });

        let store = Arc::new(ExclusiveLockStore::default());
        let adapter = Arc::new(RecordingApiAdapter::new(vec![
            Ok(GenerationOutcome {
                parts: vec![
                    AssistantPart::ToolCall(ToolCall {
                        id: CallId::parse("c0").unwrap(),
                        name: "write_a".into(),
                        arguments: json!({}),
                        provider_state: None,
                    }),
                    AssistantPart::ToolCall(ToolCall {
                        id: CallId::parse("c1").unwrap(),
                        name: "edit_a".into(),
                        arguments: json!({}),
                        provider_state: None,
                    }),
                    AssistantPart::ToolCall(ToolCall {
                        id: CallId::parse("c2").unwrap(),
                        name: "read_b".into(),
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
                    text: "done".into(),
                    provider_state: None,
                }],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            }),
        ]));

        let engine = EngineBuilder::new(store)
            .with_clock(Arc::new(StepClock::new(1_000)))
            .with_connection(sample_connection("conn-a"))
            .with_api_adapter(adapter)
            .with_tool_provider(Arc::new(StaticToolProvider {
                tools: vec![write_tool, edit_tool, unrelated_read],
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
            .submit_turn(TurnInput::text("write then edit"))
            .await
            .unwrap();

        tokio::time::timeout(Duration::from_secs(5), read_done_rx)
            .await
            .expect("unrelated call must run concurrently while approvals are pending")
            .unwrap();

        let mut approvals = HashMap::new();
        while approvals.len() < 2 {
            let env = next_event(&mut stream).await.unwrap();
            if let EngineEvent::InteractionRequested { request } = env.event
                && let InteractionKind::ToolApproval { call, .. } = request.kind
            {
                approvals.insert(call.id.as_str().to_string(), request.id);
            }
        }
        assert_eq!(
            session.snapshot().await.unwrap().pending_interactions.len(),
            2
        );

        session
            .reply_interaction(
                approvals["c1"],
                InteractionResponse::ToolApproval(ToolApprovalDecision::Approve),
            )
            .await
            .unwrap();
        tokio::time::sleep(Duration::from_millis(25)).await;
        assert!(log.lock().unwrap().is_empty());

        session
            .reply_interaction(
                approvals["c0"],
                InteractionResponse::ToolApproval(ToolApprovalDecision::Approve),
            )
            .await
            .unwrap();
        assert_eq!(
            wait_turn_finished(&session, turn_id).await,
            TurnFinishReason::Completed
        );
        assert_eq!(
            *log.lock().unwrap(),
            vec!["c0".to_string(), "c1".to_string()]
        );
        assert_eq!(*file_state.lock().unwrap(), "v2");

        for iter in 0..10 {
            let iter_log: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
            let t0 = Arc::new(ScriptedTool {
                name: "op0".into(),
                requires_approval: true,
                locks: vec![ResourceLock::new("/repo/rapid.txt")],
                prepare_delay_ms: 0,
                handler: Box::new({
                    let iter_log = Arc::clone(&iter_log);
                    move |prepared, _sink, _cancel| {
                        let iter_log = Arc::clone(&iter_log);
                        Box::pin(async move {
                            iter_log
                                .lock()
                                .unwrap()
                                .push(prepared.call.id.as_str().into());
                            Ok(ToolExecutionOutput {
                                status: ToolStatus::Succeeded,
                                content: vec![],
                                metadata: None,
                            })
                        })
                    }
                }),
            });
            let t1 = Arc::new(ScriptedTool {
                name: "op1".into(),
                requires_approval: true,
                locks: vec![ResourceLock::new("/repo/rapid.txt")],
                prepare_delay_ms: 0,
                handler: Box::new({
                    let iter_log = Arc::clone(&iter_log);
                    move |prepared, _sink, _cancel| {
                        let iter_log = Arc::clone(&iter_log);
                        Box::pin(async move {
                            iter_log
                                .lock()
                                .unwrap()
                                .push(prepared.call.id.as_str().into());
                            Ok(ToolExecutionOutput {
                                status: ToolStatus::Succeeded,
                                content: vec![],
                                metadata: None,
                            })
                        })
                    }
                }),
            });
            let rapid_adapter = Arc::new(RecordingApiAdapter::new(vec![
                Ok(GenerationOutcome {
                    parts: vec![
                        AssistantPart::ToolCall(ToolCall {
                            id: CallId::parse("r0").unwrap(),
                            name: "op0".into(),
                            arguments: json!({}),
                            provider_state: None,
                        }),
                        AssistantPart::ToolCall(ToolCall {
                            id: CallId::parse("r1").unwrap(),
                            name: "op1".into(),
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
                        text: "ok".into(),
                        provider_state: None,
                    }],
                    status: ResponseStatus::Completed,
                    reason: None,
                    usage: None,
                    effective_service_tier: None,
                }),
            ]));
            let rapid_engine = EngineBuilder::new(Arc::new(ExclusiveLockStore::default()))
                .with_clock(Arc::new(StepClock::new(1_000)))
                .with_connection(sample_connection("conn-a"))
                .with_api_adapter(rapid_adapter)
                .with_tool_provider(Arc::new(StaticToolProvider {
                    tools: vec![t0, t1],
                }))
                .build()
                .unwrap();
            let rapid_session = rapid_engine
                .create_session(CreateSessionRequest {
                    cwd: PathBuf::from("/workspace"),
                    config: SessionConfig {
                        selection: Some(sample_selection("conn-a", "model-a")),
                        ..Default::default()
                    },
                })
                .await
                .unwrap();
            let mut rapid_stream = rapid_session.subscribe(None).await.unwrap();
            let rt = rapid_session
                .submit_turn(TurnInput::text("rapid"))
                .await
                .unwrap();
            let mut rapid_approvals = HashMap::new();
            while rapid_approvals.len() < 2 {
                let env = next_event(&mut rapid_stream).await.unwrap();
                if let EngineEvent::InteractionRequested { request } = env.event
                    && let InteractionKind::ToolApproval { call, .. } = request.kind
                {
                    rapid_approvals.insert(call.id.as_str().to_string(), request.id);
                }
            }
            rapid_session
                .reply_interaction(
                    rapid_approvals["r0"],
                    InteractionResponse::ToolApproval(ToolApprovalDecision::Approve),
                )
                .await
                .unwrap();
            rapid_session
                .reply_interaction(
                    rapid_approvals["r1"],
                    InteractionResponse::ToolApproval(ToolApprovalDecision::Approve),
                )
                .await
                .unwrap();
            assert_eq!(
                wait_turn_finished(&rapid_session, rt).await,
                TurnFinishReason::Completed
            );
            assert_eq!(
                *iter_log.lock().unwrap(),
                vec!["r0".to_string(), "r1".to_string()],
                "iteration {iter} reversed execution order"
            );
        }

        let slow_prep_log: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let slow_prep_t0 = Arc::new(ScriptedTool {
            name: "slow_prep".into(),
            requires_approval: false,
            locks: vec![ResourceLock::new("/repo/prep.txt")],
            prepare_delay_ms: 35,
            handler: Box::new({
                let slow_prep_log = Arc::clone(&slow_prep_log);
                move |prepared, _sink, _cancel| {
                    let slow_prep_log = Arc::clone(&slow_prep_log);
                    Box::pin(async move {
                        slow_prep_log
                            .lock()
                            .unwrap()
                            .push(prepared.call.id.as_str().into());
                        Ok(ToolExecutionOutput {
                            status: ToolStatus::Succeeded,
                            content: vec![],
                            metadata: None,
                        })
                    })
                }
            }),
        });
        let fast_prep_t1 = Arc::new(ScriptedTool {
            name: "fast_prep".into(),
            requires_approval: false,
            locks: vec![ResourceLock::new("/repo/prep.txt")],
            prepare_delay_ms: 0,
            handler: Box::new({
                let slow_prep_log = Arc::clone(&slow_prep_log);
                move |prepared, _sink, _cancel| {
                    let slow_prep_log = Arc::clone(&slow_prep_log);
                    Box::pin(async move {
                        slow_prep_log
                            .lock()
                            .unwrap()
                            .push(prepared.call.id.as_str().into());
                        Ok(ToolExecutionOutput {
                            status: ToolStatus::Succeeded,
                            content: vec![],
                            metadata: None,
                        })
                    })
                }
            }),
        });
        let prep_adapter = Arc::new(RecordingApiAdapter::new(vec![
            Ok(GenerationOutcome {
                parts: vec![
                    AssistantPart::ToolCall(ToolCall {
                        id: CallId::parse("p0").unwrap(),
                        name: "slow_prep".into(),
                        arguments: json!({}),
                        provider_state: None,
                    }),
                    AssistantPart::ToolCall(ToolCall {
                        id: CallId::parse("p1").unwrap(),
                        name: "fast_prep".into(),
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
                    text: "ok".into(),
                    provider_state: None,
                }],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            }),
        ]));
        let prep_engine = EngineBuilder::new(Arc::new(ExclusiveLockStore::default()))
            .with_clock(Arc::new(StepClock::new(1_000)))
            .with_connection(sample_connection("conn-a"))
            .with_api_adapter(prep_adapter)
            .with_tool_provider(Arc::new(StaticToolProvider {
                tools: vec![slow_prep_t0, fast_prep_t1],
            }))
            .build()
            .unwrap();
        let prep_session = prep_engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig {
                    selection: Some(sample_selection("conn-a", "model-a")),
                    ..Default::default()
                },
            })
            .await
            .unwrap();
        let mut prep_stream = prep_session.subscribe(None).await.unwrap();
        let pt = prep_session
            .submit_turn(TurnInput::text("slow prep"))
            .await
            .unwrap();
        let mut prepared_order = Vec::new();
        loop {
            let env = next_event(&mut prep_stream).await.unwrap();
            match env.event {
                EngineEvent::ToolPrepared { call, .. } => {
                    prepared_order.push(call.id.as_str().to_string());
                }
                EngineEvent::TurnFinished {
                    turn_id, reason, ..
                } if turn_id == pt => {
                    assert_eq!(reason, TurnFinishReason::Completed);
                    break;
                }
                _ => {}
            }
        }
        assert_eq!(prepared_order, vec!["p0", "p1"]);
        assert_eq!(*slow_prep_log.lock().unwrap(), vec!["p0", "p1"]);
    });
}

#[test]
fn bug05_denied_predecessor_duplicate_locks_and_diamond_dag_run_without_deadlock() {
    block_on(async {
        let exec_log: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let mid_barrier = Arc::new(Barrier::new(2));

        let dup_and_ab = Arc::new(ScriptedTool {
            name: "c0_ab".into(),
            requires_approval: false,
            locks: vec![
                ResourceLock::new("A"),
                ResourceLock::new("A"),
                ResourceLock::new("B"),
            ],
            prepare_delay_ms: 0,
            handler: Box::new({
                let exec_log = Arc::clone(&exec_log);
                move |prepared, _sink, _cancel| {
                    let exec_log = Arc::clone(&exec_log);
                    Box::pin(async move {
                        exec_log
                            .lock()
                            .unwrap()
                            .push(prepared.call.id.as_str().into());
                        Ok(ToolExecutionOutput {
                            status: ToolStatus::Succeeded,
                            content: vec![],
                            metadata: None,
                        })
                    })
                }
            }),
        });
        let mid_a = Arc::new(ScriptedTool {
            name: "c1_a".into(),
            requires_approval: false,
            locks: vec![ResourceLock::new("A")],
            prepare_delay_ms: 0,
            handler: Box::new({
                let exec_log = Arc::clone(&exec_log);
                let mid_barrier = Arc::clone(&mid_barrier);
                move |prepared, _sink, _cancel| {
                    let exec_log = Arc::clone(&exec_log);
                    let mid_barrier = Arc::clone(&mid_barrier);
                    Box::pin(async move {
                        mid_barrier.wait().await;
                        exec_log
                            .lock()
                            .unwrap()
                            .push(prepared.call.id.as_str().into());
                        Ok(ToolExecutionOutput {
                            status: ToolStatus::Succeeded,
                            content: vec![],
                            metadata: None,
                        })
                    })
                }
            }),
        });
        let mid_b = Arc::new(ScriptedTool {
            name: "c2_b".into(),
            requires_approval: false,
            locks: vec![ResourceLock::new("B")],
            prepare_delay_ms: 0,
            handler: Box::new({
                let exec_log = Arc::clone(&exec_log);
                let mid_barrier = Arc::clone(&mid_barrier);
                move |prepared, _sink, _cancel| {
                    let exec_log = Arc::clone(&exec_log);
                    let mid_barrier = Arc::clone(&mid_barrier);
                    Box::pin(async move {
                        mid_barrier.wait().await;
                        exec_log
                            .lock()
                            .unwrap()
                            .push(prepared.call.id.as_str().into());
                        Ok(ToolExecutionOutput {
                            status: ToolStatus::Succeeded,
                            content: vec![],
                            metadata: None,
                        })
                    })
                }
            }),
        });
        let tail_ab = Arc::new(ScriptedTool {
            name: "c3_ab".into(),
            requires_approval: false,
            locks: vec![ResourceLock::new("A"), ResourceLock::new("B")],
            prepare_delay_ms: 0,
            handler: Box::new({
                let exec_log = Arc::clone(&exec_log);
                move |prepared, _sink, _cancel| {
                    let exec_log = Arc::clone(&exec_log);
                    Box::pin(async move {
                        exec_log
                            .lock()
                            .unwrap()
                            .push(prepared.call.id.as_str().into());
                        Ok(ToolExecutionOutput {
                            status: ToolStatus::Succeeded,
                            content: vec![],
                            metadata: None,
                        })
                    })
                }
            }),
        });

        let denied_head = Arc::new(ScriptedTool {
            name: "d0".into(),
            requires_approval: true,
            locks: vec![ResourceLock::new("Z")],
            prepare_delay_ms: 0,
            handler: Box::new({
                let exec_log = Arc::clone(&exec_log);
                move |prepared, _sink, _cancel| {
                    let exec_log = Arc::clone(&exec_log);
                    Box::pin(async move {
                        exec_log
                            .lock()
                            .unwrap()
                            .push(prepared.call.id.as_str().into());
                        Ok(ToolExecutionOutput {
                            status: ToolStatus::Succeeded,
                            content: vec![],
                            metadata: None,
                        })
                    })
                }
            }),
        });
        let allowed_after_denied = Arc::new(ScriptedTool {
            name: "d1".into(),
            requires_approval: true,
            locks: vec![ResourceLock::new("Z")],
            prepare_delay_ms: 0,
            handler: Box::new({
                let exec_log = Arc::clone(&exec_log);
                move |prepared, _sink, _cancel| {
                    let exec_log = Arc::clone(&exec_log);
                    Box::pin(async move {
                        exec_log
                            .lock()
                            .unwrap()
                            .push(prepared.call.id.as_str().into());
                        Ok(ToolExecutionOutput {
                            status: ToolStatus::Succeeded,
                            content: vec![],
                            metadata: None,
                        })
                    })
                }
            }),
        });

        struct DenyD0AllowD1;

        #[async_trait]
        impl ApprovalPolicy for DenyD0AllowD1 {
            fn name(&self) -> &str {
                "deny-d0"
            }

            async fn evaluate(
                &self,
                ctx: &ApprovalContext,
                _cancel: CancellationToken,
            ) -> Result<ApprovalDecision> {
                if ctx.prepared.call.name == "d0" {
                    Ok(ApprovalDecision::Deny {
                        reason: "nope".into(),
                        evidence: Map::new(),
                    })
                } else {
                    Ok(ApprovalDecision::Allow {
                        reason: None,
                        evidence: Map::new(),
                    })
                }
            }
        }

        let adapter = Arc::new(RecordingApiAdapter::new(vec![
            Ok(GenerationOutcome {
                parts: vec![
                    AssistantPart::ToolCall(ToolCall {
                        id: CallId::parse("c0").unwrap(),
                        name: "c0_ab".into(),
                        arguments: json!({}),
                        provider_state: None,
                    }),
                    AssistantPart::ToolCall(ToolCall {
                        id: CallId::parse("c1").unwrap(),
                        name: "c1_a".into(),
                        arguments: json!({}),
                        provider_state: None,
                    }),
                    AssistantPart::ToolCall(ToolCall {
                        id: CallId::parse("c2").unwrap(),
                        name: "c2_b".into(),
                        arguments: json!({}),
                        provider_state: None,
                    }),
                    AssistantPart::ToolCall(ToolCall {
                        id: CallId::parse("c3").unwrap(),
                        name: "c3_ab".into(),
                        arguments: json!({}),
                        provider_state: None,
                    }),
                    AssistantPart::ToolCall(ToolCall {
                        id: CallId::parse("d0").unwrap(),
                        name: "d0".into(),
                        arguments: json!({}),
                        provider_state: None,
                    }),
                    AssistantPart::ToolCall(ToolCall {
                        id: CallId::parse("d1").unwrap(),
                        name: "d1".into(),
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
                    text: "done".into(),
                    provider_state: None,
                }],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            }),
        ]));

        let engine = EngineBuilder::new(Arc::new(ExclusiveLockStore::default()))
            .with_clock(Arc::new(StepClock::new(1_000)))
            .with_connection(sample_connection("conn-a"))
            .with_api_adapter(adapter)
            .with_approval_policy(Arc::new(DenyD0AllowD1))
            .with_tool_provider(Arc::new(StaticToolProvider {
                tools: vec![
                    dup_and_ab,
                    mid_a,
                    mid_b,
                    tail_ab,
                    denied_head,
                    allowed_after_denied,
                ],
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
        let turn_id = session.submit_turn(TurnInput::text("dag")).await.unwrap();
        assert_eq!(
            wait_turn_finished(&session, turn_id).await,
            TurnFinishReason::Completed
        );

        let log = exec_log.lock().unwrap();
        let pos = |id: &str| log.iter().position(|x| x == id).unwrap();
        assert!(pos("c0") < pos("c1"));
        assert!(pos("c0") < pos("c2"));
        assert!(pos("c1") < pos("c3"));
        assert!(pos("c2") < pos("c3"));
        assert!(!log.iter().any(|x| x == "d0"));
        assert!(log.iter().any(|x| x == "d1"));
    });
}

fn sample_ask_user_prompt() -> AskUserPrompt {
    AskUserPrompt {
        questions: vec![AskUserQuestion {
            id: QuestionId::parse("q1").unwrap(),
            question: "Pick a target?".into(),
            options: vec![
                AskUserOption {
                    id: OptionId::parse("opt-a").unwrap(),
                    label: "Alpha".into(),
                    description: String::new(),
                },
                AskUserOption {
                    id: OptionId::parse("opt-b").unwrap(),
                    label: "Beta".into(),
                    description: String::new(),
                },
            ],
            multi_select: false,
        }],
    }
}

#[test]
fn dq3_tool_ask_user_and_custom_interactions_round_trip_and_reject_invalid_inputs() {
    block_on(async {
        let ask_tool = Arc::new(ScriptedTool {
            name: "ask_user".into(),
            requires_approval: false,
            locks: Vec::new(),
            prepare_delay_ms: 0,
            handler: Box::new(|prepared, sink, _cancel| {
                Box::pin(async move {
                    if prepared.call.arguments["invalid"].as_bool() == Some(true) {
                        let invalid_prompt = AskUserPrompt {
                            questions: Vec::new(),
                        };
                        let err = sink.ask_user(invalid_prompt).await.unwrap_err();
                        return Ok(ToolExecutionOutput {
                            status: ToolStatus::Succeeded,
                            content: vec![ContentPart::Text {
                                text: format!("validation:{:?}", err.code),
                            }],
                            metadata: None,
                        });
                    }
                    let outcome = sink.ask_user(sample_ask_user_prompt()).await?;
                    Ok(ToolExecutionOutput {
                        status: ToolStatus::Succeeded,
                        content: vec![ContentPart::Text {
                            text: serde_json::to_string(&outcome).unwrap(),
                        }],
                        metadata: None,
                    })
                })
            }),
        });
        let custom_tool = Arc::new(ScriptedTool {
            name: "custom_prompt".into(),
            requires_approval: false,
            locks: Vec::new(),
            prepare_delay_ms: 0,
            handler: Box::new(|prepared, sink, _cancel| {
                Box::pin(async move {
                    if prepared.call.arguments["blank"].as_bool() == Some(true) {
                        let err = sink
                            .request_custom("   ".into(), json!({}))
                            .await
                            .unwrap_err();
                        return Ok(ToolExecutionOutput {
                            status: ToolStatus::Succeeded,
                            content: vec![ContentPart::Text {
                                text: format!("blank:{:?}", err.code),
                            }],
                            metadata: None,
                        });
                    }
                    let payload = sink
                        .request_custom("confirm_deploy".into(), json!({"env": "staging"}))
                        .await?;
                    Ok(ToolExecutionOutput {
                        status: ToolStatus::Succeeded,
                        content: vec![ContentPart::Text {
                            text: serde_json::to_string(&payload).unwrap(),
                        }],
                        metadata: None,
                    })
                })
            }),
        });

        let adapter = Arc::new(RecordingApiAdapter::new(vec![
            Ok(GenerationOutcome {
                parts: vec![
                    AssistantPart::ToolCall(ToolCall {
                        id: CallId::parse("c-invalid-ask").unwrap(),
                        name: "ask_user".into(),
                        arguments: json!({"invalid": true}),
                        provider_state: None,
                    }),
                    AssistantPart::ToolCall(ToolCall {
                        id: CallId::parse("c-blank-custom").unwrap(),
                        name: "custom_prompt".into(),
                        arguments: json!({"blank": true}),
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
                    text: "invalid checked".into(),
                    provider_state: None,
                }],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            }),
            Ok(GenerationOutcome {
                parts: vec![
                    AssistantPart::ToolCall(ToolCall {
                        id: CallId::parse("c-ask").unwrap(),
                        name: "ask_user".into(),
                        arguments: json!({}),
                        provider_state: None,
                    }),
                    AssistantPart::ToolCall(ToolCall {
                        id: CallId::parse("c-custom").unwrap(),
                        name: "custom_prompt".into(),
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
                    text: "interactive done".into(),
                    provider_state: None,
                }],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            }),
        ]));

        let engine = EngineBuilder::new(Arc::new(ExclusiveLockStore::default()))
            .with_clock(Arc::new(StepClock::new(1_000)))
            .with_connection(sample_connection("conn-a"))
            .with_api_adapter(Arc::clone(&adapter) as _)
            .with_tool_provider(Arc::new(StaticToolProvider {
                tools: vec![ask_tool, custom_tool],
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

        let t1 = session
            .submit_turn(TurnInput::text("validate"))
            .await
            .unwrap();
        let mut saw_interaction_in_t1 = false;
        loop {
            let env = next_event(&mut stream).await.unwrap();
            match env.event {
                EngineEvent::InteractionRequested { .. } => saw_interaction_in_t1 = true,
                EngineEvent::TurnFinished {
                    turn_id, reason, ..
                } if turn_id == t1 => {
                    assert_eq!(reason, TurnFinishReason::Completed);
                    break;
                }
                _ => {}
            }
        }
        assert!(!saw_interaction_in_t1);

        let t2 = session
            .submit_turn(TurnInput::text("ask and custom"))
            .await
            .unwrap();
        let mut ask_id = None;
        let mut custom_id = None;
        while ask_id.is_none() || custom_id.is_none() {
            let env = next_event(&mut stream).await.unwrap();
            if let EngineEvent::InteractionRequested { request } = env.event {
                match request.kind {
                    InteractionKind::AskUser(_) => ask_id = Some(request.id),
                    InteractionKind::Custom { name, payload } => {
                        assert_eq!(name, "confirm_deploy");
                        assert_eq!(payload, json!({"env": "staging"}));
                        custom_id = Some(request.id);
                    }
                    InteractionKind::ToolApproval { .. } => panic!("unexpected approval request"),
                }
            }
        }
        let ask_id = ask_id.unwrap();
        let custom_id = custom_id.unwrap();
        assert_eq!(
            session.snapshot().await.unwrap().pending_interactions.len(),
            2
        );

        let wrong = session
            .reply_interaction(
                ask_id,
                InteractionResponse::ToolApproval(ToolApprovalDecision::Approve),
            )
            .await
            .unwrap_err();
        assert_eq!(wrong.code, ErrorCode::InvalidInput);

        session
            .reply_interaction(
                ask_id,
                InteractionResponse::AskUser(AskUserOutcome::Answered {
                    answers: vec![AskUserAnswer {
                        question_id: QuestionId::parse("q1").unwrap(),
                        option_ids: vec![OptionId::parse("opt-b").unwrap()],
                        text: None,
                    }],
                }),
            )
            .await
            .unwrap();
        session
            .reply_interaction(
                custom_id,
                InteractionResponse::Custom {
                    payload: json!({"approved": true}),
                },
            )
            .await
            .unwrap();

        let mut resolved_ids = HashSet::new();
        loop {
            let env = next_event(&mut stream).await.unwrap();
            match env.event {
                EngineEvent::InteractionResolved { id, .. } => {
                    resolved_ids.insert(id);
                }
                EngineEvent::TurnFinished {
                    turn_id, reason, ..
                } if turn_id == t2 => {
                    assert_eq!(reason, TurnFinishReason::Completed);
                    break;
                }
                _ => {}
            }
        }
        assert!(resolved_ids.contains(&ask_id));
        assert!(resolved_ids.contains(&custom_id));
        assert!(
            session
                .snapshot()
                .await
                .unwrap()
                .pending_interactions
                .is_empty()
        );

        let reqs = adapter.take_requests();
        let last_results: HashMap<String, String> = reqs
            .last()
            .unwrap()
            .messages
            .iter()
            .flat_map(|m| m.parts.iter())
            .filter_map(|p| match p {
                InputPart::ToolResult(tr) => {
                    let text = tr
                        .content
                        .iter()
                        .filter_map(|c| match c {
                            ContentPart::Text { text } => Some(text.as_str()),
                            _ => None,
                        })
                        .collect::<Vec<_>>()
                        .join("");
                    Some((tr.call_id.as_str().to_string(), text))
                }
                _ => None,
            })
            .collect();
        assert_eq!(
            last_results["c-invalid-ask"],
            format!("validation:{:?}", ErrorCode::InvalidInput)
        );
        assert_eq!(
            last_results["c-blank-custom"],
            format!("blank:{:?}", ErrorCode::InvalidInput)
        );
        assert!(last_results["c-ask"].contains("opt-b"));
        assert_eq!(last_results["c-custom"], r#"{"approved":true}"#);
    });
}

#[test]
fn dq3_dropped_tool_interaction_emits_interaction_cancelled_and_interrupt_cancels_pending_ask_user()
{
    block_on(async {
        let (drop_trigger_tx, drop_trigger_rx) = oneshot::channel::<()>();
        let drop_trigger_slot = Arc::new(Mutex::new(Some(drop_trigger_rx)));
        let interrupt_dropped: Arc<AtomicBool> = Arc::new(AtomicBool::new(false));
        let interrupt_cancelled_on_drop: Arc<AtomicBool> = Arc::new(AtomicBool::new(false));

        struct ToolDropProbe {
            dropped: Arc<AtomicBool>,
            cancelled_on_drop: Arc<AtomicBool>,
            cancel: CancellationToken,
        }

        impl Drop for ToolDropProbe {
            fn drop(&mut self) {
                self.cancelled_on_drop
                    .store(self.cancel.is_cancelled(), Ordering::SeqCst);
                self.dropped.store(true, Ordering::SeqCst);
            }
        }

        let timeout_ask_tool = Arc::new(ScriptedTool {
            name: "droppable_ask".into(),
            requires_approval: false,
            locks: Vec::new(),
            prepare_delay_ms: 0,
            handler: Box::new({
                let drop_trigger_slot = Arc::clone(&drop_trigger_slot);
                let interrupt_dropped = Arc::clone(&interrupt_dropped);
                let interrupt_cancelled_on_drop = Arc::clone(&interrupt_cancelled_on_drop);
                move |prepared, sink, cancel| {
                    let drop_trigger_slot = Arc::clone(&drop_trigger_slot);
                    let interrupt_dropped = Arc::clone(&interrupt_dropped);
                    let interrupt_cancelled_on_drop = Arc::clone(&interrupt_cancelled_on_drop);
                    Box::pin(async move {
                        if prepared.call.arguments["mode"] == "drop" {
                            let mut rx = drop_trigger_slot.lock().unwrap().take().unwrap();
                            let outcome = {
                                let mut ask_fut =
                                    std::pin::pin!(sink.ask_user(sample_ask_user_prompt()));
                                std::future::poll_fn(|cx| {
                                    if let std::task::Poll::Ready(res) = ask_fut.as_mut().poll(cx) {
                                        return std::task::Poll::Ready(Some(res));
                                    }
                                    if Pin::new(&mut rx).poll(cx).is_ready() {
                                        return std::task::Poll::Ready(None);
                                    }
                                    std::task::Poll::Pending
                                })
                                .await
                            };
                            assert!(outcome.is_none());
                            Ok(ToolExecutionOutput {
                                status: ToolStatus::TimedOut,
                                content: vec![ContentPart::Text {
                                    text: "question timed out locally".into(),
                                }],
                                metadata: None,
                            })
                        } else {
                            let _probe = ToolDropProbe {
                                dropped: interrupt_dropped,
                                cancelled_on_drop: interrupt_cancelled_on_drop,
                                cancel,
                            };
                            let err = sink.ask_user(sample_ask_user_prompt()).await.unwrap_err();
                            Err(err)
                        }
                    })
                }
            }),
        });

        let adapter = Arc::new(RecordingApiAdapter::new(vec![
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::ToolCall(ToolCall {
                    id: CallId::parse("c-drop").unwrap(),
                    name: "droppable_ask".into(),
                    arguments: json!({"mode": "drop"}),
                    provider_state: None,
                })],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            }),
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::Text {
                    text: "continued after timeout".into(),
                    provider_state: None,
                }],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            }),
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::ToolCall(ToolCall {
                    id: CallId::parse("c-int").unwrap(),
                    name: "droppable_ask".into(),
                    arguments: json!({"mode": "interrupt"}),
                    provider_state: None,
                })],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            }),
        ]));

        let engine = EngineBuilder::new(Arc::new(ExclusiveLockStore::default()))
            .with_clock(Arc::new(StepClock::new(1_000)))
            .with_connection(sample_connection("conn-a"))
            .with_api_adapter(adapter)
            .with_tool_provider(Arc::new(StaticToolProvider {
                tools: vec![timeout_ask_tool],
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

        let t1 = session
            .submit_turn(TurnInput::text("drop ask"))
            .await
            .unwrap();
        let dropped_id = loop {
            let env = next_event(&mut stream).await.unwrap();
            if let EngineEvent::InteractionRequested { request } = env.event
                && matches!(request.kind, InteractionKind::AskUser(_))
            {
                break request.id;
            }
        };
        assert_eq!(
            session.snapshot().await.unwrap().pending_interactions.len(),
            1
        );
        let _ = drop_trigger_tx.send(());

        let mut saw_cancelled_event = false;
        loop {
            let env = next_event(&mut stream).await.unwrap();
            match env.event {
                EngineEvent::InteractionCancelled { id } if id == dropped_id => {
                    saw_cancelled_event = true;
                }
                EngineEvent::TurnFinished {
                    turn_id, reason, ..
                } if turn_id == t1 => {
                    assert_eq!(reason, TurnFinishReason::Completed);
                    break;
                }
                _ => {}
            }
        }
        assert!(saw_cancelled_event);
        assert!(
            session
                .snapshot()
                .await
                .unwrap()
                .pending_interactions
                .is_empty()
        );
        let late_reply = session
            .reply_interaction(
                dropped_id,
                InteractionResponse::AskUser(AskUserOutcome::Cancelled),
            )
            .await
            .unwrap_err();
        assert_eq!(late_reply.code, ErrorCode::NotFound);

        let t2 = session
            .submit_turn(TurnInput::text("interrupt ask"))
            .await
            .unwrap();
        let interrupted_id = loop {
            let env = next_event(&mut stream).await.unwrap();
            if let EngineEvent::InteractionRequested { request } = env.event
                && matches!(request.kind, InteractionKind::AskUser(_))
            {
                break request.id;
            }
        };
        session.interrupt().await.unwrap();

        let mut saw_stray_cancel_on_interrupt = false;
        loop {
            let env = next_event(&mut stream).await.unwrap();
            match env.event {
                EngineEvent::InteractionCancelled { id } if id == interrupted_id => {
                    saw_stray_cancel_on_interrupt = true;
                }
                EngineEvent::TurnFinished {
                    turn_id, reason, ..
                } if turn_id == t2 => {
                    assert_eq!(reason, TurnFinishReason::Interrupted);
                    break;
                }
                _ => {}
            }
        }
        assert!(!saw_stray_cancel_on_interrupt);
        assert!(
            session
                .snapshot()
                .await
                .unwrap()
                .pending_interactions
                .is_empty()
        );
        let late_after_interrupt = session
            .reply_interaction(
                interrupted_id,
                InteractionResponse::AskUser(AskUserOutcome::Cancelled),
            )
            .await
            .unwrap_err();
        assert_eq!(late_after_interrupt.code, ErrorCode::NotFound);
        tokio::time::timeout(Duration::from_secs(5), async {
            while !interrupt_dropped.load(Ordering::SeqCst) {
                tokio::time::sleep(Duration::from_millis(2)).await;
            }
        })
        .await
        .expect("pending ask_user tool task should be cancelled and dropped on interrupt");
        assert!(interrupt_cancelled_on_drop.load(Ordering::SeqCst));
    });
}

#[test]
fn bug05_predecessor_panic_and_approval_failure_block_successor_while_normal_tool_error_unblocks() {
    block_on(async {
        for _ in 0..5 {
            let successor_runs = Arc::new(AtomicUsize::new(0));
            let panic_head = Arc::new(ScriptedTool {
                name: "panic_head".into(),
                requires_approval: false,
                locks: vec![ResourceLock::new("shared-panic")],
                prepare_delay_ms: 0,
                handler: Box::new(|_prepared, _sink, _cancel| {
                    Box::pin(async move {
                        tokio::time::sleep(Duration::from_millis(10)).await;
                        panic!("simulated predecessor panic");
                    })
                }),
            });
            let successor = Arc::new(ScriptedTool {
                name: "successor".into(),
                requires_approval: false,
                locks: vec![ResourceLock::new("shared-panic")],
                prepare_delay_ms: 0,
                handler: Box::new({
                    let successor_runs = Arc::clone(&successor_runs);
                    move |_prepared, _sink, _cancel| {
                        let successor_runs = Arc::clone(&successor_runs);
                        Box::pin(async move {
                            successor_runs.fetch_add(1, Ordering::SeqCst);
                            Ok(ToolExecutionOutput {
                                status: ToolStatus::Succeeded,
                                content: vec![],
                                metadata: None,
                            })
                        })
                    }
                }),
            });

            let adapter = Arc::new(RecordingApiAdapter::new(vec![Ok(GenerationOutcome {
                parts: vec![
                    AssistantPart::ToolCall(ToolCall {
                        id: CallId::parse("p-head").unwrap(),
                        name: "panic_head".into(),
                        arguments: json!({}),
                        provider_state: None,
                    }),
                    AssistantPart::ToolCall(ToolCall {
                        id: CallId::parse("p-succ").unwrap(),
                        name: "successor".into(),
                        arguments: json!({}),
                        provider_state: None,
                    }),
                ],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            })]));
            let engine = EngineBuilder::new(Arc::new(ExclusiveLockStore::default()))
                .with_clock(Arc::new(StepClock::new(1_000)))
                .with_connection(sample_connection("conn-a"))
                .with_api_adapter(adapter)
                .with_tool_provider(Arc::new(StaticToolProvider {
                    tools: vec![panic_head, successor],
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
            let t = session.submit_turn(TurnInput::text("panic")).await.unwrap();
            assert_eq!(
                wait_turn_finished(&session, t).await,
                TurnFinishReason::Failed
            );
            assert_eq!(successor_runs.load(Ordering::SeqCst), 0);
        }

        struct AlwaysAllowPolicy;

        #[async_trait]
        impl ApprovalPolicy for AlwaysAllowPolicy {
            fn name(&self) -> &str {
                "always-allow"
            }

            async fn evaluate(
                &self,
                _ctx: &ApprovalContext,
                _cancel: CancellationToken,
            ) -> Result<ApprovalDecision> {
                Ok(ApprovalDecision::Allow {
                    reason: None,
                    evidence: Map::new(),
                })
            }
        }

        for _ in 0..5 {
            let store = Arc::new(ExclusiveLockStore::default());
            store.fail_approval_append.store(true, Ordering::SeqCst);
            let successor_runs = Arc::new(AtomicUsize::new(0));
            let guarded_head = Arc::new(ScriptedTool {
                name: "guarded_head".into(),
                requires_approval: true,
                locks: vec![ResourceLock::new("shared-audit")],
                prepare_delay_ms: 0,
                handler: Box::new(|_prepared, _sink, _cancel| {
                    Box::pin(async move {
                        Ok(ToolExecutionOutput {
                            status: ToolStatus::Succeeded,
                            content: vec![],
                            metadata: None,
                        })
                    })
                }),
            });
            let unguarded_succ = Arc::new(ScriptedTool {
                name: "unguarded_succ".into(),
                requires_approval: false,
                locks: vec![ResourceLock::new("shared-audit")],
                prepare_delay_ms: 0,
                handler: Box::new({
                    let successor_runs = Arc::clone(&successor_runs);
                    move |_prepared, _sink, _cancel| {
                        let successor_runs = Arc::clone(&successor_runs);
                        Box::pin(async move {
                            successor_runs.fetch_add(1, Ordering::SeqCst);
                            Ok(ToolExecutionOutput {
                                status: ToolStatus::Succeeded,
                                content: vec![],
                                metadata: None,
                            })
                        })
                    }
                }),
            });

            let adapter = Arc::new(RecordingApiAdapter::new(vec![Ok(GenerationOutcome {
                parts: vec![
                    AssistantPart::ToolCall(ToolCall {
                        id: CallId::parse("a-head").unwrap(),
                        name: "guarded_head".into(),
                        arguments: json!({}),
                        provider_state: None,
                    }),
                    AssistantPart::ToolCall(ToolCall {
                        id: CallId::parse("a-succ").unwrap(),
                        name: "unguarded_succ".into(),
                        arguments: json!({}),
                        provider_state: None,
                    }),
                ],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            })]));
            let engine = EngineBuilder::new(store)
                .with_clock(Arc::new(StepClock::new(1_000)))
                .with_connection(sample_connection("conn-a"))
                .with_api_adapter(adapter)
                .with_approval_policy(Arc::new(AlwaysAllowPolicy))
                .with_tool_provider(Arc::new(StaticToolProvider {
                    tools: vec![guarded_head, unguarded_succ],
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
            let t = session
                .submit_turn(TurnInput::text("audit fail"))
                .await
                .unwrap();
            assert_eq!(
                wait_turn_finished(&session, t).await,
                TurnFinishReason::Failed
            );
            assert_eq!(successor_runs.load(Ordering::SeqCst), 0);
        }

        let err_succ_runs = Arc::new(AtomicUsize::new(0));
        let err_head = Arc::new(ScriptedTool {
            name: "err_head".into(),
            requires_approval: false,
            locks: vec![ResourceLock::new("shared-err")],
            prepare_delay_ms: 0,
            handler: Box::new(|_prepared, _sink, _cancel| {
                Box::pin(async move {
                    Err(EngineError::new(
                        ErrorCode::InvalidInput,
                        "normal tool error",
                    ))
                })
            }),
        });
        let err_succ = Arc::new(ScriptedTool {
            name: "err_succ".into(),
            requires_approval: false,
            locks: vec![ResourceLock::new("shared-err")],
            prepare_delay_ms: 0,
            handler: Box::new({
                let err_succ_runs = Arc::clone(&err_succ_runs);
                move |_prepared, _sink, _cancel| {
                    let err_succ_runs = Arc::clone(&err_succ_runs);
                    Box::pin(async move {
                        err_succ_runs.fetch_add(1, Ordering::SeqCst);
                        Ok(ToolExecutionOutput {
                            status: ToolStatus::Succeeded,
                            content: vec![ContentPart::Text {
                                text: "ran after error".into(),
                            }],
                            metadata: None,
                        })
                    })
                }
            }),
        });
        let err_adapter = Arc::new(RecordingApiAdapter::new(vec![
            Ok(GenerationOutcome {
                parts: vec![
                    AssistantPart::ToolCall(ToolCall {
                        id: CallId::parse("e-head").unwrap(),
                        name: "err_head".into(),
                        arguments: json!({}),
                        provider_state: None,
                    }),
                    AssistantPart::ToolCall(ToolCall {
                        id: CallId::parse("e-succ").unwrap(),
                        name: "err_succ".into(),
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
                    text: "done".into(),
                    provider_state: None,
                }],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            }),
        ]));
        let err_engine = EngineBuilder::new(Arc::new(ExclusiveLockStore::default()))
            .with_clock(Arc::new(StepClock::new(1_000)))
            .with_connection(sample_connection("conn-a"))
            .with_api_adapter(err_adapter)
            .with_tool_provider(Arc::new(StaticToolProvider {
                tools: vec![err_head, err_succ],
            }))
            .build()
            .unwrap();
        let err_session = err_engine
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig {
                    selection: Some(sample_selection("conn-a", "model-a")),
                    ..Default::default()
                },
            })
            .await
            .unwrap();
        let te = err_session
            .submit_turn(TurnInput::text("normal err"))
            .await
            .unwrap();
        assert_eq!(
            wait_turn_finished(&err_session, te).await,
            TurnFinishReason::Completed
        );
        assert_eq!(err_succ_runs.load(Ordering::SeqCst), 1);
    });
}

#[test]
fn bug05_phase1_prepare_panic_interrupt_and_predecessor_wait_interrupt_clean_up() {
    block_on(async {
        struct DropFlag(Arc<AtomicBool>);
        impl Drop for DropFlag {
            fn drop(&mut self) {
                self.0.store(true, Ordering::SeqCst);
            }
        }

        struct PanicPrepareTool {
            ready: Mutex<Option<oneshot::Receiver<()>>>,
        }

        #[async_trait]
        impl Tool for PanicPrepareTool {
            fn definition(&self) -> ToolDefinition {
                ToolDefinition {
                    name: "panic_prep".into(),
                    description: "panics in prepare".into(),
                    parameters: json!({"type": "object"}),
                    strict: None,
                    read_only: false,
                }
            }

            async fn prepare(
                &self,
                _call: &ToolCall,
                _ctx: &ToolContext,
            ) -> Result<PreparedToolCall> {
                let rx = self.ready.lock().unwrap().take().unwrap();
                let _ = rx.await;
                panic!("prepare panic");
            }

            async fn execute(
                &self,
                _prepared: PreparedToolCall,
                _ctx: &ToolContext,
                _sink: &dyn ToolExecutionSink,
                _cancel: CancellationToken,
            ) -> Result<ToolExecutionOutput> {
                unreachable!()
            }
        }

        struct HangingPrepareTool {
            entered: Mutex<Option<oneshot::Sender<()>>>,
            dropped: Arc<AtomicBool>,
            executed: Arc<AtomicUsize>,
        }

        #[async_trait]
        impl Tool for HangingPrepareTool {
            fn definition(&self) -> ToolDefinition {
                ToolDefinition {
                    name: "hang_prep".into(),
                    description: "hangs in prepare".into(),
                    parameters: json!({"type": "object"}),
                    strict: None,
                    read_only: false,
                }
            }

            async fn prepare(
                &self,
                _call: &ToolCall,
                _ctx: &ToolContext,
            ) -> Result<PreparedToolCall> {
                let _flag = DropFlag(Arc::clone(&self.dropped));
                if let Some(tx) = self.entered.lock().unwrap().take() {
                    let _ = tx.send(());
                }
                std::future::pending::<()>().await;
                unreachable!()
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
                    content: vec![],
                    metadata: None,
                })
            }
        }

        let (entered1_tx, entered1_rx) = oneshot::channel();
        let dropped1 = Arc::new(AtomicBool::new(false));
        let executed1 = Arc::new(AtomicUsize::new(0));
        let hang1 = Arc::new(HangingPrepareTool {
            entered: Mutex::new(Some(entered1_tx)),
            dropped: Arc::clone(&dropped1),
            executed: Arc::clone(&executed1),
        });
        let adapter1 = Arc::new(RecordingApiAdapter::new(vec![Ok(GenerationOutcome {
            parts: vec![
                AssistantPart::ToolCall(ToolCall {
                    id: CallId::parse("hp0").unwrap(),
                    name: "hang_prep".into(),
                    arguments: json!({}),
                    provider_state: None,
                }),
                AssistantPart::ToolCall(ToolCall {
                    id: CallId::parse("pp1").unwrap(),
                    name: "panic_prep".into(),
                    arguments: json!({}),
                    provider_state: None,
                }),
            ],
            status: ResponseStatus::Completed,
            reason: None,
            usage: None,
            effective_service_tier: None,
        })]));
        let engine1 = EngineBuilder::new(Arc::new(ExclusiveLockStore::default()))
            .with_clock(Arc::new(StepClock::new(1_000)))
            .with_connection(sample_connection("conn-a"))
            .with_api_adapter(adapter1)
            .with_tool_provider(Arc::new(StaticToolProvider {
                tools: vec![
                    hang1,
                    Arc::new(PanicPrepareTool {
                        ready: Mutex::new(Some(entered1_rx)),
                    }),
                ],
            }))
            .build()
            .unwrap();
        let session1 = engine1
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig {
                    selection: Some(sample_selection("conn-a", "model-a")),
                    ..Default::default()
                },
            })
            .await
            .unwrap();
        let t1 = session1
            .submit_turn(TurnInput::text("prep panic"))
            .await
            .unwrap();
        assert_eq!(
            wait_turn_finished(&session1, t1).await,
            TurnFinishReason::Failed
        );
        assert!(dropped1.load(Ordering::SeqCst));
        assert_eq!(executed1.load(Ordering::SeqCst), 0);

        let (entered2_tx, entered2_rx) = oneshot::channel();
        let dropped2 = Arc::new(AtomicBool::new(false));
        let executed2 = Arc::new(AtomicUsize::new(0));
        let hang2 = Arc::new(HangingPrepareTool {
            entered: Mutex::new(Some(entered2_tx)),
            dropped: Arc::clone(&dropped2),
            executed: Arc::clone(&executed2),
        });
        let adapter2 = Arc::new(RecordingApiAdapter::new(vec![Ok(GenerationOutcome {
            parts: vec![AssistantPart::ToolCall(ToolCall {
                id: CallId::parse("hp-int").unwrap(),
                name: "hang_prep".into(),
                arguments: json!({}),
                provider_state: None,
            })],
            status: ResponseStatus::Completed,
            reason: None,
            usage: None,
            effective_service_tier: None,
        })]));
        let engine2 = EngineBuilder::new(Arc::new(ExclusiveLockStore::default()))
            .with_clock(Arc::new(StepClock::new(1_000)))
            .with_connection(sample_connection("conn-a"))
            .with_api_adapter(adapter2)
            .with_tool_provider(Arc::new(StaticToolProvider { tools: vec![hang2] }))
            .build()
            .unwrap();
        let session2 = engine2
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig {
                    selection: Some(sample_selection("conn-a", "model-a")),
                    ..Default::default()
                },
            })
            .await
            .unwrap();
        let t2 = session2
            .submit_turn(TurnInput::text("prep int"))
            .await
            .unwrap();
        tokio::time::timeout(Duration::from_secs(5), entered2_rx)
            .await
            .unwrap()
            .unwrap();
        session2.interrupt().await.unwrap();
        assert_eq!(
            wait_turn_finished(&session2, t2).await,
            TurnFinishReason::Interrupted
        );
        tokio::time::timeout(Duration::from_secs(5), async {
            while !dropped2.load(Ordering::SeqCst) {
                tokio::time::sleep(Duration::from_millis(2)).await;
            }
        })
        .await
        .expect("timed out waiting for hanging prepare future to drop after interrupt");
        assert_eq!(executed2.load(Ordering::SeqCst), 0);

        let (head_entered_tx, head_entered_rx) = oneshot::channel();
        let head_entered_slot = Arc::new(Mutex::new(Some(head_entered_tx)));
        let succ_runs = Arc::new(AtomicUsize::new(0));
        let blocking_head = Arc::new(ScriptedTool {
            name: "block_head".into(),
            requires_approval: false,
            locks: vec![ResourceLock::new("wait-int")],
            prepare_delay_ms: 0,
            handler: Box::new({
                let head_entered_slot = Arc::clone(&head_entered_slot);
                move |_prepared, _sink, cancel| {
                    let head_entered_slot = Arc::clone(&head_entered_slot);
                    Box::pin(async move {
                        if let Some(tx) = head_entered_slot.lock().unwrap().take() {
                            let _ = tx.send(());
                        }
                        cancel.cancelled().await;
                        Err(EngineError::new(ErrorCode::Cancelled, "cancelled"))
                    })
                }
            }),
        });
        let waiting_succ = Arc::new(ScriptedTool {
            name: "wait_succ".into(),
            requires_approval: false,
            locks: vec![ResourceLock::new("wait-int")],
            prepare_delay_ms: 0,
            handler: Box::new({
                let succ_runs = Arc::clone(&succ_runs);
                move |_prepared, _sink, _cancel| {
                    let succ_runs = Arc::clone(&succ_runs);
                    Box::pin(async move {
                        succ_runs.fetch_add(1, Ordering::SeqCst);
                        Ok(ToolExecutionOutput {
                            status: ToolStatus::Succeeded,
                            content: vec![],
                            metadata: None,
                        })
                    })
                }
            }),
        });
        let adapter3 = Arc::new(RecordingApiAdapter::new(vec![Ok(GenerationOutcome {
            parts: vec![
                AssistantPart::ToolCall(ToolCall {
                    id: CallId::parse("bh0").unwrap(),
                    name: "block_head".into(),
                    arguments: json!({}),
                    provider_state: None,
                }),
                AssistantPart::ToolCall(ToolCall {
                    id: CallId::parse("ws1").unwrap(),
                    name: "wait_succ".into(),
                    arguments: json!({}),
                    provider_state: None,
                }),
            ],
            status: ResponseStatus::Completed,
            reason: None,
            usage: None,
            effective_service_tier: None,
        })]));
        let engine3 = EngineBuilder::new(Arc::new(ExclusiveLockStore::default()))
            .with_clock(Arc::new(StepClock::new(1_000)))
            .with_connection(sample_connection("conn-a"))
            .with_api_adapter(adapter3)
            .with_tool_provider(Arc::new(StaticToolProvider {
                tools: vec![blocking_head, waiting_succ],
            }))
            .build()
            .unwrap();
        let session3 = engine3
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig {
                    selection: Some(sample_selection("conn-a", "model-a")),
                    ..Default::default()
                },
            })
            .await
            .unwrap();
        let t3 = session3
            .submit_turn(TurnInput::text("wait pred int"))
            .await
            .unwrap();
        tokio::time::timeout(Duration::from_secs(5), head_entered_rx)
            .await
            .unwrap()
            .unwrap();
        tokio::time::sleep(Duration::from_millis(10)).await;
        session3.interrupt().await.unwrap();
        assert_eq!(
            wait_turn_finished(&session3, t3).await,
            TurnFinishReason::Interrupted
        );
        assert_eq!(succ_runs.load(Ordering::SeqCst), 0);
    });
}

#[test]
fn dq3_batch_cancel_blocks_ghost_interaction_and_reply_before_drop_and_writer_gated_interrupt() {
    block_on(async {
        let store = Arc::new(ExclusiveLockStore::default());
        store.fail_tool_append.store(true, Ordering::SeqCst);

        struct PostCancelApprovalPolicy;

        #[async_trait]
        impl ApprovalPolicy for PostCancelApprovalPolicy {
            fn name(&self) -> &str {
                "post-cancel"
            }

            async fn evaluate(
                &self,
                _ctx: &ApprovalContext,
                cancel: CancellationToken,
            ) -> Result<ApprovalDecision> {
                cancel.cancelled().await;
                Ok(ApprovalDecision::AskInteraction)
            }
        }

        let fast_fail_tool = Arc::new(ScriptedTool {
            name: "fast_tool".into(),
            requires_approval: false,
            locks: Vec::new(),
            prepare_delay_ms: 0,
            handler: Box::new(|_prepared, _sink, _cancel| {
                Box::pin(async move {
                    Ok(ToolExecutionOutput {
                        status: ToolStatus::Succeeded,
                        content: vec![],
                        metadata: None,
                    })
                })
            }),
        });
        let late_approval_tool = Arc::new(ScriptedTool {
            name: "late_approval".into(),
            requires_approval: true,
            locks: Vec::new(),
            prepare_delay_ms: 0,
            handler: Box::new(|_prepared, _sink, _cancel| {
                Box::pin(async move {
                    Ok(ToolExecutionOutput {
                        status: ToolStatus::Succeeded,
                        content: vec![],
                        metadata: None,
                    })
                })
            }),
        });
        let adapter1 = Arc::new(RecordingApiAdapter::new(vec![Ok(GenerationOutcome {
            parts: vec![
                AssistantPart::ToolCall(ToolCall {
                    id: CallId::parse("ff0").unwrap(),
                    name: "fast_tool".into(),
                    arguments: json!({}),
                    provider_state: None,
                }),
                AssistantPart::ToolCall(ToolCall {
                    id: CallId::parse("la1").unwrap(),
                    name: "late_approval".into(),
                    arguments: json!({}),
                    provider_state: None,
                }),
            ],
            status: ResponseStatus::Completed,
            reason: None,
            usage: None,
            effective_service_tier: None,
        })]));
        let engine1 = EngineBuilder::new(store)
            .with_clock(Arc::new(StepClock::new(1_000)))
            .with_connection(sample_connection("conn-a"))
            .with_api_adapter(adapter1)
            .with_approval_policy(Arc::new(PostCancelApprovalPolicy))
            .with_tool_provider(Arc::new(StaticToolProvider {
                tools: vec![fast_fail_tool, late_approval_tool],
            }))
            .build()
            .unwrap();
        let session1 = engine1
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig {
                    selection: Some(sample_selection("conn-a", "model-a")),
                    ..Default::default()
                },
            })
            .await
            .unwrap();
        let mut stream1 = session1.subscribe(None).await.unwrap();
        let t1 = session1
            .submit_turn(TurnInput::text("no ghost interaction"))
            .await
            .unwrap();
        let mut saw_ghost_interaction = false;
        loop {
            let env = next_event(&mut stream1).await.unwrap();
            match env.event {
                EngineEvent::InteractionRequested { .. } => saw_ghost_interaction = true,
                EngineEvent::TurnFinished {
                    turn_id, reason, ..
                } if turn_id == t1 => {
                    assert_eq!(reason, TurnFinishReason::Failed);
                    break;
                }
                _ => {}
            }
        }
        assert!(!saw_ghost_interaction);
        assert!(
            session1
                .snapshot()
                .await
                .unwrap()
                .pending_interactions
                .is_empty()
        );

        let (reply_sent_tx, reply_sent_rx) = oneshot::channel::<()>();
        let reply_sent_slot = Arc::new(Mutex::new(Some(reply_sent_tx)));
        let (allow_drop_tx, allow_drop_rx) = oneshot::channel::<()>();
        let allow_drop_slot = Arc::new(Mutex::new(Some(allow_drop_rx)));

        let drop_after_reply_tool = Arc::new(ScriptedTool {
            name: "drop_after_reply".into(),
            requires_approval: false,
            locks: Vec::new(),
            prepare_delay_ms: 0,
            handler: Box::new({
                let allow_drop_slot = Arc::clone(&allow_drop_slot);
                move |_prepared, sink, _cancel| {
                    let allow_drop_slot = Arc::clone(&allow_drop_slot);
                    Box::pin(async move {
                        let rx = allow_drop_slot.lock().unwrap().take().unwrap();
                        let mut ask_fut = sink.ask_user(sample_ask_user_prompt());
                        let _ = std::future::poll_fn(|cx| {
                            let _ = ask_fut.as_mut().poll(cx);
                            std::task::Poll::Ready(())
                        })
                        .await;
                        let _ = rx.await;
                        drop(ask_fut);
                        Ok(ToolExecutionOutput {
                            status: ToolStatus::Succeeded,
                            content: vec![ContentPart::Text {
                                text: "done".into(),
                            }],
                            metadata: None,
                        })
                    })
                }
            }),
        });
        let adapter2 = Arc::new(RecordingApiAdapter::new(vec![
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::ToolCall(ToolCall {
                    id: CallId::parse("dar0").unwrap(),
                    name: "drop_after_reply".into(),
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
                    text: "ok".into(),
                    provider_state: None,
                }],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            }),
        ]));
        let engine2 = EngineBuilder::new(Arc::new(ExclusiveLockStore::default()))
            .with_clock(Arc::new(StepClock::new(1_000)))
            .with_connection(sample_connection("conn-a"))
            .with_api_adapter(adapter2)
            .with_tool_provider(Arc::new(StaticToolProvider {
                tools: vec![drop_after_reply_tool],
            }))
            .build()
            .unwrap();
        let session2 = engine2
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig {
                    selection: Some(sample_selection("conn-a", "model-a")),
                    ..Default::default()
                },
            })
            .await
            .unwrap();
        let mut stream2 = session2.subscribe(None).await.unwrap();
        let t2 = session2
            .submit_turn(TurnInput::text("reply before drop"))
            .await
            .unwrap();
        let req_id = loop {
            let env = next_event(&mut stream2).await.unwrap();
            if let EngineEvent::InteractionRequested { request } = env.event {
                break request.id;
            }
        };
        session2
            .reply_interaction(
                req_id,
                InteractionResponse::AskUser(AskUserOutcome::Cancelled),
            )
            .await
            .unwrap();
        if let Some(tx) = reply_sent_slot.lock().unwrap().take() {
            let _ = tx.send(());
        }
        let _ = reply_sent_rx.await;
        let _ = allow_drop_tx.send(());

        let mut saw_resolved = false;
        let mut saw_cancelled = false;
        loop {
            let env = next_event(&mut stream2).await.unwrap();
            match env.event {
                EngineEvent::InteractionResolved { id, .. } if id == req_id => {
                    saw_resolved = true;
                }
                EngineEvent::InteractionCancelled { id } if id == req_id => {
                    saw_cancelled = true;
                }
                EngineEvent::TurnFinished {
                    turn_id, reason, ..
                } if turn_id == t2 => {
                    assert_eq!(reason, TurnFinishReason::Completed);
                    break;
                }
                _ => {}
            }
        }
        assert!(saw_resolved);
        assert!(!saw_cancelled);

        let store3 = Arc::new(ExclusiveLockStore::default());
        let (append_entered_tx, append_entered_rx) = oneshot::channel();
        let (append_release_tx, append_release_rx) = oneshot::channel();
        *store3.tool_append_entered.lock().unwrap() = Some(append_entered_tx);
        *store3.tool_append_release.lock().unwrap() = Some(append_release_rx);

        let fast_writer_holder = Arc::new(ScriptedTool {
            name: "hold_writer".into(),
            requires_approval: false,
            locks: Vec::new(),
            prepare_delay_ms: 0,
            handler: Box::new(|_prepared, _sink, _cancel| {
                Box::pin(async move {
                    Ok(ToolExecutionOutput {
                        status: ToolStatus::Succeeded,
                        content: vec![],
                        metadata: None,
                    })
                })
            }),
        });
        let pending_ask = Arc::new(ScriptedTool {
            name: "pending_ask".into(),
            requires_approval: false,
            locks: Vec::new(),
            prepare_delay_ms: 0,
            handler: Box::new(|_prepared, sink, _cancel| {
                Box::pin(async move {
                    let _ = sink.ask_user(sample_ask_user_prompt()).await?;
                    Ok(ToolExecutionOutput {
                        status: ToolStatus::Succeeded,
                        content: vec![],
                        metadata: None,
                    })
                })
            }),
        });
        let adapter3 = Arc::new(RecordingApiAdapter::new(vec![Ok(GenerationOutcome {
            parts: vec![
                AssistantPart::ToolCall(ToolCall {
                    id: CallId::parse("hw0").unwrap(),
                    name: "hold_writer".into(),
                    arguments: json!({}),
                    provider_state: None,
                }),
                AssistantPart::ToolCall(ToolCall {
                    id: CallId::parse("pa1").unwrap(),
                    name: "pending_ask".into(),
                    arguments: json!({}),
                    provider_state: None,
                }),
            ],
            status: ResponseStatus::Completed,
            reason: None,
            usage: None,
            effective_service_tier: None,
        })]));
        let engine3 = EngineBuilder::new(store3)
            .with_clock(Arc::new(StepClock::new(1_000)))
            .with_connection(sample_connection("conn-a"))
            .with_api_adapter(adapter3)
            .with_tool_provider(Arc::new(StaticToolProvider {
                tools: vec![fast_writer_holder, pending_ask],
            }))
            .build()
            .unwrap();
        let session3 = engine3
            .create_session(CreateSessionRequest {
                cwd: PathBuf::from("/workspace"),
                config: SessionConfig {
                    selection: Some(sample_selection("conn-a", "model-a")),
                    ..Default::default()
                },
            })
            .await
            .unwrap();
        let mut stream3 = session3.subscribe(None).await.unwrap();
        let t3 = session3
            .submit_turn(TurnInput::text("writer gated ask interrupt"))
            .await
            .unwrap();

        tokio::time::timeout(Duration::from_secs(5), append_entered_rx)
            .await
            .unwrap()
            .unwrap();
        let ask_id = loop {
            let env = next_event(&mut stream3).await.unwrap();
            if let EngineEvent::InteractionRequested { request } = env.event
                && matches!(request.kind, InteractionKind::AskUser(_))
            {
                break request.id;
            }
        };

        let interrupt_task = tokio::spawn({
            let session3 = Arc::clone(&session3);
            async move { session3.interrupt().await }
        });
        tokio::time::sleep(Duration::from_millis(20)).await;
        let mid_snap = session3.snapshot().await.unwrap();
        assert_eq!(mid_snap.pending_interactions.len(), 1);
        assert_eq!(mid_snap.pending_interactions[0].id, ask_id);

        let _ = append_release_tx.send(());
        interrupt_task.await.unwrap().unwrap();
        let mut saw_stray_cancel = false;
        loop {
            let env = next_event(&mut stream3).await.unwrap();
            match env.event {
                EngineEvent::InteractionCancelled { .. } => saw_stray_cancel = true,
                EngineEvent::TurnFinished {
                    turn_id, reason, ..
                } if turn_id == t3 => {
                    assert_eq!(reason, TurnFinishReason::Interrupted);
                    break;
                }
                _ => {}
            }
        }
        assert!(!saw_stray_cancel);
        assert!(
            session3
                .snapshot()
                .await
                .unwrap()
                .pending_interactions
                .is_empty()
        );
    });
}

#[test]
fn sec1_orphan_evaluation_error_stays_isolated_across_projection_fork_and_compaction() {
    block_on(async {
        struct SecretFailPolicy;

        #[async_trait]
        impl ApprovalPolicy for SecretFailPolicy {
            fn name(&self) -> &str {
                "secret-jev"
            }

            async fn evaluate(
                &self,
                _ctx: &ApprovalContext,
                _cancel: CancellationToken,
            ) -> Result<ApprovalDecision> {
                Err(EngineError::new(
                    ErrorCode::ProviderUnavailable,
                    "http://10.9.9.9/secret-endpoint failed",
                )
                .retryable(true)
                .with_detail("token", "supersecret-value"))
            }
        }

        struct CaptureCompact {
            armed: AtomicBool,
            records: Mutex<Vec<Record>>,
        }

        #[async_trait]
        impl CompactionStrategy for CaptureCompact {
            fn name(&self) -> &str {
                "capture-orphan"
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
                        fingerprint: Some("fp-orphan-eval".into()),
                    },
                }
            }

            async fn compact(
                &self,
                input: CompactionInput,
                _cancel: CancellationToken,
            ) -> Result<CompactionResult> {
                *self.records.lock().unwrap() = input.records;
                Ok(CompactionResult {
                    boundary: input.boundary,
                    summary: "compacted orphan".into(),
                    usage: None,
                    wait_duration_ms: 0,
                    completed_in_background: false,
                })
            }
        }

        let store = Arc::new(ExclusiveLockStore::default());
        store.fail_tool_append.store(true, Ordering::SeqCst);
        let adapter = Arc::new(RecordingApiAdapter::new(vec![
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::ToolCall(ToolCall {
                    id: CallId::parse("call-orphan-eval").unwrap(),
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
                    text: "next turn ok".into(),
                    provider_state: None,
                }],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            }),
        ]));
        let compaction = Arc::new(CaptureCompact {
            armed: AtomicBool::new(false),
            records: Mutex::new(Vec::new()),
        });
        let tool = Arc::new(SimpleApprovalTool {
            name: "guarded".into(),
            requires_approval: true,
        });

        let engine = EngineBuilder::new(Arc::clone(&store) as _)
            .with_clock(Arc::new(StepClock::new(1_000)))
            .with_connection(sample_connection("conn-a"))
            .with_api_adapter(Arc::clone(&adapter) as _)
            .with_tool_provider(Arc::new(StaticToolProvider { tools: vec![tool] }))
            .with_approval_policy(Arc::new(SecretFailPolicy))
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

        let t1 = session
            .submit_turn(TurnInput::text("trigger orphan"))
            .await
            .unwrap();
        assert_eq!(
            wait_turn_finished(&session, t1).await,
            TurnFinishReason::Failed
        );

        let snap = session.snapshot().await.unwrap();
        assert!(!snap.records.iter().any(|r| matches!(r, Record::Tool(_))));
        assert!(
            snap.records
                .iter()
                .any(|r| matches!(r, Record::Approval(_)))
        );

        store.fail_tool_append.store(false, Ordering::SeqCst);
        let t2 = session
            .submit_turn(TurnInput::text("continue"))
            .await
            .unwrap();
        assert_eq!(
            wait_turn_finished(&session, t2).await,
            TurnFinishReason::Completed
        );
        let reqs = adapter.take_requests();
        let req_json = serde_json::to_string(&reqs[1].messages).unwrap();
        assert!(!req_json.contains("10.9.9.9"));
        assert!(!req_json.contains("supersecret-value"));
        let projected: Vec<_> = reqs[1]
            .messages
            .iter()
            .flat_map(|m| m.parts.iter())
            .filter_map(|p| match p {
                InputPart::ToolResult(tr) => Some(tr),
                _ => None,
            })
            .collect();
        assert_eq!(projected.len(), 1);
        assert_eq!(projected[0].status, ToolStatus::Denied);
        assert_eq!(projected[0].metadata, None);
        assert_eq!(
            projected[0].content,
            vec![ContentPart::Text {
                text: "approval policy evaluation failed".into(),
            }]
        );

        let child = engine
            .fork_session(session.id(), None, SessionConfig::default())
            .await
            .unwrap();
        let child_snap = child.snapshot().await.unwrap();
        let child_json = serde_json::to_string(&child_snap.records).unwrap();
        assert!(!child_json.contains("10.9.9.9"));
        assert!(!child_json.contains("supersecret-value"));
        let child_tool = child_snap
            .records
            .iter()
            .find_map(|r| match r {
                Record::Tool(t) => Some(&t.result),
                _ => None,
            })
            .expect("orphan evaluation error materialized in fork");
        assert_eq!(child_tool.status, ToolStatus::Denied);
        assert_eq!(child_tool.metadata, None);
        assert_eq!(
            child_tool.content,
            vec![ContentPart::Text {
                text: "approval policy evaluation failed".into(),
            }]
        );

        compaction.armed.store(true, Ordering::SeqCst);
        session.compact().await.unwrap();
        let compact_records = compaction.records.lock().unwrap();
        let compact_json = serde_json::to_string(&*compact_records).unwrap();
        assert!(!compact_json.contains("10.9.9.9"));
        assert!(!compact_json.contains("supersecret-value"));
        let compact_tool = compact_records
            .iter()
            .find_map(|r| match r {
                Record::Tool(t) => Some(&t.result),
                _ => None,
            })
            .expect("orphan evaluation error materialized in compaction");
        assert_eq!(compact_tool.status, ToolStatus::Denied);
        assert_eq!(compact_tool.metadata, None);
        assert_eq!(
            compact_tool.content,
            vec![ContentPart::Text {
                text: "approval policy evaluation failed".into(),
            }]
        );
    });
}

#[test]
fn bug05_denied_middle_call_waits_for_lock_predecessor_before_unblocking_successor() {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(async {
            struct HeadAskMidDenyPolicy {
                mid_evaluated: Mutex<Option<oneshot::Sender<()>>>,
                tail_evaluated: Mutex<Option<oneshot::Sender<()>>>,
            }

            #[async_trait]
            impl ApprovalPolicy for HeadAskMidDenyPolicy {
                fn name(&self) -> &str {
                    "head-ask-mid-deny"
                }

                async fn evaluate(
                    &self,
                    ctx: &ApprovalContext,
                    _cancel: CancellationToken,
                ) -> Result<ApprovalDecision> {
                    match ctx.prepared.call.name.as_str() {
                        "head_tool" => Ok(ApprovalDecision::AskInteraction),
                        "mid_denied" => {
                            if let Some(tx) = self.mid_evaluated.lock().unwrap().take() {
                                let _ = tx.send(());
                            }
                            Ok(ApprovalDecision::Deny {
                                reason: "policy denied middle".into(),
                                evidence: Map::new(),
                            })
                        }
                        _ => {
                            if let Some(tx) = self.tail_evaluated.lock().unwrap().take() {
                                let _ = tx.send(());
                            }
                            Ok(ApprovalDecision::Allow {
                                reason: None,
                                evidence: Map::new(),
                            })
                        }
                    }
                }
            }

            let shared_lock = ResourceLock::new("same-file");
            let events = Arc::new(Mutex::new(Vec::<String>::new()));
            let tail_runs = Arc::new(AtomicUsize::new(0));
            let (head_entered_tx, head_entered_rx) = oneshot::channel::<()>();
            let (head_release_tx, head_release_rx) = oneshot::channel::<()>();
            let (mid_eval_tx, mid_eval_rx) = oneshot::channel::<()>();
            let (tail_eval_tx, tail_eval_rx) = oneshot::channel::<()>();
            let head_entered_slot = Arc::new(Mutex::new(Some(head_entered_tx)));
            let head_release_slot = Arc::new(Mutex::new(Some(head_release_rx)));

            let head_tool = Arc::new(ScriptedTool {
                name: "head_tool".into(),
                requires_approval: true,
                locks: vec![shared_lock.clone()],
                prepare_delay_ms: 0,
                handler: Box::new({
                    let events = Arc::clone(&events);
                    let head_entered_slot = Arc::clone(&head_entered_slot);
                    let head_release_slot = Arc::clone(&head_release_slot);
                    move |_prepared, _sink, _cancel| {
                        let events = Arc::clone(&events);
                        let head_entered_slot = Arc::clone(&head_entered_slot);
                        let head_release_slot = Arc::clone(&head_release_slot);
                        Box::pin(async move {
                            events.lock().unwrap().push("head-start".into());
                            if let Some(tx) = head_entered_slot.lock().unwrap().take() {
                                let _ = tx.send(());
                            }
                            let rx = head_release_slot.lock().unwrap().take();
                            if let Some(rx) = rx {
                                let _ = rx.await;
                            }
                            events.lock().unwrap().push("head-end".into());
                            Ok(ToolExecutionOutput {
                                status: ToolStatus::Succeeded,
                                content: vec![ContentPart::Text {
                                    text: "head".into(),
                                }],
                                metadata: None,
                            })
                        })
                    }
                }),
            });
            let mid_denied = Arc::new(ScriptedTool {
                name: "mid_denied".into(),
                requires_approval: true,
                locks: vec![shared_lock.clone()],
                prepare_delay_ms: 0,
                handler: Box::new(|_prepared, _sink, _cancel| {
                    Box::pin(async move {
                        panic!("denied middle tool must not execute");
                    })
                }),
            });
            let tail_tool = Arc::new(ScriptedTool {
                name: "tail_tool".into(),
                requires_approval: true,
                locks: vec![shared_lock],
                prepare_delay_ms: 0,
                handler: Box::new({
                    let events = Arc::clone(&events);
                    let tail_runs = Arc::clone(&tail_runs);
                    move |_prepared, _sink, _cancel| {
                        let events = Arc::clone(&events);
                        let tail_runs = Arc::clone(&tail_runs);
                        Box::pin(async move {
                            tail_runs.fetch_add(1, Ordering::SeqCst);
                            events.lock().unwrap().push("tail-start".into());
                            events.lock().unwrap().push("tail-end".into());
                            Ok(ToolExecutionOutput {
                                status: ToolStatus::Succeeded,
                                content: vec![ContentPart::Text {
                                    text: "tail".into(),
                                }],
                                metadata: None,
                            })
                        })
                    }
                }),
            });

            let adapter = Arc::new(RecordingApiAdapter::new(vec![
                Ok(GenerationOutcome {
                    parts: vec![
                        AssistantPart::ToolCall(ToolCall {
                            id: CallId::parse("c0").unwrap(),
                            name: "head_tool".into(),
                            arguments: json!({}),
                            provider_state: None,
                        }),
                        AssistantPart::ToolCall(ToolCall {
                            id: CallId::parse("c1").unwrap(),
                            name: "mid_denied".into(),
                            arguments: json!({}),
                            provider_state: None,
                        }),
                        AssistantPart::ToolCall(ToolCall {
                            id: CallId::parse("c2").unwrap(),
                            name: "tail_tool".into(),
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
                        text: "done".into(),
                        provider_state: None,
                    }],
                    status: ResponseStatus::Completed,
                    reason: None,
                    usage: None,
                    effective_service_tier: None,
                }),
            ]));

            let engine = EngineBuilder::new(Arc::new(ExclusiveLockStore::default()))
                .with_clock(Arc::new(StepClock::new(1_000)))
                .with_connection(sample_connection("conn-a"))
                .with_api_adapter(adapter)
                .with_approval_policy(Arc::new(HeadAskMidDenyPolicy {
                    mid_evaluated: Mutex::new(Some(mid_eval_tx)),
                    tail_evaluated: Mutex::new(Some(tail_eval_tx)),
                }))
                .with_tool_provider(Arc::new(StaticToolProvider {
                    tools: vec![head_tool, mid_denied, tail_tool],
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
                .submit_turn(TurnInput::text("head ask, mid deny, tail run"))
                .await
                .unwrap();

            let mut approval_id = None;
            let mut saw_c2_approval = false;
            tokio::time::timeout(Duration::from_secs(5), async {
                while approval_id.is_none() || !saw_c2_approval {
                    let env = next_event(&mut stream).await.unwrap();
                    match env.event {
                        EngineEvent::InteractionRequested { request }
                            if matches!(request.kind, InteractionKind::ToolApproval { .. }) =>
                        {
                            approval_id = Some(request.id);
                        }
                        EngineEvent::RecordAppended { record }
                            if matches!(
                                record.as_ref(),
                                Record::Approval(audit) if audit.call_id.as_str() == "c2"
                            ) =>
                        {
                            saw_c2_approval = true;
                        }
                        EngineEvent::TurnFinished { reason, error, .. } => {
                            panic!(
                                "turn finished before head approval and c2 approval record: reason={reason:?} error={error:?}"
                            );
                        }
                        _ => {}
                    }
                }
            })
            .await
            .expect("timed out waiting for head approval request and c2 approval record");
            let approval_id = approval_id.unwrap();

            tokio::time::timeout(Duration::from_secs(5), mid_eval_rx)
                .await
                .unwrap()
                .unwrap();
            tokio::time::timeout(Duration::from_secs(5), tail_eval_rx)
                .await
                .unwrap()
                .unwrap();
            for _ in 0..4 {
                tokio::task::yield_now().await;
            }
            assert_eq!(tail_runs.load(Ordering::SeqCst), 0);

            session
                .reply_interaction(
                    approval_id,
                    InteractionResponse::ToolApproval(ToolApprovalDecision::Approve),
                )
                .await
                .unwrap();

            tokio::time::timeout(Duration::from_secs(5), head_entered_rx)
                .await
                .unwrap()
                .unwrap();
            for _ in 0..4 {
                tokio::task::yield_now().await;
            }
            assert_eq!(tail_runs.load(Ordering::SeqCst), 0);

            let _ = head_release_tx.send(());
            assert_eq!(
                wait_turn_finished(&session, turn_id).await,
                TurnFinishReason::Completed
            );
            assert_eq!(tail_runs.load(Ordering::SeqCst), 1);
            assert_eq!(
                *events.lock().unwrap(),
                vec!["head-start", "head-end", "tail-start", "tail-end"]
            );
        });
}

#[test]
fn bug05_denied_and_executed_persist_failures_block_lock_successor_from_executing() {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(async {
            struct DenyFirstPolicy;

            #[async_trait]
            impl ApprovalPolicy for DenyFirstPolicy {
                fn name(&self) -> &str {
                    "deny-first"
                }

                async fn evaluate(
                    &self,
                    _ctx: &ApprovalContext,
                    _cancel: CancellationToken,
                ) -> Result<ApprovalDecision> {
                    Ok(ApprovalDecision::Deny {
                        reason: "denied first".into(),
                        evidence: Map::new(),
                    })
                }
            }

            let store1 = Arc::new(ExclusiveLockStore::default());
            store1.fail_tool_append.store(true, Ordering::SeqCst);
            let (entered1_tx, entered1_rx) = oneshot::channel();
            let (release1_tx, release1_rx) = oneshot::channel();
            *store1.tool_append_entered.lock().unwrap() = Some(entered1_tx);
            *store1.tool_append_release.lock().unwrap() = Some(release1_rx);

            let succ_runs1 = Arc::new(AtomicUsize::new(0));
            let denied_head = Arc::new(ScriptedTool {
                name: "denied_head".into(),
                requires_approval: true,
                locks: vec![ResourceLock::new("persist-deny-lock")],
                prepare_delay_ms: 0,
                handler: Box::new(|_prepared, _sink, _cancel| {
                    Box::pin(async move {
                        panic!("denied head must not execute");
                    })
                }),
            });
            let succ1 = Arc::new(ScriptedTool {
                name: "succ_after_deny".into(),
                requires_approval: false,
                locks: vec![ResourceLock::new("persist-deny-lock")],
                prepare_delay_ms: 0,
                handler: Box::new({
                    let succ_runs1 = Arc::clone(&succ_runs1);
                    move |_prepared, _sink, _cancel| {
                        let succ_runs1 = Arc::clone(&succ_runs1);
                        Box::pin(async move {
                            succ_runs1.fetch_add(1, Ordering::SeqCst);
                            Ok(ToolExecutionOutput {
                                status: ToolStatus::Succeeded,
                                content: vec![],
                                metadata: None,
                            })
                        })
                    }
                }),
            });
            let adapter1 = Arc::new(RecordingApiAdapter::new(vec![Ok(GenerationOutcome {
                parts: vec![
                    AssistantPart::ToolCall(ToolCall {
                        id: CallId::parse("pd0").unwrap(),
                        name: "denied_head".into(),
                        arguments: json!({}),
                        provider_state: None,
                    }),
                    AssistantPart::ToolCall(ToolCall {
                        id: CallId::parse("pd1").unwrap(),
                        name: "succ_after_deny".into(),
                        arguments: json!({}),
                        provider_state: None,
                    }),
                ],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            })]));
            let engine1 = EngineBuilder::new(store1)
                .with_clock(Arc::new(StepClock::new(1_000)))
                .with_connection(sample_connection("conn-a"))
                .with_api_adapter(adapter1)
                .with_approval_policy(Arc::new(DenyFirstPolicy))
                .with_tool_provider(Arc::new(StaticToolProvider {
                    tools: vec![denied_head, succ1],
                }))
                .build()
                .unwrap();
            let session1 = engine1
                .create_session(CreateSessionRequest {
                    cwd: PathBuf::from("/workspace"),
                    config: SessionConfig {
                        selection: Some(sample_selection("conn-a", "model-a")),
                        ..Default::default()
                    },
                })
                .await
                .unwrap();
            let t1 = session1
                .submit_turn(TurnInput::text("persist failure on denied predecessor"))
                .await
                .unwrap();

            tokio::time::timeout(Duration::from_secs(5), entered1_rx)
                .await
                .unwrap()
                .unwrap();
            for _ in 0..4 {
                tokio::task::yield_now().await;
            }
            assert_eq!(succ_runs1.load(Ordering::SeqCst), 0);

            let _ = release1_tx.send(());
            assert_eq!(
                wait_turn_finished(&session1, t1).await,
                TurnFinishReason::Failed
            );
            assert_eq!(succ_runs1.load(Ordering::SeqCst), 0);

            let store2 = Arc::new(ExclusiveLockStore::default());
            store2.fail_tool_append.store(true, Ordering::SeqCst);
            let (entered2_tx, entered2_rx) = oneshot::channel();
            let (release2_tx, release2_rx) = oneshot::channel();
            *store2.tool_append_entered.lock().unwrap() = Some(entered2_tx);
            *store2.tool_append_release.lock().unwrap() = Some(release2_rx);

            let succ_runs2 = Arc::new(AtomicUsize::new(0));
            let exec_head = Arc::new(ScriptedTool {
                name: "exec_head".into(),
                requires_approval: false,
                locks: vec![ResourceLock::new("persist-exec-lock")],
                prepare_delay_ms: 0,
                handler: Box::new(|_prepared, _sink, _cancel| {
                    Box::pin(async move {
                        Ok(ToolExecutionOutput {
                            status: ToolStatus::Succeeded,
                            content: vec![],
                            metadata: None,
                        })
                    })
                }),
            });
            let succ2 = Arc::new(ScriptedTool {
                name: "succ_after_exec".into(),
                requires_approval: false,
                locks: vec![ResourceLock::new("persist-exec-lock")],
                prepare_delay_ms: 0,
                handler: Box::new({
                    let succ_runs2 = Arc::clone(&succ_runs2);
                    move |_prepared, _sink, _cancel| {
                        let succ_runs2 = Arc::clone(&succ_runs2);
                        Box::pin(async move {
                            succ_runs2.fetch_add(1, Ordering::SeqCst);
                            Ok(ToolExecutionOutput {
                                status: ToolStatus::Succeeded,
                                content: vec![],
                                metadata: None,
                            })
                        })
                    }
                }),
            });
            let adapter2 = Arc::new(RecordingApiAdapter::new(vec![Ok(GenerationOutcome {
                parts: vec![
                    AssistantPart::ToolCall(ToolCall {
                        id: CallId::parse("pe0").unwrap(),
                        name: "exec_head".into(),
                        arguments: json!({}),
                        provider_state: None,
                    }),
                    AssistantPart::ToolCall(ToolCall {
                        id: CallId::parse("pe1").unwrap(),
                        name: "succ_after_exec".into(),
                        arguments: json!({}),
                        provider_state: None,
                    }),
                ],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            })]));
            let engine2 = EngineBuilder::new(store2)
                .with_clock(Arc::new(StepClock::new(1_000)))
                .with_connection(sample_connection("conn-a"))
                .with_api_adapter(adapter2)
                .with_tool_provider(Arc::new(StaticToolProvider {
                    tools: vec![exec_head, succ2],
                }))
                .build()
                .unwrap();
            let session2 = engine2
                .create_session(CreateSessionRequest {
                    cwd: PathBuf::from("/workspace"),
                    config: SessionConfig {
                        selection: Some(sample_selection("conn-a", "model-a")),
                        ..Default::default()
                    },
                })
                .await
                .unwrap();
            let t2 = session2
                .submit_turn(TurnInput::text("persist failure on executed predecessor"))
                .await
                .unwrap();

            tokio::time::timeout(Duration::from_secs(5), entered2_rx)
                .await
                .unwrap()
                .unwrap();
            for _ in 0..4 {
                tokio::task::yield_now().await;
            }
            assert_eq!(succ_runs2.load(Ordering::SeqCst), 0);

            let _ = release2_tx.send(());
            assert_eq!(
                wait_turn_finished(&session2, t2).await,
                TurnFinishReason::Failed
            );
            assert_eq!(succ_runs2.load(Ordering::SeqCst), 0);
        });
}

#[test]
fn dq3_batch_failure_drain_cancels_pending_ask_user_and_clears_snapshot() {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(async {
            let store = Arc::new(ExclusiveLockStore::default());
            let (c0_append_entered_tx, c0_append_entered_rx) = oneshot::channel();
            let (c0_append_release_tx, c0_append_release_rx) = oneshot::channel();
            *store.tool_append_entered.lock().unwrap() = Some(c0_append_entered_tx);
            *store.tool_append_release.lock().unwrap() = Some(c0_append_release_rx);

            let (c0_go_tx, c0_go_rx) = oneshot::channel::<()>();
            let (c1_go_tx, c1_go_rx) = oneshot::channel::<()>();
            let (c1_done_tx, c1_done_rx) = oneshot::channel::<()>();
            let c0_go_slot = Arc::new(Mutex::new(Some(c0_go_rx)));
            let c1_go_slot = Arc::new(Mutex::new(Some(c1_go_rx)));
            let c1_done_slot = Arc::new(Mutex::new(Some(c1_done_tx)));

            let fail_tool = Arc::new(ScriptedTool {
                name: "fail_tool".into(),
                requires_approval: false,
                locks: Vec::new(),
                prepare_delay_ms: 0,
                handler: Box::new({
                    let c0_go_slot = Arc::clone(&c0_go_slot);
                    move |_prepared, _sink, _cancel| {
                        let c0_go_slot = Arc::clone(&c0_go_slot);
                        Box::pin(async move {
                            let rx = c0_go_slot.lock().unwrap().take();
                            if let Some(rx) = rx {
                                let _ = rx.await;
                            }
                            Ok(ToolExecutionOutput {
                                status: ToolStatus::Succeeded,
                                content: vec![],
                                metadata: None,
                            })
                        })
                    }
                }),
            });
            let drain_holder = Arc::new(ScriptedTool {
                name: "drain_holder".into(),
                requires_approval: false,
                locks: Vec::new(),
                prepare_delay_ms: 0,
                handler: Box::new({
                    let c1_go_slot = Arc::clone(&c1_go_slot);
                    let c1_done_slot = Arc::clone(&c1_done_slot);
                    move |_prepared, _sink, _cancel| {
                        let c1_go_slot = Arc::clone(&c1_go_slot);
                        let c1_done_slot = Arc::clone(&c1_done_slot);
                        Box::pin(async move {
                            let rx = c1_go_slot.lock().unwrap().take();
                            if let Some(rx) = rx {
                                let _ = rx.await;
                            }
                            if let Some(tx) = c1_done_slot.lock().unwrap().take() {
                                let _ = tx.send(());
                            }
                            Ok(ToolExecutionOutput {
                                status: ToolStatus::Succeeded,
                                content: vec![],
                                metadata: None,
                            })
                        })
                    }
                }),
            });
            let ask_tool = Arc::new(ScriptedTool {
                name: "ask_tool".into(),
                requires_approval: false,
                locks: Vec::new(),
                prepare_delay_ms: 0,
                handler: Box::new(|_prepared, sink, _cancel| {
                    Box::pin(async move {
                        let _ = sink.ask_user(sample_ask_user_prompt()).await?;
                        Ok(ToolExecutionOutput {
                            status: ToolStatus::Succeeded,
                            content: vec![],
                            metadata: None,
                        })
                    })
                }),
            });

            let adapter = Arc::new(RecordingApiAdapter::new(vec![Ok(GenerationOutcome {
                parts: vec![
                    AssistantPart::ToolCall(ToolCall {
                        id: CallId::parse("d0").unwrap(),
                        name: "fail_tool".into(),
                        arguments: json!({}),
                        provider_state: None,
                    }),
                    AssistantPart::ToolCall(ToolCall {
                        id: CallId::parse("d1").unwrap(),
                        name: "drain_holder".into(),
                        arguments: json!({}),
                        provider_state: None,
                    }),
                    AssistantPart::ToolCall(ToolCall {
                        id: CallId::parse("d2").unwrap(),
                        name: "ask_tool".into(),
                        arguments: json!({}),
                        provider_state: None,
                    }),
                ],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            })]));

            let engine = EngineBuilder::new(Arc::clone(&store) as _)
                .with_clock(Arc::new(StepClock::new(1_000)))
                .with_connection(sample_connection("conn-a"))
                .with_api_adapter(adapter)
                .with_tool_provider(Arc::new(StaticToolProvider {
                    tools: vec![fail_tool, drain_holder, ask_tool],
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
                .submit_turn(TurnInput::text("batch failure drain clears ask_user"))
                .await
                .unwrap();

            let ask_id = loop {
                let env = next_event(&mut stream).await.unwrap();
                if let EngineEvent::InteractionRequested { request } = env.event
                    && matches!(request.kind, InteractionKind::AskUser(_))
                {
                    break request.id;
                }
            };

            let _ = c0_go_tx.send(());
            tokio::time::timeout(Duration::from_secs(5), c0_append_entered_rx)
                .await
                .unwrap()
                .unwrap();

            let _ = c1_go_tx.send(());
            tokio::time::timeout(Duration::from_secs(5), c1_done_rx)
                .await
                .unwrap()
                .unwrap();

            let (drain_entered_tx, drain_entered_rx) = oneshot::channel();
            let (drain_release_tx, drain_release_rx) = oneshot::channel();
            *store.tool_append_entered.lock().unwrap() = Some(drain_entered_tx);
            *store.tool_append_release.lock().unwrap() = Some(drain_release_rx);
            store.fail_tool_append.store(true, Ordering::SeqCst);
            let _ = c0_append_release_tx.send(());

            tokio::time::timeout(Duration::from_secs(5), drain_entered_rx)
                .await
                .unwrap()
                .unwrap();

            let immediate_reply_err = session
                .reply_interaction(
                    ask_id,
                    InteractionResponse::AskUser(AskUserOutcome::Cancelled),
                )
                .await
                .unwrap_err();
            assert_eq!(immediate_reply_err.code, ErrorCode::NotFound);

            let mid_snap = session.snapshot().await.unwrap();
            assert_eq!(mid_snap.active_turn, Some(turn_id));
            assert!(mid_snap.pending_interactions.is_empty());

            let mut cancel_count = 0usize;
            tokio::time::timeout(Duration::from_secs(5), async {
                loop {
                    let env = next_event(&mut stream).await.unwrap();
                    if let EngineEvent::InteractionCancelled { id } = env.event
                        && id == ask_id
                    {
                        cancel_count += 1;
                        break;
                    }
                    assert!(
                        !matches!(env.event, EngineEvent::TurnFinished { .. }),
                        "TurnFinished arrived before InteractionCancelled during drain"
                    );
                }
            })
            .await
            .expect("timed out waiting for InteractionCancelled during batch failure drain");

            let _ = drain_release_tx.send(());
            loop {
                let env = next_event(&mut stream).await.unwrap();
                match env.event {
                    EngineEvent::InteractionCancelled { id } if id == ask_id => {
                        cancel_count += 1;
                    }
                    EngineEvent::TurnFinished {
                        turn_id: finished_turn,
                        reason,
                        ..
                    } if finished_turn == turn_id => {
                        assert_eq!(reason, TurnFinishReason::Failed);
                        break;
                    }
                    _ => {}
                }
            }
            assert_eq!(cancel_count, 1);
        });
}

#[test]
fn bug05_predecessor_panic_reports_failed_not_interrupted_when_dependent_sees_closed_gate_first() {
    block_on(async {
        for iter in 0..20 {
            let lock = ResourceLock::new(format!("panic-gate-race-{iter}"));
            let succ_runs = Arc::new(AtomicUsize::new(0));
            let panic_head = Arc::new(ScriptedTool {
                name: "panic_head".into(),
                requires_approval: false,
                locks: vec![lock.clone()],
                prepare_delay_ms: 0,
                handler: Box::new(|_prepared, _sink, _cancel| {
                    Box::pin(async move {
                        tokio::task::yield_now().await;
                        panic!("predecessor panic in execute");
                    })
                }),
            });
            let succ = Arc::new(ScriptedTool {
                name: "succ".into(),
                requires_approval: false,
                locks: vec![lock],
                prepare_delay_ms: 0,
                handler: Box::new({
                    let succ_runs = Arc::clone(&succ_runs);
                    move |_prepared, _sink, _cancel| {
                        let succ_runs = Arc::clone(&succ_runs);
                        Box::pin(async move {
                            succ_runs.fetch_add(1, Ordering::SeqCst);
                            Ok(ToolExecutionOutput {
                                status: ToolStatus::Succeeded,
                                content: vec![],
                                metadata: None,
                            })
                        })
                    }
                }),
            });
            let adapter = Arc::new(RecordingApiAdapter::new(vec![Ok(GenerationOutcome {
                parts: vec![
                    AssistantPart::ToolCall(ToolCall {
                        id: CallId::parse("p0").unwrap(),
                        name: "panic_head".into(),
                        arguments: json!({}),
                        provider_state: None,
                    }),
                    AssistantPart::ToolCall(ToolCall {
                        id: CallId::parse("p1").unwrap(),
                        name: "succ".into(),
                        arguments: json!({}),
                        provider_state: None,
                    }),
                ],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            })]));
            let engine = EngineBuilder::new(Arc::new(ExclusiveLockStore::default()))
                .with_clock(Arc::new(StepClock::new(1_000)))
                .with_connection(sample_connection("conn-a"))
                .with_api_adapter(adapter)
                .with_tool_provider(Arc::new(StaticToolProvider {
                    tools: vec![panic_head, succ],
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
                .submit_turn(TurnInput::text("panic predecessor"))
                .await
                .unwrap();
            loop {
                let env = next_event(&mut stream).await.unwrap();
                if let EngineEvent::TurnFinished {
                    turn_id: finished_turn,
                    reason,
                    error,
                } = env.event
                    && finished_turn == turn_id
                {
                    assert_eq!(reason, TurnFinishReason::Failed);
                    assert_eq!(
                        error.expect("internal error expected").code,
                        ErrorCode::Internal
                    );
                    break;
                }
            }
            assert_eq!(succ_runs.load(Ordering::SeqCst), 0);
        }
    });
}

#[test]
fn bug05_read_only_denied_middle_call_preserves_transitive_lock_order_and_blocks_on_persist_failure()
 {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(async {
            type ToolExecFuture = Pin<Box<dyn Future<Output = Result<ToolExecutionOutput>> + Send>>;
            type ReadOnlyHandler = Box<dyn Fn() -> ToolExecFuture + Send + Sync>;

            struct ReadOnlyTool {
                name: String,
                read_only: bool,
                requires_approval: bool,
                locks: Vec<ResourceLock>,
                handler: ReadOnlyHandler,
            }

            #[async_trait]
            impl Tool for ReadOnlyTool {
                fn definition(&self) -> ToolDefinition {
                    ToolDefinition {
                        name: self.name.clone(),
                        description: "read-only order tool".into(),
                        parameters: json!({"type": "object"}),
                        strict: None,
                        read_only: self.read_only,
                    }
                }

                async fn prepare(
                    &self,
                    call: &ToolCall,
                    _ctx: &ToolContext,
                ) -> Result<PreparedToolCall> {
                    Ok(PreparedToolCall {
                        call: call.clone(),
                        preview: ToolApprovalPreview::default(),
                        locks: self.locks.clone(),
                        requires_approval: self.requires_approval,
                        read_only: self.read_only,
                        validated_input: json!({}),
                    })
                }

                async fn execute(
                    &self,
                    _prepared: PreparedToolCall,
                    _ctx: &ToolContext,
                    _sink: &dyn ToolExecutionSink,
                    _cancel: CancellationToken,
                ) -> Result<ToolExecutionOutput> {
                    (self.handler)().await
                }
            }

            struct AskForAToolPolicy;

            #[async_trait]
            impl ApprovalPolicy for AskForAToolPolicy {
                fn name(&self) -> &str {
                    "ask-a"
                }

                async fn evaluate(
                    &self,
                    ctx: &ApprovalContext,
                    _cancel: CancellationToken,
                ) -> Result<ApprovalDecision> {
                    if ctx.prepared.call.name == "tool_a" {
                        Ok(ApprovalDecision::AskInteraction)
                    } else {
                        Ok(ApprovalDecision::Allow {
                            reason: None,
                            evidence: Map::new(),
                        })
                    }
                }
            }

            let lock_x = ResourceLock::new("ro-x");
            let lock_y = ResourceLock::new("ro-y");
            let trace = Arc::new(Mutex::new(Vec::<String>::new()));
            let c_runs = Arc::new(AtomicUsize::new(0));
            let (a_entered_tx, a_entered_rx) = oneshot::channel::<()>();
            let (a_release_tx, a_release_rx) = oneshot::channel::<()>();
            let a_entered_slot = Arc::new(Mutex::new(Some(a_entered_tx)));
            let a_release_slot = Arc::new(Mutex::new(Some(a_release_rx)));

            let tool_a = Arc::new(ReadOnlyTool {
                name: "tool_a".into(),
                read_only: true,
                requires_approval: true,
                locks: vec![lock_x.clone()],
                handler: Box::new({
                    let trace = Arc::clone(&trace);
                    let a_entered_slot = Arc::clone(&a_entered_slot);
                    let a_release_slot = Arc::clone(&a_release_slot);
                    move || {
                        let trace = Arc::clone(&trace);
                        let a_entered_slot = Arc::clone(&a_entered_slot);
                        let a_release_slot = Arc::clone(&a_release_slot);
                        Box::pin(async move {
                            trace.lock().unwrap().push("A-start".into());
                            if let Some(tx) = a_entered_slot.lock().unwrap().take() {
                                let _ = tx.send(());
                            }
                            let rx = a_release_slot.lock().unwrap().take();
                            if let Some(rx) = rx {
                                let _ = rx.await;
                            }
                            trace.lock().unwrap().push("A-end".into());
                            Ok(ToolExecutionOutput {
                                status: ToolStatus::Succeeded,
                                content: vec![ContentPart::Text { text: "a".into() }],
                                metadata: None,
                            })
                        })
                    }
                }),
            });
            let tool_b = Arc::new(ReadOnlyTool {
                name: "tool_b".into(),
                read_only: false,
                requires_approval: false,
                locks: vec![lock_x, lock_y.clone()],
                handler: Box::new(|| {
                    Box::pin(async move {
                        panic!("read-only denied tool B must not execute");
                    })
                }),
            });
            let tool_c = Arc::new(ReadOnlyTool {
                name: "tool_c".into(),
                read_only: true,
                requires_approval: false,
                locks: vec![lock_y.clone()],
                handler: Box::new({
                    let trace = Arc::clone(&trace);
                    let c_runs = Arc::clone(&c_runs);
                    move || {
                        let trace = Arc::clone(&trace);
                        let c_runs = Arc::clone(&c_runs);
                        Box::pin(async move {
                            c_runs.fetch_add(1, Ordering::SeqCst);
                            trace.lock().unwrap().push("C-start".into());
                            trace.lock().unwrap().push("C-end".into());
                            Ok(ToolExecutionOutput {
                                status: ToolStatus::Succeeded,
                                content: vec![ContentPart::Text { text: "c".into() }],
                                metadata: None,
                            })
                        })
                    }
                }),
            });

            let adapter1 = Arc::new(RecordingApiAdapter::new(vec![
                Ok(GenerationOutcome {
                    parts: vec![
                        AssistantPart::ToolCall(ToolCall {
                            id: CallId::parse("ro-a").unwrap(),
                            name: "tool_a".into(),
                            arguments: json!({}),
                            provider_state: None,
                        }),
                        AssistantPart::ToolCall(ToolCall {
                            id: CallId::parse("ro-b").unwrap(),
                            name: "tool_b".into(),
                            arguments: json!({}),
                            provider_state: None,
                        }),
                        AssistantPart::ToolCall(ToolCall {
                            id: CallId::parse("ro-c").unwrap(),
                            name: "tool_c".into(),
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
                        text: "done".into(),
                        provider_state: None,
                    }],
                    status: ResponseStatus::Completed,
                    reason: None,
                    usage: None,
                    effective_service_tier: None,
                }),
            ]));
            let engine1 = EngineBuilder::new(Arc::new(ExclusiveLockStore::default()))
                .with_clock(Arc::new(StepClock::new(1_000)))
                .with_connection(sample_connection("conn-a"))
                .with_api_adapter(adapter1)
                .with_approval_policy(Arc::new(AskForAToolPolicy))
                .with_tool_provider(Arc::new(StaticToolProvider {
                    tools: vec![tool_a, tool_b, tool_c],
                }))
                .build()
                .unwrap();
            let session1 = engine1
                .create_session(CreateSessionRequest {
                    cwd: PathBuf::from("/workspace"),
                    config: SessionConfig {
                        selection: Some(sample_selection("conn-a", "model-a")),
                        read_only: true,
                        ..Default::default()
                    },
                })
                .await
                .unwrap();
            let mut stream1 = session1.subscribe(None).await.unwrap();
            let t1 = session1
                .submit_turn(TurnInput::text("read-only transitive lock order"))
                .await
                .unwrap();

            let approval_id = loop {
                let env = next_event(&mut stream1).await.unwrap();
                if let EngineEvent::InteractionRequested { request } = env.event
                    && matches!(request.kind, InteractionKind::ToolApproval { .. })
                {
                    break request.id;
                }
            };
            for _ in 0..4 {
                tokio::task::yield_now().await;
            }
            assert!(
                !session1
                    .snapshot()
                    .await
                    .unwrap()
                    .records
                    .iter()
                    .any(|r| matches!(r, Record::Tool(_)))
            );
            assert_eq!(c_runs.load(Ordering::SeqCst), 0);

            session1
                .reply_interaction(
                    approval_id,
                    InteractionResponse::ToolApproval(ToolApprovalDecision::Approve),
                )
                .await
                .unwrap();
            tokio::time::timeout(Duration::from_secs(5), a_entered_rx)
                .await
                .unwrap()
                .unwrap();
            for _ in 0..4 {
                tokio::task::yield_now().await;
            }
            assert!(
                !session1
                    .snapshot()
                    .await
                    .unwrap()
                    .records
                    .iter()
                    .any(|r| matches!(r, Record::Tool(_)))
            );
            assert_eq!(c_runs.load(Ordering::SeqCst), 0);

            let _ = a_release_tx.send(());
            assert_eq!(
                wait_turn_finished(&session1, t1).await,
                TurnFinishReason::Completed
            );
            assert_eq!(c_runs.load(Ordering::SeqCst), 1);
            assert_eq!(
                *trace.lock().unwrap(),
                vec!["A-start", "A-end", "C-start", "C-end"]
            );
            let persisted_tools: Vec<(String, ToolStatus)> = session1
                .snapshot()
                .await
                .unwrap()
                .records
                .iter()
                .filter_map(|r| match r {
                    Record::Tool(t) => Some((t.call.id.as_str().to_string(), t.result.status)),
                    _ => None,
                })
                .collect();
            assert_eq!(
                persisted_tools,
                vec![
                    ("ro-a".into(), ToolStatus::Succeeded),
                    ("ro-b".into(), ToolStatus::Denied),
                    ("ro-c".into(), ToolStatus::Succeeded),
                ]
            );

            let store2 = Arc::new(ExclusiveLockStore::default());
            store2.fail_tool_append.store(true, Ordering::SeqCst);
            let (entered2_tx, entered2_rx) = oneshot::channel();
            let (release2_tx, release2_rx) = oneshot::channel();
            *store2.tool_append_entered.lock().unwrap() = Some(entered2_tx);
            *store2.tool_append_release.lock().unwrap() = Some(release2_rx);
            let c_runs2 = Arc::new(AtomicUsize::new(0));

            let ro_deny_head = Arc::new(ReadOnlyTool {
                name: "ro_deny_head".into(),
                read_only: false,
                requires_approval: false,
                locks: vec![lock_y.clone()],
                handler: Box::new(|| {
                    Box::pin(async move {
                        panic!("read-only denied head must not execute");
                    })
                }),
            });
            let ro_succ = Arc::new(ReadOnlyTool {
                name: "ro_succ".into(),
                read_only: true,
                requires_approval: false,
                locks: vec![lock_y],
                handler: Box::new({
                    let c_runs2 = Arc::clone(&c_runs2);
                    move || {
                        let c_runs2 = Arc::clone(&c_runs2);
                        Box::pin(async move {
                            c_runs2.fetch_add(1, Ordering::SeqCst);
                            Ok(ToolExecutionOutput {
                                status: ToolStatus::Succeeded,
                                content: vec![],
                                metadata: None,
                            })
                        })
                    }
                }),
            });
            let adapter2 = Arc::new(RecordingApiAdapter::new(vec![Ok(GenerationOutcome {
                parts: vec![
                    AssistantPart::ToolCall(ToolCall {
                        id: CallId::parse("rof0").unwrap(),
                        name: "ro_deny_head".into(),
                        arguments: json!({}),
                        provider_state: None,
                    }),
                    AssistantPart::ToolCall(ToolCall {
                        id: CallId::parse("rof1").unwrap(),
                        name: "ro_succ".into(),
                        arguments: json!({}),
                        provider_state: None,
                    }),
                ],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
            })]));
            let engine2 = EngineBuilder::new(store2)
                .with_clock(Arc::new(StepClock::new(1_000)))
                .with_connection(sample_connection("conn-a"))
                .with_api_adapter(adapter2)
                .with_tool_provider(Arc::new(StaticToolProvider {
                    tools: vec![ro_deny_head, ro_succ],
                }))
                .build()
                .unwrap();
            let session2 = engine2
                .create_session(CreateSessionRequest {
                    cwd: PathBuf::from("/workspace"),
                    config: SessionConfig {
                        selection: Some(sample_selection("conn-a", "model-a")),
                        read_only: true,
                        ..Default::default()
                    },
                })
                .await
                .unwrap();
            let t2 = session2
                .submit_turn(TurnInput::text(
                    "read-only persist failure blocks successor",
                ))
                .await
                .unwrap();
            tokio::time::timeout(Duration::from_secs(5), entered2_rx)
                .await
                .unwrap()
                .unwrap();
            for _ in 0..4 {
                tokio::task::yield_now().await;
            }
            assert_eq!(c_runs2.load(Ordering::SeqCst), 0);
            let _ = release2_tx.send(());
            assert_eq!(
                wait_turn_finished(&session2, t2).await,
                TurnFinishReason::Failed
            );
            assert_eq!(c_runs2.load(Ordering::SeqCst), 0);
        });
}

#[test]
fn sec1_policy_named_interaction_with_blank_reason_never_reports_user_denial() {
    block_on(async {
        struct NamedInteractionPolicy;

        #[async_trait]
        impl ApprovalPolicy for NamedInteractionPolicy {
            fn name(&self) -> &str {
                "interaction"
            }

            async fn evaluate(
                &self,
                ctx: &ApprovalContext,
                _cancel: CancellationToken,
            ) -> Result<ApprovalDecision> {
                if ctx.prepared.call.id.as_str() == "call-real-user" {
                    Ok(ApprovalDecision::AskInteraction)
                } else {
                    Ok(ApprovalDecision::Deny {
                        reason: "   ".into(),
                        evidence: Map::new(),
                    })
                }
            }
        }

        let store = Arc::new(ExclusiveLockStore::default());
        store.fail_tool_append.store(true, Ordering::SeqCst);
        let adapter = Arc::new(RecordingApiAdapter::new(vec![
            Ok(GenerationOutcome {
                parts: vec![AssistantPart::ToolCall(ToolCall {
                    id: CallId::parse("call-policy-orphan").unwrap(),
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
                parts: vec![
                    AssistantPart::ToolCall(ToolCall {
                        id: CallId::parse("call-policy-live").unwrap(),
                        name: "guarded".into(),
                        arguments: json!({}),
                        provider_state: None,
                    }),
                    AssistantPart::ToolCall(ToolCall {
                        id: CallId::parse("call-real-user").unwrap(),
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
                    text: "done".into(),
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
            .with_approval_policy(Arc::new(NamedInteractionPolicy))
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

        let t1 = session
            .submit_turn(TurnInput::text("trigger orphan policy denial"))
            .await
            .unwrap();
        assert_eq!(
            wait_turn_finished(&session, t1).await,
            TurnFinishReason::Failed
        );

        store.fail_tool_append.store(false, Ordering::SeqCst);
        let mut stream = session.subscribe(None).await.unwrap();
        let t2 = session
            .submit_turn(TurnInput::text("live policy vs real user denial"))
            .await
            .unwrap();
        let approval_id = loop {
            let env = next_event(&mut stream).await.unwrap();
            if let EngineEvent::InteractionRequested { request } = env.event
                && matches!(request.kind, InteractionKind::ToolApproval { .. })
            {
                break request.id;
            }
        };
        session
            .reply_interaction(
                approval_id,
                InteractionResponse::ToolApproval(ToolApprovalDecision::Deny {
                    reason: Some("   ".into()),
                }),
            )
            .await
            .unwrap();
        assert_eq!(
            wait_turn_finished(&session, t2).await,
            TurnFinishReason::Completed
        );

        let reqs = adapter.take_requests();
        assert_eq!(reqs.len(), 3);
        let projected_results: HashMap<String, Vec<ContentPart>> = reqs[2]
            .messages
            .iter()
            .flat_map(|m| m.parts.iter())
            .filter_map(|p| match p {
                InputPart::ToolResult(tr) => {
                    assert_eq!(tr.metadata, None);
                    Some((tr.call_id.as_str().to_string(), tr.content.clone()))
                }
                _ => None,
            })
            .collect();
        assert_eq!(
            projected_results["call-policy-orphan"],
            vec![ContentPart::Text {
                text: "tool execution denied".into(),
            }]
        );
        assert_eq!(
            projected_results["call-policy-live"],
            vec![ContentPart::Text {
                text: "tool execution denied".into(),
            }]
        );
        assert_eq!(
            projected_results["call-real-user"],
            vec![ContentPart::Text {
                text: "tool execution denied by user".into(),
            }]
        );

        let child = engine
            .fork_session(session.id(), None, SessionConfig::default())
            .await
            .unwrap();
        let child_results: HashMap<String, Vec<ContentPart>> = child
            .snapshot()
            .await
            .unwrap()
            .records
            .iter()
            .filter_map(|r| match r {
                Record::Tool(t) => Some((t.call.id.as_str().to_string(), t.result.content.clone())),
                _ => None,
            })
            .collect();
        assert_eq!(
            child_results["call-policy-orphan"],
            vec![ContentPart::Text {
                text: "tool execution denied".into(),
            }]
        );
        assert_eq!(
            child_results["call-policy-live"],
            vec![ContentPart::Text {
                text: "tool execution denied".into(),
            }]
        );
        assert_eq!(
            child_results["call-real-user"],
            vec![ContentPart::Text {
                text: "tool execution denied by user".into(),
            }]
        );
    });
}

#[test]
fn sec1_restored_legacy_denials_strip_metadata_and_raw_eval_error_across_resume_compact_and_fork() {
    block_on(async {
        struct CaptureLegacyCompact {
            armed: AtomicBool,
            captured: Mutex<Vec<Record>>,
        }

        #[async_trait]
        impl CompactionStrategy for CaptureLegacyCompact {
            fn name(&self) -> &str {
                "capture-legacy"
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
                        fingerprint: Some("fp-legacy-sec1".into()),
                    },
                }
            }

            async fn compact(
                &self,
                input: CompactionInput,
                _cancel: CancellationToken,
            ) -> Result<CompactionResult> {
                *self.captured.lock().unwrap() = input.records;
                Ok(CompactionResult {
                    boundary: input.boundary,
                    summary: "compacted legacy".into(),
                    usage: None,
                    wait_duration_ms: 0,
                    completed_in_background: false,
                })
            }
        }

        let session_id = SessionId::new();
        let turn_id = mewmal_core::TurnId::new();
        let header = SessionHeader {
            id: session_id,
            cwd: PathBuf::from("/workspace"),
            parent_session_id: None,
            created_at_ms: 100,
            version: mewmal_core::record::RECORD_FORMAT_VERSION,
        };
        let call_eval_stored = ToolCall {
            id: CallId::parse("legacy-eval-stored").unwrap(),
            name: "guarded".into(),
            arguments: json!({}),
            provider_state: None,
        };
        let call_policy_stored = ToolCall {
            id: CallId::parse("legacy-policy-stored").unwrap(),
            name: "guarded".into(),
            arguments: json!({}),
            provider_state: None,
        };
        let call_eval_orphan = ToolCall {
            id: CallId::parse("legacy-eval-orphan").unwrap(),
            name: "guarded".into(),
            arguments: json!({}),
            provider_state: None,
        };
        let call_preforked_eval = ToolCall {
            id: CallId::parse("legacy-preforked-eval").unwrap(),
            name: "guarded".into(),
            arguments: json!({}),
            provider_state: None,
        };
        let call_readonly = ToolCall {
            id: CallId::parse("legacy-readonly").unwrap(),
            name: "write_file".into(),
            arguments: json!({}),
            provider_state: None,
        };
        let call_no_audit_no_meta = ToolCall {
            id: CallId::parse("legacy-no-audit-no-meta").unwrap(),
            name: "guarded".into(),
            arguments: json!({}),
            provider_state: None,
        };

        let mut eval_evidence = Map::new();
        eval_evidence.insert(
            "evaluation_error".into(),
            json!({
                "code": "provider_unavailable",
                "retryable": true,
                "details": { "endpoint": "jev-secret" }
            }),
        );
        let mut policy_evidence = Map::new();
        policy_evidence.insert("rule_id".into(), json!("secret-rule-999"));
        let mut orphan_eval_evidence = Map::new();
        orphan_eval_evidence.insert(
            "evaluation_error".into(),
            json!({ "code": "internal", "retryable": false }),
        );
        let readonly_err = EngineError::new(
            ErrorCode::ToolDenied,
            "tool 'write_file' denied because session is read-only",
        )
        .with_detail("reason", "read_only");

        let legacy_records = vec![
            Record::Session(header.clone()),
            Record::Selection(mewmal_core::SelectionChange {
                selection: sample_selection("conn-a", "model-a"),
                created_at_ms: 101,
            }),
            Record::User(mewmal_core::UserMessage {
                turn_id,
                parts: vec![ContentPart::Text {
                    text: "legacy turn".into(),
                }],
                created_at_ms: 102,
            }),
            Record::Assistant(mewmal_core::AssistantResponse {
                turn_id,
                attempt: 1,
                selection: sample_selection("conn-a", "model-a"),
                api_format: ApiFormat::Responses,
                parts: vec![
                    AssistantPart::ToolCall(call_eval_stored.clone()),
                    AssistantPart::ToolCall(call_policy_stored.clone()),
                    AssistantPart::ToolCall(call_eval_orphan.clone()),
                    AssistantPart::ToolCall(call_preforked_eval.clone()),
                    AssistantPart::ToolCall(call_readonly.clone()),
                    AssistantPart::ToolCall(call_no_audit_no_meta.clone()),
                ],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
                created_at_ms: 103,
            }),
            Record::Approval(mewmal_core::ApprovalAudit {
                turn_id,
                call_id: call_eval_stored.id.clone(),
                tool_name: call_eval_stored.name.clone(),
                policy_name: "legacy-policy".into(),
                approved: false,
                reason: Some("http://10.0.0.5:8080/jev connection refused".into()),
                evidence: eval_evidence.clone(),
                created_at_ms: 104,
            }),
            Record::Tool(mewmal_core::ToolExecution {
                turn_id,
                call: call_eval_stored.clone(),
                result: mewmal_core::ToolResult {
                    call_id: call_eval_stored.id.clone(),
                    tool_name: call_eval_stored.name.clone(),
                    status: ToolStatus::Denied,
                    content: vec![ContentPart::Text {
                        text: "http://10.0.0.5:8080/jev connection refused".into(),
                    }],
                    metadata: Some(json!({
                        "reason": "http://10.0.0.5:8080/jev connection refused",
                        "evidence": eval_evidence
                    })),
                },
                created_at_ms: 105,
            }),
            Record::Approval(mewmal_core::ApprovalAudit {
                turn_id,
                call_id: call_policy_stored.id.clone(),
                tool_name: call_policy_stored.name.clone(),
                policy_name: "legacy-policy".into(),
                approved: false,
                reason: Some("blocked by legacy rule".into()),
                evidence: policy_evidence.clone(),
                created_at_ms: 106,
            }),
            Record::Tool(mewmal_core::ToolExecution {
                turn_id,
                call: call_policy_stored.clone(),
                result: mewmal_core::ToolResult {
                    call_id: call_policy_stored.id.clone(),
                    tool_name: call_policy_stored.name.clone(),
                    status: ToolStatus::Denied,
                    content: vec![ContentPart::Text {
                        text: "blocked by legacy rule".into(),
                    }],
                    metadata: Some(json!({
                        "reason": "blocked by legacy rule",
                        "evidence": policy_evidence
                    })),
                },
                created_at_ms: 107,
            }),
            Record::Approval(mewmal_core::ApprovalAudit {
                turn_id,
                call_id: call_eval_orphan.id.clone(),
                tool_name: call_eval_orphan.name.clone(),
                policy_name: "legacy-policy".into(),
                approved: false,
                reason: Some("http://10.0.0.6:9090/internal-auth failed".into()),
                evidence: orphan_eval_evidence,
                created_at_ms: 108,
            }),
            Record::Tool(mewmal_core::ToolExecution {
                turn_id,
                call: call_preforked_eval.clone(),
                result: mewmal_core::ToolResult {
                    call_id: call_preforked_eval.id.clone(),
                    tool_name: call_preforked_eval.name.clone(),
                    status: ToolStatus::Denied,
                    content: vec![ContentPart::Text {
                        text: "http://10.0.0.7/secret-crash".into(),
                    }],
                    metadata: Some(json!({
                        "reason": "http://10.0.0.7/secret-crash",
                        "evidence": {
                            "evaluation_error": {
                                "code": "internal",
                                "retryable": false,
                                "details": { "secret_host": "10.0.0.7" }
                            }
                        }
                    })),
                },
                created_at_ms: 109,
            }),
            Record::Tool(mewmal_core::ToolExecution {
                turn_id,
                call: call_readonly.clone(),
                result: mewmal_core::ToolResult {
                    call_id: call_readonly.id.clone(),
                    tool_name: call_readonly.name.clone(),
                    status: ToolStatus::Denied,
                    content: vec![ContentPart::Text {
                        text: readonly_err.message.clone(),
                    }],
                    metadata: serde_json::to_value(&readonly_err).ok(),
                },
                created_at_ms: 110,
            }),
            Record::Tool(mewmal_core::ToolExecution {
                turn_id,
                call: call_no_audit_no_meta.clone(),
                result: mewmal_core::ToolResult {
                    call_id: call_no_audit_no_meta.id.clone(),
                    tool_name: call_no_audit_no_meta.name.clone(),
                    status: ToolStatus::Denied,
                    content: vec![ContentPart::Text {
                        text: "preserved denial without audit or metadata".into(),
                    }],
                    metadata: None,
                },
                created_at_ms: 111,
            }),
        ];

        let store = Arc::new(ExclusiveLockStore::default());
        store.sessions.lock().unwrap().insert(
            session_id,
            StoredEntry {
                header,
                metadata: SessionMetadata {
                    title: Some("legacy".into()),
                    message_count: 1,
                    updated_at_ms: 110,
                    extra: Map::new(),
                },
                records: legacy_records,
            },
        );

        let adapter = Arc::new(RecordingApiAdapter::new(vec![Ok(GenerationOutcome {
            parts: vec![AssistantPart::Text {
                text: "resumed ok".into(),
                provider_state: None,
            }],
            status: ResponseStatus::Completed,
            reason: None,
            usage: None,
            effective_service_tier: None,
        })]));
        let compaction = Arc::new(CaptureLegacyCompact {
            armed: AtomicBool::new(false),
            captured: Mutex::new(Vec::new()),
        });
        let engine = EngineBuilder::new(Arc::clone(&store) as _)
            .with_clock(Arc::new(StepClock::new(1_000)))
            .with_connection(sample_connection("conn-a"))
            .with_api_adapter(Arc::clone(&adapter) as _)
            .with_compaction_strategy(Arc::clone(&compaction) as _)
            .build()
            .unwrap();

        let session = engine.resume_session(session_id).await.unwrap();
        let next_turn = session
            .submit_turn(TurnInput::text("continue after resume"))
            .await
            .unwrap();
        assert_eq!(
            wait_turn_finished(&session, next_turn).await,
            TurnFinishReason::Completed
        );

        let reqs = adapter.take_requests();
        assert_eq!(reqs.len(), 1);
        let req_json = serde_json::to_string(&reqs[0].messages).unwrap();
        for forbidden in [
            "10.0.0.5",
            "10.0.0.6",
            "10.0.0.7",
            "jev-secret",
            "secret-rule-999",
            "internal-auth",
            "secret-crash",
        ] {
            assert!(
                !req_json.contains(forbidden),
                "projected request leaked {forbidden}: {req_json}"
            );
        }
        let projected: HashMap<String, mewmal_core::ToolResult> = reqs[0]
            .messages
            .iter()
            .flat_map(|m| m.parts.iter())
            .filter_map(|p| match p {
                InputPart::ToolResult(tr) => Some((tr.call_id.as_str().to_string(), tr.clone())),
                _ => None,
            })
            .collect();
        for id in [
            "legacy-eval-stored",
            "legacy-eval-orphan",
            "legacy-preforked-eval",
        ] {
            assert_eq!(projected[id].status, ToolStatus::Denied);
            assert_eq!(projected[id].metadata, None);
            assert_eq!(
                projected[id].content,
                vec![ContentPart::Text {
                    text: "approval policy evaluation failed".into(),
                }]
            );
        }
        assert_eq!(projected["legacy-policy-stored"].metadata, None);
        assert_eq!(
            projected["legacy-policy-stored"].content,
            vec![ContentPart::Text {
                text: "blocked by legacy rule".into(),
            }]
        );
        assert!(projected["legacy-readonly"].metadata.is_some());
        assert_eq!(projected["legacy-no-audit-no-meta"].metadata, None);
        assert_eq!(
            projected["legacy-no-audit-no-meta"].content,
            vec![ContentPart::Text {
                text: "preserved denial without audit or metadata".into(),
            }]
        );

        let child = engine
            .fork_session(session.id(), None, SessionConfig::default())
            .await
            .unwrap();
        let child_snap = child.snapshot().await.unwrap();
        let child_json = serde_json::to_string(&child_snap.records).unwrap();
        for forbidden in [
            "10.0.0.5",
            "10.0.0.6",
            "10.0.0.7",
            "jev-secret",
            "secret-rule-999",
            "internal-auth",
            "secret-crash",
        ] {
            assert!(
                !child_json.contains(forbidden),
                "forked child leaked {forbidden}: {child_json}"
            );
        }
        let child_tools: HashMap<String, mewmal_core::ToolResult> = child_snap
            .records
            .iter()
            .filter_map(|r| match r {
                Record::Tool(t) => Some((t.call.id.as_str().to_string(), t.result.clone())),
                _ => None,
            })
            .collect();
        for id in [
            "legacy-eval-stored",
            "legacy-eval-orphan",
            "legacy-preforked-eval",
        ] {
            assert_eq!(child_tools[id].metadata, None);
            assert_eq!(
                child_tools[id].content,
                vec![ContentPart::Text {
                    text: "approval policy evaluation failed".into(),
                }]
            );
        }
        assert_eq!(child_tools["legacy-policy-stored"].metadata, None);
        assert!(child_tools["legacy-readonly"].metadata.is_some());
        assert_eq!(child_tools["legacy-no-audit-no-meta"].metadata, None);
        assert_eq!(
            child_tools["legacy-no-audit-no-meta"].content,
            vec![ContentPart::Text {
                text: "preserved denial without audit or metadata".into(),
            }]
        );

        compaction.armed.store(true, Ordering::SeqCst);
        session.compact().await.unwrap();
        let compact_records = compaction.captured.lock().unwrap().clone();
        let compact_json = serde_json::to_string(&compact_records).unwrap();
        for forbidden in [
            "10.0.0.5",
            "10.0.0.6",
            "10.0.0.7",
            "jev-secret",
            "secret-rule-999",
            "internal-auth",
            "secret-crash",
        ] {
            assert!(
                !compact_json.contains(forbidden),
                "compaction input leaked {forbidden}: {compact_json}"
            );
        }
        let compact_tools: HashMap<String, mewmal_core::ToolResult> = compact_records
            .iter()
            .filter_map(|r| match r {
                Record::Tool(t) => Some((t.call.id.as_str().to_string(), t.result.clone())),
                _ => None,
            })
            .collect();
        for id in [
            "legacy-eval-stored",
            "legacy-eval-orphan",
            "legacy-preforked-eval",
        ] {
            assert_eq!(compact_tools[id].metadata, None);
            assert_eq!(
                compact_tools[id].content,
                vec![ContentPart::Text {
                    text: "approval policy evaluation failed".into(),
                }]
            );
        }
        assert_eq!(compact_tools["legacy-policy-stored"].metadata, None);
        assert!(compact_tools["legacy-readonly"].metadata.is_some());
        assert_eq!(compact_tools["legacy-no-audit-no-meta"].metadata, None);
        assert_eq!(
            compact_tools["legacy-no-audit-no-meta"].content,
            vec![ContentPart::Text {
                text: "preserved denial without audit or metadata".into(),
            }]
        );

        let source_snap = session.snapshot().await.unwrap();
        let source_audit = source_snap
            .records
            .iter()
            .find_map(|r| match r {
                Record::Approval(a) if a.call_id.as_str() == "legacy-eval-stored" => Some(a),
                _ => None,
            })
            .expect("source approval audit preserved");
        assert_eq!(
            source_audit.evidence["evaluation_error"]["details"]["endpoint"],
            json!("jev-secret")
        );
    });
}
