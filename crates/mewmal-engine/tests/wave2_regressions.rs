use std::collections::{HashMap, HashSet, VecDeque};
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use mewmal_core::{
    ApiFormat, AssistantPart, ConnectionId, CreateSessionRequest, EngineError, ErrorCode, ModelId,
    Record, RequestOptions, ResponseStatus, Result, SessionConfig, SessionHeader, SessionId,
    SessionMetadata, ShellCommandRequest, TurnFinishReason, TurnInput,
    ports::{
        ApiAdapter, BoxOutputStream, CommandHandle, CommandRunner, CommandSpec, DirEntry, Engine,
        ExecExitStatus, ExecutionEnvironment, FileMetadata, FileSystem, GenerationOutcome,
        GenerationSink, InstructionEntry, InstructionProvider, InstructionScope, PreparedRequest,
        ReplacementResult, SessionFilter, SessionStore, SessionSummary, SessionWriter,
    },
};
use mewmal_engine::{Clock, ConnectionProfile, EngineBuilder};
use tokio::sync::oneshot;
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
}

impl RecordingApiAdapter {
    fn new(responses: Vec<Result<GenerationOutcome>>) -> Self {
        Self {
            responses: Mutex::new(responses.into()),
        }
    }
}

#[async_trait]
impl ApiAdapter for RecordingApiAdapter {
    fn format(&self) -> ApiFormat {
        ApiFormat::Responses
    }

    async fn generate(
        &self,
        _request: &PreparedRequest,
        _sink: &dyn GenerationSink,
        _cancel: CancellationToken,
    ) -> Result<GenerationOutcome> {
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
