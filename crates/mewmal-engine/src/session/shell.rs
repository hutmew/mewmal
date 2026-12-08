use std::collections::BTreeMap;
use std::future::{Future, poll_fn};
use std::path::{Path, PathBuf};
use std::pin::{Pin, pin};
use std::sync::Arc;
use std::task::Poll;
use std::time::Duration;

use mewmal_core::{
    EngineError, EngineEvent, ErrorCode, ExecutionId, ProcessSnapshot, ProcessStatus, Record,
    Result, SessionId, ShellCommandRequest, ShellExecution, ToolStatus,
    event::ProcessOrigin,
    ports::{
        BoxOutputStream, CommandHandle, CommandOutputChunk, CommandSpec, ExecExitStatus,
        OutputStreamKind,
    },
};
use tokio::sync::{mpsc, oneshot, watch};
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use super::{SessionCore, SessionInner, SessionRuntime, TurnLifecycle};

const MAX_SHELL_OUTPUT_PREVIEW_BYTES: usize = 16_384;
const MAX_SHELL_OUTPUT_EVENT_BYTES: usize = 16_384;
const TRUNCATED_OUTPUT_PREFIX: &str = "...[output truncated]\n";
const POST_EXIT_OUTPUT_DRAIN_TIMEOUT: Duration = Duration::from_millis(200);
const CLOSE_PROCESS_WAIT_TIMEOUT: Duration = Duration::from_secs(5);
const INITIAL_WAIT_RETRY_BACKOFF: Duration = Duration::from_millis(100);
const MAX_WAIT_RETRY_BACKOFF: Duration = Duration::from_secs(2);

#[derive(Default)]
struct Utf8ChunkDecoder {
    pending: Vec<u8>,
}

impl Utf8ChunkDecoder {
    fn push(&mut self, bytes: &[u8]) -> String {
        if bytes.is_empty() {
            return String::new();
        }
        let mut out = String::new();
        if self.pending.is_empty() {
            let remainder = decode_utf8_prefix(bytes, &mut out);
            self.pending.extend_from_slice(remainder);
            return out;
        }
        let mut combined = std::mem::take(&mut self.pending);
        combined.extend_from_slice(bytes);
        let remainder = decode_utf8_prefix(&combined, &mut out);
        self.pending.extend_from_slice(remainder);
        out
    }

    fn finish(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        self.pending.clear();
        "\u{FFFD}".to_string()
    }
}

#[derive(Default)]
struct StreamUtf8Decoders {
    stdout: Utf8ChunkDecoder,
    stderr: Utf8ChunkDecoder,
    combined: Utf8ChunkDecoder,
}

impl StreamUtf8Decoders {
    fn push(&mut self, stream: OutputStreamKind, bytes: &[u8]) -> String {
        match stream {
            OutputStreamKind::Stdout => self.stdout.push(bytes),
            OutputStreamKind::Stderr => self.stderr.push(bytes),
            OutputStreamKind::Combined => self.combined.push(bytes),
        }
    }

    fn finish(&mut self) -> String {
        let mut out = String::new();
        out.push_str(&self.stdout.finish());
        out.push_str(&self.stderr.finish());
        out.push_str(&self.combined.finish());
        out
    }
}

fn decode_utf8_prefix<'a>(mut input: &'a [u8], out: &mut String) -> &'a [u8] {
    loop {
        match std::str::from_utf8(input) {
            Ok(valid) => {
                out.push_str(valid);
                return &[];
            }
            Err(err) => {
                let valid_up_to = err.valid_up_to();
                if valid_up_to > 0
                    && let Ok(valid) = std::str::from_utf8(&input[..valid_up_to])
                {
                    out.push_str(valid);
                }
                match err.error_len() {
                    Some(invalid_len) => {
                        out.push('\u{FFFD}');
                        input = &input[valid_up_to + invalid_len..];
                    }
                    None => return &input[valid_up_to..],
                }
            }
        }
    }
}

struct BoundedPreview {
    buf: String,
    max_bytes: usize,
    truncated: bool,
}

impl BoundedPreview {
    fn new(max_bytes: usize) -> Self {
        Self {
            buf: String::new(),
            max_bytes,
            truncated: false,
        }
    }

    fn push(&mut self, chunk: &str) {
        if chunk.is_empty() {
            return;
        }
        if !self.truncated && self.buf.len().saturating_add(chunk.len()) <= self.max_bytes {
            self.buf.push_str(chunk);
            return;
        }
        self.truncated = true;
        let tail_budget = self.max_bytes.saturating_sub(TRUNCATED_OUTPUT_PREFIX.len());
        if tail_budget == 0 {
            self.buf.clear();
            return;
        }
        if chunk.len() >= tail_budget {
            let start = ceil_char_boundary(chunk, chunk.len() - tail_budget);
            self.buf.clear();
            self.buf.push_str(&chunk[start..]);
            return;
        }
        self.buf.push_str(chunk);
        if self.buf.len() > tail_budget {
            let start = ceil_char_boundary(&self.buf, self.buf.len() - tail_budget);
            self.buf.drain(..start);
        }
    }

    fn render(&self) -> String {
        if !self.truncated {
            return self.buf.clone();
        }
        if self.max_bytes >= TRUNCATED_OUTPUT_PREFIX.len() {
            let mut rendered =
                String::with_capacity(TRUNCATED_OUTPUT_PREFIX.len() + self.buf.len());
            rendered.push_str(TRUNCATED_OUTPUT_PREFIX);
            rendered.push_str(&self.buf);
            rendered
        } else {
            let end = floor_char_boundary(TRUNCATED_OUTPUT_PREFIX, self.max_bytes);
            TRUNCATED_OUTPUT_PREFIX[..end].to_string()
        }
    }
}

fn ceil_char_boundary(text: &str, mut index: usize) -> usize {
    index = index.min(text.len());
    while index < text.len() && !text.is_char_boundary(index) {
        index += 1;
    }
    index
}

fn floor_char_boundary(text: &str, mut index: usize) -> usize {
    index = index.min(text.len());
    while index > 0 && !text.is_char_boundary(index) {
        index -= 1;
    }
    index
}

fn resolve_shell_cwd(session_cwd: &Path, requested_cwd: Option<&Path>) -> PathBuf {
    match requested_cwd {
        Some(path) if path.is_absolute() => path.to_path_buf(),
        Some(path) => session_cwd.join(path),
        None => session_cwd.to_path_buf(),
    }
}

fn build_shell_command_spec(command: &str, cwd: &Path) -> CommandSpec {
    #[cfg(windows)]
    let (program, args) = (
        "cmd".to_string(),
        vec!["/C".to_string(), command.to_string()],
    );
    #[cfg(not(windows))]
    let (program, args) = (
        "sh".to_string(),
        vec!["-c".to_string(), command.to_string()],
    );

    CommandSpec {
        program,
        args,
        cwd: cwd.to_path_buf(),
        env: BTreeMap::new(),
        inherit_env: true,
    }
}

struct ActiveProcess {
    snapshot: ProcessSnapshot,
    cancel: CancellationToken,
    stop_tx: mpsc::UnboundedSender<oneshot::Sender<Result<()>>>,
    close_tx: watch::Sender<bool>,
    task: JoinHandle<Result<()>>,
}

#[derive(Default)]
pub(super) struct ProcessRegistry {
    entries: Vec<ActiveProcess>,
}

impl ProcessRegistry {
    pub(super) fn snapshots(&self) -> Vec<ProcessSnapshot> {
        self.entries
            .iter()
            .map(|entry| entry.snapshot.clone())
            .collect()
    }

    fn insert(&mut self, entry: ActiveProcess) {
        self.entries.push(entry);
    }

    fn update_preview(&mut self, execution_id: &ExecutionId, preview: String) -> bool {
        let Some(entry) = self
            .entries
            .iter_mut()
            .find(|entry| entry.snapshot.execution_id == *execution_id)
        else {
            return false;
        };
        entry.snapshot.output_preview = preview;
        true
    }

    fn update_status(
        &mut self,
        execution_id: &ExecutionId,
        status: ProcessStatus,
    ) -> Option<ProcessSnapshot> {
        let entry = self
            .entries
            .iter_mut()
            .find(|entry| entry.snapshot.execution_id == *execution_id)?;
        if entry.snapshot.status == status {
            return None;
        }
        entry.snapshot.status = status;
        Some(entry.snapshot.clone())
    }

    fn remove(&mut self, execution_id: &ExecutionId) -> Option<ActiveProcess> {
        let index = self
            .entries
            .iter()
            .position(|entry| entry.snapshot.execution_id == *execution_id)?;
        Some(self.entries.remove(index))
    }

    fn request_user_stop(
        &self,
        execution_id: &ExecutionId,
    ) -> Option<oneshot::Receiver<Result<()>>> {
        let entry = self
            .entries
            .iter()
            .find(|entry| entry.snapshot.execution_id == *execution_id)?;
        let (tx, rx) = oneshot::channel();
        let _ = entry.stop_tx.send(tx);
        entry.cancel.cancel();
        Some(rx)
    }

    pub(super) fn drain_for_close(&mut self) -> Vec<JoinHandle<Result<()>>> {
        self.entries
            .drain(..)
            .map(|entry| {
                let _ = entry.close_tx.send(true);
                entry.cancel.cancel();
                entry.task
            })
            .collect()
    }
}

pub(super) async fn await_closed_processes(tasks: Vec<JoinHandle<Result<()>>>) -> Result<()> {
    if tasks.is_empty() {
        return Ok(());
    }
    let deadline = tokio::time::Instant::now() + CLOSE_PROCESS_WAIT_TIMEOUT;
    let mut first_error: Option<EngineError> = None;
    for mut task in tasks {
        let outcome = if task.is_finished() {
            Ok((&mut task).await)
        } else {
            tokio::time::timeout_at(deadline, &mut task).await
        };
        match outcome {
            Ok(Ok(Ok(()))) => {}
            Ok(Ok(Err(err))) => {
                first_error.get_or_insert(err);
            }
            Ok(Err(_)) => {
                first_error.get_or_insert_with(|| {
                    EngineError::new(
                        ErrorCode::Internal,
                        "shell process task terminated unexpectedly during close",
                    )
                });
            }
            Err(_) => {
                task.abort();
                first_error.get_or_insert_with(|| {
                    EngineError::new(
                        ErrorCode::Timeout,
                        "timed out waiting for shell process shutdown during close",
                    )
                });
            }
        }
    }
    match first_error {
        Some(err) => Err(err),
        None => Ok(()),
    }
}

struct SpawnCancelGuard {
    inner: Arc<SessionInner>,
    spawn_id: u64,
    cancel: CancellationToken,
    armed: bool,
}

impl SpawnCancelGuard {
    fn new(inner: Arc<SessionInner>, spawn_id: u64, cancel: CancellationToken) -> Self {
        Self {
            inner,
            spawn_id,
            cancel,
            armed: true,
        }
    }

    fn disarm(&mut self, core: &mut SessionCore) {
        if self.armed {
            self.armed = false;
            core.remove_pending_spawn(self.spawn_id);
        }
    }
}

impl Drop for SpawnCancelGuard {
    fn drop(&mut self) {
        if self.armed {
            self.cancel.cancel();
            let mut core = self
                .inner
                .core
                .lock()
                .unwrap_or_else(|err| err.into_inner());
            core.remove_pending_spawn(self.spawn_id);
        }
    }
}

struct ProcessExitGuard {
    inner: Arc<SessionInner>,
    execution_id: ExecutionId,
    cancel: CancellationToken,
    armed: bool,
}

impl ProcessExitGuard {
    fn new(inner: Arc<SessionInner>, execution_id: ExecutionId, cancel: CancellationToken) -> Self {
        Self {
            inner,
            execution_id,
            cancel,
            armed: true,
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for ProcessExitGuard {
    fn drop(&mut self) {
        if self.armed {
            self.cancel.cancel();
            let mut core = self
                .inner
                .core
                .lock()
                .unwrap_or_else(|err| err.into_inner());
            if let Some(active) = core.processes.remove(&self.execution_id)
                && !matches!(core.lifecycle, TurnLifecycle::Closed)
            {
                let now = self.inner.deps.clock.now_ms();
                let mut snapshot = active.snapshot;
                snapshot.status = ProcessStatus::Unknown;
                snapshot.finished_at_ms = Some(now);
                core.events.emit(
                    Some(self.inner.id),
                    now,
                    EngineEvent::ProcessUpdated { snapshot },
                );
                core.events.emit(
                    Some(self.inner.id),
                    now,
                    EngineEvent::Warning {
                        error: EngineError::new(
                            ErrorCode::Internal,
                            "shell process monitor terminated unexpectedly",
                        )
                        .with_detail("execution_id", self.execution_id.as_str()),
                    },
                );
            }
        }
    }
}

struct ShellTaskParams {
    inner: Arc<SessionInner>,
    execution_id: ExecutionId,
    command: String,
    cwd: PathBuf,
    include_in_context: bool,
    timeout_ms: Option<u64>,
    started_at_ms: u64,
    started_epoch: u64,
    cancel: CancellationToken,
    handle: Box<dyn CommandHandle>,
    stop_rx: mpsc::UnboundedReceiver<oneshot::Sender<Result<()>>>,
    close_rx: watch::Receiver<bool>,
}

enum LoopOutcome {
    Closing,
    UserStop,
    TimedOut,
    RetryWait,
    Exited(Result<ExecExitStatus>),
}

enum WaitState {
    Observing {
        next_backoff: Duration,
    },
    RetryBackoff {
        sleep: Pin<Box<tokio::time::Sleep>>,
        next_backoff: Duration,
    },
    Failed,
}

enum FinalOutcome {
    Stopped,
    TimedOut,
    Exited(ExecExitStatus),
}

enum DrainStep {
    CloseChanged(std::result::Result<(), watch::error::RecvError>),
    TimedOut,
    Chunk(Option<CommandOutputChunk>),
}

enum RunStep {
    CloseChanged(std::result::Result<(), watch::error::RecvError>),
    StopRequested(Option<oneshot::Sender<Result<()>>>),
    TimedOut,
    RetryWait,
    Exited(Result<ExecExitStatus>),
    Chunk(Option<CommandOutputChunk>),
}

fn emit_shell_output_chunks(
    core: &mut SessionCore,
    session_id: SessionId,
    timestamp_ms: u64,
    execution_id: &ExecutionId,
    mut remaining: &str,
) {
    while !remaining.is_empty() {
        let split_at = if remaining.len() <= MAX_SHELL_OUTPUT_EVENT_BYTES {
            remaining.len()
        } else {
            let boundary = floor_char_boundary(remaining, MAX_SHELL_OUTPUT_EVENT_BYTES);
            if boundary == 0 {
                remaining
                    .chars()
                    .next()
                    .map_or(remaining.len(), char::len_utf8)
            } else {
                boundary
            }
        };
        let (head, tail) = remaining.split_at(split_at);
        core.events.emit(
            Some(session_id),
            timestamp_ms,
            EngineEvent::ShellOutput {
                execution_id: execution_id.clone(),
                output: head.to_string(),
            },
        );
        remaining = tail;
    }
}

fn handle_decoded_output(
    decoded: String,
    preview: &mut BoundedPreview,
    inner: &SessionInner,
    execution_id: &ExecutionId,
) {
    if decoded.is_empty() {
        return;
    }
    preview.push(&decoded);
    let mut core = inner.core.lock().unwrap_or_else(|err| err.into_inner());
    if matches!(core.lifecycle, TurnLifecycle::Closed) {
        return;
    }
    if core
        .processes
        .update_preview(execution_id, preview.render())
    {
        let now = inner.deps.clock.now_ms();
        emit_shell_output_chunks(&mut core, inner.id, now, execution_id, &decoded);
    }
}

fn is_session_closing(close_rx: &mut watch::Receiver<bool>) -> bool {
    *close_rx.borrow_and_update()
}

async fn wait_for_session_close(close_rx: &mut watch::Receiver<bool>) {
    loop {
        if *close_rx.borrow_and_update() {
            return;
        }
        if close_rx.changed().await.is_err() {
            return;
        }
    }
}

fn drain_pending_stop_waiters(
    stop_rx: &mut mpsc::UnboundedReceiver<oneshot::Sender<Result<()>>>,
    stop_waiters: &mut Vec<oneshot::Sender<Result<()>>>,
) {
    while let Ok(waiter) = stop_rx.try_recv() {
        stop_waiters.push(waiter);
    }
}

fn notify_stop_waiters(stop_waiters: &mut Vec<oneshot::Sender<Result<()>>>, result: &Result<()>) {
    for waiter in stop_waiters.drain(..) {
        let _ = waiter.send(result.clone());
    }
}

fn finish_closing(
    inner: &SessionInner,
    execution_id: &ExecutionId,
    exit_guard: &mut ProcessExitGuard,
    stop_rx: &mut mpsc::UnboundedReceiver<oneshot::Sender<Result<()>>>,
    stop_waiters: &mut Vec<oneshot::Sender<Result<()>>>,
    kill_result: Result<()>,
) -> Result<()> {
    {
        let mut core = inner.core.lock().unwrap_or_else(|err| err.into_inner());
        let _ = core.processes.remove(execution_id);
        exit_guard.disarm();
    }
    drain_pending_stop_waiters(stop_rx, stop_waiters);
    notify_stop_waiters(stop_waiters, &kill_result);
    kill_result
}

async fn drain_remaining_output(
    output_stream: &mut Option<BoxOutputStream>,
    close_rx: &mut watch::Receiver<bool>,
    decoders: &mut StreamUtf8Decoders,
    preview: &mut BoundedPreview,
    inner: &SessionInner,
    execution_id: &ExecutionId,
) -> bool {
    if is_session_closing(close_rx) {
        return true;
    }
    if output_stream.is_some() {
        let deadline = tokio::time::Instant::now() + POST_EXIT_OUTPUT_DRAIN_TIMEOUT;
        let mut sleep = pin!(tokio::time::sleep_until(deadline));
        loop {
            if is_session_closing(close_rx) {
                return true;
            }
            let step = {
                let mut close_changed = pin!(close_rx.changed());
                poll_fn(|cx| {
                    if let Poll::Ready(changed) = close_changed.as_mut().poll(cx) {
                        return Poll::Ready(DrainStep::CloseChanged(changed));
                    }
                    if sleep.as_mut().poll(cx).is_ready() {
                        return Poll::Ready(DrainStep::TimedOut);
                    }
                    if let Some(stream) = output_stream.as_mut()
                        && let Poll::Ready(chunk) = stream.as_mut().poll_next(cx)
                    {
                        return Poll::Ready(DrainStep::Chunk(chunk));
                    }
                    Poll::Pending
                })
                .await
            };
            match step {
                DrainStep::CloseChanged(changed) => {
                    if changed.is_err() || is_session_closing(close_rx) {
                        return true;
                    }
                }
                DrainStep::TimedOut => break,
                DrainStep::Chunk(Some(chunk)) => {
                    handle_decoded_output(
                        decoders.push(chunk.stream, &chunk.bytes),
                        preview,
                        inner,
                        execution_id,
                    );
                }
                DrainStep::Chunk(None) => {
                    *output_stream = None;
                    break;
                }
            }
        }
    }
    handle_decoded_output(decoders.finish(), preview, inner, execution_id);
    false
}

fn map_exit_status(status: ExecExitStatus) -> (ProcessStatus, ToolStatus, Option<i32>) {
    if status.timed_out {
        (ProcessStatus::TimedOut, ToolStatus::TimedOut, status.code)
    } else if status.interrupted {
        (ProcessStatus::Stopped, ToolStatus::Interrupted, status.code)
    } else if status.success() {
        (ProcessStatus::Succeeded, ToolStatus::Succeeded, status.code)
    } else {
        (ProcessStatus::Failed, ToolStatus::Failed, status.code)
    }
}

async fn run_shell_process(params: ShellTaskParams) -> Result<()> {
    let ShellTaskParams {
        inner,
        execution_id,
        command,
        cwd,
        include_in_context,
        timeout_ms,
        started_at_ms,
        started_epoch,
        cancel,
        mut handle,
        mut stop_rx,
        mut close_rx,
    } = params;

    let mut stop_waiters: Vec<oneshot::Sender<Result<()>>> = Vec::new();
    let mut exit_guard =
        ProcessExitGuard::new(Arc::clone(&inner), execution_id.clone(), cancel.clone());
    let mut output_stream = handle.output();
    let mut decoders = StreamUtf8Decoders::default();
    let mut preview = BoundedPreview::new(MAX_SHELL_OUTPUT_PREVIEW_BYTES);
    let mut timeout_sleep: Option<Pin<Box<tokio::time::Sleep>>> = timeout_ms.and_then(|ms| {
        tokio::time::Instant::now()
            .checked_add(Duration::from_millis(ms))
            .map(|deadline| Box::pin(tokio::time::sleep_until(deadline)))
    });
    let mut wait_state = WaitState::Observing {
        next_backoff: INITIAL_WAIT_RETRY_BACKOFF,
    };

    let final_outcome = loop {
        let outcome = {
            let mut wait_fut =
                matches!(wait_state, WaitState::Observing { .. }).then(|| handle.wait());
            loop {
                if is_session_closing(&mut close_rx) {
                    break LoopOutcome::Closing;
                }
                let step = {
                    let mut close_changed = pin!(close_rx.changed());
                    poll_fn(|cx| {
                        if let Poll::Ready(changed) = close_changed.as_mut().poll(cx) {
                            return Poll::Ready(RunStep::CloseChanged(changed));
                        }
                        if let Poll::Ready(waiter) = stop_rx.poll_recv(cx) {
                            return Poll::Ready(RunStep::StopRequested(waiter));
                        }
                        if let Some(sleep) = timeout_sleep.as_mut()
                            && sleep.as_mut().poll(cx).is_ready()
                        {
                            return Poll::Ready(RunStep::TimedOut);
                        }
                        if let Some(wait_fut) = wait_fut.as_mut()
                            && let Poll::Ready(wait_result) = wait_fut.as_mut().poll(cx)
                        {
                            return Poll::Ready(RunStep::Exited(wait_result));
                        }
                        if let WaitState::RetryBackoff { sleep, .. } = &mut wait_state
                            && sleep.as_mut().poll(cx).is_ready()
                        {
                            return Poll::Ready(RunStep::RetryWait);
                        }
                        if let Some(stream) = output_stream.as_mut()
                            && let Poll::Ready(chunk) = stream.as_mut().poll_next(cx)
                        {
                            return Poll::Ready(RunStep::Chunk(chunk));
                        }
                        Poll::Pending
                    })
                    .await
                };
                match step {
                    RunStep::CloseChanged(Ok(())) => {
                        if is_session_closing(&mut close_rx) {
                            break LoopOutcome::Closing;
                        }
                    }
                    RunStep::CloseChanged(Err(_)) => break LoopOutcome::Closing,
                    RunStep::StopRequested(Some(waiter)) => {
                        stop_waiters.push(waiter);
                        drain_pending_stop_waiters(&mut stop_rx, &mut stop_waiters);
                        break LoopOutcome::UserStop;
                    }
                    RunStep::StopRequested(None) => break LoopOutcome::Closing,
                    RunStep::TimedOut => break LoopOutcome::TimedOut,
                    RunStep::RetryWait => break LoopOutcome::RetryWait,
                    RunStep::Exited(wait_result) => break LoopOutcome::Exited(wait_result),
                    RunStep::Chunk(Some(chunk)) => {
                        handle_decoded_output(
                            decoders.push(chunk.stream, &chunk.bytes),
                            &mut preview,
                            &inner,
                            &execution_id,
                        );
                    }
                    RunStep::Chunk(None) => {
                        output_stream = None;
                        handle_decoded_output(
                            decoders.finish(),
                            &mut preview,
                            &inner,
                            &execution_id,
                        );
                    }
                }
            }
        };

        match outcome {
            LoopOutcome::Closing => {
                drop(output_stream);
                cancel.cancel();
                let kill_res = handle.kill().await;
                return finish_closing(
                    &inner,
                    &execution_id,
                    &mut exit_guard,
                    &mut stop_rx,
                    &mut stop_waiters,
                    kill_res,
                );
            }
            LoopOutcome::UserStop => {
                cancel.cancel();
                let kill_res = handle.kill().await;
                drain_pending_stop_waiters(&mut stop_rx, &mut stop_waiters);
                if is_session_closing(&mut close_rx) {
                    drop(output_stream);
                    return finish_closing(
                        &inner,
                        &execution_id,
                        &mut exit_guard,
                        &mut stop_rx,
                        &mut stop_waiters,
                        kill_res,
                    );
                }
                match kill_res {
                    Ok(()) => break FinalOutcome::Stopped,
                    Err(err) => {
                        {
                            let mut core = inner.core.lock().unwrap_or_else(|e| e.into_inner());
                            if !matches!(core.lifecycle, TurnLifecycle::Closed) {
                                core.events.emit(
                                    Some(inner.id),
                                    inner.deps.clock.now_ms(),
                                    EngineEvent::Warning { error: err.clone() },
                                );
                            }
                        }
                        notify_stop_waiters(&mut stop_waiters, &Err(err));
                    }
                }
            }
            LoopOutcome::TimedOut => {
                timeout_sleep = None;
                cancel.cancel();
                let kill_res = handle.kill().await;
                drain_pending_stop_waiters(&mut stop_rx, &mut stop_waiters);
                if is_session_closing(&mut close_rx) {
                    drop(output_stream);
                    return finish_closing(
                        &inner,
                        &execution_id,
                        &mut exit_guard,
                        &mut stop_rx,
                        &mut stop_waiters,
                        kill_res,
                    );
                }
                match kill_res {
                    Ok(()) => break FinalOutcome::TimedOut,
                    Err(err) => {
                        {
                            let mut core = inner.core.lock().unwrap_or_else(|e| e.into_inner());
                            if !matches!(core.lifecycle, TurnLifecycle::Closed) {
                                let now = inner.deps.clock.now_ms();
                                if let Some(snapshot) = core
                                    .processes
                                    .update_status(&execution_id, ProcessStatus::Unknown)
                                {
                                    core.events.emit(
                                        Some(inner.id),
                                        now,
                                        EngineEvent::ProcessUpdated { snapshot },
                                    );
                                }
                                core.events.emit(
                                    Some(inner.id),
                                    now,
                                    EngineEvent::Warning { error: err.clone() },
                                );
                            }
                        }
                        notify_stop_waiters(&mut stop_waiters, &Err(err));
                    }
                }
            }
            LoopOutcome::RetryWait => {
                if let WaitState::RetryBackoff { next_backoff, .. } = wait_state {
                    wait_state = WaitState::Observing { next_backoff };
                }
            }
            LoopOutcome::Exited(Ok(status)) => break FinalOutcome::Exited(status),
            LoopOutcome::Exited(Err(err)) => {
                let current_backoff = match wait_state {
                    WaitState::Observing { next_backoff } => next_backoff,
                    WaitState::RetryBackoff { next_backoff, .. } => next_backoff,
                    WaitState::Failed => MAX_WAIT_RETRY_BACKOFF,
                };
                wait_state = if err.retryable {
                    let next_backoff = current_backoff
                        .saturating_mul(2)
                        .min(MAX_WAIT_RETRY_BACKOFF);
                    WaitState::RetryBackoff {
                        sleep: Box::pin(tokio::time::sleep(current_backoff)),
                        next_backoff,
                    }
                } else {
                    WaitState::Failed
                };
                if !is_session_closing(&mut close_rx) {
                    let mut core = inner.core.lock().unwrap_or_else(|e| e.into_inner());
                    if !matches!(core.lifecycle, TurnLifecycle::Closed) {
                        let now = inner.deps.clock.now_ms();
                        if let Some(snapshot) = core
                            .processes
                            .update_status(&execution_id, ProcessStatus::Unknown)
                        {
                            core.events.emit(
                                Some(inner.id),
                                now,
                                EngineEvent::ProcessUpdated { snapshot },
                            );
                        }
                        core.events
                            .emit(Some(inner.id), now, EngineEvent::Warning { error: err });
                    }
                }
            }
        }
    };

    if is_session_closing(&mut close_rx)
        || drain_remaining_output(
            &mut output_stream,
            &mut close_rx,
            &mut decoders,
            &mut preview,
            &inner,
            &execution_id,
        )
        .await
    {
        drop(output_stream);
        return finish_closing(
            &inner,
            &execution_id,
            &mut exit_guard,
            &mut stop_rx,
            &mut stop_waiters,
            Ok(()),
        );
    }

    drop(output_stream);

    let (proc_status, tool_status, exit_code) = match final_outcome {
        FinalOutcome::Stopped => (ProcessStatus::Stopped, ToolStatus::Interrupted, None),
        FinalOutcome::TimedOut => (ProcessStatus::TimedOut, ToolStatus::TimedOut, None),
        FinalOutcome::Exited(status) => map_exit_status(status),
    };

    let finished_at_ms = inner.deps.clock.now_ms();
    let duration_ms = finished_at_ms.saturating_sub(started_at_ms);
    let final_preview = preview.render();
    let mut terminal_snapshot = Some(ProcessSnapshot {
        execution_id: execution_id.clone(),
        origin: ProcessOrigin::User,
        command: command.clone(),
        cwd: cwd.clone(),
        status: proc_status,
        exit_code,
        started_at_ms,
        finished_at_ms: Some(finished_at_ms),
        output_preview: final_preview.clone(),
        full_log_path: None,
    });

    let need_writer = {
        let mut core = inner.core.lock().unwrap_or_else(|err| err.into_inner());
        if matches!(core.lifecycle, TurnLifecycle::Closed) {
            let _ = core.processes.remove(&execution_id);
            exit_guard.disarm();
            drop(core);
            drain_pending_stop_waiters(&mut stop_rx, &mut stop_waiters);
            notify_stop_waiters(&mut stop_waiters, &Ok(()));
            return Ok(());
        }
        if core.history_epoch != started_epoch {
            let _ = core.processes.remove(&execution_id);
            exit_guard.disarm();
            core.events.emit(
                Some(inner.id),
                finished_at_ms,
                EngineEvent::ProcessUpdated {
                    snapshot: terminal_snapshot.take().expect("terminal snapshot present"),
                },
            );
            false
        } else {
            true
        }
    };

    if need_writer {
        let execution = ShellExecution {
            execution_id: execution_id.clone(),
            command,
            cwd,
            include_in_context,
            status: tool_status,
            exit_code,
            output_preview: final_preview,
            full_log_path: None,
            duration_ms,
            created_at_ms: finished_at_ms,
        };

        let writer_guard = {
            let mut lock_fut = pin!(inner.writer.lock());
            let mut close_fut = pin!(wait_for_session_close(&mut close_rx));
            poll_fn(|cx| {
                if close_fut.as_mut().poll(cx).is_ready() {
                    return Poll::Ready(None);
                }
                if let Poll::Ready(guard) = lock_fut.as_mut().poll(cx) {
                    return Poll::Ready(Some(guard));
                }
                Poll::Pending
            })
            .await
        };

        let Some(mut writer) = writer_guard else {
            return finish_closing(
                &inner,
                &execution_id,
                &mut exit_guard,
                &mut stop_rx,
                &mut stop_waiters,
                Ok(()),
            );
        };

        let should_append = {
            let mut core = inner.core.lock().unwrap_or_else(|err| err.into_inner());
            if matches!(core.lifecycle, TurnLifecycle::Closed) {
                let _ = core.processes.remove(&execution_id);
                exit_guard.disarm();
                false
            } else if core.history_epoch != started_epoch {
                let _ = core.processes.remove(&execution_id);
                exit_guard.disarm();
                core.events.emit(
                    Some(inner.id),
                    finished_at_ms,
                    EngineEvent::ProcessUpdated {
                        snapshot: terminal_snapshot.take().expect("terminal snapshot present"),
                    },
                );
                false
            } else {
                true
            }
        };

        if should_append && let Some(writer_ref) = writer.as_deref_mut() {
            let append_result = writer_ref.append(Record::Shell(execution.clone())).await;
            let updated_metadata = {
                let mut core = inner.core.lock().unwrap_or_else(|err| err.into_inner());
                let _ = core.processes.remove(&execution_id);
                exit_guard.disarm();
                if matches!(core.lifecycle, TurnLifecycle::Closed) {
                    None
                } else {
                    core.events.emit(
                        Some(inner.id),
                        finished_at_ms,
                        EngineEvent::ProcessUpdated {
                            snapshot: terminal_snapshot.take().expect("terminal snapshot present"),
                        },
                    );
                    match append_result {
                        Ok(()) => {
                            inner.commit_appended_record_locked(
                                &mut core,
                                Record::Shell(execution.clone()),
                                Some(EngineEvent::ShellFinished { execution }),
                            );
                            Some(core.metadata.clone())
                        }
                        Err(error) => {
                            core.events.emit(
                                Some(inner.id),
                                inner.deps.clock.now_ms(),
                                EngineEvent::Warning { error },
                            );
                            None
                        }
                    }
                }
            };
            if let Some(updated_metadata) = updated_metadata
                && let Err(error) = writer_ref.update_metadata(updated_metadata).await
            {
                let mut core = inner.core.lock().unwrap_or_else(|err| err.into_inner());
                if !matches!(core.lifecycle, TurnLifecycle::Closed) {
                    core.events.emit(
                        Some(inner.id),
                        inner.deps.clock.now_ms(),
                        EngineEvent::Warning { error },
                    );
                }
            }
        }
    }

    drain_pending_stop_waiters(&mut stop_rx, &mut stop_waiters);
    notify_stop_waiters(&mut stop_waiters, &Ok(()));
    Ok(())
}

impl SessionRuntime {
    pub(super) async fn exec_shell_session(
        &self,
        request: ShellCommandRequest,
    ) -> Result<ExecutionId> {
        request.validate()?;

        let _launch_guard = self.inner.shell_launch_gate.read().await;

        let (cwd, started_epoch, cancel, mut spawn_guard) = {
            let mut core = self
                .inner
                .core
                .lock()
                .unwrap_or_else(|err| err.into_inner());
            if matches!(core.lifecycle, TurnLifecycle::Closed) || core.closing_waiters > 0 {
                return Err(EngineError::new(
                    ErrorCode::InvalidState,
                    "session is closed",
                ));
            }
            if core.config.read_only {
                return Err(EngineError::new(
                    ErrorCode::PermissionDenied,
                    "cannot execute shell commands in a read-only session",
                ));
            }
            let cwd = resolve_shell_cwd(&core.header.cwd, request.cwd.as_deref());
            let (spawn_id, cancel) = core.register_pending_spawn();
            let guard = SpawnCancelGuard::new(Arc::clone(&self.inner), spawn_id, cancel.clone());
            (cwd, core.history_epoch, cancel, guard)
        };

        let spec = build_shell_command_spec(&request.command, &cwd);
        let handle = self
            .inner
            .deps
            .execution_env
            .commands()
            .spawn(spec, cancel.child_token())
            .await?;

        let execution_id = ExecutionId::parse(format!("shell-{}", Uuid::now_v7()))
            .expect("generated shell execution id is valid");

        enum PostSpawnReject {
            Closed(Box<dyn CommandHandle>),
            ReadOnly(Box<dyn CommandHandle>),
        }

        let rejected = {
            let mut core = self
                .inner
                .core
                .lock()
                .unwrap_or_else(|err| err.into_inner());
            spawn_guard.disarm(&mut core);
            if matches!(core.lifecycle, TurnLifecycle::Closed) || cancel.is_cancelled() {
                Some(PostSpawnReject::Closed(handle))
            } else if core.config.read_only {
                Some(PostSpawnReject::ReadOnly(handle))
            } else {
                let started_at_ms = self.inner.deps.clock.now_ms();
                let initial_snapshot = ProcessSnapshot {
                    execution_id: execution_id.clone(),
                    origin: ProcessOrigin::User,
                    command: request.command.clone(),
                    cwd: cwd.clone(),
                    status: ProcessStatus::Running,
                    exit_code: None,
                    started_at_ms,
                    finished_at_ms: None,
                    output_preview: String::new(),
                    full_log_path: None,
                };

                let (stop_tx, stop_rx) = mpsc::unbounded_channel();
                let (close_tx, close_rx) = watch::channel(false);
                let task = tokio::spawn(run_shell_process(ShellTaskParams {
                    inner: Arc::clone(&self.inner),
                    execution_id: execution_id.clone(),
                    command: request.command,
                    cwd,
                    include_in_context: request.include_in_context,
                    timeout_ms: request.timeout_ms,
                    started_at_ms,
                    started_epoch,
                    cancel: cancel.clone(),
                    handle,
                    stop_rx,
                    close_rx,
                }));

                core.processes.insert(ActiveProcess {
                    snapshot: initial_snapshot.clone(),
                    cancel: cancel.clone(),
                    stop_tx,
                    close_tx,
                    task,
                });
                core.events.emit(
                    Some(self.inner.id),
                    started_at_ms,
                    EngineEvent::ProcessUpdated {
                        snapshot: initial_snapshot,
                    },
                );
                None
            }
        };

        if let Some(rejection) = rejected {
            cancel.cancel();
            let (mut handle, mut err, emit_warning) = match rejection {
                PostSpawnReject::Closed(handle) => (
                    handle,
                    EngineError::new(ErrorCode::InvalidState, "session is closed"),
                    false,
                ),
                PostSpawnReject::ReadOnly(handle) => (
                    handle,
                    EngineError::new(
                        ErrorCode::PermissionDenied,
                        "cannot execute shell commands in a read-only session",
                    ),
                    true,
                ),
            };
            if let Err(kill_err) = handle.kill().await {
                err = err.with_detail("cleanup_kill_error", kill_err.to_string());
                if emit_warning {
                    let mut core = self.inner.core.lock().unwrap_or_else(|e| e.into_inner());
                    if !matches!(core.lifecycle, TurnLifecycle::Closed) {
                        core.events.emit(
                            Some(self.inner.id),
                            self.inner.deps.clock.now_ms(),
                            EngineEvent::Warning { error: kill_err },
                        );
                    }
                }
            }
            return Err(err);
        }

        Ok(execution_id)
    }

    pub(super) async fn list_processes_session(&self) -> Result<Vec<ProcessSnapshot>> {
        let core = self
            .inner
            .core
            .lock()
            .unwrap_or_else(|err| err.into_inner());
        Ok(core.processes.snapshots())
    }

    pub(super) async fn stop_process_session(&self, execution_id: &ExecutionId) -> Result<()> {
        let stop_rx = {
            let core = self
                .inner
                .core
                .lock()
                .unwrap_or_else(|err| err.into_inner());
            if matches!(core.lifecycle, TurnLifecycle::Closed) {
                return Err(EngineError::new(
                    ErrorCode::InvalidState,
                    "session is closed",
                ));
            }
            let Some(rx) = core.processes.request_user_stop(execution_id) else {
                return Err(EngineError::new(ErrorCode::NotFound, "process not found")
                    .with_detail("execution_id", execution_id.as_str()));
            };
            rx
        };

        stop_rx.await.unwrap_or_else(|_| {
            Err(EngineError::new(
                ErrorCode::Internal,
                "shell process task terminated unexpectedly",
            ))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utf8_chunk_decoder_handles_split_multibyte_invalid_and_eof_bytes() {
        let mut decoder = Utf8ChunkDecoder::default();
        assert_eq!(decoder.push(&[]), "");
        assert_eq!(decoder.push(b"hi\xF0"), "hi");
        assert_eq!(decoder.push(b"\x9F\xA6"), "");
        assert_eq!(decoder.push(b"\x80!"), "🦀!");

        assert_eq!(decoder.push(b"\xE3\x81"), "");
        assert_eq!(decoder.push(b"A\xFF\xE3\x81"), "\u{FFFD}A\u{FFFD}");
        assert_eq!(decoder.finish(), "\u{FFFD}");
        assert_eq!(decoder.finish(), "");

        let mut streams = StreamUtf8Decoders::default();
        assert_eq!(
            streams.push(OutputStreamKind::Stdout, b"ok \xF0\x9F"),
            "ok "
        );
        assert_eq!(streams.push(OutputStreamKind::Stderr, b"warn\n"), "warn\n");
        assert_eq!(
            streams.push(OutputStreamKind::Stdout, b"\xA6\x80\n"),
            "🦀\n"
        );
        assert_eq!(streams.push(OutputStreamKind::Combined, b"\xE3\x81"), "");
        assert_eq!(streams.finish(), "\u{FFFD}");
        assert_eq!(streams.finish(), "");
    }

    #[test]
    fn bounded_preview_keeps_tail_with_prefix_on_utf8_boundaries() {
        let mut preview = BoundedPreview::new(30);
        preview.push("1234567890");
        preview.push("");
        assert_eq!(preview.render(), "1234567890");

        preview.push("abcdefghij1234567890");
        assert_eq!(preview.render(), "1234567890abcdefghij1234567890");
        assert_eq!(preview.render().len(), 30);

        preview.push("!");
        let truncated = preview.render();
        assert_eq!(truncated, format!("{TRUNCATED_OUTPUT_PREFIX}4567890!"));
        assert!(truncated.len() <= 30);

        preview.push("🦀a🦀");
        let utf8_tail = preview.render();
        assert_eq!(utf8_tail, format!("{TRUNCATED_OUTPUT_PREFIX}a🦀"));
        assert!(utf8_tail.len() <= 30);

        let mut large = BoundedPreview::new(MAX_SHELL_OUTPUT_PREVIEW_BYTES);
        let payload = "x".repeat(MAX_SHELL_OUTPUT_PREVIEW_BYTES + 100);
        large.push(&payload);
        let rendered = large.render();
        assert!(rendered.starts_with(TRUNCATED_OUTPUT_PREFIX));
        assert_eq!(rendered.len(), MAX_SHELL_OUTPUT_PREVIEW_BYTES);
    }

    #[test]
    fn resolve_shell_cwd_joins_relative_and_preserves_absolute_paths() {
        let session_cwd = Path::new("/workspace/project");
        assert_eq!(
            resolve_shell_cwd(session_cwd, None),
            PathBuf::from("/workspace/project")
        );
        assert_eq!(
            resolve_shell_cwd(session_cwd, Some(Path::new("sub/dir"))),
            PathBuf::from("/workspace/project/sub/dir")
        );
        assert_eq!(
            resolve_shell_cwd(session_cwd, Some(Path::new("/tmp/other"))),
            PathBuf::from("/tmp/other")
        );
    }

    #[test]
    fn build_shell_command_spec_sets_platform_shell_cwd_and_inherit_env() {
        let spec = build_shell_command_spec("echo hello", Path::new("/workspace"));
        #[cfg(windows)]
        {
            assert_eq!(spec.program, "cmd");
            assert_eq!(spec.args, vec!["/C", "echo hello"]);
        }
        #[cfg(not(windows))]
        {
            assert_eq!(spec.program, "sh");
            assert_eq!(spec.args, vec!["-c", "echo hello"]);
        }
        assert_eq!(spec.cwd, PathBuf::from("/workspace"));
        assert!(spec.env.is_empty());
        assert!(spec.inherit_env);
    }
}
