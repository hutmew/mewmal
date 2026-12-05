use std::collections::BTreeMap;
use std::future::{Future, poll_fn};
use std::path::{Path, PathBuf};
use std::pin::{Pin, pin};
use std::sync::Arc;
use std::task::Poll;
use std::time::Duration;

use mewmal_core::{
    EngineError, EngineEvent, ErrorCode, ExecutionId, ProcessSnapshot, ProcessStatus, Record,
    Result, ShellCommandRequest, ShellExecution, ToolStatus,
    event::ProcessOrigin,
    ports::{
        BoxOutputStream, CommandHandle, CommandOutputChunk, CommandSpec, ExecExitStatus,
        OutputStreamKind,
    },
};
use tokio::sync::watch;
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use super::{SessionInner, SessionRuntime, TurnLifecycle};

const MAX_SHELL_OUTPUT_PREVIEW_BYTES: usize = 16_384;
const TRUNCATED_OUTPUT_PREFIX: &str = "...[output truncated]\n";
const POST_EXIT_OUTPUT_DRAIN_TIMEOUT: Duration = Duration::from_millis(200);
const CLOSE_PROCESS_WAIT_TIMEOUT: Duration = Duration::from_secs(5);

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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StopReason {
    UserStop,
    SessionClosing,
}

struct ActiveProcess {
    snapshot: ProcessSnapshot,
    cancel: CancellationToken,
    stop_tx: watch::Sender<Option<StopReason>>,
    kill_done_rx: watch::Receiver<Option<Result<()>>>,
    task: JoinHandle<()>,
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
    ) -> Option<watch::Receiver<Option<Result<()>>>> {
        let entry = self
            .entries
            .iter()
            .find(|entry| entry.snapshot.execution_id == *execution_id)?;
        entry.stop_tx.send_if_modified(|reason| {
            if reason.is_none() {
                *reason = Some(StopReason::UserStop);
                true
            } else {
                false
            }
        });
        entry.cancel.cancel();
        Some(entry.kill_done_rx.clone())
    }

    pub(super) fn signal_close_all(&self) {
        for entry in &self.entries {
            entry.stop_tx.send_if_modified(|reason| {
                if *reason != Some(StopReason::SessionClosing) {
                    *reason = Some(StopReason::SessionClosing);
                    true
                } else {
                    false
                }
            });
            entry.cancel.cancel();
        }
    }

    pub(super) fn drain_for_close(&mut self) -> Vec<JoinHandle<()>> {
        self.signal_close_all();
        self.entries.drain(..).map(|entry| entry.task).collect()
    }
}

pub(super) async fn await_closed_processes(tasks: Vec<JoinHandle<()>>) {
    if tasks.is_empty() {
        return;
    }
    let deadline = tokio::time::Instant::now() + CLOSE_PROCESS_WAIT_TIMEOUT;
    for mut task in tasks {
        if task.is_finished() {
            let _ = task.await;
            continue;
        }
        if tokio::time::timeout_at(deadline, &mut task).await.is_err() {
            task.abort();
        }
    }
}

struct SpawnCancelGuard {
    cancel: CancellationToken,
    armed: bool,
}

impl SpawnCancelGuard {
    fn new(cancel: CancellationToken) -> Self {
        Self {
            cancel,
            armed: true,
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for SpawnCancelGuard {
    fn drop(&mut self) {
        if self.armed {
            self.cancel.cancel();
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
            let _ = core.processes.remove(&self.execution_id);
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
    stop_rx: watch::Receiver<Option<StopReason>>,
    kill_done_tx: watch::Sender<Option<Result<()>>>,
}

enum LoopOutcome {
    Stop(StopReason),
    TimedOut,
    Exited(Result<ExecExitStatus>),
}

enum DrainStep {
    StopChanged(std::result::Result<(), watch::error::RecvError>),
    TimedOut,
    Chunk(Option<CommandOutputChunk>),
}

enum RunStep {
    StopChanged(std::result::Result<(), watch::error::RecvError>),
    TimedOut,
    Exited(Result<ExecExitStatus>),
    Chunk(Option<CommandOutputChunk>),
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
        core.events.emit(
            Some(inner.id),
            inner.deps.clock.now_ms(),
            EngineEvent::ShellOutput {
                execution_id: execution_id.clone(),
                output: decoded,
            },
        );
    }
}

fn is_session_closing(stop_rx: &mut watch::Receiver<Option<StopReason>>) -> bool {
    matches!(
        *stop_rx.borrow_and_update(),
        Some(StopReason::SessionClosing)
    )
}

fn finish_closing(
    inner: &SessionInner,
    execution_id: &ExecutionId,
    exit_guard: &mut ProcessExitGuard,
    kill_done_tx: &watch::Sender<Option<Result<()>>>,
    kill_result: Result<()>,
) {
    {
        let mut core = inner.core.lock().unwrap_or_else(|err| err.into_inner());
        let _ = core.processes.remove(execution_id);
        exit_guard.disarm();
    }
    let _ = kill_done_tx.send(Some(kill_result));
}

async fn drain_remaining_output(
    output_stream: &mut Option<BoxOutputStream>,
    stop_rx: &mut watch::Receiver<Option<StopReason>>,
    decoders: &mut StreamUtf8Decoders,
    preview: &mut BoundedPreview,
    inner: &SessionInner,
    execution_id: &ExecutionId,
) -> bool {
    if is_session_closing(stop_rx) {
        return true;
    }
    if output_stream.is_some() {
        let deadline = tokio::time::Instant::now() + POST_EXIT_OUTPUT_DRAIN_TIMEOUT;
        let mut sleep = pin!(tokio::time::sleep_until(deadline));
        loop {
            if is_session_closing(stop_rx) {
                return true;
            }
            let step = {
                let mut stop_changed = pin!(stop_rx.changed());
                poll_fn(|cx| {
                    if let Poll::Ready(changed) = stop_changed.as_mut().poll(cx) {
                        return Poll::Ready(DrainStep::StopChanged(changed));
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
                DrainStep::StopChanged(changed) => {
                    if changed.is_err() || is_session_closing(stop_rx) {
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

fn map_exit_result(
    wait_result: Result<ExecExitStatus>,
) -> (ProcessStatus, ToolStatus, Option<i32>, Option<EngineError>) {
    match wait_result {
        Ok(status) => {
            if status.timed_out {
                (
                    ProcessStatus::TimedOut,
                    ToolStatus::TimedOut,
                    status.code,
                    None,
                )
            } else if status.interrupted {
                (
                    ProcessStatus::Stopped,
                    ToolStatus::Interrupted,
                    status.code,
                    None,
                )
            } else if status.success() {
                (
                    ProcessStatus::Succeeded,
                    ToolStatus::Succeeded,
                    status.code,
                    None,
                )
            } else {
                (ProcessStatus::Failed, ToolStatus::Failed, status.code, None)
            }
        }
        Err(err) => (ProcessStatus::Unknown, ToolStatus::Failed, None, Some(err)),
    }
}

async fn run_shell_process(params: ShellTaskParams) {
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
        kill_done_tx,
    } = params;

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

    let outcome = {
        let mut wait_fut = pin!(handle.wait());
        loop {
            if let Some(reason) = *stop_rx.borrow_and_update() {
                break LoopOutcome::Stop(reason);
            }
            let step = {
                let mut stop_changed = pin!(stop_rx.changed());
                poll_fn(|cx| {
                    if let Poll::Ready(changed) = stop_changed.as_mut().poll(cx) {
                        return Poll::Ready(RunStep::StopChanged(changed));
                    }
                    if let Some(sleep) = timeout_sleep.as_mut()
                        && sleep.as_mut().poll(cx).is_ready()
                    {
                        return Poll::Ready(RunStep::TimedOut);
                    }
                    if let Poll::Ready(wait_result) = wait_fut.as_mut().poll(cx) {
                        return Poll::Ready(RunStep::Exited(wait_result));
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
                RunStep::StopChanged(Ok(())) => {
                    if let Some(reason) = *stop_rx.borrow_and_update() {
                        break LoopOutcome::Stop(reason);
                    }
                }
                RunStep::StopChanged(Err(_)) => {
                    let reason =
                        (*stop_rx.borrow_and_update()).unwrap_or(StopReason::SessionClosing);
                    break LoopOutcome::Stop(reason);
                }
                RunStep::TimedOut => break LoopOutcome::TimedOut,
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
                    handle_decoded_output(decoders.finish(), &mut preview, &inner, &execution_id);
                }
            }
        }
    };

    let (proc_status, tool_status, exit_code, warning_err, kill_res_for_waiter) = match outcome {
        LoopOutcome::Stop(StopReason::SessionClosing) => {
            drop(output_stream);
            cancel.cancel();
            let kill_res = handle.kill().await;
            finish_closing(
                &inner,
                &execution_id,
                &mut exit_guard,
                &kill_done_tx,
                kill_res,
            );
            return;
        }
        LoopOutcome::Stop(StopReason::UserStop) => {
            cancel.cancel();
            let kill_res = handle.kill().await;
            if is_session_closing(&mut stop_rx)
                || drain_remaining_output(
                    &mut output_stream,
                    &mut stop_rx,
                    &mut decoders,
                    &mut preview,
                    &inner,
                    &execution_id,
                )
                .await
            {
                drop(output_stream);
                finish_closing(
                    &inner,
                    &execution_id,
                    &mut exit_guard,
                    &kill_done_tx,
                    kill_res,
                );
                return;
            }
            let (proc_status, tool_status, warning_err) = match &kill_res {
                Ok(()) => (ProcessStatus::Stopped, ToolStatus::Interrupted, None),
                Err(err) => (
                    ProcessStatus::Unknown,
                    ToolStatus::Failed,
                    Some(err.clone()),
                ),
            };
            (proc_status, tool_status, None, warning_err, kill_res)
        }
        LoopOutcome::TimedOut => {
            cancel.cancel();
            let kill_res = handle.kill().await;
            if is_session_closing(&mut stop_rx)
                || drain_remaining_output(
                    &mut output_stream,
                    &mut stop_rx,
                    &mut decoders,
                    &mut preview,
                    &inner,
                    &execution_id,
                )
                .await
            {
                drop(output_stream);
                finish_closing(
                    &inner,
                    &execution_id,
                    &mut exit_guard,
                    &kill_done_tx,
                    kill_res,
                );
                return;
            }
            let warning_err = kill_res.as_ref().err().cloned();
            (
                ProcessStatus::TimedOut,
                ToolStatus::TimedOut,
                None,
                warning_err,
                kill_res,
            )
        }
        LoopOutcome::Exited(wait_result) => {
            if is_session_closing(&mut stop_rx)
                || drain_remaining_output(
                    &mut output_stream,
                    &mut stop_rx,
                    &mut decoders,
                    &mut preview,
                    &inner,
                    &execution_id,
                )
                .await
            {
                drop(output_stream);
                finish_closing(
                    &inner,
                    &execution_id,
                    &mut exit_guard,
                    &kill_done_tx,
                    Ok(()),
                );
                return;
            }
            let (proc_status, tool_status, exit_code, warning_err) = map_exit_result(wait_result);
            (proc_status, tool_status, exit_code, warning_err, Ok(()))
        }
    };

    drop(output_stream);

    let finished_at_ms = inner.deps.clock.now_ms();
    let duration_ms = finished_at_ms.saturating_sub(started_at_ms);
    let final_preview = preview.render();
    let terminal_snapshot = ProcessSnapshot {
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
    };

    let should_persist = {
        let mut core = inner.core.lock().unwrap_or_else(|err| err.into_inner());
        let _ = core.processes.remove(&execution_id);
        exit_guard.disarm();
        if matches!(core.lifecycle, TurnLifecycle::Closed) {
            drop(core);
            let _ = kill_done_tx.send(Some(kill_res_for_waiter));
            return;
        }
        core.events.emit(
            Some(inner.id),
            finished_at_ms,
            EngineEvent::ProcessUpdated {
                snapshot: terminal_snapshot,
            },
        );
        if let Some(error) = warning_err {
            core.events.emit(
                Some(inner.id),
                finished_at_ms,
                EngineEvent::Warning { error },
            );
        }
        core.history_epoch == started_epoch
    };

    if should_persist {
        let execution = ShellExecution {
            execution_id,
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

        let mut writer = inner.writer.lock().await;
        let still_valid = {
            let core = inner.core.lock().unwrap_or_else(|err| err.into_inner());
            !matches!(core.lifecycle, TurnLifecycle::Closed) && core.history_epoch == started_epoch
        };

        if still_valid {
            match writer.append(Record::Shell(execution.clone())).await {
                Ok(()) => {
                    let updated_metadata = {
                        let mut core = inner.core.lock().unwrap_or_else(|err| err.into_inner());
                        if matches!(core.lifecycle, TurnLifecycle::Closed) {
                            None
                        } else {
                            inner.commit_appended_record_locked(
                                &mut core,
                                Record::Shell(execution.clone()),
                                Some(EngineEvent::ShellFinished { execution }),
                            );
                            Some(core.metadata.clone())
                        }
                    };
                    if let Some(updated_metadata) = updated_metadata
                        && let Err(error) = writer.update_metadata(updated_metadata).await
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
                Err(error) => {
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
    }

    let _ = kill_done_tx.send(Some(kill_res_for_waiter));
}

impl SessionRuntime {
    pub(super) async fn exec_shell_session(
        &self,
        request: ShellCommandRequest,
    ) -> Result<ExecutionId> {
        request.validate()?;

        let (cwd, started_epoch) = {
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
            if core.config.read_only {
                return Err(EngineError::new(
                    ErrorCode::PermissionDenied,
                    "cannot execute shell commands in a read-only session",
                ));
            }
            let cwd = resolve_shell_cwd(&core.header.cwd, request.cwd.as_deref());
            (cwd, core.history_epoch)
        };

        let cancel = self.inner.close_cancel.child_token();
        let mut spawn_guard = SpawnCancelGuard::new(cancel.clone());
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
            if matches!(core.lifecycle, TurnLifecycle::Closed) {
                Some(PostSpawnReject::Closed(handle))
            } else if core.config.read_only {
                Some(PostSpawnReject::ReadOnly(handle))
            } else {
                spawn_guard.disarm();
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

                let (stop_tx, stop_rx) = watch::channel(None);
                let (kill_done_tx, kill_done_rx) = watch::channel(None);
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
                    kill_done_tx,
                }));

                core.processes.insert(ActiveProcess {
                    snapshot: initial_snapshot.clone(),
                    cancel: cancel.clone(),
                    stop_tx,
                    kill_done_rx,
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
            spawn_guard.disarm();
            match rejection {
                PostSpawnReject::Closed(mut handle) => {
                    let _ = handle.kill().await;
                    return Err(EngineError::new(
                        ErrorCode::InvalidState,
                        "session is closed",
                    ));
                }
                PostSpawnReject::ReadOnly(mut handle) => {
                    let _ = handle.kill().await;
                    return Err(EngineError::new(
                        ErrorCode::PermissionDenied,
                        "cannot execute shell commands in a read-only session",
                    ));
                }
            }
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
        let mut kill_done_rx = {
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

        match kill_done_rx.wait_for(|value| value.is_some()).await {
            Ok(guard) => guard
                .as_ref()
                .expect("wait_for ensured kill_done value is Some")
                .clone(),
            Err(_) => Err(EngineError::new(
                ErrorCode::Internal,
                "shell process task terminated unexpectedly",
            )),
        }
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
