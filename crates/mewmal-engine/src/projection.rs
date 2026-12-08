use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

use mewmal_core::{
    ApprovalAudit, AssistantPart, AssistantResponse, CallId, ContentPart, ImageAvailability,
    ModelSelection, Record, ResponseStatus, SelectionPatch, ShellExecution, ToolCall, ToolResult,
    ToolStatus, Usage,
    ports::{InputMessage, InputPart, InstructionEntry, Role},
};

fn active_slice(records: &[Record]) -> (Option<&str>, &[Record]) {
    match records.iter().rev().find_map(|record| match record {
        Record::Compaction(compaction) if !compaction.summary.trim().is_empty() => Some(compaction),
        _ => None,
    }) {
        Some(compaction) => {
            let start = compaction.boundary.covered_record_count.min(records.len());
            (Some(compaction.summary.as_str()), &records[start..])
        }
        None => (None, records),
    }
}

fn is_evaluation_error_evidence(evidence: &serde_json::Map<String, serde_json::Value>) -> bool {
    evidence.len() == 1
        && evidence
            .get("evaluation_error")
            .and_then(|value| value.as_object())
            .is_some_and(|err| {
                err.get("code").is_some_and(serde_json::Value::is_string)
                    && err
                        .get("retryable")
                        .is_some_and(serde_json::Value::is_boolean)
            })
}

fn is_blank_tool_content(content: &[ContentPart]) -> bool {
    content.is_empty()
        || content
            .iter()
            .all(|part| matches!(part, ContentPart::Text { text } if text.trim().is_empty()))
}

pub(crate) fn denied_approval_reason(audit: &ApprovalAudit) -> &str {
    if is_evaluation_error_evidence(&audit.evidence) {
        return "approval policy evaluation failed";
    }
    audit
        .reason
        .as_deref()
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .unwrap_or(if audit.policy_name == "interaction" {
            "tool execution denied by user"
        } else {
            "tool execution denied"
        })
}

pub(crate) fn build_denied_tool_result(call: &ToolCall, audit: &ApprovalAudit) -> ToolResult {
    ToolResult {
        call_id: call.id.clone(),
        tool_name: call.name.clone(),
        status: ToolStatus::Denied,
        content: vec![ContentPart::Text {
            text: denied_approval_reason(audit).to_string(),
        }],
        metadata: None,
    }
}

pub(crate) fn sanitize_tool_result_for_model<'a>(
    result: &'a ToolResult,
    denied_audit: Option<&ApprovalAudit>,
) -> Cow<'a, ToolResult> {
    if result.status == ToolStatus::Denied {
        if let Some(audit) = denied_audit {
            let is_eval_error = is_evaluation_error_evidence(&audit.evidence);
            let is_blank = is_blank_tool_content(&result.content);
            if result.metadata.is_none() && !is_eval_error && !is_blank {
                return Cow::Borrowed(result);
            }
            let content = if is_eval_error {
                vec![ContentPart::Text {
                    text: "approval policy evaluation failed".into(),
                }]
            } else if is_blank {
                vec![ContentPart::Text {
                    text: denied_approval_reason(audit).to_string(),
                }]
            } else {
                result.content.clone()
            };
            return Cow::Owned(ToolResult {
                call_id: result.call_id.clone(),
                tool_name: result.tool_name.clone(),
                status: ToolStatus::Denied,
                content,
                metadata: None,
            });
        }
        if let Some(meta) = result.metadata.as_ref().and_then(|value| value.as_object())
            && !meta.contains_key("code")
            && (meta.contains_key("evidence") || meta.contains_key("reason"))
        {
            let is_eval_error = meta
                .get("evidence")
                .and_then(|value| value.as_object())
                .is_some_and(is_evaluation_error_evidence);
            let content = if is_eval_error {
                vec![ContentPart::Text {
                    text: "approval policy evaluation failed".into(),
                }]
            } else if is_blank_tool_content(&result.content) {
                vec![ContentPart::Text {
                    text: "tool execution denied".into(),
                }]
            } else {
                result.content.clone()
            };
            return Cow::Owned(ToolResult {
                call_id: result.call_id.clone(),
                tool_name: result.tool_name.clone(),
                status: ToolStatus::Denied,
                content,
                metadata: None,
            });
        }
    }
    Cow::Borrowed(result)
}

pub(crate) fn project_messages(records: &[Record]) -> Vec<InputMessage> {
    let mut messages = Vec::new();
    let (summary, slice) = active_slice(records);
    if let Some(text) = summary {
        messages.push(InputMessage {
            role: Role::User,
            parts: vec![InputPart::Content(ContentPart::Text {
                text: text.to_string(),
            })],
        });
    }

    let mut index = 0;
    while index < slice.len() {
        let record = &slice[index];
        index += 1;
        if !record.is_model_visible() {
            continue;
        }
        match record {
            Record::User(user) => {
                if !user.parts.is_empty() {
                    messages.push(InputMessage {
                        role: Role::User,
                        parts: user.parts.iter().cloned().map(InputPart::Content).collect(),
                    });
                }
            }
            Record::Assistant(assistant) => {
                if assistant.status == ResponseStatus::Incomplete {
                    let parts: Vec<InputPart> = assistant
                        .parts
                        .iter()
                        .filter(|part| !matches!(part, AssistantPart::ToolCall(_)))
                        .cloned()
                        .map(InputPart::Assistant)
                        .collect();
                    if !parts.is_empty() {
                        messages.push(InputMessage {
                            role: Role::Assistant,
                            parts,
                        });
                    }
                    continue;
                }

                if !assistant.parts.is_empty() {
                    messages.push(InputMessage {
                        role: Role::Assistant,
                        parts: assistant
                            .parts
                            .iter()
                            .cloned()
                            .map(InputPart::Assistant)
                            .collect(),
                    });
                }

                let expected_calls: Vec<&ToolCall> = assistant
                    .parts
                    .iter()
                    .filter_map(|part| match part {
                        AssistantPart::ToolCall(call) => Some(call),
                        _ => None,
                    })
                    .collect();

                if !expected_calls.is_empty() {
                    let expected_ids: HashSet<&CallId> =
                        expected_calls.iter().map(|call| &call.id).collect();
                    let mut matched: HashMap<&CallId, &ToolResult> = HashMap::new();
                    let mut denied_approvals: HashMap<&CallId, &ApprovalAudit> = HashMap::new();
                    let mut deferred_shells: Vec<&ShellExecution> = Vec::new();

                    while index < slice.len() {
                        let next = &slice[index];
                        if let Record::Approval(audit) = next {
                            if !audit.approved && expected_ids.contains(&audit.call_id) {
                                denied_approvals.entry(&audit.call_id).or_insert(audit);
                            }
                            index += 1;
                            continue;
                        }
                        if !next.is_model_visible() {
                            index += 1;
                            continue;
                        }
                        match next {
                            Record::Tool(tool) => {
                                index += 1;
                                if expected_ids.contains(&tool.result.call_id) {
                                    matched.entry(&tool.result.call_id).or_insert(&tool.result);
                                }
                            }
                            Record::Process(process) => {
                                index += 1;
                                if expected_ids.contains(&process.result.call_id) {
                                    matched
                                        .entry(&process.result.call_id)
                                        .or_insert(&process.result);
                                }
                            }
                            Record::Shell(shell) if matched.len() < expected_ids.len() => {
                                index += 1;
                                deferred_shells.push(shell);
                            }
                            _ => break,
                        }
                    }

                    let mut result_parts = Vec::with_capacity(expected_calls.len());
                    for call in expected_calls {
                        if let Some(actual) = matched.get(&call.id) {
                            let sanitized = sanitize_tool_result_for_model(
                                actual,
                                denied_approvals.get(&call.id).copied(),
                            )
                            .into_owned();
                            result_parts.push(InputPart::ToolResult(sanitized));
                        } else if let Some(audit) = denied_approvals.get(&call.id) {
                            result_parts
                                .push(InputPart::ToolResult(build_denied_tool_result(call, audit)));
                        } else {
                            result_parts.push(InputPart::ToolResult(ToolResult {
                                call_id: call.id.clone(),
                                tool_name: call.name.clone(),
                                status: ToolStatus::Interrupted,
                                content: vec![ContentPart::Text {
                                    text: "tool execution did not complete".into(),
                                }],
                                metadata: None,
                            }));
                        }
                    }
                    messages.push(InputMessage {
                        role: Role::User,
                        parts: result_parts,
                    });
                    for shell in deferred_shells {
                        messages.push(InputMessage {
                            role: Role::User,
                            parts: vec![InputPart::Content(ContentPart::Text {
                                text: format_shell_execution(shell),
                            })],
                        });
                    }
                }
            }
            Record::Shell(shell) => {
                messages.push(InputMessage {
                    role: Role::User,
                    parts: vec![InputPart::Content(ContentPart::Text {
                        text: format_shell_execution(shell),
                    })],
                });
            }
            Record::Tool(_)
            | Record::Process(_)
            | Record::Compaction(_)
            | Record::Rewind(_)
            | Record::Session(_)
            | Record::Config(_)
            | Record::Selection(_)
            | Record::Instructions(_)
            | Record::Approval(_)
            | Record::CompactionAttempt(_)
            | Record::UsageArchive(_)
            | Record::Extension { .. } => {}
        }
    }
    messages
}

fn format_shell_execution(shell: &ShellExecution) -> String {
    let mut formatted = format!("$ {} (cwd: {})", shell.command, shell.cwd.display());
    if let Some(status_label) = match shell.status {
        ToolStatus::Succeeded => None,
        ToolStatus::Failed => Some("failed"),
        ToolStatus::Denied => Some("denied"),
        ToolStatus::Interrupted => Some("interrupted"),
        ToolStatus::TimedOut => Some("timed_out"),
        ToolStatus::RunningBackground => Some("running_background"),
    } {
        formatted.push_str(&format!("\nstatus: {status_label}"));
    }
    if let Some(code) = shell.exit_code {
        formatted.push_str(&format!("\nexit_code: {code}"));
    }
    if !shell.output_preview.is_empty() {
        formatted.push('\n');
        formatted.push_str(&shell.output_preview);
    }
    formatted
}

pub(crate) fn compose_system_prompt(
    base_prompt: Option<&str>,
    instructions: &[InstructionEntry],
    tool_instructions: &[String],
) -> String {
    let mut sections: Vec<&str> = Vec::new();
    if let Some(base) = base_prompt {
        let trimmed = base.trim();
        if !trimmed.is_empty() {
            sections.push(trimmed);
        }
    }
    for entry in instructions {
        let trimmed = entry.content.trim();
        if !trimmed.is_empty() {
            sections.push(trimmed);
        }
    }
    for instruction in tool_instructions {
        let trimmed = instruction.trim();
        if !trimmed.is_empty() {
            sections.push(trimmed);
        }
    }
    sections.join("\n\n")
}

pub(crate) fn compute_total_usage(records: &[Record]) -> Usage {
    let mut total = Usage::default();
    for record in records {
        match record {
            Record::UsageArchive(archive) => {
                total.accumulate(archive.usage);
                total.accumulate(archive.compaction_usage);
            }
            Record::Assistant(response) | Record::CompactionAttempt(response) => {
                if let Some(usage) = response.usage {
                    total.accumulate(usage);
                }
            }
            _ => {}
        }
    }
    total
}

pub(crate) fn estimate_context_tokens(records: &[Record], system_prompt: &str) -> u64 {
    let mut bytes: u64 = system_prompt.len() as u64;
    let (summary, slice) = active_slice(records);
    if let Some(text) = summary {
        bytes = bytes.saturating_add(text.len() as u64);
    }
    let mut index = 0;
    while index < slice.len() {
        let record = &slice[index];
        index += 1;
        if !record.is_model_visible() {
            continue;
        }
        match record {
            Record::Assistant(assistant) => {
                bytes = bytes.saturating_add(estimate_record_bytes(record));
                if assistant.status == ResponseStatus::Incomplete {
                    continue;
                }
                let expected_calls: Vec<&CallId> = assistant
                    .parts
                    .iter()
                    .filter_map(|part| match part {
                        AssistantPart::ToolCall(call) => Some(&call.id),
                        _ => None,
                    })
                    .collect();
                if expected_calls.is_empty() {
                    continue;
                }
                let expected_ids: HashSet<&CallId> = expected_calls.iter().copied().collect();
                let mut matched: HashMap<&CallId, &ToolResult> = HashMap::new();
                let mut denied_approvals: HashMap<&CallId, &ApprovalAudit> = HashMap::new();
                while index < slice.len() {
                    let next = &slice[index];
                    if let Record::Approval(audit) = next {
                        if !audit.approved && expected_ids.contains(&audit.call_id) {
                            denied_approvals.entry(&audit.call_id).or_insert(audit);
                        }
                        index += 1;
                        continue;
                    }
                    if !next.is_model_visible() {
                        index += 1;
                        continue;
                    }
                    match next {
                        Record::Tool(tool) => {
                            index += 1;
                            if expected_ids.contains(&tool.result.call_id) {
                                matched.entry(&tool.result.call_id).or_insert(&tool.result);
                            }
                        }
                        Record::Process(process) => {
                            index += 1;
                            if expected_ids.contains(&process.result.call_id) {
                                matched
                                    .entry(&process.result.call_id)
                                    .or_insert(&process.result);
                            }
                        }
                        Record::Shell(_) if matched.len() < expected_ids.len() => {
                            index += 1;
                            bytes = bytes.saturating_add(estimate_record_bytes(next));
                        }
                        _ => break,
                    }
                }
                for call_id in expected_calls {
                    if let Some(actual) = matched.get(call_id) {
                        let sanitized = sanitize_tool_result_for_model(
                            actual,
                            denied_approvals.get(call_id).copied(),
                        );
                        bytes = bytes.saturating_add(estimate_tool_result_bytes(&sanitized));
                    } else if let Some(audit) = denied_approvals.get(call_id) {
                        bytes = bytes.saturating_add(denied_approval_reason(audit).len() as u64);
                    }
                }
            }
            Record::Tool(_) | Record::Process(_) => {}
            _ => {
                bytes = bytes.saturating_add(estimate_record_bytes(record));
            }
        }
    }
    bytes.div_ceil(4)
}

fn estimate_record_bytes(record: &Record) -> u64 {
    match record {
        Record::User(user) => user.parts.iter().fold(0u64, |acc, part| {
            acc.saturating_add(estimate_content_part_bytes(part))
        }),
        Record::Assistant(assistant) => assistant
            .parts
            .iter()
            .filter(|part| {
                assistant.status != ResponseStatus::Incomplete
                    || !matches!(part, AssistantPart::ToolCall(_))
            })
            .fold(0u64, |acc, part| {
                acc.saturating_add(estimate_assistant_part_bytes(part))
            }),
        Record::Tool(tool) => estimate_tool_result_bytes(&tool.result),
        Record::Process(process) => estimate_tool_result_bytes(&process.result),
        Record::Shell(shell) => format_shell_execution(shell).len() as u64,
        _ => 0,
    }
}

fn estimate_assistant_part_bytes(part: &AssistantPart) -> u64 {
    match part {
        AssistantPart::Text { text, .. } => text.len() as u64,
        AssistantPart::Reasoning { summary, .. } => {
            summary.as_ref().map_or(0, |text| text.len() as u64)
        }
        AssistantPart::ToolCall(call) => {
            let args_len = serde_json::to_string(&call.arguments).map_or(0, |s| s.len()) as u64;
            (call.name.len() as u64).saturating_add(args_len)
        }
        AssistantPart::Opaque { provider_state } => {
            serde_json::to_string(&provider_state.data).map_or(0, |s| s.len()) as u64
        }
    }
}

fn estimate_tool_result_bytes(result: &ToolResult) -> u64 {
    let mut total = result.tool_name.len() as u64;
    for content in &result.content {
        total = total.saturating_add(estimate_content_part_bytes(content));
    }
    if let Some(metadata) = &result.metadata {
        let meta_len = serde_json::to_string(metadata).map_or(0, |s| s.len()) as u64;
        total = total.saturating_add(meta_len);
    }
    total
}

fn estimate_content_part_bytes(part: &ContentPart) -> u64 {
    match part {
        ContentPart::Text { text } => text.len() as u64,
        ContentPart::Image { image, .. } => match image {
            ImageAvailability::Available(_) => 4_000,
            ImageAvailability::Unavailable { reason } => reason.len() as u64,
        },
        ContentPart::File(file) => (file.filename.len() as u64).saturating_add(4_000),
    }
}

pub(crate) fn last_selection(records: &[Record]) -> Option<Option<ModelSelection>> {
    records.iter().rev().find_map(|record| match record {
        Record::Selection(change) => Some(Some(change.selection.clone())),
        Record::Config(change) => match &change.selection {
            SelectionPatch::Unchanged => None,
            SelectionPatch::Set { selection } => Some(Some(selection.clone())),
            SelectionPatch::Clear => Some(None),
        },
        _ => None,
    })
}

pub(crate) fn last_session_config(records: &[Record]) -> (Option<String>, bool) {
    records
        .iter()
        .rev()
        .find_map(|record| match record {
            Record::Config(change) => Some((change.system_prompt.clone(), change.read_only)),
            _ => None,
        })
        .unwrap_or((None, false))
}

pub(crate) fn last_response_status(records: &[Record]) -> Option<ResponseStatus> {
    records.iter().rev().find_map(|record| match record {
        Record::Assistant(response) => Some(response.status),
        _ => None,
    })
}

pub(crate) fn extract_completed_tool_calls(response: &AssistantResponse) -> Vec<ToolCall> {
    if response.status != ResponseStatus::Completed {
        return Vec::new();
    }
    response
        .parts
        .iter()
        .filter_map(|part| match part {
            AssistantPart::ToolCall(call) => Some(call.clone()),
            _ => None,
        })
        .collect()
}

pub(crate) fn parts_contain_images(parts: &[ContentPart]) -> bool {
    parts.iter().any(is_available_image)
}

pub(crate) fn messages_contain_images(messages: &[InputMessage]) -> bool {
    messages.iter().any(|message| {
        message.parts.iter().any(|part| match part {
            InputPart::Content(content) => is_available_image(content),
            InputPart::ToolResult(result) => result.content.iter().any(is_available_image),
            InputPart::Assistant(_) => false,
        })
    })
}

fn is_available_image(part: &ContentPart) -> bool {
    matches!(
        part,
        ContentPart::Image {
            image: ImageAvailability::Available(_),
            ..
        }
    )
}

pub(crate) fn is_counted_message(record: &Record) -> bool {
    match record {
        Record::User(_) => true,
        Record::Assistant(response) => matches!(
            response.status,
            ResponseStatus::Completed | ResponseStatus::Incomplete
        ),
        _ => false,
    }
}

pub(crate) fn count_messages(records: &[Record]) -> usize {
    records
        .iter()
        .filter(|record| is_counted_message(record))
        .count()
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use mewmal_core::{
        ApiFormat, CompactionBoundary, CompactionId, CompactionRecord, ConnectionId, ExecutionId,
        ModelId, RequestOptions, ToolExecution, TurnId, UsageArchive, UserMessage,
    };
    use serde_json::json;

    use super::*;

    fn user_record(text: &str, ts: u64) -> Record {
        Record::User(UserMessage {
            turn_id: TurnId::new(),
            parts: vec![ContentPart::Text { text: text.into() }],
            created_at_ms: ts,
        })
    }

    fn sample_selection() -> ModelSelection {
        ModelSelection {
            connection_id: ConnectionId::parse("conn-a").unwrap(),
            model_id: ModelId::parse("model-a").unwrap(),
            options: RequestOptions::default(),
        }
    }

    #[test]
    fn background_compaction_preserves_records_appended_after_boundary() {
        let records = vec![
            user_record("covered-0", 1),
            user_record("covered-1", 2),
            user_record("during-bg", 3),
            Record::Compaction(CompactionRecord {
                id: CompactionId::new(),
                summary: "summary of 0..2".into(),
                boundary: CompactionBoundary {
                    covered_record_count: 2,
                    fingerprint: None,
                },
                wait_duration_ms: 10,
                completed_in_background: true,
                created_at_ms: 4,
            }),
            user_record("after-bg", 5),
        ];

        let projected = project_messages(&records);
        let texts: Vec<&str> = projected
            .iter()
            .filter_map(|msg| match msg.parts.first() {
                Some(InputPart::Content(ContentPart::Text { text })) => Some(text.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(texts, vec!["summary of 0..2", "during-bg", "after-bg"]);
    }

    #[test]
    fn empty_compaction_summary_retains_covered_history() {
        let records = vec![
            user_record("remember Ada", 1),
            Record::Compaction(CompactionRecord {
                id: CompactionId::new(),
                summary: "".into(),
                boundary: CompactionBoundary {
                    covered_record_count: 1,
                    fingerprint: None,
                },
                wait_duration_ms: 0,
                completed_in_background: false,
                created_at_ms: 2,
            }),
            user_record("what name?", 3),
        ];

        let projected = project_messages(&records);
        let texts: Vec<&str> = projected
            .iter()
            .filter_map(|msg| match msg.parts.first() {
                Some(InputPart::Content(ContentPart::Text { text })) => Some(text.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(texts, vec!["remember Ada", "what name?"]);

        let fallback_records = vec![
            user_record("old-0", 1),
            Record::Compaction(CompactionRecord {
                id: CompactionId::new(),
                summary: "valid summary".into(),
                boundary: CompactionBoundary {
                    covered_record_count: 1,
                    fingerprint: None,
                },
                wait_duration_ms: 0,
                completed_in_background: false,
                created_at_ms: 2,
            }),
            user_record("middle", 3),
            Record::Compaction(CompactionRecord {
                id: CompactionId::new(),
                summary: "   ".into(),
                boundary: CompactionBoundary {
                    covered_record_count: 3,
                    fingerprint: None,
                },
                wait_duration_ms: 0,
                completed_in_background: false,
                created_at_ms: 4,
            }),
            user_record("latest", 5),
        ];

        let fallback_projected = project_messages(&fallback_records);
        let fallback_texts: Vec<&str> = fallback_projected
            .iter()
            .filter_map(|msg| match msg.parts.first() {
                Some(InputPart::Content(ContentPart::Text { text })) => Some(text.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(fallback_texts, vec!["valid summary", "middle", "latest"]);
    }

    #[test]
    fn compaction_boundary_splitting_tool_exchange_drops_orphan_tool_results() {
        let turn_id = TurnId::new();
        let c1 = ToolCall {
            id: CallId::parse("c-split-1").unwrap(),
            name: "tool_a".into(),
            arguments: json!({}),
            provider_state: None,
        };
        let records = vec![
            user_record("run tool", 1),
            Record::Assistant(AssistantResponse {
                turn_id,
                attempt: 1,
                selection: sample_selection(),
                api_format: ApiFormat::Responses,
                parts: vec![AssistantPart::ToolCall(c1.clone())],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
                created_at_ms: 2,
            }),
            Record::Tool(ToolExecution {
                turn_id,
                call: c1.clone(),
                result: ToolResult {
                    call_id: c1.id.clone(),
                    tool_name: c1.name.clone(),
                    status: ToolStatus::Succeeded,
                    content: vec![ContentPart::Text {
                        text: "orphan payload".into(),
                    }],
                    metadata: None,
                },
                created_at_ms: 3,
            }),
            Record::Compaction(CompactionRecord {
                id: CompactionId::new(),
                summary: "summary across split".into(),
                boundary: CompactionBoundary {
                    covered_record_count: 2,
                    fingerprint: None,
                },
                wait_duration_ms: 0,
                completed_in_background: false,
                created_at_ms: 4,
            }),
            user_record("middle", 5),
            Record::Compaction(CompactionRecord {
                id: CompactionId::new(),
                summary: "   ".into(),
                boundary: CompactionBoundary {
                    covered_record_count: 4,
                    fingerprint: None,
                },
                wait_duration_ms: 0,
                completed_in_background: false,
                created_at_ms: 6,
            }),
            user_record("after", 7),
        ];

        let projected = project_messages(&records);
        assert!(!projected.iter().any(|msg| {
            msg.parts
                .iter()
                .any(|part| matches!(part, InputPart::ToolResult(_)))
        }));
        let texts: Vec<&str> = projected
            .iter()
            .filter_map(|msg| match msg.parts.first() {
                Some(InputPart::Content(ContentPart::Text { text })) => Some(text.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(texts, vec!["summary across split", "middle", "after"]);

        let without_orphan = vec![
            Record::Compaction(CompactionRecord {
                id: CompactionId::new(),
                summary: "summary across split".into(),
                boundary: CompactionBoundary {
                    covered_record_count: 0,
                    fingerprint: None,
                },
                wait_duration_ms: 0,
                completed_in_background: false,
                created_at_ms: 4,
            }),
            user_record("middle", 5),
            user_record("after", 7),
        ];
        assert_eq!(
            estimate_context_tokens(&records, "sys"),
            estimate_context_tokens(&without_orphan, "sys")
        );
    }

    #[test]
    fn unresolved_and_partial_tool_calls_receive_synthetic_interrupted_results() {
        let turn_id = TurnId::new();
        let c1 = ToolCall {
            id: CallId::parse("c1").unwrap(),
            name: "tool_a".into(),
            arguments: json!({}),
            provider_state: None,
        };
        let c2 = ToolCall {
            id: CallId::parse("c2").unwrap(),
            name: "tool_b".into(),
            arguments: json!({}),
            provider_state: None,
        };
        let records = vec![
            user_record("run tools", 1),
            Record::Assistant(AssistantResponse {
                turn_id,
                attempt: 1,
                selection: sample_selection(),
                api_format: ApiFormat::Responses,
                parts: vec![
                    AssistantPart::ToolCall(c1.clone()),
                    AssistantPart::ToolCall(c2.clone()),
                ],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
                created_at_ms: 2,
            }),
            Record::Tool(ToolExecution {
                turn_id,
                call: c1.clone(),
                result: ToolResult {
                    call_id: c1.id.clone(),
                    tool_name: c1.name.clone(),
                    status: ToolStatus::Succeeded,
                    content: vec![ContentPart::Text { text: "ok".into() }],
                    metadata: None,
                },
                created_at_ms: 3,
            }),
            user_record("follow up", 4),
        ];

        let projected = project_messages(&records);
        assert_eq!(projected.len(), 4);
        assert_eq!(projected[2].role, Role::User);
        assert_eq!(projected[2].parts.len(), 2);
        assert!(matches!(
            &projected[2].parts[0],
            InputPart::ToolResult(r) if r.call_id == c1.id && r.status == ToolStatus::Succeeded
        ));
        assert!(matches!(
            &projected[2].parts[1],
            InputPart::ToolResult(r) if r.call_id == c2.id && r.status == ToolStatus::Interrupted
        ));
    }

    #[test]
    fn incomplete_assistant_tool_calls_are_omitted_from_projection() {
        let turn_id = TurnId::new();
        let c1 = ToolCall {
            id: CallId::parse("c-partial").unwrap(),
            name: "tool_a".into(),
            arguments: json!({}),
            provider_state: None,
        };
        let records = vec![
            user_record("go", 1),
            Record::Assistant(AssistantResponse {
                turn_id,
                attempt: 1,
                selection: sample_selection(),
                api_format: ApiFormat::Responses,
                parts: vec![
                    AssistantPart::Text {
                        text: "partial text".into(),
                        provider_state: None,
                    },
                    AssistantPart::ToolCall(c1),
                ],
                status: ResponseStatus::Incomplete,
                reason: Some("max_output_tokens".into()),
                usage: None,
                effective_service_tier: None,
                created_at_ms: 2,
            }),
            user_record("continue", 3),
        ];

        let projected = project_messages(&records);
        assert_eq!(projected.len(), 3);
        assert_eq!(projected[1].parts.len(), 1);
        assert!(matches!(
            &projected[1].parts[0],
            InputPart::Assistant(AssistantPart::Text { text, .. }) if text == "partial text"
        ));
    }

    #[test]
    fn total_usage_accumulates_archives_assistants_and_compaction_attempts() {
        let selection = sample_selection();
        let records = vec![
            Record::UsageArchive(UsageArchive {
                usage: Usage {
                    input_tokens: 10,
                    output_tokens: 5,
                    ..Default::default()
                },
                compaction_usage: Usage {
                    input_tokens: 4,
                    output_tokens: 2,
                    ..Default::default()
                },
                cost_usd: 0.0,
                cost_partly_unknown: false,
                created_at_ms: 1,
            }),
            Record::Assistant(AssistantResponse {
                turn_id: TurnId::new(),
                attempt: 1,
                selection: selection.clone(),
                api_format: ApiFormat::Responses,
                parts: vec![],
                status: ResponseStatus::Completed,
                reason: None,
                usage: Some(Usage {
                    input_tokens: 20,
                    output_tokens: 10,
                    cached_input_tokens: 3,
                    ..Default::default()
                }),
                effective_service_tier: None,
                created_at_ms: 2,
            }),
            Record::CompactionAttempt(AssistantResponse {
                turn_id: TurnId::new(),
                attempt: 1,
                selection,
                api_format: ApiFormat::Responses,
                parts: vec![],
                status: ResponseStatus::Completed,
                reason: None,
                usage: Some(Usage {
                    input_tokens: 6,
                    output_tokens: 3,
                    ..Default::default()
                }),
                effective_service_tier: None,
                created_at_ms: 3,
            }),
        ];

        let total = compute_total_usage(&records);
        assert_eq!(total.input_tokens, 40);
        assert_eq!(total.output_tokens, 20);
        assert_eq!(total.cached_input_tokens, 3);
    }

    #[test]
    fn interleaved_visible_shell_preserves_tool_matching_order_and_token_estimate() {
        let turn_id = TurnId::new();
        let c1 = ToolCall {
            id: CallId::parse("c-interleaved-1").unwrap(),
            name: "tool_a".into(),
            arguments: json!({}),
            provider_state: None,
        };
        let c2 = ToolCall {
            id: CallId::parse("c-interleaved-2").unwrap(),
            name: "tool_b".into(),
            arguments: json!({}),
            provider_state: None,
        };
        let shell_between = ShellExecution {
            execution_id: ExecutionId::parse("shell-between").unwrap(),
            command: "echo during".into(),
            cwd: PathBuf::from("/workspace"),
            include_in_context: true,
            status: ToolStatus::Succeeded,
            exit_code: Some(0),
            output_preview: "during\n".into(),
            full_log_path: None,
            duration_ms: 10,
            created_at_ms: 4,
        };
        let shell_after = ShellExecution {
            execution_id: ExecutionId::parse("shell-after").unwrap(),
            command: "echo after".into(),
            cwd: PathBuf::from("/workspace"),
            include_in_context: true,
            status: ToolStatus::Succeeded,
            exit_code: Some(0),
            output_preview: "after\n".into(),
            full_log_path: None,
            duration_ms: 10,
            created_at_ms: 6,
        };

        let assistant = Record::Assistant(AssistantResponse {
            turn_id,
            attempt: 1,
            selection: sample_selection(),
            api_format: ApiFormat::Responses,
            parts: vec![
                AssistantPart::ToolCall(c1.clone()),
                AssistantPart::ToolCall(c2.clone()),
            ],
            status: ResponseStatus::Completed,
            reason: None,
            usage: None,
            effective_service_tier: None,
            created_at_ms: 2,
        });
        let tool1 = Record::Tool(ToolExecution {
            turn_id,
            call: c1.clone(),
            result: ToolResult {
                call_id: c1.id.clone(),
                tool_name: c1.name.clone(),
                status: ToolStatus::Succeeded,
                content: vec![ContentPart::Text {
                    text: "first result payload".into(),
                }],
                metadata: None,
            },
            created_at_ms: 3,
        });
        let tool2 = Record::Tool(ToolExecution {
            turn_id,
            call: c2.clone(),
            result: ToolResult {
                call_id: c2.id.clone(),
                tool_name: c2.name.clone(),
                status: ToolStatus::Succeeded,
                content: vec![ContentPart::Text {
                    text: "second result payload".into(),
                }],
                metadata: None,
            },
            created_at_ms: 5,
        });

        let interleaved = vec![
            user_record("run tools", 1),
            assistant.clone(),
            tool1.clone(),
            Record::Shell(shell_between.clone()),
            tool2.clone(),
            Record::Shell(shell_after.clone()),
        ];

        let projected = project_messages(&interleaved);
        assert_eq!(projected.len(), 5);
        assert_eq!(projected[2].role, Role::User);
        assert_eq!(projected[2].parts.len(), 2);
        assert!(matches!(
            &projected[2].parts[0],
            InputPart::ToolResult(r) if r.call_id == c1.id && r.status == ToolStatus::Succeeded
        ));
        assert!(matches!(
            &projected[2].parts[1],
            InputPart::ToolResult(r) if r.call_id == c2.id && r.status == ToolStatus::Succeeded
        ));
        assert_eq!(
            projected[3],
            InputMessage {
                role: Role::User,
                parts: vec![InputPart::Content(ContentPart::Text {
                    text: format_shell_execution(&shell_between),
                })],
            }
        );
        assert_eq!(
            projected[4],
            InputMessage {
                role: Role::User,
                parts: vec![InputPart::Content(ContentPart::Text {
                    text: format_shell_execution(&shell_after),
                })],
            }
        );

        let non_interleaved = vec![
            user_record("run tools", 1),
            assistant,
            tool1,
            tool2,
            Record::Shell(shell_between),
            Record::Shell(shell_after),
        ];
        assert_eq!(
            estimate_context_tokens(&interleaved, "sys"),
            estimate_context_tokens(&non_interleaved, "sys")
        );
    }

    #[test]
    fn shell_projection_includes_status_for_non_succeeded_executions() {
        let base = |status: ToolStatus, exit_code: Option<i32>| ShellExecution {
            execution_id: ExecutionId::parse("shell-status").unwrap(),
            command: "sleep 10".into(),
            cwd: PathBuf::from("/workspace"),
            include_in_context: true,
            status,
            exit_code,
            output_preview: "partial\n".into(),
            full_log_path: None,
            duration_ms: 50,
            created_at_ms: 1,
        };

        assert_eq!(
            format_shell_execution(&base(ToolStatus::Succeeded, Some(0))),
            "$ sleep 10 (cwd: /workspace)\nexit_code: 0\npartial\n"
        );
        assert_eq!(
            format_shell_execution(&base(ToolStatus::TimedOut, None)),
            "$ sleep 10 (cwd: /workspace)\nstatus: timed_out\npartial\n"
        );
        assert_eq!(
            format_shell_execution(&base(ToolStatus::Interrupted, None)),
            "$ sleep 10 (cwd: /workspace)\nstatus: interrupted\npartial\n"
        );
        assert_eq!(
            format_shell_execution(&base(ToolStatus::Failed, Some(2))),
            "$ sleep 10 (cwd: /workspace)\nstatus: failed\nexit_code: 2\npartial\n"
        );
    }

    #[test]
    fn orphan_denied_approval_projects_as_denied_without_leaking_evidence() {
        let turn_id = TurnId::new();
        let c_denied_reason = ToolCall {
            id: CallId::parse("c-denied-reason").unwrap(),
            name: "mutate".into(),
            arguments: json!({}),
            provider_state: None,
        };
        let c_denied_blank = ToolCall {
            id: CallId::parse("c-denied-blank").unwrap(),
            name: "mutate".into(),
            arguments: json!({}),
            provider_state: None,
        };
        let c_approved_orphan = ToolCall {
            id: CallId::parse("c-approved-orphan").unwrap(),
            name: "mutate".into(),
            arguments: json!({}),
            provider_state: None,
        };
        let mut evidence = serde_json::Map::new();
        evidence.insert("secret_rule".into(), json!("internal-only"));

        let records = vec![
            user_record("run tools", 1),
            Record::Assistant(AssistantResponse {
                turn_id,
                attempt: 1,
                selection: sample_selection(),
                api_format: ApiFormat::Responses,
                parts: vec![
                    AssistantPart::ToolCall(c_denied_reason.clone()),
                    AssistantPart::ToolCall(c_denied_blank.clone()),
                    AssistantPart::ToolCall(c_approved_orphan.clone()),
                ],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
                created_at_ms: 2,
            }),
            Record::Approval(ApprovalAudit {
                turn_id,
                call_id: c_denied_reason.id.clone(),
                tool_name: c_denied_reason.name.clone(),
                policy_name: "policy-a".into(),
                approved: false,
                reason: Some("blocked by policy".into()),
                evidence,
                created_at_ms: 3,
            }),
            Record::Approval(ApprovalAudit {
                turn_id,
                call_id: c_denied_blank.id.clone(),
                tool_name: c_denied_blank.name.clone(),
                policy_name: "policy-a".into(),
                approved: false,
                reason: Some("   ".into()),
                evidence: serde_json::Map::new(),
                created_at_ms: 4,
            }),
            Record::Approval(ApprovalAudit {
                turn_id,
                call_id: c_approved_orphan.id.clone(),
                tool_name: c_approved_orphan.name.clone(),
                policy_name: "policy-a".into(),
                approved: true,
                reason: None,
                evidence: serde_json::Map::new(),
                created_at_ms: 5,
            }),
        ];

        let projected = project_messages(&records);
        assert_eq!(projected.len(), 3);
        assert_eq!(projected[2].role, Role::User);
        assert_eq!(projected[2].parts.len(), 3);

        match &projected[2].parts[0] {
            InputPart::ToolResult(r) => {
                assert_eq!(r.call_id, c_denied_reason.id);
                assert_eq!(r.status, ToolStatus::Denied);
                assert_eq!(
                    r.content,
                    vec![ContentPart::Text {
                        text: "blocked by policy".into()
                    }]
                );
                assert_eq!(r.metadata, None);
            }
            other => panic!("expected denied tool result, got {other:?}"),
        }
        match &projected[2].parts[1] {
            InputPart::ToolResult(r) => {
                assert_eq!(r.call_id, c_denied_blank.id);
                assert_eq!(r.status, ToolStatus::Denied);
                assert_eq!(
                    r.content,
                    vec![ContentPart::Text {
                        text: "tool execution denied".into()
                    }]
                );
                assert_eq!(r.metadata, None);
            }
            other => panic!("expected default denied tool result, got {other:?}"),
        }
        match &projected[2].parts[2] {
            InputPart::ToolResult(r) => {
                assert_eq!(r.call_id, c_approved_orphan.id);
                assert_eq!(r.status, ToolStatus::Interrupted);
                assert_eq!(r.metadata, None);
            }
            other => panic!("expected interrupted tool result, got {other:?}"),
        }

        let long_reason = "x".repeat(400);
        let mut records_with_long_denial = records.clone();
        if let Record::Approval(audit) = &mut records_with_long_denial[2] {
            audit.reason = Some(long_reason.clone());
        }
        let est_short = estimate_context_tokens(&records, "sys");
        let est_long = estimate_context_tokens(&records_with_long_denial, "sys");
        assert!(est_long >= est_short + 90);

        let mut records_with_matched_tool = records_with_long_denial;
        records_with_matched_tool.push(Record::Tool(ToolExecution {
            turn_id,
            call: c_denied_reason.clone(),
            result: ToolResult {
                call_id: c_denied_reason.id,
                tool_name: c_denied_reason.name,
                status: ToolStatus::Denied,
                content: vec![ContentPart::Text { text: "ok".into() }],
                metadata: None,
            },
            created_at_ms: 6,
        }));
        let est_matched = estimate_context_tokens(&records_with_matched_tool, "sys");
        assert!(est_matched < est_long);
    }

    #[test]
    fn sanitize_tool_result_borrows_unchanged_results_and_preserves_policy_reason_with_non_engine_eval_key()
     {
        let ok_result = ToolResult {
            call_id: CallId::parse("ok-1").unwrap(),
            tool_name: "read".into(),
            status: ToolStatus::Succeeded,
            content: vec![ContentPart::Text {
                text: "payload".into(),
            }],
            metadata: None,
        };
        assert!(matches!(
            sanitize_tool_result_for_model(&ok_result, None),
            Cow::Borrowed(_)
        ));

        let mut policy_evidence = serde_json::Map::new();
        policy_evidence.insert("evaluation_error".into(), serde_json::Value::Bool(false));
        let policy_audit = ApprovalAudit {
            turn_id: TurnId::new(),
            call_id: CallId::parse("deny-1").unwrap(),
            tool_name: "write".into(),
            policy_name: "rules".into(),
            approved: false,
            reason: Some("maintenance window".into()),
            evidence: policy_evidence,
            created_at_ms: 1,
        };
        assert_eq!(denied_approval_reason(&policy_audit), "maintenance window");

        let clean_denied = ToolResult {
            call_id: policy_audit.call_id.clone(),
            tool_name: "write".into(),
            status: ToolStatus::Denied,
            content: vec![ContentPart::Text {
                text: "maintenance window".into(),
            }],
            metadata: None,
        };
        let sanitized = sanitize_tool_result_for_model(&clean_denied, Some(&policy_audit));
        assert!(matches!(sanitized, Cow::Borrowed(_)));
        assert_eq!(
            sanitized.content,
            vec![ContentPart::Text {
                text: "maintenance window".into(),
            }]
        );
    }
}
