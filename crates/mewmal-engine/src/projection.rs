use mewmal_core::{
    AssistantPart, AssistantResponse, ContentPart, ImageAvailability, ModelSelection, Record,
    ResponseStatus, ShellExecution, ToolCall, Usage,
    ports::{InputMessage, InputPart, InstructionEntry, Role},
};

pub(crate) fn project_messages(records: &[Record]) -> Vec<InputMessage> {
    let mut messages = Vec::new();
    let start_index = match records.iter().enumerate().rev().find_map(|(idx, record)| {
        if let Record::Compaction(compaction) = record {
            Some((idx, compaction))
        } else {
            None
        }
    }) {
        Some((_compaction_idx, compaction)) => {
            if !compaction.summary.is_empty() {
                messages.push(InputMessage {
                    role: Role::User,
                    parts: vec![InputPart::Content(ContentPart::Text {
                        text: compaction.summary.clone(),
                    })],
                });
            }
            compaction.boundary.covered_record_count.min(records.len())
        }
        None => 0,
    };

    let mut pending_tool_results: Vec<InputPart> = Vec::new();
    let flush_tool_results = |pending: &mut Vec<InputPart>, out: &mut Vec<InputMessage>| {
        if !pending.is_empty() {
            out.push(InputMessage {
                role: Role::User,
                parts: std::mem::take(pending),
            });
        }
    };

    for record in &records[start_index..] {
        if !record.is_model_visible() {
            continue;
        }
        match record {
            Record::Tool(tool) => {
                pending_tool_results.push(InputPart::ToolResult(tool.result.clone()));
            }
            Record::Process(process) => {
                pending_tool_results.push(InputPart::ToolResult(process.result.clone()));
            }
            Record::User(user) => {
                flush_tool_results(&mut pending_tool_results, &mut messages);
                if !user.parts.is_empty() {
                    messages.push(InputMessage {
                        role: Role::User,
                        parts: user.parts.iter().cloned().map(InputPart::Content).collect(),
                    });
                }
            }
            Record::Assistant(assistant) => {
                flush_tool_results(&mut pending_tool_results, &mut messages);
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
            }
            Record::Shell(shell) => {
                flush_tool_results(&mut pending_tool_results, &mut messages);
                messages.push(InputMessage {
                    role: Role::User,
                    parts: vec![InputPart::Content(ContentPart::Text {
                        text: format_shell_execution(shell),
                    })],
                });
            }
            Record::Compaction(_)
            | Record::Rewind(_)
            | Record::Session(_)
            | Record::Selection(_)
            | Record::Instructions(_)
            | Record::Approval(_)
            | Record::CompactionAttempt(_)
            | Record::UsageArchive(_)
            | Record::Extension { .. } => {}
        }
    }
    flush_tool_results(&mut pending_tool_results, &mut messages);
    messages
}

fn format_shell_execution(shell: &ShellExecution) -> String {
    let mut formatted = format!("$ {} (cwd: {})", shell.command, shell.cwd.display());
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
    for message in project_messages(records) {
        for part in &message.parts {
            bytes = bytes.saturating_add(estimate_input_part_bytes(part));
        }
    }
    bytes.div_ceil(4)
}

fn estimate_input_part_bytes(part: &InputPart) -> u64 {
    match part {
        InputPart::Content(content) => estimate_content_part_bytes(content),
        InputPart::Assistant(assistant) => match assistant {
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
        },
        InputPart::ToolResult(result) => {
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
    }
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

pub(crate) fn last_selection(records: &[Record]) -> Option<ModelSelection> {
    records.iter().rev().find_map(|record| match record {
        Record::Selection(change) => Some(change.selection.clone()),
        _ => None,
    })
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

pub(crate) fn count_messages(records: &[Record]) -> usize {
    records
        .iter()
        .filter(|record| match record {
            Record::User(_) => true,
            Record::Assistant(response) => matches!(
                response.status,
                ResponseStatus::Completed | ResponseStatus::Incomplete
            ),
            _ => false,
        })
        .count()
}

#[cfg(test)]
mod tests {
    use mewmal_core::{
        ApiFormat, CompactionBoundary, CompactionId, CompactionRecord, ConnectionId, ModelId,
        RequestOptions, TurnId, UsageArchive, UserMessage,
    };

    use super::*;

    fn user_record(text: &str, ts: u64) -> Record {
        Record::User(UserMessage {
            turn_id: TurnId::new(),
            parts: vec![ContentPart::Text { text: text.into() }],
            created_at_ms: ts,
        })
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
    fn total_usage_accumulates_archives_assistants_and_compaction_attempts() {
        let selection = ModelSelection {
            connection_id: ConnectionId::parse("conn-a").unwrap(),
            model_id: ModelId::parse("model-a").unwrap(),
            options: RequestOptions::default(),
        };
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
}
