use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

use mewmal_core::{
    ApprovalAudit, AssistantPart, CallId, CompactionBoundary, ConnectionId, EngineError, ErrorCode,
    ModelCost, ModelId, ModelSelection, Record, ResponseStatus, Result, RewindRecord, RewindTarget,
    SelectionChange, SelectionPatch, SessionConfig, SessionConfigChange, ToolCall, ToolExecution,
    TurnId, Usage, UsageArchive, ports::CompactionResult, record::InstructionDiscovery,
};

use crate::projection;

pub(crate) fn record_turn_id(record: &Record) -> Option<TurnId> {
    match record {
        Record::User(user) => Some(user.turn_id),
        Record::Assistant(assistant) => Some(assistant.turn_id),
        Record::Tool(tool) => Some(tool.turn_id),
        Record::Process(process) => Some(process.turn_id),
        Record::Approval(audit) => Some(audit.turn_id),
        _ => None,
    }
}

pub(crate) fn resolve_rewind_cut(records: &[Record], target: RewindTarget) -> Result<usize> {
    let min_prefix = usize::from(matches!(records.first(), Some(Record::Session(_))));
    match target {
        RewindTarget::RecordCount { count } => {
            if count > records.len() {
                return Err(EngineError::new(
                    ErrorCode::InvalidInput,
                    "rewind record count exceeds history length",
                )
                .with_detail("count", count)
                .with_detail("record_count", records.len()));
            }
            if count < min_prefix {
                return Err(EngineError::new(
                    ErrorCode::InvalidInput,
                    "cannot rewind past session header",
                )
                .with_detail("count", count));
            }
            Ok(count)
        }
        RewindTarget::BeforeTurn { turn_id } => {
            let cut = records
                .iter()
                .position(|record| record_turn_id(record) == Some(turn_id))
                .ok_or_else(|| {
                    EngineError::new(ErrorCode::NotFound, "turn not found in session history")
                        .with_detail("turn_id", turn_id.to_string())
                })?;
            if cut < min_prefix {
                return Err(EngineError::new(
                    ErrorCode::InvalidInput,
                    "cannot rewind past session header",
                )
                .with_detail("turn_id", turn_id.to_string()));
            }
            Ok(cut)
        }
    }
}

pub(crate) fn collect_usage_model_keys(records: &[Record]) -> Vec<(ConnectionId, ModelId)> {
    let mut seen = HashSet::new();
    let mut keys = Vec::new();
    for record in records {
        let selection = match record {
            Record::Assistant(response) | Record::CompactionAttempt(response)
                if response.usage.is_some() =>
            {
                &response.selection
            }
            _ => continue,
        };
        let key = (selection.connection_id.clone(), selection.model_id.clone());
        if seen.insert(key.clone()) {
            keys.push(key);
        }
    }
    keys
}

pub(crate) fn build_usage_archive(
    removed: &[Record],
    cost_lookup: &HashMap<(ConnectionId, ModelId), Option<ModelCost>>,
    now: u64,
) -> Option<UsageArchive> {
    let mut usage = Usage::default();
    let mut compaction_usage = Usage::default();
    let mut cost_usd = 0.0_f64;
    let mut cost_partly_unknown = false;
    let mut has_any = false;

    for record in removed {
        match record {
            Record::UsageArchive(previous) => {
                usage.accumulate(previous.usage);
                compaction_usage.accumulate(previous.compaction_usage);
                cost_usd += previous.cost_usd;
                cost_partly_unknown |= previous.cost_partly_unknown;
                has_any = true;
            }
            Record::Assistant(response) => {
                if let Some(entry_usage) = response.usage {
                    usage.accumulate(entry_usage);
                    has_any = true;
                    accumulate_cost(
                        &response.selection,
                        &entry_usage,
                        cost_lookup,
                        &mut cost_usd,
                        &mut cost_partly_unknown,
                    );
                }
            }
            Record::CompactionAttempt(response) => {
                if let Some(entry_usage) = response.usage {
                    compaction_usage.accumulate(entry_usage);
                    has_any = true;
                    accumulate_cost(
                        &response.selection,
                        &entry_usage,
                        cost_lookup,
                        &mut cost_usd,
                        &mut cost_partly_unknown,
                    );
                }
            }
            _ => {}
        }
    }

    has_any.then_some(UsageArchive {
        usage,
        compaction_usage,
        cost_usd,
        cost_partly_unknown,
        created_at_ms: now,
    })
}

fn accumulate_cost(
    selection: &ModelSelection,
    usage: &Usage,
    cost_lookup: &HashMap<(ConnectionId, ModelId), Option<ModelCost>>,
    cost_usd: &mut f64,
    cost_partly_unknown: &mut bool,
) {
    let key = (selection.connection_id.clone(), selection.model_id.clone());
    match cost_lookup.get(&key).and_then(|cost| cost.as_ref()) {
        Some(cost) => match cost.calculate_usd(usage) {
            Some(usd) if usd.is_finite() => *cost_usd += usd,
            _ => *cost_partly_unknown = true,
        },
        None => *cost_partly_unknown = true,
    }
}

pub(crate) fn build_rewound_records(
    records: &[Record],
    cut: usize,
    live_config: &SessionConfig,
    archive: Option<UsageArchive>,
    new_generation: u64,
    now: u64,
) -> Vec<Record> {
    let mut rewound = records[..cut].to_vec();
    if let Some(archive) = archive {
        rewound.push(Record::UsageArchive(archive));
    }

    let (projected_prompt, projected_read_only) = projection::last_session_config(&rewound);
    let projected_selection = projection::last_selection(&rewound);
    let old_selection = projection::last_selection(records);
    let target_selection = if live_config.selection.is_some() {
        Some(live_config.selection.clone())
    } else if matches!(old_selection, Some(None)) {
        Some(None)
    } else {
        None
    };

    let need_config_fields = projected_prompt != live_config.system_prompt
        || projected_read_only != live_config.read_only;
    let need_selection = projected_selection != target_selection;

    if need_config_fields || (need_selection && matches!(target_selection, Some(None))) {
        let selection = if need_selection {
            match &live_config.selection {
                Some(selection) => SelectionPatch::Set {
                    selection: selection.clone(),
                },
                None => SelectionPatch::Clear,
            }
        } else {
            SelectionPatch::Unchanged
        };
        rewound.push(Record::Config(SessionConfigChange {
            system_prompt: live_config.system_prompt.clone(),
            selection,
            read_only: live_config.read_only,
            created_at_ms: now,
        }));
    } else if need_selection && let Some(selection) = &live_config.selection {
        rewound.push(Record::Selection(SelectionChange {
            selection: selection.clone(),
            created_at_ms: now,
        }));
    }

    rewound.push(Record::Rewind(RewindRecord {
        generation: new_generation,
        created_at_ms: now,
    }));
    rewound
}

pub(crate) fn latest_compaction_covered_count(records: &[Record]) -> usize {
    records
        .iter()
        .rev()
        .find_map(|record| match record {
            Record::Compaction(compaction) if !compaction.summary.trim().is_empty() => {
                Some(compaction.boundary.covered_record_count.min(records.len()))
            }
            _ => None,
        })
        .unwrap_or(0)
}

pub(crate) fn has_compactable_records(records: &[Record]) -> bool {
    let start = latest_compaction_covered_count(records);
    records[start..].iter().any(|record| {
        record.is_model_visible() && !matches!(record, Record::Compaction(_) | Record::Rewind(_))
    })
}

pub(crate) fn project_compaction_records(
    records: &[Record],
    covered_record_count: usize,
) -> Vec<Record> {
    let prefix = &records[..covered_record_count.min(records.len())];
    let latest_compaction = records.iter().rev().find_map(|record| match record {
        Record::Compaction(compaction)
            if !compaction.summary.trim().is_empty()
                && compaction.boundary.covered_record_count <= prefix.len() =>
        {
            Some(compaction)
        }
        _ => None,
    });

    let mut projected = Vec::new();
    let start = match latest_compaction {
        Some(compaction) => {
            projected.push(Record::Compaction(compaction.clone()));
            compaction.boundary.covered_record_count
        }
        None => 0,
    };

    let slice = &prefix[start..];
    let (mut materialized_denials, mut sanitized_tools) = prepare_model_visible_denials(slice);
    for (idx, record) in slice.iter().enumerate() {
        if let Some((_, synthesized)) = materialized_denials.remove(&idx) {
            projected.push(synthesized);
            continue;
        }
        if let Some(sanitized) = sanitized_tools.remove(&idx) {
            projected.push(sanitized);
            continue;
        }
        if record.is_model_visible() && !matches!(record, Record::Compaction(_) | Record::Rewind(_))
        {
            projected.push(sanitize_standalone_tool_record(record));
        }
    }
    projected
}

fn boundary_splits_tool_exchange(records: &[Record], start: usize, boundary: usize) -> bool {
    let mut index = start;
    while index < records.len() {
        let assistant_idx = index;
        let record = &records[index];
        index += 1;
        let Record::Assistant(assistant) = record else {
            continue;
        };
        if assistant.status != ResponseStatus::Completed {
            continue;
        }
        let expected_ids: HashSet<&CallId> = assistant
            .parts
            .iter()
            .filter_map(|part| match part {
                AssistantPart::ToolCall(call) => Some(&call.id),
                _ => None,
            })
            .collect();
        if expected_ids.is_empty() {
            continue;
        }

        let mut seen: HashSet<&CallId> = HashSet::new();
        let mut denied_audit_indices: HashMap<&CallId, usize> = HashMap::new();
        let mut last_result_idx = None;
        while index < records.len() {
            let next = &records[index];
            if let Record::Approval(audit) = next {
                if !audit.approved && expected_ids.contains(&audit.call_id) {
                    denied_audit_indices.entry(&audit.call_id).or_insert(index);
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
                    if expected_ids.contains(&tool.result.call_id) {
                        seen.insert(&tool.result.call_id);
                        last_result_idx = Some(index);
                    }
                    index += 1;
                }
                Record::Process(process) => {
                    if expected_ids.contains(&process.result.call_id) {
                        seen.insert(&process.result.call_id);
                        last_result_idx = Some(index);
                    }
                    index += 1;
                }
                Record::Shell(_) if seen.len() < expected_ids.len() => {
                    index += 1;
                }
                _ => break,
            }
        }

        for (call_id, audit_idx) in denied_audit_indices {
            if !seen.contains(call_id) {
                last_result_idx =
                    Some(last_result_idx.map_or(audit_idx, |prev| prev.max(audit_idx)));
            }
        }

        if let Some(last_idx) = last_result_idx
            && assistant_idx < boundary
            && boundary <= last_idx
        {
            return true;
        }
    }
    false
}

pub(crate) fn validate_planned_boundary(
    records: &[Record],
    boundary: &CompactionBoundary,
) -> Result<()> {
    let prev_covered = latest_compaction_covered_count(records);
    if boundary.covered_record_count <= prev_covered
        || boundary.covered_record_count > records.len()
    {
        return Err(EngineError::new(
            ErrorCode::InvalidState,
            "compaction boundary is out of range or makes no forward progress",
        )
        .with_detail("covered_record_count", boundary.covered_record_count)
        .with_detail("previous_covered_record_count", prev_covered)
        .with_detail("record_count", records.len()));
    }
    if boundary_splits_tool_exchange(records, prev_covered, boundary.covered_record_count) {
        return Err(EngineError::new(
            ErrorCode::InvalidState,
            "compaction boundary splits a tool call from its result",
        )
        .with_detail("covered_record_count", boundary.covered_record_count));
    }
    Ok(())
}

pub(crate) fn validate_compaction_result(
    records: &[Record],
    snapshot_len: usize,
    planned: &CompactionBoundary,
    result: &CompactionResult,
) -> Result<()> {
    if result.summary.trim().is_empty() {
        return Err(EngineError::new(
            ErrorCode::ProtocolError,
            "compaction strategy returned an empty summary",
        ));
    }

    let prev_covered = latest_compaction_covered_count(records);
    let max_allowed = planned
        .covered_record_count
        .min(snapshot_len)
        .min(records.len());
    if result.boundary.covered_record_count <= prev_covered
        || result.boundary.covered_record_count > max_allowed
    {
        return Err(EngineError::new(
            ErrorCode::ProtocolError,
            "compaction result boundary is outside the allowed range",
        )
        .with_detail("covered_record_count", result.boundary.covered_record_count)
        .with_detail("previous_covered_record_count", prev_covered)
        .with_detail("max_allowed_record_count", max_allowed));
    }

    if boundary_splits_tool_exchange(records, prev_covered, result.boundary.covered_record_count) {
        return Err(EngineError::new(
            ErrorCode::ProtocolError,
            "compaction result boundary splits a tool call from its result",
        )
        .with_detail("covered_record_count", result.boundary.covered_record_count));
    }

    if let Some(expected_fp) = &planned.fingerprint
        && result.boundary.fingerprint.as_deref() != Some(expected_fp.as_str())
    {
        return Err(EngineError::new(
            ErrorCode::ProtocolError,
            "compaction result fingerprint does not match planned boundary",
        )
        .with_detail("expected_fingerprint", expected_fp.clone()));
    }

    Ok(())
}

pub(crate) struct ResolvedForkConfig {
    pub(crate) config: SessionConfig,
    pub(crate) selection_cleared: bool,
}

pub(crate) fn resolve_fork_config(
    source_config: &SessionConfig,
    source_records: &[Record],
    requested: SessionConfig,
    default_selection: Option<&ModelSelection>,
) -> ResolvedForkConfig {
    let source_explicitly_cleared = source_config.selection.is_none()
        && matches!(projection::last_selection(source_records), Some(None));
    let (selection, selection_cleared) = match requested.selection {
        Some(selection) => (Some(selection), false),
        None if source_explicitly_cleared => (None, true),
        None => (
            source_config
                .selection
                .clone()
                .or_else(|| default_selection.cloned()),
            false,
        ),
    };
    ResolvedForkConfig {
        config: SessionConfig {
            system_prompt: requested
                .system_prompt
                .or_else(|| source_config.system_prompt.clone()),
            selection,
            read_only: source_config.read_only || requested.read_only,
        },
        selection_cleared,
    }
}

pub(crate) fn build_initial_session_records(
    config: &SessionConfig,
    selection_cleared: bool,
    instruction_directories: Vec<PathBuf>,
    now: u64,
) -> Vec<Record> {
    let mut records = Vec::new();
    if config.read_only || config.system_prompt.is_some() || selection_cleared {
        let selection = match &config.selection {
            Some(selection) => SelectionPatch::Set {
                selection: selection.clone(),
            },
            None if selection_cleared => SelectionPatch::Clear,
            None => SelectionPatch::Unchanged,
        };
        records.push(Record::Config(SessionConfigChange {
            system_prompt: config.system_prompt.clone(),
            selection,
            read_only: config.read_only,
            created_at_ms: now,
        }));
    } else if let Some(selection) = &config.selection {
        records.push(Record::Selection(SelectionChange {
            selection: selection.clone(),
            created_at_ms: now,
        }));
    }

    if !instruction_directories.is_empty() {
        records.push(Record::Instructions(InstructionDiscovery {
            directories: instruction_directories,
            created_at_ms: now,
        }));
    }
    records
}

fn sanitize_standalone_tool_record(record: &Record) -> Record {
    match record {
        Record::Tool(tool) => {
            let mut cloned = tool.clone();
            cloned.result =
                projection::sanitize_tool_result_for_model(&tool.result, None).into_owned();
            Record::Tool(cloned)
        }
        other => other.clone(),
    }
}

fn prepare_model_visible_denials(
    source_records: &[Record],
) -> (HashMap<usize, (usize, Record)>, HashMap<usize, Record>) {
    let mut materialized = HashMap::new();
    let mut sanitized_tools = HashMap::new();
    let mut index = 0;
    while index < source_records.len() {
        let record = &source_records[index];
        index += 1;
        let Record::Assistant(assistant) = record else {
            continue;
        };
        let assistant_idx = index - 1;
        if assistant.status != ResponseStatus::Completed {
            continue;
        }
        let expected_calls: HashMap<&CallId, &ToolCall> = assistant
            .parts
            .iter()
            .filter_map(|part| match part {
                AssistantPart::ToolCall(call) => Some((&call.id, call)),
                _ => None,
            })
            .collect();
        if expected_calls.is_empty() {
            continue;
        }

        let mut matched: HashSet<&CallId> = HashSet::new();
        let mut matched_tool_slots: HashMap<&CallId, (usize, &ToolExecution)> = HashMap::new();
        let mut denied_slots: HashMap<&CallId, (usize, &ApprovalAudit)> = HashMap::new();
        while index < source_records.len() {
            let next_idx = index;
            let next = &source_records[index];
            if let Record::Approval(audit) = next {
                if !audit.approved && expected_calls.contains_key(&audit.call_id) {
                    denied_slots
                        .entry(&audit.call_id)
                        .or_insert((next_idx, audit));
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
                    if expected_calls.contains_key(&tool.result.call_id) {
                        matched.insert(&tool.result.call_id);
                        matched_tool_slots
                            .entry(&tool.result.call_id)
                            .or_insert((next_idx, tool));
                    }
                }
                Record::Process(process) => {
                    index += 1;
                    if expected_calls.contains_key(&process.result.call_id) {
                        matched.insert(&process.result.call_id);
                    }
                }
                Record::Shell(_) if matched.len() < expected_calls.len() => {
                    index += 1;
                }
                _ => break,
            }
        }

        for (call_id, (slot_idx, audit)) in denied_slots {
            if let Some(&(tool_idx, tool)) = matched_tool_slots.get(call_id) {
                let mut cloned = tool.clone();
                cloned.result =
                    projection::sanitize_tool_result_for_model(&tool.result, Some(audit))
                        .into_owned();
                sanitized_tools.insert(tool_idx, Record::Tool(cloned));
                continue;
            }
            if matched.contains(call_id) {
                continue;
            }
            let call = expected_calls[call_id];
            materialized.insert(
                slot_idx,
                (
                    assistant_idx,
                    Record::Tool(ToolExecution {
                        turn_id: assistant.turn_id,
                        call: call.clone(),
                        result: projection::build_denied_tool_result(call, audit),
                        created_at_ms: audit.created_at_ms,
                    }),
                ),
            );
        }
    }
    (materialized, sanitized_tools)
}

pub(crate) fn build_forked_records(
    source_records: &[Record],
    child_config: &SessionConfig,
    selection_cleared: bool,
    instruction_directories: Vec<PathBuf>,
    now: u64,
) -> Vec<Record> {
    let mut records = build_initial_session_records(
        child_config,
        selection_cleared,
        instruction_directories,
        now,
    );
    let base_offset = 1 + records.len();
    let compaction_boundaries: Vec<usize> = source_records
        .iter()
        .filter_map(|record| match record {
            Record::Compaction(compaction) if !compaction.summary.trim().is_empty() => Some(
                compaction
                    .boundary
                    .covered_record_count
                    .min(source_records.len()),
            ),
            _ => None,
        })
        .collect();
    let (mut materialized_denials, mut sanitized_tools) =
        prepare_model_visible_denials(source_records);
    materialized_denials.retain(|&slot_idx, (assistant_idx, _)| {
        !compaction_boundaries
            .iter()
            .any(|&covered| *assistant_idx < covered && covered <= slot_idx)
    });

    let keep: Vec<bool> = source_records
        .iter()
        .enumerate()
        .map(|(idx, record)| {
            materialized_denials.contains_key(&idx)
                || (record.is_model_visible() && !matches!(record, Record::Rewind(_)))
        })
        .collect();

    let mut index_map = Vec::with_capacity(source_records.len() + 1);
    let mut mapped = base_offset;
    for &kept in &keep {
        index_map.push(mapped);
        if kept {
            mapped += 1;
        }
    }
    index_map.push(mapped);

    for (idx, (record, &kept)) in source_records.iter().zip(&keep).enumerate() {
        if !kept {
            continue;
        }
        if let Some((_, synthesized)) = materialized_denials.remove(&idx) {
            records.push(synthesized);
            continue;
        }
        if let Some(sanitized) = sanitized_tools.remove(&idx) {
            records.push(sanitized);
            continue;
        }
        match record {
            Record::Compaction(compaction) => {
                let mut cloned = compaction.clone();
                let old_covered = cloned
                    .boundary
                    .covered_record_count
                    .min(source_records.len());
                cloned.boundary.covered_record_count = index_map[old_covered];
                records.push(Record::Compaction(cloned));
            }
            other => records.push(sanitize_standalone_tool_record(other)),
        }
    }

    records
}

#[cfg(test)]
mod tests {
    use mewmal_core::{
        ApiFormat, ApprovalAudit, AssistantResponse, CompactionId, CompactionRecord, ContentPart,
        ExecutionId, ModelRate, RequestOptions, SessionHeader, SessionId, ShellExecution, ToolCall,
        ToolExecution, ToolResult, ToolStatus, UserMessage, ports::InputPart,
        record::RECORD_FORMAT_VERSION,
    };
    use serde_json::Map;

    use super::*;

    fn sample_selection(model: &str) -> ModelSelection {
        ModelSelection {
            connection_id: ConnectionId::parse("conn-a").unwrap(),
            model_id: ModelId::parse(model).unwrap(),
            options: RequestOptions::default(),
        }
    }

    fn header(ts: u64) -> Record {
        Record::Session(SessionHeader {
            id: SessionId::new(),
            cwd: PathBuf::from("/workspace"),
            parent_session_id: None,
            created_at_ms: ts,
            version: RECORD_FORMAT_VERSION,
        })
    }

    fn user(turn_id: TurnId, text: &str, ts: u64) -> Record {
        Record::User(UserMessage {
            turn_id,
            parts: vec![ContentPart::Text { text: text.into() }],
            created_at_ms: ts,
        })
    }

    fn assistant(turn_id: TurnId, text: &str, usage: Option<Usage>, ts: u64) -> Record {
        Record::Assistant(AssistantResponse {
            turn_id,
            attempt: 1,
            selection: sample_selection("model-a"),
            api_format: ApiFormat::Responses,
            parts: vec![AssistantPart::Text {
                text: text.into(),
                provider_state: None,
            }],
            status: ResponseStatus::Completed,
            reason: None,
            usage,
            effective_service_tier: None,
            created_at_ms: ts,
        })
    }

    #[test]
    fn resolve_rewind_cut_validates_bounds_and_turn_ids() {
        let t1 = TurnId::new();
        let t2 = TurnId::new();
        let records = vec![header(1), user(t1, "one", 2), user(t2, "two", 3)];

        assert_eq!(
            resolve_rewind_cut(&records, RewindTarget::BeforeTurn { turn_id: t2 }).unwrap(),
            2
        );
        assert_eq!(
            resolve_rewind_cut(&records, RewindTarget::RecordCount { count: 1 }).unwrap(),
            1
        );
        assert_eq!(
            resolve_rewind_cut(&records, RewindTarget::RecordCount { count: 3 }).unwrap(),
            3
        );
        assert_eq!(
            resolve_rewind_cut(&records, RewindTarget::RecordCount { count: 0 })
                .unwrap_err()
                .code,
            ErrorCode::InvalidInput
        );
        assert_eq!(
            resolve_rewind_cut(&records, RewindTarget::RecordCount { count: 4 })
                .unwrap_err()
                .code,
            ErrorCode::InvalidInput
        );
        assert_eq!(
            resolve_rewind_cut(
                &records,
                RewindTarget::BeforeTurn {
                    turn_id: TurnId::new(),
                },
            )
            .unwrap_err()
            .code,
            ErrorCode::NotFound
        );
    }

    #[test]
    fn build_usage_archive_accumulates_usage_and_marks_unknown_cost() {
        let t1 = TurnId::new();
        let removed = vec![
            Record::UsageArchive(UsageArchive {
                usage: Usage {
                    input_tokens: 10,
                    output_tokens: 5,
                    ..Default::default()
                },
                compaction_usage: Usage {
                    input_tokens: 2,
                    output_tokens: 1,
                    ..Default::default()
                },
                cost_usd: 0.25,
                cost_partly_unknown: false,
                created_at_ms: 1,
            }),
            assistant(
                t1,
                "hi",
                Some(Usage {
                    input_tokens: 1_000_000,
                    output_tokens: 500_000,
                    ..Default::default()
                }),
                2,
            ),
            Record::CompactionAttempt(AssistantResponse {
                turn_id: TurnId::new(),
                attempt: 1,
                selection: sample_selection("unknown-model"),
                api_format: ApiFormat::Responses,
                parts: vec![],
                status: ResponseStatus::Completed,
                reason: None,
                usage: Some(Usage {
                    input_tokens: 100,
                    output_tokens: 50,
                    ..Default::default()
                }),
                effective_service_tier: None,
                created_at_ms: 3,
            }),
        ];

        let mut lookup = HashMap::new();
        lookup.insert(
            (
                ConnectionId::parse("conn-a").unwrap(),
                ModelId::parse("model-a").unwrap(),
            ),
            Some(ModelCost::TokenFixed {
                rate: ModelRate {
                    input_tokens_up_to: None,
                    input_per_million: 2.0,
                    output_per_million: 4.0,
                    cache_read_per_million: None,
                    cache_write_per_million: None,
                },
            }),
        );
        lookup.insert(
            (
                ConnectionId::parse("conn-a").unwrap(),
                ModelId::parse("unknown-model").unwrap(),
            ),
            Some(ModelCost::Variable),
        );

        let archive = build_usage_archive(&removed, &lookup, 99).unwrap();
        assert_eq!(archive.usage.input_tokens, 1_000_010);
        assert_eq!(archive.usage.output_tokens, 500_005);
        assert_eq!(archive.compaction_usage.input_tokens, 102);
        assert_eq!(archive.compaction_usage.output_tokens, 51);
        assert!((archive.cost_usd - 4.25).abs() < 1e-9);
        assert!(archive.cost_partly_unknown);
        assert_eq!(archive.created_at_ms, 99);
    }

    #[test]
    fn build_forked_records_excludes_non_context_shells_and_remaps_compaction_boundary() {
        let t1 = TurnId::new();
        let t2 = TurnId::new();
        let source_records = vec![
            header(1),
            Record::Shell(ShellExecution {
                execution_id: ExecutionId::parse("exec-hidden").unwrap(),
                command: "secret".into(),
                cwd: PathBuf::from("/workspace"),
                include_in_context: false,
                status: ToolStatus::Succeeded,
                exit_code: Some(0),
                output_preview: "hidden output".into(),
                full_log_path: None,
                duration_ms: 5,
                created_at_ms: 2,
            }),
            user(t1, "before compaction", 3),
            Record::Approval(ApprovalAudit {
                turn_id: t1,
                call_id: CallId::parse("c1").unwrap(),
                tool_name: "Bash".into(),
                policy_name: "manual".into(),
                approved: true,
                reason: None,
                evidence: Map::new(),
                created_at_ms: 4,
            }),
            assistant(t1, "reply 1", None, 5),
            Record::Compaction(CompactionRecord {
                id: CompactionId::new(),
                summary: "summary of t1".into(),
                boundary: CompactionBoundary {
                    covered_record_count: 5,
                    fingerprint: Some("fp-1".into()),
                },
                wait_duration_ms: 0,
                completed_in_background: true,
                created_at_ms: 6,
            }),
            Record::Shell(ShellExecution {
                execution_id: ExecutionId::parse("exec-visible").unwrap(),
                command: "echo hi".into(),
                cwd: PathBuf::from("/workspace"),
                include_in_context: true,
                status: ToolStatus::Succeeded,
                exit_code: Some(0),
                output_preview: "hi".into(),
                full_log_path: None,
                duration_ms: 5,
                created_at_ms: 7,
            }),
            user(t2, "after compaction", 8),
        ];

        let child_config = SessionConfig {
            system_prompt: Some("child prompt".into()),
            selection: Some(sample_selection("model-a")),
            read_only: true,
        };
        let appended = build_forked_records(&source_records, &child_config, false, vec![], 10);
        let mut child_records = vec![header(10)];
        child_records.extend(appended);

        assert!(
            !child_records
                .iter()
                .any(|r| matches!(r, Record::Shell(s) if !s.include_in_context))
        );
        assert!(
            !child_records
                .iter()
                .any(|r| matches!(r, Record::Approval(_)))
        );
        assert_eq!(
            projection::project_messages(&child_records),
            projection::project_messages(&source_records)
        );
    }

    #[test]
    fn project_compaction_records_excludes_hidden_shells_and_keeps_prior_summary_first() {
        let t1 = TurnId::new();
        let t2 = TurnId::new();
        let records = vec![
            header(1),
            user(t1, "superseded", 2),
            user(t2, "post-boundary", 3),
            Record::Compaction(CompactionRecord {
                id: CompactionId::new(),
                summary: "prior summary".into(),
                boundary: CompactionBoundary {
                    covered_record_count: 2,
                    fingerprint: None,
                },
                wait_duration_ms: 0,
                completed_in_background: true,
                created_at_ms: 4,
            }),
            Record::Shell(ShellExecution {
                execution_id: ExecutionId::parse("exec-hidden").unwrap(),
                command: "env".into(),
                cwd: PathBuf::from("/workspace"),
                include_in_context: false,
                status: ToolStatus::Succeeded,
                exit_code: Some(0),
                output_preview: "SECRET=1".into(),
                full_log_path: None,
                duration_ms: 1,
                created_at_ms: 5,
            }),
            assistant(t2, "visible reply", None, 6),
        ];

        let projected = project_compaction_records(&records, records.len());
        assert_eq!(projected.len(), 3);
        assert!(matches!(
            &projected[0],
            Record::Compaction(c) if c.summary == "prior summary"
        ));
        assert!(matches!(&projected[1], Record::User(u) if u.turn_id == t2));
        assert!(matches!(&projected[2], Record::Assistant(a) if a.turn_id == t2));

        let partial_before_compaction_record = project_compaction_records(&records, 3);
        assert_eq!(partial_before_compaction_record.len(), 2);
        assert!(matches!(
            &partial_before_compaction_record[0],
            Record::Compaction(c) if c.summary == "prior summary"
        ));
        assert!(matches!(
            &partial_before_compaction_record[1],
            Record::User(u) if u.turn_id == t2
        ));
    }

    #[test]
    fn compaction_boundary_validation_rejects_splitting_tool_exchange() {
        let t1 = TurnId::new();
        let call_a = CallId::parse("call-a").unwrap();
        let call_b = CallId::parse("call-b").unwrap();
        let records = vec![
            header(1),
            user(t1, "run tools", 2),
            Record::Assistant(AssistantResponse {
                turn_id: t1,
                attempt: 1,
                selection: sample_selection("model-a"),
                api_format: ApiFormat::Responses,
                parts: vec![
                    AssistantPart::ToolCall(ToolCall {
                        id: call_a.clone(),
                        name: "read".into(),
                        arguments: serde_json::json!({}),
                        provider_state: None,
                    }),
                    AssistantPart::ToolCall(ToolCall {
                        id: call_b.clone(),
                        name: "read".into(),
                        arguments: serde_json::json!({}),
                        provider_state: None,
                    }),
                ],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
                created_at_ms: 3,
            }),
            Record::Approval(ApprovalAudit {
                turn_id: t1,
                call_id: call_a.clone(),
                tool_name: "read".into(),
                policy_name: "auto".into(),
                approved: true,
                reason: None,
                evidence: Map::new(),
                created_at_ms: 4,
            }),
            Record::Tool(ToolExecution {
                turn_id: t1,
                call: ToolCall {
                    id: call_a.clone(),
                    name: "read".into(),
                    arguments: serde_json::json!({}),
                    provider_state: None,
                },
                result: ToolResult {
                    call_id: call_a,
                    tool_name: "read".into(),
                    status: ToolStatus::Succeeded,
                    content: vec![ContentPart::Text { text: "a".into() }],
                    metadata: None,
                },
                created_at_ms: 5,
            }),
            Record::Tool(ToolExecution {
                turn_id: t1,
                call: ToolCall {
                    id: call_b.clone(),
                    name: "read".into(),
                    arguments: serde_json::json!({}),
                    provider_state: None,
                },
                result: ToolResult {
                    call_id: call_b,
                    tool_name: "read".into(),
                    status: ToolStatus::Succeeded,
                    content: vec![ContentPart::Text { text: "b".into() }],
                    metadata: None,
                },
                created_at_ms: 6,
            }),
        ];

        assert!(
            validate_planned_boundary(
                &records,
                &CompactionBoundary {
                    covered_record_count: 2,
                    fingerprint: None,
                },
            )
            .is_ok()
        );
        for split in [3, 4, 5] {
            let err = validate_planned_boundary(
                &records,
                &CompactionBoundary {
                    covered_record_count: split,
                    fingerprint: None,
                },
            )
            .unwrap_err();
            assert_eq!(err.code, ErrorCode::InvalidState);

            let planned = CompactionBoundary {
                covered_record_count: 6,
                fingerprint: None,
            };
            let result = CompactionResult {
                summary: "summary".into(),
                boundary: CompactionBoundary {
                    covered_record_count: split,
                    fingerprint: None,
                },
                usage: None,
                wait_duration_ms: 0,
                completed_in_background: false,
            };
            let res_err =
                validate_compaction_result(&records, records.len(), &planned, &result).unwrap_err();
            assert_eq!(res_err.code, ErrorCode::ProtocolError);
        }
        assert!(
            validate_planned_boundary(
                &records,
                &CompactionBoundary {
                    covered_record_count: 6,
                    fingerprint: None,
                },
            )
            .is_ok()
        );
    }

    #[test]
    fn compaction_boundary_validation_rejects_splitting_tool_exchange_across_interleaved_shell() {
        let t1 = TurnId::new();
        let call_a = CallId::parse("call-shell-a").unwrap();
        let call_b = CallId::parse("call-shell-b").unwrap();
        let records = vec![
            header(1),
            user(t1, "run tools", 2),
            Record::Assistant(AssistantResponse {
                turn_id: t1,
                attempt: 1,
                selection: sample_selection("model-a"),
                api_format: ApiFormat::Responses,
                parts: vec![
                    AssistantPart::ToolCall(ToolCall {
                        id: call_a.clone(),
                        name: "read".into(),
                        arguments: serde_json::json!({}),
                        provider_state: None,
                    }),
                    AssistantPart::ToolCall(ToolCall {
                        id: call_b.clone(),
                        name: "read".into(),
                        arguments: serde_json::json!({}),
                        provider_state: None,
                    }),
                ],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
                created_at_ms: 3,
            }),
            Record::Tool(ToolExecution {
                turn_id: t1,
                call: ToolCall {
                    id: call_a.clone(),
                    name: "read".into(),
                    arguments: serde_json::json!({}),
                    provider_state: None,
                },
                result: ToolResult {
                    call_id: call_a,
                    tool_name: "read".into(),
                    status: ToolStatus::Succeeded,
                    content: vec![ContentPart::Text { text: "a".into() }],
                    metadata: None,
                },
                created_at_ms: 4,
            }),
            Record::Shell(ShellExecution {
                execution_id: ExecutionId::parse("exec-interleaved").unwrap(),
                command: "echo mid".into(),
                cwd: PathBuf::from("/workspace"),
                include_in_context: true,
                status: ToolStatus::Succeeded,
                exit_code: Some(0),
                output_preview: "mid\n".into(),
                full_log_path: None,
                duration_ms: 3,
                created_at_ms: 5,
            }),
            Record::Tool(ToolExecution {
                turn_id: t1,
                call: ToolCall {
                    id: call_b.clone(),
                    name: "read".into(),
                    arguments: serde_json::json!({}),
                    provider_state: None,
                },
                result: ToolResult {
                    call_id: call_b,
                    tool_name: "read".into(),
                    status: ToolStatus::Succeeded,
                    content: vec![ContentPart::Text { text: "b".into() }],
                    metadata: None,
                },
                created_at_ms: 6,
            }),
            Record::Shell(ShellExecution {
                execution_id: ExecutionId::parse("exec-after").unwrap(),
                command: "echo post".into(),
                cwd: PathBuf::from("/workspace"),
                include_in_context: true,
                status: ToolStatus::Succeeded,
                exit_code: Some(0),
                output_preview: "post\n".into(),
                full_log_path: None,
                duration_ms: 3,
                created_at_ms: 7,
            }),
        ];

        assert!(
            validate_planned_boundary(
                &records,
                &CompactionBoundary {
                    covered_record_count: 2,
                    fingerprint: None,
                },
            )
            .is_ok()
        );
        for split in [3, 4, 5] {
            let err = validate_planned_boundary(
                &records,
                &CompactionBoundary {
                    covered_record_count: split,
                    fingerprint: None,
                },
            )
            .unwrap_err();
            assert_eq!(err.code, ErrorCode::InvalidState);

            let planned = CompactionBoundary {
                covered_record_count: 6,
                fingerprint: None,
            };
            let result = CompactionResult {
                summary: "summary".into(),
                boundary: CompactionBoundary {
                    covered_record_count: split,
                    fingerprint: None,
                },
                usage: None,
                wait_duration_ms: 0,
                completed_in_background: false,
            };
            let res_err =
                validate_compaction_result(&records, records.len(), &planned, &result).unwrap_err();
            assert_eq!(res_err.code, ErrorCode::ProtocolError);
        }
        assert!(
            validate_planned_boundary(
                &records,
                &CompactionBoundary {
                    covered_record_count: 6,
                    fingerprint: None,
                },
            )
            .is_ok()
        );
    }

    #[test]
    fn compaction_boundary_and_projection_preserve_orphan_denied_approvals() {
        let t1 = TurnId::new();
        let call_orphan = CallId::parse("call-orphan").unwrap();
        let single_records = vec![
            header(1),
            user(t1, "run guarded tool", 2),
            Record::Assistant(AssistantResponse {
                turn_id: t1,
                attempt: 1,
                selection: sample_selection("model-a"),
                api_format: ApiFormat::Responses,
                parts: vec![AssistantPart::ToolCall(ToolCall {
                    id: call_orphan.clone(),
                    name: "guarded".into(),
                    arguments: serde_json::json!({}),
                    provider_state: None,
                })],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
                created_at_ms: 3,
            }),
            Record::Approval(ApprovalAudit {
                turn_id: t1,
                call_id: call_orphan.clone(),
                tool_name: "guarded".into(),
                policy_name: "policy".into(),
                approved: false,
                reason: Some("blocked by policy".into()),
                evidence: Map::new(),
                created_at_ms: 4,
            }),
            user(t1, "follow up", 5),
        ];

        assert!(
            validate_planned_boundary(
                &single_records,
                &CompactionBoundary {
                    covered_record_count: 2,
                    fingerprint: None,
                },
            )
            .is_ok()
        );
        let split_err = validate_planned_boundary(
            &single_records,
            &CompactionBoundary {
                covered_record_count: 3,
                fingerprint: None,
            },
        )
        .unwrap_err();
        assert_eq!(split_err.code, ErrorCode::InvalidState);
        assert!(
            validate_planned_boundary(
                &single_records,
                &CompactionBoundary {
                    covered_record_count: 4,
                    fingerprint: None,
                },
            )
            .is_ok()
        );

        let single_projected = project_compaction_records(&single_records, 4);
        assert!(
            !single_projected
                .iter()
                .any(|record| matches!(record, Record::Approval(_)))
        );
        let single_tools: Vec<&ToolExecution> = single_projected
            .iter()
            .filter_map(|record| match record {
                Record::Tool(tool) => Some(tool),
                _ => None,
            })
            .collect();
        assert_eq!(single_tools.len(), 1);
        assert_eq!(single_tools[0].result.call_id, call_orphan);
        assert_eq!(single_tools[0].result.status, ToolStatus::Denied);
        assert_eq!(
            single_tools[0].result.content,
            vec![ContentPart::Text {
                text: "blocked by policy".into()
            }]
        );

        let call_real = CallId::parse("call-real").unwrap();
        let mixed_records = vec![
            header(10),
            user(t1, "run two tools", 11),
            Record::Assistant(AssistantResponse {
                turn_id: t1,
                attempt: 1,
                selection: sample_selection("model-a"),
                api_format: ApiFormat::Responses,
                parts: vec![
                    AssistantPart::ToolCall(ToolCall {
                        id: call_real.clone(),
                        name: "guarded".into(),
                        arguments: serde_json::json!({}),
                        provider_state: None,
                    }),
                    AssistantPart::ToolCall(ToolCall {
                        id: call_orphan.clone(),
                        name: "guarded".into(),
                        arguments: serde_json::json!({}),
                        provider_state: None,
                    }),
                ],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
                created_at_ms: 12,
            }),
            Record::Approval(ApprovalAudit {
                turn_id: t1,
                call_id: call_real.clone(),
                tool_name: "guarded".into(),
                policy_name: "policy".into(),
                approved: false,
                reason: Some("audit reason for real".into()),
                evidence: Map::new(),
                created_at_ms: 13,
            }),
            Record::Tool(ToolExecution {
                turn_id: t1,
                call: ToolCall {
                    id: call_real.clone(),
                    name: "guarded".into(),
                    arguments: serde_json::json!({}),
                    provider_state: None,
                },
                result: ToolResult {
                    call_id: call_real.clone(),
                    tool_name: "guarded".into(),
                    status: ToolStatus::Denied,
                    content: vec![ContentPart::Text {
                        text: "real tool denial".into(),
                    }],
                    metadata: None,
                },
                created_at_ms: 14,
            }),
            Record::Approval(ApprovalAudit {
                turn_id: t1,
                call_id: call_orphan.clone(),
                tool_name: "guarded".into(),
                policy_name: "policy".into(),
                approved: false,
                reason: Some("orphan denial".into()),
                evidence: Map::new(),
                created_at_ms: 15,
            }),
            user(t1, "after mixed", 16),
        ];

        for split in [3, 4, 5] {
            let err = validate_planned_boundary(
                &mixed_records,
                &CompactionBoundary {
                    covered_record_count: split,
                    fingerprint: None,
                },
            )
            .unwrap_err();
            assert_eq!(err.code, ErrorCode::InvalidState);
        }
        assert!(
            validate_planned_boundary(
                &mixed_records,
                &CompactionBoundary {
                    covered_record_count: 6,
                    fingerprint: None,
                },
            )
            .is_ok()
        );

        let mixed_projected = project_compaction_records(&mixed_records, 6);
        assert!(
            !mixed_projected
                .iter()
                .any(|record| matches!(record, Record::Approval(_)))
        );
        let mixed_tools: Vec<&ToolExecution> = mixed_projected
            .iter()
            .filter_map(|record| match record {
                Record::Tool(tool) => Some(tool),
                _ => None,
            })
            .collect();
        assert_eq!(mixed_tools.len(), 2);
        assert_eq!(mixed_tools[0].result.call_id, call_real);
        assert_eq!(mixed_tools[0].result.status, ToolStatus::Denied);
        assert_eq!(
            mixed_tools[0].result.content,
            vec![ContentPart::Text {
                text: "real tool denial".into()
            }]
        );
        assert_eq!(mixed_tools[1].result.call_id, call_orphan);
        assert_eq!(mixed_tools[1].result.status, ToolStatus::Denied);
        assert_eq!(
            mixed_tools[1].result.content,
            vec![ContentPart::Text {
                text: "orphan denial".into()
            }]
        );
    }

    #[test]
    fn fork_and_projection_drop_orphan_denied_approval_split_by_legacy_compaction() {
        let t1 = TurnId::new();
        let t2 = TurnId::new();
        let t3 = TurnId::new();
        let call_orphan = CallId::parse("call-orphan").unwrap();
        let records = vec![
            header(1),
            user(t1, "run", 2),
            Record::Assistant(AssistantResponse {
                turn_id: t1,
                attempt: 1,
                selection: sample_selection("model-a"),
                api_format: ApiFormat::Responses,
                parts: vec![AssistantPart::ToolCall(ToolCall {
                    id: call_orphan.clone(),
                    name: "guarded".into(),
                    arguments: serde_json::json!({}),
                    provider_state: None,
                })],
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
                created_at_ms: 3,
            }),
            Record::Approval(ApprovalAudit {
                turn_id: t1,
                call_id: call_orphan.clone(),
                tool_name: "guarded".into(),
                policy_name: "policy".into(),
                approved: false,
                reason: Some("blocked by legacy policy".into()),
                evidence: Map::new(),
                created_at_ms: 4,
            }),
            Record::Compaction(CompactionRecord {
                id: CompactionId::new(),
                summary: "legacy summary".into(),
                boundary: CompactionBoundary {
                    covered_record_count: 3,
                    fingerprint: None,
                },
                wait_duration_ms: 0,
                completed_in_background: false,
                created_at_ms: 5,
            }),
            user(t2, "next", 6),
        ];

        let parent_messages = projection::project_messages(&records);
        assert!(!parent_messages.iter().any(|message| {
            message
                .parts
                .iter()
                .any(|part| matches!(part, InputPart::ToolResult(_)))
        }));
        let parent_compaction = project_compaction_records(&records, records.len());
        assert!(
            !parent_compaction
                .iter()
                .any(|record| matches!(record, Record::Tool(_) | Record::Approval(_)))
        );

        let appended = build_forked_records(&records, &SessionConfig::default(), false, vec![], 10);
        let mut child = vec![header(10)];
        child.extend(appended);

        let child_compaction = project_compaction_records(&child, child.len());
        assert_eq!(child_compaction.len(), 2);
        assert!(matches!(
            &child_compaction[0],
            Record::Compaction(c) if c.summary == "legacy summary"
        ));
        assert!(matches!(
            &child_compaction[1],
            Record::User(u) if u.turn_id == t2
                && u.parts == vec![ContentPart::Text { text: "next".into() }]
        ));
        assert!(
            !child_compaction
                .iter()
                .any(|record| matches!(record, Record::Tool(_) | Record::Approval(_)))
        );
        assert!(
            !child
                .iter()
                .any(|record| matches!(record, Record::Tool(_) | Record::Approval(_)))
        );
        let child_messages = projection::project_messages(&child);
        assert_eq!(child_messages, parent_messages);
        assert!(!child_messages.iter().any(|message| {
            message
                .parts
                .iter()
                .any(|part| matches!(part, InputPart::ToolResult(_)))
        }));

        let call_after = CallId::parse("call-after").unwrap();
        let mut records_with_post_denial = records;
        records_with_post_denial.push(Record::Assistant(AssistantResponse {
            turn_id: t2,
            attempt: 1,
            selection: sample_selection("model-a"),
            api_format: ApiFormat::Responses,
            parts: vec![AssistantPart::ToolCall(ToolCall {
                id: call_after.clone(),
                name: "guarded".into(),
                arguments: serde_json::json!({}),
                provider_state: None,
            })],
            status: ResponseStatus::Completed,
            reason: None,
            usage: None,
            effective_service_tier: None,
            created_at_ms: 7,
        }));
        records_with_post_denial.push(Record::Approval(ApprovalAudit {
            turn_id: t2,
            call_id: call_after.clone(),
            tool_name: "guarded".into(),
            policy_name: "policy".into(),
            approved: false,
            reason: Some("post-boundary denial".into()),
            evidence: Map::new(),
            created_at_ms: 8,
        }));
        records_with_post_denial.push(user(t3, "final", 9));

        let post_parent_compaction =
            project_compaction_records(&records_with_post_denial, records_with_post_denial.len());
        assert!(
            !post_parent_compaction
                .iter()
                .any(|record| matches!(record, Record::Approval(_)))
        );
        let post_parent_tools: Vec<&ToolExecution> = post_parent_compaction
            .iter()
            .filter_map(|record| match record {
                Record::Tool(tool) => Some(tool),
                _ => None,
            })
            .collect();
        assert_eq!(post_parent_tools.len(), 1);
        assert_eq!(post_parent_tools[0].result.call_id, call_after);
        assert_eq!(post_parent_tools[0].result.status, ToolStatus::Denied);
        assert_eq!(
            post_parent_tools[0].result.content,
            vec![ContentPart::Text {
                text: "post-boundary denial".into()
            }]
        );

        let post_appended = build_forked_records(
            &records_with_post_denial,
            &SessionConfig::default(),
            false,
            vec![],
            20,
        );
        let mut post_child = vec![header(20)];
        post_child.extend(post_appended);

        assert!(
            !post_child
                .iter()
                .any(|record| matches!(record, Record::Approval(_)))
        );
        let post_child_compaction = project_compaction_records(&post_child, post_child.len());
        assert!(
            !post_child_compaction
                .iter()
                .any(|record| matches!(record, Record::Approval(_)))
        );
        let post_child_tools: Vec<&ToolExecution> = post_child_compaction
            .iter()
            .filter_map(|record| match record {
                Record::Tool(tool) => Some(tool),
                _ => None,
            })
            .collect();
        assert_eq!(post_child_tools.len(), 1);
        assert_eq!(post_child_tools[0].result.call_id, call_after);
        assert_eq!(post_child_tools[0].result.status, ToolStatus::Denied);
        assert_eq!(
            post_child_tools[0].result.content,
            vec![ContentPart::Text {
                text: "post-boundary denial".into()
            }]
        );
        assert_eq!(
            projection::project_messages(&post_child),
            projection::project_messages(&records_with_post_denial)
        );
    }

    #[test]
    fn compaction_boundary_validation_ignores_pre_compaction_split_denials() {
        let t1 = TurnId::new();
        let t2 = TurnId::new();
        let t3 = TurnId::new();
        let c1 = CallId::parse("call-1").unwrap();
        let c2 = CallId::parse("call-2").unwrap();
        let c_post = CallId::parse("call-post").unwrap();

        let tool_calls_assistant = |turn_id: TurnId, calls: &[&CallId], ts: u64| {
            Record::Assistant(AssistantResponse {
                turn_id,
                attempt: 1,
                selection: sample_selection("model-a"),
                api_format: ApiFormat::Responses,
                parts: calls
                    .iter()
                    .map(|id| {
                        AssistantPart::ToolCall(ToolCall {
                            id: (*id).clone(),
                            name: "guarded".into(),
                            arguments: serde_json::json!({}),
                            provider_state: None,
                        })
                    })
                    .collect(),
                status: ResponseStatus::Completed,
                reason: None,
                usage: None,
                effective_service_tier: None,
                created_at_ms: ts,
            })
        };
        let denied_approval = |turn_id: TurnId, call_id: &CallId, reason: &str, ts: u64| {
            Record::Approval(ApprovalAudit {
                turn_id,
                call_id: call_id.clone(),
                tool_name: "guarded".into(),
                policy_name: "policy".into(),
                approved: false,
                reason: Some(reason.into()),
                evidence: Map::new(),
                created_at_ms: ts,
            })
        };
        let executed_tool = |turn_id: TurnId, call_id: &CallId, ts: u64| {
            Record::Tool(ToolExecution {
                turn_id,
                call: ToolCall {
                    id: call_id.clone(),
                    name: "guarded".into(),
                    arguments: serde_json::json!({}),
                    provider_state: None,
                },
                result: ToolResult {
                    call_id: call_id.clone(),
                    tool_name: "guarded".into(),
                    status: ToolStatus::Succeeded,
                    content: vec![ContentPart::Text { text: "ok".into() }],
                    metadata: None,
                },
                created_at_ms: ts,
            })
        };
        let compaction = |covered_record_count: usize, ts: u64| {
            Record::Compaction(CompactionRecord {
                id: CompactionId::new(),
                summary: "prior summary".into(),
                boundary: CompactionBoundary {
                    covered_record_count,
                    fingerprint: None,
                },
                wait_duration_ms: 0,
                completed_in_background: false,
                created_at_ms: ts,
            })
        };
        let assert_accepted = |records: &[Record], boundary: usize| {
            let planned = CompactionBoundary {
                covered_record_count: boundary,
                fingerprint: None,
            };
            assert!(
                validate_planned_boundary(records, &planned).is_ok(),
                "expected planned boundary {boundary} to be accepted"
            );
            let max_planned = CompactionBoundary {
                covered_record_count: records.len(),
                fingerprint: None,
            };
            let result = CompactionResult {
                summary: "next summary".into(),
                boundary: planned,
                usage: None,
                wait_duration_ms: 0,
                completed_in_background: false,
            };
            assert!(
                validate_compaction_result(records, records.len(), &max_planned, &result).is_ok(),
                "expected compaction result boundary {boundary} to be accepted"
            );
        };
        let assert_split_rejected = |records: &[Record], boundary: usize| {
            let planned = CompactionBoundary {
                covered_record_count: boundary,
                fingerprint: None,
            };
            let plan_err = validate_planned_boundary(records, &planned).unwrap_err();
            assert_eq!(plan_err.code, ErrorCode::InvalidState);

            let max_planned = CompactionBoundary {
                covered_record_count: records.len(),
                fingerprint: None,
            };
            let result = CompactionResult {
                summary: "next summary".into(),
                boundary: planned,
                usage: None,
                wait_duration_ms: 0,
                completed_in_background: false,
            };
            let res_err = validate_compaction_result(records, records.len(), &max_planned, &result)
                .unwrap_err();
            assert_eq!(res_err.code, ErrorCode::ProtocolError);
        };

        let assistant_idx = 2usize;

        let shape1 = vec![
            header(1),
            user(t1, "two denials", 2),
            tool_calls_assistant(t1, &[&c1, &c2], 3),
            denied_approval(t1, &c1, "denied 1", 4),
            denied_approval(t1, &c2, "denied 2", 5),
            user(t2, "after", 6),
        ];
        assert_accepted(&shape1, assistant_idx);
        assert_split_rejected(&shape1, assistant_idx + 1);
        assert_split_rejected(&shape1, assistant_idx + 2);
        for boundary in (assistant_idx + 3)..=shape1.len() {
            assert_accepted(&shape1, boundary);
        }

        let shape2 = vec![
            header(1),
            user(t1, "two denials", 2),
            tool_calls_assistant(t1, &[&c1, &c2], 3),
            denied_approval(t1, &c1, "denied 1", 4),
            denied_approval(t1, &c2, "denied 2", 5),
            compaction(assistant_idx + 1, 6),
            user(t2, "after", 7),
        ];
        for boundary in (assistant_idx + 2)..=shape2.len() {
            assert_accepted(&shape2, boundary);
        }

        let shape3 = vec![
            header(1),
            user(t1, "two denials", 2),
            tool_calls_assistant(t1, &[&c1, &c2], 3),
            denied_approval(t1, &c1, "denied 1", 4),
            denied_approval(t1, &c2, "denied 2", 5),
            compaction(assistant_idx + 2, 6),
            user(t2, "after", 7),
        ];
        for boundary in (assistant_idx + 3)..=shape3.len() {
            assert_accepted(&shape3, boundary);
        }

        let shape4 = vec![
            header(1),
            user(t1, "single denial", 2),
            tool_calls_assistant(t1, &[&c1], 3),
            denied_approval(t1, &c1, "denied 1", 4),
            compaction(assistant_idx + 1, 5),
            user(t2, "after", 6),
        ];
        for boundary in (assistant_idx + 2)..=shape4.len() {
            assert_accepted(&shape4, boundary);
        }

        for prev_covered in [assistant_idx + 1, assistant_idx + 2] {
            let shape5 = vec![
                header(1),
                user(t1, "executed then denied", 2),
                tool_calls_assistant(t1, &[&c1, &c2], 3),
                executed_tool(t1, &c1, 4),
                denied_approval(t1, &c2, "denied 2", 5),
                compaction(prev_covered, 6),
                user(t2, "after", 7),
            ];
            for boundary in (prev_covered + 1)..=shape5.len() {
                assert_accepted(&shape5, boundary);
            }
        }

        let mut with_post_denial = shape2;
        let post_assistant_idx = with_post_denial.len();
        with_post_denial.push(tool_calls_assistant(t2, &[&c_post], 8));
        with_post_denial.push(denied_approval(t2, &c_post, "post denial", 9));
        with_post_denial.push(user(t3, "final", 10));
        for boundary in (assistant_idx + 2)..=post_assistant_idx {
            assert_accepted(&with_post_denial, boundary);
        }
        assert_split_rejected(&with_post_denial, post_assistant_idx + 1);
        for boundary in (post_assistant_idx + 2)..=with_post_denial.len() {
            assert_accepted(&with_post_denial, boundary);
        }

        let post_at_start = vec![
            header(1),
            user(t1, "pre", 2),
            tool_calls_assistant(t1, &[&c1], 3),
            denied_approval(t1, &c1, "pre denial", 4),
            tool_calls_assistant(t2, &[&c_post], 5),
            denied_approval(t2, &c_post, "post denial at boundary", 6),
            compaction(4, 7),
            user(t3, "final", 8),
        ];
        assert_split_rejected(&post_at_start, 5);
        for boundary in 6..=post_at_start.len() {
            assert_accepted(&post_at_start, boundary);
        }
    }
}
