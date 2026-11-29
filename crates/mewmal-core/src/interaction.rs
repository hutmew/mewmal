use std::collections::HashSet;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{EngineError, ErrorCode, Result};
use crate::id::InteractionId;
use crate::record::ToolCall;

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ToolApprovalPreview {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub command: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub workdir: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diff: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metadata: Option<Value>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "decision", rename_all = "snake_case")]
pub enum ToolApprovalDecision {
    Approve,
    Deny {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reason: Option<String>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AskUserOption {
    pub id: String,
    pub label: String,
    #[serde(default)]
    pub description: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AskUserQuestion {
    pub id: String,
    pub question: String,
    #[serde(default)]
    pub options: Vec<AskUserOption>,
    #[serde(default)]
    pub multi_select: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AskUserPrompt {
    pub questions: Vec<AskUserQuestion>,
}

impl AskUserPrompt {
    pub fn validate(&self) -> Result<()> {
        if self.questions.is_empty() {
            return Err(EngineError::new(
                ErrorCode::InvalidInput,
                "ask_user prompt requires at least one question",
            ));
        }

        let mut seen_questions = HashSet::new();
        for question in &self.questions {
            if question.id.trim().is_empty() {
                return Err(EngineError::new(
                    ErrorCode::InvalidInput,
                    "question id must not be blank",
                ));
            }
            if !seen_questions.insert(question.id.as_str()) {
                return Err(EngineError::new(
                    ErrorCode::InvalidInput,
                    "question ids must be unique within a prompt",
                )
                .with_detail("question_id", question.id.clone()));
            }
            if question.question.trim().is_empty() {
                return Err(EngineError::new(
                    ErrorCode::InvalidInput,
                    "question text must not be blank",
                )
                .with_detail("question_id", question.id.clone()));
            }
            if question.options.is_empty() && question.multi_select {
                return Err(EngineError::new(
                    ErrorCode::InvalidInput,
                    "free-text question must not set multi_select to true",
                )
                .with_detail("question_id", question.id.clone()));
            }

            let mut seen_options = HashSet::new();
            for option in &question.options {
                if option.id.trim().is_empty() {
                    return Err(EngineError::new(
                        ErrorCode::InvalidInput,
                        "option id must not be blank",
                    )
                    .with_detail("question_id", question.id.clone()));
                }
                if !seen_options.insert(option.id.as_str()) {
                    return Err(EngineError::new(
                        ErrorCode::InvalidInput,
                        "option ids must be unique within a question",
                    )
                    .with_detail("question_id", question.id.clone())
                    .with_detail("option_id", option.id.clone()));
                }
                if option.label.trim().is_empty() {
                    return Err(EngineError::new(
                        ErrorCode::InvalidInput,
                        "option label must not be blank",
                    )
                    .with_detail("question_id", question.id.clone())
                    .with_detail("option_id", option.id.clone()));
                }
            }
        }
        Ok(())
    }

    pub fn validate_answers(&self, answers: &[AskUserAnswer]) -> Result<()> {
        self.validate()?;

        let mut answered_ids = HashSet::new();
        for answer in answers {
            if !answered_ids.insert(answer.question_id.as_str()) {
                return Err(EngineError::new(
                    ErrorCode::InvalidInput,
                    "duplicate answer for question",
                )
                .with_detail("question_id", answer.question_id.clone()));
            }

            let question = self
                .questions
                .iter()
                .find(|question| question.id == answer.question_id)
                .ok_or_else(|| {
                    EngineError::new(
                        ErrorCode::InvalidInput,
                        "answer references unknown question",
                    )
                    .with_detail("question_id", answer.question_id.clone())
                })?;

            let mut seen_option_ids = HashSet::new();
            for option_id in &answer.option_ids {
                if !seen_option_ids.insert(option_id.as_str()) {
                    return Err(EngineError::new(
                        ErrorCode::InvalidInput,
                        "duplicate option_id in answer",
                    )
                    .with_detail("question_id", question.id.clone())
                    .with_detail("option_id", option_id.clone()));
                }
                if !question.options.iter().any(|opt| opt.id == *option_id) {
                    return Err(EngineError::new(
                        ErrorCode::InvalidInput,
                        "answer references unknown option_id",
                    )
                    .with_detail("question_id", question.id.clone())
                    .with_detail("option_id", option_id.clone()));
                }
            }

            if question.options.is_empty() {
                if !answer.option_ids.is_empty() || answer.text.is_none() {
                    return Err(EngineError::new(
                        ErrorCode::InvalidInput,
                        "free-text question requires text answer without option_ids",
                    )
                    .with_detail("question_id", question.id.clone()));
                }
            } else if question.multi_select {
                let has_non_blank_text = answer
                    .text
                    .as_deref()
                    .is_some_and(|text| !text.trim().is_empty());
                if answer.text.is_some() && !has_non_blank_text {
                    return Err(EngineError::new(
                        ErrorCode::InvalidInput,
                        "free-text supplement on choice question must not be blank",
                    )
                    .with_detail("question_id", question.id.clone()));
                }
                if answer.option_ids.is_empty() && !has_non_blank_text {
                    return Err(EngineError::new(
                        ErrorCode::InvalidInput,
                        "multi-select question requires at least one option or text",
                    )
                    .with_detail("question_id", question.id.clone()));
                }
            } else {
                let has_non_blank_text = answer
                    .text
                    .as_deref()
                    .is_some_and(|text| !text.trim().is_empty());
                if answer.text.is_some() && !has_non_blank_text {
                    return Err(EngineError::new(
                        ErrorCode::InvalidInput,
                        "free-text answer on choice question must not be blank",
                    )
                    .with_detail("question_id", question.id.clone()));
                }
                let selected_count = answer.option_ids.len() + usize::from(has_non_blank_text);
                if selected_count != 1 {
                    return Err(EngineError::new(
                        ErrorCode::InvalidInput,
                        "single-select question requires exactly one option or free-text answer",
                    )
                    .with_detail("question_id", question.id.clone()));
                }
            }
        }

        for question in &self.questions {
            if !answered_ids.contains(question.id.as_str()) {
                return Err(EngineError::new(
                    ErrorCode::InvalidInput,
                    "missing answer for question",
                )
                .with_detail("question_id", question.id.clone()));
            }
        }

        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AskUserAnswer {
    pub question_id: String,
    #[serde(default)]
    pub option_ids: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum AskUserOutcome {
    Answered { answers: Vec<AskUserAnswer> },
    TimedOut,
    Cancelled,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum InteractionKind {
    ToolApproval {
        call: ToolCall,
        preview: ToolApprovalPreview,
    },
    AskUser(AskUserPrompt),
    Custom {
        name: String,
        payload: Value,
    },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct InteractionRequest {
    pub id: InteractionId,
    pub kind: InteractionKind,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum InteractionResponse {
    ToolApproval(ToolApprovalDecision),
    AskUser(AskUserOutcome),
    Custom { payload: Value },
}

impl InteractionResponse {
    pub fn validate_for(&self, request: &InteractionRequest) -> Result<()> {
        match (&request.kind, self) {
            (InteractionKind::ToolApproval { .. }, Self::ToolApproval(_)) => Ok(()),
            (InteractionKind::AskUser(prompt), Self::AskUser(outcome)) => match outcome {
                AskUserOutcome::Answered { answers } => prompt.validate_answers(answers),
                AskUserOutcome::TimedOut | AskUserOutcome::Cancelled => Ok(()),
            },
            (InteractionKind::Custom { .. }, Self::Custom { .. }) => Ok(()),
            _ => Err(EngineError::new(
                ErrorCode::InvalidInput,
                "interaction response kind does not match request",
            )
            .with_detail("interaction_id", request.id.to_string())),
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::id::CallId;

    fn option(id: &str, label: &str) -> AskUserOption {
        AskUserOption {
            id: id.into(),
            label: label.into(),
            description: String::new(),
        }
    }

    #[test]
    fn ask_user_prompt_enforces_uniqueness_and_free_text_rules() {
        let empty = AskUserPrompt { questions: vec![] };
        assert_eq!(empty.validate().unwrap_err().code, ErrorCode::InvalidInput);

        let duplicate_question = AskUserPrompt {
            questions: vec![
                AskUserQuestion {
                    id: "q1".into(),
                    question: "First?".into(),
                    options: vec![],
                    multi_select: false,
                },
                AskUserQuestion {
                    id: "q1".into(),
                    question: "Second?".into(),
                    options: vec![],
                    multi_select: false,
                },
            ],
        };
        assert_eq!(
            duplicate_question.validate().unwrap_err().code,
            ErrorCode::InvalidInput
        );

        let free_text_multi = AskUserPrompt {
            questions: vec![AskUserQuestion {
                id: "q1".into(),
                question: "Notes?".into(),
                options: vec![],
                multi_select: true,
            }],
        };
        assert_eq!(
            free_text_multi.validate().unwrap_err().code,
            ErrorCode::InvalidInput
        );

        let duplicate_option = AskUserPrompt {
            questions: vec![AskUserQuestion {
                id: "q1".into(),
                question: "Choose".into(),
                options: vec![option("a", "A"), option("a", "A2")],
                multi_select: false,
            }],
        };
        assert_eq!(
            duplicate_option.validate().unwrap_err().code,
            ErrorCode::InvalidInput
        );
    }

    #[test]
    fn ask_user_answer_validation_handles_single_multi_and_free_text() {
        let prompt = AskUserPrompt {
            questions: vec![
                AskUserQuestion {
                    id: "single".into(),
                    question: "Pick one".into(),
                    options: vec![option("a", "A"), option("b", "B")],
                    multi_select: false,
                },
                AskUserQuestion {
                    id: "multi".into(),
                    question: "Pick any".into(),
                    options: vec![option("x", "X"), option("y", "Y")],
                    multi_select: true,
                },
                AskUserQuestion {
                    id: "free".into(),
                    question: "Optional note".into(),
                    options: vec![],
                    multi_select: false,
                },
            ],
        };

        let valid = vec![
            AskUserAnswer {
                question_id: "single".into(),
                option_ids: vec!["a".into()],
                text: None,
            },
            AskUserAnswer {
                question_id: "multi".into(),
                option_ids: vec!["x".into()],
                text: Some("extra detail".into()),
            },
            AskUserAnswer {
                question_id: "free".into(),
                option_ids: vec![],
                text: Some(String::new()),
            },
        ];
        assert!(prompt.validate_answers(&valid).is_ok());

        let mut single_both = valid.clone();
        single_both[0].text = Some("conflict".into());
        assert_eq!(
            prompt.validate_answers(&single_both).unwrap_err().code,
            ErrorCode::InvalidInput
        );

        let mut blank_choice_text = valid.clone();
        blank_choice_text[0].option_ids.clear();
        blank_choice_text[0].text = Some("   ".into());
        assert_eq!(
            prompt
                .validate_answers(&blank_choice_text)
                .unwrap_err()
                .code,
            ErrorCode::InvalidInput
        );

        let mut unknown_option = valid.clone();
        unknown_option[1].option_ids = vec!["nonexistent".into()];
        assert_eq!(
            prompt.validate_answers(&unknown_option).unwrap_err().code,
            ErrorCode::InvalidInput
        );

        let missing = &valid[..2];
        assert_eq!(
            prompt.validate_answers(missing).unwrap_err().code,
            ErrorCode::InvalidInput
        );
    }

    #[test]
    fn mismatched_interaction_response_kind_is_rejected() {
        let request = InteractionRequest {
            id: InteractionId::new(),
            kind: InteractionKind::ToolApproval {
                call: ToolCall {
                    id: CallId::parse("call-1").unwrap(),
                    name: "Bash".into(),
                    arguments: json!({"command": "echo hi"}),
                    provider_state: None,
                },
                preview: ToolApprovalPreview::default(),
            },
        };

        let wrong = InteractionResponse::AskUser(AskUserOutcome::Cancelled);
        assert_eq!(
            wrong.validate_for(&request).unwrap_err().code,
            ErrorCode::InvalidInput
        );

        let right = InteractionResponse::ToolApproval(ToolApprovalDecision::Approve);
        assert!(right.validate_for(&request).is_ok());
    }

    #[test]
    fn all_interaction_variants_round_trip_through_json() {
        let requests = [
            InteractionRequest {
                id: InteractionId::new(),
                kind: InteractionKind::ToolApproval {
                    call: ToolCall {
                        id: CallId::parse("call-1").unwrap(),
                        name: "Edit".into(),
                        arguments: json!({"path": "a.txt"}),
                        provider_state: None,
                    },
                    preview: ToolApprovalPreview {
                        summary: Some("edit file".into()),
                        ..Default::default()
                    },
                },
            },
            InteractionRequest {
                id: InteractionId::new(),
                kind: InteractionKind::AskUser(AskUserPrompt {
                    questions: vec![AskUserQuestion {
                        id: "q1".into(),
                        question: "Continue?".into(),
                        options: vec![option("yes", "Yes")],
                        multi_select: false,
                    }],
                }),
            },
            InteractionRequest {
                id: InteractionId::new(),
                kind: InteractionKind::Custom {
                    name: "ext.confirm".into(),
                    payload: json!({"step": 1}),
                },
            },
        ];

        for request in requests {
            let encoded = serde_json::to_string(&request).unwrap();
            let decoded: InteractionRequest = serde_json::from_str(&encoded).unwrap();
            assert_eq!(decoded, request);
        }

        let responses = [
            InteractionResponse::ToolApproval(ToolApprovalDecision::Deny {
                reason: Some("rejected".into()),
            }),
            InteractionResponse::AskUser(AskUserOutcome::TimedOut),
            InteractionResponse::Custom {
                payload: json!({"ok": true}),
            },
        ];

        for response in responses {
            let encoded = serde_json::to_string(&response).unwrap();
            let decoded: InteractionResponse = serde_json::from_str(&encoded).unwrap();
            assert_eq!(decoded, response);
        }
    }
}
