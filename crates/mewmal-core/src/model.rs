use std::fmt;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::error::{EngineError, ErrorCode, Result};
use crate::id::{ConnectionId, ModelId};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApiFormat {
    #[default]
    Responses,
    CodexResponses,
    ChatCompletions,
    AnthropicMessages,
    GeminiInteractions,
}

impl ApiFormat {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Responses => "responses",
            Self::CodexResponses => "codex_responses",
            Self::ChatCompletions => "chat_completions",
            Self::AnthropicMessages => "anthropic_messages",
            Self::GeminiInteractions => "gemini_interactions",
        }
    }

    pub const fn resolve(self, automatic: bool, model_override: Option<Self>) -> Self {
        match (automatic, model_override) {
            (true, Some(format)) => format,
            _ => self,
        }
    }
}

impl fmt::Display for ApiFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ImageInputSupport {
    Supported,
    Unsupported,
    #[default]
    Unknown,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReasoningMethod {
    #[default]
    Effort,
    Budget,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReasoningBudget {
    pub min: u64,
    pub max: u64,
}

impl ReasoningBudget {
    pub fn validate(self) -> Result<()> {
        if self.min > self.max {
            return Err(EngineError::new(
                ErrorCode::InvalidConfiguration,
                "reasoning budget min must not exceed max",
            )
            .with_detail("min", self.min)
            .with_detail("max", self.max));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReasoningSpec {
    pub method: ReasoningMethod,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub levels: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_level: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budget: Option<ReasoningBudget>,
}

impl ReasoningSpec {
    pub fn validate(&self) -> Result<()> {
        if let Some(budget) = self.budget {
            budget.validate()?;
        }
        for level in &self.levels {
            if level.trim().is_empty() {
                return Err(EngineError::new(
                    ErrorCode::InvalidConfiguration,
                    "reasoning level must not be blank",
                ));
            }
        }
        if let Some(default_level) = &self.default_level
            && !self.levels.iter().any(|level| level == default_level)
        {
            return Err(EngineError::new(
                ErrorCode::InvalidConfiguration,
                "default reasoning level must be listed in supported levels",
            )
            .with_detail("default_level", default_level.clone()));
        }
        Ok(())
    }

    pub fn supports_level(&self, level: &str) -> bool {
        self.levels.iter().any(|candidate| candidate == level)
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelCapabilities {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_format: Option<ApiFormat>,
    pub context_limit: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_limit: Option<u64>,
    #[serde(default)]
    pub tool_call: bool,
    #[serde(default)]
    pub image_input: ImageInputSupport,
    #[serde(default)]
    pub reasoning: ReasoningSpec,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Usage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    #[serde(default)]
    pub cached_input_tokens: u64,
    #[serde(default)]
    pub cache_write_tokens: u64,
    #[serde(default)]
    pub reasoning_tokens: u64,
}

impl Usage {
    pub fn accumulate(&mut self, other: Self) {
        self.input_tokens = self.input_tokens.saturating_add(other.input_tokens);
        self.output_tokens = self.output_tokens.saturating_add(other.output_tokens);
        self.cached_input_tokens = self
            .cached_input_tokens
            .saturating_add(other.cached_input_tokens);
        self.cache_write_tokens = self
            .cache_write_tokens
            .saturating_add(other.cache_write_tokens);
        self.reasoning_tokens = self.reasoning_tokens.saturating_add(other.reasoning_tokens);
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelRate {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_tokens_up_to: Option<u64>,
    pub input_per_million: f64,
    pub output_per_million: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_read_per_million: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_write_per_million: Option<f64>,
}

impl ModelRate {
    pub fn validate(&self) -> Result<()> {
        let fields = [
            ("input_per_million", self.input_per_million),
            ("output_per_million", self.output_per_million),
        ];
        for (name, value) in fields {
            if !value.is_finite() || value < 0.0 {
                return Err(EngineError::new(
                    ErrorCode::InvalidConfiguration,
                    "pricing rate must be finite and non-negative",
                )
                .with_detail("field", name));
            }
        }
        for (name, opt) in [
            ("cache_read_per_million", self.cache_read_per_million),
            ("cache_write_per_million", self.cache_write_per_million),
        ] {
            if let Some(value) = opt
                && (!value.is_finite() || value < 0.0)
            {
                return Err(EngineError::new(
                    ErrorCode::InvalidConfiguration,
                    "pricing rate must be finite and non-negative",
                )
                .with_detail("field", name));
            }
        }
        Ok(())
    }

    pub fn calculate_usd(&self, usage: &Usage) -> f64 {
        let non_cached_input = usage.input_tokens.saturating_sub(usage.cached_input_tokens) as f64;
        let cached_rate = self
            .cache_read_per_million
            .unwrap_or(self.input_per_million);
        let cache_write_rate = self
            .cache_write_per_million
            .unwrap_or(self.input_per_million);

        let total = non_cached_input * self.input_per_million
            + (usage.cached_input_tokens as f64) * cached_rate
            + (usage.cache_write_tokens as f64) * cache_write_rate
            + (usage.output_tokens as f64) * self.output_per_million;
        total / 1_000_000.0
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ModelCost {
    TokenFixed { rate: ModelRate },
    TokenStep { tiers: Vec<ModelRate> },
    Variable,
    SubscriptionOnly,
}

impl ModelCost {
    pub fn validate(&self) -> Result<()> {
        match self {
            Self::TokenFixed { rate } => {
                if rate.input_tokens_up_to.is_some() {
                    return Err(EngineError::new(
                        ErrorCode::InvalidConfiguration,
                        "token_fixed pricing must not specify input_tokens_up_to",
                    ));
                }
                rate.validate()
            }
            Self::TokenStep { tiers } => {
                if tiers.is_empty() {
                    return Err(EngineError::new(
                        ErrorCode::InvalidConfiguration,
                        "token_step pricing requires at least one tier",
                    ));
                }
                let mut previous_cap: Option<u64> = None;
                for (index, tier) in tiers.iter().enumerate() {
                    tier.validate()?;
                    let is_last = index + 1 == tiers.len();
                    match tier.input_tokens_up_to {
                        Some(0) => {
                            return Err(EngineError::new(
                                ErrorCode::InvalidConfiguration,
                                "token_step tier threshold must be positive",
                            ));
                        }
                        Some(cap) => {
                            if is_last {
                                return Err(EngineError::new(
                                    ErrorCode::InvalidConfiguration,
                                    "final token_step tier must be unbounded",
                                ));
                            }
                            if let Some(prev) = previous_cap
                                && cap <= prev
                            {
                                return Err(EngineError::new(
                                    ErrorCode::InvalidConfiguration,
                                    "token_step tier thresholds must be strictly increasing",
                                ));
                            }
                            previous_cap = Some(cap);
                        }
                        None if !is_last => {
                            return Err(EngineError::new(
                                ErrorCode::InvalidConfiguration,
                                "only the final token_step tier may be unbounded",
                            ));
                        }
                        None => {}
                    }
                }
                Ok(())
            }
            Self::Variable | Self::SubscriptionOnly => Ok(()),
        }
    }

    pub fn rate_for_input_tokens(&self, input_tokens: u64) -> Option<&ModelRate> {
        match self {
            Self::TokenFixed { rate } => Some(rate),
            Self::TokenStep { tiers } => tiers.iter().find(|tier| {
                tier.input_tokens_up_to
                    .is_none_or(|cap| input_tokens <= cap)
            }),
            Self::Variable | Self::SubscriptionOnly => None,
        }
    }

    pub fn calculate_usd(&self, usage: &Usage) -> Option<f64> {
        self.rate_for_input_tokens(usage.input_tokens)
            .map(|rate| rate.calculate_usd(usage))
    }
}

pub type ProviderOptions = Map<String, Value>;

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RequestOptions {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effort: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub service_tier: Option<String>,
    #[serde(default)]
    pub reasoning_summary: bool,
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    pub provider_options: ProviderOptions,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelSelection {
    pub connection_id: ConnectionId,
    pub model_id: ModelId,
    #[serde(default)]
    pub options: RequestOptions,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rate(cap: Option<u64>, input: f64, output: f64) -> ModelRate {
        ModelRate {
            input_tokens_up_to: cap,
            input_per_million: input,
            output_per_million: output,
            cache_read_per_million: None,
            cache_write_per_million: None,
        }
    }

    #[test]
    fn api_format_resolution_respects_automatic_flag() {
        assert_eq!(
            ApiFormat::Responses.resolve(false, Some(ApiFormat::AnthropicMessages)),
            ApiFormat::Responses
        );
        assert_eq!(
            ApiFormat::Responses.resolve(true, Some(ApiFormat::AnthropicMessages)),
            ApiFormat::AnthropicMessages
        );
        assert_eq!(
            ApiFormat::ChatCompletions.resolve(true, None),
            ApiFormat::ChatCompletions
        );
    }

    #[test]
    fn reasoning_spec_rejects_inverted_budget_and_unlisted_default() {
        let invalid_budget = ReasoningSpec {
            method: ReasoningMethod::Budget,
            budget: Some(ReasoningBudget {
                min: 2000,
                max: 1000,
            }),
            ..Default::default()
        };
        assert_eq!(
            invalid_budget.validate().unwrap_err().code,
            ErrorCode::InvalidConfiguration
        );

        let unlisted_default = ReasoningSpec {
            method: ReasoningMethod::Effort,
            levels: vec!["low".into(), "high".into()],
            default_level: Some("medium".into()),
            budget: None,
        };
        assert_eq!(
            unlisted_default.validate().unwrap_err().code,
            ErrorCode::InvalidConfiguration
        );

        let valid = ReasoningSpec {
            method: ReasoningMethod::Effort,
            levels: vec!["low".into(), "high".into()],
            default_level: Some("high".into()),
            budget: None,
        };
        assert!(valid.validate().is_ok());
        assert!(valid.supports_level("high"));
        assert!(!valid.supports_level("medium"));
    }

    #[test]
    fn usage_accumulation_saturates_without_overflow() {
        let mut total = Usage {
            input_tokens: u64::MAX - 5,
            output_tokens: 10,
            ..Default::default()
        };
        total.accumulate(Usage {
            input_tokens: 100,
            output_tokens: 20,
            cached_input_tokens: 4,
            cache_write_tokens: 2,
            reasoning_tokens: 7,
        });
        assert_eq!(total.input_tokens, u64::MAX);
        assert_eq!(total.output_tokens, 30);
        assert_eq!(total.cached_input_tokens, 4);
        assert_eq!(total.cache_write_tokens, 2);
        assert_eq!(total.reasoning_tokens, 7);
    }

    #[test]
    fn token_step_pricing_enforces_strictly_increasing_caps_and_unbounded_final_tier() {
        let invalid_cases = [
            ModelCost::TokenStep { tiers: vec![] },
            ModelCost::TokenStep {
                tiers: vec![rate(Some(100), 1.0, 2.0)],
            },
            ModelCost::TokenStep {
                tiers: vec![rate(None, 1.0, 2.0), rate(None, 2.0, 4.0)],
            },
            ModelCost::TokenStep {
                tiers: vec![
                    rate(Some(200), 1.0, 2.0),
                    rate(Some(200), 2.0, 4.0),
                    rate(None, 3.0, 6.0),
                ],
            },
            ModelCost::TokenStep {
                tiers: vec![rate(Some(0), 1.0, 2.0), rate(None, 2.0, 4.0)],
            },
            ModelCost::TokenFixed {
                rate: rate(Some(100), 1.0, 2.0),
            },
            ModelCost::TokenFixed {
                rate: rate(None, -1.0, 2.0),
            },
            ModelCost::TokenFixed {
                rate: rate(None, f64::NAN, 2.0),
            },
        ];
        for case in invalid_cases {
            assert_eq!(
                case.validate().unwrap_err().code,
                ErrorCode::InvalidConfiguration
            );
        }

        let valid = ModelCost::TokenStep {
            tiers: vec![rate(Some(100_000), 1.0, 4.0), rate(None, 2.0, 8.0)],
        };
        assert!(valid.validate().is_ok());

        let low_usage = Usage {
            input_tokens: 100_000,
            output_tokens: 500_000,
            ..Default::default()
        };
        let high_usage = Usage {
            input_tokens: 100_001,
            output_tokens: 500_000,
            ..Default::default()
        };
        assert!((valid.calculate_usd(&low_usage).unwrap() - 2.1).abs() < 1e-9);
        assert!((valid.calculate_usd(&high_usage).unwrap() - 4.200002).abs() < 1e-9);
    }

    #[test]
    fn variable_and_subscription_costs_do_not_fabricate_zero_usd() {
        let usage = Usage {
            input_tokens: 1_000,
            output_tokens: 1_000,
            ..Default::default()
        };
        assert_eq!(ModelCost::Variable.calculate_usd(&usage), None);
        assert_eq!(ModelCost::SubscriptionOnly.calculate_usd(&usage), None);
    }

    #[test]
    fn cached_input_tokens_are_not_double_charged_at_full_input_rate() {
        let cost = ModelCost::TokenFixed {
            rate: ModelRate {
                input_tokens_up_to: None,
                input_per_million: 10.0,
                output_per_million: 20.0,
                cache_read_per_million: Some(1.0),
                cache_write_per_million: None,
            },
        };
        let usage = Usage {
            input_tokens: 1_000_000,
            cached_input_tokens: 800_000,
            output_tokens: 0,
            cache_write_tokens: 0,
            reasoning_tokens: 0,
        };
        let expected = (200_000.0 * 10.0 + 800_000.0 * 1.0) / 1_000_000.0;
        assert!((cost.calculate_usd(&usage).unwrap() - expected).abs() < 1e-9);
    }
}
