use serde::{Deserialize, Serialize};

use crate::id::{ModelId, ModelRef, ProviderId};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ApiFormat {
    #[serde(rename = "openai_responses")]
    OpenAiResponses,
    #[serde(rename = "openai_chat_completions")]
    OpenAiChatCompletions,
    #[serde(rename = "anthropic_messages")]
    AnthropicMessages,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelSpec {
    pub provider_id: ProviderId,
    pub model_id: ModelId,
    pub display_name: String,
    pub api_format: ApiFormat,
    pub max_output_tokens: u32,
}

impl ModelSpec {
    pub fn model_ref(&self) -> ModelRef {
        ModelRef::new(self.provider_id.clone(), self.model_id.clone())
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Usage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cached_input_tokens: u64,
    pub cache_write_tokens: u64,
    pub reasoning_tokens: u64,
}

impl Usage {
    pub const fn is_valid(&self) -> bool {
        let Some(cached_total) = self
            .cached_input_tokens
            .checked_add(self.cache_write_tokens)
        else {
            return false;
        };
        self.input_tokens >= cached_total && self.output_tokens >= self.reasoning_tokens
    }

    pub const fn accumulate(&mut self, other: Usage) {
        self.input_tokens = self.input_tokens.saturating_add(other.input_tokens);
        self.output_tokens = self.output_tokens.saturating_add(other.output_tokens);

        let max_cached_input = self.input_tokens.saturating_sub(self.cache_write_tokens);
        let next_cached_input = self
            .cached_input_tokens
            .saturating_add(other.cached_input_tokens);
        self.cached_input_tokens = if next_cached_input > max_cached_input {
            max_cached_input
        } else {
            next_cached_input
        };

        let max_cache_write = self.input_tokens.saturating_sub(self.cached_input_tokens);
        let next_cache_write = self
            .cache_write_tokens
            .saturating_add(other.cache_write_tokens);
        self.cache_write_tokens = if next_cache_write > max_cache_write {
            max_cache_write
        } else {
            next_cache_write
        };

        let next_reasoning = self.reasoning_tokens.saturating_add(other.reasoning_tokens);
        self.reasoning_tokens = if next_reasoning > self.output_tokens {
            self.output_tokens
        } else {
            next_reasoning
        };
    }
}
