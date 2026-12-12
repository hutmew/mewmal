# Mewmal system design

Mewmal is a vendor-neutral, headless AI agent engine written in Rust. This document is the authoritative specification for its architecture, domain types, provider contracts, and protocol boundaries.

Milestone 1 delivers a minimal streaming chat engine that runs end to end across three LLM wire formats. Every external protocol wraps the Rust in-process API without duplicating session or domain logic.

## Core design principles

Five principles govern every crate in the workspace:

- **Single Rust in-process API as source of truth.** The `mewmal-engine` crate defines the domain model, session state machine, and runtime operations. External transports convert wire messages to and from this Rust API and hold no independent business logic.
- **Independence from UI, localization, and transport.** The core engine depends on no terminal UI, translation catalog, or network transport. It returns typed error codes and structured payloads so clients control formatting and display language.
- **Injectable external boundaries.** The engine interacts with external systems through narrow outbound traits and explicit configuration. Callers can inject production adapters or deterministic in-memory test doubles without host or network dependencies.
- **Vendor-neutral core.** Provider plan names, speed tiers, routing headers, and wire schemas stay inside provider adapters. Core engine types represent only portable concepts or tagged opaque state.
- **Explicit structured errors without silent fallbacks.** Invalid configuration, missing credentials, malformed requests, and upstream failures return typed `EngineError` values. Neither the engine nor the server binary switches silently to alternate defaults or fallback paths.

## Workspace architecture

The Milestone 1 workspace splits core logic, provider network access, protocol framing, and executables into five packages:

```text
apps/mewmal-tui          Verification terminal UI (JSON-RPC 2.0 client only)
       |  NDJSON over stdio
       v
apps/mewmal              Official server binary (env config and protocol server)
       |
   +---+--------------------+
   v                        v
crates/mewmal-protocol   crates/mewmal-llm
(feature-gated wrappers: (HTTP and SSE adapters, 3 wire formats,
 jsonrpc, future grpc,    secret redaction, handwritten models)
 http, acp)                 |
   |                        |
   +-----------+------------+
               v
   crates/mewmal-engine  In-process Rust API (source of truth)
```

Each package has one bounded responsibility:

- `crates/mewmal-engine` is a pure Rust library that contains domain types, the session state machine, bounded multi-subscriber event fan-out, the `Engine` and `SessionHandle` APIs, and the `LlmProvider` outbound trait. It has no HTTP client, CLI parser, UI framework, or transport dependency.
- `crates/mewmal-llm` implements `LlmProvider` over HTTP and Server-Sent Events (SSE) for OpenAI Responses, OpenAI Chat Completions, and Anthropic Messages. It also owns URL validation, secret redaction, retry classification, and the handwritten Milestone 1 model list.
- `crates/mewmal-protocol` wraps `mewmal-engine` in thin external protocol adapters gated by Cargo features. Milestone 1 ships the `jsonrpc` feature. Planned features in the same crate cover `grpc`, `http`, and `acp` so error mapping and connection-scoped subscription cleanup stay shared while heavy dependencies compile only when enabled.
- `apps/mewmal` is the composition root for the official `mewmal` server binary. It loads environment variables, builds `HttpLlmProvider` and `Engine`, and serves JSON-RPC 2.0 over stdio.
- `apps/mewmal-tui` is a verification terminal UI client. It spawns or connects to `apps/mewmal` and communicates exclusively over JSON-RPC 2.0.

### Direct Rust embedding

Rust applications can depend directly on `crates/mewmal-engine` to run sessions in-process without pulling in CLI parsing, protocol servers, or terminal dependencies. An embedded caller supplies either `HttpLlmProvider` from `crates/mewmal-llm` or a custom implementation of `LlmProvider`.

## Core domain model (`mewmal-engine`)

All public domain types in `mewmal-engine` use `serde` serialization with explicit tagged representations so protocol wrappers forward them without redefinition.

### Identifiers and model selection

Branded wrapper types prevent mixing identifiers across boundaries:

- `SessionId(Uuid)` uses UUID v7 so identifiers sort by creation time.
- `TurnId(Uuid)` uses UUID v7 to identify a single user-to-assistant turn within a session.
- `ProviderId(String)` stores a non-empty, whitespace-trimmed provider identifier. Constructors and deserializers reject empty or whitespace-only values with `ErrorCode::InvalidInput`.
- `ModelId(String)` stores a non-empty, whitespace-trimmed model identifier. Constructors and deserializers reject empty or whitespace-only values with `ErrorCode::InvalidInput`.
- `ModelRef { provider_id: ProviderId, model_id: ModelId }` is the composite key that selects a configured model. Using a composite key allows one model identifier to exist under multiple providers or wire formats without collision.

`ApiFormat` enumerates the three wire formats supported in Milestone 1, serialized as lowercase snake_case strings:

- `ApiFormat::OpenAiResponses` serializes as `"openai_responses"`.
- `ApiFormat::OpenAiChatCompletions` serializes as `"openai_chat_completions"`.
- `ApiFormat::AnthropicMessages` serializes as `"anthropic_messages"`.

`ModelSpec` describes a registered model available to sessions:

| Field | Type | Constraints |
| --- | --- | --- |
| `provider_id` | `ProviderId` | Must match a configured provider on `Engine` |
| `model_id` | `ModelId` | Combined with `provider_id`, must be unique across registered models |
| `display_name` | `String` | Human-readable model label |
| `api_format` | `ApiFormat` | Wire format used when calling this model |
| `max_output_tokens` | `u32` | Must be greater than zero |

### Token usage normalization

`Usage` uses one normalized accounting convention across all providers so clients and session totals never double-count cached or reasoning tokens:

| Field | Type | Meaning |
| --- | --- | --- |
| `input_tokens` | `u64` | Total input tokens processed, inclusive of `cached_input_tokens` and `cache_write_tokens` |
| `output_tokens` | `u64` | Total output tokens generated, inclusive of `reasoning_tokens` |
| `cached_input_tokens` | `u64` | Subset of `input_tokens` served from prompt cache |
| `cache_write_tokens` | `u64` | Subset of `input_tokens` written to prompt cache |
| `reasoning_tokens` | `u64` | Subset of `output_tokens` spent on reasoning |

Every provider adapter enforces two invariants:

- `input_tokens >= cached_input_tokens + cache_write_tokens`
- `output_tokens >= reasoning_tokens`

Session snapshots maintain cumulative `Usage` by summing each field across all turns that reported usage.

### Conversation model

Each session owns its in-memory conversation history as an ordered `Vec<Message>`, where `Message` is either `Message::User(UserMessage)` or `Message::Assistant(AssistantMessage)`.

`UserMessage` has two fields:

- `parts: Vec<ContentPart>` holds user content. Milestone 1 defines `ContentPart::Text { text: String }`, and a submitted user message must contain at least one non-empty text part.
- `created_at_ms: i64` stores the creation timestamp in Unix epoch milliseconds.

`AssistantMessage` has seven fields:

- `turn_id: TurnId` identifies the turn that produced the message.
- `model: ModelRef` identifies the model that generated the response.
- `api_format: ApiFormat` identifies the wire format that produced the response.
- `parts: Vec<AssistantPart>` preserves ordered output segments.
- `status: TurnStatus` records the final outcome (`Completed`, `Incomplete`, `Cancelled`, or `Failed`). `Incomplete` indicates output stopped early at a model limit such as `max_output_tokens`.
- `usage: Option<Usage>` stores normalized token counts when the provider reports them.
- `created_at_ms: i64` stores the finalization timestamp in Unix epoch milliseconds.

`AssistantPart` preserves both portable text and provider-scoped reasoning payloads:

- `AssistantPart::Text { text: String }` holds visible assistant text.
- `AssistantPart::Reasoning { text: String, provider_state: Option<ProviderState> }` holds model reasoning text and optional opaque replay metadata.
- `AssistantPart::Opaque { provider_state: ProviderState }` holds non-displayable provider state required for multi-turn continuity, such as encrypted reasoning items.

`ProviderState` contains `{ api_format: ApiFormat, data: serde_json::Value }`. When `mewmal-engine` builds a `CompletionRequest` for a new turn, it enforces strict replay scoping:

1. If a historical `AssistantMessage` has the same `model` (`ModelRef`) and `api_format` as the current turn's target `(model, api_format)`, each `ProviderState` on `AssistantPart::Reasoning` and each `AssistantPart::Opaque` item passes through intact only when its own `ProviderState.api_format` matches the target `api_format`. Parts with a mismatched `ProviderState.api_format` are stripped or dropped per rule 2.
2. When the session switched to a different `model` or `api_format`, or when a part carries a mismatched `ProviderState.api_format`, the engine strips `ProviderState` from `AssistantPart::Reasoning`, drops `AssistantPart::Reasoning` parts whose text is empty after stripping, and drops `AssistantPart::Opaque` items. If no parts remain in a projected `AssistantMessage`, that message is omitted from the outbound request while stored session history remains intact.

This rule prevents an encrypted reasoning token or signature produced by one model or API format from leaking into another endpoint that would reject it.

### Structured error contract

All fallible operations return `EngineError`:

- `code: ErrorCode` is a closed enum serialized as lowercase snake_case.
- `retryable: bool` tells callers whether repeating the same request may succeed.
- `message: String` is a concise diagnostic message in English for logs and developers. It is never localized UI copy.
- `details: BTreeMap<String, serde_json::Value>` holds machine-readable context such as invalid field names, HTTP status codes, or replay sequence bounds.

`ErrorCode` defines eleven variants:

| Variant | Serialized value | Meaning |
| --- | --- | --- |
| `InvalidInput` | `"invalid_input"` | Caller supplied empty, malformed, or unknown input such as blank message text or an unregistered `ModelRef` |
| `InvalidConfiguration` | `"invalid_configuration"` | Engine or provider setup is invalid, such as an empty model list, duplicate `ModelRef`, missing provider, invalid URL, or missing API key |
| `NotFound` | `"not_found"` | Target resource does not exist, such as an unknown `SessionId` or `subscription_id` |
| `Conflict` | `"conflict"` | Operation conflicts with active execution, such as `send_message` or `set_model` while a turn is running |
| `InvalidState` | `"invalid_state"` | Operation is invalid in the current lifecycle or cursor state, such as mutating a `Closed` session or subscribing with an evicted or future `after_seq` |
| `Authentication` | `"authentication"` | Upstream provider rejected credentials (`401` or `403`) |
| `RateLimited` | `"rate_limited"` | Upstream provider throttled the request (`429`) |
| `Upstream` | `"upstream"` | Upstream provider returned a server error, network failure, or other non-authentication HTTP error |
| `Protocol` | `"protocol"` | Wire response violated SSE or JSON framing rules, including oversized frames |
| `Cancelled` | `"cancelled"` | Active turn or operation stopped due to cancellation |
| `Internal` | `"internal"` | Unexpected internal invariant failure inside the engine |

### Session state machine and event stream

Each session's lifecycle is governed by a single internal enum, `SessionLifecycle`:

- `SessionLifecycle::Idle` accepts `send_message`, `set_model`, `snapshot`, `subscribe`, and `close`.
- `SessionLifecycle::Running { turn_id: TurnId, cancel: CancellationToken }` accepts `cancel_turn`, `snapshot`, `subscribe`, and `close`. It rejects `send_message` and `set_model` with `ErrorCode::Conflict`.
- `SessionLifecycle::Closed` is terminal. It rejects all mutations and new subscriptions with `ErrorCode::InvalidState`.

Public snapshots expose a serializable `SessionState` mirror (`Idle`, `Running { turn_id }`, `Closed`) without exposing the internal `CancellationToken`.

Every state change and stream chunk within a session produces an `EventEnvelope`:

- `seq: u64` is a strictly increasing per-session sequence number starting at `1`. A fresh session snapshot starts at `seq = 0`.
- `timestamp_ms: i64` records event emission time in Unix epoch milliseconds.
- `session_id: SessionId` identifies the owning session.
- `event: SessionEvent` carries the typed payload.

`SessionEvent` defines eight variants:

- `TurnStarted { turn_id: TurnId, model: ModelRef, user_message: UserMessage }`
- `TextDelta { turn_id: TurnId, delta: String }`
- `ReasoningDelta { turn_id: TurnId, delta: String }`
- `TurnCompleted { turn_id: TurnId, message: AssistantMessage }` (with `message.status` set to `TurnStatus::Completed` or `TurnStatus::Incomplete`)
- `TurnCancelled { turn_id: TurnId, partial_message: Option<AssistantMessage> }`
- `TurnFailed { turn_id: TurnId, error: EngineError, partial_message: Option<AssistantMessage> }`
- `ModelChanged { previous_model: ModelRef, current_model: ModelRef }`
- `SessionClosed`

`send_message` maintains an atomic startup invariant under the session lock:

1. Validate that the submitted `parts` contain valid non-empty content and that `SessionLifecycle` is `Idle`.
2. Allocate a new `TurnId` and `CancellationToken`, and transition `SessionLifecycle` from `Idle` to `Running { turn_id, cancel }`.
3. Append the `UserMessage` to session history.
4. Assign the next `seq` and publish `SessionEvent::TurnStarted` to the replay buffer and all active subscribers.
5. Release the lock and spawn the asynchronous generation task.

Because steps 1 through 4 complete before the generation task starts, no delta or terminal event can precede `TurnStarted`, and no concurrent caller can observe a missing user message.

Before calling `LlmProvider::complete`, the generation task checks the turn's cancellation token. If the token is already cancelled, the task skips the provider call and reports cancellation. Once the call starts, the provider handles cancellation through the same token.

When the generation task finishes, it reacquires the session lock. If the session is still `Running` for the same `turn_id`, the session clears the active turn accumulator, appends the finalized `AssistantMessage` (or a non-empty partial message on cancel or failure), and adds any reported `Usage` to the cumulative total. For a provider `CompletionOutput`, `CompletionStatus::Completed` records `TurnStatus::Completed` and `CompletionStatus::Incomplete` records `TurnStatus::Incomplete`. The session then transitions `SessionLifecycle` back to `Idle` and emits `TurnCompleted`, `TurnCancelled`, or `TurnFailed`. If `close_session` already transitioned the session to `Closed`, the task exits without mutating the closed session.

#### Bounded replay and multi-subscriber fan-out

Each session stores recent `EventEnvelope` items in a bounded ring buffer (configurable capacity, default 1,024 events) and delivers live events through independent per-subscriber bounded channels. Multiple in-process callers and external connections can subscribe to one session at the same time.

The engine enqueues events in sequence order under the session lock. It releases both the session and registry locks before it wakes subscribers or signals cancellation. This lets a caller's synchronous waker read the session or registry without deadlocking.

While a turn is `Running`, every `TextDelta` and `ReasoningDelta` appends to an in-memory `ActiveTurnSnapshot { turn_id, model, text, reasoning }` under the same session lock that increments `seq` and publishes the event. `SessionSnapshot` includes `active_turn: Option<ActiveTurnSnapshot>`, which is `Some` while `Running` and `None` when `Idle` or `Closed`. Calling `snapshot()` therefore captures the exact partial output emitted through `snapshot.seq`, so resuming with `subscribe(Some(snapshot.seq))` restores in-flight assistant output without gaps or duplicate deltas.

`subscribe(after_seq: Option<u64>)` obeys five cursor rules under the session lock:

1. If the session is `Closed`, return `ErrorCode::InvalidState`.
2. If `after_seq` is `None`, attach the subscriber at the current head and deliver only future events (`seq > current_seq`).
3. If `after_seq` is `Some(cursor)` and `cursor > current_seq`, return `ErrorCode::InvalidState`.
4. If `after_seq` is `Some(cursor)` and `cursor + 1 < oldest_available_seq`, return `ErrorCode::InvalidState`. Include `requested_after_seq`, `oldest_available_seq`, and `current_seq` in `details`. The caller recovers by calling `snapshot()` (which includes `active_turn` when a turn is running) and then calling `subscribe(Some(snapshot.seq))`.
5. Otherwise, enqueue all buffered envelopes with `seq > cursor` in strict `seq` order and switch to live delivery with no gaps or duplicates.

If a slow subscriber fills its bounded channel, the engine terminates that subscriber's stream with an explicit `SubscriptionClosedReason::Lagged` signal without blocking the session or healthy subscribers. In-process subscribers observe that lagged termination directly, and external protocol wrappers forward it to the client (such as `session.subscription_closed` in JSON-RPC 2.0) so the consumer can recover by calling `snapshot()` and resubscribing.

### Outbound port trait (`LlmProvider`)

Milestone 1 defines `LlmProvider` as the single outbound trait in `mewmal-engine`:

```text
LlmProvider::complete(request: CompletionRequest, sink: &dyn CompletionSink, cancel: CancellationToken)
  returns Result<CompletionOutput, EngineError>
```

`CompletionRequest` carries all routing and payload fields required by provider adapters:

| Field | Type | Description |
| --- | --- | --- |
| `provider_id` | `ProviderId` | Target configured provider identifier |
| `api_format` | `ApiFormat` | Wire format selected for this turn |
| `model_id` | `ModelId` | Target model identifier |
| `max_output_tokens` | `u32` | Maximum output tokens allowed for the turn |
| `system_prompt` | `Option<String>` | Session system prompt when configured |
| `messages` | `Vec<Message>` | Conversation history with incompatible `ProviderState` already stripped |

`CompletionSink` accepts incremental output via `emit_text_delta(String)` and `emit_reasoning_delta(String)`. Each call appends to the session's active turn accumulator and publishes the matching `TextDelta` or `ReasoningDelta` event immediately. `CompletionOutput` returns `status: CompletionStatus` (`Completed` or `Incomplete`), the finalized `parts: Vec<AssistantPart>` (including preserved `ProviderState`), and `usage: Option<Usage>`. Keeping `CompletionStatus` to two variants ensures cancelled and failed turns always travel through `Err(EngineError)` rather than `Ok(CompletionOutput)`. When `cancel` is triggered, the adapter aborts any active HTTP request or stream read and returns `ErrorCode::Cancelled`.

### Engine and session handle API

`Engine::builder()` validates configuration at build time and returns `ErrorCode::InvalidConfiguration` if any invariant fails:

- At least one `LlmProvider` must be registered.
- No two registered providers may share the same `ProviderId`.
- The registered `ModelSpec` list must not be empty.
- No two `ModelSpec` entries may share the same `ModelRef`.
- Every `ModelSpec.provider_id` must match a registered `ProviderId`.
- Every `ModelSpec.max_output_tokens` must be greater than zero.

`Engine` exposes five core operations:

- `list_models(&self)` returns registered `ModelSpec` entries in registration order.
- `create_session(&self, params)` validates `params.model` against registered models, creates an `Idle` session at `seq = 0` with optional `system_prompt`, and returns `(SessionHandle, SessionSnapshot)`.
- `list_sessions(&self)` returns `SessionSummary` entries (`session_id`, `model`, `state`, `seq`, `created_at_ms`) for all active sessions.
- `session(&self, session_id)` returns the `SessionHandle` for an active session or `ErrorCode::NotFound`.
- `close_session(&self, session_id)` sets the session to `Closed`, enqueues `SessionEvent::SessionClosed`, closes active subscriber streams, and removes the session from the active map. After releasing the locks, it signals cancellation to any active turn, wakes subscribers, and waits for the turn task to finish. No provider request remains active when the call returns.

The engine's active map and each `SessionHandle` own the session. A subscription or a generation task alone cannot keep it alive. Dropping the last owner closes the session and signals cancellation without waiting for provider cleanup. Call `close_session` explicitly to wait for cleanup.

`SessionHandle` exposes six operations on a single session:

- `id(&self)` returns the `SessionId`.
- `snapshot(&self)` returns a `SessionSnapshot` with `session_id`, `model`, `system_prompt`, `state`, `seq`, `messages`, `active_turn`, and cumulative `usage`.
- `subscribe(&self, after_seq)` attaches a new subscriber stream according to the cursor rules above.
- `send_message(&self, parts)` starts a turn atomically and returns `TurnId`.
- `cancel_turn(&self)` cancels the active turn and returns `Ok(true)` when `Running`. It returns `Ok(false)` when `Idle` and `ErrorCode::InvalidState` when `Closed`.
- `set_model(&self, model)` validates that `model` is registered and the session is `Idle`. It then updates the session's active `ModelRef` and emits `SessionEvent::ModelChanged`.

## LLM adapter layer (`mewmal-llm`)

The `mewmal-llm` crate implements `LlmProvider` through `HttpLlmProvider` using `reqwest` and a custom SSE decoder. One `HttpLlmProvider` instance binds to one `ProviderConfig` and shares a pooled `reqwest::Client`, allowing callers to register multiple `HttpLlmProvider` instances or mix them with custom `LlmProvider` implementations inside one `Engine`.

### Provider configuration and secret handling

`ProviderConfig` configures one upstream provider endpoint:

- `provider_id: ProviderId` identifies the provider in `CompletionRequest`.
- `base_url` must parse as a valid URL with scheme `http` or `https`, must contain a non-empty host, and must contain no embedded credentials (`username` or `password`). Any violation returns `ErrorCode::InvalidConfiguration`.
- `api_key: SecretString` must be non-empty after trimming.
- Optional settings configure request timeouts, retry limits, and the SSE frame byte cap (default 16 MiB).

`SecretString` protects credentials in memory and diagnostics:

- Its `Debug` implementation always formats as `[REDACTED]`.
- It does not implement `serde::Serialize` or expose raw secrets through `Display`.
- Before constructing an `EngineError` from an upstream HTTP body or transport error, `mewmal-llm` scrubs every configured API key string from the error message and `details` map.

### Wire behavior for the three API formats

`HttpLlmProvider` verifies that `request.provider_id` matches its `ProviderConfig.provider_id` (returning `ErrorCode::InvalidConfiguration` on mismatch) and dispatches each `CompletionRequest` by `request.api_format`.

#### OpenAI Responses API (`openai_responses`)

- **Endpoint and auth.** Sends `POST {base_url}/responses` with `Authorization: Bearer <api_key>`.
- **Request shape.** Sets `model`, `stream: true`, `store: false`, `max_output_tokens`, and `include: ["reasoning.encrypted_content"]`.
- **System prompt placement.** Sends `system_prompt` as a leading message with role `"developer"` inside `input` instead of top-level `instructions`. For GPT-6.2 and later models, top-level `instructions` is appended after `input` and breaks prompt-cache prefix stability across turns. Placing the system prompt first inside `input` preserves the cached prefix.
- **History replay.** Replays `AssistantPart::Reasoning` and `AssistantPart::Opaque` items carrying `ProviderState` with `api_format: OpenAiResponses`. Projects plain `AssistantPart::Text` for all other assistant content.
- **Stream parsing.** Maps text deltas to `CompletionSink::emit_text_delta`, reasoning summary deltas to `CompletionSink::emit_reasoning_delta`, preserves encrypted reasoning items in `ProviderState`, maps `response.completed` to `CompletionStatus::Completed` and `response.incomplete` to `CompletionStatus::Incomplete`, and reads final `Usage` from the completion payload (`input_tokens`, `output_tokens`, `input_tokens_details.cached_tokens`, and `output_tokens_details.reasoning_tokens`).

#### OpenAI Chat Completions API (`openai_chat_completions`)

- **Endpoint and auth.** Sends `POST {base_url}/chat/completions` with `Authorization: Bearer <api_key>`.
- **Request shape.** Sets `model`, `messages`, `max_completion_tokens`, `stream: true`, and `stream_options: { "include_usage": true }`.
- **System prompt placement.** Prepends `system_prompt` as the first `"system"` role message in `messages`.
- **Stream parsing.** Consumes SSE events until the literal `[DONE]` sentinel or stream EOF. Emits `choices[0].delta.content` via `emit_text_delta`, maps `finish_reason: "length"` to `CompletionStatus::Incomplete` (and normal stop reasons to `CompletionStatus::Completed`), and reads the trailing usage chunk (`prompt_tokens`, `completion_tokens`, `prompt_tokens_details.cached_tokens`, and `completion_tokens_details.reasoning_tokens`).

#### Anthropic Messages API (`anthropic_messages`)

- **Endpoint and auth.** Sends `POST {base_url}/messages` with `x-api-key: <api_key>` and `anthropic-version: 2023-06-01`.
- **Request shape.** Sets `model`, `max_tokens` (always populated from `CompletionRequest.max_output_tokens` because Anthropic requires it), `stream: true`, optional top-level `system`, and `messages`.
- **Role alternation.** Merges consecutive messages with the same role into one message before sending so the outbound `messages` array strictly alternates between `"user"` and `"assistant"`.
- **Stream parsing.** Processes `message_start`, `content_block_start`, `content_block_delta` (`text_delta`, `thinking_delta`, and `signature_delta`), `content_block_stop`, `message_delta`, `message_stop`, and `error`. Preserves signed thinking blocks in `ProviderState` for matching `(model, api_format)` replay, and maps `stop_reason: "max_tokens"` or `"model_context_window_exceeded"` to `CompletionStatus::Incomplete` (and normal stop reasons such as `"end_turn"` or `"stop_sequence"` to `CompletionStatus::Completed`).
- **Usage normalization.** Anthropic reports uncached input tokens separately from cache read and cache creation tokens. The adapter sets `cached_input_tokens = cache_read_input_tokens`, sets `cache_write_tokens = cache_creation_input_tokens`, and computes `input_tokens = raw_input_tokens + cache_read_input_tokens + cache_creation_input_tokens`. This satisfies the core invariant `input_tokens >= cached_input_tokens + cache_write_tokens`.

### SSE decoder invariants

All three adapters share one incremental SSE decoder with five guarantees:

1. **UTF-8 BOM stripping.** Removes a single leading UTF-8 BOM (`\u{FEFF}`) at stream start if present.
2. **Line ending normalization.** Handles `\r\n`, `\n`, and `\r` line endings consistently across arbitrary network chunk boundaries, including multi-byte UTF-8 characters split across chunks.
3. **Multiline `data:` joining.** Strips at most one leading ASCII space after `data:` and joins multiple `data:` fields within one event using `\n`.
4. **Bounded event size.** Enforces a configurable maximum buffered event size (default 16 MiB). Exceeding the cap aborts the stream immediately with `ErrorCode::Protocol`.
5. **EOF flush.** Emits any pending buffered event data when the HTTP body reaches EOF without a trailing blank line.

### Retry classification

`mewmal-llm` retries transient failures with bounded exponential backoff and jitter only before any delta reaches `CompletionSink`. Once streaming output reaches the sink, failures return directly so partial output is never duplicated.

| Failure condition | `ErrorCode` | `retryable` | Retry behavior |
| --- | --- | --- | --- |
| HTTP `401`, `403`, or provider `authentication_error` or `invalid_api_key` | `Authentication` | `false` | Never retried |
| HTTP `400`, `422`, or provider `invalid_request_error` | `InvalidInput` | `false` | Never retried |
| HTTP `404`, other non-retryable `4xx`, or permanent quota errors such as `insufficient_quota` | `Upstream` | `false` | Never retried |
| HTTP `429`, provider `rate_limit_error`, or `rate_limit_exceeded` (excluding permanent quota errors) | `RateLimited` | `true` | Retried before first delta, honors `Retry-After` |
| HTTP `408`, `409`, `5xx`, provider `overloaded_error` or `server_error`, or transient connection error | `Upstream` | `true` | Retried before first delta, honors `Retry-After` when present |
| SSE or JSON framing error, frame size overflow | `Protocol` | `false` | Never retried |
| `CancellationToken` triggered | `Cancelled` | `false` | Aborts immediately |

When a retryable response includes a `Retry-After` header (integer seconds or an HTTP-date timestamp), the retry loop waits for that duration clamped to the configured maximum backoff.

### Handwritten Milestone 1 model list

Milestone 1 includes no remote catalog fetcher or bundled catalog file. Instead, `mewmal-llm` exposes a pure builder that accepts an explicit credentials and endpoint configuration struct (without reading process environment variables directly) and produces matching `HttpLlmProvider` instances and static `ModelSpec` entries. `apps/mewmal` reads process environment variables at startup and passes them into this builder.

When `openai_api_key` (`OPENAI_API_KEY`) is present and non-empty, the builder registers two providers sharing that key. Optional `openai_base_url` (`OPENAI_BASE_URL`) overrides the default base URL `https://api.openai.com/v1`:

| Provider ID | `api_format` | `model_id` | `display_name` | `max_output_tokens` |
| --- | --- | --- | --- | --- |
| `openai` | `openai_responses` | `gpt-6.2-astra` | `GPT-6.2 Astra` | `128000` |
| `openai` | `openai_responses` | `gpt-6.2-sol` | `GPT-6.2 Sol` | `128000` |
| `openai` | `openai_responses` | `gpt-6-luna` | `GPT-6 Luna` | `128000` |
| `openai-chat` | `openai_chat_completions` | `gpt-6.2-astra` | `GPT-6.2 Astra via Chat Completions` | `128000` |
| `openai-chat` | `openai_chat_completions` | `gpt-6.2-sol` | `GPT-6.2 Sol via Chat Completions` | `128000` |
| `openai-chat` | `openai_chat_completions` | `gpt-6-luna` | `GPT-6 Luna via Chat Completions` | `128000` |

When `anthropic_api_key` (`ANTHROPIC_API_KEY`) is present and non-empty, the builder registers one provider. Optional `anthropic_base_url` (`ANTHROPIC_BASE_URL`) overrides the default base URL `https://api.anthropic.com/v1`:

| Provider ID | `api_format` | `model_id` | `display_name` | `max_output_tokens` |
| --- | --- | --- | --- | --- |
| `anthropic` | `anthropic_messages` | `claude-opus-5-5` | `Claude Opus 5.5` | `128000` |
| `anthropic` | `anthropic_messages` | `claude-sonnet-5-5` | `Claude Sonnet 5.5` | `128000` |
| `anthropic` | `anthropic_messages` | `claude-haiku-5-5` | `Claude Haiku 5.5` | `128000` |

If neither `OPENAI_API_KEY` nor `ANTHROPIC_API_KEY` is set to a non-empty value, startup fails immediately with `ErrorCode::InvalidConfiguration`.

## External protocol layer (`mewmal-protocol`)

The `mewmal-protocol` crate exposes `mewmal-engine` over external protocols selected via Cargo features. Milestone 1 implements the `jsonrpc` feature. Future features (`grpc`, `http`, and `acp`) live in the same crate to share error mapping and connection lifecycle helpers.

### JSON-RPC 2.0 transport and connection lifecycle

The `jsonrpc` module implements single-message newline-delimited JSON (NDJSON) JSON-RPC 2.0, where each line is one UTF-8 JSON object terminated by `\n`. This is a restricted subset of JSON-RPC 2.0 that intentionally excludes JSON-RPC batch arrays. Incoming JSON array frames are rejected with `-32600` (Invalid Request).

- **Generic transport boundary.** `serve_connection(engine: Arc<Engine>, reader: R, writer: W)` accepts any `R: AsyncBufRead + Unpin + Send` and `W: AsyncWrite + Unpin + Send`. The same server implementation handles stdio, in-memory `tokio::io::duplex` streams in tests, and future Unix Domain Socket connections.
- **Maximum frame size guard.** The line reader rejects incoming frames larger than a configurable byte limit (default 4 MiB) before unbounded buffering, sends JSON-RPC parse error `-32700`, and closes the connection so framing never desynchronizes.
- **Serialized FIFO outbound writer and subscription ordering.** Responses and asynchronous subscription notifications (`session.event` and `session.subscription_closed`) flow through a single bounded FIFO outbound writer channel per connection so concurrent notifications and RPC replies never interleave bytes on a line. Per JSON-RPC 2.0, only a valid notification object (a JSON object with `"jsonrpc": "2.0"`, a string `"method"`, optional object or array `"params"`, and no `"id"` member) suppresses responses (returning neither `result` nor `error`). Malformed request frames without an `"id"` member (such as a non-string `"method"`, wrong `"jsonrpc"` version, scalar `"params"`, or a batch array) are invalid requests rather than notifications and receive a `-32600` (Invalid Request) error response with `"id": null`. Valid notifications execute their mapped method without emitting a response, including `session.create` (whose created session stays discoverable via `session.list`) and `session.unsubscribe` (which stops and awaits the forwarding task's exit). As the sole notification exception, a valid `session.subscribe` notification does not create a subscription and emits no response because no response can carry the connection-scoped `subscription_id`. A single writer alone does not order a `session.subscribe` response ahead of notifications, so `serve_connection` enforces two ordering rules for requests that carry an `"id"` member. First, on `session.subscribe`, the server enqueues the `session.subscribe` JSON-RPC response onto the FIFO outbound writer channel before spawning the forwarding task for that `subscription_id`. Because the writer channel is FIFO, every `session.event` and `session.subscription_closed` notification for that subscription is written strictly after the response, even if the engine stream lags immediately. Second, on `session.unsubscribe`, the server stops and awaits the forwarding task's exit before enqueueing the `session.unsubscribe` response so no further notifications for that `subscription_id` follow it. If the outbound writer channel stays saturated and cannot enqueue a `session.subscription_closed` notification, `serve_connection` closes the connection so the client observes transport EOF rather than silent starvation.
- **Per-connection subscription lifecycle.** Each connection owns a map of its active `subscription_id` forwarding tasks. When a client disconnects or closes its stream, `serve_connection` stops and drops only that connection's subscriptions. The shared `Engine`, all sessions, and subscriptions held by other connections stay alive. When the engine closes a subscriber stream due to channel lag or session closure while the connection remains open, the forwarding task removes `subscription_id` and emits a `session.subscription_closed` notification. This design supports future multi-client Unix Domain Socket daemons without protocol changes.
- **Async client.** `jsonrpc::Client` implements the matching NDJSON framing in a single sequential inbound reader task. When that reader task receives a `session.subscribe` response, it registers `subscription_id` and its local channel before reading the next frame from the transport. Every subsequent `session.event` and `session.subscription_closed` notification therefore matches a registered subscription.

### JSON-RPC 2.0 method table

Every JSON-RPC method maps one to one to a Rust API call or connection subscription action:

| Method | Engine API | Request `params` | Response `result` |
| --- | --- | --- | --- |
| `engine.list_models` | `Engine::list_models` | `{}` or omitted | `{ "models": [ModelSpec] }` |
| `session.create` | `Engine::create_session` | `{ "model": ModelRef, "system_prompt"?: string }` | `{ "session_id": SessionId, "snapshot": SessionSnapshot }` |
| `session.list` | `Engine::list_sessions` | `{}` or omitted | `{ "sessions": [SessionSummary] }` |
| `session.snapshot` | `SessionHandle::snapshot` | `{ "session_id": SessionId }` | `{ "snapshot": SessionSnapshot }` |
| `session.subscribe` | `SessionHandle::subscribe` (requires `"id"`) | `{ "session_id": SessionId, "after_seq"?: u64 }` | `{ "subscription_id": string }` |
| `session.unsubscribe` | Connection subscription stop | `{ "subscription_id": string }` | `{ "unsubscribed": true }` |
| `session.send_message` | `SessionHandle::send_message` | `{ "session_id": SessionId, "parts": [ContentPart] }` | `{ "turn_id": TurnId }` |
| `session.cancel_turn` | `SessionHandle::cancel_turn` | `{ "session_id": SessionId }` | `{ "cancelled": bool }` |
| `session.set_model` | `SessionHandle::set_model` | `{ "session_id": SessionId, "model": ModelRef }` | `{ "model": ModelRef }` |
| `session.close` | `Engine::close_session` | `{ "session_id": SessionId }` | `{ "closed": true }` |

### Event and subscription notifications

Active subscriptions push JSON-RPC 2.0 notifications (messages without an `id` field) using two methods.

`"session.event"` delivers each sequenced `EventEnvelope`:

```json
{
	"jsonrpc": "2.0",
	"method": "session.event",
	"params": {
		"subscription_id": "sub_019...",
		"envelope": {
			"seq": 2,
			"timestamp_ms": 1796870400000,
			"session_id": "019...",
			"event": {
				"type": "text_delta",
				"turn_id": "019...",
				"delta": "Hello"
			}
		}
	}
}
```

`"session.subscription_closed"` notifies the client when a subscription ends while the transport connection stays open:

```json
{
	"jsonrpc": "2.0",
	"method": "session.subscription_closed",
	"params": {
		"subscription_id": "sub_019...",
		"session_id": "019...",
		"reason": "lagged"
	}
}
```

Valid `reason` values are `"lagged"` (the bounded subscriber channel overflowed, and the client recovers with `session.snapshot` followed by `session.subscribe` using `after_seq: snapshot.seq`) and `"session_closed"` (the session ended after delivering `SessionEvent::SessionClosed`). Explicit `session.unsubscribe` requests stop forwarding without sending `session.subscription_closed`.

### Error mapping

JSON-RPC framing errors use `-32700` for parse errors or oversized frames, `-32600` for invalid request shapes (including unsupported JSON-RPC batch arrays), `-32601` for unknown methods, and `-32602` for invalid parameter types.

Every `EngineError` maps deterministically to a JSON-RPC `error` object whose `message` is `EngineError.message` and whose `data` carries the structured fields:

```json
{
	"code": -32003,
	"message": "turn already running in session",
	"data": {
		"error_code": "conflict",
		"retryable": false,
		"details": {}
	}
}
```

| `ErrorCode` | JSON-RPC `error.code` | `error.data.error_code` |
| --- | --- | --- |
| `InvalidInput` | `-32602` | `"invalid_input"` |
| `InvalidConfiguration` | `-32001` | `"invalid_configuration"` |
| `NotFound` | `-32002` | `"not_found"` |
| `Conflict` | `-32003` | `"conflict"` |
| `InvalidState` | `-32004` | `"invalid_state"` |
| `Authentication` | `-32005` | `"authentication"` |
| `RateLimited` | `-32006` | `"rate_limited"` |
| `Upstream` | `-32007` | `"upstream"` |
| `Protocol` | `-32008` | `"protocol"` |
| `Cancelled` | `-32009` | `"cancelled"` |
| `Internal` | `-32603` | `"internal"` |

Clients branch on `error.data.error_code` and `error.data.retryable` rather than parsing `error.message`.

## Server and verification TUI (`apps/mewmal` and `apps/mewmal-tui`)

### Server binary (`apps/mewmal`)

`apps/mewmal` is the official server executable (`mewmal`). On startup it reads `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, optional `OPENAI_BASE_URL`, and optional `ANTHROPIC_BASE_URL`. If validation fails or neither API key is set, it writes a clear diagnostic message to `stderr` and exits with a non-zero status code.

When configuration succeeds, `apps/mewmal` builds `HttpLlmProvider` and `Engine`, then runs `mewmal_protocol::jsonrpc::serve_connection` over stdio. All server diagnostics go to `stderr` so `stdout` carries only valid NDJSON frames.

Because `serve_connection` is transport-agnostic and isolates subscriptions per connection, a future Unix Domain Socket daemon mode (`--uds <path>`) changes only `apps/mewmal`. That mode binds a `UnixListener` with `0600` socket file permissions, cleans up stale socket files on startup, spawns one `serve_connection` task per accepted client, and handles `SIGINT` and `SIGTERM` for graceful shutdown.

### Verification TUI (`apps/mewmal-tui`)

`apps/mewmal-tui` is a minimal terminal interface built with `ratatui` and `crossterm` to verify end-to-end streaming chat. It communicates exclusively through `mewmal-protocol`'s JSON-RPC 2.0 client against `apps/mewmal`. It never imports `mewmal-llm`, never embeds `mewmal-engine`, and never reads provider API keys directly.

The verification TUI lists models gated by configured API keys, streams text and reasoning deltas, cancels in-flight turns, and switches models between turns within a session.

## Milestone 1 scope and planned extensions

Milestone 1 stays minimal so the core in-process API, three provider adapters, and JSON-RPC wrapper are verified end to end before adding further subsystems:

- **Included in Milestone 1.** In-memory sessions, multi-subscriber streaming with bounded replay, OpenAI Responses, OpenAI Chat Completions, and Anthropic Messages adapters via API keys, handwritten model list, NDJSON JSON-RPC 2.0 over stdio, and the verification TUI.
- **Planned future extensions.** Disk persistence and session recovery (`SessionStore`, default `~/.mewmal` directory), tool definitions and execution environments (`ToolProvider` and `ExecutionEnvironment`), approval policies (`ApprovalPolicy`), context compaction, OAuth authentication (`OAuthProvider`), dynamic model catalogs (`ModelCatalogSource`), and additional transports (`grpc`, `http` with SSE, `acp`, and Unix Domain Socket daemon mode).
