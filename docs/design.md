# Mewmal system design

Mewmal is a lightweight, single-binary, headless AI agent engine written in Rust that connects to your own client through multiple integration methods (Rust SDK, JSON-RPC 2.0, gRPC, and more).

## Philosophy

Mewmal starts from a simple idea: make AI agents more flexible and free to use wherever and however an application needs them.

It ships no built-in UI and leaves hosting choices to the caller. Built around one Rust core, it supports multiple embedding and deployment patterns:

- **In-process Rust SDK.** Embed the engine directly inside your own Rust binary as crates.
- **SDK against a running server.** Connect from your application to an existing Mewmal server through the SDK.
- **Subprocess RPC.** Spawn the single binary as a child process of your client and communicate over JSON-RPC 2.0, gRPC, or another supported protocol.
- **Headless server or container.** Run the binary in Docker (for example, on ECS Fargate) for dedicated tasks.

## Core design principles

- **In-process Rust API as the single source of truth.** The in-process Rust API defines the canonical contract (operations, state transitions, events, semantics, and error model). Every other integration method (remote SDK clients, JSON-RPC 2.0, gRPC, and future transports) is strictly a thin wrapper over that API. Wrappers only translate transport framing and wire formats; they do not duplicate logic or define separate conventions. This prevents the design from drifting into incompatible behaviors across integration modes.
- **Headless and transport-agnostic core.** The core depends on no UI framework, display language, or specific transport protocol. It returns structured data and typed errors so clients control presentation.
- **Injectable external boundaries.** Storage, API adapters, tools, approval policies, execution environments, and authentication plug in through narrow traits and explicit configuration. The same core runs embedded, as a standalone server, or with deterministic test doubles without hardcoded host assumptions.
- **Vendor-neutral core.** Provider-specific concepts, authentication details, and wire formats stay inside provider adapters. Core types represent only portable concepts or tagged opaque state.
- **Explicit errors without silent fallbacks.** Invalid configuration, missing credentials, malformed requests, and upstream failures return explicit structured errors instead of silently switching to alternate defaults or code paths.

## In-process text conversations

`Session::new` takes a `Model` adapter and starts an in-memory conversation. A `Turn` represents the work accepted for a user submission. A `ModelRequest` represents one step in that work. The text loop currently makes one request per turn.

### Turn lifecycle

`Session::submit` rejects whitespace-only text with `BlankInput` and preserves other text as supplied. Only one turn can be active per session. Clones share this limit and the same history. A second submission returns `Busy` without queuing work or changing history. Separate sessions can progress independently. Session and turn IDs are opaque and local to the process.

The caller drives generation by awaiting `Turn::next_event`. The first read yields `Started`. Subsequent reads drive the model stream and yield zero or more ordered `TextDelta` events, then exactly one `Finished` event. Further reads return `None`. The core runs no background generation task.

`Session::cancel` returns true only for the first cancellation of the active turn ID. It wakes a pending read even if the model has stopped sending data. Once the session accepts cancellation, it discards any model event it has yet to commit. The caller must read through `Finished` or drop the turn to release the session. Dropping an unfinished turn records an interruption. A late cancellation cannot stop a newer turn.

The adapter defers I/O until the caller polls its stream and stops work when the stream is dropped. Only `ModelEvent::Completed` signals success. If the stream ends early, the turn fails with `ModelError::UnexpectedEof`.

### History and model input

`Session::history` returns a snapshot of finished turns. Each record contains the messages in order and the outcome. The next request includes all prior user messages and ends with the new user message. Empty assistant messages are omitted. Each prior assistant reply stays next to its corresponding user message according to these rules.

| Outcome | Assistant content sent to the model |
| --- | --- |
| Completed | The response text |
| Interrupted | The partial text, if any, with no interruption marker |
| Failed | None, even if the client received text before the error |

Failure details and interruption status remain available to the client. The core adds no diagnostic or localized text to the conversation.
