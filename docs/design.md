# Mewmal system design

Mewmal is a headless AI agent engine written in Rust. It runs agents, manages their conversations, and carries out their work. Applications can give agents tasks, observe their progress, guide them along the way, or come back for the results.

## Philosophy

One person can work with the same agent from several clients. For example, a developer asks the agent to implement a change in a terminal UI (TUI), sends a follow-up instruction, and closes the TUI before heading out. The agent keeps working. On their phone, the developer opens the same conversation, checks progress, and withdraws the follow-up while it is still pending. They can also use both clients at once.

Applications can embed the Rust core or run Mewmal as a single binary.

- **In-process Rust SDK.** Embed the engine directly inside your own Rust binary as crates.
- **SDK against a running server.** Connect from your application to an existing Mewmal server through the SDK.
- **Subprocess RPC.** Spawn the single binary as a child process of your client and communicate over JSON-RPC 2.0, gRPC, or another supported protocol.
- **Headless server or container.** Run the binary in Docker (for example, on ECS Fargate) for dedicated tasks.

## Core design principles

- **One Rust contract.** The in-process Rust API defines operations, state transitions, events, and errors. Remote SDKs and transports such as JSON-RPC 2.0 and gRPC translate wire formats and delegate those operations to the same core.
- **Commands and observation.** The engine runs the agent loop. Clients send commands and read state and events. Each client chooses its UI, language, and transport and presents the engine's structured data and typed errors.
- **Injectable external boundaries.** Storage, API adapters, tools, approval policies, execution environments, and authentication plug in through narrow traits and explicit configuration. The same core runs embedded, as a standalone server, or with deterministic test doubles without hardcoded host assumptions.
- **Vendor-neutral core.** Provider-specific concepts, authentication details, and wire formats stay inside provider adapters. Core types represent only portable concepts or tagged opaque state.
- **Explicit errors without silent fallbacks.** Invalid configuration, missing credentials, malformed requests, and upstream failures return explicit structured errors instead of silently switching to alternate defaults or code paths.

## In-process text conversations

The initial deployment serves one user with multiple clients. The host keeps one `Engine` running across connections. `Engine::create_session` takes a model adapter and creates an in-memory conversation. The engine keeps each session available by ID, even while all clients are disconnected. A client returning from another device can call `Engine::session_ids` and use `Engine::session` to reopen the same conversation.

The user's clients share the session's history, active turn, and queue of pending inputs. Each client can subscribe independently. A session runs its own agent loop on the host's Tokio runtime. It processes commands from all clients in the order it receives them and drives one model request at a time. Separate sessions can progress independently.

The engine keeps working when a client stops reading, disconnects, or never subscribes. The host keeps the runtime running for the lifetime of the work. `Engine::remove_session` releases the engine's reference and ends lookup by ID. Existing handles remain usable and accepted work runs to completion.

### Opening the same conversation on another device

`Session::subscribe` returns a snapshot and a receiver for subsequent events in one operation. The snapshot contains finished turns, the active turn with its messages so far, and pending inputs with their IDs. If the phone opens the conversation halfway through a reply, it displays the text already generated and continues from the next fragment. The TUI can disconnect before the phone connects.

Each subscriber receives turn starts, changes to pending inputs, inputs applied to the conversation, text deltas, and one final outcome per turn. Delivery uses a bounded buffer. When a subscriber falls behind and misses events, it receives a lag error and can subscribe again for an up-to-date snapshot. Other subscribers and the agent loop continue at their own pace.

### Submitting and steering a turn

`Session::submit` accepts text and acknowledges it as soon as the session processes the command. It rejects whitespace-only text with `BlankInput` and preserves other text as supplied. Session, turn, and input IDs are opaque and local to the process.

An idle session starts a turn. A submission during that turn steers it. The session holds each steering input in a queue until the current request completes successfully. It then appends the assistant's reply and all pending inputs in arrival order, keeping each user message separate. The next model request continues the same turn. The turn completes when a request succeeds with no inputs waiting.

`Session::withdraw` removes one pending input by its stable `InputId`. For example, the user can queue “add tests” and “update the README” in the TUI, then withdraw only “update the README” from the phone. If both clients are connected, both observe the removal. The command returns false if the input has already been applied or removed, or belongs to another session.

### Interruption and failure

`Session::cancel` targets a `TurnId`. The first cancellation of the active turn returns true, even when the model has stopped sending data. Repeated or late cancellations return false. The session drops the model stream before reporting the outcome or starting another request.

If a turn is interrupted, the session records the partial reply and immediately starts a new turn with any pending inputs. A cancellation targeting the old turn cannot interrupt the new one.

If a request fails, pending inputs stay in the queue. The client can withdraw individual inputs or call `Session::send_pending` to start a turn with the remaining inputs. This command does nothing while a turn is active or the queue is empty. Submitting new text while idle sends any pending inputs first, followed by the new message in the same request.

The injected `Model` adapter defers I/O to its stream and stops work when the engine drops the stream. Only `ModelEvent::Completed` signals success. If the stream ends early, the turn fails with `ModelError::UnexpectedEof`.

### History and model input

Each finished turn records its messages in order and its outcome. Pending inputs enter the conversation only when the engine applies them to a request. The next request includes all previous user messages and successful replies, including successful steps within a turn that later failed. The engine omits empty assistant messages and treats the last response of each turn as follows.

| Outcome | Last response sent to the model |
| --- | --- |
| Completed | The response text |
| Interrupted | The partial text, if any, with no interruption marker |
| Failed | Omitted, even if the model generated partial text before the error |

Failure details and interruption status remain available to the client. The core adds no diagnostic or localized text to the conversation.
