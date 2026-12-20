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
