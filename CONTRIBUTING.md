# Contributing to Mewmal

Mewmal is a headless AI agent engine with tool execution, session management, and multi-API communication. The authoritative specification for its architecture and public contracts is [docs/design.md](docs/design.md).

## Core Design and Implementation Principles

- **Keep the core independent**: The core engine does not depend on any UI, display language (i18n), or specific transport. Return typed error codes and structured data from the engine, and leave presentation formatting and translation to clients.
- **Keep external boundaries injectable**: Inject the storage directory (default `~/.mewmal`), storage backend, API adapters, OAuth providers, tools, approval policies, and execution environments through traits and configuration rather than hardcoding fixed values into core logic.
- **Do not leak vendor-specific details into the core**: Keep vendor-specific plan names, speed tiers, headers, and authentication claims out of core types; encapsulate them in generic options or provider implementations.
- **Avoid silent fallbacks**: Do not silently switch invalid configuration, validation failures, or authentication failures to alternate values or code paths; return explicit structured errors.
- **Avoid complex backward-compatibility logic in core flows**: Handle old-format conversion, data migration, and configuration migration in dedicated migration or boundary layers rather than accumulating fallbacks, version branches, or dual-read/dual-write paths in normal logic. If omitting compatibility could affect existing environments, data, or users, confirm with the maintainer before implementing. Before release, when no affected users or persisted data exist, do not speculatively add compatibility for non-existent legacy formats or data.

## Comment Guidelines

Express intent through naming, types, and structure. Do not write comments that merely restate what is obvious from the code.

Examples of comments not to write:

```rust
// Tax rate: 8%
const TAX: f64 = 1.08;

// Multiply base price by tax rate to get value
let value = raw_value * TAX;
```

Write comments only for information that cannot be read directly from the code:

- Non-obvious safety constraints or domain invariants
- External protocol, OS, or concurrency constraints and lifecycle caveats
- Intentional trade-offs or concrete TODOs requiring a future decision (with rationale)

## Testing Policy

**Tests must verify rules, invariants, state transitions, and boundary errors rather than snapshots of current data or static state.**

### Prohibited

- Asserting time-varying static data (such as bundled catalogs or provider definitions) as absolute rules (for example, the first model ID in a catalog, presence of a specific model name, current unit prices or speed multipliers, bundled provider counts, or exact description strings).
- Depending on `$HOME`, live network access, or live external APIs in ordinary unit tests.

### Recommended

- Inject minimal synthetic fixtures or in-memory implementations across trait boundaries (`SessionStore`, `ApiAdapter`, `ToolProvider`, `ApprovalPolicy`, `ExecutionEnvironment`, `ModelCatalogSource`, `OAuthProvider`, and similar ports) and verify the rules directly (for example, configuration precedence, mutual exclusion and per-resource serialization, interruption and retry boundaries, round-trip preservation of opaque data, and validation error conditions).
- Add a regression test reproducing the triggering condition whenever fixing a bug.

## Documentation Practices

- Maintain the system design specification in a single file: [docs/design.md](docs/design.md).
- When the design changes, update [docs/design.md](docs/design.md) directly to describe the current architecture and contracts. Do not accumulate conversation notes, design diaries, historical changelogs, or test-count logs in design docs; leave history to Git commits and pull requests.
- Keep end-user documentation (usage guides, HTML sites, and similar artifacts) separate from the design specification.

## Commits, Pull Requests, and Verification

- Keep each pull request focused on one clear purpose and review boundary. Do not mix unrelated formatting or refactoring into the same diff.
- Before opening or updating a pull request, verify that all of the following pass across the workspace:

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace --all-targets --all-features
cargo test --doc --workspace --all-features
```
