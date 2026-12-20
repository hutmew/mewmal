# AGENTS.md

Guidelines for AI agents working in this repository.

- Follow [CONTRIBUTING.md](CONTRIBUTING.md) for development principles, comment guidelines, testing policy, and verification steps.
- Refer to [docs/design.md](docs/design.md) for the system design.
- Do not create new documentation files on your own. When design updates are needed, update `docs/design.md` directly to reflect the current specification.
- When an unagreed decision arises that affects architectural boundaries, public contracts, persistence formats, or security/permission boundaries, do not proceed unilaterally; lay out the options and their impact and confirm with the user.
- Do not overwrite, discard, or mix in uncommitted user changes already present in the worktree.
- If `references/mewmal-alpha` (a local clone of the private repository `https://github.com/hutmew/mewmal-alpha`, accessible only to registered collaborators) is available and can be synced, pull the latest revision and use it as an implementation reference.
- When unsure how to implement something, check whether `references/mewmal-alpha` has a similar implementation and propose it to the user.
- Treat `references/mewmal-alpha` as a reference for implementation approach rather than code to copy, since much of it is tangled. Do not copy code from it verbatim unless you can state with confidence that the code has no issues.
