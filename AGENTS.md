# AGENTS.md

Guidelines for AI agents working in this repository.

- Follow [CONTRIBUTING.md](CONTRIBUTING.md) for development principles, comment guidelines, testing policy, and verification steps.
- Refer to [docs/design.md](docs/design.md) for the system design.
- Do not create new documentation files on your own. When design updates are needed, update `docs/design.md` directly to reflect the current specification.
- When an unagreed decision arises that affects architectural boundaries, public contracts, persistence formats, or security/permission boundaries, do not proceed unilaterally; lay out the options and their impact and confirm with the user.
- Do not overwrite, discard, or mix in uncommitted user changes already present in the worktree.
- The reference implementation (archetype) for this project is `https://github.com/hutmew/mewmal-alpha` (private). When you have access, refer to it.
- When unsure how to implement something, check whether `mewmal-alpha` has a similar implementation and propose it to the user.
- Treat `mewmal-alpha` as a reference for implementation approach rather than code to copy, since much of it is tangled. Do not copy code from it verbatim unless you can state with confidence that the code has no issues.

## Readability on the first pass

Write for someone opening this code for the first time. They should be able to follow an operation from the caller's first action to the result without keeping a mental map of the file.

- Introduce details when the reader has a reason to understand them. Keep types, state, and the operations that change that state close enough to read together.
- Name values and conditions so their meaning is clear where they appear. A reader should be able to tell that cancellation was requested without remembering what a missing abort handle means.
- Extract a helper when its name lets the reader follow the main flow and skip the details. Keep the steps together if the reader would have to open the helper to understand what happens next.
- Split a file when doing so lets the reader skip details. Someone following a chat turn, for example, can skip how a provider decodes a response. Avoid splitting by type, execution step, or line count alone. If understanding one rule requires switching files repeatedly, bring the relevant code together.

Before finishing, trace a common use case from its entry point. Notice where you have to scroll back to find a definition, remember a hidden assumption, or open another file. Fix avoidable detours through naming or placement first.
