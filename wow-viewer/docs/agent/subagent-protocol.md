# Sub-Agent Protocol — OpenRouter DeepSeek delegation

Canonical detail for root `AGENTS.md` §2–§3. Read this before delegating anything non-trivial.

## Goal

Context window is RAM, not storage. **Long-horizon implementation and research MUST be delegated
to sub-agents.** Do not run a multi-file feature, a multi-spec investigation, a broad codebase
survey, or any task spanning more than a few tool calls in one context. Decompose it into bounded
slices and run each slice in a fresh sub-agent. This instruction is repeated in the critical rules
of root `AGENTS.md` because models that are not told explicitly will work alone and exhaust context.

The default sub-agent model is **`deepseek/deepseek-v4.1-flash-1017` via OpenRouter at high reasoning
effort**. Use it whenever the harness supports per-agent model selection.

## Model target

| Field | Value |
|---|---|
| Provider | OpenRouter |
| Model id | `deepseek/deepseek-v4.1-flash-1017` |
| Fully qualified | `openrouter/deepseek/deepseek-v4.1-flash-1017` |
| Reasoning effort | `high` |
| Fallback | Current harness model, with a note in the handoff that the preferred model was unavailable |

Do not silently substitute a different model. If the harness cannot set the model, say so once in
the handoff artifact and continue with the available model.

### Harness configuration

Set the delegate mode's model in the harness settings. The Roo Code `new_task` tool takes a mode,
message and todo list, not a model parameter, so the model must be pinned on the mode itself.
Codex-compatible harnesses use their per-agent `model` setting. Verify option names against the
installed harness version before committing a config change.

## When to delegate

Delegate when **all** of these hold:

1. The slice has a single, nameable deliverable (one file, one report, one test set, one audit).
2. Its read/write scope can be disjoint from every other running slice.
3. The lead can verify the result from files and commands, not from the sub-agent's self-report.

Typical slices: read-only codebase surveys, spec/receipt audits, focused test additions, isolated
service extraction, documentation rewrites, link checks, build-error triage.

Do **not** delegate:

- Architecture decisions, spec interpretation, conflict resolution, final user handoffs.
- Training, GPU jobs, data harvests, long captures, billed operations, release tag pushes.
- Real-client visual / FPS / audio proof. Prepare exact commands for the operator instead.
- Anything that needs the full conversation history to be correct. Write a handoff artifact first.

**Never route work to Terra.**

## Delegation template

Every delegation message contains these five fields, in this order:

```markdown
1. TASK: one atomic goal, with the acceptance criterion.
2. CONTEXT: exact files, spec id, patterns and constraints. No "figure it out".
3. DELIVERABLE: the file(s) or report to produce, with path.
4. CONSTRAINTS: what NOT to touch; frozen readers; god-class freeze; write containment.
5. VERIFICATION: exact commands to run and what real output must be returned.
```

Scale detail to complexity. A one-file typo fix gets a short delegation; a service extraction gets
the full template plus the owning spec's acceptance criteria.

## Coordination rules

- **Disjoint write sets.** Two sub-agents never write the same file. If scopes overlap, serialize.
- **WIP = 1 per agent.** One slice finished and verified before the next starts in that agent.
- **File-based handoffs.** Write artifacts under `wow-viewer/output/tmp/handoffs/` (inside the
  repository, per §9.3). A handoff contains: what was done, current file state, what is next,
  decisions and why, files modified.
- **Intent markers** for supervisor/worker exchanges: `[STATUS_REQUEST]`, `[REVIEW_REQUEST]`,
  `[ACK]`, `[ESCALATE]`. Max three messages per exchange; escalate instead of looping.
- **Broad then narrow** for research agents: survey first, commit to a path only after comparing.
- **Checker is never the maker.** The lead (or a separate evaluator sub-agent) inspects code and
  evidence before integration. A passing self-report is not proof.

## Context reset

Prefer a fresh sub-agent over in-place compaction when the chat is long, the model is showing
context anxiety (rushing, skipped verification), or the next slice is unrelated. Compaction is fine
when continuity matters and the model still handles the context well. Either way, the handoff
artifact must be sufficient for a new agent to continue without reading the old conversation.

## Session exit

Before ending a session: build clean, tests clean, progress file updated, no stray temp files, and
a new agent can resume from on-disk artifacts alone.
