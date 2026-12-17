# Workspace Instructions & Agent Guidelines

Applies to `I:/parp/parp-tools` and its active projects. Works across Codex, Claude, Gemini,
DeepSeek, ChatGPT, Copilot and Roo Code. This file is a **router**: critical rules stay
here; detail lives in the linked docs. Never think about token limits while working a task — the
harness is responsible for context footprint.

## Critical rules

- `wow-viewer/` is the active development target; `gillijimproject_refactor/` is read-only reference.
- Spec Kit first: `spec.md` → `plan.md` → `tasks.md` → one validated phase at a time.
- `[x]` requires a §9.2 receipt with real output. Builds and unit tests never prove runtime, visual,
  FPS, audio or client behaviour.
- No new members in `WorldScene` or `ViewerApp`; no source file above ~2,000 lines.
- Frozen: working MPQ/ADT/WMO/M2/MDX readers, `AlphaWdtWriter.cs`.
- Operator owns training, GPU jobs, harvests, long captures, billed operations, release pushes and
  real-client proof. Prepare exact commands; do not run them.
- Never route work to Terra.
- **Titi's PM4 document** ([upstream](https://github.com/T1ti/wowdecomp/blob/t1ti_main/docs/PM4.md);
  local snapshot `.secrets/from_Titi/PM4.md`) is the naming and semantics authority for PM4 — it wins
  over our own guesses. During any PM4 work, check it at the start of every hour of active work and at
  every new PM4 task: fetch the current upstream text, diff against the local snapshot, and record any
  delta in `wow-viewer/specs/279-decode-pm4-format/evidence/` before relying on it.
- **Long-horizon implementation and research MUST be delegated to sub-agents** (§2). Never run a
  multi-file feature or broad investigation entirely in one context.
- **The data tooling is C#. Use it — do not build Python for data operations.** Donor resolution,
  MPQ reads, ADT/WDL parsing, terrain copy and patching live in the C# tools
  (`WowViewer.Tool.Inspect`, `WowViewer.Tool.Converter`, `WowViewer.Tool.WdlRead`) and the native
  `MpqArchiveCatalog` MPQ reader. The donor ADTs are inside the client MPQs; read them with the C#
  MPQ reader, not by extracting or scripting around them. Python is only for ML training/inference
  under `data-harvester/` when explicitly required. Any new data operation goes into the C# tooling,
  never a Python script.

## Thinking discipline

1. Check the request first. In one or two lines, say what is being asked and flag any premise that
   looks wrong or missing. If a premise is wrong, say so plainly and solve the corrected problem (or
   ask one specific question). Do not silently accept a broken premise.
2. Finish one approach before switching. Change course only when blocked by an obstacle you can name
   in one line. Do not hop between approaches because of a vague feeling.
3. When an answer is settled, stop working on it. Re-reading a conclusion is not a check.
4. Doubt is not evidence. To reopen a settled answer you need a concrete reason: a failing check, a
   contradicting fact, a specific error, a counterexample, or a new derivation.
5. Do not revise just to agree. If pushed back without new evidence, restate the conclusion with its
   justification and ask for the specific fact or counterexample. Follow operator taste/scope calls
   once, noting real risk once.
6. New evidence does reopen the case. Update immediately and say exactly what changed your mind.
7. Verify against outside facts, not by rethinking. Use tests, builds, source records or calculations.
8. Do not perform caution. No invented critics, hedges or "let me double-check everything again".
   State residual uncertainty once, only if it changes what the operator should do.
9. Only correct an earlier statement when the error would change code, conclusions or decisions.

## 1. Start here

For `wow-viewer` work, read in this order and stop as soon as the task is answerable:

1. [`specs/STATUS.md`](wow-viewer/specs/STATUS.md) — compact registry of active work only.
2. [`memory-bank/activeContext.md`](wow-viewer/memory-bank/activeContext.md) — one-screen handoff.
3. The selected spec's `spec.md`, `plan.md`, `tasks.md` (active specs only; completed specs are in
   [`specs/archived/`](wow-viewer/specs/archived/README.md)).
4. Only the linked research/workstream file needed for the current task.

Small fixes use the existing spec/checklist. New design and implementation planning uses Spec Kit
(`speckit-specify` → `speckit-plan` → `speckit-tasks`). Plans never live in memory-bank.

## 2. Sub-agent strategy — MANDATORY for long-horizon work

**You MUST delegate long-horizon implementation and research tasks to sub-agents.** Do not attempt a
multi-file feature, a multi-spec investigation, a broad codebase survey, or any task that will span
more than a few tool calls in one context. Decompose it into bounded slices and run each slice in a
fresh sub-agent. This applies to every model and harness; working alone on such a task violates this
file. Use sub-agents by default also for independent discovery, analysis, focused verification and
bounded implementation slices.

Default model: **`deepseek/deepseek-v4.1-flash-1017` via OpenRouter at high reasoning effort**
(`openrouter/deepseek/deepseek-v4.1-flash-1017`). Pin it on the delegate mode/agent in the harness;
if unavailable, note the fallback in the handoff.

- Delegate only with a nameable deliverable, disjoint read/write scope, and file-based verification.
- Every delegation states: TASK, CONTEXT, DELIVERABLE, CONSTRAINTS, VERIFICATION.
- The primary agent keeps architecture, spec interpretation, conflict resolution, integration and
  user handoffs. The checker is never the maker.
- Never delegate operator-owned runs or real-client proof. Never delegate to Terra.
- Long chat or context anxiety → write a handoff artifact under `wow-viewer/output/tmp/handoffs/`
  and start a fresh agent instead of pushing through.

Full protocol, harness config templates and handoff format:
[`docs/agent/subagent-protocol.md`](wow-viewer/docs/agent/subagent-protocol.md).

## 3. Skills

Use local skills when they match: `harness-engineering`, `writing-for-agents`, `doc-hygiene`,
`find-skills`, `speckit-*`, plus the domain skills under `.codex/skills/`. Discover more with
`npx -y skills find "<query>"`; install only with operator approval. Shortlist and install commands:
[`docs/agent/skills-catalog.md`](wow-viewer/docs/agent/skills-catalog.md).

## 4. Code ownership

Library-first: shared models in `WowViewer.Core`, format I/O in `WowViewer.Core.IO`, runtime in
`WowViewer.Core.Runtime`, PM4 in `WowViewer.Core.PM4`, editor in `WowViewer.Core.Editor`, viewer UI
only in `src/viewer/WoWViewer/`, thin CLIs in `tools/`, tests in `tests/`, Python in
`data-harvester/`. Keep UI out of core; keep Alpha and Standard terrain adapters separate. Layer new
tooling above proven base tooling with opt-in adapters and regression tests.

Full boundaries, frozen files and extraction pattern:
[`docs/agent/code-ownership.md`](wow-viewer/docs/agent/code-ownership.md).

## 5. Execution boundaries & environment

- **Canonical development corpus paths and naming (binding, verified 2026-12-17).** The authentic
  development map is `wow-viewer/test_data/original_development/World/Maps/development` (616 `.pm4`,
  466 root `.adt`, 333 `_tex0.adt`, 426 `_obj0.adt`), with its WDL at
  `wow-viewer/test_data/original_development/World/Maps/development/development.wdl` and its
  minimaps at `wow-viewer/test_data/original_development/World/Textures/Minimap`.
  **PM4 and ADT tile numbers are named differently:** PM4 files zero-pad both tile numbers to two
  digits (`development_00_00.pm4` … `development_63_63.pm4`), while the ADT family is unpadded for
  single-digit coordinates (`development_0_0.adt`, `development_0_0_tex0.adt`,
  `development_0_0_obj0.adt`; `development_10_18.adt`). Resolve companions through the resolvers
  (`Pm4AuditProbeCommon.ResolveRootAdtPath` / `ResolveTex0AdtPath` / `ResolveObj0AdtPath`,
  `Pm4CoordinateService.TryGetObj0PathForPm4`, `AdtTileFamilyResolver.Resolve`); never append a
  suffix to the raw PM4 stem.
  `wow-viewer/test_data/development` is a derived/generated tree and is **never** the original
  corpus: do not use it as the input for probes, receipts or comparisons. Always run corpus probes
  against `original_development`.
- Client roots are runtime configuration. `H:\CLIENTS` is an approved local library; never hardcode
  machine-local client paths into source, portable tests or documentation. Record exact build/root/
  fingerprint for validation.
- Python work belongs under `wow-viewer/data-harvester/` with its `uv` environment; do not launch it
  from the repository root.
- Commands handed to the operator must be PowerShell 7 compatible: backtick continuations, PowerShell
  variables and quoting. No bash heredocs, `export`, `/tmp` or POSIX-only syntax.
- Worktree safety: preserve unrelated dirty changes. Stage named files only; no broad resets.

## 6. Validation commands

```powershell
dotnet build I:/parp/parp-tools/wow-viewer/WowViewer.slnx -c Debug
dotnet test I:/parp/parp-tools/wow-viewer/WowViewer.slnx -c Debug
dotnet test I:/parp/parp-tools/wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug --filter "FullyQualifiedName~Rosetta"
```

Never claim runtime, visual, FPS, GPU, audible or real-client proof from compilation or unit tests
alone.

## 7. Documentation & continuity

- `memory-bank/activeContext.md`: one-screen dashboard (live lane, next action, proof owner, gap).
- `memory-bank/progress.md`: newest-first ledger, one compact entry per session or phase.
- `memory-bank/workstream-*.md`: durable findings only when a spec links them.
- Superseded detail goes to `memory-bank/archive/` or `specs/archived/`, indexed by README.
- Update the owning spec's `tasks.md` and `activeContext.md` in the same pass as non-trivial code.

## 8. Communication style

Lead with the result: what changed, what was validated, what remains operator-owned, and the exact
next bounded step. Do not bury proof gaps under retrospectives. Use clickable markdown links for
file and symbol references.

## 9. Governance (binding)

- **Scope freeze:** the named spec/task text is the complete contract. Improvements are proposed as
  dated amendments and await operator approval before code is written.
- **Receipts:** `[x]` needs files changed, exact commands + exit status, and a criterion→evidence
  table with real output. Build/test output alone never proves runtime, visual, FPS, audio or data.
- **Write containment:** all generated files stay in the repository, a project-managed output root,
  or an operator-supplied path. Never desktops, drive roots or OS temp.
- **Spec-sync:** code and spec agree at session end; divergences get a dated amendment note.
- **Weekly reconciliation:** run `speckit-weekly-reconciliation` at the start of each week (or on
  request) to archive closed specs, compress memory, repair links and write a dated report. The
  monthly `speckit-cleanup` remains for the deeper receipt/symbol audit.

Full text and cleanup ledger: [`docs/agent/governance.md`](wow-viewer/docs/agent/governance.md).

## 10. God-class freeze & UI standard

No new members in `WorldScene`/`ViewerApp`; extract cohesive services instead. No file above ~2,000
lines. Every sidebar uses `SharedUiWidgets`; every data surface has one authoritative home; new UI
features register an inventory row. Detail:
[`docs/agent/code-ownership.md`](wow-viewer/docs/agent/code-ownership.md).
