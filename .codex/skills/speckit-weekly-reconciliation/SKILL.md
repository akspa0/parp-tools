---
name: speckit-weekly-reconciliation
description: Weekly audit and consolidation of wow-viewer Spec Kit artifacts and agent memory. Archives completed specs, compresses the memory bank, repairs relative links, updates the STATUS registry and cleanup ledger, and writes a dated report. Use at the start of each week, on operator request, or when session context is clogged with stale spec detail. Supersedes the monthly cadence of speckit-cleanup; the deeper receipt/symbol audit remains available there.
---

# speckit-weekly-reconciliation

Keep the active context small and truthful. Mechanical checks only — never rationalize a failed
check. All work happens in `wow-viewer/` plus the repo-root `AGENTS.md` ledger pointer.

## When to run

- Start of each week (Monday), or the first session after a gap.
- On explicit operator request.
- When `activeContext.md` exceeds one screen, `progress.md` grows past ~60 lines, or the active
  `specs/` folder contains completed specs.

## Delegate first

This is a long-horizon maintenance task: use sub-agents by default, pinned to
`openrouter/deepseek/deepseek-v4.1-flash-1017` at high reasoning effort (see
`wow-viewer/docs/agent/subagent-protocol.md`). Give each agent a disjoint read/write scope:

| Slice | Deliverable | Writes |
|---|---|---|
| Receipt/symbol audit of active specs | Table of `[x]` tasks failing §9.2 or naming absent symbols | Report file only |
| Link integrity survey | List of broken relative links in active specs and memory bank | Report file only |
| Memory-bank compression proposal | Exact lines to archive from `activeContext.md` / `progress.md` | Report file only |
| Archive candidate classification | List of specs whose tasks are all checked with receipts and whose operator gate passed | Report file only |

The lead reads the reports, decides, and performs all writes. The checker is never the maker.
Never delegate operator-owned runs or real-client proof.

## Procedure

1. **Read the ledger.** Open `wow-viewer/docs/agent/governance.md` → `Cleanup ledger`. Record the
   last reconciliation date for the report.

2. **Classify active specs.** For each spec in `wow-viewer/specs/STATUS.md`, decide:
   - `active` — unimplemented or partially implemented, or operator gate still owed.
   - `archive` — all tasks checked with receipts AND operator gate passed/closed.
   - `needs operator decision` — ambiguous. Leave in place and list in the report.

3. **Archive closed specs.** Use `git mv wow-viewer/specs/<id> wow-viewer/specs/archived/<id>`.
   Repair relative links inside moved files against their **original** targets (resolve target from
   the pre-move path, then compute the new relative path from the post-move file). Update references
   elsewhere from `specs/<id>/` to `specs/archived/<id>/`. Regenerate
   `wow-viewer/specs/archived/README.md`.

4. **Compress the memory bank.**
   - `activeContext.md`: one screen only — live lanes, next bounded action, proof owner, gaps,
     constraints, worktree note. Move everything else to `memory-bank/archive/<date>-*.md`.
   - `progress.md`: newest-first, one compact entry per session or phase, ~60 lines max. Move older
     entries to `memory-bank/archive/<date>-progress-detail.md`.
   - Keep 5-line workstream pointer files that active specs link to; archive only superseded detail.
   - Index every new archive file in `memory-bank/archive/README.md`. Never delete a negative result.

5. **Repair and verify links.** Every relative markdown link in active specs, the memory bank and
   `docs/agent/` must resolve to an existing file. Report unresolved links; do not silently drop them.

6. **Update the registry and ledger.**
   - `specs/STATUS.md`: remove archived rows, keep only active epics/specs, keep a compact
     "operator verification owed" section that links to archived receipts where needed.
   - `docs/agent/governance.md`: `Last reconciliation: <date> (...)`, `Next reconciliation due: <next Monday>`.

7. **Write the report** to
   `wow-viewer/specs/251-epic-viewer-ux-and-code-health/evidence/reconciliation-<date>.md`
   containing: specs audited, tasks un-checked (with reason), specs archived, memory-bank lines moved,
   links repaired, and spec-sync flags. This report is the reconciliation's own receipt (§9.2).

## Verification commands (PowerShell 7)

```powershell
dotnet build I:/parp/parp-tools/wow-viewer/WowViewer.slnx -c Debug
dotnet test I:/parp/parp-tools/wow-viewer/WowViewer.slnx -c Debug
```

Build/test output is not runtime proof. Do not claim visual, FPS, audio or client behaviour here.

## Rules

- Never delete history: archive, don't destroy.
- Never mark a task complete during reconciliation; only un-check or flag.
- Preserve unrelated dirty worktree changes; stage named files only, and only if the operator asked.
- If a spec's state is ambiguous, leave it active and list it under "needs operator decision".
- Do not modify spec `spec.md` / `plan.md` / `tasks.md` content without operator-originated wording (§9.1).
