# Governance — Scope Fidelity, Receipts & Spec Hygiene

Canonical detail for root `AGENTS.md` §9. Owner: Epic 251
(`wow-viewer/specs/251-epic-viewer-ux-and-code-health/spec.md`, item U-02); origin spec
`wow-viewer/specs/archived/224-speckit-governance/spec.md`. These rules are **binding on every
agent and harness**. Violating them is a process failure, not a style choice.

## Scope freeze

- The named spec/task text is the complete implementation contract. Implement exactly what it states.
- Believed omissions or "improvements" are **proposed** as a dated spec amendment and await operator
  approval **before any code is written**. Never self-authorize additional scope.
- Nothing enters a spec document without operator-originated wording or explicit operator approval.
  Discovered fabricated scope is corrected in the same session with a dated operator-correction note.

## Receipts required

A `tasks.md` checkbox may be set to `[x]` only with a receipt (inline or in the owning spec's
`evidence/` directory) containing:

1. Files changed, with paths.
2. Exact verification commands run and their exit status.
3. A criterion→evidence table mapping each spec acceptance criterion to **real output** (real data,
   real client, real file). Build/test output alone never satisfies a criterion naming runtime,
   visual, FPS, audible, or data behavior.

## Write containment

All generated files — captures, exports, builds, datasets, temporaries — are written inside the
repository, a project-managed output root, or an operator-supplied path. Never write to desktops,
drive roots, OS temp directories, or other ad-hoc locations.

## Spec-sync

When implementation diverges from its spec — including when the implementation is "better" — update
the spec in the same change or add a dated amendment note. Code and spec agree at session end.

## Context discipline & reconciliation

- **The code talks for itself.** Fully implemented and operator-closed specs are archived out of the
  active registry; implemented-spec detail is not reloaded into session context.
- Run the `speckit-weekly-reconciliation` skill at the start of each week (or on operator request):
  audit tasks against real code, un-check receipt-less tasks, archive closed specs, compress memory
  banks, repair links, and write a dated report under
  `wow-viewer/specs/251-epic-viewer-ux-and-code-health/evidence/`.
- The monthly `speckit-cleanup` skill remains available for the deeper receipt/symbol audit; the
  weekly skill is the default cadence and supersedes its schedule, not its checks.

## Cleanup ledger

- 2026-12-09 — operator-directed spec correction: 308–311 audited; MPQ-read/index language removed
  from 309/310/311; 310 narrowed to data on hand + terrain only; 308 plan class names corrected.
  Receipt: `wow-viewer/specs/251-epic-viewer-ux-and-code-health/evidence/cleanup-2026-12-09.md`.
- Last reconciliation: 2026-12-05 — harness consolidation: 31 completed specs archived, memory bank
  compressed, weekly cadence adopted. Receipt:
  `wow-viewer/specs/251-epic-viewer-ux-and-code-health/evidence/reconciliation-2026-12-05.md`.
- Previous cleanup: 2026-11-05 — monthly active-registry audit: 46 epic/spec entries audited; 37
  receipt-less or unsupported checks reset; 0 specs archived. Receipt:
  `wow-viewer/specs/251-epic-viewer-ux-and-code-health/evidence/cleanup-2026-11-05.md`.
- Previous: 2026-09-23 — full reconciliation (operator-directed): 137 specs audited against code;
  16 complete, 104 folded, 13 superseded, 4 cold; all archived to `specs/archived/` and replaced by
  Epics 248–254. Receipt: `wow-viewer/specs/archived/reconciliation-2026-09-23/README.md`.
- Next reconciliation due: 2026-12-08 (weekly cadence, Mondays).
