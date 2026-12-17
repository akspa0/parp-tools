# wow-viewer Agent Guide

> **Canonical instructions:** [repo-root `AGENTS.md`](../AGENTS.md) is the single source of truth for
> workflows, model routing, safety boundaries and code ownership. Read it first.

## Canonical data paths

- Authentic development corpus: `wow-viewer/test_data/original_development/World/Maps/development`
  (616 `.pm4`, 466 root `.adt`, 333 `_tex0.adt`, 426 `_obj0.adt`), WDL `development.wdl` in that
  directory, minimaps `wow-viewer/test_data/original_development/World/Textures/Minimap`.
- PM4 files are zero-padded two-digit tile names (`development_00_00.pm4`), while the ADT family is
  unpadded for single-digit coordinates (`development_0_0.adt`, `development_0_0_tex0.adt`,
  `development_0_0_obj0.adt`; `development_10_18.adt`). Resolve companions through
  `Pm4CoordinateService.TryGetObj0PathForPm4` / `AdtTileFamilyResolver.Resolve`, never by appending
  to the PM4 stem.
- `wow-viewer/test_data/development` is a derived/generated tree — never use it as the original
  corpus for probes, receipts or comparisons. Binding rule in root `AGENTS.md` §5.

## Quick links

1. [Workspace instructions](../AGENTS.md)
2. [Spec status router](specs/STATUS.md) — active work only
3. [Archived specs index](specs/archived/README.md)
4. [Active context](memory-bank/activeContext.md) — one-screen handoff
5. [Progress ledger](memory-bank/progress.md) — newest-first, compact
6. [Sub-agent protocol](docs/agent/subagent-protocol.md) — OpenRouter DeepSeek delegation
7. [Governance](docs/agent/governance.md) — scope freeze, receipts, weekly reconciliation
8. [Code ownership](docs/agent/code-ownership.md) — library boundaries, god-class freeze, UI standard
9. [Skills catalog](docs/agent/skills-catalog.md) — local skills + skills.sh shortlist
10. [Titi's PM4 reference](https://github.com/T1ti/wowdecomp/blob/t1ti_main/docs/PM4.md) — PM4 naming/semantics authority; hourly check rule in root AGENTS.md
