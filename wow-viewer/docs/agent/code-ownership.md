# Code Ownership & Architectural Boundaries

Canonical detail for root `AGENTS.md` §4, §10 and §11.

## Core library first

- Shared data models: `wow-viewer/src/core/WowViewer.Core/`
- Shared format I/O: `wow-viewer/src/core/WowViewer.Core.IO/`
- Runtime/M2/world contracts: `wow-viewer/src/core/WowViewer.Core.Runtime/`
- PM4 algorithms: `wow-viewer/src/core/WowViewer.Core.PM4/`
- Editor contracts & operations: `wow-viewer/src/core/WowViewer.Core.Editor/`
- Viewer shell and rendering: `wow-viewer/src/viewer/WoWViewer/`
- CLI tools (thin wrappers only): `wow-viewer/tools/`
- C# tests: `wow-viewer/tests/`
- Python ML/data tooling: `wow-viewer/data-harvester/`

## Do not touch working format readers

- Do NOT modify or break existing MPQ readers (`MpqArchiveCatalog.cs`, `NativeMpqService.cs`), ADT
  readers, WMO readers, or M2/MDX readers unless explicitly instructed by the operator for a verified
  format bug.
- `gillijimproject_refactor/` is read-only reference code unless explicitly requested by the user for
  a bounded legacy fix.
- `AlphaWdtWriter.cs` remains frozen unless a proven compatibility regression requires reopening.

## Layer new tooling above proven base tooling

- When building new generators, inspectors, experiments, game-mode slices, or SpecKit features on top
  of existing renderer/editor/format behavior, preserve the existing base implementation by default
  even when new evidence suggests it may be incomplete or disagree with synthetic output.
- Prefer opt-in adapters, writer modes, probes, manifests, and regression tests for new tooling. Do
  not change shared renderer, camera, terrain-loading, editor, or format-reader behavior merely to
  make new tooling pass.
- If the base implementation itself appears wrong, open or route to a separate explicit spec with
  evidence and user approval. Treat future player-model camera/game-mode work as a new layer beside
  the editor tooling, not as an implicit rewrite of the current editor base.
- Maintain clear separation: keep UI out of core libraries. Maintain the Alpha vs Standard terrain
  adapter separation.

## Source decomposition — god-class freeze (Spec 228)

Owner: Epic 251 item U-01. Measured 2026-09-27 after Spec 255 W0–W7: `WorldScene.cs` 4,922 lines;
whole `ViewerApp` partial class 2,512 lines in 6 files. The `ViewerApp_*` partial-class split FAILED
to contain growth: partial classes share one state space, so every session still loads ~33k lines of
god-class context. Binding rules:

- **No new members in `WorldScene` or `ViewerApp`.** New features live in owned service classes that
  receive state via constructors/parameters — never in a new `ViewerApp_*.cs` partial file.
- **File budget:** no source file grows past ~2,000 lines; a change that would exceed it splits the
  file in the same change or opens a spec task for the split.
- **Extraction pattern:** move a cohesive feature (state + methods) into a service class; the
  god-class keeps one field + delegation; extracted classes never reach back into god-class internals.
- Extraction is behavior-preserving; receipts apply to every extraction phase.

## UI standardization (Spec 227; owner Epic 251 U-10–U-19)

- Every sidebar/workbench surface uses the `SharedUiWidgets` primitives — no bespoke section styling.
  A styling mismatch (e.g., Archaeology) is a defect, not a theme.
- Every data surface has exactly one authoritative home (Spec 223 FR-3); the UI re-audit inventory
  v2 under `wow-viewer/specs/archived/227-ui-reaudit/` is the enforcement artifact.
- New UI features must register a row in the inventory (Spec 223 FR-9) AND follow the god-class
  freeze in the same change.
