# Specification Quality Checklist: PM4, WL\*, and LIT Forensic Decode, Rendering & WoWEdit Weld/Unweld

**Purpose**: Validate Spec 304 specification, design, and governance readiness before Phase 0/1 execution.
**Created**: 2026-12-04
**Feature**: [`spec.md`](../spec.md)

## Content Quality

- [x] No hardcoded machine-local drive/client/user home path literals in any Spec 304 document
- [x] Focused on testable user/developer value across five clear workstreams (PM4/PD4 forensics & viewer decode, WL\* alignment & WoWEdit Weld/Unweld, LIT fidelity & atmosphere rendering, `0.5.3.3368 WoWClient.exe` REA/Ghidra binary audit & dead-code archaeology, and weak-signal `±2.778`/`33.333×` & multi-chunk map-residue forensics)
- [x] Real-corpus baseline figures strictly separated from unresolved Phase 0 / REA / residue hypotheses (`Exp M1..W1`, `Exp A1..A7`, `Exp R1..R6`) with zero fabricated semantics
- [x] All mandatory sections (`User Scenarios & Testing`, `Requirements`, `Success Criteria`, `Assumptions`) completed

## Requirement Completeness

- [x] Zero `[NEEDS CLARIFICATION]` markers remain in `spec.md` (optional WoWEdit screenshot and runtime `0.5.3.3368` exe path are noted cleanly in Assumptions)
- [x] Functional requirements (`FR-001`..`FR-037`) are testable and map cleanly to Tasks `T001`..`T063` (including `FR-037` documentation attribution hygiene)
- [x] Success criteria (`SC-001`..`SC-009`) distinguish automated build/unit/corpus/REA verification (`SC-001`..`SC-006`, `SC-008`, `SC-009`) from operator-owned live runtime visual signoff (`SC-007`, `T062`)
- [x] Edge cases identified for zero-byte PM4s, missing cross-tile targets, PD4 v48, empty/rotated/v0-v2 `WL*` files, `block2Count > 0`, `areatest.lit`, negative `FogStartScalar`, unpopulated Group `3`, REA `0.5.3` indirect/vtable calls, post-Alpha float32 ULP loss at high `|Z|`, and split `_obj0`/`_tex0` ADTs

## Architecture & Governance Compliance (`AGENTS.md §4, §9, §10, §11`)

- [x] Working MPQ/CASC/ADT/WMO/M2/MDX readers and `AlphaWdtWriter.cs` explicitly preserved untouched (any `0.5.3` REA finding requires explicit operator approval via `T053`)
- [x] `gillijimproject_refactor/` explicitly kept read-only
- [x] Live REA MCP `Ghidra 12.1.2` native decompiler availability verified via `rea:binary_session`; Evidence ID / `export_evidence_bundle` / `close_binary` discipline specified
- [x] God-class freeze respected: zero new members in `WorldScene` or `ViewerApp`; `TerrainWeakSignalRestoreService.cs` (`1,897` lines) protected below `2,000` lines by isolating US5 into `MapResidueScanner` + sibling `MapResidueWorkbenchService`
- [x] UI changes constrained to `SharedUiWidgets` + `wow-viewer/eng/ui/ui-controls.json` + `Verify-UiReference.ps1`
- [x] `§9.2` receipt gates and Phase 0 negative controls explicitly specified prior to implementation

## Notes

- Spec 304 is ready for operator review and approval to start Phase 0 (`T001`–`T006` + `T044`–`T051` + `T054`–`T056`).
