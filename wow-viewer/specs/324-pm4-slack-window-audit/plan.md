# Implementation Plan: Spec 324 — PM4 Slack, Window and MPRR-Z Audit

**Branch**: `324-pm4-slack-window-audit` | **Date**: 2026-12-17 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `specs/324-pm4-slack-window-audit/spec.md`

## Summary

Read-only audit of the 616 development PM4 files to answer the operator's MPRR questions and close
the remaining slack/window gaps: (1) is any constant/reserved field actually carrying signal;
(2) is there any inter-chunk padding or uncovered byte range; (3) does MPRR carry any terrain Z
beyond the liquid height, and is the placement Z reconstructible from MPRL Z + ADT terrain Z;
(4) are the MSUR → MSVI / MSLK / MSVT windows contiguous and back-to-back; (5) does the MSHD
`a`/`b`/`c` multi-tile rectangle hypothesis hold; (6) reconcile our claim ledger with Titi's
*Ruled out* register and 11-item *What is left* list; (7) does MPRR correlate with MCAL/MCLY,
minimap luminance/gradient, MCNR normals or the terrain mesh, and where does MPRR `steep` disagree
with the WDL-derived mesh. **No production reader/writer change; the viewer must not break.**

## Technical Context

**Language/Version**: C# .NET 10 (the probes live in `WowViewer.Tool.Inspect` + `WowViewer.Core.PM4`).

**Primary Dependencies**: `Pm4ResearchReader` / `Pm4ResearchDocument` (`WowViewer.Core.PM4`),
`Pm4ResearchHarnessSupport` (`pm4 research status|validate|run|next|drive|spec`), the existing
probe support classes (`Pm4MshdRectangleSupport`, `Pm4MshdRectangleOriginSupport`,
`Pm4MsurPlacementZSupport`, `Pm4MprrLeafShapeSupport`, `Pm4MslkAdjacencySupport`,
`Pm4MsurTerrainHeightSourceSupport`, `Pm4SteepnessGeneralitySupport`), the ADT readers
(`LkAdtReader`, `AdtTextureReader`, `AdtPlacementReader`), the WDL reader, and the minimap PNGs.

**Storage**: read-only inputs under `wow-viewer/test_data/original_development/World/Maps/development`
(616 PM4 files, 466 root ADTs, 333 `_tex0.adt`, 426 `_obj0.adt`, WDL, minimaps); receipts under
`wow-viewer/specs/324-pm4-slack-window-audit/evidence/` and `wow-viewer/output/pm4-research/`.

**Testing**: `dotnet test` (focused `WowViewer.Core.PM4.Tests` + `WowViewer.Core.Tests`), the
research harness `validate`, and the probe receipts.

**Target Platform**: Windows 11 local.

**Project Type**: C# CLI probes + read-only receipts.

**Performance Goals**: the full 616-file corpus audit completes in bounded time (seconds to a few
minutes); no GPU, no training, no harvest.

**Constraints**: read-only; no production reader/writer change; no new `WorldScene`/`ViewerApp`
members; no source file above ~2,000 lines; Titi's `PM4.md` is the naming/semantics authority;
every negative goes into the Spec 279 `Ruled out` register; every positive needs a §9.2 receipt.

**Scale/Scope**: 616 PM4 files (502 non-empty, 309 with object geometry, 388 with terrain);
7 user stories; 9 functional requirements.

## Operator Intent Check

| Operator words | How this plan addresses it |
|---|---|
| "MPRR data has no Z component (it's probably meant to only be inferred from the MPRL or 'ck24' ... we have the Z for where the object sits, either on top of, or under the terrain mesh)" | US3 tests MPRR leaf fields for any terrain-Z signal and tests MPRL Z + ADT terrain Z vs placement Z (MSUR `0x1C` / MODF `position[1]`), with named rivals. |
| "discern if there isn't hidden MPRR data contained in bands of data in the PM4 that we still haven't detected or decoded yet" | US1 audits every constant/reserved field for variance; US2 audits every uncovered byte range; US3 tests leaf types `0x19`/`0x29`/`0x20` for height. |
| "we should be looking in all the padding or 'slack space' that we consider to be unused or useless data" | US2 compares file size vs chunk-covered bytes and chunk size vs record sum; any uncovered range is reported with offset and length. |
| "we still think there are 'windows' of data, but we never confirmed that was the case" | US4 checks the MSUR → MSVI / MSLK / MSVT window layout on all 309 object files (contiguous, back-to-back, first-use vertex order). |
| "MPRR `steep` is sometimes a few points higher than the WDL-derived mesh and looks more precise" | US7 compares the MPRR steep mask against the WDL-derived steep mask and quantifies the disagreement per tile, with shuffled/wrong-tile controls. |
| "we need to update against Titi's repo" | US6 reconciles the Spec 279 claim ledger with Titi's *Ruled out* register and 11-item *What is left* list; the 2026-12-17 delta is already recorded. |

## Constitution Check

- No new `WorldScene`/`ViewerApp` members: **pass** (read-only probes only).
- No source file above ~2,000 lines: **pass** (new probe support files are small; the harness is
  already split).
- Data operations in C#: **pass** (all probes are C# in `WowViewer.Tool.Inspect` /
  `WowViewer.Core.PM4`).
- Operator owns viewer proof: **pass** (no viewer change; the operator's visual observation is
  input, not a gate).
- Spec Kit first: **pass** (spec → plan → tasks).
- Frozen files untouched: **pass** (readers are read-only; no writer change).
- Read-only research: **pass** (no training, GPU, harvest or capture).

## Project Structure

### Documentation (this feature)

```text
specs/324-pm4-slack-window-audit/
├── spec.md
├── plan.md              # this file
├── research.md          # Phase 0
├── data-model.md        # Phase 1
├── contracts/           # Phase 1
├── quickstart.md        # Phase 1
├── checklists/requirements.md
├── evidence/            # probe receipts
└── tasks.md             # Phase 2 (speckit-tasks)
```

### Source Code (repository root)

```text
wow-viewer/tools/inspect/WowViewer.Tool.Inspect/
├── Pm4SlackFieldAuditSupport.cs        # US1 constant/reserved-field variance
├── Pm4ChunkCoverageSupport.cs          # US2 inter-chunk padding/gap
├── Pm4MprrZSupport.cs                  # US3 MPRR Z + placement-Z reconstruction
├── Pm4MsurWindowSupport.cs             # US4 MSUR → MSVI / MSLK / MSVT window layout
├── Pm4MprrTerrainSignalSupport.cs      # US7 MPRR vs MCAL/MCLY/minimap/normals/mesh
├── Pm4MshdRectangleSupport.cs          # US5 (existing)
├── Pm4MshdRectangleOriginSupport.cs    # US5 (existing)
└── Program.cs                          # command registration

wow-viewer/src/core/WowViewer.Core.PM4/
└── (read-only models/analyzers as needed; no production reader change)

wow-viewer/specs/279-decode-pm4-format/evidence/
└── research-manifest.json              # register the new probes
```

**Structure Decision**: the probes are thin C# CLI support classes in `WowViewer.Tool.Inspect`,
registered in the Spec 279 research manifest; the receipts live in the owning spec's `evidence/`.
No production reader/writer is changed.

## Roadmap (phases → tasks land via speckit-tasks)

1. **Phase 0 — Research**: read Titi's 2026-12-17 delta and the Spec 279 claim ledger; inventory
   the existing probes and the corpus; confirm the 616-file corpus path and the companion ADT/WDL/
   minimap inputs.
2. **Phase 1 — Design**: define the five new probe contracts (SlackFieldAudit, ChunkCoverageReport,
   MprrZReport, WindowLayoutReport, MprrTerrainSignalReport) and the claim reconciliation table.
3. **Phase 2 — Implementation**: add the probe support classes + command registration; register
   the probes in the research manifest; add focused tests.
4. **Phase 3 — Run**: run the probes over the 616-file corpus; write the receipts; record every
   negative in the Spec 279 `Ruled out` register; update the claim ledger for positives.
5. **Phase 4 — Reconcile**: produce the US6 reconciliation table; update `specs/STATUS.md` and the
   memory bank.

## Dependencies / Risks

- **Corpus path risk**: the authentic corpus is `wow-viewer/test_data/original_development/World/Maps/development`
  (616 PM4 files, 466 root ADTs, 333 `_tex0.adt`, 426 `_obj0.adt`); `test_data/development` is a
  derived tree and is never the original corpus. The split companions carry MCLY/MCAL (`_tex0`) and
  MDDF/MODF (`_obj0`); the root ADT carries MCVT/MCNR only.
- **Companion-data risk**: US3/US7 need the companion ADT, WDL and minimap for the same tiles;
  tiles without a companion ADT are reported as `no-companion-adt`, not silently dropped.
- **Control risk**: every positive needs a shuffled/wrong-tile control; a correlation without a
  control is not a claim.
- **Duplicate-probe risk**: Spec 306 T007–T009 already closed MPRR `+0x06/+0x07`; do not re-run
  that probe. US6 checks the *Ruled out* register before any new probe.
- **Viewer risk**: none (no viewer change).
