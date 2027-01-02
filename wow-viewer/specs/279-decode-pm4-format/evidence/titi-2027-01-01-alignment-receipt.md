# Titi 2027-01-01 Upstream Alignment — Implementation Receipt

Date: 2027-01-01. Authority: [`.secrets/from_Titi/PM4.md`](../../../../.secrets/from_Titi/PM4.md) (`8A18B4E4…E1B2D4`), delta [`titi-upstream-delta-2027-01-01.md`](titi-upstream-delta-2027-01-01.md). Discord screenshot ("cells are bit flags", `0x01` every cell / `0x02` walkable / `0x04` steep / `0x08` deep liquid / `0x10` closed / `0x20` M2 under deep liquid; "0x20 is water with an obstacle in it, where the cell stays open. 0x10 is the closed version") is **already incorporated** in the upstream doc's `PATHCELL_FLAGS` section with full counts; no new fact beyond upstream.

## Files changed

| File | Change |
|---|---|
| [`Pm4MasteringModels.cs`](../../../src/core/WowViewer.Core.PM4/Mastering/Pm4MasteringModels.cs:15) | `Pm4MasteringVersion.Pm4Version` `0x30` → **`0x3010`**; `Pd4Version` stays `0x30` (high byte of PM4's word). Mastered PM4s previously emitted the PD4 MVER. |
| [`Pm4MprrQuadtreeBuilder.cs`](../../../src/core/WowViewer.Core.PM4/Mastering/Pm4MprrQuadtreeBuilder.cs:72) | Added `PathCellFlag*` constants (`0x01`..`0x20`) and `DescribePathCellFlags(byte)`; legacy `Type*` constants expressed as flag combinations; hole/impassable chunk under deep liquid now emits `0x19` (`0x08 + 0x10`) before WMO/M2 cover checks (size 1 and all-hole/all-deep size 2). |
| [`Pm4ResearchChunkModels.cs`](../../../src/core/WowViewer.Core.PM4/Models/Pm4ResearchChunkModels.cs:41) | Added `SMPathRef` aliases on `Pm4MslkEntry` (`RefTileId`, `RefSurfaceIndex`, `RefType`, `IsSurfaceRef`) and `Pm4MprlEntry` (`RefTileId`, `RefSurfaceIndex`, `RefType`, `EdgeIndex30`, `EdgeType`, `IsInteriorContact`); legacy fields intact; updated XML docs and five `Pm4TerminologyCatalog` entries. |
| [`Pm4VersionFormatter.cs`](../../../src/core/WowViewer.Core.PM4/Services/Pm4VersionFormatter.cs:6) | Remarks: `0x30` is the high byte of PM4's `0x3010`, no longer "undecoded". |
| [`Pm4SemanticLabels.cs`](../../../src/viewer/WoWViewer/Terrain/Pm4/Pm4SemanticLabels.cs:7) | `PATHCELL_FLAGS` leaf descriptions (`0x11` closed, `0x19` deep liquid + closed/hole/WMO, `0x29` deep liquid + M2 obstacle staying open), `PATHSURFACE_FLAGS` (`0x01` MOGP 0x8000 counts as outdoors inferred, `0x04` WMO-liquid-only), MSLK `0x08`/`0x10` bit rules. |
| [`MainMenuBarService.Content.cs`](../../../src/viewer/WoWViewer/Workbench/Services/MainMenu/MainMenuBarService.Content.cs:150) | In-app manual: `SMPathRef` u30+u2 (PD4 tile `0xFFFFFFFF`), `PATHCELL_FLAGS` vs `PATHSURFACE_FLAGS`, MSLK bit rules, MVER `0x3010`/`0x30`, PD4 chunk order, classic view. |
| [`pm4-pd4-draft.md`](../../../docs/wowdev-wiki/pm4-pd4-draft.md:3) | Dated 2027-01-01 note + updated MVER/PD4, MSUR, MSLK, MPRR, MPRL, flag tables; historical receipts preserved. |
| [`Pm4Titi20270101AlignmentTests.cs`](../../../tests/WowViewer.Core.PM4.Tests/Pm4Titi20270101AlignmentTests.cs:1) | New focused tests: MVER constants, `DescribePathCellFlags` for all six leaf types, hole- and impassable-chunk-under-deep-liquid → `0x19`, `SMPathRef` alias decomposition. |
| [`Pm4MasteringRoundTripTests.cs`](../../../tests/WowViewer.Core.PM4.Tests/Pm4MasteringRoundTripTests.cs:18) | Stale PM4 MVER assertion `0x30` → `0x3010`. |
| [`Pm4IdentityAndLeafTreeTests.cs`](../../../tests/WowViewer.Core.Tests/Pm4IdentityAndLeafTreeTests.cs:14) | Updated stale label expectations + `SemanticLabels_PathCellFlagsDescribeBitSemantics`. |

## Commands & exit status

| Command | Exit | Result |
|---|---:|---|
| `dotnet build I:/parp/parp-tools/wow-viewer/WowViewer.slnx -c Debug` | 0 | 0 errors, 20 warnings (pre-existing) |
| `dotnet test I:/parp/parp-tools/wow-viewer/tests/WowViewer.Core.PM4.Tests/WowViewer.Core.PM4.Tests.csproj -c Debug` | 0 | **587 passed**, 0 failed, 0 skipped |
| `dotnet test I:/parp/parp-tools/wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab.Tests/WowViewer.Tool.MinimapLab.Tests.csproj -c Debug` | 0 | **257 passed**, 0 failed, 0 skipped |
| `dotnet test I:/parp/parp-tools/wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug --filter "FullyQualifiedName~Pm4IdentityAndLeafTreeTests"` | 0 | **6 passed**, 0 failed |
| `dotnet test I:/parp/parp-tools/wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug` | 1 | 2,510 passed, 1 skipped, **15 pre-existing unrelated failures** (none PM4-related) |

## Criterion → evidence

| Criterion | Evidence |
|---|---|
| Upstream fetched, diffed, snapshotted before reliance | `PM4-upstream-2027-01-01.md`, `PM4-odd-cases-upstream-2027-01-01.md`, `PM4-delta-2027-01-01.diff`, `PM4-odd-cases-delta-2027-01-01.diff`, `titi-upstream-delta-2027-01-01.md`; `.secrets/from_Titi/` synced |
| Discord screenshot reconciled | `titi-upstream-delta-2027-01-01.md` §3 — already in upstream `PATHCELL_FLAGS`; viewer labels and builder now match |
| PM4 MVER correct | `Pm4MasteringVersion.Pm4Version == 0x3010`, `Pd4Version == 0x30`; `Pm4Titi20270101AlignmentTests` + `Pm4MasteringRoundTripTests` pass |
| `PATHCELL_FLAGS` bit semantics + hole-under-liquid `0x19` | `PathCellFlag*` constants, `DescribePathCellFlags`, `ClassifySquare` fix, focused tests pass |
| `SMPathRef` naming without binary change | Aliases on `Pm4MslkEntry`/`Pm4MprlEntry`; binary writer already emitted `0xFFFF0000 | y<<8 | x`, `u30 | u2=2`, `i30 | u2=0` |
| Viewer/docs aligned | `Pm4SemanticLabels`, `MainMenuBarService.Content`, `pm4-pd4-draft.md`; `Pm4IdentityAndLeafTreeTests` 6/6 |

## Proof gap / operator-owned

No runtime, visual, FPS, audio or real-client proof from compilation or unit tests. The MVER `0x3010` fix changes mastered PM4 output; operator-owned re-run of `master-pm4 --client-root H:\CLIENTS\Vanilla\0.x\0_5_3_3368\World of Warcraft --all-maps --pm4-version 1.0` is needed to check whether generated 0.5.3 PM4s now validate and produce non-trivial `MPRR` (Spec 330 paused finding).
