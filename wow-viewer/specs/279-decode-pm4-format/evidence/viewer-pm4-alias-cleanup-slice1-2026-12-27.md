# Viewer PM4 Bounded Cleanup — Slice 1 (2026-12-27)

**Scope:** operator-approved bounded slice 1 — add authoritative Titi-named aliases on core MSUR
models and replace "Unk"/unproven labels in viewer UI/reports, keeping legacy keys intact.
**Authority check:** Titi `PM4.md` upstream re-fetched at task start, SHA-256 unchanged
(`620D8E17…4C65`, 165,397 bytes) — [check record](titi-upstream-check-2026-12-27b.md).

## What changed

| File | Change |
|---|---|
| [`Pm4ResearchChunkModels.cs`](../../../src/core/WowViewer.Core.PM4/Models/Pm4ResearchChunkModels.cs:89) | Added `SurfaceClass` (→ `GroupKey`, MSUR+0x00), `MslkIndexCount` (→ `AttributeMask`, +0x02), `MslkFirstIndex` (→ `_0x18`, +0x18), `IsWmoSurface`, `IsUnderLiquidSurface`, `IsM2Surface` on `Pm4MsurEntry`. All legacy names preserved. |
| [`Pm4MatchingModels.cs`](../../../src/core/WowViewer.Core.PM4/Matching/Pm4MatchingModels.cs:86) | Added the same authoritative aliases + `PlacementZ` on `Pm4ObjectSegmentSurface`. |
| [`Pm4SemanticLabels.cs`](../../../src/viewer/WoWViewer/Terrain/Pm4/Pm4SemanticLabels.cs:17) | Surface class labels now use Titi's `0x01 = MOGP 0x8000`, `0x02 = exterior`, `0x04 = under-liquid (0x1C = liquid surface)`; `Unk` → `Unclassified`; MSLK `0x08` corrected from "Target Higher (>0.5 yd)" to "Height Step (>2/3 yd at portal)" and `0x10` from "WMO-Only (Open)" to "Destructible Building (MDSF)". |
| [`Pm4TerrainWeakSignalPanel.cs`](../../../src/viewer/WoWViewer/Terrain/Pm4/UI/Pm4TerrainWeakSignalPanel.cs:11) | Removed "unproven floor-band hypothesis" framing; panel described as visualization windows around a Z datum (MPRL / MPRR liquid / tile min Z / manual), presets are display gains, not decoded PM4 constants. |
| [`Pm4OverlayScene.Reports.cs`](../../../src/viewer/WoWViewer/Terrain/Pm4/Pm4OverlayScene.Reports.cs:1858) | Replaced stale "unmeasured; 9 values corpus-wide", "lowest/standard/upper floor", "angled/roof", "interior/exterior WMO solids" legend text with Titi's authoritative class decoder and explicit "placement-Z exponent band (not a semantic class)" wording. |
| [`Pm4MsurAuthoritativeAliasesTests.cs`](../../../tests/WowViewer.Core.PM4.Tests/Pm4MsurAuthoritativeAliasesTests.cs:7) | 2 new tests proving aliases forward to legacy fields and classification bits match Titi. |
| [`Pm4IdentityAndLeafTreeTests.cs`](../../../tests/WowViewer.Core.Tests/Pm4IdentityAndLeafTreeTests.cs:15) | Updated 4 stale label expectations to Titi's vocabulary (3 pre-existing failures resolved). |

**Deliberately untouched:** `Ck24` / `MscnRefIndex` / `AttributeMask` identity, cache, UI selection
and JSON keys; Spec 279's unknown/claim register and research probes. Those belong to a separate
migration slice with operator visual proof (§9.2).

## Commands and exit status

| Command | Exit | Result |
|---|---:|---|
| `dotnet build I:/parp/parp-tools/wow-viewer/WowViewer.slnx -c Debug` | 0 | 0 errors |
| `dotnet test .../WowViewer.Core.PM4.Tests.csproj -c Debug --filter "FullyQualifiedName~Pm4MsurAuthoritativeAliasesTests"` | 0 | **2/2 passed** |
| `dotnet test .../WowViewer.Core.Tests.csproj -c Debug --filter "FullyQualifiedName~Pm4IdentityAndLeafTreeTests"` | 0 | **5/5 passed** (was 2/5) |

No runtime, visual, or real-client proof is claimed from compilation and unit tests.
