# §9.2 Receipt — Spec 305 Phase 0 / US1 (T001–T014)

**Date:** 2026-12-05
**Scope:** Source and topology receipt for screenshot tile `33_38` and controls `14_50`, `42_49`, `13_28` (FR-001, FR-002, SC-001).

## 1. Files changed

New owned services (`wow-viewer/src/core/WowViewer.Core.IO/PM4Investigation/`):
- `SourceAsset.cs`, `TileWitness.cs`, `AvailabilityMask.cs`, `TileCoordinateMap.cs`
- `SourceResolver.cs`, `TopologyIdentifier.cs`, `SampleDensityReporter.cs`
- `PassCaptureService.cs`, `ReceiptWriter.cs`

CLI (`wow-viewer/tools/inspect/WowViewer.Tool.Inspect/`):
- `Pm4InvestigationCommandSupport.cs` (new)
- `Program.cs` (one `pm4-investigation` switch case)

Tests (`wow-viewer/tests/WowViewer.Core.Tests/`):
- `Pm4InvestigationTests.cs` (new, 11 tests)

Evidence (`wow-viewer/specs/305-pm4-investigation-regeneration/evidence/`):
- `fixture-manifest.json`, `phase0-source-topology-receipt.md`, `phase0-source-topology-receipt.json`

No frozen reader, `WorldScene`, `ViewerApp`, or existing PM4 service was modified. No source file exceeds ~2,000 lines.

## 2. Verification commands and exit status

| Command | Exit | Result |
|---|---:|---|
| `dotnet build wow-viewer/src/core/WowViewer.Core.IO/WowViewer.Core.IO.csproj -c Debug --nologo -v q` | 0 | 0 errors, 62 pre-existing warnings |
| `dotnet build wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug --nologo -v q` | 0 | 0 errors, 14 pre-existing warnings |
| `dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug --no-restore -- pm4-investigation source-topology --root wow-viewer/test_data/development --map development --tile 33_38 --tile 14_50 --tile 42_49 --tile 13_28 --out wow-viewer/specs/305-pm4-investigation-regeneration/evidence` | 0 | Four witnesses published; receipt written |
| `dotnet test wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug --nologo -v q --filter "FullyQualifiedName~Pm4InvestigationTests"` | 0 | 11/11 passed |

## 3. Criterion → real-output evidence

| Criterion | Real output |
|---|---|
| FR-001 source trace, digests, coordinates | [`phase0-source-topology-receipt.md`](phase0-source-topology-receipt.md) lists every source with full SHA-256, byte count, availability, and both file-order and viewer-order coordinates. `33_38` → `(38,33)`; `14_50` → `(50,14)`; `42_49` → `(49,42)`; `13_28` → `(28,13)`. |
| FR-001 camera and layer state | Receipt "Pass state" section records `camera fixed`, `layers base+pm4` for all four passes. |
| FR-001 native and fallback support, mesh counts | `14_50` and `13_28`: `NativeAdtMcnk`, 65,536 triangles, 37,120 native samples. `33_38` and `42_49`: `FallbackLattice`, 1,024 triangles, 545 fallback samples. All four: 262,144 MPRR classification cells. |
| FR-002 independent PM4 Terrain / no frame inspection | New services are offline Core.IO code; no `WorldScene`/`ViewerApp` member was added. Spec 304 T073 live acceptance remains the owner. |
| SC-001 identifies visible terrain or records missing input | `33_38` resolves to `FallbackLattice` with `NativeAdtHeight:development_33_38.adt` in the missing-height mask; `42_49` likewise. No companion was substituted from an alternate root. |
| SC-001 counts match selected topology and hole mask | Native counts match the Spec 304 Phase 4E receipt (37,120 vertices / 65,536 triangles); fallback matches its recorded 1,024 triangles. Hole-mask digest is the companion ADT SHA-256 where present, empty where absent. |
| SC-001 fixed-camera isolated passes | Four independent `Capture` calls with identical camera/layer state; each witness is a separate record in the receipt. |

## 4. Residual / operator-owned

- Live viewer visual confirmation of which surface is drawn at `33_38` remains Spec 304 T073 and operator-owned. This receipt is headless source/topology evidence only.
- The 512×512 MPRR grid is confirmed as classification coverage; whether PM4 carries independent ground Z is US2 and remains open.
- No runtime, FPS, GPU, audible, or real-client claim is made from this receipt.
