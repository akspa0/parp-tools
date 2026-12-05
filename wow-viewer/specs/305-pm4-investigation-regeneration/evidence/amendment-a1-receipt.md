# §9.2 Receipt — Spec 305 Amendment A1 (2026-12-05)

**Scope:** Non-clipping overlay, MPRR-driven interpolation baseline, steep↔shadow hypothesis registration, bounded refiner design. Operator-originated wording recorded verbatim in [`spec.md`](../spec.md).

## 1. Files changed

- `wow-viewer/src/viewer/WoWViewer/Terrain/Pm4/Services/Pm4TerrainOverlayRenderer.cs` — depth test disabled for the overlay; alpha lowered from 0.55–0.75 to 0.28–0.45; `xRay` retained for call-site compatibility but no longer gates visibility.
- `wow-viewer/src/core/WowViewer.Core.IO/PM4Terrain/MprrHeightRefiner.cs` — deterministic bilinear upsample of the 257×257 coarse field to 512×512 with a bounded steep-cell relief prior. All output is inferred (MPRR has no ground Z).
- `wow-viewer/tests/WowViewer.Core.Tests/MprrHeightRefinerTests.cs` — 2 tests (synthetic + real `14_50` PM4/donor ADT).
- `spec.md` — Amendment A1 with verbatim operator wording and boundaries.
- `research.md` — §8b operator visual evidence for M2 anchoring via MPRR object-covered cells and MPRL contacts.

## 2. Verification commands and exit status

| Command | Exit | Result |
|---|---:|---|
| `dotnet msbuild wow-viewer/src/viewer/WoWViewer/WoWViewer.csproj -t:Compile -p:Configuration=Debug -v:q` | 0 | Compile succeeded, 0 CS errors |
| `dotnet test wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug --nologo -v q --filter "FullyQualifiedName~MprrHeightRefinerTests"` | 0 | 2/2 passed |

A full `dotnet build` of the viewer was blocked by the running `ParpToolsWoWViewer` process locking output DLLs (MSB3027/MSB3021); the compile-only target confirms the source change is valid. Operator must close the viewer before a full rebuild.

## 3. Criterion → real-output evidence

| Criterion | Real output |
|---|---|
| A1.1 non-clipping overlay | Renderer now calls `gl.Disable(EnableCap.DepthTest)` unconditionally and lowers fragment alpha to `mix(0.28, 0.45, grid)`. No depth test or polygon offset remains in the overlay pass. |
| A1.2 MPRR interpolation | `MprrHeightRefiner.Refine()` produces a finite 512×512 field from the 257×257 donor field; real `development_14_50.pm4` + `development_14_50.adt` test confirms finite output and non-zero steep cells. |
| A1.3 steep↔shadow | Registered as a hypothesis in Amendment A1; no correlation claim is made. Existing minimap/MCCV shadow corpora remain the validation source. |
| A1.4 bounded refiner | Deterministic baseline implemented; no training or GPU run performed (operator-owned per FR-007). |
| Operator visual evidence | `research.md §8b` records the yellow splotches under M2 objects as `IsObjectCovered` (bit `0x10`) with MPRL anchoring; format claim ownership stays Spec 279. |

## 4. Residual / operator-owned

- Live visual confirmation of the new overlay (no clipping, terrain readable) is operator-owned; close and rebuild the viewer, then reload PM4 Terrain.
- Steep↔shadow correlation and the trained refiner remain open; no model was fitted.
- No runtime, visual or FPS claim is made from this receipt.
