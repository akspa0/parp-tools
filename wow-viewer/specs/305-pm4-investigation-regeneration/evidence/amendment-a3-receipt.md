# §9.2 Receipt — Spec 305 Amendment A3 (2026-12-05)

**Scope:** Titi-derived decoder refinements for PM4 terrain. Operator-originated wording and corrections recorded verbatim in [`spec.md`](../spec.md).

## 1. Files changed

- `wow-viewer/src/core/WowViewer.Core.IO/PM4Terrain/HybridTerrainHeightResolver.cs` — MPRL step residual bounded to ±1.6 yd per Titi's contact semantics.
- `wow-viewer/tests/WowViewer.Core.Tests/MprlContactFallbackTests.cs` — 2 tests (bounded residual, flat no-contact fallback).
- `spec.md` — Amendment A3 with verbatim operator wording and the explicit correction that MPRL footprints are **ground contact points, not holes**.
- `research.md` — §8f (Titi findings → decoder changes), §8g (MPRL footprints as object bounding boxes hypothesis).
- `evidence/a2-output/` — re-exported with the bounded residual.

## 2. Verification commands and exit status

| Command | Exit | Result |
|---|---:|---|
| `dotnet test ... --filter "FullyQualifiedName~MprlContactFallbackTests\|FullyQualifiedName~Pm4AdtTerrainSeamTests\|FullyQualifiedName~Pm4TerrainFolderExporterTests"` | 0 | 6/6 passed |
| `dotnet run ... pm4-investigation export-folder ...` | 0 | Re-exported 4 tiles (2 patched, 2 inferred) |

## 3. Criterion → real-output evidence

| Criterion | Real output |
|---|---|
| A3.1 MPRL residual bounded | `FallbackResidualIsBoundedToStepHeight` asserts every dense sample stays within `meanContactZ ± 1.6/1.5` yd with an extreme 500 Z contact. |
| A3.2 No hole flagging | No `HoleMask` change was made. Operator correction recorded: MPRL footprints are ground contact points where an object passes through the mesh, not holes. |
| A3.3 Convex polygon / floor cuts | Recorded as open research in `research.md §8f`; Titi is working on it. No fabricated decode. |
| Walkable threshold | `MprrTerrainGrid.SteepNormalZThreshold = 0.6018f` already matches `cos(53°) = 0.601815`; no change needed. |

## 4. Residual / operator-owned

- Convex polygon / floor-cut regeneration remains open pending Titi's result.
- MPRL footprint → M2 bounding-box selection recorded as a hypothesis (§8g), not implemented.
- Live viewer confirmation of the regenerated terrain is operator-owned.
- No runtime, visual or client-authentic claim from this receipt.
