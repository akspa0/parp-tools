# §9.2 Receipt — Amendment A2 chunk seam fix (2026-12-05)

**Operator feedback:** "The chunks need to all connect to their adjacent chunks, or else we have this issue where the terrain mesh isn't one contiguous mesh plane, and end up with separate chunks that act independently of the other chunks, which is wrong."

## 1. Root cause

`Pm4AdtTerrainExporter` wrote `BaseHeight = heights[0]` (the first MCVT value) while MCVT stores offsets **relative** to `BaseHeight` (MCNK header +0x6C). Every chunk therefore received its own arbitrary Z datum, so adjacent chunks did not share edge elevations and rendered as isolated islands.

## 2. Files changed

- `wow-viewer/src/core/WowViewer.Core.IO/PM4Terrain/Pm4AdtTerrainExporter.cs` — donor chunks now keep the donor's `BaseHeight` with relative MCVT offsets; fallback chunks rebase the dense absolute-Z field onto a single per-chunk datum (`BaseHeight = heights[0]`, `Heights[i] = heights[i] − baseHeight`). `PosZ` matches `BaseHeight`.
- `wow-viewer/tests/WowViewer.Core.Tests/Pm4AdtTerrainSeamTests.cs` — 3 seam regression tests (donor-patched `14_50`, inferred `33_38`, and the committed `a2-output/` folder).
- `evidence/a2-output/` — regenerated with the fixed exporter after the seam fix (2 patched, 2 inferred). Binaries are gitignored; manifests are tracked.

## 3. Verification commands and exit status

| Command | Exit | Result |
|---|---:|---|
| `dotnet test wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug --nologo -v q --filter "FullyQualifiedName~Pm4AdtTerrainSeamTests"` | 0 | 3/3 passed |
| `dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug --no-restore -- pm4-investigation export-folder --pm4-dir .../a2-input --out .../a2-output --map development --donor-dir .../development --wdl .../development.wdl` | 0 | Re-ran export after fix: 4 tiles (2 patched, 2 inferred) |

## 4. Criterion → real-output evidence

| Criterion | Real output |
|---|---|
| Adjacent chunks share edge elevations | Test walks all 15×16 horizontal seams × 9 outer-grid rows (2,160 seams) on real `14_50` and `33_38` exports; `abs(leftEdge − rightEdge) <= 0.01` yd. |
| Donor seams preserved, not introduced | Exported edge elevations match the donor's authored edge elevations within 0.01 yd. The donor's own ~0.028 yd authored seam is retained, not amplified. |
| Inferred tiles contiguous | `33_38` (no donor) passes the same seam test, proving the dense-field rebase produces one contiguous plane. |
| Committed folder verified | `CommittedRegenerationFolderHasContiguousSeams` walks all four ADTs in `a2-output/` after the re-export; patched tiles match donor seams, inferred tiles are within 0.01 yd. |

## 5. Residual / operator-owned

- Vertical seams (cx fixed, cy adjacent) are not covered by this test; the same rebase logic applies, but explicit coverage is a follow-up.
- Live viewer confirmation of the contiguous mesh is operator-owned; reload the regenerated folder after rebuilding.
- No runtime, visual or FPS claim is made from this receipt.
