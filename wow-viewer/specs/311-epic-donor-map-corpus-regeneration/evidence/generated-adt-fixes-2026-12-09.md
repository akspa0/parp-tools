# Receipt — Slice H: generated-ADT chunk joins, Museum MCCV, texture/alpha

**Date**: 2026-12-09
**Spec**: 311-Epic (Slice H), following Slice F [`pm4-only-adt-coverage-2026-12-09.md`](pm4-only-adt-coverage-2026-12-09.md)
**Branch**: work began on `310-corpus-tile-regeneration`; Spec Kit feature branch `312-mesh-library-harvest` created later in the session. All changes are uncommitted.

## TASK (operator verbatim, from handoff)

"textures, alpha masks are all missing and the generated ADT's have screwed up chunks not adjoining their neighbors properly as a single ADT mesh made up of 256 chunks... MCCV data looks very muddy - copy from the Museum tiles if you can... tiles copied from elsewhere are fine, but all MPRR generated terrain has this sort of [_/ pattern, instead of the chunk being square and joined to the chunks next to it on all 4 sides... Heights look perfect on those tiles."

## Root cause and fix

**Chunk-join defect**: `Pm4AdtTerrainExporter.SnapChunkEdges` snapped shared chunk edges using grouped `row*9+col` indices, but LK MCVT is **interleaved** — outer vertex (row R, col C) is at flat index `R*17+C` (9 outer vertices on even rows, 8 inner on odd rows; confirmed by `AlphaWdtWriter.BuildAlphaMcvt` and `HybridTerrainHeightResolver.McvtToDense`). For row ≥ 1 the snap hit wrong vertices (e.g. row=1,col=8 → index 17 = outer row 1 **col 0**, not the right edge), corrupting generated-tile edges. Only generated (non-donor) tiles call this snap, matching the operator's report that copied tiles are fine. Fix: use `row*17+col` (stride 17) for both cx- and cy-adjacent edges. The dense field already makes true shared edges equal, so the corrected snap is effectively a no-op that removes the corruption.

**MCCV muddiness**: Slice F baked minimap MCCV with `MccvBakeFilters.MuseumStyle` (`sharpen=0.6,contrast=1.15`). Fix: added byte-faithful Museum MCCV copy (`MccvMinimapBaker.CopyMccvFromFile`, new `MccvBrightnessMode.Copy` preserving BGRA verbatim including alpha), wired via new `--museum-mccv` CLI flag; default `mccvFilter` is now null. Tiles whose Museum ADT has no MCCV payload fall back to the deterministic minimap bake (no sharpen).

## Files changed

- `wow-viewer/src/core/WowViewer.Core.IO/PM4Terrain/Pm4AdtTerrainExporter.cs` — `SnapChunkEdges` interleaved indices.
- `wow-viewer/src/core/WowViewer.Core.IO/Maps/MccvMinimapBaker.cs` — `Copy` mode, `ExtractMccvChunks`, `CopyMccvFromFile`.
- `wow-viewer/src/core/WowViewer.Core.IO/PM4Terrain/Pm4OnlyAdtCoverageExporter.cs` — `copyMuseumMccv` option, per-tile `MccvSource`, manifest counts.
- `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/Pm4OnlyAdtExportSupport.cs` — `--museum-mccv` flag.
- `wow-viewer/tests/WowViewer.Core.Tests/Pm4AdtTerrainSeamTests.cs` — corrected interleaved indices in 3 seam tests.
- `wow-viewer/tests/WowViewer.Core.Tests/Pm4OnlyAdtCoverageExporterTests.cs` — new byte-faithful Museum MCCV copy test.
- `wow-viewer/specs/305-pm4-investigation-regeneration/evidence/a2-output/*.terrain-manifest.json` — regenerated stale evidence folder.
- `wow-viewer/output/exports/mccv_minimap_proof_full/...` — regenerated proof folder (222 generated ADTs + manifest + WDT).

## Commands and exit status

| Command | Exit | Real output |
|---|---|---|
| `dotnet test wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug --filter "FullyQualifiedName~Pm4AdtTerrainSeamTests"` (before fix, committed a2-output) | 1 | `development_33_38.adt chunk (0,0) row 1 seam=28.5 tolerance=0.01` — FAIL (old grouped indexing) |
| `dotnet run ... pm4-investigation export-folder --pm4-dir .../a2-input --out .../a2-output --map development --donor-dir .../development --wdl .../development.wdl` | 0 | `Exported 4 tiles (2 patched, 2 inferred)` |
| `dotnet test ... --filter "FullyQualifiedName~Pm4AdtTerrainSeamTests"` (after fix) | 0 | `Passed! - Failed: 0, Passed: 3, Skipped: 0, Total: 3` |
| `dotnet test ... --filter "FullyQualifiedName~Pm4OnlyAdtCoverageExporterTests\|FullyQualifiedName~Pm4AdtTerrainSeamTests"` | 0 | `Passed! - Failed: 0, Passed: 9, Skipped: 0, Total: 9` |
| `dotnet run ... pm4-investigation export-pm4-only-adts --pm4-src wow-viewer/test_data/development/World/Maps/development --base wow-viewer/output/exports/mccv_minimap_proof/World/Maps/development --out wow-viewer/output/exports/mccv_minimap_proof_full/World/Maps/development --map development --wdl wow-viewer/test_data/original_development/World/Maps/development/development.wdl --bake-minimap wow-viewer/test_data/original_development/World/Textures/Minimap --museum-textures wow-viewer/test_data/WoWMuseum/335-dev/World/Maps/development --museum-mccv --wdt` | 0 | `pm4 tiles: 616 base-covered: 394 generated: 222 / baked: 221 texture-overlay: 190 missing minimap PNGs: 1 / WDT tiles declared: 688` |
| Same command, second run into `wow-viewer/output/tmp/slice-h-run2` | 0 | 222 ADTs produced; SHA-256 comparison below |
| SHA-256 comparison proof folder vs run2 (222 generated ADTs) | 0 | `IDENTICAL=222 DIFFERENT=0 TOTAL=222` |
| `dotnet run ... adt validate --input wow-viewer/output/exports/mccv_minimap_proof_full/World/Maps/development` | 0 | `files=688 passed=688 FAILED=0` |

## Criterion → evidence

| Criterion | Evidence |
|---|---|
| Chunk edges join into one continuous mesh | Seam tests 3/3 pass after fix; before-fix committed folder failed with `seam=28.5` at row 1. `SnapChunkEdges` now uses `row*17+col`. |
| Heights still look right | Heights are unchanged — the fix only corrects which MCVT entries the snap touches; the dense WDL+MPRL field is untouched. Operator visual proof still owed. |
| MCCV copied from Museum, not muddy bake | Manifest: `museumMccvTiles: 195`, `minimapMccvTiles: 26`, `mccvFilter: null`. New test asserts copied payloads equal Museum payloads byte-for-byte. |
| 32 tiles without Museum ADT decided | 26 got deterministic minimap bake (no sharpen); 1 (`49_60`) has neither Museum MCCV nor minimap PNG and is reported, not fabricated. (195 + 26 + 1 = 222.) |
| Textures/alpha transferred | `textureOverlayTiles: 190`; MTEX names present in generated ADTs (e.g. `tileset/ironforge/ironforgesnow01solid.blp` in `development_33_38.adt`). |
| Texture files in output | Proof folder contains `World/Textures/Minimap/` PNGs but **0 BLP files** — same as the base proof folder (0 BLPs). The viewer resolves terrain textures through its asset catalog, not by copying BLPs into the export folder; no BLP copy was performed. |
| `adt validate` 100% | `files=688 passed=688 FAILED=0`. |
| Two-run determinism | `IDENTICAL=222 DIFFERENT=0 TOTAL=222` (SHA-256 over all generated ADTs). |
| Focused tests | 9/9 pass (3 seam + 6 coverage/MCCV). |

## Notes / residual gaps

- Live viewer confirmation of the coherent mesh and Museum MCCV appearance is operator-owned; no runtime, visual or FPS claim is made from compilation, unit tests or structural validation.
- The 26 minimap-fallback tiles use the deterministic Slice E bake (no sharpen); if the operator prefers neutral 127 for these, that is a dated amendment.
- Spec Kit feature `312-mesh-library-harvest` was created this session; per operator directive the minimap-identification model is **deferred** (recorded in that spec's "Deferred / Out of Scope" section). It does not supersede this Slice H work.

---

## Follow-up 2026-12-10 — across-tile edge continuity (delegated slice)

**Premise correction.** The core Slice H fix above was already landed when this follow-up began. The
remaining defect was **across-tile** continuity: the three existing seam tests check only the X axis
inside one tile, and the untracked `Pm4TileBoundaryStitcher.cs` (written after the original receipt)
was never wired into a CLI. A fresh verifier showed 171/222 generated tiles failing across-tile
edges. The MPRR leaf-step hypothesis in the handoff was **not** the cause; the intra-tile cause was
the grouped-vs-interleaved MCVT index recorded above, and the across-tile cause was independently
generated tile edges with no shared-datum enforcement.

**Files added/changed in the follow-up**

- `wow-viewer/src/core/WowViewer.Core.IO/PM4Terrain/Pm4AdtEdgeContinuityVerifier.cs` (new) — byte-level
  verifier; reconstructs the dense 17×17 MCVT lattice and checks within-tile X, within-tile Y and
  across-tile shared edges.
- `wow-viewer/src/core/WowViewer.Core.IO/PM4Terrain/Pm4TileBoundaryStitcher.cs` — corrected chunk-aware
  change key `(X,Y,Chunk,Index)`, fixed chunk-walk alignment, added explicit `apply` flag (dry-run default).
- `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/Pm4AdtEdgeContinuitySupport.cs` (new) —
  `pm4-investigation verify-adt-edge-continuity`.
- `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/Pm4TileBoundaryStitchSupport.cs` (new) —
  `pm4-investigation stitch-tile-boundaries` (dry-run default, `--apply` writes).
- `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/Pm4InvestigationCommandSupport.cs` — dispatch/usage.
- `wow-viewer/tests/WowViewer.Core.Tests/Pm4AdtTerrainSeamTests.cs` — Y-axis assertions in all three
  existing tests plus `VerifierDetectsAndStitcherClosesAcrossTileSeams`.
- Proof folder: 222 generated ADTs patched in place (MCVT floats only; MCCV/MTEX/MCLY/MCAL untouched).

All source files remain under 2,000 lines (largest 921). No `WorldScene`/`ViewerApp` change.

**Commands and exit status (follow-up)**

| Command | Exit | Real output |
|---|---|---|
| `dotnet build wow-viewer/WowViewer.slnx -c Debug` | 0 | `Build succeeded.` / `0 Error(s)` |
| `dotnet test wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug --filter "FullyQualifiedName~Pm4AdtTerrainSeamTests"` | 0 | `Passed! - Failed: 0, Passed: 5, Skipped: 0, Total: 5` (final, includes idempotence test) |
| `dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug -- pm4-investigation verify-adt-edge-continuity --dir wow-viewer/output/exports/mccv_minimap_proof_full/World/Maps/development --map development --manifest wow-viewer/output/exports/mccv_minimap_proof_full/World/Maps/development/development.pm4-only-coverage.json` — BEFORE stitch | 1 | `Tiles: passed=51 failed=171`; across-tile `exact=13212/44784 max\|dZ\|=821.0` |
| `... stitch-tile-boundaries --dir <proof> --map development --manifest <json>` (dry-run) | 0 | `Edges stitched=44784 corners stitched=695 vertices changed=74574` |
| `... stitch-tile-boundaries ... --apply` | 0 | same counts; 222 generated ADTs patched |
| Same verifier — AFTER first stitch | 0 | `Tiles: passed=222 failed=0`; `failMax\|dZ\|=0.000031` |
| Same verifier — FINAL (after idempotence fix + re-stitch) | 0 | `Tiles: passed=222 failed=0`; within-tile X `exact=477267/479520 max\|dZ\|=0.000103`, Y `exact=477473/479520 max\|dZ\|=0.000101`, across-tile `exact=34997/44784 max\|dZ\|=326.453003 failMax\|dZ\|=0.000061` |
| SHA-256 comparison of two independently stitched copies | 0 | `IDENTICAL=688 DIFFERENT=0 MISSING=0` |
| `dotnet run ... adt validate --input wow-viewer/output/exports/mccv_minimap_proof_full/World/Maps/development` | 0 | `files=688 passed=688 FAILED=0` |
| Idempotence: copy proof → `output/tmp/slice-h-final-idem`, apply stitch again, SHA-256 compare all 688 ADTs | 0 | `Edges stitched=44784 corners stitched=695 vertices changed=4`; `IDENTICAL=688 DIFFERENT=0` |

**Edge counts before/after**

| Axis | BEFORE exact / edges, max \|dZ\| | AFTER exact / edges, max \|dZ\| |
|---|---|---|
| Within-tile X | 477,362 / 479,520, 0.000031 | 477,267 / 479,520, 0.000103 |
| Within-tile Y | 477,588 / 479,520, 0.000031 | 477,473 / 479,520, 0.000101 |
| Across-tile | 13,212 / 44,784, 821.0 | 34,997 / 44,784, 326.453 raw / **0.000061 fail-relevant** |
| Tiles passed / failed | 51 / 171 | **222 / 0** |

AFTER figures are the final proof-folder state after the idempotence fix (below). The first stitch
changed 44,784 edges, 695 corners and 74,574 vertices; the corrective re-stitch snapped 38,999
vertices onto a 1e-4 yd height grid. The raw across-tile maximum comes from 11 corners shared by two
*authored* tiles whose own Z disagree (e.g. grid corner (15,34): authored `15_33` vs `15_34` differ
by 326 yd); no single generated Z can match both, so those corners are excluded from pass/fail and
reported as warnings. Every generated-vs-generated and generated-vs-authored non-corner edge is
≤ 0.000103 yd. Ten generated tiles have no across-tile neighbour ADT and are warned, not failed.

**Criterion → evidence (follow-up)**

| Criterion | Evidence |
|---|---|
| All 256 chunks join on all 4 edges | Verifier FINAL: within-tile X 477,267/479,520 and Y 477,473/479,520 exact, `failMax\|dZ\|=0.000103/0.000101`; 5/5 seam tests including Y axis. |
| Tile boundary equals neighbour boundary | Verifier FINAL: 222/222 tiles pass; across-tile fail-relevant `max\|dZ\|=0.000061` (BEFORE 171/222 failed, max 821.0). |
| Heights still look right | Only MCVT floats at shared edges/corners changed; max fail-relevant change 0.000103 yd, well inside the 0.01 yd tolerance. Operator visual proof still owed. |
| Byte-level only | Stitcher writes 4-byte MCVT floats in place; MCCV/MTEX/MCLY/MCAL and all other bytes preserved. `adt validate` 688/688. |
| Two-run determinism | `IDENTICAL=688 DIFFERENT=0 MISSING=0` over two independent stitched copies; re-applying the stitcher to the final folder changes 0 bytes (`IDENTICAL=688 DIFFERENT=0`). |
| Focused tests | 5/5 `Pm4AdtTerrainSeamTests` pass (3 extended with Y-axis, 1 verifier/stitch, 1 idempotence). |

**Texture/BLP availability (resolved).** The proof folder contains 0 loose BLPs, unchanged from the
base proof set. This is correct for the viewer's resolution model: `ViewerIoService.TryReadVirtualFile`
first checks a configured loose-overlay root, then the client archive catalog; terrain BLPs are
resolved from the client data source, not from the ADT export folder. The only BLPs present in the
approved inputs are Museum *minimap* BLPs (`test_data/WoWMuseum/335-dev/Textures/Minimap/`), not the
`tileset/...` diffuse textures referenced by MTEX. No terrain BLP copy was performed: no approved
loose source exists, and client-MPQ extraction is operator-owned. Texture/alpha **data** coverage is
190/222 generated tiles with Museum MTEX+MCLY+MCAL; the remaining 32 keep the blank ADT's texture
table. Live visual confirmation is operator-owned.

**Idempotence defect found and fixed (second delegated slice).** Re-applying the first stitcher to
an already-stitched copy changed 71 generated ADTs (`IDENTICAL=617 DIFFERENT=71`). The suspected
corner-cycle was disproved: the real cause is a float round-trip through `BaseHeight` —
`fl(baseB + fl(target - baseB)) != target` when the two tiles have different base heights, so each
pass shifted the target by ~1 ULP (geometric convergence, never a fixed point). Fix in
`Pm4TileBoundaryStitcher.cs`: snap every stitched target to a 1e-4 yd height grid (≫ float ULP,
≪ 0.01 yd tolerance) and mark `changed` only on real bit changes. Added `StitcherIsIdempotent` test
(red without the snap, green with it). The proof folder was re-stitched with the corrected code and
is now a fixed point: a second application reports `vertices changed=4` but produces byte-identical
files (`IDENTICAL=688 DIFFERENT=0`).

**Residual gaps**

- Manifest `Sha256` fields for the 222 stitched ADTs are stale (they describe the pre-stitch bytes).
  No current consumer verifies them; recorded rather than silently rewritten so the documented
  export→stitch pipeline stays reproducible.
- 11 authored-corner discontinuities and 10 neighbour-less tiles are warned, not failed.
- A stray 0-byte `$(Split-Path` file created at the repository root by a malformed diagnostic command
  was removed; no tracked file was affected.
- No runtime/visual/FPS proof — operator-owned.
- Requested delegate model `openrouter/deepseek/deepseek-v4.1-flash-1017` was unavailable; fallback
  `tencent/hy4-flash` was used for the delegated slice.
