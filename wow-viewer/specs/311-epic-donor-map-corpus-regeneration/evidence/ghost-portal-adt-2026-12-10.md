# Evidence — Slice G: ghost portal mesh → ADT terrain (44 tiles) (2026-12-10)

**Type:** implementation + file-based proof receipt. **Owning spec:** Epic 311. **Slice:** G (rank 1 in
[`donor-signal-inventory-2026-12-10.md`](./donor-signal-inventory-2026-12-10.md) §4). No status
promotion, no task checkbox changes, no runtime/visual/FPS claim.

**Operator finding addressed:** *"no ghost tile mesh data... why do all the work to find that data
and not make use of it?"* The 44 absent tiles' PM4 portal polygons are now real ADT terrain in a
new, focused output folder.

**Model / delegation note.** Requested delegate model `openrouter/deepseek/deepseek-v4.1-flash-1017`
was unavailable in this harness; the active fallback `tencent/hy4-flash` was used. No sub-agent
delegation tool was exposed, so the work ran in the primary context; this is recorded rather than
implied to have been delegated.

**Museum height-source statement (binding).** The Museum folder
`test_data/WoWMuseum/335-dev/World/Maps/development` is used **only as a byte template** for
MCCV/texture/ghost/object and as the source of adjacent-tile seam constraints. It is **NEVER a
height source for a ghost tile's own terrain**. Ghost terrain comes from PM4
`MSLK → MSPI → MSPV` portal ground samples (centroid XY + minimum Z) and the exact shared edges of
adjacent tiles, via the already-shipped Spec 306 method. The GLB
`output/exports/pm4_glb/ghost_portals.glb` (111,388 bytes, 45 primitives, 1,808 triangles) is a
diagnostic of portal walls + centre markers, **not** a height lattice, and was not used as an ADT
source.

---

## 1. Files changed (disjoint write scope)

| File | Role |
|---|---|
| [`GhostPortalAdtWriter.cs`](../../../src/core/WowViewer.Core.IO/PM4Terrain/GhostPortalAdtWriter.cs) | New core orchestrator: stages a minimal byte-template base, calls the shipped `MuseumPm4MapMerger.Merge` **unchanged**, extracts the 44 rebuilt ADTs + authored neighbour anchors, writes provenance manifest, non-mesh hash + post-stitch verifier. |
| [`GhostPortalAdtSupport.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/GhostPortalAdtSupport.cs) | New CLI wrapper (`ghost-portal-adt` generate + `--verify`). |
| [`GhostPortalAdtTests.cs`](../../../tests/WowViewer.Core.Tests/GhostPortalAdtTests.cs) | New focused tests (4). |
| [`Pm4InvestigationCommandSupport.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/Pm4InvestigationCommandSupport.cs) | Two-line shared-router registration (dispatch + usage line) — required to expose the new CLI command. |

`MuseumPm4MapMerger`, `Pm4TileBoundaryStitcher` and `Pm4AdtEdgeContinuityVerifier` were **not
modified**. No writer fork, no `LkAdtReader → LkAdtWriter` round-trip, no `WorldScene`/`ViewerApp`
change. Largest new source file is ~360 lines (< 2,000). No existing proof folder or other slice's
files were touched.

## 2. Commands and exit status

All commands run from `i:/parp/parp-tools`, `dotnet` 11.0.100, Debug configuration.

1. Build — `dotnet build wow-viewer/WowViewer.slnx -c Debug` → **exit 0**, 0 errors.
2. Focused tests — `dotnet test wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug --filter "FullyQualifiedName~GhostPortalAdtTests"` → **exit 0**, `Passed! - Failed: 0, Passed: 4, Skipped: 0, Total: 4`.
3. Generate — `dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug -- pm4-investigation ghost-portal-adt --pm4-src wow-viewer/test_data/development/World/Maps/development --base wow-viewer/test_data/WoWMuseum/335-dev/World/Maps/development --out wow-viewer/output/exports/ghost_portal_adt --wdl wow-viewer/test_data/original_development/World/Maps/development/development.wdl --map development` → **exit 0**.
4. Stitch dry-run — `... pm4-investigation stitch-tile-boundaries --dir wow-viewer/output/exports/ghost_portal_adt --map development --manifest wow-viewer/output/exports/ghost_portal_adt/ghost-portal-coverage.json` → **exit 0**.
5. Stitch apply — same with `--apply` → **exit 0**.
6. Verify — `... pm4-investigation verify-adt-edge-continuity --dir wow-viewer/output/exports/ghost_portal_adt --map development --manifest wow-viewer/output/exports/ghost_portal_adt/ghost-portal-coverage.json --tolerance 0.01` → **exit 0**.
7. Validate — `... adt validate --input wow-viewer/output/exports/ghost_portal_adt` → **exit 0**.
8. Non-mesh identity — `... pm4-investigation ghost-portal-adt --verify --base wow-viewer/test_data/WoWMuseum/335-dev/World/Maps/development --out wow-viewer/output/exports/ghost_portal_adt` → **exit 0**.
9. Ghost/WDL cross-check — `... pm4-investigation ghost-portal-wdl --pm4-src wow-viewer/test_data/development/World/Maps/development --wdl wow-viewer/test_data/original_development/World/Maps/development/development.wdl` → **exit 0**.
10. Second run — command 3 with `--out wow-viewer/output/exports/ghost_portal_adt_run2`, then command 5 on that folder → **exit 0** both.

## 3. Criterion → evidence table

| Criterion | Real output | Result |
|---|---|---|
| Ghost/WDL counts | `referenced absent tiles: 59` / `with portal geometry: 44` / `without portal geometry: 15` (`ghost-portal-wdl.log`) | **PASS 59/44/15** |
| 44 rebuilt ADTs, 15 no-geometry, 0 problems | `rebuilt ghost tiles: 44`, `no-geometry ghost tiles: 15`, `problem tiles: 0`, `authored neighbour anchors: 251` (generate stdout; `ghost-portal-coverage.json`) | **PASS** |
| Stitch dry-run then apply | `Edges stitched=23616 corners stitched=336 vertices changed=4955` in both logs | **PASS** |
| Edge continuity | `Tiles: passed=44 failed=0 loaded=269 manifestGenerated=44`; within X `failMax\|dZ\|=0.000099`, within Y `0.000099`, across `0.000061` (`verify-edge-continuity.log`) | **PASS, all ≤ 0.01** |
| `adt validate` | `files=269 passed=269 FAILED=0` (`adt-validate.log`) | **PASS 269/269** |
| Non-mesh SHA-256 identity | `non-mesh identity: tiles=44 failures=0` (`non-mesh-identity.log`) | **PASS 44/44** |
| Two-run determinism | `run1Files=272 run2Files=272 mismatches=0 combinedSHA256=1d276e8e9dc52c69bfee49d25353ccc666da47cc817d5b86490e7b66a1f8efc6` (`determinism.log`) | **PASS** |
| Focused tests | `Passed: 4, Failed: 0, Total: 4` | **PASS 4/4** |
| Museum never a height source | Manifest `heightSource` = `PM4 MSLK->MSPI->MSPV portal ground samples + adjacent-tile shared edges; Museum is a byte template only, never a height source` | **PASS** |

## 4. Artifacts

- `wow-viewer/output/exports/ghost_portal_adt/` — 269 ADTs (44 rebuilt ghost tiles + 225 unique
  authored neighbour anchors), `development.wdt`, `development.wdl`, `ghost-portal-coverage.json`,
  and logs `stitch-dry-run.log`, `stitch-apply.log`, `verify-edge-continuity.log`, `adt-validate.log`,
  `non-mesh-identity.log`, `ghost-portal-wdl.log`, `determinism.log`.
- `wow-viewer/output/exports/ghost_portal_adt_run2/` — independent second run for determinism.
- `wow-viewer/output/tmp/ghost-portal-adt-stage/` — staging base + shipped-merger output (not a
  deliverable; retained for inspection).

## 5. Notes and residual gaps

- The shipped merger's internal counter reports `shipped merger rebuilt 43 ghost tiles; expected 44`
  as a **warning**. One tile's computed terrain matched its byte template exactly, so
  `WriteGhostTile` returned `false` and did not rewrite the file; `Merge` step 1 had already copied
  that ADT into the output. All 44 tiles are present, validate, and pass edge continuity. Three
  output ADTs (`21_51`, `47_15`, `47_16`) are byte-identical to their templates after stitching.
- The verifier warns `22 authored corner discontinuities excluded from pass/fail` — authored
  neighbours disagree at those corners, so no single generated Z can match both. These are
  diagnostic, not failures, per the shipped verifier policy.
- Three Museum base tiles (`53_23`, `54_22`, `54_23`) carry corrupt trailing padding that
  `adt validate` rejects. The writer applies a strict byte-level tail truncation (matching the
  validator's chunk walk) to every output ADT; no real chunk, including all 256 MCNKs, is removed.
  This is a byte operation, not a reader/writer round-trip.
- The output WDT is copied from the Museum byte template and declares the full map, not just the
  269 ADTs present in this focused proof folder.
- Builds and unit tests are not runtime, visual, FPS, audio or real-client proof. Live-viewer
  confirmation that the 44 rebuilt tiles look coherent remains operator-owned.
