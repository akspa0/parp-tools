# Receipt — Epic 311 T028/T029: Cohesive Viewer-Openable Folder + Per-Field Lineage (US3 first half)

**Date**: 2026-12-10 | **Spec**: [`311-epic-donor-map-corpus-regeneration`](../spec.md) | **Branch**: `311-epic-donor-map-corpus-regeneration`

**Scope**: T028 (cohesive folder export CLI) and T029 (per-tile/per-field lineage JSON writer), run on the real 2-tile unified-merge output overlaid on the full development base map. This is the first half of User Story 3 (output + lineage); the report set (T030–T034) and operator visual proof (T036) remain open.

**Delegate model note**: the requested `openrouter/deepseek/deepseek-v4.1-flash-1017` at high reasoning effort could not be pinned in this harness. T028 ran on `tencent/hy4-flash`; T029 ran on `~deepseek/deepseek-v4-flash-latest`. Both slices were delegated per AGENTS §2 with disjoint write scopes; the primary agent integrated, ran the real outputs, and authored this receipt.

---

## 1. Files changed

| File | Change | Lines |
|---|---|---|
| [`CohesiveFolderExporter.cs`](../../../src/core/WowViewer.Core.IO/PM4Terrain/CohesiveFolderExporter.cs) | NEW — T028 owned service: byte-copies the full base map, overlays merged ADTs, auto-copies WDL, writes/gates WDT via `LkWdtWriter`, optional loose assets, deterministic manifest | ~270 |
| [`CohesiveFolderExportSupport.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/CohesiveFolderExportSupport.cs) | NEW — `export-unified-map` CLI wrapper | 117 |
| [`CohesiveFolderExporterTests.cs`](../../../tests/WowViewer.Core.Tests/CohesiveFolderExporterTests.cs) | NEW — 5 focused tests incl. full-base-map + overlay | ~190 |
| [`PerFieldLineageWriter.cs`](../../../src/core/WowViewer.Core.IO/PM4Terrain/PerFieldLineageWriter.cs) | NEW — T029 owned service: per-tile/per-field lineage JSON extending `donor-provenance.json` + atlas rows; read-only per-field byte-range SHA-256 | ~600 |
| [`LineageWriterSupport.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/LineageWriterSupport.cs) | NEW — `write-lineage` CLI wrapper | 139 |
| [`PerFieldLineageWriterTests.cs`](../../../tests/WowViewer.Core.Tests/PerFieldLineageWriterTests.cs) | NEW — 4 focused tests | 309 |
| [`Program.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/Program.cs) | MODIFIED — registered `export-unified-map` and `write-lineage` dispatch cases | +4 |

No frozen files touched (`AlphaWdtWriter.cs`, working MPQ/ADT/WMO/M2/MDX readers). No new `WorldScene`/`ViewerApp` members. No source file above ~2,000 lines. Unrelated dirty work (four spec-305 a2-output manifests, `imgui.ini`) left untouched; nothing staged/committed.

## 2. Exact commands + exit codes

```powershell
# Build
dotnet build I:/parp/parp-tools/wow-viewer/WowViewer.slnx -c Debug
# exit 0, 0 errors (28 pre-existing warnings: NU1902, UI_REFERENCE_CHECK, CS*)

# Focused tests
dotnet test I:/parp/parp-tools/wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug --filter "FullyQualifiedName~CohesiveFolderExporter|FullyQualifiedName~PerFieldLineageWriter"
# exit 0, Passed: 9, Failed: 0, Total: 9

# T028 — cohesive folder (full base map + merged overlay)
cd I:/parp/parp-tools/wow-viewer
tools\inspect\WowViewer.Tool.Inspect\bin\Debug\net10.0\WowViewer.Tool.Inspect.exe export-unified-map --merged output\exports\unified-merge-311-t021-t024\merged-final --base test_data\original_development --out output\exports\cohesive-311-t028 --map development
# exit 0
# export-unified-map: adtFiles=466 wdtTileCount=466 wdlCopied=True assetFiles=0 warnings=0 manifest=output\exports\cohesive-311-t028\cohesive-folder-manifest.json

# T028 — adt validate on the cohesive folder
tools\inspect\WowViewer.Tool.Inspect\bin\Debug\net10.0\WowViewer.Tool.Inspect.exe adt validate output\exports\cohesive-311-t028\World\Maps\development
# exit 0
#   files=466   passed=466   FAILED=0

# T029 — per-field lineage (full corpus)
tools\inspect\WowViewer.Tool.Inspect\bin\Debug\net10.0\WowViewer.Tool.Inspect.exe write-lineage --terrain-manifest output\exports\terrain-harvest-311-t015\terrain-harvest-manifest.json --field-manifest output\exports\field-harvest-311-t016-t019-final\field-harvest-manifest.json --reviews output\exports\unified-merge-311-t021-t024\accepted --merged output\exports\unified-merge-311-t021-t024\merged-final --base test_data\original_development --out output\exports\lineage-311-t029\lineage.json --map development
# exit 0
# write-lineage: tiles=466 rows=13048 sources=base=13030,donor:3.0.1.8303:Expansion01:H:/CLIENTS/Wrath/3.X_Pre-Release_Windows_enUS_3.0.1.8303/World of Warcraft\Data\expansion.MPQ:World\Maps\Expansion01\Expansion01_48_15.adt=2,minimap=2,original_development=14 decisions=deferred=34,filled-missing=4,kept-base=13010 gates=G0=2,G1=2,G2=7,G3s=13035,GQ=2 warnings=0
# write-lineage: output=output\exports\lineage-311-t029\lineage.json
```

## 3. Criterion → evidence (real output)

| Criterion (gate) | Evidence |
|---|---|
| **G4 — WDT + WDL both present, declared tile counts agree** | `output/exports/cohesive-311-t028/World/Maps/development/` contains `development.wdt` + `development.wdl` + 466 `development_*.adt`. Manifest: `adtFiles=466 wdtTileCount=466 wdlCopied=True`. WDL byte-identical to `test_data/original_development/World/Maps/development/development.wdl` (SHA-256 `1161bc93…` in manifest; byte-compare verified). WDT tile count read back via `WdtTileIndexReader` = 466 = ADT count. |
| **G4 — cohesive folder is the WHOLE map, merged tiles overlaid** | Base map has 466 root ADTs (1,225 `.adt` files incl. split `_obj0`/`_tex0` which the plan excludes — skipped silently, 0 warnings). Merged `0_0`/`13_28` overlaid: cohesive `0_0` SHA-256 `7ce5b4a7…` == merged `7ce5b4a7…` ≠ base `a92ae30a…`; cohesive `13_28` == merged ≠ base. |
| **G4 — `adt validate` 100%** | `files=466 passed=466 FAILED=0` on the cohesive folder. |
| **G4r — lineage record for every tile/field contributor** | `output/exports/lineage-311-t029/lineage.json`: **466 tiles × 28 fields = 13,048 rows**, 0 warnings. Every row carries `tile, field, source, evidence, decision, reason, beforeSha256, afterSha256, gate` plus the donor-provenance keys (`clientBuild, donorMap, virtualPath, archivePath, transform, windowX, windowY, wdlDeltaYd, exact, ssd`). No field silently attributed to base: base-only tiles get explicit `kept-base` rows. |
| **G4r — real hashes, no fabrication** | Per-field byte-range SHA-256 computed read-only from base (before) and merged (after) ADTs. Example donor row `13_28/MCNR`: `source=donor:3.0.1.8303:Expansion01:H:/CLIENTS/Wrath/3.X_Pre-Release_Windows_enUS_3.0.1.8303/World of Warcraft\Data\expansion.MPQ:World\Maps\Expansion01\Expansion01_48_15.adt`, `decision=filled-missing`, `gate=G1`, `before=3bf7a552…`, `after=f5ec59ba…`. Conceptual fields (`ghost-geometry`, `object-anchor`) record null hashes (no byte range) — never fabricated. |
| **G4r — atlas rows reuse existing format** | `lineage.json.atlas.json`: 2 rows with atlas-compatible keys `donorBuild, donorMap, donorTile, window, transform, cellSsd, wdlDeltaYd` — renderable by `three_way_provenance_atlas.py` / `tile_provenance_atlas.py` without a new format. |
| **Lineage counts** | tiles=466; rows=13,048; by source: base=13,030, donor(3.0.1.8303/Expansion01)=2, minimap=2, original_development=14; by decision: kept-base=13,010, filled-missing=4, deferred=34; by gate: G0=2, G1=2, G2=7, G3s=13,035, GQ=2. |
| **Build + focused tests** | `dotnet build` exit 0, 0 errors. Focused tests 9/9 (CohesiveFolderExporter 5, PerFieldLineageWriter 4). Full core suite: 2,199 passed / 20 failed — all 20 are pre-existing unrelated failures (TerrainHoleInvestigation, WtfLineClassifier, WmoRealData, LitSummaryReader, LkToAlphaRoundTrip, etc.; none touch the new files). |

## 4. Explicit proof boundary

Builds and unit tests prove compilation and the synthetic cases only. They do **not** prove runtime, visual, FPS, audio or real-client behaviour. The cohesive folder is structurally valid (`adt validate` 466/466) and byte-verified, but **operator live-viewer confirmation (G5, T036) is still owed** — open `output/exports/cohesive-311-t028` in the viewer and confirm terrain/textures/objects/liquid render and the two merged tiles (`0_0`, `13_28`) show the regenerated content.

## 5. Outputs

- Cohesive folder: `wow-viewer/output/exports/cohesive-311-t028/` (466 ADTs + `development.wdt` + `development.wdl` + `cohesive-folder-manifest.json`)
- Lineage: `wow-viewer/output/exports/lineage-311-t029/lineage.json` (13,048 rows) + `lineage.json.atlas.json` (2 rows)

## 6. Open / next

- T030–T034 report set (README/workflow/lineage/atlas/gates) — next US3 slice.
- T035 G4/G4r verification in `gates.md`; T036 operator live-viewer proof.
- The 2-tile merge is the only applied delta so far; the full-corpus merge (all review files accepted) is operator-owned review.