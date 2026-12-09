# Slice F — PM4-only ADT coverage (+MCCV bake, Museum texture transfer) — receipt

Date: 2026-12-09 · Spec: Epic 311 · Phase: Slice F · Operator approval: dated amendment 2026-12-09
(MCCV sharpen filter + Museum texture transfer; Museum approved as an input for this amendment only)

## Result (top line)

All 616 PM4-derived development tiles now exist as ADTs. Before: 394 base ADTs + 222 pm4-only
tiles with no ADT. After: 466 base ADTs + 222 generated ADTs = **688** ADTs, declared in one WDT,
all 688 pass `adt validate`. None of the 17 seeded review-sample tiles fall inside the 222, so a
deterministic mini-sample of **5** pm4-only tiles was baked for the MCCV proof (0_2, 1_2, 13_36,
13_50, 13_51); the one pm4-only tile without a minimap PNG (49_60) is reported, never fabricated.

## Counts

| Metric | Value |
|---|---|
| PM4 tiles in `test_data/development` | 616 |
| base-covered (already have an ADT in the proof base folder) | 394 |
| PM4-only tiles generated this slice | 222 |
| generated ADTs present in `mccv_minimap_proof_full` | 222 |
| base ADTs carried into `mccv_minimap_proof_full` | 466 |
| total ADTs in the proof folder | 688 |
| WDT declared tiles | 688 |
| MCCV-baked generated tiles (mini-sample) | 5 |
| Museum texture-overlay tiles (of 222 generated) | 190 |
| pm4-only tiles with no minimap PNG (no MCCV, not fabricated) | 1 (49_60) |
| `adt validate` result | files=688 passed=688 FAILED=0 |
| determinism (two runs) | 222/222 ADT SHA-256 identical; WDT identical |

## Commands (exact) and exit codes

All run from `i:/parp/parp-tools`. Inspect binary:
`wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.exe`.

Generation (run 1, into the proof folder; run 2 into a scratch folder for determinism — same flags):

```
WowViewer.Tool.Inspect.exe pm4-investigation export-pm4-only-adts \
  --pm4-src wow-viewer\test_data\development\World\Maps\development \
  --base wow-viewer\output\exports\mccv_minimap_proof\World\Maps\development \
  --out wow-viewer\output\exports\mccv_minimap_proof_full\World\Maps\development \
  --map development \
  --wdl wow-viewer\test_data\original_development\World\Maps\development\development.wdl \
  --bake-minimap wow-viewer\test_data\original_development\World\Textures\Minimap \
  --bake-tiles 0_2 1_2 13_36 13_50 13_51 \
  --museum-textures wow-viewer\test_data\WoWMuseum\335-dev\World\Maps\development \
  --mccv-sharpen --wdt
```
Exit 0. Output: `pm4 tiles: 616  base-covered: 394  generated: 222 / baked: 5  texture-overlay: 190
missing minimap PNGs: 1 / WDT ... (tiles declared: 688)`.

Structural validation:
```
WowViewer.Tool.Inspect.exe adt validate --input wow-viewer\output\exports\mccv_minimap_proof_full\World\Maps\development
```
Exit 0. `files=688 passed=688 FAILED=0`.

MCCV probe on the baked mini-sample:
```
WowViewer.Tool.Inspect.exe pm4-investigation bake-minimap-mccv --probe \
  --base wow-viewer\output\exports\mccv_minimap_proof_full\World\Maps\development \
  --tiles 0_2 1_2 13_36 13_50 13_51
```
Exit 0. `probe: files=5 ok=5 chunks=1280 mccvPayload=1280 flag0x40=1280 adtsWithMccv=5` — each baked
tile has 256/256 MCNK with MCCV payload and flag 0x40.

Atlas coverage stamp + verifier (from `wow-viewer/data-harvester/`):
```
uv run python scripts/apply_pm4_only_coverage_to_atlas.py
uv run python scripts/verify_three_way_atlas.py
```
Both exit 0. Verifier: `ALL CHECKS PASSED`; `generatedAdt coverage: count=222 baked=5
missingMinimap=['49_60']`.

Build + tests:
```
dotnet build wow-viewer/WowViewer.slnx -c Debug            # Build succeeded. 0 Error(s)
dotnet test wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug \
  --filter "FullyQualifiedName~Pm4OnlyAdtCoverageExporterTests"   # Passed 5/5
dotnet test ... --filter "...~Pm4AdtTerrainExportTests|~MccvMinimapBakerTests|~Pm4TerrainFolderExporterTests|~Pm4OnlyAdtCoverageExporterTests"
   # Passed 23/23 (no regression in the exporter/baker path)
```

## Criterion → evidence table

| Criterion | Evidence |
|---|---|
| CLI exists and reuses `Pm4AdtTerrainExporter` | `Pm4OnlyAdtExportSupport.Run` → `Pm4OnlyAdtCoverageExporter.Export` → `Pm4AdtTerrainExporter.Export`. One generator, not forked. |
| Generates exactly the 222 PM4-only tiles | Run output `generated: 222`; skip logic counts `base-covered: 394`; 222 + 394 = 616. |
| WDT declares base + generated tiles | `WDT ... tiles declared: 688` (466 base + 222 generated). |
| `adt validate` 100% | files=688 passed=688 FAILED=0. |
| Deterministic two runs | 222/222 ADT SHA-256 identical + WDT identical across run 1 (proof) and run 2 (scratch). |
| MCCV bake applies to generated ADTs | Probe: 5/5 tiles, 256/256 MCNK MCCV payload + flag 0x40. |
| Museum texturing transferred where present | 190/222 generated tiles got Museum MTEX/MCLY/MCAL (e.g. `development_0_2.adt` MTEX = zulaman tileset, 4 textures). |
| Atlas shows pm4-only as covered | `three_way_merge_provenance.json` pm4-only rows carry `generatedAdt`; `notes.generatedAdtCoverage` count=222, baked=5, textureOverlayTiles=190, mccvFilter; verifier passes. |
| Focused tests | 5 new tests in `Pm4OnlyAdtCoverageExporterTests`; all pass. |
| Build 0 errors | `dotnet build wow-viewer/WowViewer.slnx -c Debug` → 0 Errors. |

## What the generated ADTs contain and lack

Each generated ADT (e.g. `development_2_2.adt`, inspected) is a monolithic LK v18 root with
**267 top-level chunks**: MVER, MHDR, MCIN, MTEX, empty MMDX/MMID/MWMO/MWID/MDDF/MODF, **256 MCNK**
terrain chunks, MTXF. **Terrain only — no MMDX/MWMO placements, no MDDF/MODF references.** Chunks
carry MCVT heights + MCNR normals; liquid flag 0x04 where the PM4 MPRR grid reports liquid. Where a
Museum ADT exists for the tile (190 tiles), MTEX + per-chunk MCLY layers + MCAL alpha are
transferred from the Museum ADT; otherwise the tile keeps the blank single ocean texture. The 5
baked tiles additionally carry a 580-byte MCCV sub-chunk in every MCNK with MCNK flag 0x40. One tile
(49_60) has no MCCV because no minimap PNG exists; nothing was fabricated.

Height source (explicit, per the "no MPRR-derived heights" constraint): the exporter uses the WDL
macro lattice as the initial Z field, refined by bounded MPRL ground-contact residual (±1.6/+1.5 yd)
and a bounded MPRR local-relief prior — `HybridTerrainHeightResolver.FromFallback(...).RefineWithMprr(...)`.
No donor ADT is used for generated tiles (they have none), so every generated chunk reports
`TerrainHeightSource.WdlMprl`. Heights are **not** MPRR-derived.

## Dated amendment (operator-approved 2026-12-09)

Operator feedback on the MCCV bake quality ("looks like shitwater"; the WoWMuseum map applies
texture filtering for sharp MCCV) produced two changes, both opt-in so the Slice E byte contract
stays green by default:

1. **MCCV sharpen/contrast filter** — `MccvBakeFilter` / `MccvBakeFilters.MuseumStyle` (unsharp
   mask + contrast stretch) applied before 145-vertex sampling in `AdtMccvImageSampler` /
   `MccvMinimapBaker.BakeTileFile`. `null` (default) reproduces the exact Slice E bytes. Exposed as
   `--mccv-sharpen`.
2. **Museum texture transfer** — `Pm4AdtTerrainExporter.Export(..., textureOverlayAdtPath)` reads a
   Museum ADT (LK, `test_data/WoWMuseum/335-dev/...`) and overlays its MTEX + MCLY + MCAL onto the
   freshly generated terrain ADT at write time (single writer, no round-trip on existing tiles).
   Exposed as `--museum-textures <dir>`. Museum was approved as an input **for this amendment only**.

The Slice E tests (`MccvMinimapBakerTests`) still pass unchanged; the default bake is byte-identical
to prior output.

## Files changed/created

- `src/core/WowViewer.Core.IO/PM4Terrain/Pm4OnlyAdtCoverageExporter.cs` (new)
- `src/core/WowViewer.Core.IO/Maps/MccvBakeFilter.cs` (new)
- `src/core/WowViewer.Core.IO/PM4Terrain/Pm4AdtTerrainExporter.cs` (texture overlay + result field)
- `src/core/WowViewer.Core.IO/Maps/AdtMccvImageSampler.cs` (optional filter overloads)
- `src/core/WowViewer.Core.IO/Maps/MccvMinimapBaker.cs` (optional filter param)
- `tools/inspect/WowViewer.Tool.Inspect/Pm4OnlyAdtExportSupport.cs` (new CLI)
- `tools/inspect/WowViewer.Tool.Inspect/Pm4InvestigationCommandSupport.cs` (dispatch)
- `tests/WowViewer.Core.Tests/Pm4OnlyAdtCoverageExporterTests.cs` (new, 5 tests)
- `data-harvester/scripts/apply_pm4_only_coverage_to_atlas.py` (new)
- `data-harvester/scripts/verify_three_way_atlas.py` (coverage-field checks)
- `data-harvester/scripts/three_way_provenance_atlas.py` (`--coverage-manifest` support)

## Outputs (write containment under `wow-viewer/output/…`)

- `wow-viewer/output/exports/mccv_minimap_proof_full/World/Maps/development/` — 688 ADTs +
  `development.wdt` + `development.pm4-only-coverage.json` + per-tile `.terrain-manifest.json`
- `wow-viewer/output/exports/mccv_minimap_proof_full/World/Textures/Minimap/` — minimap PNGs (2,252)
- `wow-viewer/output/tmp/slice-f-run2/...` — scratch second run for the determinism hash comparison
- `wow-viewer/output/exports/atlas/three_way_merge_provenance.json` — updated with `generatedAdt`

## Remaining / operator-owned

- Real-client visual proof of the rendered tiles (base + generated + baked) — operator-owned.
- Whether the 32 generated tiles that got no Museum overlay (no usable Museum ADT/layers for them)
  should receive a different texturing source — out of this slice's scope.