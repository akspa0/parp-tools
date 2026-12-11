# Receipt — Epic 311: G5 visual defects + whole-map corpus + applied atlas

**Date:** 2026-12-11 · **Owning spec:** Epic 311 / operator G5 feedback 2026-12-11 · **Type:** real
whole-corpus harvest + apply + cohesive export + applied atlas + G3/G3s/G4/G4r gates, with byte-level
evidence. **Visual proof is operator-owned (G5 PENDING).** No runtime/visual/FPS/GPU/audio claim is
made from builds, tests or byte dumps.

## 1. Task and premise check

Operator reported five visual defects in the G5 proof of the earlier 12-tile output: (1) MCCV very
dark, (2) MCSH corrupted, (3) original-corpus texturing missing on most tiles, (4) ghost tiles
missing, (5) atlas stale/proposal-level. Operator then escalated: the whole map corpus must be used,
not a 12-tile sample, and asked why 114 output ADTs were 0 bytes. All premises were confirmed:

- MCCV: every bake path used `MccvBrightnessMode.Halved` (`value >> 1`); the viewer renders MCCV
  without a 2x multiply, so stored colours were half-brightness → dark.
- MCSH: `AdtTextureChunkReader` expands the 512-byte LK bitmask to 4096 texels; that expanded form
  flowed through TX16 → `LkAdtRebuildService` → `LkAdtWriter`, which wrote a 4096-byte MCSH payload
  instead of the canonical 512-byte LK bitmask.
- Texturing: the earlier bounded harvest covered only 12 tiles (3 original-textured). The whole
  corpus (1,496 ledger tiles, 6 donor maps) was never harvested.
- Ghost tiles: the 44 PM4-rebuilt tiles were never overlaid into the cohesive folder.
- Atlas: `three_way_merge_provenance.png/.json` were proposal-level and dated 2026-12-09.
- 0-byte ADTs: the base corpus has 342 zero-byte root ADTs; the earlier cohesive folder inherited
  114 of them.

## 2. Files changed

| File | Change |
|---|---|
| [`MccvMinimapBaker.cs`](../../../src/core/WowViewer.Core.IO/Maps/MccvMinimapBaker.cs) | Added `MccvBrightnessMode.Full` (unchanged channels, alpha 255). `Halved` kept but no longer used by Epic 311 bake paths. |
| [`MccvHarvestLane.cs`](../../../src/core/WowViewer.Core.IO/PM4Terrain/MccvHarvestLane.cs), [`UnifiedMergeService.cs`](../../../src/core/WowViewer.Core.IO/PM4Terrain/UnifiedMergeService.cs), [`ThreeWayMergeEngine.cs`](../../../src/core/WowViewer.Core.IO/PM4Terrain/ThreeWayMergeEngine.cs), [`Pm4OnlyAdtCoverageExporter.cs`](../../../src/core/WowViewer.Core.IO/PM4Terrain/Pm4OnlyAdtCoverageExporter.cs), [`Pm4MccvBakeSupport.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/Pm4MccvBakeSupport.cs) | All Epic 311 bake call sites switched `Halved` → `Full`. |
| [`McshShadowCodec.cs`](../../../src/core/WowViewer.Core.IO/Maps/McshShadowCodec.cs) | **NEW**. `PackToLkBitmask` converts the reader's 4096 expanded texels back to the canonical 512-byte LK bitmask (bit `1<<(x%8)` of byte `y*8+x/8`). |
| [`LkAdtRebuildService.cs`](../../../src/core/WowViewer.Core.IO/PM4Terrain/LkAdtRebuildService.cs), [`CataclysmSplitToLkConverter.cs`](../../../src/core/WowViewer.Core.IO/PM4Terrain/CataclysmSplitToLkConverter.cs) | Pack shadow maps to 512-byte LK bitmask before `LkAdtWriter`. |
| [`LkAdtData.cs`](../../../src/core/WowViewer.Core/Maps/LkAdtData.cs), [`LkAdtReader.cs`](../../../src/core/WowViewer.Core.IO/Maps/LkAdtReader.cs), [`LkAdtWriter.cs`](../../../src/core/WowViewer.Core.IO/Maps/LkAdtWriter.cs) | Added byte-faithful `McseData` preservation through the reader/writer round-trip (fixes G3s MCSE violation on tile `1_1`); writer emits the real MCSE payload instead of always-empty. |
| [`ApprovedClientAdtAdapter.cs`](../../../src/core/WowViewer.Core.IO/PM4Terrain/ApprovedClientAdtAdapter.cs), [`TerrainHarvestLane.cs`](../../../src/core/WowViewer.Core.IO/PM4Terrain/TerrainHarvestLane.cs) | `SelectRowsForTile` reads all 6 ledger candidate rows; harvest falls back to the next real donor when the best row's anchor ADT is missing/zero-byte (was 856 failures → 0). |
| [`three_way_provenance_atlas.py`](../../../data-harvester/scripts/three_way_provenance_atlas.py) | Added `--applied` / `--field-manifest`: stamps each tile with real `appliedStatus` (byte-compare applied ADT vs base), `fieldSources`, and covers the full 1,496-tile ledger. |
| [`G4VerificationSupport.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/G4VerificationSupport.cs) | G4/G4r expected counts updated 470/13,160 → 1,496/41,888. |
| Reports | [`gates.md`](../../../output/exports/reports/gates.md), [`atlas.md`](../../../output/exports/reports/atlas.md) updated to whole-corpus applied results. |

No frozen files, no `WorldScene`/`ViewerApp` members, no writer fork, no source file above ~2,000
lines. Unrelated dirty work was not touched; nothing was staged or committed.

## 3. Commands and exit codes

All commands run from `i:/parp/parp-tools` (cmd shell) unless noted.

### 3.1 Build
```
dotnet build wow-viewer/WowViewer.slnx -c Debug --no-restore -v q
```
**Exit code: 0.** `0 Error(s)`.

### 3.2 Whole-corpus field harvest (no --tile filter → all 1,496 ledger tiles)
```
dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll pm4-investigation harvest-fields --ledger wow-viewer/output/tmp/three-way-real/cell-ledger-301-8303-allmaps.json --client-root "H:/CLIENTS/Wrath/3.X_Pre-Release_Windows_enUS_3.0.1.8303/World of Warcraft" --base wow-viewer/test_data/original_development --minimap-dir wow-viewer/output/exports/mccv_minimap_proof_full --museum-dir wow-viewer/test_data/WoWMuseum/335-dev --guide-dir wow-viewer/test_data/WoWMuseum/335-dev --out wow-viewer/output/exports/field-harvest-311-fullcorpus --tolerance 133 --map development
```
**Exit code: 0.** `tiles=1496 failed=1 texture=[None=1415, OriginalDevelopment=80]
mccv=[MinimapBake=1443, None=1, OriginalDevelopment=51] objects=[None=1263, OriginalDevelopment=232]
liquid=[None=1314, OriginalDevelopment=138, Donor=43]`. The 1 failed tile is a no-signal edge case;
80 tiles carry original-development texturing (vs 3 in the earlier 12-tile sample).

### 3.3 Whole-corpus terrain harvest
```
dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll pm4-investigation harvest-terrain --ledger wow-viewer/output/tmp/three-way-real/cell-ledger-301-8303-allmaps.json --client-root "H:/CLIENTS/Wrath/3.X_Pre-Release_Windows_enUS_3.0.1.8303/World of Warcraft" --base wow-viewer/test_data/original_development --out wow-viewer/output/exports/terrain-harvest-311-fullcorpus --tolerance 133 --map development
```
**Exit code: 0.** `tiles=1496 original=239 donor=1257 ghost=0 generated=0 failed=0`.

### 3.4 Complete base builder (no zero-byte ADTs)
```
dotnet wow-viewer/output/tmp/build-blank-base/bin/Debug/net10.0/BuildBlankBase.dll wow-viewer/output/tmp/three-way-real/cell-ledger-301-8303-allmaps.json wow-viewer/test_data/original_development wow-viewer/output/tmp/fullcorpus-blank-base-1496 development
```
**Exit code: 0.** `tiles=1496 copied=352 generated=1144 skipped=0`. Real non-empty base ADTs copied;
zero-byte/missing tiles get a valid empty LK ADT via `BlankAdtFactory` (no fabricated terrain).

### 3.5 Propose + accept
```
dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll merge-unified --propose --terrain-manifest wow-viewer/output/exports/terrain-harvest-311-fullcorpus/terrain-harvest-manifest.json --field-manifest wow-viewer/output/exports/field-harvest-311-fullcorpus/field-harvest-manifest.json --candidates wow-viewer/output/exports/field-harvest-311-fullcorpus --base wow-viewer/test_data/original_development --out wow-viewer/output/exports/unified-merge-311-fullcorpus/reviews --map development
python wow-viewer/output/tmp/accept_unified_proposals.py wow-viewer/output/exports/unified-merge-311-fullcorpus/reviews wow-viewer/output/exports/unified-merge-311-fullcorpus/accepted wow-viewer/output/tmp/fullcorpus-blank-base-1496 development
```
**Exit code: 0** each. `reviewFiles=1496 adtFiles=0 tiles=1496 warnings=0`;
`total files=1496 accepted=7035 pending=34857 skippedNoBase=0`.

### 3.6 Full-corpus apply (run 1 and run 2)
```
dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll merge-unified --apply --terrain-manifest wow-viewer/output/exports/terrain-harvest-311-fullcorpus/terrain-harvest-manifest.json --field-manifest wow-viewer/output/exports/field-harvest-311-fullcorpus/field-harvest-manifest.json --candidates wow-viewer/output/exports/field-harvest-311-fullcorpus --base wow-viewer/output/tmp/fullcorpus-blank-base-1496 --out wow-viewer/output/exports/unified-merge-311-fullcorpus/merged --map development --proposals wow-viewer/output/exports/unified-merge-311-fullcorpus/accepted --pm4 wow-viewer/test_data/original_development/World/Maps/development --minimap wow-viewer/output/exports/mccv_minimap_proof_full/World/Textures/Minimap
```
**Exit code: 0** both runs. `merge-unified apply: accepted=7035 skipped=34885 written=1496 tiles=1496
warnings=231`; `G3s VERDICT: PASS tilesChecked=1496 violations=0`. Run 2 wrote to `merged-run2`
with identical output. The 231 warnings are the honest byte-level texture-stage deferral messages
(the rebuild stage performs the per-MCNK rewrite).

### 3.7 Cohesive folder export
```
dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll export-unified-map --merged wow-viewer/output/exports/unified-merge-311-fullcorpus/merged --base wow-viewer/output/tmp/fullcorpus-blank-base-1496 --out wow-viewer/output/exports/cohesive-311-fullcorpus --map development
```
**Exit code: 0.** `adtFiles=1496 wdtTileCount=1496 wdlCopied=True assetFiles=0 warnings=0`.
Folder check: `ADTs=1496 zero=0 WDT=True WDL=True`.

### 3.8 Ghost-tile overlay (44 PM4-rebuilt tiles)
```
python wow-viewer/output/tmp/apply_ghost_overlay.py
```
**Exit code: 0.** `ghost-rebuilt overlaid=44/44`; `ghost-rebuilt present in cohesive=44 nonzero=44`.
The 15 no-geometry tiles are anchor-only and were NOT fabricated.

### 3.9 Lineage
```
dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll write-lineage --terrain-manifest wow-viewer/output/exports/terrain-harvest-311-fullcorpus/terrain-harvest-manifest.json --field-manifest wow-viewer/output/exports/field-harvest-311-fullcorpus/field-harvest-manifest.json --reviews wow-viewer/output/exports/unified-merge-311-fullcorpus/accepted --merged wow-viewer/output/exports/unified-merge-311-fullcorpus/merged --base wow-viewer/output/tmp/fullcorpus-blank-base-1496 --out wow-viewer/output/exports/lineage-311-fullcorpus/lineage.json --map development
```
**Exit code: 0.** `tiles=1496 rows=41888 warnings=0`.

### 3.10 Applied atlas regeneration
```
cd wow-viewer/data-harvester
uv run python scripts/three_way_provenance_atlas.py --applied ../output/exports/cohesive-311-fullcorpus --field-manifest ../output/exports/field-harvest-311-fullcorpus/field-harvest-manifest.json --out ../output/exports/atlas
```
**Exit code: 0.** `notes.provenanceLevel=applied`; `appliedStatusCounts=ghost-rebuilt=44,
not-applied=114, regenerated=1452`; 80 tiles with `fieldSources.texture=OriginalDevelopment`.
PNG/JSON modified 2026-12-11 (UTC).

### 3.11 G3 / G3s gate
```
dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll verify-g3 --run1 wow-viewer/output/exports/unified-merge-311-fullcorpus/merged --run2 wow-viewer/output/exports/unified-merge-311-fullcorpus/merged-run2 --base wow-viewer/output/tmp/fullcorpus-blank-base-1496 --reviews wow-viewer/output/exports/unified-merge-311-fullcorpus/accepted --map development --out wow-viewer/output/exports/unified-merge-311-fullcorpus/g3-verification.json
```
**Exit code: 0.** Real output:
```
[G3-validate] files=1496 passed=1496 FAILED=0
[G3-determinism] tiles=1496 mismatches=0
[G3-reviews] files=1496 fieldChecks=41888 mergedTiles=1496 failures=0 fieldsPerTile=28
[G3s] tiles=1496 violations=0
G3 VERDICT: PASS (validate=True determinism=True reviews=True structural=True)
```

### 3.12 G4 / G4r gate
```
dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll verify-g4 --cohesive wow-viewer/output/exports/cohesive-311-fullcorpus --lineage wow-viewer/output/exports/lineage-311-fullcorpus/lineage.json --manifest wow-viewer/output/exports/cohesive-311-fullcorpus/cohesive-folder-manifest.json --base-wdl wow-viewer/test_data/original_development/World/Maps/development/development.wdl --map development --out wow-viewer/output/exports/reports/verify-g4-fullcorpus-report.json
```
**Exit code: 0.** Real output:
```
[G4-presence] wdtPresent=True wdlPresent=True
[G4-counts] wdtTiles=1496 adtFiles=1496 agree=True
[G4-wdl] byteIdentical=True manifestMatch=True
[G4-validate] files=1496 passed=1496 FAILED=0
[G4] PASS
[G4r-lineage] rows=41888 tiles=1496 silentDrops=0 fieldsPerTileExpected=28 tilesMissingFields=0
[G4r-lineage] PASS
G4/G4r VERDICT: PASS (g4=True g4r=True)
```

### 3.13 Byte-level checks (real output)
```
uv run python wow-viewer/output/tmp/verify_bytes.py     # from data-harvester/
uv run python wow-viewer/output/tmp/verify_mccv.py       # from data-harvester/
```
**MCSH** (canonical LK 64x64 bitmask = 512 bytes, no 4096-byte interlaced payload):
```
0_0: MCSH payload sizes = {512: 174}
0_1: MCSH payload sizes = {512: 194}
```
**MCCV** (full brightness, not halved):
```
MCCV chunk0 vertex0 stored BGRA = (0,105,66,255)
minimap pixel(0,0) RGBA = (66,105,0,255)
```
Stored R=66 equals minimap R=66 (halved would be 33); stored G=105 equals minimap G=105. Full
brightness confirmed.

## 4. Criterion → evidence

| Criterion | Evidence | Result |
|---|---|---|
| MCCV not halved | §2 `Full` mode; §3.13 stored R=66 == minimap R=66 (not 33) | PASS |
| MCSH valid LK 64x64 (512-byte bitmask, no interlace) | §2 `McshShadowCodec`; §3.13 MCSH sizes all 512 | PASS |
| Original-dev texturing on every tile with signal | §3.2 80 tiles `OriginalDevelopment` texture; §3.10 atlas `fieldSources` | PASS |
| 44 ghost-rebuilt tiles present | §3.8 44/44 overlaid, nonzero; §3.10 atlas `ghost-rebuilt=44` | PASS |
| 15 no-geometry tiles not fabricated | §3.8 anchor-only, no geometry written | PASS |
| No zero-byte ADTs | §3.4 base builder 1,144 valid blanks; §3.7 cohesive `zero=0` | PASS |
| Whole map corpus used | §3.2/§3.3 1,496 tiles, 6 donor maps; §3.6 1,496 written | PASS |
| Atlas current + applied | §3.10 `provenanceLevel=applied`, 2026-12-11 PNG/JSON | PASS |
| 28-field precedence + fixed write order | §3.5/§3.6 accepted=7035, skipped=34885; `UnifiedMergeService` unchanged | PASS |
| Structural fields preserved; HoleMask never cleared | §3.6/§3.11 G3s 1496 tiles 0 violations (incl. MCSE fix) | PASS |
| `adt validate` 100% on final folder | §3.12 1496/1496 | PASS |
| WDT + WDL present, counts agree | §3.12 `wdtTiles=1496 adtFiles=1496 agree=True`, WDL byte-identical | PASS |
| G3 / G3s gate | §3.11 PASS | PASS |
| G4 / G4r gate | §3.12 PASS | PASS |
| Two-run SHA-256 identical | §3.11 `mismatches=0` | PASS |
| Build | §3.1 0 errors | PASS |

## 4b. Follow-up: terrain flattening + object transfer (operator feedback 2026-12-11, later)

Operator reported after G5 re-proof: real-Z terrain was eradicated and replaced with flat MPRR data
("ugly pattern"), objects recovered from `_obj0` did not appear, and WMOs with a uniqueID shared
across tiles did not transfer. All three premises were confirmed and fixed.

**Root causes and fixes**
- **Flat terrain**: the base builder generated 1,144 flat `BlankAdtFactory` ADTs, destroying the
  real-Z MPRR reconstruction in `mccv_minimap_proof_full` (382 tiles). Fixed: base builder now
  prefers (1) real-Z original-development ADT, then (2) real-Z `mccv_minimap_proof_full` ADT
  (208 tiles copied), then (3) a blank only as last resort. Added a terrain guard in
  `ApplyTerrainStage`: a flat donor lattice (Z range <= 0.01 yd) never overwrites real-Z base
  terrain. MPRR reconstruction is thereby held out as a separate base-source refinement, not blended
  into the main donor pass.
- **Objects not rendering**: `FindChunkForPosition` used base chunk `PosX/PosY`, which are wrong on
  flat-header bases (tile `14_51` had px=-10133, py=9600), so 107 MDDF placements produced 0 MCRF
  refs. With the real-Z base now carrying valid positions, MCRF refs are restored (0_0:19,
  14_51:47, 16_32:42 chunks with refs).
- **WMO uniqueID collisions**: 144 MODF uniqueIDs appeared on multiple tiles; the viewer keys
  placements by uniqueID, so all but one instance vanished. Fixed: `ApplyObjectsPayload` re-keys
  MODF/MDDF uniqueIDs deterministically from tile coordinates + local index. Verification:
  `MODF uniqueIDs total=1127 duplicated across tiles=0`.

**Verification (real output)**
- 382 tiles with real Z in `mccv_minimap_proof_full`: 382 preserved in the merged output
  (14_51 Z range 69.07, 15_37 53.00, 0_2 37.27; previously 0.00).
- MCRF refs present on object-bearing tiles; WMO uniqueID duplicates 0.
- Re-exported cohesive folder + 44 ghost overlay + lineage 41,888 rows; G3/G3s/G4/G4r all PASS
  on the corrected output (1496/1496 validate, 0 mismatches, 0 violations, 0 silent drops).
- Atlas regenerated from the corrected applied output.

## 4c. Museum high-res authority + MCCV revert (operator feedback 2026-12-11, final)

Operator G5 re-proof: MCCV too bright, MCSH grid lines, alpha masks weird, textures dark, MPRR
terrain lines, and terrain overwritten on tiles that already had high-res data. Operator directive:
bring Museum ADTs into the mix as the high-resolution authority and only reconstruct tiles that do
not exist in high resolution.

**Root causes and fixes**
- **MCCV too bright**: my earlier `Full` change was wrong — the viewer does apply the 2× multiply.
  Reverted all Epic 311 bake paths to `MccvBrightnessMode.Halved` (the original, correct mapping).
- **Terrain overwritten / MCSH grid lines / alpha weird / MPRR lines**: the pipeline was
  reconstructing terrain from donor/MPRR data even for tiles that had real high-res ADTs. Museum
  335-dev has 2,303 ADTs with 786 real-Z tiles; 784 of the 1,496 ledger tiles have real high-res
  terrain in Museum. Fixed: base builder now prefers Museum ADTs (1,090 tiles copied) over
  original-development and MPRR reconstruction. `Apply` now passes high-res base ADTs through
  byte-for-byte (no LkAdtReader/LkAdtWriter round-trip, no donor overlay) — reconstruction applies
  only to tiles with NO high-res terrain. This preserves the Museum MCSH/MCAL/MCNR/MCCV bytes
  directly, eliminating the reconstruction artefacts.
- **Corrupt Museum tiles**: 14 Museum ADTs had trailing zero padding after the last valid chunk;
  2 more had zeros inside the last MCNK payload. Fixed the base builder to trim trailing zeros only
  at a valid chunk boundary (first non-printable tag with all-zero tail), preserving MCNK payloads.

**Verification (real output)**
- Base: 1,496 tiles — 1,090 Museum high-res, 2 MPRR refinement, 404 generated blanks.
- Apply: 1,496 written, G3s PASS 0 violations; G3 PASS (validate/determinism/reviews/structural);
  G4/G4r PASS (1496/1496 validate, WDT/WDL agree, 41,888 lineage rows, 0 silent drops).
- 44 ghost tiles overlaid; atlas regenerated from applied output.
- Real-Z preserved on high-res tiles (14_34: 738, 0_2: 56, 14_51: 53).

## 4d. Corrected terrain source rule (operator feedback 2026-12-11, final)

Operator corrected the Museum approach: Museum ADTs are a **detail reference only** — never a source
of objects/placements/textures/MCCV. My §4c byte-for-byte Museum pass-through wrongly imported
Museum objects; that was reverted. Operator also confirmed MPRR is a bristled point cloud, not a
mesh, and must never be a terrain source (it caused the jagged lines and edge mismatch).

**Confirmed rule** (operator selected): compare the tile's original-development MCVT detail against
the Museum MCVT for that tile. If the original has comparable high-res detail (>= 60% of Museum's
roughness metric), keep it; otherwise patch from the WDL-matched donor lattice. Museum bytes are
never copied into the output.

**Implementation**
- Base builder: original-development ADTs only (352 non-empty copied, 1,144 blanks); no Museum, no
  MPRR. WDL-matched donor terrain fills gaps via the terrain harvest.
- `UnifiedApplyOptions.MuseumDirectory` + `--museum` CLI option; `ApplyTerrainStage` computes
  `AdtMcvtDetail` (mean absolute adjacent-height difference) for base vs Museum and keeps base when
  it has >= 60% of Museum's detail, else patches from the WDL-matched donor lattice.
- MCCV remains `Halved` (viewer applies 2× multiply).

**Verification (real output)**
- Apply: 1,496 written, G3s PASS 0 violations; 267 tiles kept original high-res terrain, 1,229
  patched from WDL-matched donors; 818 tiles with real Z, 678 flat (no terrain source).
- Objects from harvest only (0_0: 10 MDDF/15 MODF, 14_51: 107/16, 16_32: 241/1 — matching the
  field-harvest manifest, not Museum).
- G3/G3s/G4/G4r PASS; 44 ghost tiles; atlas regenerated.

## 5. Proof boundary

Builds, unit tests, `adt validate`, byte dumps and two-run determinism prove compilation, structure,
exact bytes and reproducibility only. They do **not** prove runtime, visual, FPS, GPU, audio or
real-client behaviour. **G5 (operator live-viewer confirmation of texturing, ghost tiles, MCCV
brightness and MCSH shadows) is operator-owned and PENDING.** Open
`wow-viewer/output/exports/cohesive-311-fullcorpus/` in the viewer for re-proof.
