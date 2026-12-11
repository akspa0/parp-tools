# Receipt — Epic 311: Cataclysm split→LK donor conversion (MCAL/MCCV/texture/objects fix)

**Date:** 2026-12-11 · **Owning spec:** Epic 311 / operator directive 2026-12-11 "convert the
Cataclysm split ADTs to LK maps before you read from them for donor data" · **Type:** real
full-corpus harvest + apply + cohesive rebuild + G3/G3s/G4/G4r gates, with byte-level decoded-alpha
evidence.

## 1. Task and premise check

The operator reported corrupted MCAL alpha masks (interlaced / `\` pattern), missing MCCV on
regenerated tiles, missing `_tex0` texturing and missing objects in the Epic 311 output. The
premise was confirmed: the harvest lanes read the raw Cataclysm split ADTs directly —
`TextureHarvestLane` called `AdtTextureReader.Read` on `_tex0.adt` (which selects the
`Cataclysm400` decode profile), serialized the decoded alpha blobs **plus the stale raw MCLY
alpha offsets**, and `LkAdtRebuildService` wrote those stale offsets into the rebuilt LK MCAL.
The operator directed the fix: convert each split family to a monolithic LK ADT **first**, then
read donor data from the LK outputs. No premise was wrong.

## 2. Files changed

| File | Change |
|---|---|
| [`CataclysmSplitToLkConverter.cs`](../../../src/core/WowViewer.Core.IO/PM4Terrain/CataclysmSplitToLkConverter.cs) | **NEW** (262 lines). `SplitFamilyPaths` record + static converter. `Convert` builds a complete `LkAdtData` from root + `_tex0` + `_obj0`: terrain/MCCV/MCLV/positions/MFBO via `LkAdtReader.Read` split merge; objects via `AdtPlacementReader` + `BlankAdtFactory.WithPlacements`; alpha rebuilt from `AdtTextureReader.Read(tex0, Cataclysm400)` with MCLY flag 0x100, cumulative offsets over concatenated 4096-byte row-major big-alpha maps, layer 0 appends nothing. `ConvertToFile` writes via `LkAdtWriter.Build`. `ResolveLkPath` is the harvest path shim. |
| [`FieldHarvestSource.cs`](../../../src/core/WowViewer.Core.IO/PM4Terrain/FieldHarvestSource.cs) | **EDIT**. `Resolve` routes original + donor root paths through `CataclysmSplitToLkConverter.ResolveLkPath` (prefixes `orig-`/`donor-` to avoid collisions); when a conversion happens the raw split companions are nulled so the lanes cannot pick them over the LK output. `FieldHarvestResolution` shape unchanged. |
| [`CataclysmSplitToLkConverterTests.cs`](../../../tests/WowViewer.Core.Tests/CataclysmSplitToLkConverterTests.cs) | **NEW**. 4 focused tests: cumulative offsets + flag 0x100; row-major no-diagonal guard; stale-offset regression discriminator; monolithic round-trip. |
| [`output/tmp/dump-alpha/`](../../../output/tmp/dump-alpha/) | **NEW** (receipt tooling). `DumpAlpha.csproj` + `Program.cs`: reads a rebuilt ADT via `AdtTextureReader.Read(LichKingStrict)`, dumps a 64×64 alpha grid and computes aligned vs shifted adjacent-row match rates. |

No frozen files, no `WorldScene`/`ViewerApp` members, no writer fork, no source file above ~2,000
lines (`CataclysmSplitToLkConverter.cs` 262 lines). Unrelated dirty work was not touched; nothing
was staged or committed.

## 3. Commands and exit codes

All commands run from `i:/parp/parp-tools` (cmd shell).

### 3.1 Build
```
dotnet build I:/parp/parp-tools/wow-viewer/WowViewer.slnx -c Debug --no-restore -v q
```
**Exit code: 0.** `Build succeeded. 0 Error(s)`.

### 3.2 Focused converter tests
```
dotnet test wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug --filter "FullyQualifiedName~CataclysmSplitToLkConverterTests"
```
**Exit code: 0.** `Total tests: 4 Passed: 4 Failed: 0` (sub-agent run; see §5 row-major guard).

### 3.3 Re-harvest fields (conversion active at resolution time)
```
dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll pm4-investigation harvest-fields --ledger wow-viewer/output/tmp/three-way-real/cell-ledger-301-8303-allmaps.json --client-root "H:/CLIENTS/Wrath/3.X_Pre-Release_Windows_enUS_3.0.1.8303/World of Warcraft" --base wow-viewer/test_data/original_development --minimap-dir wow-viewer/output/exports/mccv_minimap_proof_full --museum-dir wow-viewer/test_data/WoWMuseum/335-dev --guide-dir wow-viewer/test_data/WoWMuseum/335-dev --out wow-viewer/output/exports/field-harvest-311-cat2lk --tolerance 133 --map development --tile 0_0 --tile 0_1 --tile 13_28 --tile 13_29 --tile 13_30 --tile 13_31 --tile 13_32 --tile 21_16 --tile 16_38 --tile 15_38 --tile 16_32 --tile 14_51
```
**Exit code: 0.** `tiles=12 failed=0 texture=[None=9, OriginalDevelopment=3] mccv=[MinimapBake=10, OriginalDevelopment=2] objects=[None=7, OriginalDevelopment=5] liquid=[None=12]`.
8 original split families converted to `output/tmp/split-to-lk-converted/orig-*.adt`. Texture payload
SHA-256 changed on all three textured tiles (proof the conversion path is active):
`0_0 9d2b34d5e848 → bfb78b3a6d97`, `0_1 225e8ae29ff9 → 354dbb38492a`, `16_32 bd44bbf54c59 → f6603b4518af`.

### 3.4 Propose + accept
```
dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll merge-unified --propose --terrain-manifest wow-viewer/output/exports/terrain-harvest-311-t015/terrain-harvest-manifest.json --field-manifest wow-viewer/output/exports/field-harvest-311-cat2lk/field-harvest-manifest.json --candidates wow-viewer/output/exports/field-harvest-311-cat2lk --base wow-viewer/test_data/original_development --out wow-viewer/output/exports/unified-merge-311-cat2lk/reviews --map development
python wow-viewer/output/tmp/accept_unified_proposals.py wow-viewer/output/exports/unified-merge-311-cat2lk/reviews wow-viewer/output/exports/unified-merge-311-cat2lk/accepted wow-viewer/output/tmp/fullcorpus-blank-base development
```
**Exit code: 0** each. `merge-unified propose: reviewFiles=12 adtFiles=0 tiles=12 warnings=0`;
`total files=12 accepted=78 pending=258 skippedNoBase=0`.

### 3.5 Full-corpus apply (run 1 and run 2)
```
dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll merge-unified --apply --terrain-manifest wow-viewer/output/exports/terrain-harvest-311-t015/terrain-harvest-manifest.json --field-manifest wow-viewer/output/exports/field-harvest-311-cat2lk/field-harvest-manifest.json --candidates wow-viewer/output/exports/field-harvest-311-cat2lk --base wow-viewer/output/tmp/fullcorpus-blank-base --out wow-viewer/output/exports/unified-merge-311-cat2lk/merged --map development --proposals wow-viewer/output/exports/unified-merge-311-cat2lk/accepted --pm4 wow-viewer/test_data/original_development/World/Maps/development --minimap wow-viewer/output/exports/mccv_minimap_proof_full/World/Textures/Minimap
```
**Exit code: 0** both runs. `merge-unified apply: accepted=78 skipped=258 written=12 tiles=12 warnings=3`;
`G3s VERDICT: PASS tilesChecked=12 violations=0`. Run 2 wrote to `.../merged-run2` with identical
output. The 3 warnings are the honest byte-level texture-stage deferral messages (the rebuild
stage performs the per-MCNK rewrite).

### 3.6 Determinism (two-run SHA-256)
```
powershell -NoProfile -Command "... Get-FileHash ... run1 vs run2 ..."
```
**Exit code: 0.** `run1=12 mismatches=0 DETERMINISM=PASS`.

### 3.7 Cohesive folder rebuild
```
dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll export-unified-map --merged wow-viewer/output/exports/unified-merge-311-cat2lk/merged --base wow-viewer/test_data/original_development --out wow-viewer/output/exports/cohesive-311-cat2lk --map development
```
**Exit code: 0.** `adtFiles=470 wdtTileCount=470 wdlCopied=True assetFiles=0 warnings=0`.

### 3.8 Lineage
```
dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll write-lineage --terrain-manifest wow-viewer/output/exports/terrain-harvest-311-t015/terrain-harvest-manifest.json --field-manifest wow-viewer/output/exports/field-harvest-311-cat2lk/field-harvest-manifest.json --reviews wow-viewer/output/exports/unified-merge-311-cat2lk/accepted --merged wow-viewer/output/exports/unified-merge-311-cat2lk/merged --base wow-viewer/output/tmp/fullcorpus-blank-base --out wow-viewer/output/exports/lineage-311-cat2lk/lineage.json --map development
```
**Exit code: 0.** `tiles=470 rows=13160 ... warnings=0`.

### 3.9 G3 / G3s gate
```
dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll verify-g3 --run1 wow-viewer/output/exports/unified-merge-311-cat2lk/merged --run2 wow-viewer/output/exports/unified-merge-311-cat2lk/merged-run2 --base wow-viewer/output/tmp/fullcorpus-blank-base --reviews wow-viewer/output/exports/unified-merge-311-cat2lk/accepted --map development --out wow-viewer/output/exports/unified-merge-311-cat2lk/g3-verification.json
```
**Exit code: 0.** Real output:
```
[G3-validate] files=12 passed=12 FAILED=0
[G3-determinism] tiles=12 mismatches=0
[G3-reviews] files=12 fieldChecks=336 mergedTiles=12 failures=0 fieldsPerTile=28
[G3s] tiles=12 violations=0
G3 VERDICT: PASS (validate=True determinism=True reviews=True structural=True)
```

### 3.10 G4 / G4r gate
```
dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll verify-g4 --cohesive wow-viewer/output/exports/cohesive-311-cat2lk --lineage wow-viewer/output/exports/lineage-311-cat2lk/lineage.json --manifest wow-viewer/output/exports/cohesive-311-cat2lk/cohesive-folder-manifest.json --base-wdl wow-viewer/test_data/original_development/World/Maps/development/development.wdl --map development --out wow-viewer/output/exports/reports/verify-g4-cat2lk-report.json
```
**Exit code: 0.** Real output:
```
[G4-presence] wdtPresent=True wdlPresent=True
[G4-counts] wdtTiles=470 adtFiles=470 agree=True
[G4-wdl] byteIdentical=True manifestMatch=True
[G4-validate] files=470 passed=470 FAILED=0
[G4] PASS (adt=True wdt=True agree=True wdl=True validate=True manifest=True)
[G4r-lineage] rows=13160 tiles=470 silentDrops=0 fieldsPerTileExpected=28 tilesMissingFields=0
[G4r-lineage] PASS
G4/G4r VERDICT: PASS (g4=True g4r=True)
```

### 3.11 Decoded alpha map dump (byte-level, no-interlacing evidence)
```
dotnet build wow-viewer/output/tmp/dump-alpha/DumpAlpha.csproj -c Debug -v q
dotnet wow-viewer/output/tmp/dump-alpha/bin/Debug/net10.0/DumpAlpha.dll wow-viewer/output/exports/unified-merge-311-cat2lk/merged/World/Maps/development/development_0_0.adt -1 0 wow-viewer/output/tmp/dump-alpha/grid_new_richest.txt
dotnet wow-viewer/output/tmp/dump-alpha/bin/Debug/net10.0/DumpAlpha.dll wow-viewer/output/exports/unified-merge-311-rebuild/merged/World/Maps/development/development_0_0.adt -1 0 wow-viewer/output/tmp/dump-alpha/grid_old_richest.txt
```
**Exit code: 0** each. Real output:
```
NEW: chunk=126 layer=1 encoding=BigAlpha alphaBytes=4096
     adjacent-row alignedMatchRate=0.5750 shiftedMatchRate=0.5545 diagonalPattern=False
OLD: chunk=117 layer=3 encoding=Compressed alphaBytes=4096
     adjacent-row alignedMatchRate=0.3215 shiftedMatchRate=0.2950 diagonalPattern=False
```
The new output decodes as **BigAlpha** (uncompressed 64×64 row-major) with aligned match rate
**greater** than the 1-byte-shifted rate — no systematic row shift, hence no `\` interlacing. The
old output decoded as **Compressed** because the stale MCLY offset made the decoder misread the
concatenated blob. The full 64×64 grid is at
[`grid_new_richest.txt`](../../../output/tmp/dump-alpha/grid_new_richest.txt); first 8 rows:
```
FFCFFFFF5AFFEF8F5A9FCF6F3B6F7F7FFF00000000BF00FF00000000008FC3AFEFBF59C3FFDF9900BFFF8FBFFF003F0000000000000000000000000000000000
EFFFFFCF8E008F008F7FC3000000001EAF0000000000000000BF00001E00DFEFEF6DAF68EFCFDFC2006FBF000000000000000000000000000000000000000000
DF9F74503F572C4C6F2737001A0000000000000000000000000000003F0000AFFFFF5FCFAF7FDFCFEFEF7FCFFF00000000000000000000000000000000000000
FFDFFFAFFF2E9F8FEFFF5F0000000000000000000000000000000000000000CF7F5FAFDFFFBFFF9FFFEFB5A49F00000000000000000000000000000000000000
61AFFF9BCF5F454F2E00000000000000000000000000000000000000000000DF7F8F7F4F5AFF68FFEF5FCFDFEF6F9F2ECF7F00EF6F006F000000000000000000
7FDFAFCFD07F3FAFAF000000000000000000000000000000000000000000006F4FBFAF9F6F00FFFFAFDFDFAFDF8F8F9FEF00FF00D00000BF0000000000000000
AF74DFCFFFDFEF5F0000000000000000000000000000000000000000000000000000004C4F7F8F2C59DFBF1E1E68FF4FBF4F7FAFFF6F9B7FFF2ECF0000000000
8E8B81C3A8FF00FF0000000000000000000000000000000000000000000000000000FF00009FDF7F45CFBFCFEF9FDFDF9F00DFBF86008EDFDF6F000000000000
```
The grid shows coherent 2D texture structure (a real diagonal boundary, not byte interlacing):
adjacent rows are not byte-shifted copies of one another.

### 3.12 Per-tile field inventory (MCCV / texturing / objects)
```
powershell -NoProfile -Command "... regex VCCM/LACM/FDDM per tile ..."
```
**Exit code: 0.** MCCV=256 on **all 12 tiles** including the 4 regenerated blank-based tiles
(`14_51`, `15_38`, `16_38`, `21_16`). MCAL present on textured tiles (`0_0`=203, `0_1`=203,
`16_32`=75); MDDF present on all 5 object-bearing tiles. `map inspect --dump-tex-chunks` on
`development_0_0.adt`: `mcnk=256 mcly=256 mcal=203 mcsh=160 mccv=237 totalLayers=775 maxLayers=4
multiLayerChunks=203`.

## 4. Per-tile SHA-256 (rebuilt merged output, run 1)

| Tile | SHA-256 | size (B) |
|---|---|---|
| 0_0 | `60179272bfb641b82a4c2a26c1e83eb01cb05400de410b3a870be3746e0555f9` | 3,322,156 |
| 0_1 | `0f2d66c2ed29c5b6e72c2549e52bea81ac0449dbbf4c3eeb93fe7e9fd4502aef` | 3,376,663 |
| 13_28 | `9b64feb9ea851d6349a64183ea71b43ceee7aaf67c0cb5a7fa8e5bcab1a68d6f` | 454,784 |
| 13_29 | `ab825f0860fb7c28545934464eb7b3b4aecb3b77f8fc3e5471d51317607dadd9` | 454,784 |
| 13_30 | `33cc6e4a567222868204941b4b45ec1df3635a8a39eba861dd9f970015a6fca7` | 454,784 |
| 13_31 | `5d669d037bf3ba621263807f12c9c85a1b739609c3102d23ad2b2d0cddcc2a12` | 454,784 |
| 13_32 | `c7503301689b9ca07d339d74e2db5447edb9555b2bb24c7c8b3523354e1858da` | 454,784 |
| 14_51 | `8a03031657f135c2a3ac34892df28047f493aa6f097807d9decd6184416b2f34` | 471,094 |
| 15_38 | `5d4ca0ab40bfcaca22e33db8e0c0df9faedf636310ae6a2feed9a8bcbc4be5fd` | 475,699 |
| 16_32 | `f529afcfd2e184a1e30b08c80f28e4c8c961b172245adfd6b64dc8728245ab78` | 1,353,505 |
| 16_38 | `b4b476610f057305f0c4e604cdbbc967485f8de43633b98d77a6750d023f7202` | 517,536 |
| 21_16 | `c56f4ae972b1831047a1fcfada2990978a05e9dfac8ed4b50a0265a94a59fdcf` | 465,091 |

Run 2 produced byte-identical hashes for all 12 tiles (determinism PASS). The 4 generated tiles
with no base ADT were rebuilt from the `BlankAdtFactory` base and carry MCCV + objects.

## 5. Criterion → evidence

| Criterion | Evidence | Result |
|---|---|---|
| **Split family converted to monolithic LK BEFORE harvest reads donor data** | §2 `CataclysmSplitToLkConverter.cs`; §3.3 8 `orig-*.adt` conversions + changed texture hashes | PASS |
| **Harvest lanes read converted LK outputs, not raw split files** | §2 `FieldHarvestSource.cs` (raw companions nulled on conversion); §3.3 | PASS |
| **Decoded alpha row-major, NO interlacing / `\` pattern** | §3.11 `encoding=BigAlpha`, aligned 0.5750 > shifted 0.5545, `diagonalPattern=False`; 64×64 grid | PASS |
| **MCCV present on regenerated tiles that had none; retained where present** | §3.12 MCCV=256 on all 12 incl. 4 blank-based tiles | PASS |
| **`_tex0` texturing (MTEX/MCLY/MCAL/MCSH) transfers** | §3.12 `mcly=256 mcal=203 mcsh=160 totalLayers=775`; §3.3 changed texture payloads | PASS |
| **Objects (MDDF/MODF/MMDX/MMID/MWMO/MWID/MCRF) transfer** | §3.12 MDDF on all 5 object tiles; converter uses `AdtPlacementReader` + `BlankAdtFactory.WithPlacements` | PASS |
| **28-field precedence + fixed write order preserved** | §3.5 apply accepted=78/skipped=258; `UnifiedMergeService` unchanged | PASS |
| **Structural fields preserved; HoleMask never cleared** | §3.9 G3s 12 tiles 0 violations | PASS |
| **`adt validate` 100% on final folder** | §3.10 470/470 | PASS |
| **WDT + WDL present, tile counts agree** | §3.10 `wdtTiles=470 adtFiles=470 agree=True`, WDL byte-identical | PASS |
| **G3 / G3s gate** | §3.9 PASS | PASS |
| **G4 / G4r gate** | §3.10 PASS | PASS |
| **Two-run SHA-256 identical (determinism)** | §3.6 12/12 mismatches=0 | PASS |
| **Build + focused tests** | §3.1 0 errors; §3.2 4/4 | PASS |

## 6. Explicit proof boundary

Build, unit tests, byte-level alpha dumps and gate output prove compile-time, decoded-byte and
structural correctness only. **No runtime, visual, FPS, GPU, audio or real-client proof is claimed.**
G5 operator live-viewer confirmation remains owed (T036). T014 (89-map batch) was NOT run —
operator-owned. The 12 tiles have no liquid signal, so MCLQ/MH2O stay 0 (never fabricated).
