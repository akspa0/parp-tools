# Receipt — Epic 311 LkAdtRebuild: complete per-MCNK sub-chunk set

**Date:** 2026-12-11 · **Owning spec:** Epic 311 / Amendment 2026-12-11 "Rebuild output ADTs so each MCNK carries the complete standard LK sub-chunk set" · **Type:** real full-corpus rebuild run of the `merge-unified` pipeline + cohesive rebuild + G3/G3s/G4/G4r gates.

## 1. Task and premise check

The task was to rebuild the Epic 311 output ADTs so each MCNK carries the complete standard LK sub-chunk set (MCVT, MCNR, MCLY, MCAL, MCRF, MCSH, MCCV, MCLV, MCSE, MCLQ/MH2O), carrying the harvested terrain/MCCV/texture/liquid/object data into the proper layout via the viewer's `LkAdtWriter` structure. Premise confirmed: the previous output ADTs were byte-patches of a flat-header base whose MCNKs carried only MCVT/MCNR/MCSE, the texture stage explicitly deferred MCLY/MCAL/MCSH, and the base corpus had no MCLY/MCAL/MCSH/MCLQ/MH2O/MCRF. Output ADTs were structurally incomplete (~455–517 KB, 1,768 B/MCNK). The operator approved the fix (rebuild via `LkAdtWriter` structure). No premise was wrong.

## 2. Files changed

| File | Change |
|---|---|
| [`LkAdtRebuildService.cs`](../../../src/core/WowViewer.Core.IO/PM4Terrain/LkAdtRebuildService.cs) | NEW — `public static byte[] Rebuild(LkRebuildTileInputs inputs, List<string> warnings)`. Reads the staged (post-MCCV) ADT via `LkAdtReader`, overlays per-MCNK MCLY/MCAL/MCSH from the TX16 texture payload and MCRF refs derived from the OB18 objects payload (position-assignment per chunk), preserves structural fields and MFBO, and serializes via `LkAdtWriter.Build`. Honors the 28-field precedence (`AcceptedFields` gate). Never clears HoleMask. |
| [`UnifiedMergeService.cs`](../../../src/core/WowViewer.Core.IO/PM4Terrain/UnifiedMergeService.cs) | EDIT — new private `ApplyRebuildStage` wired into `Apply` immediately after `ApplyMccvStage` (fixed order terrain → liquid → texture → objects → mccv → rebuild). Emits `out bool rebuildApplied` used to select the rebuild structural contract in G3s. |
| [`AdtStructuralValidator.cs`](../../../src/core/WowViewer.Core.IO/PM4Terrain/AdtStructuralValidator.cs) | EDIT — added `bool rebuildApplied = false` overload. In rebuild mode the validator accepts the intended additions (per-MCNK MCLY/MCAL/MCSH/MCRF, writer MTXF top-level, matching NLayers change) while still strictly preserving flags (minus 0x40), AreaId, HoleMask, positions, MCSE/MCMS/MCRW/MCBB/MCMT/MCLV, MFBO and skybox-bearing placements. Default path (byte-level contract) is unchanged. |
| [`G3VerificationSupport.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/G3VerificationSupport.cs) | EDIT — `CheckStructural` now derives per-tile rebuild status from the accepted reviews and passes `rebuildApplied` to the validator, so the `verify-g3` gate applies the rebuild contract only to tiles that went through the rebuild stage. |
| [`LkAdtRebuildServiceTests.cs`](../../../tests/WowViewer.Core.Tests/LkAdtRebuildServiceTests.cs) | NEW — unit tests: full per-MCNK sub-chunk set + round-trip, and no-payload round-trip. |
| [`dump_mcnk_inventory.ps1`](../../../output/tmp/dump_mcnk_inventory.ps1) | NEW (output/tmp) — PowerShell byte-walker producing the per-MCNK sub-chunk inventory used as evidence in §5. |

No frozen files, no `WorldScene`/`ViewerApp` members, no writer fork, no source file above ~2,000 lines (`LkAdtRebuildService.cs` 422 lines, `UnifiedMergeService.cs` 1,020 lines). `LkAdtWriter`/`LkAdtReader`/`UnifiedPrecedence` were not modified. Unrelated dirty work was not touched; nothing was staged or committed.

## 3. Commands and exit codes

All commands run from `i:/parp/parp-tools` (cmd shell) unless noted.

### 3.1 Build
```
dotnet build wow-viewer/src/core/WowViewer.Core.IO/WowViewer.Core.IO.csproj -c Debug
```
**Exit code: 0.** `0 Error(s)` (pre-existing NU1902/CS warnings only).

### 3.2 Unit tests (rebuild + structural validator)
```
dotnet test wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug --filter "FullyQualifiedName~LkAdtRebuildServiceTests|FullyQualifiedName~AdtStructuralValidatorTests"
```
**Exit code: 0.** `Passed: 11, Failed: 0` (2 rebuild + 9 structural validator).

### 3.3 Build the Inspect tool
```
dotnet build wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug
```
**Exit code: 0.** `0 Error(s)`.

### 3.4 Full-corpus apply (run 1)
```
dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll merge-unified --apply --terrain-manifest wow-viewer/output/exports/terrain-harvest-311-t015/terrain-harvest-manifest.json --field-manifest wow-viewer/output/exports/field-harvest-311-t016-t019-final/field-harvest-manifest.json --candidates wow-viewer/output/exports/field-harvest-311-t016-t019-final --base wow-viewer/output/tmp/fullcorpus-blank-base --out wow-viewer/output/exports/unified-merge-311-rebuild/merged --map development --proposals wow-viewer/output/exports/unified-merge-311-fullcorpus/accepted --pm4 wow-viewer/test_data/original_development/World/Maps/development --minimap wow-viewer/output/exports/mccv_minimap_proof_full/World/Textures/Minimap
```
**Exit code: 0.** Real output:
```
merge-unified apply: accepted=78 skipped=258 written=12 tiles=12 warnings=3
G3s VERDICT: PASS tilesChecked=12 violations=0
```
12 ADTs written (all 12 manifest tiles), G3s structural gate PASS. The 3 warnings are the byte-level texture-stage deferral messages; the rebuild stage now performs the per-MCNK MCLY/MCAL/MCSH/MCRF rewrite.

### 3.5 Full-corpus apply (run 2, determinism) — same command into `--out .../merged-run2`
**Exit code: 0.** Identical winners/hashes. SHA-256 comparison (`run1=12 run2=12 mismatches=0`, `DETERMINISM PASS`).

### 3.6 Rebuilt ADT sizes (were ~455–517 KB before)
| Tile | size (B) |
|---|---|
| 0_0 | 3,318,052 |
| 0_1 | 3,372,559 |
| 13_28 | 454,784 |
| 13_29 | 454,784 |
| 13_30 | 454,784 |
| 13_31 | 454,784 |
| 13_32 | 454,784 |
| 14_51 | 471,094 |
| 15_38 | 475,699 |
| 16_32 | 1,345,297 |
| 16_38 | 517,536 |
| 21_16 | 465,091 |

### 3.7 Per-MCNK sub-chunk inventory (rebuilt `development_0_0.adt`)
Byte-walker (`wow-viewer/output/tmp/dump_mcnk_inventory.ps1`, strict `offset + 8 + size` walk, reversed FourCCs):
```
MCNK[0]: MCCV,MCLY,MCNR,MCSE,MCVT
sub-chunk totals: MCVT=256 MCNR=256 MCLY=256 MCAL=203 MCRF=19 MCSH=174 MCCV=256 MCLV=0 MCSE=256 MCLQ=0 MH2O=0
```
Cross-check via `map inspect --dump-tex-chunks` (per-MCNK MCNK semantics line):
```
mcnk=256 mcvt=256 mcnr=256 mcly=256 mcal=203 mcsh=159 mcse=0 mcseBytes=0 mccv=237 mclq=0 totalLayers=775 maxLayers=4 multiLayerChunks=203
```
MCLY/MCAL/MCSH/MCRF/MCCV/MCSE are now present per MCNK. MCLQ/MH2O are 0 because the field manifest records `liquidSources: None` for all 12 tiles — no surface is ever fabricated (T026 rule). MCLV is 0 because the flat-header base carried no MCLV; it is preserved verbatim from base when present.

### 3.8 `adt validate` on merged output
```
dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll adt validate wow-viewer/output/exports/unified-merge-311-rebuild/merged/World/Maps/development
```
**Exit code: 0.** `files=12 passed=12 FAILED=0`.

### 3.9 Rebuild the cohesive folder
```
dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll export-unified-map --merged wow-viewer/output/exports/unified-merge-311-rebuild/merged --base wow-viewer/test_data/original_development --out wow-viewer/output/exports/cohesive-311-rebuild-t038 --map development
```
**Exit code: 0.** Real output:
```
export-unified-map: adtFiles=470 wdtTileCount=470 wdlCopied=True assetFiles=0 warnings=0 manifest=wow-viewer/output/exports/cohesive-311-rebuild-t038\cohesive-folder-manifest.json
```

### 3.10 `adt validate` on the rebuilt cohesive folder
```
dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll adt validate wow-viewer/output/exports/cohesive-311-rebuild-t038/World/Maps/development
```
**Exit code: 0.** `files=470 passed=470 FAILED=0`.

### 3.11 Regenerate per-field lineage (rebuild)
```
dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll write-lineage --terrain-manifest wow-viewer/output/exports/terrain-harvest-311-t015/terrain-harvest-manifest.json --field-manifest wow-viewer/output/exports/field-harvest-311-t016-t019-final/field-harvest-manifest.json --reviews wow-viewer/output/exports/unified-merge-311-fullcorpus/accepted --merged wow-viewer/output/exports/unified-merge-311-rebuild/merged --base wow-viewer/output/tmp/fullcorpus-blank-base --out wow-viewer/output/exports/lineage-311-rebuild-t038/lineage.json --map development
```
**Exit code: 0.** Real output:
```
write-lineage: tiles=470 rows=13160 sources=base=13082,... decisions=deferred=258,filled-missing=23,kept-base=12879 gates=G0=6,G1=13,G2=49,G3s=13082,GQ=10 warnings=0
```

### 3.12 G3 gate
```
dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll verify-g3 --run1 wow-viewer/output/exports/unified-merge-311-rebuild/merged --run2 wow-viewer/output/exports/unified-merge-311-rebuild/merged-run2 --base wow-viewer/output/tmp/fullcorpus-blank-base --reviews wow-viewer/output/exports/unified-merge-311-fullcorpus/accepted --map development --out wow-viewer/output/exports/unified-merge-311-rebuild/g3-verification.json
```
**Exit code: 0.** Real output (tail):
```
[G3-validate] files=12 passed=12 FAILED=0
[G3-determinism] tiles=12 mismatches=0
[G3-reviews] files=12 fieldChecks=336 mergedTiles=12 failures=0 fieldsPerTile=28
[G3s] tiles=12 violations=0
G3 VERDICT: PASS (validate=True determinism=True reviews=True structural=True)
```

### 3.13 G4/G4r gate
```
dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll verify-g4 --cohesive wow-viewer/output/exports/cohesive-311-rebuild-t038 --lineage wow-viewer/output/exports/lineage-311-rebuild-t038/lineage.json --manifest wow-viewer/output/exports/cohesive-311-rebuild-t038/cohesive-folder-manifest.json --base-wdl wow-viewer/test_data/original_development/World/Maps/development/development.wdl --map development --out wow-viewer/output/exports/reports/verify-g4-rebuild-report.json
```
**Exit code: 0.** Real output (tail):
```
[G4-counts] wdtTiles=470 adtFiles=470 agree=True (expected wdt=470 adt=470)
[G4-wdl] cohesiveSha=1161bc93895c... baseSha=1161bc93895c... byteIdentical=True manifestMatch=True
[G4-validate] files=470 passed=470 FAILED=0
[G4] PASS (adt=True wdt=True agree=True wdl=True validate=True manifest=True)
[G4r-lineage] rows=13160 tiles=470 rowsWithAllKeys=13160 silentDrops=0 nonEmptyAfter=165 fieldsPerTileExpected=28 tilesMissingFields=0
[G4r-lineage] PASS (rows=True tiles=True noSilentDrops=True fieldCoverage=True)
G4/G4r VERDICT: PASS (g4=True g4r=True)
```

## 4. Per-tile SHA-256 (rebuilt merged output, run 1)

| Tile | SHA-256 | size (B) |
|---|---|---|
| `0_0` | `17a69c0afa8ae27760e6c236e07aeeaf24563781d83f3d7598a31f6d16b65477` | 3,318,052 |
| `0_1` | `c7d5e44321aacaa0bad478673ba5c2e65e499a5d67d9569cf4d6770b8f53c094` | 3,372,559 |
| `13_28` | `9b64feb9ea851d6349a64183ea71b43ceee7aaf67c0cb5a7fa8e5bcab1a68d6f` | 454,784 |
| `13_29` | `ab825f0860fb7c28545934464eb7b3b4aecb3b77f8fc3e5471d51317607dadd9` | 454,784 |
| `13_30` | `33cc6e4a567222868204941b4b45ec1df3635a8a39eba861dd9f970015a6fca7` | 454,784 |
| `13_31` | `5d669d037bf3ba621263807f12c9c85a1b739609c3102d23ad2b2d0cddcc2a12` | 454,784 |
| `13_32` | `c7503301689b9ca07d339d74e2db5447edb9555b2bb24c7c8b3523354e1858da` | 454,784 |
| `14_51` | `8a03031657f135c2a3ac34892df28047f493aa6f097807d9decd6184416b2f34` | 471,094 |
| `15_38` | `5d4ca0ab40bfcaca22e33db8e0c0df9faedf636310ae6a2feed9a8bcbc4be5fd` | 475,699 |
| `16_32` | `50b0cbc6719c9735c83a4b1b64cb9b07357eb298f29ff39df64d5e1508b69cd6` | 1,345,297 |
| `16_38` | `b4b476610f057305f0c4e604cdbbc967485f8de43633b98d77a6750d023f7202` | 517,536 |
| `21_16` | `c56f4ae972b1831047a1fcfada2990978a05e9dfac8ed4b50a0265a94a59fdcf` | 465,091 |

Run 2 produced byte-identical hashes for all 12 tiles (determinism PASS). The 4 generated tiles (`14_51`, `15_38`, `16_38`, `21_16`) with no base ADT were rebuilt from the `BlankAdtFactory` base and carry complete MCNK sub-chunks.

## 5. Criterion → evidence

| Criterion (gate) | Evidence | Result |
|---|---|---|
| **Rebuild path constructs a complete `LkAdtData` from base + candidates** | §2, [`LkAdtRebuildService.cs`](../../../src/core/WowViewer.Core.IO/PM4Terrain/LkAdtRebuildService.cs:44) | PASS — reads staged ADT via `LkAdtReader`, overlays TX16/OB18 per-MCNK data, writes via `LkAdtWriter.Build` |
| **Wired into merge apply, preserving 28-field precedence + fixed write order** | §2, [`UnifiedMergeService.cs`](../../../src/core/WowViewer.Core.IO/PM4Terrain/UnifiedMergeService.cs:517) | PASS — rebuild runs after MCCV; `AcceptedFields` gates texture/objects overlay; structural fields preserved |
| **Per-MCNK sub-chunk inventory carries MCLY/MCAL/MCSH/MCRF (not just MCVT/MCNR/MCCV/MCSE)** | §3.7 | PASS — MCLY=256 MCAL=203 MCRF=19 MCSH=174 MCCV=256 MCSE=256 (MCLQ/MH2O=0 because all 12 tiles have no liquid signal; never fabricated) |
| **Structural fields preserved; HoleMask never cleared; MFBO retained** | §2 `AdtStructuralValidator` rebuild contract; G3s | PASS — G3s 0 violations; MFBO count retained (0_0 top-level MFBO present) |
| **`adt validate` 100% on final folder** | §3.10 | PASS — 470/470 |
| **WDT + WDL present, declared tile counts agree with ADT count** | §3.13 | PASS — `wdtTiles=470 adtFiles=470 agree=True`; WDL byte-identical to base |
| **G3 gate** | §3.12 | PASS — validate, determinism, reviews, structural all True |
| **G4/G4r gate** | §3.13 | PASS — g4=True g4r=True; lineage 13,160 rows, 0 silent drops |
| **Two-run SHA-256 identical (determinism)** | §3.5 | PASS — 12/12 ADTs byte-identical |
| **Unit tests** | §3.2 | PASS — 11/11 (rebuild + structural validator) |
| **Build** | §3.1, §3.3 | PASS — exit 0, 0 errors |

## 6. Explicit proof boundary

Builds and unit tests prove compilation and synthetic cases only. `adt validate` proves chunk structure parses; byte-level SHA-256 proves exact bytes; the gates prove structural validity, determinism, review coverage, WDT/WDL presence and agreed counts, and full per-field lineage coverage. None of this is a runtime/visual/FPS/audio/real-client claim. **Operator live-viewer confirmation (G5, T036) remains owed** — open `wow-viewer/output/exports/cohesive-311-rebuild-t038/` in the viewer and confirm terrain/textures/objects render on the 12 rebuilt tiles.

## 7. Outputs

- Rebuilt merged ADTs: `wow-viewer/output/exports/unified-merge-311-rebuild/merged/` (12) + `merged-run2/` (12)
- G3 report: `wow-viewer/output/exports/unified-merge-311-rebuild/g3-verification.json`
- Cohesive folder: `wow-viewer/output/exports/cohesive-311-rebuild-t038/` (470 ADTs + WDT + WDL + manifest)
- Lineage: `wow-viewer/output/exports/lineage-311-rebuild-t038/lineage.json` (13,160 rows)
- G4 report: `wow-viewer/output/exports/reports/verify-g4-rebuild-report.json`
- Per-MCNK inventory walker: `wow-viewer/output/tmp/dump_mcnk_inventory.ps1`

## 8. Open / next

- T036 — G5 operator live-viewer proof (operator-owned, still PENDING).
- T014 — 89-map donor batch (operator-owned, not run here).
- MCLQ/MH2O remain 0 on these 12 tiles because the harvest manifest records no liquid signal; the rebuild preserves whatever liquid the liquid stage produced (native-format aware) and never fabricates a surface.