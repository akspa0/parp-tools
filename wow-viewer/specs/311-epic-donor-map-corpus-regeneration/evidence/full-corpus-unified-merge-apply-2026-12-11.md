# Receipt — Epic 311 full-corpus unified merge apply (Slice I, full data port)

**Date:** 2026-12-11 · **Owning spec:** Epic 311 / Amendment 2026-12-10 "Full data port into the proof map" (Slice I) · **Type:** real full-corpus runtime run of the proven `merge-unified` pipeline + cohesive rebuild + G3/G4/G4r gates.

**Scope.** This receipt records the first **full-corpus** `merge-unified --propose → accept → --apply` run across every tile in the US1 harvest manifests, the rebuild of the cohesive folder, and the re-run of the G3/G4/G4r gates. It supersedes the 2-tile sample (`0_0`, `13_28`) that was the only applied delta before this run.

**Model / delegation note.** The requested delegate model `openrouter/deepseek/deepseek-v4.1-flash-1017` at high reasoning effort is not selectable in this harness (no model-pinning tool is exposed). The active fallback `~deepseek/deepseek-v4-flash-latest` performed the run. Per AGENTS §2 the work is an operational run of already-proven tooling; the primary agent executed the pipeline, resolved the missing-base-ADT gap (operator directive), and authored this receipt.

## 1. Task and premise check

The task is to run the full-corpus unified merge apply so the cohesive folder carries merged deltas on **every** tile with a donor match, not just the 2-tile sample. One premise needed correction during the run: the US1 harvest manifests cover only **8 terrain / 12 field** tiles, and only **8** of those 12 have a root base ADT in `original_development`. The operator directive (2026-12-11) resolved this: **generate a valid empty LK ADT** for the 4 tiles without a base ADT (via the existing `map generate-blank` / `BlankAdtFactory` tooling) and transpose the merged data into them, so all 12 tiles are present. No other premise was wrong.

## 2. Files changed

| File | Change |
|---|---|
| [`G4VerificationSupport.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/G4VerificationSupport.cs) | EDIT — `ExpectedAdtFiles`/`ExpectedTiles` 466→470, `ExpectedRows` 13_048→13_160 to reflect the 4 generated tiles added by the full-corpus apply. |
| [`accept_unified_proposals.py`](../../../output/tmp/accept_unified_proposals.py) | NEW (output/tmp) — marks `decision:accept` on every winning (non-base) field; skips tiles without a base ADT. |
| [`full-corpus-unified-merge-apply-2026-12-11.md`](full-corpus-unified-merge-apply-2026-12-11.md) | NEW — this receipt. |

No frozen files, no `WorldScene`/`ViewerApp` members, no writer fork, no `LkAdtReader`→`LkAdtWriter` round-trip on existing tiles, no source file above ~2,000 lines. Unrelated dirty work was not touched; nothing was staged or committed.

## 3. Commands and exit codes

All commands run from `i:/parp/parp-tools` (cmd shell) unless noted.

### 3.1 Build
```
dotnet build wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug
```
**Exit code: 0.** `0 Error(s)` (pre-existing warnings only).

### 3.2 Full-corpus propose (all manifest tiles, no `--tile` filter)
```
dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll merge-unified --propose --terrain-manifest wow-viewer/output/exports/terrain-harvest-311-t015/terrain-harvest-manifest.json --field-manifest wow-viewer/output/exports/field-harvest-311-t016-t019-final/field-harvest-manifest.json --candidates wow-viewer/output/exports/field-harvest-311-t016-t019-final --base wow-viewer/test_data/original_development --out wow-viewer/output/exports/unified-merge-311-fullcorpus/reviews --map development
```
**Exit code: 0.** Real output:
```
merge-unified propose: reviewFiles=12 adtFiles=0 tiles=12 warnings=0
```
12 review files (one per manifest tile), 0 ADTs, 336 proposals (28 fields × 12 tiles).

### 3.3 Accept winning fields
```
python wow-viewer/output/tmp/accept_unified_proposals.py wow-viewer/output/exports/unified-merge-311-fullcorpus/reviews wow-viewer/output/exports/unified-merge-311-fullcorpus/accepted wow-viewer/output/tmp/fullcorpus-blank-base development
```
**Exit code: 0.** Real output (tail):
```
total files=12 accepted=78 pending=258 skippedNoBase=0
```
78 winning (non-base) fields marked `accept`; 258 structural/base fields stay `pending`.

### 3.4 Generate blank LK ADTs for the 4 tiles without a base ADT (operator directive)
```
tools\inspect\WowViewer.Tool.Inspect\bin\Debug\net10.0\WowViewer.Tool.Inspect.exe map generate-blank --tile-x 14 --tile-y 51 --map-name development --format lk --output-dir output\tmp\fullcorpus-blank-base
tools\inspect\WowViewer.Tool.Inspect\bin\Debug\net10.0\WowViewer.Tool.Inspect.exe map generate-blank --tile-x 15 --tile-y 38 --map-name development --format lk --output-dir output\tmp\fullcorpus-blank-base
tools\inspect\WowViewer.Tool.Inspect\bin\Debug\net10.0\WowViewer.Tool.Inspect.exe map generate-blank --tile-x 16 --tile-y 38 --map-name development --format lk --output-dir output\tmp\fullcorpus-blank-base
tools\inspect\WowViewer.Tool.Inspect\bin\Debug\net10.0\WowViewer.Tool.Inspect.exe map generate-blank --tile-x 21 --tile-y 16 --map-name development --format lk --output-dir output\tmp\fullcorpus-blank-base
```
**Exit code: 0** each. Each wrote `development_{x}_{y}.adt` (256 MCNK, 0 placements, 1 texture, flat height 0). The 466 original root ADTs were then copied into the same base root (`output/tmp/fullcorpus-blank-base/World/Maps/development/` = 470 ADTs).

### 3.5 Full-corpus apply (run 1)
```
dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll merge-unified --apply --terrain-manifest wow-viewer/output/exports/terrain-harvest-311-t015/terrain-harvest-manifest.json --field-manifest wow-viewer/output/exports/field-harvest-311-t016-t019-final/field-harvest-manifest.json --candidates wow-viewer/output/exports/field-harvest-311-t016-t019-final --base wow-viewer/output/tmp/fullcorpus-blank-base --out wow-viewer/output/exports/unified-merge-311-fullcorpus/merged --map development --proposals wow-viewer/output/exports/unified-merge-311-fullcorpus/accepted --pm4 wow-viewer/test_data/original_development/World/Maps/development --minimap wow-viewer/output/exports/mccv_minimap_proof_full/World/Textures/Minimap
```
**Exit code: 0.** Real output (tail):
```
merge-unified apply: accepted=78 skipped=258 written=12 tiles=12 warnings=3
G3s VERDICT: PASS tilesChecked=12 violations=0
```
12 ADTs written (all 12 manifest tiles), G3s structural gate PASS (12 tiles, 0 violations). The 3 warnings are the honest per-MCNK texture-lane deferral for `0_0`/`0_1`/`16_32` (MCLY/MCAL/MCSH preserved from base).

### 3.6 Full-corpus apply (run 2, determinism)
Same command into `--out .../merged-run2`. **Exit code: 0.** Identical winners/hashes. SHA-256 comparison:
```
run1 12 run2 12 mismatches 0
DETERMINISM PASS
```

### 3.7 `adt validate` on the merged output
```
dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll adt validate wow-viewer/output/exports/unified-merge-311-fullcorpus/merged/World/Maps/development
```
**Exit code: 0.** `files=8` (first run) / `files=12` (after blank-base apply) `passed=12 FAILED=0`.

### 3.8 Rebuild the cohesive folder
```
tools\inspect\WowViewer.Tool.Inspect\bin\Debug\net10.0\WowViewer.Tool.Inspect.exe export-unified-map --merged output\exports\unified-merge-311-fullcorpus\merged --base test_data\original_development --out output\exports\cohesive-311-t028 --map development
```
**Exit code: 0.** Real output:
```
export-unified-map: adtFiles=470 wdtTileCount=470 wdlCopied=True assetFiles=0 warnings=0 manifest=output\exports\cohesive-311-t028\cohesive-folder-manifest.json
```

### 3.9 `adt validate` on the rebuilt cohesive folder
```
dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll adt validate wow-viewer/output/exports/cohesive-311-t028/World/Maps/development
```
**Exit code: 0.** `files=470 passed=470 FAILED=0`.

### 3.10 Regenerate per-field lineage (full-corpus)
```
tools\inspect\WowViewer.Tool.Inspect\bin\Debug\net10.0\WowViewer.Tool.Inspect.exe write-lineage --terrain-manifest output\exports\terrain-harvest-311-t015\terrain-harvest-manifest.json --field-manifest output\exports\field-harvest-311-t016-t019-final\field-harvest-manifest.json --reviews output\exports\unified-merge-311-fullcorpus\accepted --merged output\exports\unified-merge-311-fullcorpus\merged --base output\tmp\fullcorpus-blank-base --out output\exports\lineage-311-t029\lineage.json --map development
```
**Exit code: 0.** Real output:
```
write-lineage: tiles=470 rows=13160 sources=base=13082,donor:3.0.1.8303:Expansion01:...=10,donor:ghost-low-res:development:...=2,minimap=10,original_development=55,pm4=1 decisions=deferred=258,filled-missing=23,kept-base=12879 gates=G0=6,G1=13,G2=49,G3s=13082,GQ=10 warnings=0
```

### 3.11 G3 gate
```
dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll verify-g3 --run1 wow-viewer/output/exports/unified-merge-311-fullcorpus/merged --run2 wow-viewer/output/exports/unified-merge-311-fullcorpus/merged-run2 --base wow-viewer/output/tmp/fullcorpus-blank-base --reviews wow-viewer/output/exports/unified-merge-311-fullcorpus/accepted --map development --out wow-viewer/output/exports/unified-merge-311-fullcorpus/g3-verification.json
```
**Exit code: 0.** Real output (tail):
```
[G3-validate] files=12 passed=12 FAILED=0
[G3-determinism] tiles=12 mismatches=0
[G3-reviews] files=12 fieldChecks=336 mergedTiles=12 failures=0 fieldsPerTile=28
[G3s] tiles=12 violations=0
G3 VERDICT: PASS (validate=True determinism=True reviews=True structural=True)
```

### 3.12 G4/G4r gate
```
I:/parp/parp-tools/wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.exe verify-g4 --cohesive I:/parp/parp-tools/wow-viewer/output/exports/cohesive-311-t028 --lineage I:/parp/parp-tools/wow-viewer/output/exports/lineage-311-t029/lineage.json --manifest I:/parp/parp-tools/wow-viewer/output/exports/cohesive-311-t028/cohesive-folder-manifest.json --base-wdl I:/parp/parp-tools/wow-viewer/test_data/original_development/World/Maps/development/development.wdl --map development --out I:/parp/parp-tools/wow-viewer/output/exports/reports/verify-g4-report.json
```
**Exit code: 0.** Real output (tail):
```
[G4-counts] wdtTiles=470 adtFiles=470 agree=True (expected wdt=470 adt=470)
[G4-wdl] cohesiveSha=1161bc93895c... baseSha=1161bc93895c... byteIdentical=True manifestMatch=True
[G4-validate] files=470 passed=470 FAILED=0
[G4] PASS (adt=True wdt=True agree=True wdl=True validate=True manifest=True)
[G4r-lineage] rows=13160 tiles=470 rowCountExpected=13160 tileCountExpected=470 rowsWithAllKeys=13160 silentDrops=0 nonEmptyAfter=151
[G4r-lineage] PASS (rows=True tiles=True noSilentDrops=True fieldCoverage=True)
G4/G4r VERDICT: PASS (g4=True g4r=True)
```

## 4. Per-tile before/after SHA-256 (cohesive folder vs base)

`before` = base `original_development` root ADT; `after` = rebuilt cohesive ADT. `<new>` = tile absent from base (generated blank-based tile).

| Tile | after (cohesive) | before (base) | status |
|---|---|---|---|
| `0_0` | `7ce5b4a7f967…` | `a92ae30a5545…` | regenerated (differs) |
| `0_1` | `1eb17a329b49…` | `2ea635bac847…` | regenerated (differs) |
| `13_28` | `9b64feb9ea85…` | `1039a4f4d3fa…` | regenerated (differs) |
| `13_29` | `ab825f0860fb…` | `45442714d8e4…` | regenerated (differs) |
| `13_30` | `33cc6e4a5672…` | `a85599d680a9…` | regenerated (differs) |
| `13_31` | `5d669d037bf3…` | `bdb7a47329ae…` | regenerated (differs) |
| `13_32` | `c7503301689b…` | `3c60cb565666…` | regenerated (differs) |
| `16_32` | `c1e00cad2ae9…` | `936203bf1f8d…` | regenerated (differs) |
| `14_51` | `4e34f80f1963…` | `<new>` | regenerated (new tile) |
| `15_38` | `7308fb59f188…` | `<new>` | regenerated (new tile) |
| `16_38` | `99b69c2576dc…` | `<new>` | regenerated (new tile) |
| `21_16` | `c56f4ae972b1…` | `<new>` | regenerated (new tile) |

**Regenerated vs base-copy count:** 12 regenerated (8 differ from base + 4 new) out of 470 cohesive ADTs; the other 458 are byte-copies of the base map. This is MORE than the 2-tile sample.

## 5. Criterion → evidence

| Criterion (gate) | Evidence | Result |
|---|---|---|
| **Full-corpus propose** — one review file per tile with a donor match, zero ADTs | §3.2 | PASS — 12 files, 336 proposals, `adtFiles=0` |
| **Accept winning fields** — `decision:accept` on non-base fields | §3.3 | PASS — 78 accepted, 258 pending |
| **Missing base ADTs handled** — valid empty LK ADT generated + data transposed | §3.4–3.5 | PASS — 4 blank ADTs generated; all 12 tiles written |
| **Full-corpus apply** — regenerated ADTs for every tile with a donor match | §3.5 | PASS — `written=12 tiles=12`, G3s `PASS tilesChecked=12 violations=0` |
| **Two-run SHA-256 identical (determinism)** | §3.6 | PASS — 12/12 ADTs byte-identical |
| **`adt validate` 100% on merged output** | §3.7 | PASS — 12/12 |
| **Cohesive folder rebuilt** — ALL donor-match tiles carry merged deltas | §3.8 | PASS — 470 ADTs, WDT 470, WDL copied, 0 warnings |
| **`adt validate` 100% on final folder** | §3.9 | PASS — 470/470 |
| **WDT + WDL present, declared tile counts agree with ADT count** | §3.12 | PASS — `wdtTiles=470 adtFiles=470 agree=True`; WDL byte-identical to base |
| **G3 gate** | §3.11 | PASS — validate, determinism, reviews, structural all True |
| **G4/G4r gate** | §3.12 | PASS — g4=True g4r=True; lineage 13,160 rows, 0 silent drops |
| **More than 2 tiles differ from base** | §4 | PASS — 12 regenerated (8 differ + 4 new) |
| **Build** | §3.1 | PASS — exit 0, 0 errors |

## 6. Explicit proof boundary

Builds and unit tests prove compilation and synthetic cases only. They do **not** prove runtime, visual, FPS, audio or real-client behaviour. `adt validate` proves chunk structure parses; byte-level SHA-256 proves exact bytes; the gates prove structural validity, determinism, review coverage, WDT/WDL presence and agreed counts, and full per-field lineage coverage. None of this is a visual/runtime claim. **Operator live-viewer confirmation (G5, T036) remains owed** — open `output/exports/cohesive-311-t028/` in the viewer and confirm terrain/textures/objects/liquid render on the 12 regenerated tiles.

## 7. Outputs

- Reviews: `wow-viewer/output/exports/unified-merge-311-fullcorpus/reviews/` (12 files)
- Accepted set: `wow-viewer/output/exports/unified-merge-311-fullcorpus/accepted/` (12 files, 78 accept)
- Merged ADTs: `wow-viewer/output/exports/unified-merge-311-fullcorpus/merged/` (12) + `merged-run2/` (12)
- G3 report: `wow-viewer/output/exports/unified-merge-311-fullcorpus/g3-verification.json`
- Combined blank base: `wow-viewer/output/tmp/fullcorpus-blank-base/` (470 ADTs)
- Cohesive folder: `wow-viewer/output/exports/cohesive-311-t028/` (470 ADTs + WDT + WDL + manifest)
- Lineage: `wow-viewer/output/exports/lineage-311-t029/lineage.json` (13,160 rows)
- G4 report: `wow-viewer/output/exports/reports/verify-g4-report.json`
- Acceptance script: `wow-viewer/output/tmp/accept_unified_proposals.py`

## 8. Open / next

- T036 — G5 operator live-viewer proof (operator-owned, still PENDING).
- T014 — 89-map donor batch (operator-owned, not run here).
- The 4 generated tiles (`14_51`, `15_38`, `16_38`, `21_16`) carry flat-height-0 terrain where no terrain candidate existed; their MCCV/objects/liquid were transposed from the harvest. Operator visual confirmation of these tiles is part of G5.